"""PlantCellSim - a living Elodea leaf in a drop of pond water.

The classic classroom slide: a leaf only two cells thick, mounted alive.  Focus
up and down through it with the Z stage (0 is just under the upper surface, the
second layer comes into focus near -30), watch the chloroplasts stream round
every cell (*cyclosis*), wash in salt water with ``Perfusion='Drug'`` and see the
protoplasts peel off their walls (*plasmolysis*), then rinse to refill them.

One state drives all channels:

* :mod:`.leaf` - the brick-like network of cell walls of both layers,
* :mod:`.protoplast` - membranes, chloroplasts, nuclei, strands and granules,
* :mod:`.optics` - depth-dependent drawing of all of them.

Channels: ``brightfield`` (RGB), ``DAPI`` (nuclei), ``Calcofluor-White``
(cellulose walls), ``chlorophyll`` (autofluorescence of the chloroplasts).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import cv2
import numpy as np

from virtual_microscope.backends.plant_cell import optics
from virtual_microscope.backends.plant_cell.leaf import (
    SmoothNoise2D, build_layer, distance_maps, smooth_dense,
)
from virtual_microscope.backends.plant_cell.protoplast import LivingSheet
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import hot_pixels, make_periodic_tile
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

# Depth of the two cell layers (mid-planes); the focus starts just under the top face
_Z_UPPER, _Z_LOWER = -8.5, -33.0
_Z_SURFACE = 5.0
_PAD = 18.0                    # wall maps reach this far beyond the world

# Per objective: resolution limit and defocus spread (world units per unit depth)
_PSF = {10: 0.52, 20: 0.33, 40: 0.20, 100: 0.13}
_SPREAD = {10: 0.085, 20: 0.115, 40: 0.145, 100: 0.19}
_FOCAL_DEPTH = {10: 6.0, 20: 4.5, 40: 3.2, 100: 1.8}


class _Dye(NamedTuple):
    """RGB extinction of everything that has a colour in transmitted light."""

    chlorophyll: tuple[float, float, float]
    protoplasm: tuple[float, float, float]
    wall: tuple[float, float, float]
    cell: tuple[float, float, float]


# Unstained, the only other pigment is the brown of the odd dead cell
_LIVING = _Dye((0.66, 0.31, 1.36), (0.22, 0.40, 0.85), (0.070, 0.045, 0.135), (0.036, 0.012, 0.090))
_STAINS = {
    "elodea": _LIVING,
    "unstained": _LIVING,
    # Dilute Lugol: everything living turns straw to amber, starch darkens the plastids
    "iodine": _Dye((0.86, 0.80, 1.55), (0.16, 0.42, 1.15), (0.08, 0.11, 0.34), (0.03, 0.045, 0.17)),
    # Toluidine blue: walls bind the dye metachromatically, nuclei turn blue
    "toluidine": _Dye((0.84, 0.42, 1.10), (1.10, 0.70, 0.22), (0.62, 0.50, 0.14), (0.085, 0.045, 0.045)),
}


class _View(NamedTuple):
    x0: float
    y0: float
    fov: float
    scale: float
    h: int
    w: int
    focus: float
    psf: float
    spread: float
    dof: float

    def blur(self, z: float) -> float:
        """Defocus blur (world units) of something at height ``z``."""
        dz = z - self.focus
        return self.spread * (math.sqrt(dz * dz + self.dof ** 2) - self.dof)


def _smoothstep(x: np.ndarray | float) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class PlantCellSim(SimBase):
    """Two-layered living Elodea leaf with cyclosis and reversible plasmolysis."""

    continuous = True
    instrument_class: str = "compound_microscope"
    wellplate_supported: bool = False

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        cell_length_range: tuple = (135, 195),
        cell_width_range: tuple = (68, 92),
        wall_thickness: float = 8.5,
        staining: str = "elodea",
        seed: int = 42,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=0.0,
            auto_step=False, snaps_per_step=2,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,          # DAPI nuclei
                ("Electra1(402/454)", "UV"): 2,       # Calcofluor-White walls
                ("miRFP670(642/670)", "RED"): 3,      # chlorophyll autofluorescence
            },
        )
        self.rgb_mode = True                          # colour camera, true RGB order

        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 192.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=2.2),
            SampleFluorophore("calcofluor", 2, "Calcofluor-White", relative_brightness=6.5),
            SampleFluorophore("chlorophyll", 3, "Chlorophyll", relative_brightness=4.6),
        ]

        self.cell_length_range = cell_length_range
        self.cell_width_range = cell_width_range
        self.wall_thickness = float(wall_thickness)
        self.staining = str(staining or "elodea").lower()
        self._dye = _STAINS.get(self.staining, _LIVING)
        self._build_specimen(int(seed))

    # ──────────────────────────────────────────────────────────────────
    # Specimen
    # ──────────────────────────────────────────────────────────────────

    def _build_specimen(self, seed: int) -> None:
        self._seed = seed
        self.rng = np.random.default_rng(seed)
        rng = self.rng
        world = float(self.width)

        # Noise-free pipelines: they only carry the optional rig features (AO,
        # STED, bleaching); blur and noise are part of this module.
        self._pipeline = {
            m: OpticalPipeline(psf_sigma=0.0, vignette=0.0, rng_seed=seed + 101 * (m + 1)) for m in range(4)
        }
        self._noise_rng = np.random.default_rng(seed + 5555)
        self._noise_pool = self._noise_rng.standard_normal(1 << 20, dtype=np.float32)

        angle = float(np.deg2rad(rng.uniform(-28.0, 28.0)))
        self._tissue_angle = math.degrees(angle)
        self._upper_leaf = build_layer(
            rng, world, angle, self.cell_length_range, self.cell_width_range, self.wall_thickness,
        )
        # The lower epidermis has distinctly smaller cells
        small = lambda r, f: (r[0] * f, r[1] * f)  # noqa: E731
        self._lower_leaf = build_layer(
            rng, world, angle + float(rng.normal(0.0, 0.05)), small(self.cell_length_range, 0.74),
            small(self.cell_width_range, 0.66), self.wall_thickness * 0.85,
        )
        self.upper = LivingSheet(
            self._upper_leaf, rng, z0=_Z_UPPER, half_depth=(11.0, 13.5), chloroplasts=(34, 64),
            radius=(5.5, 6.7), dead_cells=1, world=world,
        )
        self.lower = LivingSheet(
            self._lower_leaf, rng, z0=_Z_LOWER, half_depth=(9.0, 10.5), chloroplasts=(15, 30),
            radius=(4.6, 5.8), world=world,
        )
        self.n_cells = self._upper_leaf.n_cells

        # Wall maps are kept in the undeformed leaf; losing turgor displaces them
        self._map_res = min(2.0, 3072.0 / world)
        self._maps = []
        for leaf in (self._upper_leaf, self._lower_leaf):
            sdf, lam2, label = distance_maps(leaf, world, self._map_res, _PAD)
            grown = label.astype(np.float32)
            kernel = np.ones((3, 3), np.uint8)
            for _ in range(int(6 * self._map_res)):
                grown = np.where(grown > 0, grown, cv2.dilate(grown, kernel))
            tone = np.concatenate(([1.0], rng.normal(1.0, 0.35, leaf.n_cells).clip(0.2, 2.2)))
            self._maps.append((sdf, lam2, label, tone[grown.astype(int)].astype(np.float32)))
        self._make_deformation(rng, world)
        self._tile_slow = make_periodic_tile(256, sigma_px=9.0, seed=seed + 4101)     # 1 px/unit
        self._tile_fine = make_periodic_tile(512, sigma_px=1.5, seed=seed + 4102)     # 2 px/unit

        self._scatter_debris(rng, world)

        # Osmotic state: 0 = pond water, 1 = strongly hypertonic
        self._bath = 0.0
        self._plasmolysis_level = 0.0
        self._level_stage = 0.0
        self._plasmolysis_target = 0.0
        self._flaccid = 0.0
        self._fixed = False
        self._tempo = 1.0
        self._perfusion_prev_label: str | None = None
        self._stream_time = 0.0
        self._state_id = 0
        self._viewport_cache: dict = {}
        self._base_cache: dict = {}
        self._illum: np.ndarray | None = None
        self._tx_fields_cache: tuple | None = None
        self._direct_viewport_flag = False

        self.upper.settle(70.0)
        self.lower.settle(40.0)

    def _make_deformation(self, rng: np.random.Generator, world: float) -> None:
        """Displacement of the leaf when its walls lose their turgor tension."""
        n = 73
        ax = np.linspace(-_PAD, world + _PAD, n)
        gx, gy = np.meshgrid(ax, ax)
        fx, fy = SmoothNoise2D(rng, (70.0, 260.0)), SmoothNoise2D(rng, (70.0, 260.0))
        c = 0.5 * world
        self._warp = np.stack([
            1.7 * fx(gx, gy) - 0.010 * (gx - c), 1.7 * fy(gx, gy) - 0.010 * (gy - c),
        ], axis=-1).astype(np.float32)
        self._warp_step = (world + 2.0 * _PAD) / (n - 1)

    def _displacement(self, pts: np.ndarray) -> np.ndarray:
        """Sample the wall displacement field at leaf coordinates ``(n, 2)``."""
        g = ((pts + _PAD) / self._warp_step).astype(np.float32)
        out = np.empty((len(pts), 2), dtype=np.float32)
        for i in range(0, len(pts), 30000):
            j = g[i:i + 30000]
            out[i:i + 30000] = cv2.remap(
                self._warp, j[None, :, 0], j[None, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )[0]
        return out

    def _to_world(self, pts: np.ndarray) -> np.ndarray:
        """Leaf coordinates -> where they are now (last axis = x, y)."""
        if self._flaccid <= 0.0:
            return pts
        flat = pts.reshape(-1, 2)
        return (flat + self._flaccid * self._displacement(flat)).reshape(pts.shape)

    def _scatter_debris(self, rng: np.random.Generator, world: float) -> None:
        """What a leaf from the pond carries, and what got into the mount with it."""
        self._debris: list[tuple] = []
        area = (world / 512.0) ** 2

        def put(kind, n, r_lo, r_hi, z, gain=(0.7, 1.0)):
            for _ in range(n):
                self._debris.append((
                    optics.debris_patch(rng, kind), rng.uniform(0.03, 0.97) * world, rng.uniform(0.03, 0.97) * world,
                    z + rng.normal(0.0, 1.0), rng.uniform(r_lo, r_hi), rng.uniform(0.0, 2.0 * np.pi), rng.uniform(*gain),
                ))

        put("cocconeis", int(rng.integers(2, 5) * area + 0.5), 7.5, 11.0, _Z_SURFACE)
        put("flake", int(rng.integers(5, 9) * area + 0.5), 3.0, 9.0, _Z_SURFACE + 1.0, (0.35, 0.9))
        put("flake", int(rng.integers(2, 4) * area + 0.5), 8.0, 17.0, _Z_LOWER - 13.0, (0.5, 0.9))
        put("filament", int(rng.integers(1, 3) * area + 0.5), 24.0, 46.0, _Z_SURFACE + 2.0, (0.5, 0.9))
        # An air bubble caught at the rim of the field, and a tiny one
        side = rng.integers(4)
        along = rng.uniform(0.12, 0.88) * world
        r = rng.uniform(30.0, 42.0)
        out = -0.35 * r
        x, y = [(along, out), (world - out, along), (along, world - out), (out, along)][side]
        self._debris.append((optics.debris_patch(rng, "bubble"), x, y, _Z_SURFACE + 9.0, r, rng.uniform(0, 6.28), 1.0))
        if rng.random() < 0.6:
            put("bubble", 1, 6.0, 9.5, _Z_SURFACE + 6.0, (0.9, 1.0))

        # Bacteria sit on the cuticle in small colonies and tremble in place
        rods = []
        for _ in range(int(rng.integers(4, 8) * area + 0.5)):
            c = rng.uniform(0.05, 0.95, 2) * world
            for _ in range(rng.integers(3, 16)):
                rods.append((*(c + rng.normal(0.0, rng.uniform(4.0, 11.0), 2)), rng.uniform(0, np.pi)))
        self._rods = np.array(rods).reshape(-1, 3)
        self._rod_ou = rng.standard_normal((len(rods), 3))

        # One boat-shaped diatom glides over the leaf, stopping and reversing
        self._boat_patch = optics.debris_patch(rng, "navicula")
        self._boat = np.array([*(rng.uniform(0.3, 0.7, 2) * world), rng.uniform(0.0, 2.0 * np.pi), 0.0])
        self._boat_ou = rng.standard_normal(2)

    # ──────────────────────────────────────────────────────────────────
    # View
    # ──────────────────────────────────────────────────────────────────

    def _view(self) -> _View:
        b = self._viewport_bounds()
        obj = int(self.current_objectiv)
        return _View(
            b.x0, b.y0, b.fov_world, b.scale, int(self.viewport_height), int(self.viewport_width),
            float(self.focal_plane - self.tissue_z), _PSF.get(obj, 0.3), _SPREAD.get(obj, 0.12),
            _FOCAL_DEPTH.get(obj, 3.0),
        )

    def _view_key(self, v: _View) -> tuple:
        return (round(v.x0, 3), round(v.y0, 3), v.fov, v.h, v.w, round(v.focus, 3), v.psf)

    @staticmethod
    def _leaf_grid(v: _View, k: float, pad: int, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        """Leaf coordinates of the pixels of a buffer with ``k`` px binning."""
        step = k / v.scale
        xs = v.x0 + (np.arange(w) + 0.5 - pad) * step
        ys = v.y0 + (np.arange(h) + 0.5 - pad) * step
        return np.meshgrid(xs.astype(np.float32), ys.astype(np.float32))

    def _slack_pixels(self, v: _View, pad: int) -> tuple[np.ndarray, np.ndarray]:
        """Where each pixel of the slack leaf lies in an image of the turgid one."""
        # Invert x = m + f*D(m) on a coarse grid; the field is very smooth
        n = 33
        tgt = np.stack(np.meshgrid(
            v.x0 + np.linspace(0.5, v.w - 0.5, n) / v.scale, v.y0 + np.linspace(0.5, v.h - 0.5, n) / v.scale,
        ), axis=-1).reshape(-1, 2)
        m = tgt
        for _ in range(3):
            m = tgt - self._flaccid * self._displacement(m)
        shift = ((m - tgt) * v.scale).reshape(n, n, 2).astype(np.float32)
        u, t = np.meshgrid(np.linspace(0, n - 1, v.w, dtype=np.float32), np.linspace(0, n - 1, v.h, dtype=np.float32))
        shift = cv2.remap(shift, u, t, cv2.INTER_LINEAR)
        xs, ys = np.arange(v.w, dtype=np.float32) + pad, np.arange(v.h, dtype=np.float32) + pad
        return shift[..., 0] + xs[None, :], shift[..., 1] + ys[:, None]

    # ──────────────────────────────────────────────────────────────────
    # Static layers: walls, surface texture, dirt
    # ──────────────────────────────────────────────────────────────────

    def _wall_field(self, v: _View, layer: int, what: str) -> np.ndarray:
        """Walls of one layer in viewport pixels, blurred according to depth.

        ``what`` is ``"log"`` (log-transmission, 3 channels) or ``"cellulose"``.
        """
        sheet_z = (_Z_UPPER, _Z_LOWER)[layer]
        half = (9.0, 7.0)[layer]
        # A wall is a vertical sheet: it stays sharp as long as the focus is inside it
        off = max(0.0, abs(sheet_z - v.focus) - half)
        sig = v.blur(v.focus + off)
        sig_px = sig * v.scale
        k = 1 if sig_px < 2.6 else 1 << min(4, int(math.log2(sig_px / 1.3)))
        pad = 0 if k == 1 else int(math.ceil(2.6 * sig_px / k)) + 2
        h, w = v.h // k + 2 * pad, v.w // k + 2 * pad
        gx, gy = self._leaf_grid(v, k, pad, h, w)
        base_sig = math.hypot(v.psf, sig) if k == 1 else math.hypot(0.35 * k / v.scale, 0.25)

        r = self._map_res
        mx, my = (gx + _PAD) * r - 0.5, (gy + _PAD) * r - 0.5
        sdf_map, lam_map, _, tone_map = self._maps[layer]
        rep, wrap = cv2.BORDER_REPLICATE, cv2.BORDER_WRAP
        lo = cv2.remap(self._tile_slow, gx - 0.5, gy - 0.5, cv2.INTER_LINEAR, borderMode=wrap)
        # Walls lean: their upper edge is displaced against the focal plane
        lean_x = 1.5 * r * (1.0 if layer == 0 else -0.6)
        if v.scale / k > r:
            # Zoomed in beyond the resolution of the maps
            step = k / v.scale
            x0, y0 = v.x0 + (0.5 - pad) * step, v.y0 + (0.5 - pad) * step
            at = ((x0 + _PAD) * r - 0.5, (y0 + _PAD) * r - 0.5, step * r, h, w)
            sdf, lam2 = optics.enlarge(sdf_map, *at), optics.enlarge(lam_map, *at)
            hi = optics.enlarge(self._tile_fine, x0 * 2.0, y0 * 2.0, step * 2.0, h, w, True)
            way = cv2.INTER_CUBIC
        else:
            sdf = cv2.remap(sdf_map, mx, my, cv2.INTER_LINEAR, borderMode=rep)
            lam2 = cv2.remap(lam_map, mx, my, cv2.INTER_LINEAR, borderMode=rep)
            hi = cv2.remap(self._tile_fine, gx * 2.0, gy * 2.0, cv2.INTER_LINEAR, borderMode=wrap)
            way = cv2.INTER_LINEAR
        lean = cv2.remap(sdf_map, mx + lean_x * (1.0 + 0.5 * lo), my - 0.7 * lean_x, way, borderMode=rep)
        if what == "log":
            tone = cv2.remap(tone_map, mx, my, cv2.INTER_NEAREST, borderMode=rep)
            out = np.empty((h, w, 3), dtype=np.float32)
            optics.shade_walls(
                out, sdf, lean, lam2, lo, hi, tone, v.scale / k, base_sig,
                np.array(self._dye.wall), np.array(self._dye.cell), (1.0, 0.85)[layer],
                0.36 * self.wall_thickness + 1.0,
            )
        else:
            out = np.empty((h, w), dtype=np.float32)
            c, si = math.cos(self._upper_leaf.angle), math.sin(self._upper_leaf.angle)
            fib = cv2.remap(
                self._tile_fine, 0.45 * (c * gx + si * gy), 2.4 * (c * gy - si * gx),
                cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP,
            )
            optics.shade_calcofluor(out, sdf, lean, lam2, lo, hi, fib, base_sig)
        if k > 1:
            rest = math.sqrt(max(sig * sig - base_sig * base_sig, 0.0)) * v.scale / k
            if rest > 0.3:
                out = cv2.GaussianBlur(out, (0, 0), rest)
            out = out[pad:-pad, pad:-pad]
            out = cv2.resize(out, (v.w, v.h), interpolation=cv2.INTER_LINEAR)
        return out

    def _base(self, v: _View, what: str) -> np.ndarray:
        """Static part of a channel: walls and dirt, drawn once per view.

        When the leaf goes slack the finished picture is only shifted along with
        the walls, which costs a fraction of drawing it again.
        """
        key = (what, self._view_key(v))
        hit = self._base_cache.get(key)
        if hit is None:
            probe = np.stack(np.meshgrid(
                v.x0 + np.linspace(0.0, v.fov, 9), v.y0 + np.linspace(0.0, v.fov, 9)), axis=-1).reshape(-1, 2)
            reach = float(np.abs(self._displacement(probe)).max()) * v.scale
            pad = 16 * (int(1.15 * reach + 4.0) // 16 + 1)
            wide = v._replace(
                x0=v.x0 - pad / v.scale, y0=v.y0 - pad / v.scale, fov=v.fov + 2 * pad / v.scale,
                h=v.h + 2 * pad, w=v.w + 2 * pad,
            )
            hit = (pad, self._draw_base(wide, what))
            while len(self._base_cache) >= 6:
                self._base_cache.pop(next(iter(self._base_cache)))
            self._base_cache[key] = hit
        pad, img = hit
        if self._flaccid <= 0.0:
            return img[pad:-pad, pad:-pad]
        mx, my = self._slack_pixels(v, pad)
        return cv2.remap(img, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def _draw_base(self, v: _View, what: str) -> np.ndarray:
        """Walls of both layers and the dirt on them, in the turgid leaf."""
        if what == "log":
            out = self._wall_field(v, 0, "log") + self._wall_field(v, 1, "log")
            for patch, x, y, z, rad, ang, gain in self._debris:
                optics.stamp_patch(
                    out, patch, v.scale, v.x0, v.y0, x, y, rad, ang, math.hypot(v.blur(z), v.psf), gain,
                )
            return out
        sharp = self._wall_field(v, 0, what) + 0.30 * self._wall_field(v, 1, what)
        # Plant fibres and detritus in the mount take up the dye as well
        dirt = np.zeros((v.h, v.w, 3), np.float32)
        for patch, x, y, z, rad, ang, gain in self._debris:
            if rad < 24.0 or patch[64, :, 0].max() > 0.05:
                optics.stamp_patch(
                    dirt, patch, v.scale, v.x0, v.y0, x, y, rad, ang, math.hypot(v.blur(z), v.psf), gain,
                )
        sharp += 1.1 * np.clip(-dirt[..., 0], 0.0, 0.45)
        haze = cv2.resize(cv2.GaussianBlur(
            cv2.resize(sharp, (v.w // 8, v.h // 8), interpolation=cv2.INTER_AREA), (0, 0), 1.0 + 1.1 * v.scale,
        ), (v.w, v.h), interpolation=cv2.INTER_LINEAR)
        return sharp + 0.14 * haze

    def _illumination(self, v: _View) -> np.ndarray:
        """Lamp colour, uneven Koehler field and the dust that stays on the optics."""
        if self._illum is not None and self._illum.shape[:2] == (v.h, v.w):
            return self._illum
        rng = np.random.default_rng(self._seed + 77)
        yy, xx = np.mgrid[0:v.h, 0:v.w].astype(np.float32)
        u, t = xx / v.w - 0.5, yy / v.h - 0.5
        cx, cy = rng.uniform(-0.10, 0.10, 2)
        field = 1.0 - 0.30 * ((u - cx) ** 2 + (t - cy) ** 2) + 0.030 * (u * math.cos(cx * 40) + t * math.sin(cx * 40))
        for _ in range(int(rng.integers(6, 10))):
            px, py = rng.uniform(0.0, v.w), rng.uniform(0.0, v.h)
            r, soft, a = rng.uniform(5.0, 22.0), rng.uniform(2.5, 6.0), rng.uniform(0.006, 0.022)
            d = np.hypot(xx - px, (yy - py) * rng.uniform(0.9, 1.1))
            disc = 0.5 - 0.5 * np.tanh(0.5 * (d - r) / soft)
            ring = np.exp(-((d - r) / (0.8 * soft)) ** 2)
            field -= a * (0.55 * disc + 0.7 * ring)
        lamp = np.array([243.0, 243.0, 229.0], dtype=np.float32)
        tint = np.stack([1.0 + 0.012 * u, np.ones_like(u), 1.0 - 0.020 * u + 0.012 * t], axis=-1)
        self._illum = (field[..., None] * tint * lamp).astype(np.float32)
        return self._illum

    def _epi_field(self, v: _View) -> np.ndarray:
        """Excitation falls off towards the corners, never quite centred."""
        rng = np.random.default_rng(self._seed + 78)
        cx, cy = rng.uniform(-0.08, 0.08, 2)
        u = (np.arange(v.w, dtype=np.float32) + 0.5) / v.w - 0.5 - np.float32(cx)
        t = (np.arange(v.h, dtype=np.float32) + 0.5) / v.h - 0.5 - np.float32(cy)
        return 1.04 - 0.52 * (u[None, :] ** 2 + t[:, None] ** 2)

    # ──────────────────────────────────────────────────────────────────
    # Living contents
    # ──────────────────────────────────────────────────────────────────

    def _draw_bodies(self, v: _View, psf: float, amps, lens_gain: float) -> tuple[np.ndarray, np.ndarray]:
        """Draw all lens-shaped organelles of both layers.

        ``amps(sheet, layer)`` returns the density and refraction weight per body.
        """
        bank, offs = optics.sprite_bank()
        buffers = [
            (np.zeros((v.h // k, v.w // k), np.float32), np.zeros((v.h // k, v.w // k), np.float32)) for k in (1, 2, 4, 8)
        ]
        limits = ((0.0, 2.0), (1.0, 2.0), (1.0, 2.0), (1.0, 1e9))
        for layer, sh in enumerate((self.upper, self.lower)):
            amp_od, amp_g = amps(sh, layer)
            xy = self._to_world(sh.pos[:, :2])
            m = 40.0
            seen = (
                (xy[:, 0] > v.x0 - m) & (xy[:, 0] < v.x0 + v.fov + m)
                & (xy[:, 1] > v.y0 - m) & (xy[:, 1] < v.y0 + v.fov + m)
                & ((amp_od != 0.0) | (amp_g != 0.0))
            )
            shape = np.where(
                sh.is_nucleus, optics.N_CHLORO_SHAPES + sh.shape_id % optics.N_NUCLEUS_SHAPES,
                sh.shape_id % optics.N_CHLORO_SHAPES,
            )
            height = sh.z0[sh.cell] + sh.pos[:, 2]
            args = (
                np.ascontiguousarray(xy[seen], dtype=np.float64), height[seen], sh.rad[seen], sh.thk[seen],
                sh.nrm3[seen], sh.psi[seen], sh.strain[seen], shape[seen], amp_od[seen], amp_g[seen],
            )
            for (od, g), k, (lo, hi) in zip(buffers, (1, 2, 4, 8), limits):
                optics.splat_discs(
                    od, g, v.scale / k, v.x0, v.y0, *args, v.focus, psf, v.spread, v.dof, lens_gain,
                    lo, hi, bank, offs, optics._LEVEL_BLUR, optics._LEVEL_SIZE, optics._LEVEL_EXT,
                )
        for i in (3, 2, 1):
            for fine, coarse in zip(buffers[i - 1], buffers[i]):
                if coarse.any():
                    fine += cv2.resize(coarse, fine.shape[::-1], interpolation=cv2.INTER_LINEAR)
        return buffers[0]

    def _nucleoli(self, sh: LivingSheet) -> tuple[np.ndarray, np.ndarray]:
        """Nucleolus positions: they turn with the nucleus and leave its mid-plane."""
        n = sh.off[:-1]
        c, s = np.cos(sh.psi[n]), np.sin(sh.psi[n])
        o = sh.nucleolus * sh.rad[n][:, None]
        squeeze = np.sqrt(1.0 - 0.75 * (sh.nrm3[n, 0] ** 2 + sh.nrm3[n, 1] ** 2))
        xyz = np.column_stack((
            sh.pos[n, 0] + squeeze * (c * o[:, 0] - s * o[:, 1]),
            sh.pos[n, 1] + squeeze * (s * o[:, 0] + c * o[:, 1]),
            sh.z0 + sh.pos[n, 2] + o[:, 2],
        ))
        xyz[:, :2] = self._to_world(xyz[:, :2])
        return xyz, 0.42 * sh.rad[n]

    def _rod_dots(self) -> np.ndarray:
        """Each surface bacterium is drawn as three overlapping spots."""
        r = self._rods
        a = r[:, 2] + 0.18 * self._rod_ou[:, 2]
        xy = self._to_world(r[:, :2]) + 0.22 * self._rod_ou[:, :2]
        d = np.column_stack((np.cos(a), np.sin(a)))
        pts = np.concatenate([xy + t * d for t in (-0.85, 0.0, 0.85)])
        return np.column_stack((pts, np.full(len(pts), _Z_SURFACE)))

    def _draw_membranes(self, v: _View, sh: LivingSheet, g: np.ndarray, stain: np.ndarray | None) -> None:
        """Strands through the vacuole, detached membranes and Hechtian strands."""
        blur = v.blur(float(sh.z0.mean()) + 3.0)
        psf = math.hypot(v.psf, blur)
        # Out-of-focus lines are wide and smooth: draw them on a coarser grid
        k_px = 1 << int(np.clip(math.log2(max(psf * v.scale, 1.0)), 0, 3))
        full = v
        v = v._replace(scale=v.scale / k_px, h=v.h // k_px, w=v.w // k_px)
        dark = np.zeros((v.h, v.w), np.float32)
        light = np.zeros_like(dark)

        def width(base: float) -> float:
            return math.hypot(base, psf)

        # Transvacuolar strands
        cells, slots = np.nonzero(sh.s_str > 0.03)
        if len(cells):
            q = np.linspace(0.0, 1.0, 13)
            geo = sh.s_geo[cells, slots]
            pts = (
                ((1 - q) ** 2)[None, :, None] * geo[:, None, 0, :2]
                + (2 * q * (1 - q))[None, :, None] * geo[:, None, 1, :2]
                + (q ** 2)[None, :, None] * geo[:, None, 2, :2]
            )
            pts = self._to_world(pts).astype(np.float64)
            amp = np.repeat(0.105 * sh.s_str[cells, slots] * 0.55 / width(0.55), 12)
            optics.splat_lines(
                dark, v.scale, v.x0, v.y0, pts[:, :-1].reshape(-1, 2), pts[:, 1:].reshape(-1, 2),
                amp, amp, np.full(len(amp), width(0.55)),
            )

        gap = sh.membrane_gap()
        mid = sh.p.mean(axis=1)
        near = np.all((mid > [v.x0 - 110.0, v.y0 - 110.0]) & (mid < [v.x0 + v.fov + 110.0, v.y0 + v.fov + 110.0]), axis=1)
        loose = np.where((gap.max(axis=1) > 0.25) & near)[0]
        if len(loose):
            k = 1 if v.scale < 0.8 else (2 if v.scale < 1.5 else 3)
            line = self._to_world(smooth_dense(sh.p[loose], k)).astype(np.float64)
            inner = self._to_world(smooth_dense(sh.p[loose] + 1.5 * sh.pn[loose], k)).astype(np.float64)
            free = _smoothstep((gap[loose] - 0.3) / 2.6)
            amp = np.repeat(free, k, axis=1).reshape(-1)
            if psf * full.scale > 2.0 and k < 3:
                # Seen out of focus every second vertex is plenty
                line, inner, amp = line[:, ::2], inner[:, ::2], amp[::2]
            bright = np.zeros_like(dark)
            a, b = line.reshape(-1, 2), np.roll(line, -1, axis=1).reshape(-1, 2)
            s = width(0.50)
            optics.splat_lines(dark, v.scale, v.x0, v.y0, a, b, 0.36 * amp * 0.5 / s, 0.36 * amp * 0.5 / s, np.full(len(a), s))
            # The film of cytoplasm under the membrane is broad: coarse grid again
            kb = 1 << int(np.clip(math.log2(max(width(2.6) * v.scale / 1.3, 1.0)), 0, 3))
            body = np.zeros((v.h // kb, v.w // kb), np.float32)
            every = max(1, line.shape[1] // 60)
            film = line[:, ::every]
            optics.splat_lines(
                body, v.scale / kb, v.x0, v.y0, film.reshape(-1, 2), np.roll(film, -1, axis=1).reshape(-1, 2),
                0.075 * amp[::every], 0.075 * amp[::every], np.full(len(amp[::every]), width(2.6)),
            )
            body = cv2.resize(body, (v.w, v.h), interpolation=cv2.INTER_LINEAR)
            a, b = inner.reshape(-1, 2), np.roll(inner, -1, axis=1).reshape(-1, 2)
            s = width(0.6)
            optics.splat_lines(bright, v.scale, v.x0, v.y0, a, b, 0.16 * amp * 0.6 / s, 0.16 * amp * 0.6 / s, np.full(len(a), s))

            # Hechtian strands from the old attachment sites to the membrane
            c = loose[:, None]
            site = sh.h_site[loose]
            p0, p1 = sh.wall[c, site], sh.p[c, site]
            ln = np.linalg.norm(p1 - p0, axis=2)
            amp_h = (0.115 * sh.h_ok[loose] * _smoothstep((ln - 0.8) / 2.5)).reshape(-1)
            sag = 0.05 * sh.h_wave[loose][..., None] * np.stack((-(p1 - p0)[..., 1], (p1 - p0)[..., 0]), axis=-1)
            mid = self._to_world(0.5 * (p0 + p1) + sag).reshape(-1, 2).astype(np.float64)
            p0, p1 = (self._to_world(p).reshape(-1, 2).astype(np.float64) for p in (p0, p1))
            s = width(0.26)
            sg = np.full(len(p0), s)
            amp_h = amp_h * 0.5 / s
            optics.splat_lines(dark, v.scale, v.x0, v.y0, p0, mid, amp_h, 0.8 * amp_h, sg)
            optics.splat_lines(dark, v.scale, v.x0, v.y0, mid, p1, 0.8 * amp_h, amp_h, sg)

            # The shrunken protoplast is denser than the solution around it
            mask = np.zeros((v.h, v.w), np.uint8)
            org = np.array([v.x0, v.y0])
            for i, ln_i in enumerate(line):
                q = np.round(((ln_i - org) * v.scale - 0.5) * 16.0).astype(np.int32)
                cv2.fillPoly(mask, [q], int(255 * free[i].mean()), cv2.LINE_AA, 4)
            fill = mask.astype(np.float32) * np.float32(1.0 / 255.0)
            if psf * v.scale > 1.0:
                fill = cv2.GaussianBlur(fill, (0, 0), min(psf * v.scale, 8.0))
            light += bright - body * fill * 1.6 - 0.045 * fill
            if stain is not None:
                stain += 0.22 * (fill if k_px == 1 else cv2.resize(fill, (full.w, full.h), interpolation=cv2.INTER_LINEAR))
        light -= dark
        g += light if k_px == 1 else cv2.resize(light, (full.w, full.h), interpolation=cv2.INTER_LINEAR)

    # ──────────────────────────────────────────────────────────────────
    # Channels
    # ──────────────────────────────────────────────────────────────────

    def _transmitted_layers(self, v: _View):
        """``(static log field, od, g, stain or None)`` for transmitted light."""
        def amps(sh, layer):
            alive = sh.alive[sh.cell]
            chl = np.where(sh.is_nucleus, 0.0, sh.pigment * np.where(alive, 1.0, 0.45))
            ref = np.where(sh.is_nucleus, 0.42, np.where(alive, 0.38, 0.42) * sh.outline)
            return chl, ref

        def pigment(sh, layer):
            dead = ~sh.alive[sh.cell]
            return np.where(dead, 0.75, 0.0) + np.where(sh.is_nucleus & dyed, 0.75, 0.0), np.zeros(len(dead))

        od, g = self._draw_bodies(v, v.psf, amps, lens_gain=0.55)
        dyed = self._dye is not _LIVING
        dead = self._upper_leaf.centre[~self.upper.alive]
        near = np.all((dead > [v.x0 - 130.0, v.y0 - 130.0]) & (dead < [v.x0 + v.fov + 130.0, v.y0 + v.fov + 130.0]), axis=1)
        stain = None
        if dyed or near.any():
            stain, _ = self._draw_bodies(v, v.psf, pigment, 0.0)
        for sh in (self.upper, self.lower):
            gr = sh.granules
            xyz = gr[:, :3].copy()
            xyz[:, 2] += sh.z0[sh.g_cell]
            xyz[:, :2] = self._to_world(xyz[:, :2])
            vac = sh.g_path == -2
            amp = np.where(vac, -0.42, -0.24) * gr[:, 3]
            optics.splat_dots(g, v.scale, v.x0, v.y0, xyz, 1.25 * sh.g_size, amp, v.focus, v.psf, v.spread, v.dof)
            nx, nr = self._nucleoli(sh)
            optics.splat_dots(g, v.scale, v.x0, v.y0, nx, nr, np.full(len(nr), -0.13), v.focus, v.psf, v.spread, v.dof)
            if dyed:
                optics.splat_dots(stain, v.scale, v.x0, v.y0, nx, nr, np.full(len(nr), 0.5), v.focus, v.psf, v.spread, v.dof)
        self._draw_membranes(v, self.upper, g, stain if dyed else None)
        self._draw_membranes(v, self.lower, g, stain if dyed else None)
        rods = self._rod_dots()
        optics.splat_dots(
            g, v.scale, v.x0, v.y0, rods, np.full(len(rods), 0.85), np.full(len(rods), -0.26),
            v.focus, v.psf, v.spread, v.dof,
        )
        base = self._base(v, "log")
        base = base.copy()
        self._stamp_boat(v, base)
        return base, od, g, stain

    def _stamp_boat(self, v: _View, out: np.ndarray, gain: float = 1.0) -> None:
        x, y, ang, _ = self._boat
        optics.stamp_patch(
            out, self._boat_patch, v.scale, v.x0, v.y0, x, y, 15.0, ang,
            math.hypot(v.blur(_Z_SURFACE + 1.5), v.psf), gain,
        )

    def _render_brightfield(self, v: _View) -> np.ndarray:
        base, od, g, stain = self._transmitted_layers(v)
        out = np.empty((v.h, v.w, 3), np.uint8)
        optics.compose_transmitted(
            out, base, self._illumination(v), od, g, stain if stain is not None else od, stain is not None,
            np.array(self._dye.chlorophyll), np.array(self._dye.protoplasm), np.array([1.06, 1.0, 0.92]),
            optics.EXP_TABLE,
        )
        # Lateral colour of a teaching objective: red and blue are magnified differently
        for c, m in ((0, 1.0011), (2, 0.9987)):
            t = np.array([[m, 0.0, 0.5 * v.w * (1.0 - m)], [0.0, m, 0.5 * v.h * (1.0 - m)]])
            out[..., c] = cv2.warpAffine(out[..., c], t, (v.w, v.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out

    def _render_chlorophyll(self, v: _View) -> np.ndarray:
        """Red autofluorescence: brightest where light crosses most thylakoids."""
        def amps(sh, layer):
            alive = sh.alive[sh.cell]
            a = np.where(sh.is_nucleus, 0.0, sh.pigment ** 1.5 * np.where(alive, 1.0, 0.22)) * (1.0, 0.55)[layer]
            return a, np.zeros(len(a))

        od, _ = self._draw_bodies(v, 1.25 * v.psf + 0.05, amps, 0.0)
        algae = np.zeros((v.h, v.w, 3), np.float32)
        self._stamp_boat(v, algae, -1.0)
        od += np.maximum(algae[..., 2] - 0.42 * algae[..., 0], 0.0) * 0.9
        haze = cv2.resize(cv2.GaussianBlur(
            cv2.resize(od, (v.w // 8, v.h // 8), interpolation=cv2.INTER_AREA), (0, 0), 1.0 + 1.2 * v.scale,
        ), (v.w, v.h), interpolation=cv2.INTER_LINEAR)
        sig = (158.0 * od + 15.0 * haze) * self._epi_field(v)
        return 250.0 * (1.0 - np.exp(-sig / 250.0)) + 1.0

    def _render_dapi(self, v: _View) -> np.ndarray:
        """Nuclei, plus the faint company they keep: chloroplast nucleoids, wall
        autofluorescence and the bacteria on the leaf surface."""
        def amps(sh, layer):
            alive = sh.alive[sh.cell]
            a = np.where(sh.is_nucleus, 2.4 * np.where(alive, 1.0, 1.35), 0.055) * (1.0, 0.62)[layer]
            return a, np.zeros(len(a))

        od, _ = self._draw_bodies(v, 1.2 * v.psf + 0.05, amps, 0.0)
        # A nucleus gets brighter edge-on in proportion to its depth; damp that
        for sh, k in ((self.upper, 1.0), (self.lower, 0.62)):
            nx, nr = self._nucleoli(sh)
            optics.splat_dots(od, v.scale, v.x0, v.y0, nx, nr, np.full(len(nr), -1.55 * k), v.focus, v.psf, v.spread, v.dof)
        rods = self._rod_dots()
        optics.splat_dots(
            od, v.scale, v.x0, v.y0, rods, np.full(len(rods), 0.8), np.full(len(rods), 0.34),
            v.focus, v.psf, v.spread, v.dof,
        )
        walls = self._base(v, "cellulose")
        haze = cv2.resize(cv2.GaussianBlur(
            cv2.resize(od, (v.w // 8, v.h // 8), interpolation=cv2.INTER_AREA), (0, 0), 1.0 + 1.0 * v.scale,
        ), (v.w, v.h), interpolation=cv2.INTER_LINEAR)
        sig = (56.0 * np.maximum(od, 0.0) + 12.0 * haze + 8.0 * walls) * self._epi_field(v)
        return 250.0 * (1.0 - np.exp(-sig / 250.0)) + 0.6

    def _render_calcofluor(self, v: _View) -> np.ndarray:
        sig = 215.0 * self._base(v, "cellulose") * self._epi_field(v)
        return 250.0 * (1.0 - np.exp(-sig / 250.0))

    # ──────────────────────────────────────────────────────────────────
    # SimBase template
    # ──────────────────────────────────────────────────────────────────

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Clean (noise-free) RGB viewport frame of the active channel."""
        if mode in self._extra_channels:
            self._direct_viewport_flag = False
            extra = self._extra_channels[mode].get("image")
            if extra is not None:
                return cv2.cvtColor(extra, cv2.COLOR_GRAY2RGB) if extra.ndim == 2 else extra
            mode = 0
        self._direct_viewport_flag = True
        v = self._view()
        key = (int(mode), self._view_key(v), self._state_id, self.staining)
        hit = self._viewport_cache.get(int(mode))
        if hit is not None and hit[0] == key:
            return hit[1]
        if mode == 0:
            img = self._render_brightfield(v)
        else:
            field = {1: self._render_dapi, 2: self._render_calcofluor, 3: self._render_chlorophyll}[mode](v)
            gray = (np.clip(field, 0.0, 255.0) + 0.5).astype(np.uint8)
            img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        self._viewport_cache[int(mode)] = (key, img)
        return img

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Frames are rendered in viewport space already."""
        return full if self._direct_viewport_flag else super()._crop_fov(full)

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Every object already carries the blur of its own depth."""
        return img if self._direct_viewport_flag else super()._apply_defocus(img)

    def _effective_modular_defocus_um(self) -> float:
        """Focus is part of the rendered fields; the rig must not blur again."""
        return 0.0

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        gain = max(0.0, min(intensity * 0.02 * exposure, 2.0))
        return viewport if abs(gain - 1.0) < 1e-4 else cv2.convertScaleAbs(viewport, alpha=gain)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Sensor: photon noise, read noise, a few warm pixels.  Returns RGB."""
        img = viewport if viewport.ndim == 3 else cv2.cvtColor(viewport, cv2.COLOR_GRAY2RGB)
        n = img.shape[0] * img.shape[1]
        exposure = float(getattr(self, "_current_exposure", 50.0))
        grain = 1.0 / math.sqrt(max(exposure / 50.0, 0.15))
        if len(self._noise_pool) < 2 * n:
            self._noise_pool = self._noise_rng.standard_normal(4 * n, dtype=np.float32)
        starts = self._noise_rng.integers(0, len(self._noise_pool) - n, 4)
        if self.mode == 0:
            out = np.array(img, dtype=np.uint8, order="C")
            optics.add_camera_noise(out, self._noise_pool, starts, 1.0, 0.016 * grain * grain, 0.62)
            return out
        gray = cv2.add(img[:, :, 0], 4.0)
        idx, amp = hot_pixels(gray.shape, seed=self._seed + 202609 + gray.shape[0])
        flat = gray.reshape(-1)
        flat[idx] = np.clip(flat[idx] + amp * 0.4 * exposure / 50.0, 0, 255).astype(np.uint8)
        one = np.ascontiguousarray(gray)[:, :, None]
        optics.add_camera_noise(one, self._noise_pool, starts, 1.5, 0.075 * grain * grain, 0.0)
        return cv2.cvtColor(one[:, :, 0], cv2.COLOR_GRAY2RGB)

    # ── Modular rig hooks ────────────────────────────────────────────

    def _spectral_state_key(self) -> tuple:
        return super()._spectral_state_key() + (self._state_id,)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        img = self._render_for_mode(mode_id)
        return (img[:, :, 0] if img.ndim == 3 else img).astype(np.float32)

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Optical path, absorption and colour of the leaf for the rig's condenser."""
        v = self._view()
        key = (self._view_key(v), self._state_id, self.staining)
        if self._tx_fields_cache is not None and self._tx_fields_cache[0] == key:
            return self._tx_fields_cache[1]
        base, od, g, stain = self._transmitted_layers(v)
        # The flat cell faces are smooth and clear: only walls on edge retard light
        walls = np.clip(self._base(v, "cellulose") - 0.17, 0.0, 1.1)
        plastids = np.minimum(od, 2.5)
        opd = 0.52 * walls + 0.26 * plastids - 0.40 * np.clip(g, -1.0, 0.4)
        # In dark field edges and small grains glow, not whole bodies
        scatter = 0.05 * walls + 0.03 * plastids + 0.22 * np.clip(-g - 0.04, 0.0, 1.0)
        absorb = 0.04 * walls + 0.06 * plastids
        dye = od[..., None] * np.array(self._dye.chlorophyll, np.float32) - base - 0.8 * g[..., None]
        if stain is not None:
            dye = dye + stain[..., None] * np.array(self._dye.protoplasm, np.float32)
        field = OpticalPathField(
            opd=np.clip(opd, 0.0, 1.85).astype(np.float32),
            absorb=absorb.astype(np.float32),
            scatter=np.clip(scatter, 0.0, 1.6).astype(np.float32),
            rgb_absorb=np.clip(dye / 0.85, 0.0, 4.5).astype(np.float32),
            scale=float(v.scale),
        )
        self._tx_fields_cache = (key, field)
        return field

    # ──────────────────────────────────────────────────────────────────
    # Perfusion and time
    # ──────────────────────────────────────────────────────────────────

    def _sync_perfusion_device(self) -> float:
        """Read the pump; returns how fast the solution is exchanged."""
        perf = self.state_devices.get("Perfusion")
        if not isinstance(perf, dict):
            return 1.0
        label = str(perf.get("label") or perf.get("Label") or "Off")
        low, before = label.lower(), (self._perfusion_prev_label or "").lower()
        self._perfusion_prev_label = label
        if low == "fix":
            self._fixed = True
            return 0.0
        if before == "fix":
            self._fixed = False
        if low in ("drug", "drug_b"):
            self._plasmolysis_target = 0.90 if low == "drug" else 0.72
            return 1.0
        if low == "wash":
            self._plasmolysis_target = 0.0
            return 1.55
        if before in ("drug", "drug_b", "wash"):
            self._plasmolysis_target = 0.0
        return 1.0

    def apply_salt(self, concentration: float = 0.5):
        """Apply hypertonic salt solution to induce plasmolysis.

        Args:
            concentration: NaCl concentration (0.0 = water, 1.0 = saturated).
                          Plasmolysis onset at ~0.3, full at ~0.8.
        """
        self._plasmolysis_target = min(1.0, max(0.0, (concentration - 0.2) / 0.6))

    def apply_water(self):
        """Wash with distilled water to reverse plasmolysis (deplasmolysis)."""
        self._plasmolysis_target = 0.0

    def step(self, dt: float = 1.0):
        """Advance the living leaf by ``dt`` seconds."""
        self._accumulate_z_drift(dt)
        exchange = self._sync_perfusion_device()
        dt = float(dt)
        if dt <= 0.0:
            return
        # A fixative stops life within a second; it does not stop it dead
        goal, tau = (0.0, 0.35) if self._fixed else (1.0, 0.8)
        decay = math.exp(-dt / tau)
        lived = goal * dt + (self._tempo - goal) * tau * (1.0 - decay)
        self._tempo = goal + (self._tempo - goal) * decay
        if self._fixed and self._tempo < 1e-3:
            self._tempo = 0.0
            return
        if not self._fixed:
            self._stream_time += dt * (1.0 - 0.72 * self._plasmolysis_level)
            target = self._plasmolysis_target
            # Solution exchange, then water leaving the cells: two first-order steps
            k1, k2 = exchange / 2.6, exchange / 5.2
            a, b = self._level_stage - target, self._plasmolysis_level - target
            e1, e2 = math.exp(-k1 * dt), math.exp(-k2 * dt)
            self._level_stage = target + a * e1
            self._plasmolysis_level = target + b * e2 + a * k2 / (k1 - k2) * (e2 - e1)
            if target == 0.0 and self._plasmolysis_level < 1e-4:
                self._plasmolysis_level = 0.0
            self._bath = target
        warmth = 1.0
        if "Temperature" in self.state_devices:
            warmth = self._temp_q10_factor(q10=1.8, t_ref=22.0, heat_cutoff=38.0, cold_cutoff=2.0)
        for sheet in (self.upper, self.lower):
            sheet.step(lived, self._bath, max(exchange, 0.2), warmth)
        slack = float(np.mean(self.upper.level[self.upper.alive]))
        self._flaccid = float(_smoothstep(slack / 0.45)) if slack > 2e-3 else 0.0
        self._step_epiphytes(lived)
        self._state_id += 1

    def _step_epiphytes(self, dt: float) -> None:
        r = self.rng
        e = math.exp(-dt / 0.6)
        self._rod_ou = e * self._rod_ou + math.sqrt(1.0 - e * e) * r.standard_normal(self._rod_ou.shape)
        n = max(1, int(math.ceil(dt / 0.25)))
        h = dt / n
        x, y, ang, speed = self._boat
        c = 0.5 * self.width
        for _ in range(n):
            e = math.exp(-h / 9.0)
            self._boat_ou = e * self._boat_ou + math.sqrt(1.0 - e * e) * r.standard_normal(2)
            want = 5.5 * math.tanh(1.8 * self._boat_ou[0])
            speed += (want - speed) * (1.0 - math.exp(-h / 1.2))
            turn = 0.012 * self._boat_ou[1] * speed
            # Near the rim of the world it curves back towards the middle
            dx, dy = c - x, c - y
            dist = math.hypot(dx, dy)
            if dist > 0.36 * self.width:
                cross = math.cos(ang) * dy - math.sin(ang) * dx
                ahead = (math.cos(ang) * dx + math.sin(ang) * dy) * (1.0 if speed >= 0.0 else -1.0)
                turn += 0.035 * abs(speed) * (cross / dist if ahead > 0.0 else math.copysign(1.0, cross))
            ang += h * turn
            x += h * speed * math.cos(ang)
            y += h * speed * math.sin(ang)
        self._boat = np.array([x, y, ang, speed])

    def update(self, dt: float = 0.016):
        pass

    def reset(self, seed: int | None = None):
        if seed is not None:
            self._build_specimen(int(seed))

    # ──────────────────────────────────────────────────────────────────
    # Ground truth
    # ──────────────────────────────────────────────────────────────────

    def get_ground_truth(self) -> dict:
        """What is really in the field of view (upper, in-focus cell layer)."""
        v = self._view()
        leaf, sh = self._upper_leaf, self.upper
        centre = self._to_world(leaf.centre)
        xy = self._to_world(sh.pos[:, :2])

        def inside(p):
            return (p[:, 0] >= v.x0) & (p[:, 0] <= v.x0 + v.fov) & (p[:, 1] >= v.y0) & (p[:, 1] <= v.y0 + v.fov)

        seen = np.where(inside(centre))[0]
        plast = inside(xy) & ~sh.is_nucleus
        fill = sh.fill_fraction()
        nuc = xy[sh.off[:-1]]
        return {
            "n_cells_total": self.n_cells,
            "n_cells_visible": int(len(seen)),
            "n_chloroplasts_visible": int(plast.sum()),
            "mean_cell_length": float(leaf.length[seen].mean()) if len(seen) else 0.0,
            "mean_cell_width": float(leaf.width[seen].mean()) if len(seen) else 0.0,
            "wall_thickness": self.wall_thickness,
            "staining": self.staining,
            "tissue_angle": self._tissue_angle,
            "plasmolysis_level": round(self._plasmolysis_level, 3),
            "stream_time": round(self._stream_time, 3),
            "cell_positions": [
                {
                    "x": float(centre[i, 0]),
                    "y": float(centre[i, 1]),
                    "nuc_x": float(nuc[i, 0]),
                    "nuc_y": float(nuc[i, 1]),
                    "length": float(leaf.length[i]),
                    "width": float(leaf.width[i]),
                    "n_chloroplasts": int(sh.n_chloro[i]),
                    "alive": bool(sh.alive[i]),
                    "protoplast_area_fraction": float(fill[i]),
                    "streaming_speed": float(sh.speed[i] * sh.vigour[i]),
                }
                for i in seen
            ],
        }

    def get_label_mask(self, what: str = "cells") -> np.ndarray:
        """Viewport-sized ``int32`` label image of the upper layer.

        ``what`` is ``"cells"`` (space inside the walls), ``"protoplasts"`` (living
        contents, smaller during plasmolysis) or ``"nuclei"``.
        """
        v = self._view()
        sh = self.upper
        out = np.zeros((v.h, v.w), np.int32)
        org = np.array([v.x0, v.y0])
        if what == "nuclei":
            n = sh.off[:-1]
            t = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
            m2 = sh.nrm3[n, 0] ** 2 + sh.nrm3[n, 1] ** 2
            short = np.sqrt(sh.rad[n] ** 2 * (1.0 - m2) + sh.thk[n] ** 2 * m2)
            a = np.arctan2(sh.nrm3[n, 1], sh.nrm3[n, 0])
            ex, ey = short[:, None] * np.cos(t), sh.rad[n][:, None] * np.sin(t)
            c, s = np.cos(a)[:, None], np.sin(a)[:, None]
            polys = np.stack((sh.pos[n, 0:1] + c * ex - s * ey, sh.pos[n, 1:2] + s * ex + c * ey), axis=-1)
        elif what in ("cells", "protoplasts"):
            polys = np.stack([smooth_dense(p, 3) for p in (sh.wall if what == "cells" else sh.p)])
        else:
            raise ValueError(f"unknown mask {what!r}; expected 'cells', 'protoplasts' or 'nuclei'")
        for i, poly in enumerate(self._to_world(polys)):
            cv2.fillPoly(out, [np.round(((poly - org) * v.scale - 0.5) * 16.0).astype(np.int32)], i + 1, cv2.LINE_8, 4)
        return out

    def add_channel(self, channel_id, name, filter_label, led_label, image=None):
        self._extra_channels[channel_id] = {
            "name": name,
            "filter": filter_label,
            "led": led_label,
            "image": image,
        }
