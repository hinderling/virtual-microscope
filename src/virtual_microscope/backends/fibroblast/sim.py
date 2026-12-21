"""Fibroblast simulator with realistic adherent morphology and subcellular structure.

Models primary / NIH-3T3 adherent fibroblasts on glass in:
  - Phase-contrast brightfield (mode 0): 3D perinuclear optical thickness dome
    thinning into translucent ruffling lamellipodia, concave catenary cell
    margins under cortical tension, refractive phase halo strongest at thicker
    concave flanks and faint at thin lamellipodia, translucent oval nuclei with
    dark nucleoli, perinuclear organelle granularity, subtle stress-fiber
    streaks, and substrate debris.
  - DAPI nuclei (mode 1): organically textured lens-domed oval nuclei with
    chromatin mottling, bright heterochromatin chromocenters, dark nucleolar
    voids matching phase contrast, and per-cell expression variation.
  - Phalloidin F-actin (mode 2): organically mottled cytoplasmic actin pool
    with subtle nuclear exclusion shadow, concave cortical actin cables along
    inward-bowing margins, coherent curving sheaves of ventral and dorsal
    stress fibers anchored at elongated focal-adhesion plaques near adhesion
    tips, perinuclear actin cap, transverse arcs, feathered leading-edge
    lamellipodium ruffles, and subtle widefield optical glow.

Renders directly into camera pixels at the active objective magnification
(10x, 20x, 40x, 100x) with cached periodic Fourier noise tiles and fast
pyramid Gaussian blurs for crisp multi-scale detail and low frame latency.

World scale: ~1 pixel = 1 µm. Typical spread fibroblast ~90–140 µm long.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


# ---------------------------------------------------------------------------
# Fast pyramid Gaussian blur & cached periodic Fourier noise tiles
# ---------------------------------------------------------------------------

def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for float32 2D images at any sigma.

    Uses power-of-two INTER_AREA downsampling for large sigmas so runtime
    stays nearly constant instead of scaling with kernel radius.
    """
    if sigma <= 0.3:
        return img
    if sigma < 3.5:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(math.log2(sigma / 1.8))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


_TEX_UM = 128.0
_TEX_PX_PER_UM = 4.0
_BASE_TILES: tuple[np.ndarray, np.ndarray] | None = None
_SCALED_TILE_CACHE: dict[tuple[str, float], np.ndarray] = {}


def _get_base_tiles() -> tuple[np.ndarray, np.ndarray]:
    """Generate two tileable periodic Gaussian-filtered noise fields once.

    Returns (fine_tile, med_tile) at _TEX_PX_PER_UM resolution, zero-mean
    unit-std float32:
      - fine_tile (~0.50 µm): crisp perinuclear granules, vesicles, fine chromatin
      - med_tile  (~2.0 µm):  chromatin domains, cytoplasmic actin mottling
    """
    global _BASE_TILES
    if _BASE_TILES is not None:
        return _BASE_TILES

    rng = np.random.default_rng(20260409)
    n = int(_TEX_UM * _TEX_PX_PER_UM)  # 512
    k = np.fft.fftfreq(n)
    k2 = k[:, None] ** 2 + k[None, :] ** 2

    def _make(sig_um: float) -> np.ndarray:
        sig_px = sig_um * _TEX_PX_PER_UM
        g = np.exp(-2.0 * (np.pi * sig_px) ** 2 * k2)
        white = rng.standard_normal((n, n))
        tile = np.real(np.fft.ifft2(np.fft.fft2(white) * g))
        tile = (tile - tile.mean()) / (tile.std() + 1e-8)
        return tile.astype(np.float32)

    _BASE_TILES = (_make(0.50), _make(2.0))
    return _BASE_TILES


def _get_tile(kind: str, scale: float) -> np.ndarray:
    """Return periodic noise tile resampled to `scale` px/µm (cached)."""
    key = (kind, round(scale, 3))
    tile = _SCALED_TILE_CACHE.get(key)
    if tile is not None:
        return tile
    fine, med = _get_base_tiles()
    src = fine if kind == "fine" else med
    n = max(16, int(round(_TEX_UM * scale)))
    interp = cv2.INTER_AREA if scale < _TEX_PX_PER_UM else cv2.INTER_LINEAR
    tile = cv2.resize(src, (n, n), interpolation=interp).astype(np.float32)
    _SCALED_TILE_CACHE[key] = tile
    return tile


# ---------------------------------------------------------------------------
# Fast OpticalPipeline subclass (100% API-compatible with SimBase)
# ---------------------------------------------------------------------------

class _FastOpticalPipeline(OpticalPipeline):
    """OpticalPipeline with cached cv2.remap chromatic shift and fast shot/read noise."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._remap_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def _apply_chromatic_lateral(self, img: np.ndarray, wavelength_nm: float) -> np.ndarray:
        if not self.chromatic_cfg or wavelength_nm <= 0:
            return img

        ref_wl = self.chromatic_cfg.get("reference_wavelength", 550)
        obj_type = self.chromatic_cfg.get("objective_type", "fluorite")
        lateral_coeff = self._LATERAL_COEFF.get(obj_type, 0.008)
        wl_diff = (wavelength_nm - ref_wl) / 100.0

        h, w = img.shape[:2]
        cx, cy = w * 0.5, h * 0.5
        corner_r = math.hypot(cx, cy)
        if corner_r * lateral_coeff * abs(wl_diff) < 0.2:
            return img

        key = (h, w, obj_type, round(wl_diff, 5))
        maps = self._remap_cache.get(key)
        if maps is None:
            y_grid, x_grid = np.mgrid[:h, :w].astype(np.float32)
            dx = x_grid - cx
            dy = y_grid - cy
            factor = float(lateral_coeff * wl_diff)
            map_x = (x_grid - factor * dx).astype(np.float32)
            map_y = (y_grid - factor * dy).astype(np.float32)
            maps = (map_x, map_y)
            self._remap_cache[key] = maps

        map_x, map_y = maps
        return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def _apply_noise(self, img: np.ndarray, exposure_ms: float = 50.0) -> np.ndarray:
        photon_scale = self.noise_cfg.get("photon_scale", 0)
        read_std = self.noise_cfg.get("read_std", 0)
        dark_current = self.noise_cfg.get("dark_current", 0)
        banding_std = self.noise_cfg.get("banding_std", 0)

        if photon_scale <= 0 and read_std <= 0 and dark_current <= 0 and banding_std <= 0:
            return img

        f = img.astype(np.float32)
        if dark_current > 0:
            f += float(dark_current * (exposure_ms / 100.0))

        if photon_scale > 0 or read_std > 0:
            if photon_scale > 0:
                eff_scale = float(photon_scale * max(exposure_ms / 50.0, 0.1))
                var = np.maximum(f, 0.0) * (1.0 / eff_scale) + float(read_std * read_std)
                std = np.sqrt(var)
            else:
                std = float(read_std)
            if f.ndim == 3:
                z = self.rng.standard_normal(f.shape[:2], dtype=np.float32)
                f += z[:, :, None] * std
            else:
                z = self.rng.standard_normal(f.shape, dtype=np.float32)
                f += z * std

        if banding_std > 0:
            row_offsets = self.rng.normal(0, banding_std, f.shape[0]).astype(np.float32)
            if f.ndim == 3:
                f += row_offsets[:, None, None]
            else:
                f += row_offsets[:, None]

        return np.clip(f, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Bezier & geometry helpers
# ---------------------------------------------------------------------------

def _quad_bezier(p0: np.ndarray, ctrl: np.ndarray, p1: np.ndarray,
                 u: np.ndarray) -> np.ndarray:
    """Evaluate quadratic Bezier curve at parameter array u in [0, 1]."""
    om = 1.0 - u
    return (om * om)[:, None] * p0 + (2.0 * om * u)[:, None] * ctrl + (u * u)[:, None] * p1


_U_ARC = np.linspace(0.0, 1.0, 16, dtype=np.float64)[1:-1]
_U_ARC_ENV = np.sin(_U_ARC * np.pi)  # 0 at endpoints, 1 at midpoint
_U_FIBER = np.linspace(0.0, 1.0, 13, dtype=np.float64)
_U_TIP_NARROW = np.linspace(-1.0, 1.0, 9, dtype=np.float64)
_U_TIP_LAM = np.linspace(-1.0, 1.0, 20, dtype=np.float64)
_NUC_ANGLES = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
_NUC_COS = np.cos(_NUC_ANGLES)
_NUC_SIN = np.sin(_NUC_ANGLES)
_POLAR_ANGLES = np.linspace(-np.pi, np.pi, 128, endpoint=False, dtype=np.float64)
_POLAR_COS = np.cos(_POLAR_ANGLES)
_POLAR_SIN = np.sin(_POLAR_ANGLES)


def _nematic_diff(a: float, b: float) -> float:
    """Smallest signed angular difference between axes a and b in [-pi/2, pi/2]."""
    d = a - b
    return 0.5 * math.atan2(math.sin(2.0 * d), math.cos(2.0 * d))


def _sample_contour_polar(
    pts_w: np.ndarray,
    lam_w: np.ndarray,
    cx: float,
    cy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a star-shaped closed world polygon & lamella weights on _POLAR_ANGLES."""
    dx = pts_w[:, 0] - cx
    dy = pts_w[:, 1] - cy
    ang = np.arctan2(dy, dx)
    rad = np.hypot(dx, dy)
    order = np.argsort(ang)
    ang = ang[order]
    rad = rad[order]
    lw = lam_w[order]
    # Remove any duplicate angles to keep np.interp strictly monotonic
    keep = np.concatenate(([True], np.diff(ang) > 1e-6))
    ang = ang[keep]
    rad = rad[keep]
    lw = lw[keep]
    ang_pad = np.concatenate(([ang[-1] - 2.0 * math.pi], ang, [ang[0] + 2.0 * math.pi]))
    rad_pad = np.concatenate(([rad[-1]], rad, [rad[0]]))
    lw_pad = np.concatenate(([lw[-1]], lw, [lw[0]]))
    r_grid = np.interp(_POLAR_ANGLES, ang_pad, rad_pad)
    l_grid = np.interp(_POLAR_ANGLES, ang_pad, lw_pad)
    return r_grid, l_grid


# ---------------------------------------------------------------------------
# FibroblastSim
# ---------------------------------------------------------------------------

class FibroblastSim(SimBase):
    """Virtual adherent fibroblast culture with realistic morphology and cytoskeleton."""

    continuous = True
    wellplate_expand_world: int = 1024

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling: 1.0x at nominal exposure=50, intensity=1."""
        scale = min(intensity * 0.02 * exposure, 2.0)
        if abs(scale - 1.0) < 1e-6:
            return viewport
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_cells: int = 8,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,           # DAPI
                ("TagGFP2(483/506)", "BLUE"): 2,      # phalloidin
            },
        )

        self._noise_rng = np.random.default_rng(seed + 5555)

        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }

        self._pipeline = {
            0: _FastOpticalPipeline(
                psf_sigma=0.36, noise={"photon_scale": 30.0, "read_std": 1.10},
                vignette=0.025, rng_seed=seed + 300),
            1: _FastOpticalPipeline(
                psf_sigma=0.85, noise={"photon_scale": 5.0, "read_std": 2.0},
                vignette=0.09, chromatic=chromatic_fl, rng_seed=seed + 301),
            2: _FastOpticalPipeline(
                psf_sigma=0.68, noise={"photon_scale": 5.0, "read_std": 2.0},
                vignette=0.09, chromatic=chromatic_fl, rng_seed=seed + 302),
        }

        # Drug response state
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_washing_out = False
        self._drug_onset_rate = 0.08
        self._drug_washout_rate = 0.04
        self._drug_profiles = {
            "cytochalasin_d": {
                "target_effect": 1.0,
                "onset_rate": 0.08,
                "washout_rate": 0.04,
                "fiber_dimming": 0.9,
                "fa_dimming": 0.85,
                "cell_swelling": 0.3,
                "lamellipodium_loss": True,
            },
            "latrunculin_a": {
                "target_effect": 1.0,
                "onset_rate": 0.10,
                "washout_rate": 0.03,
                "fiber_dimming": 0.95,
                "fa_dimming": 0.9,
                "cell_swelling": 0.2,
                "lamellipodium_loss": True,
            },
            "y27632": {
                "target_effect": 0.8,
                "onset_rate": 0.06,
                "washout_rate": 0.05,
                "fiber_dimming": 0.6,
                "fa_dimming": 0.5,
                "cell_swelling": 0.10,
                "lamellipodium_loss": False,
            },
            "nocodazole": {
                "target_effect": 1.0,
                "onset_rate": 0.07,
                "washout_rate": 0.04,
                "fiber_dimming": -0.4,   # RhoA/GEF-H1 enhancement
                "fa_dimming": -0.3,
                "cell_swelling": -0.15,
                "lamellipodium_loss": True,
            },
        }
        self._step_count = 0
        self._actin_dirty = False
        self._bf_dirty = False
        self._state_version = 0

        # Temperature-induced actin effects (cold shock)
        self._cold_actin_loss = 0.0

        # Mechanical stretch state
        self._stretch_strain = 0.0
        self._stretch_direction = 0.0

        # Perfusion & fixation state
        self._fixed = False
        self._perfusion_prev_label: str | None = None

        # Viewport render cache (key -> uint8 2D array)
        self._vp_cache: dict[tuple, np.ndarray] = {}
        self._tx_field_cache: dict[tuple, OpticalPathField] = {}
        self._last_was_direct_vp = False

        # Modular rig optics declarations (40x Nomarski DIC default + FPbase spectral mixing)
        self._default_transmitted_modality = "dic"
        self._transmitted_bg_level = 143.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI"),
            SampleFluorophore("actin", 2, "TagGFP2"),
        ]

        # Warm up shared periodic noise tiles once
        _get_base_tiles()

        # Generate cells
        self._cells: list[dict] = []
        self._generate_cells(n_cells)
        self._original_angles = [c["angle"] for c in self._cells]

        # Sparse tiny crisp glass coverslip debris specks
        n_debris = max(12, int(self.width * self.height / 18000))
        self._debris = []
        for _ in range(n_debris):
            self._debris.append({
                "x": float(self.rng.uniform(8, self.width - 8)),
                "y": float(self.rng.uniform(8, self.height - 8)),
                "r": float(self.rng.uniform(0.45, 1.15)),
                "dark": float(self.rng.uniform(14.0, 30.0)),
            })

        # Sparse floating / rounded refractile debris specks
        n_dead = max(1, int(self.rng.poisson(max(1, n_cells // 10))))
        self._dead_cells = []
        for _ in range(n_dead):
            self._dead_cells.append({
                "cx": float(self.rng.uniform(22, self.width - 22)),
                "cy": float(self.rng.uniform(22, self.height - 22)),
                "radius": float(self.rng.uniform(1.6, 2.8)),
            })

        # Very gentle background illumination gradient (clean uniform DIC glass)
        self._bg_grad_x = float(self.rng.uniform(-1.8, 1.8))
        self._bg_grad_y = float(self.rng.uniform(-1.8, 1.8))

        # Legacy attribute stubs
        self._bf_full = None
        self._nuc_full = None
        self._actin_full = None

    # ------------------------------------------------------------------
    # Cell population & organic geometry generation
    # ------------------------------------------------------------------

    def _generate_cells(self, n_cells: int):
        """Generate sculpted elongated migrating spindle & forked fibroblasts."""
        margin = max(34, min(52, self.width // 10))
        morph_choices = ("spindle", "tripolar", "spread")
        morph_probs = (0.72, 0.22, 0.06)
        # Organic loose sub-confluent culture flow axis (matches natural migrating fibroblasts)
        flow_axis = float(self.rng.uniform(0.32, 0.72))

        for idx in range(n_cells):
            cx, cy = float(margin), float(margin)
            placed = False
            for min_dist in (82.0, 68.0, 56.0, 44.0):
                for _ in range(90):
                    cand_x = float(self.rng.uniform(margin, self.width - margin))
                    cand_y = float(self.rng.uniform(margin, self.height - margin))
                    if not self._overlaps(cand_x, cand_y, min_dist=min_dist):
                        cx, cy = cand_x, cand_y
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                cx = float(self.rng.uniform(margin, self.width - margin))
                cy = float(self.rng.uniform(margin, self.height - margin))

            morph = str(self.rng.choice(morph_choices, p=morph_probs))
            if self.rng.random() < 0.78:
                angle = float((flow_axis + self.rng.normal(0.0, 0.36)) % math.pi)
            else:
                angle = float(self.rng.uniform(0.0, math.pi))

            if morph == "spindle":
                length = float(self.rng.uniform(118.0, 162.0))
                width = float(self.rng.uniform(22.0, 32.0))
            elif morph == "tripolar":
                length = float(self.rng.uniform(106.0, 146.0))
                width = float(self.rng.uniform(34.0, 50.0))
            else:  # spread polygonal
                length = float(self.rng.uniform(96.0, 130.0))
                width = float(self.rng.uniform(44.0, 62.0))

            # Nucleus: prominent smooth oval (~21-27 x 12.5-16.5 um) aligned with spindle shaft
            nuc_length = float(self.rng.uniform(21.0, 26.8))
            nuc_width = float(self.rng.uniform(12.5, 16.4))
            nuc_offset = float(self.rng.uniform(-5.5, 5.5))
            nuc_lat_offset = float(self.rng.uniform(-1.4, 1.4))
            nuc_angle_dev = float(self.rng.uniform(-0.12, 0.12))
            nuc_wobble = (
                float(self.rng.uniform(-0.03, 0.03)),
                float(self.rng.uniform(0.0, 2.0 * np.pi)),
                float(self.rng.uniform(-0.018, 0.018)),
                float(self.rng.uniform(0.0, 2.0 * np.pi)),
            )

            # 1-3 prominent well-spaced crisp spherical 3D nucleoli (shared in DIC & DAPI)
            n_nucleoli = int(self.rng.choice([1, 2, 2, 2, 3]))
            nucleoli = []
            for _ in range(n_nucleoli):
                for _try in range(28):
                    nx = float(self.rng.uniform(-0.54, 0.54))
                    ny = float(self.rng.uniform(-0.36, 0.36))
                    if nx * nx + ny * ny > 0.44:
                        continue
                    if all(math.hypot(nx - ex, ny - ey) > 0.50 for ex, ey, _ in nucleoli):
                        nr = float(self.rng.uniform(1.55, 2.55))
                        nucleoli.append((nx, ny, nr))
                        break

            # 5-8 heterochromatin chromocenters for realistic NIH-3T3 DAPI texture
            n_cc = int(self.rng.integers(5, 9))
            chromocenters = []
            for _ in range(n_cc):
                fx = float(self.rng.uniform(-0.62, 0.62))
                fy = float(self.rng.uniform(-0.58, 0.58))
                if fx * fx + fy * fy < 0.68:
                    chromocenters.append((
                        fx, fy,
                        float(self.rng.uniform(0.9, 1.85)),
                        float(self.rng.uniform(0.24, 0.44)),
                    ))

            has_lamellipodium = bool(self.rng.random() < 0.92)
            lamellipodium_extent = float(self.rng.uniform(14.0, 24.0)) if has_lamellipodium else 0.0
            lamellipodium_side = int(self.rng.choice([-1, 1]))

            # Build sculpted asymmetric migrating fibroblast lobes
            lobes = self._build_lobes(
                morph, length, width,
                has_lamellipodium, lamellipodium_extent, lamellipodium_side,
            )

            # Concave catenary arc metadata between consecutive lobes
            n_lobes = len(lobes)
            arc_meta = []
            for i in range(n_lobes):
                j = (i + 1) % n_lobes
                dtheta = (lobes[j]["theta"] - lobes[i]["theta"]) % (2.0 * math.pi)
                base_k = 0.58 if dtheta > 1.8 else (0.52 if dtheta > 1.1 else 0.36)
                k_val = float(np.clip(base_k + self.rng.uniform(-0.06, 0.07), 0.24, 0.68))
                arc_meta.append({
                    "concavity": k_val,
                    "wave_amp": float(self.rng.uniform(-1.3, 1.3)),
                    "wave_freq": float(self.rng.uniform(1.5, 2.6)),
                    "wave_phase": float(self.rng.uniform(0.0, 2.0 * math.pi)),
                    "cortex_b": float(self.rng.uniform(86.0, 165.0)),
                    "cortex_w": float(self.rng.uniform(0.42, 0.82)),
                    "has_pin": bool(dtheta > 1.35 and self.rng.random() < 0.38),
                    "pin_u": float(self.rng.uniform(0.32, 0.68)),
                    "pin_len": float(self.rng.uniform(2.0, 4.5)),
                })

            # Coherent fanning stress-fiber sheaves + focal adhesions pinned in world coords
            fibers, arcs, focal_adhesions = self._build_cytoskeleton(
                lobes, length, width, nuc_length, nuc_width,
                nuc_offset, has_lamellipodium, lamellipodium_side,
            )
            self._bake_world_cytoskeleton(
                cx, cy, angle, fibers, arcs, focal_adhesions,
                generation=0, initial_maturity=1.0,
            )

            # Abundant fine radiating filopodia along leading lamellipodium fan
            filopodia = []
            if has_lamellipodium:
                n_filo = int(self.rng.integers(11, 19))
                for _ in range(n_filo):
                    filopodia.append({
                        "angle_offset": float(self.rng.uniform(-0.42, 0.42)),
                        "u": float(self.rng.uniform(-0.96, 0.96)),
                        "length": float(self.rng.uniform(5.5, 19.5)),
                        "curvature": float(self.rng.uniform(-0.18, 0.18)),
                    })
            # Fine trailing & lobe-tip retraction fibers
            retract_fibers = []
            n_ret = int(self.rng.integers(7, 13))
            for _ in range(n_ret):
                retract_fibers.append({
                    "lobe_pick": int(self.rng.integers(0, max(1, len(lobes)))),
                    "u": float(self.rng.uniform(-0.90, 0.90)),
                    "length": float(self.rng.uniform(6.5, 22.0)),
                    "curvature": float(self.rng.uniform(-0.20, 0.20)),
                })
            # Delicate swept lateral shaft filopodia sprouting obliquely along both flanks
            shaft_filopodia = []
            n_shaft = int(self.rng.integers(10, 18))
            for _ in range(n_shaft):
                sweep_sgn = -1.0 if self.rng.random() < 0.5 else 1.0
                shaft_filopodia.append({
                    "arc_idx": int(self.rng.integers(0, max(1, n_lobes))),
                    "u": float(self.rng.uniform(0.14, 0.86)),
                    "angle_jit": sweep_sgn * float(self.rng.uniform(0.45, 0.92)),
                    "length": float(self.rng.uniform(5.5, 19.0)),
                    "curvature": float(self.rng.uniform(-0.24, 0.24)),
                    "phase": float(self.rng.uniform(0.0, 2.0 * math.pi)),
                })

            # Dense glistening perinuclear vesicles, lysosomes & lipid droplets (cell-local!)
            # Strictly outside the smooth oval nucleus, concentrated around the soma & spindle shaft
            organelles = self._generate_cell_organelles(
                length, width, nuc_length, nuc_width, nuc_offset, nuc_lat_offset,
                nuc_angle_dev, lamellipodium_side,
            )

            # Per-cell expression variation & static texture offset
            expr_dapi = float(np.clip(np.exp(self.rng.normal(0.0, 0.16)), 0.76, 1.24))
            expr_actin = float(np.clip(np.exp(self.rng.normal(0.0, 0.20)), 0.72, 1.28))
            tex_off = (float(self.rng.uniform(0.0, 1.0)),
                       float(self.rng.uniform(0.0, 1.0)))

            # Deterministic CytoD/LatA aggregate positions
            agg_pts = []
            for _ in range(36):
                ang_a = float(self.rng.uniform(0.0, 2.0 * math.pi))
                rad_a = float(math.sqrt(self.rng.uniform(0.02, 0.78)))
                agg_pts.append((
                    rad_a * math.cos(ang_a),
                    rad_a * math.sin(ang_a),
                    float(self.rng.uniform(0.8, 2.0)),
                    float(self.rng.uniform(0.7, 1.0)),
                ))

            target_ventral = sum(1 for f in fibers if f.get("type") == "ventral")
            cell = {
                "cx": cx,
                "cy": cy,
                "angle": angle,
                "base_angle": angle,
                "length": length,
                "width": width,
                "morph": morph,
                "nuc_length": nuc_length,
                "nuc_width": nuc_width,
                "nuc_offset": nuc_offset,
                "nuc_lat_offset": nuc_lat_offset,
                "nuc_angle_dev": nuc_angle_dev,
                "nuc_wobble": nuc_wobble,
                "nucleoli": nucleoli,
                "chromocenters": chromocenters,
                "lobes": lobes,
                "arc_meta": arc_meta,
                "fibers": fibers,
                "arcs": arcs,
                "focal_adhesions": focal_adhesions,
                "has_lamellipodium": has_lamellipodium,
                "lamellipodium_extent": lamellipodium_extent,
                "lamellipodium_side": lamellipodium_side,
                "filopodia": filopodia,
                "retract_fibers": retract_fibers,
                "shaft_filopodia": shaft_filopodia,
                "organelles": organelles,
                "nuc_brightness": float(195.0 * expr_dapi),
                "expr_dapi": expr_dapi,
                "expr_actin": expr_actin,
                "tex_off": tex_off,
                "agg_pts": agg_pts,
                "seed_id": idx,
                "remodel": None,
                "reinforce": None,
                "stretch_time": 0.0,
                "crawl_speed": float(self.rng.uniform(0.65, 1.20)),
                "crawl_turn_phase": float(self.rng.uniform(0.0, 2.0 * math.pi)),
                "crawl_dist_accum": 0.0,
                "target_ventral": max(8, target_ventral),
            }
            self._cells.append(cell)

    def _generate_cell_organelles(
        self,
        length: float,
        width: float,
        nuc_length: float,
        nuc_width: float,
        nuc_offset: float,
        nuc_lat_offset: float,
        nuc_angle_dev: float,
        lam_side: int,
    ) -> np.ndarray:
        """Generate 125-175 discrete cell-local perinuclear vesicles/organelles/lipid droplets.

        Returns float32 array of shape ``(N, 5)`` with columns ``(lx, ly, r_um, opd_amp, phase)``.
        Strictly excludes the smooth oval nucleus interior and thins out cleanly in the
        leading lamellipodium fan.
        """
        n_target = int(self.rng.integers(240, 310))
        na_c = math.cos(-nuc_angle_dev)
        na_s = math.sin(-nuc_angle_dev)
        n_rx = nuc_length * 0.54
        n_ry = nuc_width * 0.56
        half_l = length * 0.45
        half_w = width * 0.46

        rows = []
        tries = 0
        while len(rows) < n_target and tries < n_target * 6:
            tries += 1
            # 66% dense perinuclear collar, 34% streaming along elongated spindle shaft
            if self.rng.random() < 0.66:
                lx = nuc_offset + float(self.rng.normal(0.0, nuc_length * 0.68))
                ly = nuc_lat_offset + float(self.rng.normal(0.0, half_w * 0.44))
            else:
                lx = float(self.rng.normal(0.0, half_l * 0.56))
                taper = max(0.30, 1.0 - 0.62 * abs(lx) / max(half_l, 1.0))
                ly = float(self.rng.normal(0.0, half_w * 0.45 * taper))

            # Exclude distal lamellipodial veil (hyaloplasm stays smooth!)
            if lx * lam_side > half_l * 0.68:
                continue
            if abs(lx) > half_l * 0.92 or abs(ly) > half_w * 1.02:
                continue

            # Strictly exclude the smooth oval nucleus interior
            dx = lx - nuc_offset
            dy = ly - nuc_lat_offset
            u = dx * na_c - dy * na_s
            v = dx * na_s + dy * na_c
            if (u / n_rx) ** 2 + (v / n_ry) ** 2 < 1.08:
                continue

            # Fine 40x DIC organelle size distribution: mostly crisp tiny micro-vesicles
            # & mitochondrial granules (0.32-0.90 um), rare small lipid droplets (0.95-1.30 um)
            p_kind = self.rng.random()
            if p_kind < 0.74:
                r_um = float(self.rng.uniform(0.32, 0.64))
                amp = float(self.rng.uniform(0.24, 0.46))
            elif p_kind < 0.95:
                r_um = float(self.rng.uniform(0.64, 0.96))
                amp = float(self.rng.uniform(0.38, 0.64))
            else:
                r_um = float(self.rng.uniform(0.96, 1.32))
                amp = float(self.rng.uniform(0.58, 0.82))

            phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
            rows.append((lx, ly, r_um, amp, phase))

        if not rows:
            return np.zeros((0, 5), dtype=np.float32)
        return np.asarray(rows, dtype=np.float32)

    def _build_lobes(
        self,
        morph: str,
        length: float,
        width: float,
        has_lam: bool,
        lam_extent: float,
        lam_side: int,
    ) -> list[dict]:
        """Build organic, asymmetric fibroblast lobes (never rigid geometric kites)."""
        lead_theta = 0.0 if lam_side > 0 else math.pi
        trail_theta = math.pi if lam_side > 0 else 0.0
        half_l = length * 0.5
        half_w = width * 0.5
        lobes = []

        if morph == "spindle":
            # Classic graceful elongated migrating spindle with broad fan-shaped ruffled
            # leading lamellipodium and long sculpted trailing tail (matches 40x DIC ref!)
            bend = float(self.rng.uniform(-0.18, 0.18))
            lobes.append({
                "theta": lead_theta + bend,
                "reach": half_l * float(self.rng.uniform(0.96, 1.12)) + (lam_extent * 0.42 if has_lam else 0.0),
                "half_span": float(self.rng.uniform(0.26, 0.40) if has_lam else self.rng.uniform(0.07, 0.13)),
                "is_lam": has_lam,
                "role": "lead",
                "ruffle_freq": float(self.rng.uniform(2.0, 3.2)),
                "ruffle_phase": float(self.rng.uniform(0.0, 6.28)),
                "ruffle_amp": float(self.rng.uniform(0.016, 0.030)),
            })
            # Trailing pole: slender tapering tail or subtle secondary narrow fan foot
            is_trail_fan = bool(self.rng.random() < 0.25)
            lobes.append({
                "theta": trail_theta + bend * float(self.rng.uniform(-0.7, 0.7)),
                "reach": half_l * float(self.rng.uniform(0.96, 1.16)),
                "half_span": float(self.rng.uniform(0.14, 0.22) if is_trail_fan else self.rng.uniform(0.05, 0.10)),
                "is_lam": is_trail_fan,
                "role": "trail",
                "ruffle_freq": float(self.rng.uniform(1.8, 2.6)),
                "ruffle_phase": float(self.rng.uniform(0.0, 6.28)),
                "ruffle_amp": float(self.rng.uniform(0.018, 0.032)),
            })
            # Occasional delicate secondary side-branch (~32% of spindles -> slender forked spindle)
            if self.rng.random() < 0.32:
                sgn = int(self.rng.choice([-1, 1]))
                ang = (lead_theta if self.rng.random() < 0.55 else trail_theta) + sgn * float(self.rng.uniform(0.42, 0.78))
                lobes.append({
                    "theta": ang,
                    "reach": half_l * float(self.rng.uniform(0.70, 0.94)),
                    "half_span": float(self.rng.uniform(0.06, 0.14)),
                    "is_lam": False,
                    "role": "wing",
                    "ruffle_freq": 1.8,
                    "ruffle_phase": float(self.rng.uniform(0.0, 6.28)),
                    "ruffle_amp": 0.02,
                })
        elif morph == "tripolar":
            # Classic Y-shaped / triangular spread fibroblast with 3 substantial arms
            # (broad leading fan or forked anterior wings + long trailing tail + strong wing)
            sgn = int(self.rng.choice([-1, 1]))
            # Leading arm (often tilted off-axis slightly for natural asymmetry)
            lead_ang = lead_theta + sgn * float(self.rng.uniform(0.18, 0.52))
            lobes.append({
                "theta": lead_ang,
                "reach": half_l * float(self.rng.uniform(0.88, 1.06)) + (lam_extent * 0.35 if has_lam else 0.0),
                "half_span": float(self.rng.uniform(0.22, 0.36) if has_lam else self.rng.uniform(0.08, 0.15)),
                "is_lam": has_lam,
                "role": "lead",
                "ruffle_freq": float(self.rng.uniform(1.6, 2.5)),
                "ruffle_phase": float(self.rng.uniform(0.0, 6.28)),
                "ruffle_amp": float(self.rng.uniform(0.018, 0.036)),
            })
            # Second strong wing at ~100-140 deg from leading arm
            wing_ang = lead_ang - sgn * float(self.rng.uniform(1.45, 2.15))
            is_wing_lam = bool(has_lam and self.rng.random() < 0.45)
            lobes.append({
                "theta": wing_ang,
                "reach": max(half_w * float(self.rng.uniform(1.15, 1.48)), half_l * 0.78),
                "half_span": float(self.rng.uniform(0.18, 0.30) if is_wing_lam else self.rng.uniform(0.06, 0.14)),
                "is_lam": is_wing_lam,
                "role": "wing",
                "ruffle_freq": float(self.rng.uniform(1.6, 2.4)),
                "ruffle_phase": float(self.rng.uniform(0.0, 6.28)),
                "ruffle_amp": float(self.rng.uniform(0.015, 0.032)),
            })
            # Trailing tail opposite the centroid of the two anterior wings
            trail_ang = trail_theta + sgn * float(self.rng.uniform(-0.35, 0.35))
            lobes.append({
                "theta": trail_ang,
                "reach": half_l * float(self.rng.uniform(0.95, 1.18)),
                "half_span": float(self.rng.uniform(0.045, 0.10)),
                "is_lam": False,
                "role": "trail",
                "ruffle_freq": 1.6,
                "ruffle_phase": float(self.rng.uniform(0.0, 6.28)),
                "ruffle_amp": 0.018,
            })
            # Occasional small 4th focal corner
            if self.rng.random() < 0.40:
                ang4 = lead_ang + sgn * float(self.rng.uniform(0.95, 1.45))
                lobes.append({
                    "theta": ang4,
                    "reach": half_w * float(self.rng.uniform(0.85, 1.15)),
                    "half_span": float(self.rng.uniform(0.06, 0.12)),
                    "is_lam": False,
                    "role": "lateral",
                    "ruffle_freq": 1.6,
                    "ruffle_phase": 0.0,
                    "ruffle_amp": 0.018,
                })
        else:
            # Spread polygonal fibroblast (4-5 polarized asymmetric corners:
            # 2-3 broad/fanned anterior-flank corners + 1-2 trailing/posterior corners,
            # elongated along major axis — organic polygonal, NEVER a radial starfish!)
            n_front = int(self.rng.choice([2, 2, 3]))
            n_back = int(self.rng.choice([2, 2, 1]))
            # Anterior fan angles around lead_theta
            if n_front == 2:
                front_angs = [
                    lead_theta + float(self.rng.uniform(0.28, 0.72)),
                    lead_theta - float(self.rng.uniform(0.28, 0.78)),
                ]
            else:
                front_angs = [
                    lead_theta + float(self.rng.uniform(-0.18, 0.18)),
                    lead_theta + float(self.rng.uniform(0.68, 1.18)),
                    lead_theta - float(self.rng.uniform(0.68, 1.18)),
                ]
            # Posterior / trailing angles around trail_theta
            if n_back == 1:
                back_angs = [trail_theta + float(self.rng.uniform(-0.26, 0.26))]
            else:
                back_angs = [
                    trail_theta + float(self.rng.uniform(0.22, 0.75)),
                    trail_theta - float(self.rng.uniform(0.25, 0.85)),
                ]

            for fi, ang in enumerate(front_angs):
                is_lead = (fi == 0)
                is_lam_lobe = bool(
                    (is_lead and has_lam)
                    or (fi == 1 and has_lam and self.rng.random() < 0.45)
                )
                align = abs(math.cos(ang - lead_theta))
                reach = (half_w * (0.95 + 0.25 * (1.0 - align)) + half_l * (0.52 * align))
                reach *= float(self.rng.uniform(0.84, 1.12))
                if is_lam_lobe:
                    reach += lam_extent * 0.32
                lobes.append({
                    "theta": ang,
                    "reach": max(reach, 34.0),
                    "half_span": float(
                        self.rng.uniform(0.20, 0.34) if is_lam_lobe
                        else self.rng.uniform(0.06, 0.14)
                    ),
                    "is_lam": is_lam_lobe,
                    "role": "lead" if is_lead else "front",
                    "ruffle_freq": float(self.rng.uniform(1.6, 2.5)),
                    "ruffle_phase": float(self.rng.uniform(0.0, 6.28)),
                    "ruffle_amp": float(self.rng.uniform(0.016, 0.034)),
                })

            for bi, ang in enumerate(back_angs):
                align = abs(math.cos(ang - lead_theta))
                reach = (half_w * (0.85 + 0.25 * (1.0 - align)) + half_l * (0.56 * align))
                reach *= float(self.rng.uniform(0.84, 1.16))
                lobes.append({
                    "theta": ang,
                    "reach": max(reach, 32.0),
                    "half_span": float(self.rng.uniform(0.045, 0.11)),
                    "is_lam": False,
                    "role": "trail" if bi == 0 else "back",
                    "ruffle_freq": 1.6,
                    "ruffle_phase": float(self.rng.uniform(0.0, 6.28)),
                    "ruffle_amp": float(self.rng.uniform(0.014, 0.028)),
                })

        for lb in lobes:
            lb["theta"] = math.atan2(math.sin(lb["theta"]), math.cos(lb["theta"]))
        lobes.sort(key=lambda d: d["theta"])

        # Guarantee non-overlapping lobe angular spans
        for i in range(len(lobes)):
            j = (i + 1) % len(lobes)
            gap = (lobes[j]["theta"] - lobes[i]["theta"]) % (2.0 * math.pi)
            max_sum = max(0.12, gap * 0.56)
            cur_sum = lobes[i]["half_span"] + lobes[j]["half_span"]
            if cur_sum > max_sum:
                ratio = max_sum / cur_sum
                lobes[i]["half_span"] *= ratio
                lobes[j]["half_span"] *= ratio

        return lobes

    def _build_cytoskeleton(
        self,
        lobes: list[dict],
        length: float,
        width: float,
        nuc_length: float,
        nuc_width: float,
        nuc_offset: float,
        has_lam: bool,
        lam_side: int,
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """Build coherent fanning sheaves of fine-to-medium stress fibers & FAs."""
        fibers: list[dict] = []
        focal_adhesions: list[dict] = []
        n_lobes = len(lobes)

        def _lobe_anchor(lobe: dict, rad_frac: float, span_u: float) -> tuple[float, float]:
            th = lobe["theta"] + span_u * lobe["half_span"]
            r = lobe["reach"] * rad_frac
            return r * math.cos(th), r * math.sin(th)

        lead_idx = next((i for i, l in enumerate(lobes) if l["role"] == "lead"), 0)
        trail_idx = next((i for i, l in enumerate(lobes) if l["role"] == "trail"),
                         (lead_idx + max(1, n_lobes // 2)) % n_lobes)

        # 1. Ventral stress fibers: polarized coherent sheaves spanning primarily
        #    between anterior/leading lobes and posterior/trailing lobes (matching real
        #    fibroblast uniaxial tension alignment — NEVER a radial pentagram!).
        lead_cos = 1.0 if lam_side > 0 else -1.0
        front_idxs = [i for i, l in enumerate(lobes) if math.cos(l["theta"]) * lead_cos >= -0.05]
        back_idxs = [i for i, l in enumerate(lobes) if i not in front_idxs]
        if not front_idxs:
            front_idxs = [lead_idx]
        if not back_idxs:
            back_idxs = [trail_idx]

        # Pair front lobes with back lobes cleanly (sorted by lateral y so sheaves don't cross!)
        front_sorted = sorted(front_idxs, key=lambda i: math.sin(lobes[i]["theta"]))
        back_sorted = sorted(back_idxs, key=lambda i: math.sin(lobes[i]["theta"]))

        pairs: list[tuple[int, int, int, int]] = []
        # Primary aligned pairs (same lateral side: top-front <-> top-back, bottom-front <-> bottom-back)
        for fi, idx_a in enumerate(front_sorted):
            bi = int(round(fi * (len(back_sorted) - 1) / max(1, len(front_sorted) - 1))) if len(front_sorted) > 1 else 0
            idx_b = back_sorted[bi]
            pairs.append((idx_a, idx_b, int(self.rng.integers(3, 5)), int(self.rng.integers(5, 9))))
        # Ensure every back lobe receives a sheaf
        covered_back = {b for _, b, _, _ in pairs}
        for bi, idx_b in enumerate(back_sorted):
            if idx_b not in covered_back:
                fi = int(round(bi * (len(front_sorted) - 1) / max(1, len(back_sorted) - 1))) if len(back_sorted) > 1 else 0
                pairs.append((front_sorted[fi], idx_b, int(self.rng.integers(2, 4)), int(self.rng.integers(4, 7))))
        # Add at most one gentle diagonal cross-sheaf (mostly fine fibrils) for natural interconnectedness
        if len(front_sorted) >= 2 and len(back_sorted) >= 1:
            pairs.append((front_sorted[0], back_sorted[-1], 1, int(self.rng.integers(3, 5))))

        for idx_a, idx_b, n_pri, n_sec in pairs:
            la, lb = lobes[idx_a], lobes[idx_b]
            total_k = n_pri + n_sec
            u_seq = np.linspace(-0.88, 0.88, total_k) + self.rng.uniform(-0.06, 0.06, total_k)
            u_seq = np.clip(u_seq, -0.92, 0.92)
            pri_slots = set(self.rng.choice(total_k, size=min(n_pri, total_k), replace=False).tolist())

            for k in range(total_k):
                is_primary = (k in pri_slots)
                u_a = float(u_seq[k])
                # Opposite sign on opposing lobe keeps fibers gracefully parallel across the soma
                u_b = float(np.clip(-u_a + self.rng.uniform(-0.16, 0.16), -0.92, 0.92))
                ra = float(self.rng.uniform(0.66, 0.85) if la["is_lam"] else self.rng.uniform(0.78, 0.94))
                rb = float(self.rng.uniform(0.66, 0.85) if lb["is_lam"] else self.rng.uniform(0.78, 0.94))
                p0 = _lobe_anchor(la, ra, u_a)
                p1 = _lobe_anchor(lb, rb, u_b)

                # Fine silky filaments: hair-fine secondary threads + slender primary cables
                fw = float(self.rng.uniform(0.50, 0.88) if is_primary else self.rng.uniform(0.26, 0.48))
                fb = float(self.rng.uniform(125.0, 205.0) if is_primary else self.rng.uniform(55.0, 115.0))

                # Fan fibers softly across the cell soma width (spread perpendicular to chord)
                mid_x = 0.5 * (p0[0] + p1[0])
                mid_y = 0.5 * (p0[1] + p1[1])
                dx = p1[0] - p0[0]
                dy = p1[1] - p0[1]
                ch_len = max(1.0, math.hypot(dx, dy))
                nx_p, ny_p = -dy / ch_len, dx / ch_len
                # Bow gently outward/inward in proportion to u_a so fibers fill the soma like a harp!
                harp_spread = u_a * (width * 0.18) + float(self.rng.uniform(-2.5, 2.5))
                pull = float(self.rng.uniform(0.10, 0.28))
                jx = nx_p * harp_spread
                jy = ny_p * harp_spread
                ctrl_x = mid_x * (1.0 - pull) + jx
                ctrl_y = mid_y * (1.0 - pull) + jy

                angle_dev = float(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
                if angle_dev > math.pi / 2:
                    angle_dev -= math.pi
                elif angle_dev < -math.pi / 2:
                    angle_dev += math.pi

                fa_size_a = float(self.rng.uniform(2.4, 4.2)) if is_primary else float(self.rng.uniform(1.5, 2.5))
                fa_size_b = float(self.rng.uniform(2.4, 4.2)) if is_primary else float(self.rng.uniform(1.5, 2.5))

                fibers.append({
                    "type": "ventral",
                    "lobe_a": idx_a, "ra": ra, "ua": u_a,
                    "lobe_b": idx_b, "rb": rb, "ub": u_b,
                    "pull": pull,
                    "jitter": (jx, jy),
                    "p0": p0, "p1": p1, "ctrl": (ctrl_x, ctrl_y),
                    "width": fw,
                    "brightness": fb,
                    "angle_dev": angle_dev,
                    "lat_offset": mid_y,
                    "start_frac": p0[0] / length,
                    "end_frac": p1[0] / length,
                    "bow_amp": pull * 5.0,
                    "terminal_fa_size": {"start": fa_size_a, "end": fa_size_b},
                })

                # Sleek mature elongated focal adhesion plaques at primary ventral termini
                if is_primary:
                    parent_f = fibers[-1]
                    for (px, py), (tx, ty), fsz, lidx, rf, su in (
                        (p0, (ctrl_x - p0[0], ctrl_y - p0[1]), fa_size_a, idx_a, ra, u_a),
                        (p1, (ctrl_x - p1[0], ctrl_y - p1[1]), fa_size_b, idx_b, rb, u_b),
                    ):
                        t_ang = math.atan2(ty, tx)
                        focal_adhesions.append({
                            "x": px, "y": py,
                            "t": px / length, "lat": py,
                            "size": fsz,
                            "brightness": float(self.rng.uniform(185.0, 242.0)),
                            "elongated": True,
                            "angle_dev": t_ang,
                            "lobe": lidx,
                            "rad_frac": rf,
                            "span_u": su,
                            "fiber_ref": parent_f,
                        })

        # 2. Dorsal stress fibers: fine tapering filaments radiating inward from peripheral tips
        n_dorsal = int(self.rng.integers(8, 14))
        for _ in range(n_dorsal):
            li = int(self.rng.integers(0, n_lobes))
            lobe = lobes[li]
            u_a = float(self.rng.uniform(-0.88, 0.88))
            ra = float(self.rng.uniform(0.70, 0.88) if lobe["is_lam"] else self.rng.uniform(0.76, 0.92))
            p0 = _lobe_anchor(lobe, ra, u_a)
            inward_frac = float(self.rng.uniform(0.20, 0.55))
            ejx = float(self.rng.uniform(-6.0, 6.0))
            ejy = float(self.rng.uniform(-6.0, 6.0))
            p1 = (p0[0] * inward_frac + ejx, p0[1] * inward_frac + ejy)
            cjx = float(self.rng.uniform(-3.0, 3.0))
            cjy = float(self.rng.uniform(-3.0, 3.0))
            ctrl = (0.5 * (p0[0] + p1[0]) + cjx, 0.5 * (p0[1] + p1[1]) + cjy)
            t_ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            fibers.append({
                "type": "dorsal",
                "lobe_a": li, "ra": ra, "ua": u_a,
                "inward_frac": inward_frac,
                "end_jitter": (ejx, ejy),
                "ctrl_jitter": (cjx, cjy),
                "p0": p0, "p1": p1, "ctrl": ctrl,
                "width": float(self.rng.uniform(0.30, 0.65)),
                "brightness": float(self.rng.uniform(68.0, 140.0)),
                "angle_dev": t_ang * 0.25,
                "lat_offset": 0.5 * (p0[1] + p1[1]),
                "start_frac": p0[0] / length,
                "end_frac": p1[0] / length,
            })
            if self.rng.random() < 0.65:
                focal_adhesions.append({
                    "x": p0[0], "y": p0[1],
                    "t": p0[0] / length, "lat": p0[1],
                    "size": float(self.rng.uniform(1.5, 2.6)),
                    "brightness": float(self.rng.uniform(145.0, 205.0)),
                    "elongated": True,
                    "angle_dev": t_ang,
                    "lobe": li, "rad_frac": ra, "span_u": u_a,
                    "fiber_ref": fibers[-1],
                })

        # 3. Perinuclear actin cap: delicate slender fibers arching over the nucleus
        n_cap = int(self.rng.integers(2, 5))
        for _ in range(n_cap):
            lat = float(self.rng.uniform(-nuc_width * 0.44, nuc_width * 0.44))
            t0 = nuc_offset - nuc_length * float(self.rng.uniform(0.85, 1.45))
            t1 = nuc_offset + nuc_length * float(self.rng.uniform(0.85, 1.45))
            bow = float(self.rng.uniform(-2.5, 2.5))
            fibers.append({
                "type": "perinuclear_cap",
                "p0": (t0, lat),
                "p1": (t1, lat + float(self.rng.uniform(-2.0, 2.0))),
                "ctrl": (0.5 * (t0 + t1), lat + bow),
                "width": float(self.rng.uniform(0.38, 0.72)),
                "brightness": float(self.rng.uniform(85.0, 145.0)),
                "angle_dev": float(self.rng.uniform(-0.06, 0.06)),
                "lat_offset": lat,
                "start_frac": t0 / length,
                "end_frac": t1 / length,
            })

        # 4. Transverse arcs: fine curved bundles sweeping across lamella behind leading edge
        n_arcs = int(self.rng.integers(3, 6))
        arcs: list[dict] = []
        for _ in range(n_arcs):
            t_frac = lam_side * float(self.rng.uniform(0.10, 0.34))
            half_span = float(self.rng.uniform(width * 0.22, width * 0.44))
            curvature = -lam_side * float(self.rng.uniform(0.04, 0.11))
            arcs.append({
                "type": "transverse_arc",
                "t_frac": t_frac,
                "half_span": half_span,
                "curvature": curvature,
                "width": float(self.rng.uniform(0.30, 0.58)),
                "brightness": float(self.rng.uniform(55.0, 105.0)),
            })

        # 5. Sparse nascent peripheral focal complexes
        n_nascent = int(self.rng.integers(3, 7))
        for _ in range(n_nascent):
            li = int(self.rng.integers(0, n_lobes))
            lobe = lobes[li]
            u_a = float(self.rng.uniform(-0.85, 0.85))
            ra = float(self.rng.uniform(0.72, 0.88))
            px, py = _lobe_anchor(lobe, ra, u_a)
            focal_adhesions.append({
                "x": px, "y": py,
                "t": px / length, "lat": py,
                "size": float(self.rng.uniform(1.0, 1.8)),
                "brightness": float(self.rng.uniform(130.0, 185.0)),
                "elongated": False,
                "angle_dev": lobe["theta"],
                "lobe": li, "rad_frac": ra, "span_u": u_a,
            })

        return fibers, arcs, focal_adhesions

    def _bake_world_cytoskeleton(
        self,
        cx: float,
        cy: float,
        frame_angle: float,
        fibers: list[dict],
        arcs: list[dict],
        focal_adhesions: list[dict],
        generation: int = 0,
        initial_maturity: float = 1.0,
        max_reach: float = 65.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Pin stress fibers and focal adhesions into immutable world/substrate coordinates."""
        ca = math.cos(frame_angle)
        sa = math.sin(frame_angle)

        def to_w(lx: float, ly: float) -> tuple[float, float]:
            return (cx + lx * ca - ly * sa, cy + lx * sa + ly * ca)

        local_rng = rng if rng is not None else self.rng

        for f in fibers:
            p0 = np.array(f["p0"], dtype=np.float64)
            p1 = np.array(f["p1"], dtype=np.float64)
            ctrl = np.array(f["ctrl"], dtype=np.float64)
            if f["type"] == "ventral":
                vec = p1 - p0
                dist = float(np.hypot(vec[0], vec[1]))
                tfa = f.get("terminal_fa_size", {})
                if dist > 8.0 and tfa:
                    uvec = vec / dist
                    p0 = p0 + uvec * (0.30 * tfa.get("start", 0.0))
                    p1 = p1 - uvec * (0.30 * tfa.get("end", 0.0))
            p0_w = to_w(float(p0[0]), float(p0[1]))
            p1_w = to_w(float(p1[0]), float(p1[1]))
            ctrl_w = to_w(float(ctrl[0]), float(ctrl[1]))
            dx = p1_w[0] - p0_w[0]
            dy = p1_w[1] - p0_w[1]
            f["p0_world"] = p0_w
            f["p1_world"] = p1_w
            f["ctrl_world"] = ctrl_w
            f["orientation_angle"] = math.atan2(dy, dx) % math.pi
            f["length_world"] = float(math.hypot(dx, dy))
            f["maturity"] = float(initial_maturity)
            f["generation"] = int(generation)
            if generation > 0:
                # Staggered de novo nucleation threshold based on radial anchor reach
                r_end = max(math.hypot(p0_w[0] - cx, p0_w[1] - cy),
                            math.hypot(p1_w[0] - cx, p1_w[1] - cy))
                r_frac = float(np.clip(r_end / max(max_reach, 15.0), 0.15, 0.92))
                if f["type"] == "perinuclear_cap":
                    nuc_th = float(np.clip(0.14 + local_rng.uniform(0.0, 0.14), 0.08, 0.35))
                elif f["type"] == "dorsal":
                    nuc_th = float(np.clip(0.24 + 0.34 * r_frac + local_rng.uniform(-0.06, 0.06), 0.18, 0.68))
                else:
                    nuc_th = float(np.clip(0.22 + 0.44 * r_frac + local_rng.uniform(-0.07, 0.07), 0.16, 0.72))
                f["nucleation_ext"] = nuc_th
            else:
                f["nucleation_ext"] = 0.0

        for fa in focal_adhesions:
            wx, wy = to_w(float(fa["x"]), float(fa["y"]))
            fa["wx"] = wx
            fa["wy"] = wy
            fa["world_angle"] = float(frame_angle + fa.get("angle_dev", 0.0))
            fa["maturity"] = float(initial_maturity)
            fa["generation"] = int(generation)
            if generation > 0:
                r_fa = math.hypot(wx - cx, wy - cy)
                r_frac = float(np.clip(r_fa / max(max_reach, 15.0), 0.15, 0.95))
                fa["nucleation_ext"] = float(np.clip(0.16 + 0.44 * r_frac, 0.12, 0.72))
            else:
                fa["nucleation_ext"] = 0.0

        for arc in arcs:
            arc["frame_angle"] = float(frame_angle)
            arc["maturity"] = float(initial_maturity)
            arc["generation"] = int(generation)

    def _build_remodel_scaffold(self, cell: dict, target_perp: float) -> dict:
        """Create a new world-anchored protrusion & cytoskeleton scaffold along target_perp."""
        seed_val = int(getattr(self, "_seed", 42)) * 1009 + int(cell["seed_id"]) * 131 + int(round(math.degrees(target_perp) * 10)) + 77777
        local_rng = np.random.default_rng(abs(seed_val) % (2 ** 31))
        # Realistic biological angular spread around perpendicular target (~±8 deg)
        jitter = float(local_rng.uniform(-0.14, 0.14))
        remodel_angle = (target_perp + jitter) % math.pi

        # Stretched fibroblasts tend toward polarized spindle / tripolar spread along target axis
        morph = cell["morph"]
        if morph == "spread" and local_rng.random() < 0.55:
            new_morph = "tripolar"
        else:
            new_morph = morph
        new_length = cell["length"] * float(local_rng.uniform(0.96, 1.08))
        new_width = cell["width"] * float(local_rng.uniform(0.84, 1.00))
        has_lam = cell["has_lamellipodium"]
        lam_ext = cell["lamellipodium_extent"]
        lam_side = int(local_rng.choice([-1, 1]))

        orig_rng = self.rng
        self.rng = local_rng
        try:
            new_lobes = self._build_lobes(
                new_morph, new_length, new_width,
                has_lam, lam_ext, lam_side,
            )
            n_lobes = len(new_lobes)
            new_arc_meta = []
            for i in range(n_lobes):
                j = (i + 1) % n_lobes
                dtheta = (new_lobes[j]["theta"] - new_lobes[i]["theta"]) % (2.0 * math.pi)
                base_k = 0.64 if dtheta > 1.35 else (0.52 if dtheta > 0.85 else 0.36)
                k_val = float(np.clip(base_k + local_rng.uniform(-0.08, 0.10), 0.24, 0.78))
                new_arc_meta.append({
                    "concavity": k_val,
                    "wave_amp": float(local_rng.uniform(-1.5, 1.5)),
                    "wave_freq": float(local_rng.uniform(1.5, 2.8)),
                    "wave_phase": float(local_rng.uniform(0.0, 2.0 * math.pi)),
                    "cortex_b": float(local_rng.uniform(115.0, 205.0)),
                    "cortex_w": float(local_rng.uniform(0.55, 1.08)),
                    "has_pin": bool(dtheta > 1.15 and local_rng.random() < 0.40),
                    "pin_u": float(local_rng.uniform(0.30, 0.70)),
                    "pin_len": float(local_rng.uniform(2.0, 4.4)),
                })

            new_fibers, new_arcs, new_fas = self._build_cytoskeleton(
                new_lobes, new_length, new_width,
                cell["nuc_length"], cell["nuc_width"],
                0.0, has_lam, lam_side,
            )
        finally:
            self.rng = orig_rng

        max_reach = max((lb["reach"] for lb in new_lobes), default=new_length * 0.5)
        self._bake_world_cytoskeleton(
            cell["cx"], cell["cy"], remodel_angle,
            new_fibers, new_arcs, new_fas,
            generation=1, initial_maturity=0.0,
            max_reach=max_reach, rng=local_rng,
        )

        # Replace any prior generation-1 fibers if stretch direction changed
        cell["fibers"] = [f for f in cell["fibers"] if f.get("generation", 0) == 0] + new_fibers
        cell["focal_adhesions"] = [fa for fa in cell["focal_adhesions"] if fa.get("generation", 0) == 0] + new_fas
        cell["arcs"] = [a for a in cell["arcs"] if a.get("generation", 0) == 0] + new_arcs

        diff = _nematic_diff(cell["base_angle"], target_perp)
        misalign = abs(math.sin(diff))
        rate_scale = float(local_rng.uniform(0.84, 1.18))
        hypertrophy_max = float(local_rng.uniform(1.12, 1.24))
        return {
            "target_perp": float(target_perp % math.pi),
            "remodel_angle": float(remodel_angle),
            "lobes": new_lobes,
            "arc_meta": new_arc_meta,
            "length": float(new_length),
            "width": float(new_width),
            "old_ext": 1.0,
            "new_ext": 0.0,
            "misalign": float(misalign),
            "rate_scale": rate_scale,
            "hypertrophy_max": hypertrophy_max,
        }

    def _cell_fiber_misalign(self, cell: dict, target_perp: float) -> float:
        """Weighted mean misalignment of generation-0 ventral/cap fibers vs target_perp."""
        w_tot = 0.0
        wm_tot = 0.0
        for f in cell["fibers"]:
            if f.get("generation", 0) != 0:
                continue
            if f["type"] not in ("ventral", "perinuclear_cap"):
                continue
            w = float(f["brightness"]) * max(6.0, float(f.get("length_world", 20.0)))
            fm = abs(math.sin(_nematic_diff(f["orientation_angle"], target_perp)))
            w_tot += w
            wm_tot += w * fm
        return wm_tot / w_tot if w_tot > 1e-6 else 0.0

    def _build_reinforce_scaffold(self, cell: dict, target_perp: float) -> dict:
        """Build mechanotransduction reinforcement & subtle partial-remodeling state.

        Used for already-aligned and mixed-angle stellate/polygonal cells under
        uniaxial stretch so every cell exhibits live mechanobiological dynamics
        (off-axis wing retraction + fiber fading, subtle axial elongation,
        aligned fiber hypertrophy, and de novo substrate-anchored parallel
        stress fibers & focal adhesions) with zero rigid rotation or FA drift.
        """
        seed_val = (
            int(getattr(self, "_seed", 42)) * 1013
            + int(cell["seed_id"]) * 197
            + int(round(math.degrees(target_perp) * 10))
            + 54321
        )
        local_rng = np.random.default_rng(abs(seed_val) % (2 ** 31))

        cx, cy = cell["cx"], cell["cy"]
        base_ang = cell.get("base_angle", cell["angle"])
        ca, sa = math.cos(base_ang), math.sin(base_ang)
        f_mis_mean = self._cell_fiber_misalign(cell, target_perp)
        is_mixed = (cell["morph"] != "spindle") or (f_mis_mean > 0.22)

        rate_scale = float(local_rng.uniform(0.78, 1.24))
        partial_extent = float(local_rng.uniform(0.45, 0.70)) if is_mixed else float(local_rng.uniform(0.32, 0.52))
        hypertrophy_max = float(local_rng.uniform(1.22, 1.38))
        elong_max = float(local_rng.uniform(0.09, 0.16))

        # 1. Per-lobe radial remodeling targets (retract off-axis wings, elongate aligned poles)
        lobe_target_mults: list[float] = []
        lobe_world_angles: list[float] = []
        for lb in cell["lobes"]:
            w_th = (base_ang + lb["theta"]) % (2.0 * math.pi)
            lobe_world_angles.append(w_th)
            lobe_mis = abs(math.sin(_nematic_diff(w_th, target_perp)))
            lobe_align = abs(math.cos(_nematic_diff(w_th, target_perp)))
            if lobe_mis > 0.46:
                retract = (0.14 + 0.24 * ((lobe_mis - 0.46) / 0.54)) * (0.72 + 0.48 * partial_extent)
                t_mult = max(0.66, 1.0 - retract)
            elif lobe_mis < 0.38:
                t_mult = 1.0 + elong_max * (0.55 + 0.45 * lobe_align)
            else:
                # Smooth transition band
                u_tr = (lobe_mis - 0.38) / 0.08
                t_hi = 1.0 + elong_max * 0.72
                t_lo = 1.0 - 0.10 * (0.72 + 0.48 * partial_extent)
                t_mult = t_hi * (1.0 - u_tr) + t_lo * u_tr
            lobe_target_mults.append(float(t_mult))

        # 2. Gentle vertical/aligned polar bud if a stellate/polygonal cell lacks a pole near +/-target_perp
        polar_buds: list[dict] = []
        if is_mixed:
            for p_dir in (target_perp % (2.0 * math.pi), (target_perp + math.pi) % (2.0 * math.pi)):
                min_d = min(
                    abs(math.atan2(math.sin(wa - p_dir), math.cos(wa - p_dir)))
                    for wa in lobe_world_angles
                )
                if min_d > 0.46:
                    bud_ang = (p_dir + float(local_rng.uniform(-0.08, 0.08))) % (2.0 * math.pi)
                    target_r = cell["length"] * float(local_rng.uniform(0.46, 0.54))
                    polar_buds.append({
                        "world_angle": float(bud_ang),
                        "target_reach": float(target_r),
                        "half_width": float(local_rng.uniform(0.46, 0.58)),
                        "ruffle_phase": float(local_rng.uniform(0.0, 2.0 * math.pi)),
                    })

        # 3. Compute initial & target world-polar contours to anchor fresh parallel fibers strictly inside cell
        ncx_l = cell["nuc_offset"]
        ncy_l = cell["nuc_lat_offset"]
        nuc_c_world = np.array([cx + ncx_l * ca - ncy_l * sa, cy + ncx_l * sa + ncy_l * ca], dtype=np.float64)
        n_rx = cell["nuc_length"] * 0.5
        n_ry = cell["nuc_width"] * 0.5
        nuc_angle_world = base_ang + cell["nuc_angle_dev"]

        sc_init = self._eval_scaffold_world(
            cx, cy, base_ang, cell["lobes"], cell["arc_meta"], cell["length"],
            nuc_c_world, n_rx, n_ry, nuc_angle_world,
            1.0, 1.0, 0.0, False, ext_scale=1.0,
        )
        r_init, _ = _sample_contour_polar(sc_init["body_w"], sc_init["lam_weights"], cx, cy)

        sc_targ = self._eval_scaffold_world(
            cx, cy, base_ang, cell["lobes"], cell["arc_meta"], cell["length"],
            nuc_c_world, n_rx, n_ry, nuc_angle_world,
            1.0, 1.0, 0.0, False, ext_scale=1.0,
            lobe_reach_mults=lobe_target_mults,
        )
        r_targ, _ = _sample_contour_polar(sc_targ["body_w"], sc_targ["lam_weights"], cx, cy)
        for bud in polar_buds:
            da = np.arctan2(
                np.sin(_POLAR_ANGLES - bud["world_angle"]),
                np.cos(_POLAR_ANGLES - bud["world_angle"]),
            )
            env = np.exp(-0.5 * (da / bud["half_width"]) ** 2)
            r_targ = r_targ + np.maximum(0.0, bud["target_reach"] - r_targ) * env

        ang_pad = np.concatenate(([_POLAR_ANGLES[-1] - 2.0 * math.pi], _POLAR_ANGLES, [_POLAR_ANGLES[0] + 2.0 * math.pi]))
        r_init_pad = np.concatenate(([r_init[-1]], r_init, [r_init[0]]))
        r_targ_pad = np.concatenate(([r_targ[-1]], r_targ, [r_targ[0]]))

        def _rad_at(wx: float, wy: float, pad: np.ndarray) -> float:
            a = math.atan2(wy - cy, wx - cx)
            return float(np.interp(a, ang_pad, pad))

        def _ray_extent(ox_r: float, oy_r: float, ux: float, uy: float, sgn: float) -> float:
            # Find farthest distance s >= 0 from (ox_r, oy_r) along sgn*(ux, uy) still inside r_targ
            s_max = cell["length"] * 0.75
            s_in = 0.0
            for step_i in range(1, 32):
                s = s_max * (step_i / 31.0)
                px = ox_r + sgn * s * ux
                py = oy_r + sgn * s * uy
                if math.hypot(px - cx, py - cy) <= _rad_at(px, py, r_targ_pad) - 2.2:
                    s_in = s
                elif step_i > 2:
                    break
            return s_in

        def _needed_prog(px: float, py: float) -> float:
            r_pt = math.hypot(px - cx, py - cy)
            r0 = _rad_at(px, py, r_init_pad)
            r1 = _rad_at(px, py, r_targ_pad)
            if r_pt <= r0 - 1.5:
                return 0.0
            if r1 <= r0 + 1e-3:
                return 0.0
            return float(np.clip((r_pt - r0 + 1.5) / max(1.0, r1 - r0), 0.0, 0.85))

        # 4. Nucleate fresh substrate-anchored parallel stress-fiber sheaves & elongated FAs (generation=1)
        new_fibers: list[dict] = []
        new_fas: list[dict] = []

        n_pri = int(local_rng.integers(3, 5)) if is_mixed else int(local_rng.integers(2, 4))
        n_sec = int(local_rng.integers(4, 7)) if is_mixed else int(local_rng.integers(2, 4))
        n_vent = n_pri + n_sec
        lat_span = min(cell["width"] * 0.34, 22.0) if is_mixed else min(cell["width"] * 0.26, 14.0)
        lat_seq = np.linspace(-lat_span, lat_span, n_vent) + local_rng.uniform(-1.8, 1.8, n_vent)
        pri_slots = set(local_rng.choice(n_vent, size=min(n_pri, n_vent), replace=False).tolist())

        for k_i, lat in enumerate(lat_seq):
            f_ang = target_perp + float(local_rng.uniform(-0.09, 0.09))
            ux, uy = math.cos(f_ang), math.sin(f_ang)
            nx_p, ny_p = -uy, ux
            ox_r = cx + float(lat) * nx_p
            oy_r = cy + float(lat) * ny_p
            if math.hypot(ox_r - cx, oy_r - cy) > _rad_at(ox_r, oy_r, r_targ_pad) - 3.5:
                continue
            s_pos = _ray_extent(ox_r, oy_r, ux, uy, 1.0)
            s_neg = _ray_extent(ox_r, oy_r, ux, uy, -1.0)
            if s_pos + s_neg < 24.0:
                continue

            frac0 = float(local_rng.uniform(0.76, 0.91))
            frac1 = float(local_rng.uniform(0.76, 0.91))
            p0_w = (ox_r - s_neg * frac0 * ux, oy_r - s_neg * frac0 * uy)
            p1_w = (ox_r + s_pos * frac1 * ux, oy_r + s_pos * frac1 * uy)
            # Gentle harp-like outward bow matching native fibroblast stress-fiber curvature
            bow = (float(lat) / max(lat_span, 1.0)) * 3.2 + float(local_rng.uniform(-2.0, 2.0))
            ctrl_w = (0.5 * (p0_w[0] + p1_w[0]) + bow * nx_p, 0.5 * (p0_w[1] + p1_w[1]) + bow * ny_p)

            is_pri = (k_i in pri_slots)
            fw = float(local_rng.uniform(0.52, 0.84) if is_pri else local_rng.uniform(0.28, 0.46))
            fb = float(local_rng.uniform(130.0, 198.0) if is_pri else local_rng.uniform(62.0, 114.0))
            dx, dy = p1_w[0] - p0_w[0], p1_w[1] - p0_w[1]
            req_p = max(_needed_prog(*p0_w), _needed_prog(*p1_w))
            stagger = float(local_rng.uniform(0.08, 0.60))
            nuc_th = float(np.clip(max(req_p + 0.06, stagger), 0.08, 0.74))

            f_dict = {
                "type": "ventral",
                "p0": (0.0, 0.0), "p1": (0.0, 0.0), "ctrl": (0.0, 0.0),
                "p0_world": p0_w,
                "p1_world": p1_w,
                "ctrl_world": ctrl_w,
                "orientation_angle": float(math.atan2(dy, dx) % math.pi),
                "length_world": float(math.hypot(dx, dy)),
                "width": fw,
                "brightness": fb,
                "angle_dev": 0.0,
                "maturity": 0.0,
                "hypertrophy": 1.0,
                "generation": 1,
                "nucleation_ext": nuc_th,
            }
            new_fibers.append(f_dict)

            if is_pri:
                fa_sz = float(local_rng.uniform(2.2, 3.7))
                for (px, py), (tx, ty) in (
                    (p0_w, (ctrl_w[0] - p0_w[0], ctrl_w[1] - p0_w[1])),
                    (p1_w, (ctrl_w[0] - p1_w[0], ctrl_w[1] - p1_w[1])),
                ):
                    new_fas.append({
                        "x": 0.0, "y": 0.0,
                        "wx": px, "wy": py,
                        "size": fa_sz,
                        "brightness": float(local_rng.uniform(178.0, 235.0)),
                        "elongated": True,
                        "angle_dev": 0.0,
                        "world_angle": float(math.atan2(ty, tx)),
                        "maturity": 0.0,
                        "generation": 1,
                        "nucleation_ext": max(0.05, nuc_th - 0.05),
                        "fiber_ref": f_dict,
                    })

        # Add 2-4 dorsal reinforcement fibers anchoring inside the elongated vertical poles / buds
        n_dors = int(local_rng.integers(2, 5)) if is_mixed else int(local_rng.integers(1, 3))
        for d_i in range(n_dors):
            sgn = 1.0 if (d_i % 2 == 0) else -1.0
            f_ang = target_perp + float(local_rng.uniform(-0.16, 0.16))
            ux, uy = math.cos(f_ang), math.sin(f_ang)
            nx_p, ny_p = -uy, ux
            lat = float(local_rng.uniform(-lat_span * 0.75, lat_span * 0.75))
            ox_r = cx + lat * nx_p
            oy_r = cy + lat * ny_p
            s_out = _ray_extent(ox_r, oy_r, ux, uy, sgn)
            if s_out < 18.0:
                continue
            s0 = s_out * float(local_rng.uniform(0.80, 0.92))
            s1 = s0 * float(local_rng.uniform(0.24, 0.50))
            p0_w = (ox_r + sgn * s0 * ux, oy_r + sgn * s0 * uy)
            p1_w = (ox_r + sgn * s1 * ux + float(local_rng.uniform(-3.0, 3.0)),
                    oy_r + sgn * s1 * uy + float(local_rng.uniform(-3.0, 3.0)))
            ctrl_w = (0.5 * (p0_w[0] + p1_w[0]) + float(local_rng.uniform(-2.0, 2.0)),
                      0.5 * (p0_w[1] + p1_w[1]) + float(local_rng.uniform(-2.0, 2.0)))
            dx, dy = p1_w[0] - p0_w[0], p1_w[1] - p0_w[1]
            req_p = _needed_prog(*p0_w)
            nuc_th = float(np.clip(max(req_p + 0.06, float(local_rng.uniform(0.14, 0.62))), 0.10, 0.75))
            d_dict = {
                "type": "dorsal",
                "p0": (0.0, 0.0), "p1": (0.0, 0.0), "ctrl": (0.0, 0.0),
                "p0_world": p0_w,
                "p1_world": p1_w,
                "ctrl_world": ctrl_w,
                "orientation_angle": float(math.atan2(dy, dx) % math.pi),
                "length_world": float(math.hypot(dx, dy)),
                "width": float(local_rng.uniform(0.34, 0.62)),
                "brightness": float(local_rng.uniform(82.0, 145.0)),
                "angle_dev": 0.0,
                "maturity": 0.0,
                "hypertrophy": 1.0,
                "generation": 1,
                "nucleation_ext": nuc_th,
            }
            new_fibers.append(d_dict)
            new_fas.append({
                "x": 0.0, "y": 0.0,
                "wx": p0_w[0], "wy": p0_w[1],
                "size": float(local_rng.uniform(1.6, 2.7)),
                "brightness": float(local_rng.uniform(155.0, 215.0)),
                "elongated": True,
                "angle_dev": 0.0,
                "world_angle": float(math.atan2(dy, dx)),
                "maturity": 0.0,
                "generation": 1,
                "nucleation_ext": max(0.05, nuc_th - 0.05),
                "fiber_ref": d_dict,
            })

        # Add 1-2 perinuclear cap fibers aligned along target_perp
        n_cap = 2 if is_mixed else 1
        for _ in range(n_cap):
            f_ang = target_perp + float(local_rng.uniform(-0.07, 0.07))
            ux, uy = math.cos(f_ang), math.sin(f_ang)
            nx_p, ny_p = -uy, ux
            lat = float(local_rng.uniform(-n_ry * 0.55, n_ry * 0.55))
            half_span = max(n_rx, n_ry) * float(local_rng.uniform(1.15, 1.55))
            ox_c = float(nuc_c_world[0]) + lat * nx_p
            oy_c = float(nuc_c_world[1]) + lat * ny_p
            p0_w = (ox_c - half_span * ux, oy_c - half_span * uy)
            p1_w = (ox_c + half_span * ux, oy_c + half_span * uy)
            ctrl_w = (ox_c + float(local_rng.uniform(-2.0, 2.0)) * nx_p,
                      oy_c + float(local_rng.uniform(-2.0, 2.0)) * ny_p)
            dx, dy = p1_w[0] - p0_w[0], p1_w[1] - p0_w[1]
            new_fibers.append({
                "type": "perinuclear_cap",
                "p0": (0.0, 0.0), "p1": (0.0, 0.0), "ctrl": (0.0, 0.0),
                "p0_world": p0_w,
                "p1_world": p1_w,
                "ctrl_world": ctrl_w,
                "orientation_angle": float(math.atan2(dy, dx) % math.pi),
                "length_world": float(math.hypot(dx, dy)),
                "width": float(local_rng.uniform(0.42, 0.72)),
                "brightness": float(local_rng.uniform(95.0, 152.0)),
                "angle_dev": 0.0,
                "maturity": 0.0,
                "hypertrophy": 1.0,
                "generation": 1,
                "nucleation_ext": float(local_rng.uniform(0.10, 0.34)),
            })

        # Replace any prior generation-1 items if stretch direction changed
        cell["fibers"] = [f for f in cell["fibers"] if f.get("generation", 0) == 0] + new_fibers
        cell["focal_adhesions"] = [fa for fa in cell["focal_adhesions"] if fa.get("generation", 0) == 0] + new_fas
        cell["arcs"] = [a for a in cell["arcs"] if a.get("generation", 0) == 0]

        return {
            "target_perp": float(target_perp % math.pi),
            "progress": 0.0,
            "bud_ext": 0.0,
            "lobe_mults": [1.0] * len(cell["lobes"]),
            "lobe_target_mults": lobe_target_mults,
            "polar_buds": polar_buds,
            "rate_scale": rate_scale,
            "partial_extent": partial_extent,
            "hypertrophy_max": hypertrophy_max,
            "is_mixed": is_mixed,
        }

    def _overlaps(self, cx: float, cy: float, min_dist: float = 90.0) -> bool:
        for c in self._cells:
            dx = cx - c["cx"]
            dy = cy - c["cy"]
            if dx * dx + dy * dy < min_dist * min_dist:
                return True
        return False

    def _cell_to_world(self, cell: dict, t: float, lat: float) -> tuple[float, float]:
        ang = cell.get("base_angle", cell["angle"])
        ca = math.cos(ang)
        sa = math.sin(ang)
        return (cell["cx"] + t * ca - lat * sa,
                cell["cy"] + t * sa + lat * ca)

    # ------------------------------------------------------------------
    # Dynamic cell polygon & curve evaluation (world coords -> px)
    # ------------------------------------------------------------------

    def _drug_morph_params(self) -> tuple[float, float, float, bool]:
        """Return (length_mult, width_mult, round_frac, lam_lost)."""
        de = self._drug_effect
        profile = (self._drug_profiles.get(self._drug_name, {})
                   if self._drug_name else {})
        swell = profile.get("cell_swelling", 0.0) * de
        if swell >= 0.0:
            width_mult = 1.0 + swell * 1.15
            length_mult = 1.0 - swell * 0.45
            round_frac = min(0.85, swell * 2.2)
        else:
            width_mult = max(0.55, 1.0 + swell * 0.8)
            length_mult = max(0.60, 1.0 + swell * 0.65)
            round_frac = 0.0
        lam_lost = (de > 0.45 and profile.get("lamellipodium_loss", False)) or (
            self._cold_actin_loss > 0.4
        )
        return length_mult, width_mult, round_frac, lam_lost

    def _eval_scaffold_world(
        self,
        cx: float,
        cy: float,
        frame_angle: float,
        lobes: list[dict],
        arc_meta: list[dict],
        cell_length: float,
        nuc_c_world: np.ndarray,
        n_rx: float,
        n_ry: float,
        nuc_angle_world: float,
        length_mult: float,
        width_mult: float,
        round_frac: float,
        lam_lost: bool,
        ext_scale: float = 1.0,
        lobe_reach_mults: list[float] | None = None,
        ruffle_time: float = 0.0,
    ) -> dict:
        """Evaluate one lobe scaffold (original or remodeling) in fixed world coords."""
        ca = math.cos(frame_angle)
        sa = math.sin(frame_angle)

        def to_world(lx: np.ndarray | float, ly: np.ndarray | float):
            return cx + lx * ca - ly * sa, cy + lx * sa + ly * ca

        # Nucleus center expressed in this scaffold's local frame
        dnx = float(nuc_c_world[0] - cx)
        dny = float(nuc_c_world[1] - cy)
        nuc_c_local = np.array([dnx * ca + dny * sa, -dnx * sa + dny * ca], dtype=np.float64)
        nuc_angle_local = nuc_angle_world - frame_angle

        n_lobes = len(lobes)
        mean_reach = float(np.mean([lb["reach"] for lb in lobes]))
        soma_r = max(n_rx, n_ry) * 1.40 + 4.5
        eff_reaches = []
        for idx_lb, lb in enumerate(lobes):
            r = lb["reach"]
            if lobe_reach_mults is not None and idx_lb < len(lobe_reach_mults):
                r = r * float(lobe_reach_mults[idx_lb])
            if lb["is_lam"] and lam_lost:
                r = max(r * 0.72, cell_length * 0.34)
            ct = math.cos(lb["theta"])
            st = math.sin(lb["theta"])
            r_scaled = r * math.hypot(ct * length_mult, st * width_mult)
            if round_frac > 0.0:
                r_scaled = r_scaled * (1.0 - round_frac) + (mean_reach * 0.68) * round_frac
            if ext_scale < 0.999:
                r_scaled = soma_r + max(0.0, r_scaled - soma_r) * ext_scale
            # Subtle live peripheral lamellipodial breathing under active stretch
            if ruffle_time > 0.0 and round_frac < 0.4:
                breath_amp = 0.024 if lb["is_lam"] else 0.008
                r_scaled *= 1.0 + breath_amp * math.sin(ruffle_time * 0.11 + lb["ruffle_phase"])
            eff_reaches.append(r_scaled)

        lobe_pts_local: list[np.ndarray] = []
        lobe_end_angles: list[tuple[float, float]] = []
        lobe_is_lam: list[bool] = []
        lobe_lam_rims_w: list[np.ndarray] = []
        lobe_lam_polys_w: list[np.ndarray] = []

        for i, lb in enumerate(lobes):
            r_eff = eff_reaches[i]
            is_lam_active = lb["is_lam"] and not lam_lost and round_frac < 0.4 and ext_scale > 0.35
            lobe_is_lam.append(is_lam_active)
            u_arr = _U_TIP_LAM if is_lam_active else _U_TIP_NARROW
            ths = lb["theta"] + u_arr * lb["half_span"]
            r_phase = lb["ruffle_phase"] + (ruffle_time * 0.14 if ruffle_time > 0.0 else 0.0)
            if is_lam_active:
                # Graceful convex flaring fan-cap lamellipodium with delicate scalloped ruffles
                env = 0.80 + 0.22 * np.cos(u_arr * (math.pi * 0.46))
                ruf = (
                    lb["ruffle_amp"] * np.sin(u_arr * lb["ruffle_freq"] * math.pi + r_phase)
                    + 0.42 * lb["ruffle_amp"] * np.cos(u_arr * (lb["ruffle_freq"] + 1.4) * math.pi - 0.6 * ruffle_time * 0.14)
                )
                rs = r_eff * (env + ruf)
            else:
                env = 0.88 + 0.12 * np.cos(u_arr * (math.pi * 0.5))
                ruf = lb["ruffle_amp"] * np.sin(u_arr * 1.5 * math.pi + r_phase * 0.5)
                rs = r_eff * (env + ruf)
            pts_l = np.stack([rs * np.cos(ths), rs * np.sin(ths)], axis=1)
            lobe_pts_local.append(pts_l)
            lobe_end_angles.append((float(ths[0]), float(ths[-1])))
            if is_lam_active:
                wx, wy = to_world(pts_l[:, 0], pts_l[:, 1])
                rim_w = np.stack([wx, wy], axis=1)
                lobe_lam_rims_w.append(rim_w)
                inner_l = pts_l * 0.72 + nuc_c_local * 0.28
                iwx, iwy = to_world(inner_l[::-1, 0], inner_l[::-1, 1])
                crescent_w = np.vstack([rim_w, np.stack([iwx, iwy], axis=1)])
                lobe_lam_polys_w.append(crescent_w)

        poly_local_chunks: list[np.ndarray] = []
        lam_weights_chunks: list[np.ndarray] = []
        concave_arcs_w: list[tuple[np.ndarray, dict]] = []

        for i in range(n_lobes):
            pts_i = lobe_pts_local[i]
            poly_local_chunks.append(pts_i)
            if lobe_is_lam[i]:
                lam_gain = min(1.0, max(0.0, (ext_scale - 0.35) / 0.45)) if ext_scale < 0.999 else 1.0
                w_lam = (np.cos(_U_TIP_LAM * (math.pi * 0.45)) ** 1.15) * lam_gain
                lam_weights_chunks.append(w_lam)
            else:
                lam_weights_chunks.append(np.zeros(len(pts_i), dtype=np.float64))

            j = (i + 1) % n_lobes
            a_pt = pts_i[-1]
            b_pt = lobe_pts_local[j][0]
            am = arc_meta[i]
            k_eff = am["concavity"] * (1.0 - 0.80 * round_frac) * (0.25 + 0.75 * ext_scale)

            th_a = lobe_end_angles[i][1]
            th_b = lobe_end_angles[j][0]
            dth = (th_b - th_a) % (2.0 * math.pi)
            th_mid = th_a + 0.5 * dth
            u_out = np.array([math.cos(th_mid), math.sin(th_mid)], dtype=np.float64)
            t_mid = np.array([-u_out[1], u_out[0]], dtype=np.float64)

            rel_th = th_mid - nuc_angle_local
            r_nuc_dir = (n_rx * n_ry) / max(
                1e-4, math.hypot(n_ry * math.cos(rel_th), n_rx * math.sin(rel_th))
            )
            min_clear = r_nuc_dir * 1.34 + 3.8

            mid_rel = 0.5 * (a_pt + b_pt) - nuc_c_local
            d_chord = float(np.dot(mid_rel, u_out))
            t_chord = float(np.dot(mid_rel, t_mid))

            if d_chord > min_clear:
                d_target = d_chord * (1.0 - k_eff) + min_clear * k_eff
            else:
                d_target = min_clear * (1.04 + 0.16 * (1.0 - k_eff))

            q_target = nuc_c_local + d_target * u_out + (0.55 * t_chord) * t_mid
            ctrl = 2.0 * q_target - 0.5 * (a_pt + b_pt)

            arc_inner = _quad_bezier(a_pt, ctrl, b_pt, _U_ARC)

            if round_frac < 0.35 and ext_scale > 0.25:
                wave = (
                    am["wave_amp"]
                    * ext_scale
                    * _U_ARC_ENV
                    * np.sin(_U_ARC * am["wave_freq"] * math.pi + am["wave_phase"] + ruffle_time * 0.06)
                )
                arc_inner = arc_inner + wave[:, None] * u_out[None, :]
                if am["has_pin"]:
                    pin_bump = am["pin_len"] * ext_scale * np.exp(-((_U_ARC - am["pin_u"]) / 0.11) ** 2)
                    arc_inner = arc_inner + pin_bump[:, None] * u_out[None, :]

            poly_local_chunks.append(arc_inner)
            lam_weights_chunks.append(np.zeros(len(arc_inner), dtype=np.float64))

            arc_full_l = np.vstack([a_pt[None, :], arc_inner, b_pt[None, :]])
            awx, awy = to_world(arc_full_l[:, 0], arc_full_l[:, 1])
            concave_arcs_w.append((np.stack([awx, awy], axis=1), am))

        poly_local = np.vstack(poly_local_chunks)
        lam_weights = np.concatenate(lam_weights_chunks)
        bwx, bwy = to_world(poly_local[:, 0], poly_local[:, 1])
        body_w = np.stack([bwx, bwy], axis=1)

        return {
            "body_w": body_w,
            "lam_weights": lam_weights,
            "concave_arcs_w": concave_arcs_w,
            "lam_rims_w": lobe_lam_rims_w,
            "lam_polys_w": lobe_lam_polys_w,
            "eff_reaches": eff_reaches,
            "lobe_is_lam": lobe_is_lam,
        }

    def _eval_cell_geometry(
        self,
        cell: dict,
        origin_x: float,
        origin_y: float,
        scale: float,
        length_mult: float,
        width_mult: float,
        round_frac: float,
        lam_lost: bool,
    ) -> dict:
        """Compute organic concave-arc cell polygon, arcs, and nucleus in viewport px.

        Uses the cell's immutable substrate base_angle (and fixed remodel_angle when
        extending new protrusions under stretch) so the cell body and nucleus NEVER
        spin rigidly like a propeller.
        """
        base_ang = cell.get("base_angle", cell["angle"])
        ca = math.cos(base_ang)
        sa = math.sin(base_ang)
        cx, cy = cell["cx"], cell["cy"]
        cx_px = (cx - origin_x) * scale
        cy_px = (cy - origin_y) * scale

        def to_px(lx: np.ndarray | float, ly: np.ndarray | float):
            wx = cx + lx * ca - ly * sa
            wy = cy + lx * sa + ly * ca
            return (wx - origin_x) * scale, (wy - origin_y) * scale

        def world_to_px(pts_w: np.ndarray) -> np.ndarray:
            return np.stack([(pts_w[:, 0] - origin_x) * scale,
                             (pts_w[:, 1] - origin_y) * scale], axis=1)

        # Nucleus center & mildly irregular oval polygon (stationary in substrate frame)
        ncx_l = cell["nuc_offset"] * length_mult
        ncy_l = cell["nuc_lat_offset"] * width_mult
        n_rx = cell["nuc_length"] * 0.5
        n_ry = cell["nuc_width"] * 0.5
        a1, p1, a2, p2 = cell["nuc_wobble"]
        wob = 1.0 + a1 * np.cos(2.0 * _NUC_ANGLES + p1) + a2 * np.cos(3.0 * _NUC_ANGLES + p2)
        na_c = math.cos(cell["nuc_angle_dev"])
        na_s = math.sin(cell["nuc_angle_dev"])
        nx_u = n_rx * wob * _NUC_COS
        ny_u = n_ry * wob * _NUC_SIN
        nuc_lx = ncx_l + nx_u * na_c - ny_u * na_s
        nuc_ly = ncy_l + nx_u * na_s + ny_u * na_c
        nuc_px_x, nuc_px_y = to_px(nuc_lx, nuc_ly)
        nuc_poly = np.stack([nuc_px_x, nuc_px_y], axis=1)
        nuc_center_px = np.array(to_px(ncx_l, ncy_l), dtype=np.float64)
        nuc_c_world = np.array([
            cx + ncx_l * ca - ncy_l * sa,
            cy + ncx_l * sa + ncy_l * ca,
        ], dtype=np.float64)
        nuc_angle_world = base_ang + cell["nuc_angle_dev"]

        rem = cell.get("remodel")
        reinf = cell.get("reinforce")
        ruffle_time = float(cell.get("stretch_time", 0.0))

        def _outer_arc_segments(arc_w: np.ndarray, r_env_grid: np.ndarray) -> list[np.ndarray]:
            adx = arc_w[:, 0] - cx
            ady = arc_w[:, 1] - cy
            a_ang = np.arctan2(ady, adx)
            a_rad = np.hypot(adx, ady)
            r_env = np.interp(
                a_ang,
                np.concatenate(([_POLAR_ANGLES[-1] - 2.0 * math.pi], _POLAR_ANGLES, [_POLAR_ANGLES[0] + 2.0 * math.pi])),
                np.concatenate(([r_env_grid[-1]], r_env_grid, [r_env_grid[0]])),
            )
            on_edge = a_rad >= (r_env - 2.2)
            segs = []
            start = None
            for k_i, flag in enumerate(on_edge):
                if flag and start is None:
                    start = k_i
                elif not flag and start is not None:
                    if k_i - start >= 2:
                        segs.append(arc_w[start:k_i])
                    start = None
            if start is not None and len(arc_w) - start >= 2:
                segs.append(arc_w[start:])
            return segs

        if rem is None or (rem["new_ext"] <= 1e-4 and rem["old_ext"] >= 0.999):
            lobe_mults = reinf["lobe_mults"] if reinf is not None else None
            sc = self._eval_scaffold_world(
                cx, cy, base_ang, cell["lobes"], cell["arc_meta"], cell["length"],
                nuc_c_world, n_rx, n_ry, nuc_angle_world,
                length_mult, width_mult, round_frac, lam_lost, ext_scale=1.0,
                lobe_reach_mults=lobe_mults, ruffle_time=ruffle_time,
            )
            has_buds = (
                reinf is not None
                and bool(reinf.get("polar_buds"))
                and float(reinf.get("bud_ext", 0.0)) > 1e-4
                and round_frac < 0.45
            )
            if not has_buds:
                body_poly = world_to_px(sc["body_w"])
                lam_weights = sc["lam_weights"]
                concave_arcs_px = [(world_to_px(aw), am, 1.0) for aw, am in sc["concave_arcs_w"]]
                lobe_lam_rims_px = [world_to_px(rw) for rw in sc["lam_rims_w"]]
                lobe_lam_polys_px = [world_to_px(pw) for pw in sc["lam_polys_w"]]
            else:
                bud_ext = float(reinf["bud_ext"])
                r_blend, lw_blend = _sample_contour_polar(sc["body_w"], sc["lam_weights"], cx, cy)
                lobe_lam_rims_px = [world_to_px(rw) for rw in sc["lam_rims_w"]]
                lobe_lam_polys_px = [world_to_px(pw) for pw in sc["lam_polys_w"]]
                for bud in reinf["polar_buds"]:
                    da = np.arctan2(
                        np.sin(_POLAR_ANGLES - bud["world_angle"]),
                        np.cos(_POLAR_ANGLES - bud["world_angle"]),
                    )
                    env = np.exp(-0.5 * (da / bud["half_width"]) ** 2)
                    ruf = 1.0 + 0.025 * np.sin(da * 7.0 + bud["ruffle_phase"] + ruffle_time * 0.14)
                    delta_r = np.maximum(0.0, bud["target_reach"] - r_blend) * bud_ext * env * ruf
                    r_blend = r_blend + delta_r
                    if not lam_lost:
                        lw_bud = (env ** 1.4) * min(1.0, bud_ext * 1.35)
                        lw_blend = np.maximum(lw_blend, lw_bud)
                        if bud_ext > 0.25:
                            u_bud = np.linspace(-1.0, 1.0, 17)
                            th_bud = bud["world_angle"] + u_bud * (bud["half_width"] * 1.15)
                            r_bud_rim = np.interp(
                                np.arctan2(np.sin(th_bud), np.cos(th_bud)),
                                np.concatenate(([_POLAR_ANGLES[-1] - 2.0 * math.pi], _POLAR_ANGLES, [_POLAR_ANGLES[0] + 2.0 * math.pi])),
                                np.concatenate(([r_blend[-1]], r_blend, [r_blend[0]])),
                            )
                            rim_w = np.stack([cx + r_bud_rim * np.cos(th_bud), cy + r_bud_rim * np.sin(th_bud)], axis=1)
                            inner_w = rim_w * 0.72 + nuc_c_world * 0.28
                            crescent_w = np.vstack([rim_w, inner_w[::-1]])
                            lobe_lam_rims_px.append(world_to_px(rim_w))
                            lobe_lam_polys_px.append(world_to_px(crescent_w))

                bx_w = cx + r_blend * _POLAR_COS
                by_w = cy + r_blend * _POLAR_SIN
                body_poly = np.stack([(bx_w - origin_x) * scale, (by_w - origin_y) * scale], axis=1)
                lam_weights = lw_blend
                concave_arcs_px = []
                for aw, am in sc["concave_arcs_w"]:
                    for seg in _outer_arc_segments(aw, r_blend):
                        concave_arcs_px.append((world_to_px(seg), am, 1.0))

            eff_reaches = sc["eff_reaches"]
            lobe_is_lam = sc["lobe_is_lam"]
        else:
            old_ext = float(rem["old_ext"])
            new_ext = float(rem["new_ext"])
            sc_old = self._eval_scaffold_world(
                cx, cy, base_ang, cell["lobes"], cell["arc_meta"], cell["length"],
                nuc_c_world, n_rx, n_ry, nuc_angle_world,
                length_mult, width_mult, round_frac, lam_lost, ext_scale=old_ext,
                ruffle_time=ruffle_time,
            )
            sc_new = self._eval_scaffold_world(
                cx, cy, rem["remodel_angle"], rem["lobes"], rem["arc_meta"], rem["length"],
                nuc_c_world, n_rx, n_ry, nuc_angle_world,
                length_mult, width_mult, round_frac, lam_lost, ext_scale=new_ext,
                ruffle_time=ruffle_time,
            )

            # Smooth non-rotating world-polar union of retracting old lobes & extending new lobes
            r_old, lw_old = _sample_contour_polar(sc_old["body_w"], sc_old["lam_weights"], cx, cy)
            r_new, lw_new = _sample_contour_polar(sc_new["body_w"], sc_new["lam_weights"], cx, cy)
            eps = 2.8
            r_blend = 0.5 * (r_old + r_new + np.sqrt((r_old - r_new) ** 2 + eps * eps)) - 0.5 * eps
            r_blend = np.maximum(r_blend, np.maximum(r_old, r_new))
            bx_w = cx + r_blend * _POLAR_COS
            by_w = cy + r_blend * _POLAR_SIN
            body_poly = np.stack([(bx_w - origin_x) * scale, (by_w - origin_y) * scale], axis=1)
            lam_weights = np.maximum(lw_old, lw_new)

            concave_arcs_px = []
            if old_ext > 0.12:
                a_old = float(old_ext ** 1.35)
                for aw, am in sc_old["concave_arcs_w"]:
                    for seg in _outer_arc_segments(aw, r_blend):
                        concave_arcs_px.append((world_to_px(seg), am, a_old))
            if new_ext > 0.12:
                a_new = float(new_ext ** 1.20)
                for aw, am in sc_new["concave_arcs_w"]:
                    for seg in _outer_arc_segments(aw, r_blend):
                        concave_arcs_px.append((world_to_px(seg), am, a_new))

            lobe_lam_rims_px = []
            lobe_lam_polys_px = []
            if old_ext > 0.40:
                lobe_lam_rims_px.extend(world_to_px(rw) for rw in sc_old["lam_rims_w"])
                lobe_lam_polys_px.extend(world_to_px(pw) for pw in sc_old["lam_polys_w"])
            if new_ext > 0.40:
                lobe_lam_rims_px.extend(world_to_px(rw) for rw in sc_new["lam_rims_w"])
                lobe_lam_polys_px.extend(world_to_px(pw) for pw in sc_new["lam_polys_w"])

            eff_reaches = sc_old["eff_reaches"]
            lobe_is_lam = sc_old["lobe_is_lam"]

        return {
            "body_poly": body_poly,
            "lam_weights": lam_weights,
            "nuc_poly": nuc_poly,
            "nuc_center_px": nuc_center_px,
            "cell_center_px": np.array([cx_px, cy_px], dtype=np.float64),
            "concave_arcs_px": concave_arcs_px,
            "lam_rims_px": lobe_lam_rims_px,
            "lam_polys_px": lobe_lam_polys_px,
            "eff_reaches": eff_reaches,
            "lobe_is_lam": lobe_is_lam,
            "to_px": to_px,
            "origin_x": origin_x,
            "origin_y": origin_y,
            "scale": scale,
            "ca": ca,
            "sa": sa,
            "ncx_l": ncx_l,
            "ncy_l": ncy_l,
        }

    # ------------------------------------------------------------------
    # Direct-to-viewport rendering (all 3 channels)
    # ------------------------------------------------------------------

    def _viewport_params(self) -> tuple[float, float, float, int, int]:
        """Compute (origin_x, origin_y, scale, out_h, out_w) matching SimBase._crop_fov."""
        vb = self._viewport_bounds(clamp=True, snap_int=True)
        return vb.x0, vb.y0, vb.scale, vb.out_h, vb.out_w

    def _visible_cells(self, x0: float, y0: float, fov_world: float) -> list[dict]:
        vis = []
        pad = 110.0
        x1 = x0 + fov_world + pad
        y1 = y0 + fov_world + pad
        for c in self._cells:
            if (x0 - pad) <= c["cx"] <= x1 and (y0 - pad) <= c["cy"] <= y1:
                vis.append(c)
        return vis

    def _paste_texture(
        self,
        shape: tuple[int, int],
        cells: list[dict],
        geoms: list[dict],
        kind: str,
        scale: float,
        anchor_key: str = "cell_center_px",
    ) -> np.ndarray:
        """Paste periodic Fourier noise tile over each visible cell's bounding box."""
        h, w = shape
        tex = np.zeros((h, w), dtype=np.float32)
        tile = _get_tile(kind, scale)
        n = tile.shape[0]
        for c, g in zip(cells, geoms):
            pts = g["nuc_poly"] if anchor_key == "nuc_center_px" else g["body_poly"]
            x0 = max(0, int(pts[:, 0].min()) - 2)
            y0 = max(0, int(pts[:, 1].min()) - 2)
            x1 = min(w, int(pts[:, 0].max()) + 3)
            y1 = min(h, int(pts[:, 1].max()) + 3)
            if x1 <= x0 or y1 <= y0:
                continue
            a = g[anchor_key]
            ox = int(c["tex_off"][0] * n)
            oy = int(c["tex_off"][1] * n)
            ix = (np.arange(x0, x1) - int(round(a[0])) + ox) % n
            iy = (np.arange(y0, y1) - int(round(a[1])) + oy) % n
            tex[y0:y1, x0:x1] = tile[iy[:, None], ix[None, :]]
        return tex

    def _build_thickness_and_masks(
        self,
        shape: tuple[int, int],
        geoms: list[dict],
        scale: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute 3D perinuclear thickness dome T, soft body mask, and lamellipodium mask."""
        h, w = shape
        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        dome_u8 = np.zeros((h, w), dtype=np.uint8)
        lam_u8 = np.zeros((h, w), dtype=np.uint8)

        body_i = [np.rint(g["body_poly"]).astype(np.int32) for g in geoms]
        for bp in body_i:
            cv2.fillPoly(mask_u8, [bp], 255, lineType=cv2.LINE_AA)

        lam_polys = [
            np.rint(lp).astype(np.int32)
            for g in geoms
            for lp in g["lam_polys_px"]
        ]
        for lp in lam_polys:
            cv2.fillPoly(lam_u8, [lp], 255, lineType=cv2.LINE_AA)

        # Nested contour rings pulling lamellipodium vertices strongly inward so
        # lamellipodia stay razor-thin while the perinuclear soma rises to T ~ 1.0
        ring_specs = (
            (1.00, 0.15, 0.28),
            (0.75, 0.42, 0.60),
            (0.54, 0.70, 0.80),
            (0.35, 0.94, 0.90),
        )
        for s_ring, lv, lam_pull in ring_specs:
            val_ring = int(round(lv * 255))
            for g in geoms:
                anchor = g["nuc_center_px"]
                pts = g["body_poly"]
                lw = g["lam_weights"][:, None]
                eff_s = s_ring * (1.0 - lam_pull * lw)
                ring_pts = anchor + eff_s * (pts - anchor)
                cv2.fillPoly(dome_u8, [np.rint(ring_pts).astype(np.int32)], val_ring, lineType=cv2.LINE_AA)

        for g in geoms:
            cv2.fillPoly(dome_u8, [np.rint(g["nuc_poly"]).astype(np.int32)], 255, lineType=cv2.LINE_AA)

        mask_f = mask_u8.astype(np.float32) / 255.0
        lam_f = _blur(lam_u8.astype(np.float32) / 255.0, 2.2 * scale) * mask_f
        dome_f = _blur(dome_u8.astype(np.float32) / 255.0, 3.0 * scale)
        T = np.maximum(dome_f, 0.08 * mask_f) * mask_f
        return T, mask_f, lam_f

    def _build_nuclei_fields(
        self,
        shape: tuple[int, int],
        cells: list[dict],
        geoms: list[dict],
        scale: float,
        weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute soft lens-domed nucleus field and nucleoli mask."""
        h, w = shape
        nuc_u8 = np.zeros((h, w), dtype=np.uint8)
        nucl_u8 = np.zeros((h, w), dtype=np.uint8)

        max_w = 1.0 if weights is None else float(max(weights.max(), 1e-6))

        for idx, (c, g) in enumerate(zip(cells, geoms)):
            w_norm = 1.0 if weights is None else float(weights[idx] / max_w)
            npoly = g["nuc_poly"]
            nc = g["nuc_center_px"]

            outer_v = int(round(192.0 * w_norm))
            inner_v = int(round(255.0 * w_norm))
            cv2.fillPoly(nuc_u8, [np.rint(npoly).astype(np.int32)], outer_v, lineType=cv2.LINE_AA)
            inner = np.rint(nc + 0.62 * (npoly - nc)).astype(np.int32)
            cv2.fillPoly(nuc_u8, [inner], inner_v, lineType=cv2.LINE_AA)

            na_c = math.cos(c["nuc_angle_dev"])
            na_s = math.sin(c["nuc_angle_dev"])
            n_rx = c["nuc_length"] * 0.5
            n_ry = c["nuc_width"] * 0.5
            to_px = g["to_px"]
            for nx_f, ny_f, nr_um in c["nucleoli"]:
                rpx = nr_um * scale
                if rpx < 0.7:
                    continue
                ux = nx_f * n_rx
                uy = ny_f * n_ry
                lx = g["ncx_l"] + ux * na_c - uy * na_s
                ly = g["ncy_l"] + ux * na_s + uy * na_c
                px, py = to_px(lx, ly)
                cv2.circle(
                    nucl_u8,
                    (int(round(px * 4.0)), int(round(py * 4.0))),
                    max(1, int(round(rpx * 4.0))),
                    255, -1, lineType=cv2.LINE_AA, shift=2,
                )

        nuc_f = _blur(nuc_u8.astype(np.float32) * (max_w / 255.0), 0.80 * scale)
        nucl_f = _blur(nucl_u8.astype(np.float32) / 255.0, 0.35 * scale)
        return nuc_f, nucl_f

    def _fiber_points_px(self, cell: dict, g: dict, fiber: dict,
                         length_mult: float, width_mult: float,
                         round_frac: float) -> np.ndarray:
        """Evaluate substrate-pinned stress fiber polyline in viewport px.

        Stress fibers are anchored to the glass via fixed focal adhesions stored in
        world coordinates (p0_world, ctrl_world, p1_world) so they disassemble and
        reassemble in place without ever gliding or rotating rigidly.
        """
        if "p0_world" in fiber:
            p0_w = np.array(fiber["p0_world"], dtype=np.float64)
            p1_w = np.array(fiber["p1_world"], dtype=np.float64)
            ctrl_w = np.array(fiber["ctrl_world"], dtype=np.float64)
            pts_w = _quad_bezier(p0_w, ctrl_w, p1_w, _U_FIBER)
            ox = g["origin_x"]
            oy = g["origin_y"]
            sc = g["scale"]
            return np.stack([(pts_w[:, 0] - ox) * sc, (pts_w[:, 1] - oy) * sc], axis=1)

        to_px = g["to_px"]
        p0 = np.array([fiber["p0"][0] * length_mult, fiber["p0"][1] * width_mult], dtype=np.float64)
        p1 = np.array([fiber["p1"][0] * length_mult, fiber["p1"][1] * width_mult], dtype=np.float64)
        ctrl = np.array([fiber["ctrl"][0] * length_mult, fiber["ctrl"][1] * width_mult], dtype=np.float64)
        pts_l = _quad_bezier(p0, ctrl, p1, _U_FIBER)
        px, py = to_px(pts_l[:, 0], pts_l[:, 1])
        return np.stack([px, py], axis=1)

    @staticmethod
    def _draw_tapered_polyline(
        canvas: np.ndarray,
        pts: np.ndarray,
        val: int,
        lw: int,
        fade_start: bool = True,
        fade_end: bool = True,
    ) -> None:
        """Draw a polyline with softly tapered endpoints to avoid harsh stick tips."""
        n = len(pts)
        if n < 4:
            pts_s = np.rint(pts * 4.0).astype(np.int32)
            cv2.polylines(canvas, [pts_s], False, val, lw, lineType=cv2.LINE_AA, shift=2)
            return
        k = max(2, n // 5)
        mid_s = np.rint(pts[k - 1 : n - k + 1] * 4.0).astype(np.int32)
        cv2.polylines(canvas, [mid_s], False, val, lw, lineType=cv2.LINE_AA, shift=2)
        v_s = int(val * 0.62) if fade_start else val
        v_e = int(val * 0.58) if fade_end else val
        lw_end = max(1, lw - 1) if lw > 1 else 1
        cv2.polylines(canvas, [np.rint(pts[:k] * 4.0).astype(np.int32)],
                      False, v_s, lw_end, lineType=cv2.LINE_AA, shift=2)
        cv2.polylines(canvas, [np.rint(pts[n - k:] * 4.0).astype(np.int32)],
                      False, v_e, lw_end, lineType=cv2.LINE_AA, shift=2)

    def _build_nucleoli_domes(
        self,
        shape: tuple[int, int],
        cells: list[dict],
        geoms: list[dict],
        scale: float,
    ) -> np.ndarray:
        """Render analytical 3D raised spherical nucleoli hemispheres for crisp DIC marbles."""
        h, w = shape
        domes = np.zeros((h, w), dtype=np.float32)
        for c, g in zip(cells, geoms):
            na_c = math.cos(c["nuc_angle_dev"])
            na_s = math.sin(c["nuc_angle_dev"])
            n_rx = c["nuc_length"] * 0.5
            n_ry = c["nuc_width"] * 0.5
            to_px = g["to_px"]
            for nx_f, ny_f, nr_um in c["nucleoli"]:
                rpx = nr_um * scale
                if rpx < 0.75:
                    continue
                ux = nx_f * n_rx
                uy = ny_f * n_ry
                lx = g["ncx_l"] + ux * na_c - uy * na_s
                ly = g["ncy_l"] + ux * na_s + uy * na_c
                px, py = to_px(lx, ly)
                rad = int(math.ceil(rpx)) + 1
                bx0 = max(0, int(px) - rad)
                by0 = max(0, int(py) - rad)
                bx1 = min(w, int(px) + rad + 1)
                by1 = min(h, int(py) + rad + 1)
                if bx1 <= bx0 or by1 <= by0:
                    continue
                yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
                rr2 = ((xx - px) ** 2 + (yy - py) ** 2) / (rpx * rpx)
                hemi = np.sqrt(np.clip(1.0 - rr2, 0.0, 1.0))
                np.maximum(domes[by0:by1, bx0:bx1], hemi, out=domes[by0:by1, bx0:bx1])
        return domes

    def _build_organelles_field(
        self,
        shape: tuple[int, int],
        cells: list[dict],
        geoms: list[dict],
        scale: float,
        length_mult: float,
        width_mult: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render cell-local discrete glistening perinuclear vesicles, lysosomes & lipid droplets.

        All organelles live in cell-local coordinates with subtle live Brownian jiggle
        so they move coherently with migrating fibroblasts (zero gliding wallpaper!).
        Returns ``(org_opd_f32, lipid_hi_f32)``.
        """
        h, w = shape
        org_u8 = np.zeros((h, w), dtype=np.uint8)
        lip_u8 = np.zeros((h, w), dtype=np.uint8)
        t_now = float(self._time)
        has_org = False
        has_lip = False

        for c, g in zip(cells, geoms):
            orgs = c.get("organelles")
            if orgs is None or len(orgs) == 0:
                continue
            ca = g["ca"]
            sa = g["sa"]
            cx = c["cx"]
            cy = c["cy"]
            ox = g["origin_x"]
            oy = g["origin_y"]

            lx = orgs[:, 0] * length_mult
            ly = orgs[:, 1] * width_mult
            r_um = orgs[:, 2]
            amp = orgs[:, 3]
            ph = orgs[:, 4]

            # Subtle live cell-local intracellular vesicle jiggle (±0.28 um)
            if t_now > 0.0:
                lx = lx + 0.28 * np.sin(0.55 * t_now + ph)
                ly = ly + 0.28 * np.cos(0.47 * t_now + ph * 1.3)

            wx = cx + lx * ca - ly * sa
            wy = cy + lx * sa + ly * ca
            px_a = (wx - ox) * scale
            py_a = (wy - oy) * scale
            rp_a = r_um * scale

            vis = (px_a >= -4.0) & (px_a <= w + 4.0) & (py_a >= -4.0) & (py_a <= h + 4.0) & (rp_a >= 0.40)
            if not np.any(vis):
                continue
            has_org = True
            px_s = np.rint(px_a[vis] * 4.0).astype(np.int32)
            py_s = np.rint(py_a[vis] * 4.0).astype(np.int32)
            rp_s = np.maximum(2, np.rint(rp_a[vis] * 4.0).astype(np.int32))
            val_a = np.clip(np.rint(amp[vis] * 240.0), 65, 255).astype(np.int32)
            is_lip = r_um[vis] >= 0.94

            for xk, yk, rk, vk, lk in zip(
                px_s.tolist(), py_s.tolist(), rp_s.tolist(), val_a.tolist(), is_lip.tolist()
            ):
                cv2.circle(org_u8, (xk, yk), rk, vk, -1, lineType=cv2.LINE_AA, shift=2)
                if rk >= 4:
                    cv2.circle(org_u8, (xk, yk), max(1, rk // 2), min(255, int(vk * 1.18)), -1, lineType=cv2.LINE_AA, shift=2)
                if lk:
                    has_lip = True
                    cv2.circle(lip_u8, (xk, yk), rk, vk, -1, lineType=cv2.LINE_AA, shift=2)

        org_f = (
            cv2.GaussianBlur(org_u8.astype(np.float32) * (1.0 / 255.0), (0, 0), max(0.32, 0.26 * scale))
            if has_org else np.zeros((h, w), dtype=np.float32)
        )
        lip_f = (
            cv2.GaussianBlur(lip_u8.astype(np.float32) * (1.0 / 255.0), (0, 0), max(0.38, 0.34 * scale))
            if has_lip else np.zeros((h, w), dtype=np.float32)
        )
        return org_f, lip_f

    # ── Mode 0: 40x Nomarski DIC Transmitted Light ─────────────────────

    def _render_phase_vp(
        self,
        cells: list[dict],
        geoms: list[dict],
        x0: float,
        y0: float,
        scale: float,
        shape: tuple[int, int],
        length_mult: float,
        width_mult: float,
        round_frac: float,
        lam_lost: bool,
    ) -> np.ndarray:
        """Render photorealistic 40x Nomarski DIC micrograph straight into viewport pixels."""
        field = self._render_tx_fields_vp(
            cells, geoms, x0, y0, scale, shape,
            length_mult, width_mult, round_frac, lam_lost,
        )
        h, w = shape
        sqrt_s = math.sqrt(max(scale, 0.25))

        # Dual-scale Nomarski Wollaston directional shear derivative along 45 deg
        # (upper-left facing slopes -> crisp bright highlight; lower-right -> deep shadow!)
        opd = field.opd
        opd_fine = cv2.GaussianBlur(opd, (0, 0), max(0.30, 0.32 * sqrt_s))
        opd_broad = _blur(opd, max(1.15, 1.55 * sqrt_s))
        abs_s = cv2.GaussianBlur(field.absorb, (0, 0), max(0.45, 0.42 * sqrt_s))

        # Upper-left illumination shear vector (cos 45, sin 45)
        cs = np.float32(0.70710678)
        sn = np.float32(0.70710678)

        gx_f = cv2.Sobel(opd_fine, cv2.CV_32F, 1, 0, ksize=3)
        gy_f = cv2.Sobel(opd_fine, cv2.CV_32F, 0, 1, ksize=3)
        gx_b = cv2.Sobel(opd_broad, cv2.CV_32F, 1, 0, ksize=3)
        gy_b = cv2.Sobel(opd_broad, cv2.CV_32F, 0, 1, ksize=3)

        gain_f = np.float32(0.125 * 5.8 * sqrt_s)
        gain_b = np.float32(0.125 * 4.2 * sqrt_s)
        shear = (gx_f * cs + gy_f * sn) * gain_f + (gx_b * cs + gy_b * sn) * gain_b

        # Smooth photographic DIC tone curve on clean neutral medium-gray glass (~143)
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        img = np.full((h, w), 143.0, dtype=np.float32)
        img += np.float32(self._bg_grad_x) * xx + np.float32(self._bg_grad_y) * yy
        img += np.tanh(shear) * np.float32(98.0) - abs_s * np.float32(22.0)

        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def _draw_refractile_sphere(img: np.ndarray, cx: float, cy: float, r: float):
        """Draw a soft realistic refractile rounded particle/dead cell in phase contrast."""
        h, w = img.shape
        rad = int(math.ceil(r * 2.4)) + 2
        x0 = max(0, int(cx) - rad)
        y0 = max(0, int(cy) - rad)
        x1 = min(w, int(cx) + rad + 1)
        y1 = min(h, int(cy) + rad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dist = np.hypot(xx - cx, yy - cy) / max(r, 1.0)
        bright_halo = 34.0 * np.exp(-((dist - 1.10) / 0.52) ** 2)
        dark_ring = -14.0 * np.exp(-((dist - 0.72) / 0.30) ** 2)
        bright_core = 48.0 * np.exp(-(dist / 0.62) ** 2)
        img[y0:y1, x0:x1] += bright_halo + dark_ring + bright_core

    # ── Mode 1: DAPI Nuclear Fluorescence ──────────────────────────────

    def _render_dapi_vp(
        self,
        cells: list[dict],
        geoms: list[dict],
        scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Render organically textured DAPI nuclei with chromatin mottling & dark nucleoli."""
        h, w = shape
        bg = 4.0
        if not cells:
            return np.full((h, w), int(bg), dtype=np.uint8)

        exprs = np.array([c["expr_dapi"] for c in cells], dtype=np.float32)
        nd, nucl = self._build_nuclei_fields(shape, cells, geoms, scale, weights=exprs)
        nd_unit = np.clip(nd / np.maximum(exprs.max(), 1.0), 0.0, 1.0)

        if scale >= 0.45:
            med_tex = self._paste_texture(shape, cells, geoms, "med", scale,
                                          anchor_key="nuc_center_px")
            fine_tex = self._paste_texture(shape, cells, geoms, "fine", scale,
                                           anchor_key="nuc_center_px")
            chromatin = (
                1.0
                + 0.22 * np.clip(med_tex, -2.0, 2.0)
                + 0.11 * np.clip(fine_tex, -2.0, 2.0)
            )
        else:
            chromatin = 1.0

        # Bright pericentric heterochromatin chromocenters
        cc_u8 = np.zeros((h, w), dtype=np.uint8)
        for c, g in zip(cells, geoms):
            na_c = math.cos(c["nuc_angle_dev"])
            na_s = math.sin(c["nuc_angle_dev"])
            n_rx = c["nuc_length"] * 0.5
            n_ry = c["nuc_width"] * 0.5
            to_px = g["to_px"]
            for fx, fy, fr_um, famp in c["chromocenters"]:
                rpx = fr_um * scale
                if rpx < 0.5:
                    continue
                ux = fx * n_rx
                uy = fy * n_ry
                lx = g["ncx_l"] + ux * na_c - uy * na_s
                ly = g["ncy_l"] + ux * na_s + uy * na_c
                px, py = to_px(lx, ly)
                cv2.circle(
                    cc_u8,
                    (int(round(px * 4.0)), int(round(py * 4.0))),
                    max(1, int(round(rpx * 4.0))),
                    int(round(famp * 255.0)), -1, lineType=cv2.LINE_AA, shift=2,
                )
        cc_f = _blur(cc_u8.astype(np.float32) / 255.0, 0.55 * scale)

        rim = np.clip(_blur(nd_unit, 0.95 * scale) - nd_unit, 0.0, None)

        sig = 162.0 * nd * chromatin * (1.0 - 0.74 * nucl)
        sig += 82.0 * cc_f * (nd > 0.14) * (1.0 - 0.80 * nucl)
        sig += 16.0 * rim * (nd > 0.05)

        # Subtle widefield nuclear glow
        sig += 0.11 * _blur(sig, 4.0 * scale)

        return np.clip(bg + sig, 0.0, 255.0).astype(np.uint8)

    # ── Mode 2: Phalloidin F-Actin Cytoskeleton ────────────────────────

    def _render_actin_vp(
        self,
        cells: list[dict],
        geoms: list[dict],
        scale: float,
        shape: tuple[int, int],
        length_mult: float,
        width_mult: float,
        round_frac: float,
        lam_lost: bool,
    ) -> np.ndarray:
        """Render realistic phalloidin F-actin web, cortical arcs, FAs, and lamellipodia."""
        h, w = shape
        bg = 4.0
        if not cells:
            return np.full((h, w), int(bg), dtype=np.uint8)

        de = self._drug_effect
        profile = (self._drug_profiles.get(self._drug_name, {})
                   if self._drug_name else {})
        fiber_mult = max(0.0, 1.0 - de * profile.get("fiber_dimming", 0.0))
        fa_mult = max(0.0, 1.0 - de * profile.get("fa_dimming", 0.0))

        cold = self._cold_actin_loss
        if cold > 0.0:
            fiber_mult *= (1.0 - cold * 0.85)
            fa_mult *= (1.0 - cold * 0.70)

        cyto_mult = max(0.24, 1.0 - de * 0.45) * (1.0 - cold * 0.35)

        # 1. Thickness dome, body mask, lamellipodium mask, and nuclear shadow
        T, mask_f, lam_f = self._build_thickness_and_masks(shape, geoms, scale)
        mask_soft = _blur(mask_f, 0.55 * scale)
        nm, _ = self._build_nuclei_fields(shape, cells, geoms, scale)
        nm = np.minimum(nm, 1.0)

        # Fast per-cell expression map
        expr_u8 = np.zeros((h, w), dtype=np.uint8)
        for c, g in zip(cells, geoms):
            ev = int(np.clip(round(c["expr_actin"] * 180.0), 1, 255))
            cv2.fillPoly(expr_u8, [np.rint(g["body_poly"]).astype(np.int32)],
                         ev, lineType=cv2.LINE_AA)
        expr_map = _blur(expr_u8.astype(np.float32) * (1.0 / 180.0), 0.8 * scale)

        # 2. Lush organically mottled cytoplasmic F-actin veil with clear nuclear exclusion shadow
        if scale >= 0.45:
            med_tex = self._paste_texture(shape, cells, geoms, "med", scale)
            fine_tex = self._paste_texture(shape, cells, geoms, "fine", scale)
            cyto_tex = (
                1.0
                + 0.28 * np.clip(med_tex, -1.8, 1.8)
                + 0.16 * np.clip(fine_tex, -1.8, 1.8)
            )
        else:
            cyto_tex = 1.0

        cyto_sig = (
            (28.0 + 46.0 * T)
            * (1.0 - 0.56 * nm)
            * (1.0 - 0.22 * lam_f)
            * cyto_tex
            * expr_map
            * cyto_mult
            * mask_soft
        )

        # 3. Delicate multi-scale stress-fiber sheaves, cortical cables, FAs, lamellipodia
        pri_acc = np.zeros((h, w), dtype=np.float32)
        sec_acc = np.zeros((h, w), dtype=np.float32)
        fa_u8 = np.zeros((h, w), dtype=np.uint8)
        lam_u8 = np.zeros((h, w), dtype=np.uint8)

        scratch_pri = np.zeros((h, w), dtype=np.uint8)
        scratch_sec = np.zeros((h, w), dtype=np.uint8)

        for c, g in zip(cells, geoms):
            ce = c["expr_actin"]
            bp = g["body_poly"]
            bx0 = max(0, int(bp[:, 0].min()) - 14)
            by0 = max(0, int(bp[:, 1].min()) - 14)
            bx1 = min(w, int(bp[:, 0].max()) + 15)
            by1 = min(h, int(bp[:, 1].max()) + 15)
            if bx1 <= bx0 or by1 <= by0:
                continue

            scratch_pri[by0:by1, bx0:bx1] = 0
            scratch_sec[by0:by1, bx0:bx1] = 0

            if fiber_mult > 0.05:
                # 3a. Concave cortical actin cables with organic per-arc intensity variation
                nc = g["nuc_center_px"]
                for arc_px, am, arc_alpha in g["concave_arcs_px"]:
                    if arc_alpha < 0.04:
                        continue
                    phys_w = am["cortex_w"] * scale
                    lw = max(1, int(round(phys_w)))
                    cov = min(1.0, phys_w / lw)
                    cb = int(np.clip(am["cortex_b"] * fiber_mult * ce * cov * arc_alpha, 0, 255))
                    if cb < 5:
                        continue
                    self._draw_tapered_polyline(scratch_pri, arc_px, cb, lw,
                                                fade_start=True, fade_end=True)
                    # Fine companion sub-cortical fibrils curving inside the margin
                    for frac_in, b_fac in ((0.032, 0.56), (0.068, 0.36)):
                        in_arc = arc_px + frac_in * (nc - arc_px)
                        w_in = max(1, int(round(0.40 * scale)))
                        cov_in = min(1.0, (0.40 * scale) / w_in)
                        c_in = int(np.clip(am["cortex_b"] * fiber_mult * ce * b_fac * cov_in * arc_alpha, 0, 255))
                        self._draw_tapered_polyline(scratch_sec, in_arc, c_in, w_in)

                # 3b. Substrate-anchored ventral, dorsal, and perinuclear cap stress fibers
                for f in c["fibers"]:
                    mat = float(f.get("maturity", 1.0))
                    if mat < 0.03:
                        continue
                    hyp = float(f.get("hypertrophy", 1.0))
                    phys_w = f["width"] * 0.82 * (0.55 + 0.45 * mat) * (0.45 + 0.55 * hyp) * scale
                    lw = max(1, int(round(phys_w)))
                    cov = min(1.0, phys_w / lw)
                    fb = int(np.clip(f["brightness"] * 0.94 * mat * hyp * fiber_mult * ce * cov, 0, 255))
                    if fb < 5:
                        continue
                    pts = self._fiber_points_px(c, g, f, length_mult, width_mult, round_frac)
                    is_fine = (f["width"] < 0.56 or f["type"] == "dorsal")
                    target = scratch_sec if is_fine else scratch_pri
                    if f["type"] == "dorsal":
                        # Dorsal fibers anchor strongly at the outer FA and fade smoothly inward
                        mid_i = len(pts) // 2
                        p_out = np.rint(pts[:mid_i + 1] * 4.0).astype(np.int32)
                        p_in = np.rint(pts[mid_i:] * 4.0).astype(np.int32)
                        cv2.polylines(target, [p_out], False, fb, lw,
                                      lineType=cv2.LINE_AA, shift=2)
                        cv2.polylines(target, [p_in], False, int(fb * 0.48), 1,
                                      lineType=cv2.LINE_AA, shift=2)
                    else:
                        self._draw_tapered_polyline(target, pts, fb, lw,
                                                    fade_start=True, fade_end=True)

                # 3c. Fine curved transverse arcs across lamella
                u_ta = np.linspace(-1.0, 1.0, 11)
                ox, oy = g["origin_x"], g["origin_y"]
                for arc in c["arcs"]:
                    amat = float(arc.get("maturity", 1.0))
                    if amat < 0.04:
                        continue
                    phys_w = arc["width"] * scale
                    lw = max(1, int(round(phys_w)))
                    cov = min(1.0, phys_w / lw)
                    ab = int(np.clip(arc["brightness"] * amat * fiber_mult * ce * cov, 0, 255))
                    if ab < 5:
                        continue
                    ang_a = float(arc.get("frame_angle", c.get("base_angle", c["angle"])))
                    caa, saa = math.cos(ang_a), math.sin(ang_a)
                    lats = u_ta * arc["half_span"] * width_mult
                    ts = (arc["t_frac"] + arc["curvature"] * (u_ta * u_ta)) * c["length"] * length_mult
                    wx_a = c["cx"] + ts * caa - lats * saa
                    wy_a = c["cy"] + ts * saa + lats * caa
                    pts_a = np.stack([(wx_a - ox) * scale, (wy_a - oy) * scale], axis=1)
                    self._draw_tapered_polyline(scratch_sec, pts_a, ab, lw)

            sp = scratch_pri[by0:by1, bx0:bx1].astype(np.float32)
            ss = scratch_sec[by0:by1, bx0:bx1].astype(np.float32)
            p_roi = pri_acc[by0:by1, bx0:bx1]
            s_roi = sec_acc[by0:by1, bx0:bx1]
            pri_acc[by0:by1, bx0:bx1] = np.maximum(p_roi, sp) + 0.14 * np.minimum(p_roi, sp)
            sec_acc[by0:by1, bx0:bx1] = np.maximum(s_roi, ss) + 0.30 * np.minimum(s_roi, ss)

            # 3d. Sleek elongated substrate-pinned focal adhesion plaques
            if fa_mult > 0.05:
                ox, oy = g["origin_x"], g["origin_y"]
                for fa in c["focal_adhesions"]:
                    fmat = float(fa.get("maturity", 1.0))
                    if fmat < 0.04:
                        continue
                    pref = fa.get("fiber_ref")
                    fhyp = (1.0 + 0.55 * (float(pref.get("hypertrophy", 1.0)) - 1.0)) if pref is not None else 1.0
                    fb = int(np.clip(fa["brightness"] * fmat * fhyp * fa_mult * ce, 0, 255))
                    if fb < 8:
                        continue
                    if "wx" in fa:
                        px = (fa["wx"] - ox) * scale
                        py = (fa["wy"] - oy) * scale
                        ang_deg = math.degrees(fa["world_angle"])
                    else:
                        lx, ly = fa["x"] * length_mult, fa["y"] * width_mult
                        px, py = g["to_px"](lx, ly)
                        ang_deg = math.degrees(c.get("base_angle", c["angle"]) + fa.get("angle_dev", 0.0))
                    if not (-10 < px < w + 10 and -10 < py < h + 10):
                        continue
                    sz_scale = (0.45 + 0.55 * fmat) * (0.65 + 0.35 * fhyp)
                    if fa.get("elongated", False):
                        hl = max(1, int(round(fa["size"] * sz_scale * 0.48 * scale)))
                        hw = max(1, int(round(fa["size"] * sz_scale * 0.12 * scale)))
                        cv2.ellipse(fa_u8, (int(round(px)), int(round(py))),
                                    (hl, hw), ang_deg, 0, 360, int(fb * 0.74), -1,
                                    lineType=cv2.LINE_AA)
                        cv2.ellipse(fa_u8, (int(round(px)), int(round(py))),
                                    (max(1, int(hl * 0.55)), max(1, int(hw * 0.70))),
                                    ang_deg, 0, 360, fb, -1, lineType=cv2.LINE_AA)
                    else:
                        rad = max(1, int(round(fa["size"] * sz_scale * 0.36 * scale)))
                        cv2.circle(fa_u8, (int(round(px)), int(round(py))),
                                   rad, fb, -1, lineType=cv2.LINE_AA)

            # 3e. Feathered lamellipodium actin meshwork, delicate leading-edge ruffle & wispy filopodia
            if not lam_lost and round_frac < 0.4:
                nc = g["nuc_center_px"]
                if c["has_lamellipodium"]:
                    for rim_px in g["lam_rims_px"]:
                        pts_s = np.rint(rim_px * 4.0).astype(np.int32)
                        cv2.polylines(lam_u8, [pts_s], False,
                                      int(np.clip(102.0 * ce, 0, 255)),
                                      max(1, int(round(1.15 * scale))),
                                      lineType=cv2.LINE_AA, shift=2)
                        inner_rim = rim_px + 0.09 * (nc - rim_px)
                        pts_in = np.rint(inner_rim * 4.0).astype(np.int32)
                        cv2.polylines(lam_u8, [pts_in], False,
                                      int(np.clip(56.0 * ce, 0, 255)),
                                      max(2, int(round(3.6 * scale))),
                                      lineType=cv2.LINE_AA, shift=2)
                self._draw_filopodia_canvas(
                    lam_u8, c, g, scale,
                    val=int(np.clip(118.0 * ce, 0, 255)),
                    width_um=0.30,
                )

            # 3f. CytoD / LatA depolymerized G-actin aggregates
            if de > 0.3 and profile.get("fiber_dimming", 0.0) > 0.8:
                frac = (de - 0.3) / 0.7
                n_agg = max(0, min(len(c["agg_pts"]), int(26 * frac)))
                to_px = g["to_px"]
                hl = c["length"] * 0.38 * length_mult
                hw = c["width"] * 0.36 * width_mult
                for k_a in range(n_agg):
                    ax_u, ay_u, ar_um, ab_u = c["agg_pts"][k_a]
                    px, py = to_px(ax_u * hl, ay_u * hw)
                    if 0 <= px < w and 0 <= py < h:
                        val = int((115 + 110 * frac) * ab_u)
                        rad = max(1, int(round(ar_um * scale)))
                        cv2.circle(fa_u8, (int(round(px)), int(round(py))),
                                   rad, val, -1, lineType=cv2.LINE_AA)

        # Soft optical clipping to cell silhouette (filopodia in lam_sig extend freely outside!)
        mask_fiber = np.clip(_blur(mask_f, 1.0 * scale) * 1.45, 0.0, 1.0)
        pri_sig = _blur(pri_acc, 0.36 * scale) * mask_fiber
        sec_sig = _blur(sec_acc, 0.30 * scale) * mask_fiber
        lam_sig = _blur(lam_u8.astype(np.float32), 0.72 * scale)
        fa_sig = _blur(fa_u8.astype(np.float32), 0.28 * scale) * mask_fiber

        # Optical superposition with subtle nuclear attenuation on ventral fibers
        sig = cyto_sig * 0.85 + (0.82 * sec_sig + 0.84 * pri_sig) * (1.0 - 0.22 * nm) + 0.68 * lam_sig
        sig = np.maximum(sig, fa_sig * 0.92) + 0.16 * fa_sig

        # Photographic tone-curve compression (preserves silky filamentous depth without neon clipping)
        sig = 238.0 * (sig / (sig + 205.0)) * 1.44

        # Subtle widefield out-of-focus fluorescence haze
        sig += 0.14 * _blur(sig, 5.2 * scale)

        return np.clip(bg + sig, 0.0, 255.0).astype(np.uint8)

    def _draw_filopodia_canvas(
        self,
        canvas: np.ndarray,
        cell: dict,
        g: dict,
        scale: float,
        val: int,
        width_um: float,
    ) -> None:
        """Draw delicate thin gently-curved filopodia & lateral/trailing retraction fibers."""
        to_px = g["to_px"]
        phys_w = width_um * scale
        lw = max(1, int(round(phys_w)))
        eff_val = max(1, int(round(val * min(1.0, phys_w / lw))))
        u_f = np.linspace(0.0, 1.0, 6)
        st_time = float(cell.get("stretch_time", 0.0))

        def _draw_strand(r_base: float, th: float, flen: float, curv: float, v_base: int) -> None:
            ct, st = math.cos(th), math.sin(th)
            p0 = np.array([r_base * ct, r_base * st], dtype=np.float64)
            p1 = np.array([(r_base + flen) * ct - curv * flen * st,
                           (r_base + flen) * st + curv * flen * ct], dtype=np.float64)
            ctrl = 0.5 * (p0 + p1) + np.array([-curv * flen * 0.35 * st,
                                               curv * flen * 0.35 * ct], dtype=np.float64)
            pts_l = _quad_bezier(p0, ctrl, p1, u_f)
            px, py = to_px(pts_l[:, 0], pts_l[:, 1])
            pts_s = np.rint(np.stack([px, py], axis=1) * 4.0).astype(np.int32)
            # Tapered 2-segment intensity: crisp root -> gossamer fading tip
            cv2.polylines(canvas, [pts_s[:4]], False, v_base, lw, lineType=cv2.LINE_AA, shift=2)
            cv2.polylines(canvas, [pts_s[3:]], False, max(1, int(v_base * 0.52)), 1, lineType=cv2.LINE_AA, shift=2)

        filos = cell.get("filopodia")
        if filos and cell.get("has_lamellipodium", False):
            lead_idx = next((i for i, l in enumerate(cell["lobes"]) if l["role"] == "lead"), 0)
            lb = cell["lobes"][lead_idx]
            r_base = g["eff_reaches"][lead_idx] * 0.96
            for f_idx, filo in enumerate(filos):
                u_span = filo.get("u", filo["angle_offset"] * 2.0)
                sway = 0.03 * math.sin(st_time * 0.13 + f_idx * 1.9) if st_time > 0.0 else 0.0
                th = lb["theta"] + u_span * lb["half_span"] * 0.92 + sway
                flen = filo["length"] * (1.0 + 0.16 * math.sin(st_time * 0.16 + f_idx * 1.37) if st_time > 0.0 else 1.0)
                _draw_strand(r_base, th, flen, filo["curvature"], eff_val)

        rets = cell.get("retract_fibers")
        if rets and cell["lobes"]:
            n_lb = len(cell["lobes"])
            for r_idx, rf in enumerate(rets):
                li = int(rf["lobe_pick"]) % n_lb
                lb = cell["lobes"][li]
                r_base = g["eff_reaches"][li] * 0.94
                th = lb["theta"] + rf["u"] * max(0.14, lb["half_span"] * 1.1)
                _draw_strand(r_base, th, rf["length"], rf["curvature"], max(1, int(eff_val * 0.84)))

        # Fine radiating lateral shaft filopodia sprouting directly from the cell's concave flanks!
        shafts = cell.get("shaft_filopodia")
        arcs_px = g.get("concave_arcs_px")
        if shafts and arcs_px:
            n_arcs = len(arcs_px)
            cpx = g["cell_center_px"]
            t_live = float(self._time)
            for sf in shafts:
                arc_pts, _am, arc_alpha = arcs_px[int(sf["arc_idx"]) % n_arcs]
                if len(arc_pts) < 3 or arc_alpha < 0.25:
                    continue
                k_pt = int(np.clip(round(sf["u"] * (len(arc_pts) - 1)), 1, len(arc_pts) - 2))
                p0_px = arc_pts[k_pt]
                # Outward normal from arc tangent (oriented away from cell center)
                tang = arc_pts[k_pt + 1] - arc_pts[k_pt - 1]
                tlen = float(math.hypot(tang[0], tang[1]))
                if tlen < 1e-4:
                    continue
                nx, ny = -tang[1] / tlen, tang[0] / tlen
                if nx * (p0_px[0] - cpx[0]) + ny * (p0_px[1] - cpx[1]) < 0.0:
                    nx, ny = -nx, -ny
                ang_out = math.atan2(ny, nx) + sf["angle_jit"] + 0.04 * math.sin(t_live * 0.22 + sf["phase"])
                flen_px = sf["length"] * scale * (1.0 + 0.14 * math.sin(t_live * 0.28 + sf["phase"]))
                co, so = math.cos(ang_out), math.sin(ang_out)
                curv = sf["curvature"]
                p1_px = np.array([
                    p0_px[0] + flen_px * co - curv * flen_px * so,
                    p0_px[1] + flen_px * so + curv * flen_px * co,
                ], dtype=np.float64)
                ctrl_px = 0.5 * (p0_px + p1_px) + np.array([
                    -curv * flen_px * 0.35 * so,
                    curv * flen_px * 0.35 * co,
                ], dtype=np.float64)
                pts_px = _quad_bezier(p0_px, ctrl_px, p1_px, u_f)
                pts_s = np.rint(pts_px * 4.0).astype(np.int32)
                v_sf = max(1, int(eff_val * 0.88 * arc_alpha))
                cv2.polylines(canvas, [pts_s[:4]], False, v_sf, lw, lineType=cv2.LINE_AA, shift=2)
                cv2.polylines(canvas, [pts_s[3:]], False, max(1, int(v_sf * 0.50)), 1, lineType=cv2.LINE_AA, shift=2)

    # ------------------------------------------------------------------
    # Modular rig optics hooks
    # ------------------------------------------------------------------

    def _sync_dirty_caches(self) -> None:
        """Invalidate viewport & physical optical-path caches after remodeling/stretch/drug."""
        if self._bf_dirty or self._actin_dirty:
            self._state_version += 1
            self._vp_cache.clear()
            self._tx_field_cache.clear()
            self._bf_dirty = False
            self._actin_dirty = False

    def _render_tx_fields_vp(
        self,
        cells: list[dict],
        geoms: list[dict],
        x0: float,
        y0: float,
        scale: float,
        shape: tuple[int, int],
        length_mult: float,
        width_mult: float,
        round_frac: float,
        lam_lost: bool,
    ) -> OpticalPathField:
        """Build high-detail 40x physical OpticalPathField(opd, absorb, scatter) for fibroblasts."""
        h, w = shape
        sqrt_s = math.sqrt(max(scale, 0.25))
        opd = np.zeros((h, w), dtype=np.float32)
        absorb = np.zeros((h, w), dtype=np.float32)
        scatter = np.zeros((h, w), dtype=np.float32)

        # Sparse tiny crisp glass coverslip debris specks (sharp DIC micro-beads)
        dbr_u8 = np.zeros((h, w), dtype=np.uint8)
        has_dbr = False
        for d in self._debris:
            px = (d["x"] - x0) * scale
            py = (d["y"] - y0) * scale
            rp = d["r"] * scale
            if -rp < px < w + rp and -rp < py < h + rp and rp >= 0.45:
                val = int(np.clip(d["dark"] * 6.5, 60, 255))
                cv2.circle(
                    dbr_u8,
                    (int(round(px * 4.0)), int(round(py * 4.0))),
                    max(1, int(round(rp * 4.0))),
                    val, -1, lineType=cv2.LINE_AA, shift=2,
                )
                has_dbr = True
        if has_dbr:
            d_f = cv2.GaussianBlur(dbr_u8.astype(np.float32) * (1.0 / 255.0), (0, 0), max(0.32, 0.28 * sqrt_s))
            opd += np.float32(0.55) * d_f
            absorb += np.float32(0.16) * d_f
            scatter += np.float32(0.50) * d_f

        if cells:
            T, mask_f, lam_f = self._build_thickness_and_masks(shape, geoms, scale)
            mask_sharp = cv2.GaussianBlur(mask_f, (0, 0), max(0.35, 0.36 * sqrt_s))
            nm, nucl_flat = self._build_nuclei_fields(shape, cells, geoms, scale)
            nm = np.minimum(nm, 1.0)
            # Strict smooth oval nuclear mask (excludes all cytoplasmic granules from inside nucleus!)
            nm_strict = np.clip((nm - 0.10) * 1.45, 0.0, 1.0)

            # Analytical 3D hemispherical raised nucleoli domes (marble-like 3D relief in DIC!)
            nucl_dome = self._build_nucleoli_domes(shape, cells, geoms, scale)

            # Hundreds of discrete cell-local glistening perinuclear vesicles & lipid droplets
            org_opd, lip_opd = self._build_organelles_field(
                shape, cells, geoms, scale, length_mult, width_mult
            )
            non_nuc = np.clip(1.0 - 0.98 * nm_strict, 0.0, 1.0)
            non_lam_org = np.clip(1.0 - 0.86 * lam_f, 0.0, 1.0)
            org_masked = org_opd * mask_sharp * non_nuc * non_lam_org
            lip_masked = lip_opd * mask_sharp * non_nuc * non_lam_org

            # Subtle cell-local cytoplasmic micro-granularity (strictly outside smooth nucleus & lamellipodia)
            if scale >= 0.5:
                fine_tex = self._paste_texture(shape, cells, geoms, "fine", scale)
                med_tex = self._paste_texture(shape, cells, geoms, "med", scale)
                perinuc_env = np.clip((T ** 1.05) * non_nuc * non_lam_org, 0.0, 1.0) * mask_sharp
                fine_er = np.clip(fine_tex, -2.0, 2.0) * perinuc_env
                lam_ruffle_tex = med_tex * lam_f * mask_sharp
            else:
                fine_er = 0.0
                lam_ruffle_tex = 0.0

            # Stress-fiber longitudinal ridges, scalloped lamellipodial ruffles, radial ribs & filopodia!
            fiber_bf = np.zeros((h, w), dtype=np.uint8)
            filo_bf = np.zeros((h, w), dtype=np.uint8)
            cortex_extra = np.zeros((h, w), dtype=np.uint8)
            lam_rib_u8 = np.zeros((h, w), dtype=np.uint8)
            for c, g in zip(cells, geoms):
                for f in c["fibers"]:
                    mat = float(f.get("maturity", 1.0))
                    if mat < 0.04 or f["type"] not in ("ventral", "perinuclear_cap") or f["brightness"] < 105:
                        continue
                    hyp = float(f.get("hypertrophy", 1.0))
                    pts = self._fiber_points_px(c, g, f, length_mult, width_mult, round_frac)
                    pts_s = np.rint(pts * 4.0).astype(np.int32)
                    lw = max(1, int(round(f["width"] * 0.55 * (0.5 + 0.5 * hyp) * scale)))
                    cov = min(1.0, (f["width"] * 0.55 * (0.5 + 0.5 * hyp) * scale) / lw)
                    val = int(round(min(255.0, 155.0 * cov * mat * hyp)))
                    if val >= 4:
                        cv2.polylines(
                            fiber_bf, [pts_s], False, val, lw,
                            lineType=cv2.LINE_AA, shift=2,
                        )
                for arc_px, _am, arc_alpha in g["concave_arcs_px"]:
                    pts_s = np.rint(arc_px * 4.0).astype(np.int32)
                    lw = max(1, int(round(1.35 * scale)))
                    val_c = int(round(220.0 * arc_alpha))
                    if val_c >= 8:
                        cv2.polylines(
                            cortex_extra, [pts_s], False, val_c, lw,
                            lineType=cv2.LINE_AA, shift=2,
                        )
                # Crisp leading-edge ruffled lamellipodial rim + delicate radial micro-ribs
                nc_px = g["nuc_center_px"]
                for rim_px in g["lam_rims_px"]:
                    pts_s = np.rint(rim_px * 4.0).astype(np.int32)
                    cv2.polylines(
                        lam_rib_u8, [pts_s], False, 195,
                        max(1, int(round(0.75 * scale))),
                        lineType=cv2.LINE_AA, shift=2,
                    )
                    # Subtle secondary concentric dorsal membrane ruffle wave behind rim
                    if len(rim_px) >= 5:
                        inner_ruffle = rim_px * 0.87 + nc_px[None, :] * 0.13
                        cv2.polylines(
                            lam_rib_u8, [np.rint(inner_ruffle * 4.0).astype(np.int32)], False, 110,
                            max(1, int(round(0.65 * scale))),
                            lineType=cv2.LINE_AA, shift=2,
                        )
                        # Delicate radial actin micro-ribs fanning into the lamellipodium
                        for rk in range(1, len(rim_px) - 1, 2):
                            p_tip = rim_px[rk]
                            p_in = p_tip * 0.72 + nc_px * 0.28
                            seg_s = np.rint(np.vstack([p_in, p_tip]) * 4.0).astype(np.int32)
                            cv2.polylines(lam_rib_u8, [seg_s], False, 92, 1, lineType=cv2.LINE_AA, shift=2)
                if not lam_lost:
                    self._draw_filopodia_canvas(filo_bf, c, g, scale, val=184, width_um=0.27)

            fiber_f = cv2.GaussianBlur(fiber_bf.astype(np.float32) * (1.0 / 255.0), (0, 0), max(0.32, 0.30 * sqrt_s)) * mask_sharp
            filo_f = cv2.GaussianBlur(filo_bf.astype(np.float32) * (1.0 / 255.0), (0, 0), max(0.24, 0.24 * sqrt_s)) * np.clip(1.0 - 0.80 * mask_f, 0.0, 1.0)
            cortex_f = cv2.GaussianBlur(cortex_extra.astype(np.float32) * (1.0 / 255.0), (0, 0), max(0.45, 0.50 * sqrt_s))
            lam_rib_f = cv2.GaussianBlur(lam_rib_u8.astype(np.float32) * (1.0 / 255.0), (0, 0), max(0.40, 0.42 * sqrt_s)) * mask_sharp

            # Crisp continuous oval nuclear envelope optical ridge (prominent bright/dark DIC ring!)
            nuc_rim = np.clip(cv2.GaussianBlur(nm, (0, 0), max(0.65, 0.75 * sqrt_s)) - nm, 0.0, None)

            non_lam = 1.0 - 0.72 * lam_f
            opd += (
                np.float32(0.15) * mask_sharp
                + np.float32(0.56) * T * non_lam
                + np.float32(0.18) * cortex_f
                + np.float32(0.10) * lam_rib_f
                + np.float32(0.032) * lam_ruffle_tex
                + np.float32(0.10) * fiber_f * non_nuc
                + np.float32(0.22) * filo_f
                + np.float32(0.24) * nm
                + np.float32(0.24) * nuc_rim
                + np.float32(0.74) * nucl_dome
                + np.float32(0.44) * org_masked
                + np.float32(0.22) * lip_masked
                + np.float32(0.135) * fine_er
            )
            absorb += (
                np.float32(0.045) * T * non_lam
                + np.float32(0.060) * cortex_f
                + np.float32(0.040) * fiber_f * non_nuc
                + np.float32(0.060) * filo_f
                + np.float32(0.12) * nuc_rim
                + np.float32(0.22) * nucl_dome
                + np.float32(0.14) * org_masked
                + np.float32(0.12) * lip_masked
            )
            scatter += (
                np.float32(0.14) * cortex_f
                + np.float32(0.16) * fiber_f
                + np.float32(0.42) * filo_f
                + np.float32(0.24) * nuc_rim
                + np.float32(0.46) * nucl_dome
                + np.float32(0.48) * org_masked
                + np.float32(0.58) * lip_masked
            )

        # Sparse crisp refractile floating debris beads on glass
        for dc in self._dead_cells:
            dcx = (dc["cx"] - x0) * scale
            dcy = (dc["cy"] - y0) * scale
            dcr = max(1.0, dc["radius"] * scale)
            rad = int(math.ceil(dcr * 1.4)) + 2
            bx0 = max(0, int(dcx) - rad)
            by0 = max(0, int(dcy) - rad)
            bx1 = min(w, int(dcx) + rad + 1)
            by1 = min(h, int(dcy) + rad + 1)
            if bx1 <= bx0 or by1 <= by0:
                continue
            yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
            rr2 = ((xx - dcx) ** 2 + (yy - dcy) ** 2) / (dcr * dcr)
            dome = np.sqrt(np.clip(1.0 - rr2, 0.0, 1.0))
            opd[by0:by1, bx0:bx1] += np.float32(0.85) * dome
            absorb[by0:by1, bx0:bx1] += np.float32(0.14) * dome
            scatter[by0:by1, bx0:bx1] += np.float32(0.60) * dome

        np.clip(opd, 0.0, None, out=opd)
        np.clip(absorb, 0.0, None, out=absorb)
        np.clip(scatter, 0.0, None, out=scatter)
        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=scale)

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return cached viewport-space physical OpticalPathField for unified condenser optics."""
        self._sync_dirty_caches()
        x0, y0, scale, out_h, out_w = self._viewport_params()
        key = (round(x0, 2), round(y0, 2), round(scale, 4), out_h, out_w, self._state_version)
        cached = self._tx_field_cache.get(key)
        if cached is not None:
            return cached

        fov_world = out_w / scale
        vis_cells = self._visible_cells(x0, y0, fov_world)
        length_mult, width_mult, round_frac, lam_lost = self._drug_morph_params()
        geoms = [
            self._eval_cell_geometry(
                c, x0, y0, scale, length_mult, width_mult, round_frac, lam_lost
            )
            for c in vis_cells
        ]
        field = self._render_tx_fields_vp(
            vis_cells, geoms, x0, y0, scale, (out_h, out_w),
            length_mult, width_mult, round_frac, lam_lost,
        )
        if len(self._tx_field_cache) >= 8:
            self._tx_field_cache.clear()
        self._tx_field_cache[key] = field
        return field

    def _spectral_state_key(self) -> tuple:
        self._sync_dirty_caches()
        return super()._spectral_state_key() + (int(self._state_version),)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without baked dark pedestal or noise."""
        if mode_id in (1, 2):
            vp = self._render_for_mode(mode_id).astype(np.float32)
            return np.maximum(vp - np.float32(4.0), np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    # ------------------------------------------------------------------
    # Template-method hooks
    # ------------------------------------------------------------------

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render the active channel directly into viewport pixels (cached)."""
        if mode in self._extra_channels:
            self._last_was_direct_vp = False
            return self._extra_channels[mode]["image"]

        self._sync_dirty_caches()

        x0, y0, scale, out_h, out_w = self._viewport_params()
        key = (mode, round(x0, 2), round(y0, 2), round(scale, 4),
               out_h, out_w, self._state_version)
        cached = self._vp_cache.get(key)
        if cached is not None:
            self._last_was_direct_vp = True
            return cached

        fov_world = out_w / scale
        vis_cells = self._visible_cells(x0, y0, fov_world)
        length_mult, width_mult, round_frac, lam_lost = self._drug_morph_params()
        geoms = [
            self._eval_cell_geometry(
                c, x0, y0, scale, length_mult, width_mult, round_frac, lam_lost
            )
            for c in vis_cells
        ]

        shape = (out_h, out_w)
        if mode == 1:
            img = self._render_dapi_vp(vis_cells, geoms, scale, shape)
        elif mode == 2:
            img = self._render_actin_vp(
                vis_cells, geoms, scale, shape,
                length_mult, width_mult, round_frac, lam_lost,
            )
        else:
            img = self._render_phase_vp(
                vis_cells, geoms, x0, y0, scale, shape,
                length_mult, width_mult, round_frac, lam_lost,
            )

        if len(self._vp_cache) >= 16:
            self._vp_cache.clear()
        self._vp_cache[key] = img
        self._last_was_direct_vp = True
        return img

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Bypass redundant resize when _render_for_mode already rendered the exact viewport."""
        if self._last_was_direct_vp:
            return full
        return super()._crop_fov(full)

    # ------------------------------------------------------------------
    # Drug perturbation dynamics
    # ------------------------------------------------------------------

    def apply_drug(self, drug_name: str, onset_rate: float = None):
        """Apply an actin-disrupting or microtubule-destabilizing drug."""
        drug_name = drug_name.lower().replace("-", "_").replace(" ", "_")
        if drug_name not in self._drug_profiles:
            raise ValueError(f"Unknown drug: {drug_name}")
        profile = self._drug_profiles[drug_name]
        self._drug_active = True
        self._drug_name = drug_name
        self._drug_washing_out = False
        self._drug_onset_rate = onset_rate if onset_rate is not None else profile["onset_rate"]

    def remove_drug(self, washout_rate: float = None):
        """Remove the current drug (begin washout)."""
        if not self._drug_active:
            return
        self._drug_washing_out = True
        self._drug_active = False
        profile = self._drug_profiles.get(self._drug_name, {})
        self._drug_washout_rate = washout_rate or profile.get("washout_rate", 0.04)

    def _update_drug_effect(self, effective_dt: float = 1.0):
        if self._drug_active:
            profile = self._drug_profiles[self._drug_name]
            target = profile["target_effect"]
            rate = self._drug_onset_rate * effective_dt
            self._drug_effect += (target - self._drug_effect) * rate
        elif self._drug_washing_out:
            rate = self._drug_washout_rate * effective_dt
            self._drug_effect -= self._drug_effect * rate
            if self._drug_effect < 0.01:
                self._drug_effect = 0.0
                self._drug_washing_out = False
                self._drug_name = None

    # ------------------------------------------------------------------
    # Temperature response
    # ------------------------------------------------------------------

    def _temperature_factor(self) -> float:
        """Kinetics multiplier — Q10=2.0, reference 37°C."""
        temp = self._get_temperature()
        if temp < 8:
            return 0.05
        factor = 2.0 ** ((temp - 37.0) / 10.0)
        if temp > 42:
            factor *= max(0.1, 1.0 - (temp - 42.0) * 0.3)
        return max(0.01, min(factor, 4.0))

    def _update_cold_actin(self, dt: float):
        """Cold-induced actin depolymerization below 15°C."""
        temp = self._get_temperature()
        old_loss = self._cold_actin_loss
        if temp < 15:
            severity = (15.0 - temp) / 15.0
            max_loss = min(0.95, severity)
            rate = 0.03 * severity * dt
            self._cold_actin_loss = min(max_loss, self._cold_actin_loss + rate)
        elif self._cold_actin_loss > 0:
            rate = 0.015 * dt
            self._cold_actin_loss = max(0.0, self._cold_actin_loss - rate)

        if abs(self._cold_actin_loss - old_loss) > 0.001:
            self._actin_dirty = True

    # ------------------------------------------------------------------
    # Mechanical stretch response
    # ------------------------------------------------------------------

    def _read_stretch(self):
        stretch_state = self.state_devices.get("Stretch", {})
        label = stretch_state.get("label", stretch_state.get("Label", "Off"))
        if label == "Off":
            self._stretch_strain = 0.0
        else:
            try:
                self._stretch_strain = float(label.replace("%", "")) / 100.0
            except (ValueError, AttributeError):
                self._stretch_strain = 0.0

    def _update_stretch_reorientation(self, dt: float):
        """Remodel cytoskeleton via focal-adhesion-anchored disassembly & de novo reassembly.

        Under uniaxial cyclic stretch along self._stretch_direction, stress fibers
        NEVER glide or rotate rigidly:
          - Misoriented existing fibers disassemble in place (maturity -> 0) while
            their world focal-adhesion coordinates remain pinned to the glass.
          - Strongly misoriented cells retract old lobes and extend new protrusions
            along the strain-avoidance axis (target_perp), nucleating new world-
            anchored focal adhesions & stress fibers (maturity 0 -> 1).
          - Moderately angled / stellate / already-aligned cells exhibit live
            mechanotransduction response: off-axis fibers & transverse arcs fade
            in place, off-axis wings gently retract, aligned poles subtly elongate
            (~9-16%), aligned stress fibers & FAs undergo mechanotransduction
            hypertrophy, and fresh substrate-anchored parallel fibers nucleate.
        """
        if self._stretch_strain <= 0:
            return

        target_perp = (self._stretch_direction + math.pi / 2.0) % math.pi
        strain_scale = self._stretch_strain / 0.10
        # CytoD/LatA depolymerization suppresses de novo polymerization until washout
        profile = self._drug_profiles.get(self._drug_name, {}) if self._drug_name else {}
        is_depol_drug = profile.get("fiber_dimming", 0.0) > 0.5
        drug_suppress = max(0.15, 1.0 - 0.85 * self._drug_effect) if is_depol_drug else 1.0
        any_changed = False

        for cell in self._cells:
            # Advance live stretch clock for subtle lamellipodial breathing / ruffling
            if dt > 0.0:
                cell["stretch_time"] = float(cell.get("stretch_time", 0.0)) + dt * min(strain_scale, 2.0) * drug_suppress
                any_changed = True

            base_diff = _nematic_diff(cell.get("base_angle", cell["angle"]), target_perp)
            base_mis = abs(math.sin(base_diff))
            f_mis_mean = self._cell_fiber_misalign(cell, target_perp)
            eff_misalign = max(base_mis, 0.85 * f_mis_mean)

            # Classify into full remodeling vs. mechanotransduction reinforcement / partial remodeling
            rem = cell.get("remodel")
            reinf = cell.get("reinforce")
            if eff_misalign > 0.34:
                if reinf is not None:
                    cell["reinforce"] = None
                    reinf = None
                if rem is None or abs(_nematic_diff(rem["target_perp"], target_perp)) > 0.22:
                    rem = self._build_remodel_scaffold(cell, target_perp)
                    cell["remodel"] = rem
                    any_changed = True
            else:
                if rem is not None:
                    cell["remodel"] = None
                    rem = None
                if reinf is None or abs(_nematic_diff(reinf["target_perp"], target_perp)) > 0.22:
                    reinf = self._build_reinforce_scaffold(cell, target_perp)
                    cell["reinforce"] = reinf
                    any_changed = True

            rate_scale = float(rem["rate_scale"]) if rem is not None else float(reinf["rate_scale"])
            hyp_max = float(rem["hypertrophy_max"]) if rem is not None else float(reinf["hypertrophy_max"])

            # 1. Disassemble misoriented generation-0 fibers IN PLACE & hypertrophy aligned ones
            max_old_ventral_mat = 0.0
            for f in cell["fibers"]:
                if f.get("generation", 0) != 0:
                    continue
                old_mat = float(f.get("maturity", 1.0))
                f_mis = abs(math.sin(_nematic_diff(f["orientation_angle"], target_perp)))
                if f_mis > 0.21:
                    if rem is not None:
                        target_mat = 0.0
                        k_dis = (
                            0.044 * (f_mis ** 1.30) * strain_scale * rate_scale
                            + (0.045 * self._drug_effect if is_depol_drug else 0.0)
                        ) * dt
                    else:
                        # Strongly off-axis fibers disassemble fully; mild oblique fibers partially fade
                        target_mat = 0.0 if f_mis > 0.45 else max(0.0, ((0.45 - f_mis) / 0.24) * 0.28)
                        k_dis = (
                            0.052 * (f_mis ** 1.15) * strain_scale * rate_scale
                            + (0.045 * self._drug_effect if is_depol_drug else 0.0)
                        ) * dt
                    if old_mat > target_mat + 1e-4:
                        new_mat = max(target_mat, old_mat - k_dis * (0.38 + 0.62 * (old_mat - target_mat)))
                        f["maturity"] = new_mat
                        any_changed = True
                    else:
                        new_mat = old_mat
                    if f["type"] == "ventral" and new_mat > max_old_ventral_mat:
                        max_old_ventral_mat = new_mat
                else:
                    # Mechanotransduction hypertrophy on aligned stress fibers (thickening & maturation)
                    align_gain = 1.0 - (f_mis / 0.21) * 0.45
                    target_hyp = 1.0 + (hyp_max - 1.0) * align_gain * drug_suppress
                    old_hyp = float(f.get("hypertrophy", 1.0))
                    k_hyp = 0.032 * strain_scale * rate_scale * dt
                    new_hyp = old_hyp + (target_hyp - old_hyp) * min(1.0, k_hyp)
                    if abs(new_hyp - old_hyp) > 1e-4:
                        f["hypertrophy"] = float(new_hyp)
                        any_changed = True

            # 2. Full remodeling path (strongly misoriented cells)
            if rem is not None:
                old_ext = float(rem["old_ext"])
                new_ext = float(rem["new_ext"])

                k_ret = (
                    0.036 * max(rem["misalign"], 0.45) * strain_scale * rate_scale
                    + (0.038 * self._drug_effect if is_depol_drug else 0.0)
                ) * dt
                # Retraction follows focal-adhesion disassembly so fading fibers stay inside cell
                floor_ext = max_old_ventral_mat * 0.72 if max_old_ventral_mat > 0.08 else 0.0
                next_old_ext = max(floor_ext, old_ext - k_ret * (0.45 + 0.55 * old_ext))
                if abs(next_old_ext - old_ext) > 1e-4:
                    rem["old_ext"] = next_old_ext
                    any_changed = True

                k_ext = 0.036 * strain_scale * rate_scale * drug_suppress * dt
                next_new_ext = min(1.0, new_ext + k_ext * (1.12 - 0.52 * new_ext))
                if abs(next_new_ext - new_ext) > 1e-4:
                    rem["new_ext"] = next_new_ext
                    any_changed = True

                # 3. Nucleate & polymerize new substrate-anchored generation-1 fibers IN PLACE
                cur_new_ext = rem["new_ext"]
                k_asm = 0.072 * strain_scale * rate_scale * drug_suppress * dt
                for f in cell["fibers"]:
                    if f.get("generation", 0) != 1:
                        continue
                    nuc_th = float(f.get("nucleation_ext", 0.25))
                    if cur_new_ext < nuc_th:
                        continue
                    cap = min(1.0, (cur_new_ext - nuc_th) / 0.24)
                    old_mat = float(f.get("maturity", 0.0))
                    if old_mat < cap - 1e-4:
                        new_mat = min(cap, old_mat + k_asm * (1.0 - 0.35 * old_mat))
                        f["maturity"] = new_mat
                        any_changed = True
                    # Gentle post-maturation hypertrophy once new aligned fibers establish tension
                    if cur_new_ext > 0.65:
                        old_hyp = float(f.get("hypertrophy", 1.0))
                        t_hyp = 1.0 + (hyp_max - 1.0) * ((cur_new_ext - 0.65) / 0.35) * drug_suppress
                        new_hyp = old_hyp + (t_hyp - old_hyp) * min(1.0, 0.028 * strain_scale * dt)
                        if abs(new_hyp - old_hyp) > 1e-4:
                            f["hypertrophy"] = float(new_hyp)
                            any_changed = True

                # 4. Update transverse arcs maturity
                for arc in cell["arcs"]:
                    gen = arc.get("generation", 0)
                    target_a = rem["old_ext"] if gen == 0 else max(0.0, (cur_new_ext - 0.30) / 0.70)
                    if abs(arc.get("maturity", 1.0) - target_a) > 1e-4:
                        arc["maturity"] = float(target_a)
                        any_changed = True

            # 2b. Reinforcement & subtle partial-remodeling path (aligned / stellate cells)
            elif reinf is not None:
                prog = float(reinf["progress"])
                k_prog = 0.022 * strain_scale * rate_scale * drug_suppress * dt
                next_prog = min(1.0, prog + k_prog * (1.08 - 0.45 * prog))
                if abs(next_prog - prog) > 1e-4:
                    reinf["progress"] = next_prog
                    any_changed = True

                bud_ext = float(reinf["bud_ext"])
                k_bud = 0.021 * strain_scale * rate_scale * drug_suppress * dt
                next_bud = min(1.0, bud_ext + k_bud * (1.05 - 0.42 * bud_ext))
                if abs(next_bud - bud_ext) > 1e-4:
                    reinf["bud_ext"] = next_bud
                    any_changed = True

                # Smoothly evolve per-lobe radial multipliers (retract off-axis wings, elongate aligned poles)
                cur_mults = reinf["lobe_mults"]
                targ_mults = reinf["lobe_target_mults"]
                for i_lb in range(len(cur_mults)):
                    cm = float(cur_mults[i_lb])
                    tm = float(targ_mults[i_lb])
                    if tm < cm:
                        # Off-axis retraction proceeds gently with stretch & FA disassembly
                        k_lb = (0.023 * strain_scale * rate_scale + (0.03 * self._drug_effect if is_depol_drug else 0.0)) * dt
                    else:
                        # Aligned axial elongation depends on active actin polymerization
                        k_lb = 0.021 * strain_scale * rate_scale * drug_suppress * dt
                    nm_val = cm + (tm - cm) * min(1.0, k_lb)
                    if abs(nm_val - cm) > 1e-4:
                        cur_mults[i_lb] = float(nm_val)
                        any_changed = True

                # Nucleate & polymerize fresh substrate-anchored parallel reinforcement fibers IN PLACE
                cur_prog = reinf["progress"]
                k_asm = 0.062 * strain_scale * rate_scale * drug_suppress * dt
                for f in cell["fibers"]:
                    if f.get("generation", 0) != 1:
                        continue
                    nuc_th = float(f.get("nucleation_ext", 0.20))
                    if cur_prog < nuc_th:
                        continue
                    cap = min(1.0, (cur_prog - nuc_th) / 0.24)
                    old_mat = float(f.get("maturity", 0.0))
                    if old_mat < cap - 1e-4:
                        new_mat = min(cap, old_mat + k_asm * (1.0 - 0.35 * old_mat))
                        f["maturity"] = new_mat
                        any_changed = True
                    if cur_prog > 0.60:
                        old_hyp = float(f.get("hypertrophy", 1.0))
                        t_hyp = 1.0 + (hyp_max - 1.0) * 0.65 * ((cur_prog - 0.60) / 0.40) * drug_suppress
                        new_hyp = old_hyp + (t_hyp - old_hyp) * min(1.0, 0.025 * strain_scale * dt)
                        if abs(new_hyp - old_hyp) > 1e-4:
                            f["hypertrophy"] = float(new_hyp)
                            any_changed = True

                # Fade misaligned transverse arcs (which run perpendicular to base_angle, i.e. along stretch!)
                for arc in cell["arcs"]:
                    if arc.get("generation", 0) != 0:
                        continue
                    arc_orient = (float(arc.get("frame_angle", cell.get("base_angle", cell["angle"]))) + math.pi / 2.0) % math.pi
                    arc_mis = abs(math.sin(_nematic_diff(arc_orient, target_perp)))
                    if arc_mis > 0.30:
                        old_a = float(arc.get("maturity", 1.0))
                        target_a = max(0.08, 0.25 * (1.0 - arc_mis))
                        k_a = 0.042 * arc_mis * strain_scale * rate_scale * dt
                        new_a = max(target_a, old_a - k_a * (0.40 + 0.60 * old_a))
                        if abs(new_a - old_a) > 1e-4:
                            arc["maturity"] = float(new_a)
                            any_changed = True

            # 5. Update focal adhesion maturity coupled to parent fibers (world coords immutable!)
            cur_gen1_ext = (
                rem["new_ext"] if rem is not None
                else (reinf["progress"] if reinf is not None else 0.0)
            )
            for fa in cell["focal_adhesions"]:
                pref = fa.get("fiber_ref")
                if pref is not None:
                    fmat = float(pref.get("maturity", 1.0))
                    # Nascent FAs nucleate slightly ahead of stress-fiber maturation
                    target_fa = min(1.0, fmat * 1.28) if fa.get("generation", 0) == 1 else fmat
                else:
                    if fa.get("generation", 0) == 0:
                        fa_mis = abs(math.sin(_nematic_diff(fa["world_angle"], target_perp)))
                        if fa_mis > 0.22:
                            target_fa = max(0.0, fa.get("maturity", 1.0) - 0.045 * fa_mis * strain_scale * dt)
                        else:
                            target_fa = fa.get("maturity", 1.0)
                    else:
                        nuc_th = float(fa.get("nucleation_ext", 0.20))
                        target_fa = min(1.0, max(0.0, (cur_gen1_ext - nuc_th) / 0.22))
                if abs(fa.get("maturity", 1.0) - target_fa) > 1e-4:
                    fa["maturity"] = float(target_fa)
                    any_changed = True

            # 6. Recompute effective nematic stress-fiber orientation cell["angle"]
            sum_c = 0.0
            sum_s = 0.0
            for f in cell["fibers"]:
                mat = float(f.get("maturity", 1.0))
                if mat < 0.02:
                    continue
                hyp = float(f.get("hypertrophy", 1.0))
                type_w = 1.0 if f["type"] in ("ventral", "perinuclear_cap") else 0.30
                w = mat * hyp * f["brightness"] * max(6.0, float(f.get("length_world", 20.0))) * type_w
                th2 = 2.0 * float(f["orientation_angle"])
                sum_c += w * math.cos(th2)
                sum_s += w * math.sin(th2)
            if math.hypot(sum_c, sum_s) > 1e-6:
                eff_ang = (0.5 * math.atan2(sum_s, sum_c)) % math.pi
                cell["angle"] = eff_ang

        if any_changed:
            self._actin_dirty = True
            self._bf_dirty = True

    def _read_perfusion(self) -> None:
        """Read PerfusionPumpDevice and trigger reversible actin drug delivery / washout / fix."""
        perf = self.state_devices.get("Perfusion")
        if not isinstance(perf, dict):
            return
        label = str(perf.get("label") or perf.get("Label") or "Off")
        low = label.lower()

        if low == "fix":
            self._fixed = True
            self._perfusion_prev_label = label
            return

        if self._perfusion_prev_label is not None and self._perfusion_prev_label.lower() == "fix":
            self._fixed = False

        if low == "drug":
            if not (self._drug_active and self._drug_name == "cytochalasin_d"):
                self.apply_drug("cytochalasin_d")
        elif low == "drug_b":
            if not (self._drug_active and self._drug_name == "latrunculin_a"):
                self.apply_drug("latrunculin_a")
        elif low == "wash":
            if self._drug_active:
                self.remove_drug(washout_rate=0.075)
        elif self._perfusion_prev_label is not None and self._perfusion_prev_label.lower() in ("drug", "drug_b"):
            if self._drug_active:
                self.remove_drug()

        self._perfusion_prev_label = label

    def _update_migration(self, effective_dt: float) -> None:
        """Advance continuous live fibroblast substrate crawling with pinned F-actin remodeling.

        As each fibroblast crawls along its leading lamellipodium polarity vector:
          - Existing ventral stress fibers and focal adhesions stay PINNED at their
            immutable world coordinates on the glass (zero gliding textures!).
          - Trailing fibers & focal adhesions left behind the advancing rear smoothly
            disassemble in place (maturity -> 0) and are pruned.
          - Newly protruded leading-edge sites nucleate fresh substrate-anchored focal
            adhesions and nascent stress fibers in place (maturity 0 -> 1).
        """
        if effective_dt <= 0.0 or not self._cells:
            return

        # Migration slows under actin depolymerization, cold shock, or active stretch remodeling
        drug_suppress = max(0.0, 1.0 - 0.90 * self._drug_effect - 0.85 * self._cold_actin_loss)
        stretch_suppress = max(0.20, 1.0 - 3.5 * self._stretch_strain)
        global_mult = drug_suppress * stretch_suppress
        if global_mult < 0.02:
            return

        margin = 44.0
        t_now = float(self._time)
        any_moved = False

        for ci, cell in enumerate(self._cells):
            if cell.get("remodel") is not None:
                # Let stretch-induced protrusion remodeling control geometry cleanly
                continue

            base_ang = float(cell.get("base_angle", cell["angle"]))
            lead_side = float(cell.get("lamellipodium_side", 1))
            # Leading polarity direction in world space
            lead_dir = base_ang if lead_side > 0 else (base_ang + math.pi)
            speed = float(cell.get("crawl_speed", 0.85)) * global_mult
            step_dist = speed * effective_dt

            vx = math.cos(lead_dir) * step_dist
            vy = math.sin(lead_dir) * step_dist

            # Gentle soft boundary repulsion so cells stay cleanly inside the dish
            cx, cy = float(cell["cx"]), float(cell["cy"])
            if cx < margin and vx < 0.0:
                vx = -vx * 0.4
                cell["lamellipodium_side"] = -cell["lamellipodium_side"]
            elif cx > self.width - margin and vx > 0.0:
                vx = -vx * 0.4
                cell["lamellipodium_side"] = -cell["lamellipodium_side"]
            if cy < margin and vy < 0.0:
                vy = -vy * 0.4
                cell["lamellipodium_side"] = -cell["lamellipodium_side"]
            elif cy > self.height - margin and vy > 0.0:
                vy = -vy * 0.4
                cell["lamellipodium_side"] = -cell["lamellipodium_side"]

            # Gentle cell-cell contact avoidance so nuclei never stack
            for cj, other in enumerate(self._cells):
                if cj == ci:
                    continue
                ddx = cx - other["cx"]
                ddy = cy - other["cy"]
                d2 = ddx * ddx + ddy * ddy
                if 1.0 < d2 < 46.0 * 46.0:
                    d = math.sqrt(d2)
                    push = (46.0 - d) / 46.0 * 0.45 * effective_dt
                    vx += (ddx / d) * push
                    vy += (ddy / d) * push

            new_cx = float(np.clip(cx + vx, 26.0, self.width - 26.0))
            new_cy = float(np.clip(cy + vy, 26.0, self.height - 26.0))
            moved = math.hypot(new_cx - cx, new_cy - cy)
            if moved < 1e-4:
                continue

            cell["cx"] = new_cx
            cell["cy"] = new_cy
            cell["crawl_dist_accum"] = float(cell.get("crawl_dist_accum", 0.0)) + moved
            any_moved = True

            # Update substrate-pinned stress fibers in place (NEVER translate p0_world/p1_world!)
            ca = math.cos(base_ang)
            sa = math.sin(base_ang)
            half_l = cell["length"] * 0.54
            half_w = max(cell["width"] * 0.65, 22.0)

            kept_fibers = []
            active_ventral = 0
            for f in cell["fibers"]:
                if "p0_world" not in f:
                    kept_fibers.append(f)
                    continue
                p0w = f["p0_world"]
                p1w = f["p1_world"]
                # Project immutable world endpoints into the advancing cell's new local frame
                d0x, d0y = p0w[0] - new_cx, p0w[1] - new_cy
                d1x, d1y = p1w[0] - new_cx, p1w[1] - new_cy
                l0x = d0x * ca + d0y * sa
                l0y = -d0x * sa + d0y * ca
                l1x = d1x * ca + d1y * sa
                l1y = -d1x * sa + d1y * ca
                outside = (
                    abs(l0x) > half_l or abs(l1x) > half_l
                    or abs(l0y) > half_w or abs(l1y) > half_w
                )
                mat = float(f.get("maturity", 1.0))
                if outside or f.get("_retiring", False):
                    f["_retiring"] = True
                    mat = max(0.0, mat - 0.16 * effective_dt)
                    f["maturity"] = mat
                    if mat > 0.02:
                        kept_fibers.append(f)
                else:
                    if mat < 1.0:
                        mat = min(1.0, mat + 0.18 * effective_dt)
                        f["maturity"] = mat
                    if f.get("type") == "ventral":
                        active_ventral += 1
                    kept_fibers.append(f)
            cell["fibers"] = kept_fibers

            # Update substrate-pinned focal adhesions in place
            kept_fas = []
            for fa in cell["focal_adhesions"]:
                if "wx" not in fa:
                    kept_fas.append(fa)
                    continue
                dx = fa["wx"] - new_cx
                dy = fa["wy"] - new_cy
                lx = dx * ca + dy * sa
                ly = -dx * sa + dy * ca
                outside = abs(lx) > half_l * 1.04 or abs(ly) > half_w * 1.04
                mat = float(fa.get("maturity", 1.0))
                if outside or fa.get("_retiring", False):
                    fa["_retiring"] = True
                    mat = max(0.0, mat - 0.18 * effective_dt)
                    fa["maturity"] = mat
                    if mat > 0.02:
                        kept_fas.append(fa)
                else:
                    if mat < 1.0:
                        mat = min(1.0, mat + 0.20 * effective_dt)
                        fa["maturity"] = mat
                    kept_fas.append(fa)
            cell["focal_adhesions"] = kept_fas

            # Nucleate fresh substrate-anchored stress fibers & focal adhesions at new leading sites!
            target_v = int(cell.get("target_ventral", 10))
            need_n = max(0, target_v - active_ventral)
            if need_n > 0 and cell["crawl_dist_accum"] >= 3.0:
                cell["crawl_dist_accum"] = 0.0
                n_add = min(need_n, 3)
                lsign = float(cell.get("lamellipodium_side", 1))
                for k_new in range(n_add):
                    # Anchor front end near leading lamella/neck, rear end in mid/trailing soma
                    h_ang = (ci * 37 + k_new * 17 + int(t_now * 10)) % 97
                    lat_f = ((h_ang / 97.0) - 0.5) * cell["width"] * 0.62
                    front_x = lsign * cell["length"] * (0.28 + 0.18 * ((h_ang % 11) / 10.0))
                    rear_x = -lsign * cell["length"] * (0.14 + 0.24 * (((h_ang * 3) % 13) / 12.0))
                    rear_y = lat_f * 0.65 + ((h_ang % 7) - 3.0) * 1.1
                    ctrl_x = 0.5 * (front_x + rear_x)
                    ctrl_y = 0.5 * (lat_f + rear_y) + (1.2 if lat_f >= 0 else -1.2)

                    p0_w = (new_cx + rear_x * ca - rear_y * sa, new_cy + rear_x * sa + rear_y * ca)
                    p1_w = (new_cx + front_x * ca - lat_f * sa, new_cy + front_x * sa + lat_f * ca)
                    c_w = (new_cx + ctrl_x * ca - ctrl_y * sa, new_cy + ctrl_x * sa + ctrl_y * ca)
                    fdx, fdy = p1_w[0] - p0_w[0], p1_w[1] - p0_w[1]
                    flen = float(math.hypot(fdx, fdy))
                    b_val = float(140.0 + (h_ang % 65))
                    cell["fibers"].append({
                        "type": "ventral",
                        "p0": (rear_x, rear_y),
                        "p1": (front_x, lat_f),
                        "ctrl": (ctrl_x, ctrl_y),
                        "p0_world": p0_w,
                        "p1_world": p1_w,
                        "ctrl_world": c_w,
                        "orientation_angle": math.atan2(fdy, fdx) % math.pi,
                        "length_world": flen,
                        "width": float(0.65 + 0.35 * ((h_ang % 5) / 4.0)),
                        "brightness": b_val,
                        "_base_brightness": b_val,
                        "maturity": 0.08,
                        "generation": 1,
                    })
                    cell["focal_adhesions"].append({
                        "x": front_x,
                        "y": lat_f,
                        "wx": p1_w[0],
                        "wy": p1_w[1],
                        "world_angle": float(base_ang),
                        "size": float(3.2 + 1.8 * ((h_ang % 5) / 4.0)),
                        "elongated": True,
                        "brightness": float(190.0 + (h_ang % 45)),
                        "maturity": 0.08,
                        "generation": 1,
                    })

        if any_moved:
            self._actin_dirty = True
            self._bf_dirty = True

    def step(self, dt=None):
        """Advance simulation by one time step."""
        dt = dt or (self.fixed_dt if self.fixed_dt else 1.0)

        self._read_perfusion()
        self._read_stretch()
        self._accumulate_z_drift(dt)

        if self._fixed:
            return

        tfactor = self._temperature_factor()
        effective_dt = dt * tfactor

        self._time += dt
        self._step_count += 1

        self._update_cold_actin(dt)
        self._update_stretch_reorientation(effective_dt)
        self._update_migration(effective_dt)

        # Continuous live lamellipodial ruffling & actin stress-fiber micro-remodeling
        if effective_dt > 0.0 and self._cells:
            t_now = float(self._time)
            for ci, cell in enumerate(self._cells):
                for lb in cell["lobes"]:
                    lb["ruffle_phase"] = float(
                        (lb["ruffle_phase"] + 0.18 * effective_dt * (1.3 if lb.get("is_lam") else 0.5))
                        % (2.0 * math.pi)
                    )
                for fi, f in enumerate(cell["fibers"]):
                    base_b = f.get("_base_brightness")
                    if base_b is None:
                        base_b = float(f["brightness"])
                        f["_base_brightness"] = base_b
                    f["brightness"] = base_b * (1.0 + 0.06 * math.sin(0.32 * t_now + ci * 1.7 + fi * 0.9))
            self._actin_dirty = True
            self._bf_dirty = True

        if self._drug_active or self._drug_washing_out:
            old_effect = self._drug_effect
            self._update_drug_effect(effective_dt)
            if abs(self._drug_effect - old_effect) > 0.001:
                self._actin_dirty = True
                self._bf_dirty = True

    def step_autonomous(self, dt: float = 1.0):
        self.step(dt)

    # ------------------------------------------------------------------
    # Ground truth & introspection APIs
    # ------------------------------------------------------------------

    def get_orientation_order(self) -> dict:
        """Compute nematic order parameter and mean orientation of active stress fibers."""
        if not self._cells:
            return {
                "cell_nematic_order": 0.0,
                "fiber_nematic_order": 0.0,
                "mean_orientation_deg": 0.0,
            }
        c_sum = sum(math.cos(2.0 * c["angle"]) for c in self._cells)
        s_sum = sum(math.sin(2.0 * c["angle"]) for c in self._cells)
        cell_order = math.hypot(c_sum, s_sum) / len(self._cells)

        fc_sum = 0.0
        fs_sum = 0.0
        fw_tot = 0.0
        for c in self._cells:
            for f in c["fibers"]:
                mat = float(f.get("maturity", 1.0))
                if mat < 0.05:
                    continue
                hyp = float(f.get("hypertrophy", 1.0))
                w = mat * hyp * f["brightness"] * max(5.0, float(f.get("length_world", 20.0)))
                th2 = 2.0 * float(f["orientation_angle"])
                fc_sum += w * math.cos(th2)
                fs_sum += w * math.sin(th2)
                fw_tot += w
        if fw_tot > 1e-6:
            fiber_order = math.hypot(fc_sum, fs_sum) / fw_tot
            mean_orient = math.degrees((0.5 * math.atan2(fs_sum, fc_sum)) % math.pi)
        else:
            fiber_order = cell_order
            mean_orient = math.degrees((0.5 * math.atan2(s_sum, c_sum)) % math.pi)
        return {
            "cell_nematic_order": round(float(cell_order), 4),
            "fiber_nematic_order": round(float(fiber_order), 4),
            "mean_orientation_deg": round(float(mean_orient), 1),
        }

    def get_ground_truth(self) -> dict:
        """Return ground truth for all cells."""
        cells = []
        for i, cell in enumerate(self._cells):
            fiber_counts = {t: 0 for t in ("ventral", "dorsal", "perinuclear_cap")}
            active_fibers = 0
            for f in cell["fibers"]:
                if float(f.get("maturity", 1.0)) < 0.05:
                    continue
                active_fibers += 1
                ft = f.get("type", "ventral")
                if ft in fiber_counts:
                    fiber_counts[ft] += 1
            arc_count = sum(1 for a in cell.get("arcs", []) if float(a.get("maturity", 1.0)) >= 0.05)
            fa_count = sum(1 for fa in cell["focal_adhesions"] if float(fa.get("maturity", 1.0)) >= 0.05)
            cells.append({
                "id": i,
                "cx": round(cell["cx"], 1),
                "cy": round(cell["cy"], 1),
                "angle_deg": round(math.degrees(cell["angle"]), 1),
                "length": round(cell["length"], 1),
                "width": round(cell["width"], 1),
                "n_fibers": active_fibers,
                "n_ventral": fiber_counts["ventral"],
                "n_dorsal": fiber_counts["dorsal"],
                "n_perinuclear_cap": fiber_counts["perinuclear_cap"],
                "n_transverse_arcs": arc_count,
                "n_focal_adhesions": fa_count,
                "has_lamellipodium": cell["has_lamellipodium"],
            })
        gt = {
            "n_cells": len(self._cells),
            "cells": cells,
        }
        if self._drug_name:
            profile = self._drug_profiles[self._drug_name]
            gt["drug"] = {
                "name": self._drug_name,
                "effect": round(self._drug_effect, 3),
                "active": self._drug_active,
                "washing_out": self._drug_washing_out,
                "fiber_brightness_mult": round(
                    1.0 - self._drug_effect * profile.get("fiber_dimming", 0), 3),
                "fa_brightness_mult": round(
                    1.0 - self._drug_effect * profile.get("fa_dimming", 0), 3),
            }
        gt["temperature"] = {
            "celsius": self._get_temperature(),
            "kinetics_factor": round(self._temperature_factor(), 3),
            "cold_actin_loss": round(self._cold_actin_loss, 3),
        }
        if self._stretch_strain > 0:
            order_info = self.get_orientation_order()
            angles = [math.degrees(c["angle"]) for c in self._cells]
            doubled = [2.0 * math.radians(a) for a in angles]
            R = abs(sum(complex(math.cos(d), math.sin(d)) for d in doubled)) / len(doubled)
            circ_std = math.degrees(math.sqrt(-2.0 * math.log(max(R, 1e-6)))) / 2.0
            gt["stretch"] = {
                "strain_pct": round(self._stretch_strain * 100.0, 1),
                "direction_deg": round(math.degrees(self._stretch_direction), 1),
                "mean_cell_angle_deg": order_info["mean_orientation_deg"],
                "cell_angle_std_deg": round(circ_std, 1),
                "nematic_order": order_info["fiber_nematic_order"],
            }
        return gt

    def get_fiber_type_stats(self) -> dict:
        """Return aggregate fiber type statistics across all cells."""
        totals = {t: 0 for t in ("ventral", "dorsal", "perinuclear_cap", "transverse_arc")}
        for cell in self._cells:
            for f in cell.get("fibers", []):
                if float(f.get("maturity", 1.0)) < 0.05:
                    continue
                ft = f.get("type", "ventral")
                totals[ft] = totals.get(ft, 0) + 1
            for a in cell.get("arcs", []):
                if float(a.get("maturity", 1.0)) >= 0.05:
                    totals["transverse_arc"] += 1
        n = max(len(self._cells), 1)
        return {
            "n_cells": len(self._cells),
            "total_ventral": totals["ventral"],
            "total_dorsal": totals["dorsal"],
            "total_perinuclear_cap": totals["perinuclear_cap"],
            "total_transverse_arc": totals["transverse_arc"],
            "mean_ventral_per_cell": round(totals["ventral"] / n, 2),
            "mean_dorsal_per_cell": round(totals["dorsal"] / n, 2),
            "mean_perinuclear_cap_per_cell": round(totals["perinuclear_cap"] / n, 2),
            "mean_transverse_arc_per_cell": round(totals["transverse_arc"] / n, 2),
            "dominant_type": max(totals, key=totals.get),
        }

    def get_cell_positions(self) -> list:
        return [[c["cx"], c["cy"]] for c in self._cells]

    def get_cell_orientations(self) -> list:
        return [math.degrees(c["angle"]) for c in self._cells]

    def add_channel(self, name: str, image: np.ndarray, mode_id: int):
        self._extra_channels[mode_id] = {"name": name, "image": image}

    def reset(self, seed: int = None):
        super().reset(seed)
        if seed is not None:
            self._noise_rng = np.random.default_rng(seed + 5555)
        self._vp_cache.clear()
        self._tx_field_cache.clear()
        self._state_version += 1
