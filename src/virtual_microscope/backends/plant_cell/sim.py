"""
PlantCellSim — Living green Elodea / leaf mesophyll tissue for virtual microscopy.

Simulates living aquatic plant leaf mesophyll cells (e.g. *Elodea canadensis*)
with photorealistic brightfield transmitted-light and multi-channel widefield
epifluorescence optical physics:
  - Space-filling staggered polygonal / elongated hexagonal cell files with
    naturally slanted transverse cross-walls, relaxed 3-way Y-junctions, and
    smoothly rounded inner cellulose corners
  - Translucent thick double-contoured cellulose cell walls (glassy bright
    middle lamella + dark refractive inner-wall borders + directional phase
    bevel) and an underlying out-of-focus Layer-2 leaf cell sheet
  - Clear pale central vacuoles framed by dozens of rich textured green
    discoid chloroplasts (with internal thylakoid grana mottling, natural
    size/tilt/focus variation, backlit 3D shading, and subtle contact shadows)
    undergoing continuous cortical cyclosis (cytoplasmic streaming)
  - Reversible hypertonic osmotic plasmolysis controlled via ``Perfusion``
    (``Perfusion='Drug'`` shrinks protoplasts inward with tightly clustered
    chloroplasts and visible Hechtian membrane tethers; ``Perfusion='Wash'``
    or ``'Off'`` restores turgid peripheral streaming; ``'Fix'`` freezes live
    dynamics)

Channels:
  - mode 0: ``brightfield`` — RGB (BGR internal) living green Elodea leaf tissue
  - mode 1: ``DAPI`` — peripheral chromatin-mottled oval nuclei with nucleoli
  - mode 2: ``Calcofluor-White`` — continuous glowing cellulose cell walls
  - mode 3: ``chlorophyll`` — red chlorophyll autofluorescence emitted by the
            live streaming chloroplasts
"""

from __future__ import annotations

import math
import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import (
    fast_blur,
    hot_pixels,
    make_periodic_tile,
    rgb_to_beer_lambert_absorb,
    vignette_map,
)
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

# Subpixel shift for crisp antialiased OpenCV vector rasterization (16x)
_SHIFT = 4
_SHIFT_MULT = 1 << _SHIFT

# Chloroplast sprite bank geometry
_N_CHLORO_VAR = 20
_N_CHLORO_ANG = 12


def _polygon_area_centroid(pts: np.ndarray) -> tuple[float, np.ndarray]:
    """Fast vectorized signed area magnitude and centroid of a 2D polygon (N, 2)."""
    x0 = pts[:, 0]
    y0 = pts[:, 1]
    x1 = np.empty_like(x0)
    y1 = np.empty_like(y0)
    x1[:-1] = x0[1:]
    x1[-1] = x0[0]
    y1[:-1] = y0[1:]
    y1[-1] = y0[0]
    cross = x0 * y1 - x1 * y0
    a2 = float(cross.sum())
    if abs(a2) < 1e-6:
        return 0.0, pts.mean(axis=0)
    inv = 1.0 / (3.0 * a2)
    cx = float(((x0 + x1) * cross).sum() * inv)
    cy = float(((y0 + y1) * cross).sum() * inv)
    return abs(0.5 * a2), np.array([cx, cy], dtype=np.float32)


def _chaikin_closed(pts: np.ndarray, iterations: int = 1, ratio: float = 0.22) -> np.ndarray:
    """Smoothly round corners of a closed 2D polygon via Chaikin corner-cutting."""
    cur = pts
    for _ in range(iterations):
        nxt = np.empty_like(cur)
        nxt[:-1] = cur[1:]
        nxt[-1] = cur[0]
        out = np.empty((len(cur) * 2, 2), dtype=np.float32)
        out[0::2] = (1.0 - ratio) * cur + ratio * nxt
        out[1::2] = ratio * cur + (1.0 - ratio) * nxt
        cur = out
    return cur


def _inset_polygon(pts: np.ndarray, inset: float) -> np.ndarray:
    """Vectorized inward miter inset of a closed 2D polygon."""
    n = len(pts)
    if n < 3 or inset <= 0.0:
        return pts.copy()

    prev_pts = np.empty_like(pts)
    prev_pts[0] = pts[-1]
    prev_pts[1:] = pts[:-1]
    next_pts = np.empty_like(pts)
    next_pts[:-1] = pts[1:]
    next_pts[-1] = pts[0]

    area2 = float((pts[:, 0] * next_pts[:, 1] - next_pts[:, 0] * pts[:, 1]).sum())
    sign = 1.0 if area2 >= 0.0 else -1.0

    e1 = pts - prev_pts
    e2 = next_pts - pts
    e1 /= np.maximum(np.hypot(e1[:, 0], e1[:, 1]), 1e-6)[:, None]
    e2 /= np.maximum(np.hypot(e2[:, 0], e2[:, 1]), 1e-6)[:, None]

    n1 = np.column_stack((-e1[:, 1] * sign, e1[:, 0] * sign))
    n2 = np.column_stack((-e2[:, 1] * sign, e2[:, 0] * sign))

    bis = n1 + n2
    bis_len = np.hypot(bis[:, 0], bis[:, 1])
    safe_len = np.where(bis_len > 1e-4, bis_len, 1.0)
    bu = np.where((bis_len > 1e-4)[:, None], bis / safe_len[:, None], n1)
    denom = np.maximum(0.48, bu[:, 0] * n1[:, 0] + bu[:, 1] * n1[:, 1])
    step = np.minimum(inset / denom, inset * 2.0)
    out = (pts + bu * step[:, None]).astype(np.float32)

    old_area, c = _polygon_area_centroid(pts)
    new_area, _ = _polygon_area_centroid(out)
    if new_area < old_area * 0.15:
        return (c + 0.72 * (pts - c)).astype(np.float32)
    return out


def _compute_inward_normals(poly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit tangents and inward unit normals along a closed polygon."""
    prev_p = np.roll(poly, 1, axis=0)
    next_p = np.roll(poly, -1, axis=0)
    area2 = float((poly[:, 0] * next_p[:, 1] - next_p[:, 0] * poly[:, 1]).sum())
    sign = 1.0 if area2 >= 0.0 else -1.0

    tang = next_p - prev_p
    tlen = np.maximum(np.hypot(tang[:, 0], tang[:, 1]), 1e-6)
    tang = (tang / tlen[:, None]).astype(np.float32)
    norm_in = np.column_stack((-tang[:, 1] * sign, tang[:, 0] * sign)).astype(np.float32)
    return tang, norm_in


# ── Pre-rendered Photorealistic Discoid Chloroplast Sprite Bank ──────────────

_CHLORO_BANK_CACHE: dict[tuple[float, str], tuple[list, int]] = {}


def _build_chloroplast_bank(scale: float, staining: str = "elodea") -> tuple[list, int]:
    """Build cached bank of rich textured discoid chloroplast sprites at ``scale``.

    Returns ``(bank, half_size)`` where ``bank[var_idx][ang_idx]`` is a tuple:
      ``(premult_bgr_f32, inv_alpha_f32, fluo_u8, opd_f32)``
    all of shape ``(S, S, 3)`` or ``(S, S)`` with ``S = 2 * half_size + 1``.
    """
    sc_key = round(float(np.clip(scale, 0.5, 6.0)), 2)
    tint_key = "iodine" if staining == "iodine" else (
        "toluidine" if staining == "toluidine" else "elodea"
    )
    key = (sc_key, tint_key)
    cached = _CHLORO_BANK_CACHE.get(key)
    if cached is not None:
        return cached

    # World radius ~5.5-9.8 px; sprite covers radius + soft contact shadow
    max_r_px = min(44.0, 10.2 * sc_key)
    half_s = max(6, int(math.ceil(max_r_px + 3.0 * max(1.0, sc_key ** 0.5))))
    s = 2 * half_s + 1
    yy, xx = np.mgrid[-half_s : half_s + 1, -half_s : half_s + 1].astype(np.float32)

    rng = np.random.default_rng(20261221)
    # Light direction in screen space: upper-left sunlit (-0.64, -0.77)
    lx_d, ly_d = -0.64, -0.77
    sh_dx, sh_dy = 1.45 * min(2.0, sc_key ** 0.6), 1.65 * min(2.0, sc_key ** 0.6)

    bank: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []

    for v in range(_N_CHLORO_VAR):
        # 15 crisp in-focus variants + 5 slightly defocused upper/lower Z-plane variants
        is_defocus = v >= 15
        if is_defocus:
            rx_w = float(rng.uniform(5.8, 8.6))
            aspect = float(rng.uniform(1.05, 1.32))
            z_blur = float(rng.uniform(1.25, 2.25)) * max(0.85, sc_key ** 0.55)
            alpha_cap = float(rng.uniform(0.56, 0.78))
        else:
            rx_w = float(rng.uniform(6.0, 9.4))
            aspect = float(rng.uniform(1.10, 1.62))
            z_blur = float(rng.uniform(0.32, 0.58)) * max(0.80, sc_key ** 0.45)
            alpha_cap = float(rng.uniform(0.88, 0.97))

        ry_w = rx_w / aspect
        rx = rx_w * sc_key
        ry = ry_w * sc_key
        # Cap sprite ellipse safely inside box
        fit = min(1.0, (half_s - 2.5) / max(rx, ry, 1.0))
        rx *= fit
        ry *= fit

        # Natural chlorophyll hue/brightness variation per organelle (in RGB)
        hue_shift = float(rng.uniform(-14.0, 16.0))
        val_shift = float(rng.uniform(-14.0, 14.0))
        if tint_key == "iodine":
            # Elodea with dilute Lugol's iodine: olive-emerald chloroplasts with warmer amber starch
            base_r = 128.0 + hue_shift * 0.9 + val_shift * 0.7
            base_g = 152.0 + val_shift * 0.9
            base_b = 34.0 + val_shift * 0.25
        elif tint_key == "toluidine":
            base_r = 96.0 + hue_shift * 0.6 + val_shift * 0.6
            base_g = 148.0 + val_shift * 0.9
            base_b = 76.0 + val_shift * 0.4
        else:
            # Authentic living Elodea leaf chlorophyll green matching ref_plant_cell:
            # warm olive-emerald body (~124, 158, 34) with mottled dark grana & sunlit yellow-green translucency
            base_r = 124.0 + hue_shift + val_shift * 0.78
            base_g = 158.0 + hue_shift * 0.42 + val_shift * 0.92
            base_b = 34.0 + val_shift * 0.30

        # Rich internal thylakoid grana mottling spots (characteristic dappled texture!)
        n_grana = int(rng.integers(11, 20))
        grana_specs = [
            (
                float(rng.uniform(-0.74, 0.74)),
                float(rng.uniform(-0.74, 0.74)),
                float(rng.uniform(0.14, 0.30)),
                float(rng.uniform(0.24, 0.48)),
            )
            for _ in range(n_grana)
        ]
        # 3-6 brighter translucent stroma / backlit pockets
        n_bright = int(rng.integers(3, 7))
        bright_specs = [
            (
                float(rng.uniform(-0.62, 0.62)),
                float(rng.uniform(-0.62, 0.62)),
                float(rng.uniform(0.16, 0.30)),
                float(rng.uniform(0.16, 0.30)),
            )
            for _ in range(n_bright)
        ]
        # Subtle organic boundary wobble (2nd & 3rd harmonic)
        w2_a = float(rng.uniform(-0.045, 0.045))
        w2_p = float(rng.uniform(0.0, 2.0 * math.pi))
        w3_a = float(rng.uniform(-0.032, 0.032))
        w3_p = float(rng.uniform(0.0, 2.0 * math.pi))

        ang_list = []
        for a_idx in range(_N_CHLORO_ANG):
            th = a_idx * (math.pi / _N_CHLORO_ANG)
            ct, st = math.cos(th), math.sin(th)
            # Local ellipse coordinates
            u = xx * ct + yy * st
            w_c = -xx * st + yy * ct
            phi = np.arctan2(w_c, u)
            wob = 1.0 + w2_a * np.cos(2.0 * phi + w2_p) + w3_a * np.cos(3.0 * phi + w3_p)
            un = u / np.maximum(rx * wob, 1.0)
            wn = w_c / np.maximum(ry * wob, 1.0)
            r2 = un * un + wn * wn
            r_norm = np.sqrt(np.maximum(r2, 1e-6))

            # Crisp yet organic translucent boundary (NO cartoon hard outline!)
            edge_soft = max(0.10, 1.55 / max(min(rx, ry), 2.5))
            alpha_core = np.clip((1.0 + 0.48 * edge_soft - r_norm) / (1.75 * edge_soft), 0.0, 1.0)
            alpha_core = alpha_core * alpha_core * (3.0 - 2.0 * alpha_core)

            # Biconvex lens height profile
            dome = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

            # Internal thylakoid grana mottling (distinct dappled dark-olive grana inside stroma)
            grana = np.zeros_like(dome)
            for gu, gw, gr, gamp in grana_specs:
                d2 = ((un - gu) ** 2 + (wn - gw) ** 2) / (gr * gr)
                grana += gamp * np.exp(-0.5 * d2)
            grana = np.clip(grana, 0.0, 0.64)

            stroma_hi = np.zeros_like(dome)
            for bu, bw, br, bamp in bright_specs:
                d2 = ((un - bu) ** 2 + (wn - bw) ** 2) / (br * br)
                stroma_hi += bamp * np.exp(-0.5 * d2)
            stroma_hi = np.clip(stroma_hi, 0.0, 0.36)

            # Screen-space directional 3D backlit refraction (consistent upper-left light!)
            nx_loc = un / max(rx, 1.0)
            ny_loc = wn / max(ry, 1.0)
            nx_scr = nx_loc * ct - ny_loc * st
            ny_scr = nx_loc * st + ny_loc * ct
            n_mag = np.sqrt(nx_scr * nx_scr + ny_scr * ny_scr + (0.45 / max(rx, 1.0)) ** 2)
            dot_l = (nx_scr * lx_d + ny_scr * ly_d) / np.maximum(n_mag, 1e-6)

            # Delicate translucent double-membrane envelope rim (subtle olive, NOT dark cartoon ring)
            rim = np.exp(-((r_norm - 0.91) / 0.12) ** 2)
            sunlit = np.clip(dot_l, 0.0, 1.0) * (0.42 + 0.58 * dome)
            shadow_side = np.clip(-dot_l, 0.0, 1.0) * (0.30 + 0.70 * (1.0 - dome))

            # Compose natural backlit chlorophyll transmittance RGB
            shade = (
                1.0
                + 0.24 * sunlit
                + 0.14 * dome
                + 0.20 * stroma_hi * (0.35 + 0.65 * dome)
                - 0.42 * grana * (0.35 + 0.65 * dome)
                - 0.15 * rim
                - 0.20 * shadow_side
            )
            cr = np.clip(base_r * shade + 22.0 * sunlit - 8.0 * rim, 34.0, 232.0)
            cg = np.clip(base_g * shade + 20.0 * sunlit - 10.0 * rim, 54.0, 240.0)
            cb = np.clip(base_b * shade + 16.0 * sunlit - 4.0 * rim, 14.0, 148.0)

            # Very gentle soft lower-right refractive shadow
            us = (xx - sh_dx) * ct + (yy - sh_dy) * st
            ws = -(xx - sh_dx) * st + (yy - sh_dy) * ct
            rs2 = (us / max(rx * 1.04, 1.0)) ** 2 + (ws / max(ry * 1.04, 1.0)) ** 2
            sh_mask = np.exp(-np.maximum(rs2 - 0.58, 0.0) * 2.2) * (1.0 - alpha_core)
            sh_alpha = (0.09 if not is_defocus else 0.04) * sh_mask

            alpha_body = alpha_core * (alpha_cap * 0.92)
            if z_blur > 0.35:
                # Blur premultiplied color + alpha together for realistic optical defocus
                bgr_pre = np.stack([cb * alpha_body, cg * alpha_body, cr * alpha_body], axis=-1)
                bgr_pre = cv2.GaussianBlur(bgr_pre, (0, 0), z_blur)
                alpha_body = cv2.GaussianBlur(alpha_body, (0, 0), z_blur)
                sh_alpha = cv2.GaussianBlur(sh_alpha, (0, 0), max(0.7, z_blur * 1.2))
            else:
                bgr_pre = np.stack([cb * alpha_body, cg * alpha_body, cr * alpha_body], axis=-1)

            # Combine subtle dark olive-gray shadow underneath the chloroplast body
            sh_bgr = np.array([108.0, 122.0, 110.0], dtype=np.float32)
            eff_sh = sh_alpha * (1.0 - alpha_body)
            total_alpha = np.clip(alpha_body + eff_sh, 0.0, 1.0)
            premult_bgr = (bgr_pre + eff_sh[:, :, None] * sh_bgr[None, None, :]).astype(np.float32)
            inv_alpha = (1.0 - total_alpha).astype(np.float32)

            # Matching chlorophyll fluorescence sprite (mode 3) — mottled grana emission!
            fluo_f = (
                alpha_core
                * (0.48 + 0.52 * dome)
                * (0.88 + 0.32 * grana)
                * (0.72 if is_defocus else 1.0)
            )
            if z_blur > 0.35:
                fluo_f = cv2.GaussianBlur(fluo_f, (0, 0), max(0.5, z_blur * 1.15))
            fluo_u8 = np.clip(fluo_f * 235.0, 0.0, 255.0).astype(np.uint8)

            # Matching optical path difference dome for modular Phase/DIC/Darkfield
            opd_f = (dome * alpha_core * (0.65 if is_defocus else 0.95)).astype(np.float32)
            if z_blur > 0.35:
                opd_f = cv2.GaussianBlur(opd_f, (0, 0), max(0.5, z_blur))

            ang_list.append((premult_bgr, inv_alpha, fluo_u8, opd_f))
        bank.append(ang_list)

    if len(_CHLORO_BANK_CACHE) >= 12:
        _CHLORO_BANK_CACHE.clear()
    _CHLORO_BANK_CACHE[key] = (bank, half_s)
    return bank, half_s


class PlantCellSim(SimBase):
    """Living green Elodea leaf mesophyll simulation with cyclosis and plasmolysis."""

    continuous = True
    instrument_class: str = "compound_microscope"
    wellplate_supported: bool = False

    _TILE_SIZE = 256
    _TILE_WORLD = 256.0

    def _apply_exposure(self, viewport, exposure, intensity):
        """Fast clamped exposure scaling shared across brightfield and fluorescence."""
        scale = min(intensity * 0.02 * exposure, 2.0)
        if abs(scale - 1.0) < 1e-4:
            return viewport
        return cv2.convertScaleAbs(viewport, alpha=scale)

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        cell_length_range: tuple = (135, 195),
        cell_width_range: tuple = (68, 92),
        wall_thickness: float = 8.5,
        staining: str = "elodea",  # "elodea" (default living green), "iodine", "toluidine", "unstained"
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
                ("miRFP670(642/670)", "RED"): 3,      # Chlorophyll autofluorescence
            },
        )

        self._seed = int(seed)
        self._noise_rng = np.random.default_rng(self._seed + 5555)

        # Preserve 3-channel BGR output so living green Elodea chloroplasts and
        # translucent glassy cell walls survive the SimBase camera pipeline intact.
        self.rgb_mode = True

        # Modular rig optics declarations
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 192.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=2.2),
            SampleFluorophore("calcofluor", 2, "Calcofluor-White", relative_brightness=6.5),
            SampleFluorophore("chlorophyll", 3, "Chlorophyll", relative_brightness=4.6),
        ]
        self._tx_fields_cache: tuple | None = None

        # Cell parameters
        self.cell_length_range = cell_length_range
        self.cell_width_range = cell_width_range
        self.wall_thickness = float(wall_thickness)
        self.staining = str(staining or "elodea").lower()

        # Plasmolysis state (0.0 = turgid, 1.0 = fully plasmolyzed)
        self._plasmolysis_level = 0.0
        self._plasmolysis_target = 0.0
        self._plasmolysis_rate = 0.055
        self._deplasmolysis_rate = 0.055
        self._fixed = False
        self._perfusion_prev_label: str | None = None

        # Continuous cytoplasmic streaming (cyclosis) clock
        self._stream_time = 0.0

        # Per-channel OpticalPipelines
        self._pipeline = {
            0: OpticalPipeline(psf_sigma=0.35, vignette=0.0, rng_seed=self._seed + 101),
            1: OpticalPipeline(psf_sigma=0.75, vignette=0.0, rng_seed=self._seed + 202),
            2: OpticalPipeline(psf_sigma=0.65, vignette=0.0, rng_seed=self._seed + 303),
            3: OpticalPipeline(psf_sigma=0.62, vignette=0.0, rng_seed=self._seed + 404),
        }

        # Precompute periodic multi-scale Fourier noise tiles once (<3 ms)
        self._tile_fine = make_periodic_tile(self._TILE_SIZE, sigma_px=1.35, seed=self._seed + 4101)
        self._tile_med = make_periodic_tile(self._TILE_SIZE, sigma_px=3.6, seed=self._seed + 4102)
        self._tile_coarse = make_periodic_tile(self._TILE_SIZE, sigma_px=11.0, seed=self._seed + 4103)

        # Caches
        self._viewport_cache: dict = {}
        self._bf_static_cache: tuple | None = None
        self._direct_viewport_flag: bool = False

        # Legacy attribute placeholders
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None

        # Generate tissue geometry (Layer 1 in-focus + Layer 2 out-of-focus)
        self._generate_cells()

    # ──────────────────────────────────────────────────────────────────
    # Tissue Geometry Generation (Elongated Hexagonal Elodea Cell Files)
    # ──────────────────────────────────────────────────────────────────

    def _warp_points(self, pts: np.ndarray, tissue_angle: float,
                     warp_params: tuple) -> np.ndarray:
        """Apply gentle organic leaf-blade undulation + global rotation around world center."""
        amp1, freq1, ph1, amp2, freq2, ph2 = warp_params
        wc = self.width * 0.5
        hc = self.height * 0.5
        u = pts[:, 0] - wc
        v = pts[:, 1] - hc

        dv = amp1 * np.sin(u * freq1 + ph1) + amp2 * np.cos(u * freq2 + v * 0.004 + ph2)
        du = (amp1 * 0.28) * np.sin(v * freq1 * 1.3 + ph2)
        u2 = u + du
        v2 = v + dv

        rad = np.radians(tissue_angle)
        c, s = np.cos(rad), np.sin(rad)
        out = np.empty_like(pts, dtype=np.float32)
        out[:, 0] = wc + u2 * c - v2 * s
        out[:, 1] = hc + u2 * s + v2 * c
        return out

    def _build_epidermal_layer(
        self,
        rng: np.random.Generator,
        tissue_angle: float,
        warp_params: tuple,
        offset_uv: tuple[float, float] = (0.0, 0.0),
        scale_mult: float = 1.0,
        build_cell_details: bool = True,
    ) -> tuple[list[dict], list[tuple[np.ndarray, tuple[float, float, float, float]]]]:
        """Build space-filling staggered elongated hexagonal Elodea mesophyll cells."""
        l_min, l_max = self.cell_length_range
        w_min, w_max = self.cell_width_range
        l_mean = 0.5 * (l_min + l_max) * scale_mult
        w_mean = 0.5 * (w_min + w_max) * scale_mult

        # Generous padding so rotated diagonal tissue always covers 100% of world
        diag_pad = max(self.width, self.height) * 0.55
        pad_x = max(diag_pad, l_max * 1.8)
        pad_y = max(diag_pad, w_max * 3.5)
        ou, ov = offset_uv

        # 1. Longitudinal row boundary baseline positions
        row_y = []
        y = -pad_y + ov
        while y < self.height + pad_y:
            row_y.append(y)
            y += float(rng.uniform(w_min, w_max)) * scale_mult
        row_y.append(y)
        n_rows = len(row_y) - 1

        # 2. Staggered slanted transverse cross-walls per row
        row_cross: list[list[tuple[float, float]]] = []
        min_gap_u = max(18.0, w_mean * 0.36)
        for r in range(n_rows):
            rw = row_y[r + 1] - row_y[r]
            stagger = ((0.48 + float(rng.uniform(-0.14, 0.14))) * l_mean
                       if (r % 2) else float(rng.uniform(-0.12, 0.12)) * l_mean)
            u = -pad_x - stagger + ou
            walls = []
            while u < self.width + pad_x:
                slant = float(rng.normal(0.0, 0.28 * rw))
                slant = float(np.clip(slant, -0.48 * rw, 0.48 * rw))
                u_top = u - 0.5 * slant
                u_bot = u + 0.5 * slant
                walls.append((u_top, u_bot))
                u += float(rng.uniform(l_min, l_max)) * scale_mult
            row_cross.append(walls)

        # 3. Build shared 3-way Y-junction vertices along each longitudinal boundary
        verts_uv: list[list[float]] = []
        cross_vid: dict[tuple[int, int, int], int] = {}
        boundary_vids: list[list[int]] = []

        for b in range(n_rows + 1):
            pts_on_b = []
            if b > 0:
                for wi, (_, u_bot) in enumerate(row_cross[b - 1]):
                    pts_on_b.append([u_bot, -1, b - 1, wi, 1])
            if b < n_rows:
                for wi, (u_top, _) in enumerate(row_cross[b]):
                    pts_on_b.append([u_top, +1, b, wi, 0])
            pts_on_b.sort(key=lambda item: item[0])

            for i in range(1, len(pts_on_b)):
                if pts_on_b[i][0] - pts_on_b[i - 1][0] < min_gap_u:
                    pts_on_b[i][0] = pts_on_b[i - 1][0] + min_gap_u

            # Organic hexagonal ~120 deg Y-junction pull
            y_base = row_y[b]
            local_rw = (row_y[min(b + 1, n_rows)] - row_y[max(b - 1, 0)]) * 0.5
            b_vids = []
            for u_val, side, r_i, w_i, is_bot in pts_on_b:
                pull = side * float(rng.uniform(0.09, 0.17)) * local_rw
                jitter_y = float(rng.normal(0.0, 0.032 * local_rw))
                vid = len(verts_uv)
                verts_uv.append([u_val, y_base + pull + jitter_y])
                cross_vid[(r_i, w_i, is_bot)] = vid
                b_vids.append(vid)
            boundary_vids.append(b_vids)

        verts_uv_arr = np.asarray(verts_uv, dtype=np.float32)
        vid_pos_on_b: list[dict[int, int]] = [
            {vid: idx for idx, vid in enumerate(bv)} for bv in boundary_vids
        ]

        # 4. Shared gently curved wall polylines in world coords
        edge_world_cache: dict[tuple[int, int], np.ndarray] = {}

        def _make_edge(v0: int, v1: int, is_transverse: bool) -> np.ndarray:
            key = (v0, v1) if v0 < v1 else (v1, v0)
            arr = edge_world_cache.get(key)
            if arr is None:
                p0 = verts_uv_arr[key[0]]
                p1 = verts_uv_arr[key[1]]
                dv = p1 - p0
                elen = float(np.hypot(dv[0], dv[1]))
                n_seg = max(3, min(10, int(elen / 20.0) + 1))
                t = np.linspace(0.0, 1.0, n_seg + 1, dtype=np.float32)
                base = p0[None, :] + t[:, None] * dv[None, :]
                if elen > 5.0:
                    nx, ny = -dv[1] / elen, dv[0] / elen
                    bow_std = min(2.2, elen * (0.042 if is_transverse else 0.016))
                    wave_std = min(0.75, elen * 0.009)
                    bow = float(rng.normal(0.0, bow_std))
                    sw = float(rng.normal(0.0, wave_std))
                    disp = bow * np.sin(np.pi * t) + sw * np.sin(2.0 * np.pi * t)
                    base[:, 0] += nx * disp
                    base[:, 1] += ny * disp
                w_pts = self._warp_points(base, tissue_angle, warp_params)
                edge_world_cache[key] = w_pts
                arr = w_pts
            return arr if v0 < v1 else arr[::-1]

        # 5. Assemble closed space-filling cell polygons
        keep_mx = l_max * 1.1
        keep_my = l_max * 1.1
        wall_half = max(1.8, self.wall_thickness * 0.38)

        cells = []
        used_edge_keys: set[tuple[int, int]] = set()
        shared_edges: list[tuple[np.ndarray, tuple[float, float, float, float]]] = []

        def _register_edge(va: int, vb: int, is_trans: bool) -> np.ndarray:
            pts = _make_edge(va, vb, is_trans)
            ekey = (va, vb) if va < vb else (vb, va)
            if ekey not in used_edge_keys:
                used_edge_keys.add(ekey)
                ew = edge_world_cache[ekey]
                ebbox = (float(ew[:, 0].min()), float(ew[:, 1].min()),
                         float(ew[:, 0].max()), float(ew[:, 1].max()))
                shared_edges.append((ew, ebbox))
            return pts

        verts_world_all = self._warp_points(verts_uv_arr, tissue_angle, warp_params)

        for r in range(n_rows):
            n_w = len(row_cross[r])
            if n_w < 2:
                continue
            top_b = boundary_vids[r]
            bot_b = boundary_vids[r + 1]
            top_map = vid_pos_on_b[r]
            bot_map = vid_pos_on_b[r + 1]

            for k in range(n_w - 1):
                vt0 = cross_vid[(r, k, 0)]
                vt1 = cross_vid[(r, k + 1, 0)]
                vb0 = cross_vid[(r, k, 1)]
                vb1 = cross_vid[(r, k + 1, 1)]

                c4 = verts_world_all[[vt0, vt1, vb1, vb0]]
                if (c4[:, 0].max() < -keep_mx or c4[:, 0].min() > self.width + keep_mx
                        or c4[:, 1].max() < -keep_my or c4[:, 1].min() > self.height + keep_my):
                    continue

                it0, it1 = top_map[vt0], top_map[vt1]
                ib0, ib1 = bot_map[vb0], bot_map[vb1]
                if it1 <= it0 or ib1 <= ib0:
                    continue

                parts = []
                cell_vids = []
                for idx in range(it0, it1):
                    va, vb = top_b[idx], top_b[idx + 1]
                    parts.append(_register_edge(va, vb, False)[:-1])
                    cell_vids.append(va)
                parts.append(_register_edge(vt1, vb1, True)[:-1])
                cell_vids.append(vt1)
                for idx in range(ib1, ib0, -1):
                    va, vb = bot_b[idx], bot_b[idx - 1]
                    parts.append(_register_edge(va, vb, False)[:-1])
                    cell_vids.append(va)
                parts.append(_register_edge(vb0, vt0, True)[:-1])
                cell_vids.append(vb0)

                poly_w = np.vstack(parts).astype(np.float32)
                area, centroid = _polygon_area_centroid(poly_w)
                if area < 350.0:
                    continue

                rel = poly_w - centroid
                cov = (rel.T @ rel) / len(rel)
                _, eigvecs = np.linalg.eigh(cov)
                major_vec = eigvecs[:, 1]
                if major_vec[0] < 0:
                    major_vec = -major_vec
                minor_vec = np.array([-major_vec[1], major_vec[0]], dtype=np.float32)
                cell_angle = float(np.degrees(np.arctan2(major_vec[1], major_vec[0])))

                proj_maj = rel @ major_vec
                proj_min = rel @ minor_vec
                cell_len = float(proj_maj.max() - proj_maj.min())
                cell_wid = float(proj_min.max() - proj_min.min())
                if cell_len < 30.0 or cell_wid < 18.0:
                    continue

                if build_cell_details:
                    inner_raw = _inset_polygon(poly_w, wall_half)
                    # Double Chaikin smoothing gives natural thickened rounded inner corners
                    inner_poly = _chaikin_closed(inner_raw, iterations=2, ratio=0.23)
                else:
                    inner_poly = poly_w

                wbx0, wby0 = float(poly_w[:, 0].min()), float(poly_w[:, 1].min())
                wbx1, wby1 = float(poly_w[:, 0].max()), float(poly_w[:, 1].max())

                cells.append({
                    "poly": poly_w,
                    "inner_poly": inner_poly,
                    "bbox": (wbx0, wby0, wbx1, wby1),
                    "cx": float(centroid[0]),
                    "cy": float(centroid[1]),
                    "length": cell_len,
                    "width": cell_wid,
                    "angle": cell_angle,
                    "major_vec": major_vec.astype(np.float32),
                    "minor_vec": minor_vec.astype(np.float32),
                    "vertices": verts_world_all[cell_vids],
                })

        return cells, shared_edges

    def _generate_cells(self):
        """Generate Layer-1 (in-focus) and Layer-2 (deeper Elodea sheet) leaf cells."""
        rng = self.rng
        # Steep oblique leaf-blade orientation (~64-75 deg from horizontal, matching ref)
        tissue_angle = float(rng.uniform(-74.0, -64.0))
        self._tissue_angle = tissue_angle

        warp_params = (
            float(rng.uniform(4.0, 8.5)),
            float(rng.uniform(0.006, 0.011)),
            float(rng.uniform(0.0, 2.0 * np.pi)),
            float(rng.uniform(1.8, 3.8)),
            float(rng.uniform(0.013, 0.020)),
            float(rng.uniform(0.0, 2.0 * np.pi)),
        )

        # Layer 1: Primary in-focus living Elodea leaf cells
        cells, shared_edges = self._build_epidermal_layer(
            rng, tissue_angle, warp_params,
            offset_uv=(0.0, 0.0), scale_mult=1.0, build_cell_details=True,
        )

        # Populate per-cell biological structures strictly inside each cell
        for cell in cells:
            inner = cell["inner_poly"]
            inner_cv = inner.reshape(-1, 1, 2).astype(np.float32)
            cx, cy = cell["cx"], cell["cy"]
            c_len = cell["length"]
            c_wid = cell["width"]
            maj = cell["major_vec"]
            mnr = cell["minor_vec"]

            # Peripheral oval nucleus (~14-19 um major diameter, pushed near wall by vacuole)
            nuc_r = float(rng.uniform(7.5, 10.2))
            nuc_aspect = float(rng.uniform(1.38, 1.72))
            nuc_r2 = min(nuc_r / nuc_aspect, c_wid * 0.24)
            nuc_r = nuc_r2 * nuc_aspect

            nuc_x, nuc_y = cx, cy
            best_dist = -1e9
            for _ in range(14):
                s_sign = -1.0 if rng.random() < 0.5 else 1.0
                along = float(rng.uniform(-0.32, 0.32)) * c_len
                across = s_sign * float(rng.uniform(0.18, 0.34)) * c_wid
                cand_x = cx + along * maj[0] + across * mnr[0]
                cand_y = cy + along * maj[1] + across * mnr[1]
                d_wall = float(cv2.pointPolygonTest(inner_cv, (cand_x, cand_y), True))
                if d_wall >= nuc_r2 * 1.10:
                    nuc_x, nuc_y = cand_x, cand_y
                    break
                if d_wall > best_dist:
                    best_dist = d_wall
                    nuc_x, nuc_y = cand_x, cand_y

            n_nucleoli = 2 if rng.random() < 0.30 else 1
            nucleoli = []
            for ni in range(n_nucleoli):
                n_ang = float(rng.uniform(0, 2.0 * np.pi))
                n_dist = float(rng.uniform(0.06, 0.30)) if n_nucleoli == 1 else float(rng.uniform(0.22, 0.40))
                if ni == 1:
                    n_ang = nucleoli[0][0] + float(rng.uniform(2.3, 4.0))
                n_rad = float(rng.uniform(0.26, 0.35))
                nucleoli.append((n_ang, n_dist, n_rad))

            # Closed cortical streaming track along inner_poly with local tangents & inward normals
            tang_v, norm_v = _compute_inward_normals(inner)
            ring = np.vstack([inner, inner[0:1]]).astype(np.float32)
            ring_tang = np.vstack([tang_v, tang_v[0:1]]).astype(np.float32)
            ring_norm = np.vstack([norm_v, norm_v[0:1]]).astype(np.float32)
            seg_d = np.hypot(np.diff(ring[:, 0]), np.diff(ring[:, 1]))
            ring_s = np.concatenate(([0.0], np.cumsum(seg_d))).astype(np.float32)
            perim_len = float(ring_s[-1]) if len(ring_s) > 1 else 1.0

            # ── Dozens of living green discoid chloroplasts per cell! ──
            # Lush dense cortical ring (~1 per 11.8 px of perimeter -> 30-42 per cell!)
            n_cort = max(20, min(46, int(round(perim_len / 11.8))))
            base_s = np.linspace(0.0, perim_len, n_cort, endpoint=False, dtype=np.float32)
            jitter_s = rng.uniform(-0.32, 0.32, n_cort).astype(np.float32) * (perim_len / n_cort)
            s_cort = np.mod(base_s + jitter_s + float(rng.uniform(0.0, perim_len)), perim_len)

            # Second inner-cortical / upper-lower face tier (~24%) for rich natural packing around vacuole
            n_face = max(4, int(round(n_cort * 0.24)))
            s_face = rng.uniform(0.0, perim_len, n_face).astype(np.float32)

            s_init = np.concatenate([s_cort, s_face]).astype(np.float32)
            n_chl = len(s_init)

            # Inward offset strictly inside inner_poly so chloroplasts nestle snugly against wall without crossing!
            max_in_px = max(13.0, min(27.0, c_wid * 0.35))
            in_cort = rng.uniform(7.2, min(13.5, max_in_px * 0.62), n_cort).astype(np.float32)
            in_face = rng.uniform(min(13.0, max_in_px * 0.56), max_in_px * 0.96, n_face).astype(np.float32)
            chl_inward_px = np.concatenate([in_cort, in_face]).astype(np.float32)

            # Sprite variant assignment: cortical mostly crisp (0..14), face mostly slightly defocused (15..19)
            var_cort = rng.integers(0, 15, size=n_cort).astype(np.int32)
            # ~14% of cortical ones sit slightly off focal plane for authentic 3D depth
            off_z = rng.random(n_cort) < 0.14
            var_cort[off_z] = rng.integers(15, _N_CHLORO_VAR, size=int(off_z.sum())).astype(np.int32)
            var_face = rng.integers(15, _N_CHLORO_VAR, size=n_face).astype(np.int32)
            # Some face ones crisp on upper wall
            on_z = rng.random(n_face) < 0.35
            var_face[on_z] = rng.integers(0, 15, size=int(on_z.sum())).astype(np.int32)
            chl_variant = np.concatenate([var_cort, var_face]).astype(np.int32)

            # Orientation jitter relative to local wall tangent
            ang_jitter_cort = rng.normal(0.0, 0.28, n_cort).astype(np.float32)
            ang_jitter_face = rng.uniform(-math.pi, math.pi, n_face).astype(np.float32)
            chl_ang_jit = np.concatenate([ang_jitter_cort, ang_jitter_face]).astype(np.float32)

            # Per-cell cyclosis direction (+1 CW or -1 CCW) and natural streaming speed
            stream_dir = 1.0 if rng.random() < 0.5 else -1.0
            base_speed = float(rng.uniform(7.5, 13.5)) * stream_dir
            # Individual chloroplast speed factor (face-mounted ones drift slower)
            spd_cort = rng.uniform(0.86, 1.14, n_cort).astype(np.float32)
            spd_face = rng.uniform(0.35, 0.72, n_face).astype(np.float32)
            chl_speed = (base_speed * np.concatenate([spd_cort, spd_face])).astype(np.float32)

            # During plasmolysis, chloroplasts cluster naturally into the shrunken protoplast
            chl_cluster_r = rng.uniform(0.18, 0.84, n_chl).astype(np.float32)
            chl_cluster_ang = rng.uniform(0.0, 2.0 * math.pi, n_chl).astype(np.float32)

            # Tiny clear refractive cytoplasmic vesicles / peroxisomes near the vacuole edge
            n_ves = int(rng.integers(6, 13))
            ves_s0 = rng.uniform(0.0, perim_len, n_ves).astype(np.float32)
            ves_in_px = rng.uniform(10.0, max(16.0, c_wid * 0.36), n_ves).astype(np.float32)
            ves_rad = rng.uniform(0.85, 1.85, n_ves).astype(np.float32)
            ves_speed = base_speed * rng.uniform(0.65, 1.25, n_ves).astype(np.float32)

            # Delicate cytoplasmic strands (visible faintly in turgid cells)
            n_strands = int(rng.choice([1, 2, 2, 3]))
            strands = []
            if len(inner) >= 6:
                chosen_idx = rng.choice(len(inner), size=min(n_strands, len(inner)), replace=False)
                p0 = np.array([nuc_x, nuc_y], dtype=np.float32)
                ts = np.linspace(0.0, 1.0, 7, dtype=np.float32)[:, None]
                for idx in chosen_idx:
                    p2 = inner[int(idx)].astype(np.float32)
                    d = p2 - p0
                    dl = float(np.hypot(d[0], d[1]))
                    if dl < 12.0:
                        continue
                    perp = np.array([-d[1] / dl, d[0] / dl], dtype=np.float32)
                    ctrl = 0.5 * (p0 + p2) + perp * float(rng.normal(0.0, min(5.0, dl * 0.10)))
                    curve = ((1.0 - ts) ** 2) * p0 + 2.0 * (1.0 - ts) * ts * ctrl + (ts ** 2) * p2
                    strands.append(curve.astype(np.float32))

            # Hechtian membrane tether anchor points on inner_poly (for plasmolysis)
            n_hech = min(11, len(inner))
            h_idx = rng.choice(len(inner), size=n_hech, replace=False)
            hechtian_targets = [
                (inner[int(hi)].astype(np.float32), float(rng.uniform(0.75, 1.0)), int(hi))
                for hi in h_idx
            ]

            cell["nuc_x"] = float(nuc_x)
            cell["nuc_y"] = float(nuc_y)
            cell["nuc_r"] = float(nuc_r)
            cell["nuc_r2"] = float(nuc_r2)
            cell["nuc_aspect"] = float(nuc_aspect)
            cell["nuc_angle"] = cell["angle"] + float(rng.uniform(-9.0, 9.0))
            cell["nucleoli"] = nucleoli
            cell["strands"] = strands
            cell["n_strands"] = len(strands)
            cell["vacuole_clarity"] = float(rng.uniform(0.86, 0.96))
            cell["vac_tint_jitter"] = float(rng.normal(0.0, 4.2))
            cell["dapi_expr"] = float(np.clip(np.exp(rng.normal(0.0, 0.16)), 0.72, 1.30))
            cell["plasm_lag"] = float(rng.uniform(0.86, 1.15))

            cell["ring_pts"] = ring
            cell["ring_tang"] = ring_tang
            cell["ring_norm"] = ring_norm
            cell["ring_s"] = ring_s
            cell["perim_len"] = perim_len

            cell["chl_s0"] = s_init
            cell["chl_inward_px"] = chl_inward_px
            cell["chl_variant"] = chl_variant
            cell["chl_ang_jit"] = chl_ang_jit
            cell["chl_speed"] = chl_speed
            cell["chl_cluster_r"] = chl_cluster_r
            cell["chl_cluster_ang"] = chl_cluster_ang
            cell["n_chloroplasts"] = n_chl
            cell["stream_speed"] = base_speed

            cell["ves_s0"] = ves_s0
            cell["ves_in_px"] = ves_in_px
            cell["ves_rad"] = ves_rad
            cell["ves_speed"] = ves_speed

            cell["hechtian_targets"] = hechtian_targets

        self._cells = cells
        self._shared_edges = shared_edges
        self.n_cells = len(cells)

        # Layer 2: Out-of-focus underlying Elodea leaf cell layer (walls + soft green chloroplasts)
        bg_rng = np.random.default_rng(self._seed + 88881)
        l2_cells, l2_edges = self._build_epidermal_layer(
            bg_rng,
            tissue_angle + float(bg_rng.uniform(-4.5, 4.5)),
            warp_params,
            offset_uv=(float(bg_rng.uniform(42.0, 88.0)), float(bg_rng.uniform(22.0, 44.0))),
            scale_mult=1.12,
            build_cell_details=False,
        )
        self._layer2_edges = l2_edges
        self._layer2_nuclei = []
        self._layer2_chloroplasts = []
        for c2 in l2_cells:
            if bg_rng.random() < 0.70:
                nx2 = c2["cx"] + float(bg_rng.uniform(-0.22, 0.22)) * c2["length"] * c2["major_vec"][0]
                ny2 = c2["cy"] + float(bg_rng.uniform(-0.22, 0.22)) * c2["length"] * c2["major_vec"][1]
                nr2 = float(bg_rng.uniform(7.0, 9.8))
                self._layer2_nuclei.append((nx2, ny2, nr2, nr2 / float(bg_rng.uniform(1.4, 1.75)), c2["angle"]))
            # Sparse soft defocused deeper chloroplasts
            n_l2c = int(bg_rng.integers(5, 11))
            poly2 = c2["poly"]
            c2_cent = np.array([c2["cx"], c2["cy"]], dtype=np.float32)
            for _ in range(n_l2c):
                p_v = poly2[int(bg_rng.integers(0, len(poly2)))]
                frac = float(bg_rng.uniform(0.18, 0.55))
                pt = p_v + frac * (c2_cent - p_v)
                self._layer2_chloroplasts.append((
                    float(pt[0]), float(pt[1]),
                    float(bg_rng.uniform(6.0, 9.0)),
                    float(bg_rng.uniform(4.5, 7.2)),
                    float(bg_rng.uniform(0.0, 180.0)),
                ))

        self._viewport_cache.clear()
        self._bf_static_cache = None

    # ──────────────────────────────────────────────────────────────────
    # Coordinate, Streaming & Texture Helpers
    # ──────────────────────────────────────────────────────────────────

    def _current_fov_window(self) -> tuple[float, float, float, float]:
        """Return (x0_world, y0_world, fov_world, scale_px_per_world) for current view."""
        obj = self.current_objectiv
        fov_world = float(self._FOV_MAP.get(obj, min(512, self.width)))
        cx_w = float(self.camera_offset[0] + self._drift_accumulator[0]) + self.viewport_width * 0.5
        cy_w = float(self.camera_offset[1] + self._drift_accumulator[1]) + self.viewport_height * 0.5
        half = fov_world * 0.5
        x0_w = max(0.0, min(cx_w - half, float(self.width) - fov_world))
        y0_w = max(0.0, min(cy_w - half, float(self.height) - fov_world))
        scale = self.viewport_width / fov_world
        return x0_w, y0_w, fov_world, scale

    def _sample_tile(self, tile: np.ndarray, x0_w: float, y0_w: float,
                     scale: float, out_h: int, out_w: int,
                     period_w: float) -> np.ndarray:
        """Fast seamless bilinear sampling of a periodic world-space Fourier tile."""
        n = tile.shape[0]
        inv_s = (n / period_w) / scale
        xs = ((np.arange(out_w, dtype=np.float32) * inv_s) + (x0_w * (n / period_w))) % n
        ys = ((np.arange(out_h, dtype=np.float32) * inv_s) + (y0_w * (n / period_w))) % n
        map_x = np.broadcast_to(xs[None, :], (out_h, out_w))
        map_y = np.broadcast_to(ys[:, None], (out_h, out_w))
        return cv2.remap(tile, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_WRAP)

    @staticmethod
    def _to_subpx(pts: np.ndarray, x0_w: float, y0_w: float, scale: float) -> np.ndarray:
        """Transform world float32 polygon (N, 2) to int32 subpixel viewport coords."""
        out = np.empty_like(pts, dtype=np.float32)
        s = scale * _SHIFT_MULT
        out[:, 0] = (pts[:, 0] - x0_w) * s
        out[:, 1] = (pts[:, 1] - y0_w) * s
        return np.rint(out).astype(np.int32)

    def _visible_cells(self, x0_w: float, y0_w: float, fov_w: float, margin: float = 28.0) -> list[dict]:
        """Return cells whose bounding box overlaps the current viewport."""
        x1_w = x0_w + fov_w + margin
        y1_w = y0_w + fov_w + margin
        xm0 = x0_w - margin
        ym0 = y0_w - margin
        return [
            c for c in self._cells
            if c["bbox"][2] >= xm0 and c["bbox"][0] <= x1_w
            and c["bbox"][3] >= ym0 and c["bbox"][1] <= y1_w
        ]

    @staticmethod
    def _visible_edges(edges: list[tuple[np.ndarray, tuple[float, float, float, float]]],
                       x0_w: float, y0_w: float, fov_w: float, margin: float = 28.0) -> list[np.ndarray]:
        """Return shared wall polylines intersecting the current viewport using cached bboxes."""
        x1_w = x0_w + fov_w + margin
        y1_w = y0_w + fov_w + margin
        xm0 = x0_w - margin
        ym0 = y0_w - margin
        return [
            e for e, (bx0, by0, bx1, by1) in edges
            if bx1 >= xm0 and bx0 <= x1_w and by1 >= ym0 and by0 <= y1_w
        ]

    def _eval_cell_chloroplasts(
        self, c: dict, t_st: float, plasm: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute live world positions (N, 2), angle bins (N,), and variant ids (N,) for a cell."""
        ring = c["ring_pts"]
        ring_tang = c["ring_tang"]
        ring_norm = c["ring_norm"]
        ring_s = c["ring_s"]
        perim = c["perim_len"]
        if perim < 1e-3:
            return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)

        s_cur = np.mod(c["chl_s0"] + c["chl_speed"] * t_st, perim)
        idx_s = np.clip(np.searchsorted(ring_s, s_cur), 1, len(ring_s) - 1)
        sa = ring_s[idx_s - 1]
        sb = ring_s[idx_s]
        alpha = np.clip((s_cur - sa) / np.maximum(sb - sa, 1e-5), 0.0, 1.0)[:, None]

        pt_b = (1.0 - alpha) * ring[idx_s - 1] + alpha * ring[idx_s]
        n_in = (1.0 - alpha) * ring_norm[idx_s - 1] + alpha * ring_norm[idx_s]
        n_len = np.maximum(np.hypot(n_in[:, 0], n_in[:, 1]), 1e-5)[:, None]
        n_in = n_in / n_len

        t_vec = (1.0 - alpha) * ring_tang[idx_s - 1] + alpha * ring_tang[idx_s]
        ang = np.arctan2(t_vec[:, 1], t_vec[:, 0]) + c["chl_ang_jit"]

        # Turgid position: hugging inner_poly via exact inward normal
        pt_turgid = pt_b + c["chl_inward_px"][:, None] * n_in

        if plasm > 0.005:
            p_loc = float(np.clip(plasm * c["plasm_lag"], 0.0, 1.0))
            cent = np.array([c["cx"], c["cy"]], dtype=np.float32)
            # Protoplast shrinks inward and chloroplasts cluster densely inside it!
            shrink = 1.0 - 0.48 * p_loc
            pt_retract = cent[None, :] + shrink * (pt_turgid - cent[None, :])
            # Additional organic clustering toward central retracted protoplast core
            maj = c["major_vec"]
            mnr = c["minor_vec"]
            cl_a = c["length"] * 0.22 * (1.0 - 0.32 * p_loc)
            cl_b = c["width"] * 0.24 * (1.0 - 0.30 * p_loc)
            ca = np.cos(c["chl_cluster_ang"]) * c["chl_cluster_r"] * cl_a
            sa_c = np.sin(c["chl_cluster_ang"]) * c["chl_cluster_r"] * cl_b
            pt_cluster = cent[None, :] + ca[:, None] * maj[None, :] + sa_c[:, None] * mnr[None, :]
            mix = 0.52 * (p_loc ** 1.25)
            pt_eff = (1.0 - mix) * pt_retract + mix * pt_cluster
            ang = ang + 0.65 * p_loc * c["chl_cluster_ang"]
        else:
            pt_eff = pt_turgid

        ang_bin = (np.rint(np.mod(ang, math.pi) * (_N_CHLORO_ANG / math.pi)).astype(np.int32)) % _N_CHLORO_ANG
        return pt_eff.astype(np.float32), ang_bin, c["chl_variant"]

    # ──────────────────────────────────────────────────────────────────
    # Viewport-Native Channel Renderers (Photorealistic & Fast)
    # ──────────────────────────────────────────────────────────────────

    def _get_bf_static_base(self, x0_w: float, y0_w: float, fov_w: float, scale: float):
        """Cached static BF tissue base (vacuoles, translucent double walls, Layer 2)."""
        h, w = self.viewport_height, self.viewport_width
        skey = (round(x0_w, 3), round(y0_w, 3), round(fov_w, 3), w, h, self.staining)
        cached = self._bf_static_cache
        if cached is not None and cached[0] == skey:
            return cached[1]

        s_eff = float(scale ** 0.55)
        tex_fine = self._sample_tile(self._tile_fine, x0_w, y0_w, scale, h, w, period_w=120.0)
        tex_med = self._sample_tile(self._tile_med, x0_w, y0_w, scale, h, w, period_w=200.0)
        tex_coarse = self._sample_tile(self._tile_coarse, x0_w, y0_w, scale, h, w, period_w=320.0)

        vis_cells = self._visible_cells(x0_w, y0_w, fov_w)
        vis_edges = self._visible_edges(self._shared_edges, x0_w, y0_w, fov_w)

        # ── 1. Underlying out-of-focus Elodea Layer-2 sheet (subtle optical depth) ──
        l2_wall_u8 = np.zeros((h, w), dtype=np.uint8)
        l2_edges = self._visible_edges(self._layer2_edges, x0_w, y0_w, fov_w, margin=45.0)
        if l2_edges:
            l2_polys = [self._to_subpx(e, x0_w, y0_w, scale) for e in l2_edges]
            cv2.polylines(l2_wall_u8, l2_polys, False, 195,
                          max(1, int(round(2.0 * scale))), cv2.LINE_AA, shift=_SHIFT)
        l2_wall = fast_blur(l2_wall_u8.astype(np.float32) * (1.0 / 255.0), 6.2 * s_eff)

        l2_chl_u8 = np.zeros((h, w), dtype=np.uint8)
        for lx2, ly2, r1, r2, a2 in self._layer2_chloroplasts:
            if x0_w - 22 <= lx2 <= x0_w + fov_w + 22 and y0_w - 22 <= ly2 <= y0_w + fov_w + 22:
                px = int(round((lx2 - x0_w) * scale * _SHIFT_MULT))
                py = int(round((ly2 - y0_w) * scale * _SHIFT_MULT))
                ax1 = max(2, int(round(r1 * scale * _SHIFT_MULT)))
                ax2 = max(2, int(round(r2 * scale * _SHIFT_MULT)))
                cv2.ellipse(l2_chl_u8, (px, py), (ax1, ax2), a2, 0, 360,
                            185, -1, cv2.LINE_AA, shift=_SHIFT)
        l2_chl = fast_blur(l2_chl_u8.astype(np.float32) * (1.0 / 255.0), 4.6 * s_eff)

        # ── 2. Space-filling Layer-1 cell interiors & glassy double-contoured cellulose walls ──
        interior_u8 = np.zeros((h, w), dtype=np.uint8)
        vac_tint_u8 = np.full((h, w), 128, dtype=np.uint8)
        inner_subpx_list = []

        cell_bins: dict[int, list[np.ndarray]] = {}
        for c in vis_cells:
            sp = self._to_subpx(c["inner_poly"], x0_w, y0_w, scale)
            inner_subpx_list.append(sp)
            b = int(np.clip(round(128.0 + c["vac_tint_jitter"] * 4.5), 88, 168))
            bq = (b // 8) * 8
            cell_bins.setdefault(bq, []).append(sp)

        if inner_subpx_list:
            cv2.fillPoly(interior_u8, inner_subpx_list, 255, cv2.LINE_AA, shift=_SHIFT)
            for bq, group in cell_bins.items():
                cv2.fillPoly(vac_tint_u8, group, bq, cv2.LINE_AA, shift=_SHIFT)

        interior_f = interior_u8.astype(np.float32) * (1.0 / 255.0)
        wall_band = 1.0 - interior_f

        dist_in = cv2.distanceTransform((interior_u8 > 127).astype(np.uint8), cv2.DIST_L2, 3)

        # Crisp shared polygonal middle lamella centerline (glassy bright core)
        center_u8 = np.zeros((h, w), dtype=np.uint8)
        if vis_edges:
            edge_polys = [self._to_subpx(e, x0_w, y0_w, scale) for e in vis_edges]
            c_thick = max(1, int(round(0.18 * self.wall_thickness * scale)))
            cv2.polylines(center_u8, edge_polys, False, 255, c_thick, cv2.LINE_AA, shift=_SHIFT)
        center_f = fast_blur(center_u8.astype(np.float32) * (1.0 / 255.0), 0.52 * s_eff)

        # Inner wall contour line (dark refractive cellulose/tonoplast optical border)
        wall_smooth = fast_blur(wall_band, 0.52 * s_eff)
        wall_wide = fast_blur(wall_band, 2.0 * s_eff)
        gx = cv2.Sobel(wall_smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(wall_smooth, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = np.clip(np.hypot(gx, gy) * 0.56, 0.0, 1.0)
        # Directional upper-left illumination bevel across glassy cellulose ridges
        bevel = np.clip((gx * 0.64 + gy * 0.77) * 0.34, -0.26, 0.28)

        # Also dark fine border hugging the bright middle lamella itself (double contour!)
        cgx = cv2.Sobel(center_f, cv2.CV_32F, 1, 0, ksize=3)
        cgy = cv2.Sobel(center_f, cv2.CV_32F, 0, 1, ksize=3)
        lamella_rim = np.clip(np.hypot(cgx, cgy) * 0.62, 0.0, 1.0) * (1.0 - 0.65 * center_f)
        lamella_bevel = np.clip((cgx * 0.64 + cgy * 0.77) * 0.28, -0.22, 0.24)

        # Subtle inner Becke bright halo just inside each cell's inner wall
        inner_becke = np.exp(-((dist_in - 1.5 * s_eff) / max(0.85, 0.90 * s_eff)) ** 2) * interior_f
        # Subtle cortical cytoplasm tint near cell perimeter
        cyto_rim = np.exp(-dist_in / max(4.5, 9.5 * scale)) * interior_f

        # ── 3. Compose authentic living Elodea brightfield BGR base ──
        if self.staining == "iodine":
            vac_bgr = np.array([186.0, 206.0, 212.0], dtype=np.float32)
            wall_body_bgr = np.array([154.0, 182.0, 188.0], dtype=np.float32)
            dark_edge_bgr = np.array([92.0, 114.0, 118.0], dtype=np.float32)
            lamella_bgr = np.array([224.0, 240.0, 244.0], dtype=np.float32)
        elif self.staining == "toluidine":
            vac_bgr = np.array([210.0, 202.0, 204.0], dtype=np.float32)
            wall_body_bgr = np.array([196.0, 168.0, 174.0], dtype=np.float32)
            dark_edge_bgr = np.array([142.0, 102.0, 114.0], dtype=np.float32)
            lamella_bgr = np.array([234.0, 224.0, 228.0], dtype=np.float32)
        else:
            # Living green Elodea leaf tissue matching ref_plant_cell:
            # warm translucent pale ivory-sage vacuoles, glassy pale olive-cream walls
            vac_bgr = np.array([183.0, 200.0, 202.0], dtype=np.float32)
            wall_body_bgr = np.array([164.0, 186.0, 184.0], dtype=np.float32)
            dark_edge_bgr = np.array([104.0, 128.0, 118.0], dtype=np.float32)
            lamella_bgr = np.array([224.0, 240.0, 242.0], dtype=np.float32)

        vac_jitter = (vac_tint_u8.astype(np.float32) - 128.0) * (1.0 / 4.5)
        bg_mod = (vac_jitter + 2.4 * tex_coarse + 1.0 * tex_fine) * interior_f

        base_bgr = np.empty((h, w, 3), dtype=np.float32)
        for ch in range(3):
            base_bgr[:, :, ch] = vac_bgr[ch] + bg_mod

        # Blend subtle out-of-focus Layer-2 walls & soft green deeper chloroplasts
        l2_wall_col = np.array([150.0, 166.0, 160.0], dtype=np.float32)
        l2_chl_col = np.array([68.0, 152.0, 120.0], dtype=np.float32)
        w_l2 = np.clip(0.16 * l2_wall, 0.0, 0.22)[:, :, None]
        base_bgr = base_bgr * (1.0 - w_l2) + l2_wall_col[None, None, :] * w_l2
        c_l2 = np.clip(0.22 * l2_chl * interior_f, 0.0, 0.28)[:, :, None]
        base_bgr = base_bgr * (1.0 - c_l2) + l2_chl_col[None, None, :] * c_l2

        # Subtle pale cortical cytoplasm wash around inner cell periphery
        cyto_tint = np.array([168.0, 188.0, 182.0], dtype=np.float32)
        w_cyto = np.clip(0.18 * cyto_rim * (1.0 + 0.16 * tex_med), 0.0, 0.25)[:, :, None]
        base_bgr = base_bgr * (1.0 - w_cyto) + cyto_tint[None, None, :] * w_cyto

        # Layer-1 translucent cellulose primary wall body
        wall_tex = (1.0 + 0.06 * tex_med + 0.03 * tex_fine)[:, :, None]
        w_body = np.clip(wall_smooth * 0.88, 0.0, 0.92)[:, :, None]
        base_bgr = base_bgr * (1.0 - w_body) + (wall_body_bgr[None, None, :] * wall_tex) * w_body

        # Translucent glassy double-contoured refractive wall borders (delicate, NOT heavy ink!)
        w_dark = np.clip(0.46 * edge_mag + 0.38 * lamella_rim, 0.0, 0.68)[:, :, None]
        base_bgr = base_bgr * (1.0 - w_dark) + dark_edge_bgr[None, None, :] * w_dark

        # Crisp luminous glassy middle lamella highlight down the center of every shared wall
        w_lam = np.clip(0.86 * center_f * (0.94 + 0.10 * tex_med), 0.0, 0.92)[:, :, None]
        base_bgr = base_bgr * (1.0 - w_lam) + lamella_bgr[None, None, :] * w_lam

        # Directional refractive bevel + subtle inner Becke highlight
        bevel_gain = (
            1.0
            + 0.16 * bevel * (0.85 + 0.35 * wall_wide)
            + 0.14 * lamella_bevel
            + 0.055 * inner_becke
        )
        base_bgr *= bevel_gain[:, :, None]

        # Subtle translucent peripheral nuclei in brightfield (faint refractive dome)
        nuc_mask_turgid = self._render_bf_nuclei_mask(vis_cells, x0_w, y0_w, scale, h, w, s_eff, 0.0, interior_f)

        # Gentle Köhler illumination vignette (bright luminous center, soft edges)
        vig = vignette_map((h, w), strength=0.10, center=(-0.04, -0.03), clip=(0.76, 1.04))

        # Precompute turgid delicate cytoplasmic strands
        strand_u8 = np.zeros((h, w), dtype=np.uint8)
        for c in vis_cells:
            for curve in c["strands"]:
                sp = self._to_subpx(curve, x0_w, y0_w, scale)
                cv2.polylines(strand_u8, [sp], False, 255, 1, cv2.LINE_AA, shift=_SHIFT)
        strand_f = fast_blur(strand_u8.astype(np.float32) * (1.0 / 255.0), 0.55 * s_eff) * interior_f

        payload = (
            vis_cells, interior_f, base_bgr.astype(np.float32),
            strand_f, vig, nuc_mask_turgid, wall_smooth, center_f,
        )
        self._bf_static_cache = (skey, payload)
        return payload

    def _render_bf_nuclei_mask(
        self, vis_cells, x0_w: float, y0_w: float, scale: float,
        h: int, w: int, s_eff: float, plasm: float, interior_f: np.ndarray,
    ) -> np.ndarray:
        """Render subtle translucent oval peripheral nucleus dome for brightfield."""
        nuc_u8 = np.zeros((h, w), dtype=np.uint8)
        rim_u8 = np.zeros((h, w), dtype=np.uint8)
        rim_w = max(1, int(round(0.75 * s_eff)))
        for c in vis_cells:
            nx, ny = c["nuc_x"], c["nuc_y"]
            if plasm > 0.01:
                p_loc = float(np.clip(plasm * c["plasm_lag"], 0.0, 1.0))
                nuc_shrink = 1.0 - 0.48 * p_loc
                nx = c["cx"] + (nx - c["cx"]) * nuc_shrink
                ny = c["cy"] + (ny - c["cy"]) * nuc_shrink
            px = int(round((nx - x0_w) * scale * _SHIFT_MULT))
            py = int(round((ny - y0_w) * scale * _SHIFT_MULT))
            ax1 = max(2, int(round(c["nuc_r"] * scale * _SHIFT_MULT)))
            ax2 = max(2, int(round(c["nuc_r2"] * scale * _SHIFT_MULT)))
            ang = c["nuc_angle"]
            cv2.ellipse(nuc_u8, (px, py), (ax1, ax2), ang, 0, 360, 190, -1, cv2.LINE_AA, shift=_SHIFT)
            cv2.ellipse(rim_u8, (px, py), (ax1, ax2), ang, 0, 360, 255, rim_w, cv2.LINE_AA, shift=_SHIFT)
        dome = fast_blur(nuc_u8.astype(np.float32) * (1.0 / 255.0), 0.9 * s_eff)
        rim = fast_blur(rim_u8.astype(np.float32) * (1.0 / 255.0), 0.55 * s_eff)
        return (0.45 * dome + 0.55 * rim) * interior_f

    def _stamp_chloroplasts_bf(
        self,
        bgr: np.ndarray,
        vis_cells: list[dict],
        x0_w: float,
        y0_w: float,
        fov_w: float,
        scale: float,
        plasm: float,
    ) -> None:
        """Composite photorealistic textured green discoid chloroplasts directly onto ``bgr``."""
        if not vis_cells:
            return
        h, w = bgr.shape[:2]
        bank, hs = _build_chloroplast_bank(scale, self.staining)
        s = 2 * hs + 1
        t_st = float(self._stream_time)
        pad_w = (hs + 2) / max(scale, 0.25)

        # Draw defocused/deeper variants first, then crisp focal-plane chloroplasts on top
        draw_back = []
        draw_front = []
        for c in vis_cells:
            pts, ang_bins, var_ids = self._eval_cell_chloroplasts(c, t_st, plasm)
            if len(pts) == 0:
                continue
            vis_m = (
                (pts[:, 0] >= x0_w - pad_w) & (pts[:, 0] <= x0_w + fov_w + pad_w)
                & (pts[:, 1] >= y0_w - pad_w) & (pts[:, 1] <= y0_w + fov_w + pad_w)
            )
            if not np.any(vis_m):
                continue
            px_a = np.rint((pts[vis_m, 0] - x0_w) * scale).astype(np.int32)
            py_a = np.rint((pts[vis_m, 1] - y0_w) * scale).astype(np.int32)
            ab_a = ang_bins[vis_m]
            vi_a = var_ids[vis_m]
            for px, py, ab, vi in zip(px_a.tolist(), py_a.tolist(), ab_a.tolist(), vi_a.tolist()):
                if vi >= 15:
                    draw_back.append((px, py, ab, vi))
                else:
                    draw_front.append((px, py, ab, vi))

        for queue in (draw_back, draw_front):
            for px, py, ab, vi in queue:
                x0 = px - hs
                y0 = py - hs
                x1 = x0 + s
                y1 = y0 + s
                if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
                    continue
                sx0 = -x0 if x0 < 0 else 0
                sy0 = -y0 if y0 < 0 else 0
                sx1 = s - (x1 - w) if x1 > w else s
                sy1 = s - (y1 - h) if y1 > h else s
                dx0 = 0 if x0 < 0 else x0
                dy0 = 0 if y0 < 0 else y0
                dx1 = w if x1 > w else x1
                dy1 = h if y1 > h else y1

                premult, inv_a, _, _ = bank[vi][ab]
                dst = bgr[dy0:dy1, dx0:dx1]
                dst *= inv_a[sy0:sy1, sx0:sx1, None]
                dst += premult[sy0:sy1, sx0:sx1]

    def _render_bf_viewport(self, x0_w: float, y0_w: float,
                            fov_w: float, scale: float) -> np.ndarray:
        """Render living green Elodea brightfield tissue in BGR uint8."""
        h, w = self.viewport_height, self.viewport_width
        s_eff = float(scale ** 0.55)
        plasm = self._plasmolysis_level

        (
            vis_cells, interior_f, base_bgr,
            strand_f, vig, nuc_mask_turgid, _wall_smooth, _center_f,
        ) = self._get_bf_static_base(x0_w, y0_w, fov_w, scale)

        bgr = base_bgr.copy()

        # Subtle translucent peripheral nucleus & delicate cytoplasmic strands
        if plasm > 0.01 and vis_cells:
            proto_u8 = np.zeros((h, w), dtype=np.uint8)
            proto_rim_u8 = np.zeros((h, w), dtype=np.uint8)
            hech_u8 = np.zeros((h, w), dtype=np.uint8)
            rim_thick = max(1, int(round(1.15 * s_eff)))

            for c in vis_cells:
                p_loc = float(np.clip(plasm * c["plasm_lag"], 0.0, 1.0))
                shrink = 1.0 - 0.44 * p_loc
                cent = np.array([c["cx"], c["cy"]], dtype=np.float32)
                inner_p = c["inner_poly"]
                n_v = len(inner_p)
                pin = np.zeros(n_v, dtype=np.float32)
                n_h = max(4, int(round((0.35 + 0.65 * p_loc) * len(c["hechtian_targets"]))))
                pin_amp = 0.13 * p_loc * (1.0 - 0.60 * p_loc)
                for _tw, _fr, hi in c["hechtian_targets"][:n_h]:
                    if 0 <= hi < n_v:
                        pin[hi] = max(pin[hi], pin_amp)
                        pin[(hi - 1) % n_v] = max(pin[(hi - 1) % n_v], pin_amp * 0.55)
                        pin[(hi + 1) % n_v] = max(pin[(hi + 1) % n_v], pin_amp * 0.55)
                v_scale = shrink + pin
                p_shrunk = cent[None, :] + v_scale[:, None] * (inner_p - cent[None, :])
                # Round plasmolyzed protoplast smoothly into an ovoid convex/concave membrane sac
                p_smooth = _chaikin_closed(p_shrunk, iterations=3, ratio=0.25)
                # Blend subtly toward smooth rounded ellipse at high plasmolysis for authentic convex rounding
                if p_loc > 0.25:
                    rel_p = p_smooth - cent[None, :]
                    maj_v = c["major_vec"]
                    mnr_v = c["minor_vec"]
                    u_p = rel_p @ maj_v
                    v_p = rel_p @ mnr_v
                    a_el = max(8.0, float(np.percentile(np.abs(u_p), 92)))
                    b_el = max(6.0, float(np.percentile(np.abs(v_p), 92)))
                    ang_p = np.arctan2(v_p / b_el, u_p / a_el)
                    el_pts = cent[None, :] + (a_el * np.cos(ang_p))[:, None] * maj_v[None, :] + (b_el * np.sin(ang_p))[:, None] * mnr_v[None, :]
                    r_mix = min(0.55, (p_loc - 0.25) * 0.72)
                    p_smooth = ((1.0 - r_mix) * p_smooth + r_mix * el_pts).astype(np.float32)
                p_sp = self._to_subpx(p_smooth, x0_w, y0_w, scale)
                cv2.fillPoly(proto_u8, [p_sp], 255, cv2.LINE_AA, shift=_SHIFT)
                cv2.polylines(proto_rim_u8, [p_sp], True, 255, rim_thick, cv2.LINE_AA, shift=_SHIFT)

                # Fine delicate curving Hechtian strands tethering retracted plasma membrane to rigid wall
                ts_h = np.linspace(0.0, 1.0, 6, dtype=np.float32)[:, None]
                for target_w, frac, hi in c["hechtian_targets"][:n_h]:
                    loc_s = shrink + (pin[hi] if 0 <= hi < n_v else 0.0)
                    p0_w = cent + loc_s * (target_w - cent)
                    p1_w = p0_w + frac * (target_w - p0_w)
                    dv_h = p1_w - p0_w
                    dl_h = float(np.hypot(dv_h[0], dv_h[1]))
                    if dl_h > 3.0:
                        perp_h = np.array([-dv_h[1] / dl_h, dv_h[0] / dl_h], dtype=np.float32)
                        bend_h = ((hi % 5) - 2.0) * 0.05 * dl_h
                        ctrl_h = 0.5 * (p0_w + p1_w) + perp_h * bend_h
                        curve_h = ((1.0 - ts_h) ** 2) * p0_w + 2.0 * (1.0 - ts_h) * ts_h * ctrl_h + (ts_h ** 2) * p1_w
                        ch_sp = self._to_subpx(curve_h, x0_w, y0_w, scale)
                        cv2.polylines(hech_u8, [ch_sp], False, 220, 1, cv2.LINE_AA, shift=_SHIFT)

            proto_f = fast_blur(proto_u8.astype(np.float32) * (1.0 / 255.0), 0.70 * s_eff) * interior_f
            periplasm_f = np.clip(interior_f - proto_f, 0.0, 1.0)
            rim_f = fast_blur(proto_rim_u8.astype(np.float32) * (1.0 / 255.0), 0.65 * s_eff) * interior_f
            hech_f = fast_blur(hech_u8.astype(np.float32) * (1.0 / 255.0), 0.35 * s_eff) * periplasm_f

            pgx = cv2.Sobel(proto_f, cv2.CV_32F, 1, 0, ksize=3)
            pgy = cv2.Sobel(proto_f, cv2.CV_32F, 0, 1, ksize=3)
            proto_bevel = np.clip((pgx * 0.64 + pgy * 0.77) * 0.22, -0.14, 0.16) * interior_f

            # Clear bright hypertonic medium in periplasm; concentrated greenish-olive protoplast + crisp Becke rim
            bgr += (11.0 * periplasm_f)[:, :, None]
            proto_col = np.array([154.0, 180.0, 168.0], dtype=np.float32)
            w_pr = (0.28 * proto_f)[:, :, None]
            bgr = bgr * (1.0 - w_pr) + proto_col[None, None, :] * w_pr
            rim_col = np.array([98.0, 124.0, 108.0], dtype=np.float32)
            w_rm = np.clip(0.50 * rim_f, 0.0, 0.60)[:, :, None]
            bgr = bgr * (1.0 - w_rm) + rim_col[None, None, :] * w_rm
            # Delicate gossamer Hechtian membrane tethers
            hech_col = np.array([124.0, 144.0, 134.0], dtype=np.float32)
            w_hc = np.clip(0.46 * hech_f, 0.0, 0.54)[:, :, None]
            bgr = bgr * (1.0 - w_hc) + hech_col[None, None, :] * w_hc
            bgr *= (1.0 + proto_bevel)[:, :, None]

            nuc_m = self._render_bf_nuclei_mask(vis_cells, x0_w, y0_w, scale, h, w, s_eff, plasm, interior_f)
        else:
            # Delicate barely-there cytoplasmic strands & translucent nucleus
            bgr -= (7.5 * strand_f)[:, :, None]
            nuc_m = nuc_mask_turgid

        # Translucent peripheral nucleus subtle contrast
        nuc_col = np.array([156.0, 174.0, 168.0], dtype=np.float32)
        w_nuc = np.clip(0.24 * nuc_m, 0.0, 0.30)[:, :, None]
        bgr = bgr * (1.0 - w_nuc) + nuc_col[None, None, :] * w_nuc

        # Tiny clear refractile cytoplasmic vesicles streaming near vacuole edges
        if vis_cells:
            ves_u8 = np.zeros((h, w), dtype=np.uint8)
            t_st = float(self._stream_time)
            for c in vis_cells:
                ring = c["ring_pts"]
                ring_norm = c["ring_norm"]
                ring_s = c["ring_s"]
                perim = c["perim_len"]
                if perim < 1e-3:
                    continue
                sv = np.mod(c["ves_s0"] + c["ves_speed"] * t_st, perim)
                iv = np.clip(np.searchsorted(ring_s, sv), 1, len(ring_s) - 1)
                av = np.clip((sv - ring_s[iv - 1]) / np.maximum(ring_s[iv] - ring_s[iv - 1], 1e-5), 0.0, 1.0)[:, None]
                ptv = (1.0 - av) * ring[iv - 1] + av * ring[iv]
                nv = (1.0 - av) * ring_norm[iv - 1] + av * ring_norm[iv]
                nv /= np.maximum(np.hypot(nv[:, 0], nv[:, 1]), 1e-5)[:, None]
                ptv = ptv + c["ves_in_px"][:, None] * nv
                if plasm > 0.01:
                    p_loc = float(np.clip(plasm * c["plasm_lag"], 0.0, 1.0))
                    cent = np.array([c["cx"], c["cy"]], dtype=np.float32)
                    ptv = cent[None, :] + (1.0 - 0.48 * p_loc) * (ptv - cent[None, :])
                for vx, vy, vr in zip(ptv[:, 0].tolist(), ptv[:, 1].tolist(), c["ves_rad"].tolist()):
                    if x0_w - 6 <= vx <= x0_w + fov_w + 6 and y0_w - 6 <= vy <= y0_w + fov_w + 6:
                        px = int(round((vx - x0_w) * scale * _SHIFT_MULT))
                        py = int(round((vy - y0_w) * scale * _SHIFT_MULT))
                        rr = max(1, int(round(vr * scale * _SHIFT_MULT)))
                        cv2.circle(ves_u8, (px, py), rr, 255, -1, cv2.LINE_AA, shift=_SHIFT)
            if np.any(ves_u8):
                vf = fast_blur(ves_u8.astype(np.float32) * (1.0 / 255.0), 0.42 * s_eff) * interior_f
                vgx = cv2.Sobel(vf, cv2.CV_32F, 1, 0, ksize=3)
                vgy = cv2.Sobel(vf, cv2.CV_32F, 0, 1, ksize=3)
                v_bev = np.clip((vgx * 0.64 + vgy * 0.77) * 11.0, -9.0, 10.0)
                bgr += (v_bev - 5.5 * vf)[:, :, None]

        # Composite dozens of rich textured green discoid chloroplasts directly onto bgr
        self._stamp_chloroplasts_bf(bgr, vis_cells, x0_w, y0_w, fov_w, scale, plasm)
        # Re-composite the rigid cellulose cell wall rim cleanly over any overlapping chloroplast edge
        wall_m = (1.0 - interior_f) * 0.85
        bgr *= (1.0 - wall_m)[:, :, None]
        bgr += base_bgr * wall_m[:, :, None]

        # Gentle Köhler vignetting
        bgr *= vig[:, :, None]
        return np.clip(bgr, 0.0, 255.0).astype(np.uint8)

    def _render_nuc_viewport(self, x0_w: float, y0_w: float,
                             fov_w: float, scale: float) -> np.ndarray:
        """Render DAPI nuclear epifluorescence (grayscale uint8 stacked to BGR)."""
        h, w = self.viewport_height, self.viewport_width
        s_eff = float(scale ** 0.50)
        plasm = self._plasmolysis_level

        tex_fine = self._sample_tile(self._tile_fine, x0_w, y0_w, scale, h, w, period_w=105.0)
        tex_med = self._sample_tile(self._tile_med, x0_w, y0_w, scale, h, w, period_w=180.0)
        vis_cells = self._visible_cells(x0_w, y0_w, fov_w)

        l2_u8 = np.zeros((h, w), dtype=np.uint8)
        for nx2, ny2, nr2, nr2b, ang2 in self._layer2_nuclei:
            if x0_w - 30 <= nx2 <= x0_w + fov_w + 30 and y0_w - 30 <= ny2 <= y0_w + fov_w + 30:
                px = int(round((nx2 - x0_w) * scale * _SHIFT_MULT))
                py = int(round((ny2 - y0_w) * scale * _SHIFT_MULT))
                ax1 = max(2, int(round(nr2 * scale * _SHIFT_MULT)))
                ax2 = max(2, int(round(nr2b * scale * _SHIFT_MULT)))
                cv2.ellipse(l2_u8, (px, py), (ax1, ax2), ang2, 0, 360,
                            185, -1, cv2.LINE_AA, shift=_SHIFT)
        l2_sig = fast_blur(l2_u8.astype(np.float32) * (1.0 / 255.0), 6.2 * s_eff) * 28.0

        dome_u8 = np.zeros((h, w), dtype=np.uint8)
        lamina_u8 = np.zeros((h, w), dtype=np.uint8)
        void_u8 = np.zeros((h, w), dtype=np.uint8)
        lam_thick = max(1, int(round(0.75 * s_eff)))

        for c in vis_cells:
            nx, ny = c["nuc_x"], c["nuc_y"]
            if plasm > 0.01:
                p_loc = float(np.clip(plasm * c["plasm_lag"], 0.0, 1.0))
                nuc_shrink = 1.0 - 0.48 * p_loc
                nx = c["cx"] + (nx - c["cx"]) * nuc_shrink
                ny = c["cy"] + (ny - c["cy"]) * nuc_shrink
            px = int(round((nx - x0_w) * scale * _SHIFT_MULT))
            py = int(round((ny - y0_w) * scale * _SHIFT_MULT))
            ax1 = max(2, int(round(c["nuc_r"] * scale * _SHIFT_MULT)))
            ax2 = max(2, int(round(c["nuc_r2"] * scale * _SHIFT_MULT)))
            ang = c["nuc_angle"]

            lv_hi = int(np.clip(round(196.0 * c["dapi_expr"]), 128, 248))
            lv_mid = int(round(lv_hi * 0.86))
            lv_out = int(round(lv_hi * 0.66))

            cv2.ellipse(dome_u8, (px, py), (ax1, ax2), ang, 0, 360,
                        lv_out, -1, cv2.LINE_AA, shift=_SHIFT)
            cv2.ellipse(dome_u8, (px, py), (int(ax1 * 0.82), int(ax2 * 0.82)),
                        ang, 0, 360, lv_mid, -1, cv2.LINE_AA, shift=_SHIFT)
            cv2.ellipse(dome_u8, (px, py), (int(ax1 * 0.58), int(ax2 * 0.58)),
                        ang, 0, 360, lv_hi, -1, cv2.LINE_AA, shift=_SHIFT)

            cv2.ellipse(lamina_u8, (px, py), (int(ax1 * 0.92), int(ax2 * 0.92)),
                        ang, 0, 360, int(lv_hi * 0.32), lam_thick, cv2.LINE_AA, shift=_SHIFT)

            rad_a = np.radians(ang)
            ca, sa = float(np.cos(rad_a)), float(np.sin(rad_a))
            for n_ang, n_dist, n_rad in c["nucleoli"]:
                dx_loc = np.cos(n_ang) * n_dist * c["nuc_r"]
                dy_loc = np.sin(n_ang) * n_dist * c["nuc_r2"]
                lx = nx + dx_loc * ca - dy_loc * sa
                ly = ny + dx_loc * sa + dy_loc * ca
                lpx = int(round((lx - x0_w) * scale * _SHIFT_MULT))
                lpy = int(round((ly - y0_w) * scale * _SHIFT_MULT))
                lr = max(1, int(round(n_rad * 1.12 * c["nuc_r2"] * scale * _SHIFT_MULT)))
                cv2.circle(void_u8, (lpx, lpy), lr, 255, -1, cv2.LINE_AA, shift=_SHIFT)

        dome_f = fast_blur(dome_u8.astype(np.float32), 0.90 * s_eff)
        lamina_f = fast_blur(lamina_u8.astype(np.float32), 0.65 * s_eff)
        void_f = fast_blur(void_u8.astype(np.float32) * (1.0 / 255.0), 0.55 * s_eff)

        chromatin = np.clip(0.92 + 0.16 * tex_fine + 0.11 * tex_med + 0.10 * np.clip(tex_fine - 0.8, 0.0, 2.0), 0.65, 1.35)
        sig = (dome_f + 0.22 * lamina_f) * chromatin * (1.0 - 0.62 * void_f) + l2_sig

        s_glow = float(scale ** 0.35)
        sig = sig + 0.18 * fast_blur(sig, 8.5 * s_glow)
        sig *= vignette_map((h, w), strength=0.10, center=(0.05, -0.04), clip=(0.55, 1.06))

        gray = np.clip(sig, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _render_mem_viewport(self, x0_w: float, y0_w: float,
                             fov_w: float, scale: float) -> np.ndarray:
        """Render Calcofluor-White cellulosic cell wall epifluorescence."""
        h, w = self.viewport_height, self.viewport_width
        s_eff = float(scale ** 0.50)

        tex_fine = self._sample_tile(self._tile_fine, x0_w, y0_w, scale, h, w, period_w=120.0)
        tex_med = self._sample_tile(self._tile_med, x0_w, y0_w, scale, h, w, period_w=200.0)
        tex_coarse = self._sample_tile(self._tile_coarse, x0_w, y0_w, scale, h, w, period_w=340.0)

        vis_cells = self._visible_cells(x0_w, y0_w, fov_w)
        vis_edges = self._visible_edges(self._shared_edges, x0_w, y0_w, fov_w)

        l2_u8 = np.zeros((h, w), dtype=np.uint8)
        l2_edges = self._visible_edges(self._layer2_edges, x0_w, y0_w, fov_w, margin=45.0)
        if l2_edges:
            l2_polys = [self._to_subpx(e, x0_w, y0_w, scale) for e in l2_edges]
            cv2.polylines(l2_u8, l2_polys, False, 195,
                          max(1, int(round(1.8 * scale))), cv2.LINE_AA, shift=_SHIFT)
        l2_sig = fast_blur(l2_u8.astype(np.float32) * (1.0 / 255.0), 5.6 * s_eff) * 26.0

        interior_u8 = np.zeros((h, w), dtype=np.uint8)
        if vis_cells:
            inner_polys = [self._to_subpx(c["inner_poly"], x0_w, y0_w, scale) for c in vis_cells]
            cv2.fillPoly(interior_u8, inner_polys, 255, cv2.LINE_AA, shift=_SHIFT)
        wall_band = 1.0 - interior_u8.astype(np.float32) * (1.0 / 255.0)

        core_u8 = np.zeros((h, w), dtype=np.uint8)
        if vis_edges:
            edge_polys = [self._to_subpx(e, x0_w, y0_w, scale) for e in vis_edges]
            core_thick = max(1, int(round(0.24 * self.wall_thickness * scale)))
            cv2.polylines(core_u8, edge_polys, False, 255, core_thick, cv2.LINE_AA, shift=_SHIFT)

        junc_u8 = np.zeros((h, w), dtype=np.uint8)
        j_rad = max(1, int(round(0.32 * self.wall_thickness * scale * _SHIFT_MULT)))
        seen_j: set[tuple[int, int]] = set()
        for c in vis_cells:
            for vx, vy in c["vertices"]:
                if x0_w - 10 <= vx <= x0_w + fov_w + 10 and y0_w - 10 <= vy <= y0_w + fov_w + 10:
                    key = (int(round(vx * 2)), int(round(vy * 2)))
                    if key in seen_j:
                        continue
                    seen_j.add(key)
                    px = int(round((vx - x0_w) * scale * _SHIFT_MULT))
                    py = int(round((vy - y0_w) * scale * _SHIFT_MULT))
                    cv2.circle(junc_u8, (px, py), j_rad, 255, -1, cv2.LINE_AA, shift=_SHIFT)

        wall_band_f = fast_blur(wall_band, 0.90 * s_eff)
        core_f = fast_blur(core_u8.astype(np.float32) * (1.0 / 255.0), 0.72 * s_eff)
        junc_f = fast_blur(junc_u8.astype(np.float32) * (1.0 / 255.0), 1.45 * s_eff)

        wall_tex = np.clip(0.84 + 0.18 * tex_coarse + 0.14 * tex_med + 0.08 * tex_fine, 0.54, 1.30)
        base_haze = 4.0 + 1.5 * tex_coarse
        sig = (
            base_haze
            + (122.0 * core_f + 74.0 * wall_band_f + 42.0 * junc_f) * wall_tex
            + l2_sig * 1.15
        )

        s_glow = float(scale ** 0.35)
        sig = sig + 0.24 * fast_blur(sig, 9.0 * s_glow)
        sig *= vignette_map((h, w), strength=0.10, center=(0.05, 0.05), clip=(0.55, 1.06))

        gray = np.clip(sig, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _render_chlorophyll_viewport(self, x0_w: float, y0_w: float,
                                     fov_w: float, scale: float) -> np.ndarray:
        """Render red chlorophyll autofluorescence emitted by live streaming chloroplasts."""
        h, w = self.viewport_height, self.viewport_width
        s_eff = float(scale ** 0.50)
        plasm = self._plasmolysis_level

        vis_cells = self._visible_cells(x0_w, y0_w, fov_w)
        bank, hs = _build_chloroplast_bank(scale, self.staining)
        s = 2 * hs + 1
        t_st = float(self._stream_time)
        pad_w = (hs + 2) / max(scale, 0.25)

        # Out-of-focus Layer-2 chlorophyll glow
        l2_u8 = np.zeros((h, w), dtype=np.uint8)
        for lx2, ly2, r1, r2, a2 in self._layer2_chloroplasts:
            if x0_w - 22 <= lx2 <= x0_w + fov_w + 22 and y0_w - 22 <= ly2 <= y0_w + fov_w + 22:
                px = int(round((lx2 - x0_w) * scale * _SHIFT_MULT))
                py = int(round((ly2 - y0_w) * scale * _SHIFT_MULT))
                ax1 = max(2, int(round(r1 * scale * _SHIFT_MULT)))
                ax2 = max(2, int(round(r2 * scale * _SHIFT_MULT)))
                cv2.ellipse(l2_u8, (px, py), (ax1, ax2), a2, 0, 360,
                            185, -1, cv2.LINE_AA, shift=_SHIFT)
        l2_sig = fast_blur(l2_u8.astype(np.float32) * (1.0 / 255.0), 5.2 * s_eff) * 32.0

        chl_acc = np.zeros((h, w), dtype=np.float32)
        for c in vis_cells:
            pts, ang_bins, var_ids = self._eval_cell_chloroplasts(c, t_st, plasm)
            if len(pts) == 0:
                continue
            vis_m = (
                (pts[:, 0] >= x0_w - pad_w) & (pts[:, 0] <= x0_w + fov_w + pad_w)
                & (pts[:, 1] >= y0_w - pad_w) & (pts[:, 1] <= y0_w + fov_w + pad_w)
            )
            if not np.any(vis_m):
                continue
            px_a = np.rint((pts[vis_m, 0] - x0_w) * scale).astype(np.int32)
            py_a = np.rint((pts[vis_m, 1] - y0_w) * scale).astype(np.int32)
            ab_a = ang_bins[vis_m]
            vi_a = var_ids[vis_m]
            for px, py, ab, vi in zip(px_a.tolist(), py_a.tolist(), ab_a.tolist(), vi_a.tolist()):
                x0 = px - hs
                y0 = py - hs
                x1 = x0 + s
                y1 = y0 + s
                if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
                    continue
                sx0 = -x0 if x0 < 0 else 0
                sy0 = -y0 if y0 < 0 else 0
                sx1 = s - (x1 - w) if x1 > w else s
                sy1 = s - (y1 - h) if y1 > h else s
                dx0 = 0 if x0 < 0 else x0
                dy0 = 0 if y0 < 0 else y0
                dx1 = w if x1 > w else x1
                dy1 = h if y1 > h else y1

                _, _, fluo_u8, _ = bank[vi][ab]
                dst = chl_acc[dy0:dy1, dx0:dx1]
                # Softly accumulate overlapping chloroplasts (realistic 3D fluorescence addition)
                src = fluo_u8[sy0:sy1, sx0:sx1].astype(np.float32)
                np.maximum(dst, src, out=dst)
                dst += 0.22 * np.minimum(dst, src)

        # Soft tone compression so overlapping clustered chloroplasts glow brightly without ugly flat clipping
        sig = 242.0 * (1.0 - np.exp(-chl_acc * (1.0 / 165.0))) + l2_sig
        s_glow = float(scale ** 0.35)
        sig = sig + 0.20 * fast_blur(sig, 8.0 * s_glow)
        sig *= vignette_map((h, w), strength=0.10, center=(-0.04, 0.04), clip=(0.55, 1.06))

        gray = np.clip(sig, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # ──────────────────────────────────────────────────────────────────
    # Fast Dynamic sCMOS Sensor Noise (~1.5-2.5 ms/frame)
    # ──────────────────────────────────────────────────────────────────

    def _apply_sensor_noise(self, viewport: np.ndarray, exposure: float) -> np.ndarray:
        """Apply fast dynamic sCMOS shot+read noise and hot pixels on every snap."""
        h, w = viewport.shape[:2]
        inv_sqrt_exp = float(1.0 / np.sqrt(max(exposure / 50.0, 0.15)))

        if self.mode == 0:
            g = viewport[:, :, 1] if viewport.ndim == 3 else viewport
            sigma = (1.05 + 0.11 * np.sqrt(g.astype(np.float32))) * inv_sqrt_exp
            noise = np.rint(self._noise_rng.standard_normal((h, w), dtype=np.float32) * sigma).astype(np.int16)
            if viewport.ndim == 3:
                out = viewport.astype(np.int16)
                out += noise[:, :, None]
                return np.clip(out, 0, 255).astype(np.uint8)
            return np.clip(viewport.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Fluorescence (DAPI / Calcofluor-White / Chlorophyll)
        f = viewport[:, :, 0].astype(np.float32) if viewport.ndim == 3 else viewport.astype(np.float32)
        read_std = 1.65 if self.mode == 1 else (1.75 if self.mode == 2 else 1.70)
        photon_k = 0.28
        offset = 4.5 if self.mode != 2 else 5.0

        idx, amp = hot_pixels((h, w), seed=self._seed + 202609 + h)
        f.reshape(-1)[idx] += amp * (exposure / 50.0) * 0.40
        f += offset

        noise = self._noise_rng.standard_normal((h, w), dtype=np.float32)
        f += noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)) * inv_sqrt_exp)

        gray = np.clip(f, 0.0, 255.0).astype(np.uint8)
        if viewport.ndim == 3:
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return gray

    # ──────────────────────────────────────────────────────────────────
    # Modular Rig Optics Hooks (Transmitted Condenser & FPbase Spectral)
    # ──────────────────────────────────────────────────────────────────

    def _spectral_state_key(self) -> tuple:
        """Include plasmolysis and chloroplast cyclosis state in spectral channel cache key."""
        return super()._spectral_state_key() + (
            round(self._plasmolysis_level, 4),
            round(self._stream_time, 3),
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field for DAPI (1), Calcofluor (2), or Chlorophyll (3)."""
        img = self._render_for_mode(mode_id)
        if img.ndim == 3:
            return img[:, :, 0].astype(np.float32, copy=False)
        return img.astype(np.float32, copy=False)

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space OpticalPathField with living green Elodea RGB absorption
        (for Brightfield) and physical OPD/scatter of cellulose walls, streaming
        chloroplasts, retracting plasmolyzed protoplasts, Hechtian strands, and nuclei."""
        x0_w, y0_w, fov_w, scale = self._current_fov_window()
        h, w = self.viewport_height, self.viewport_width
        plasm = self._plasmolysis_level
        key = (
            round(x0_w, 3),
            round(y0_w, 3),
            round(fov_w, 3),
            w,
            h,
            round(plasm, 4),
            round(self._stream_time, 3),
            self.staining,
        )
        cached = self._tx_fields_cache
        if cached is not None and cached[0] == key:
            return cached[1]

        # Colorimetric RGB optical absorption from living Elodea viewport (BGR -> RGB)
        # Reference against clear vacuole luminance (~206) so vacuoles stay bright & clear
        bgr = self._render_for_mode(0)
        if self.staining != "unstained":
            vig_legacy = vignette_map((h, w), strength=0.10, center=(-0.04, -0.03), clip=(0.76, 1.04))
            rgb = bgr[..., ::-1].astype(np.float32) / np.maximum(vig_legacy[:, :, None], np.float32(0.55))
            rgb_absorb = rgb_to_beer_lambert_absorb(rgb, 206.0)
        else:
            rgb_absorb = None

        s_eff = float(scale ** 0.55)
        (
            vis_cells, interior_f, _base_bgr,
            strand_f, _vig, nuc_mask_turgid, wall_smooth, center_f,
        ) = self._get_bf_static_base(x0_w, y0_w, fov_w, scale)

        tex_med = self._sample_tile(self._tile_med, x0_w, y0_w, scale, h, w, period_w=200.0)

        opd = (
            np.float32(0.82) * wall_smooth * (np.float32(1.0) + np.float32(0.08) * tex_med)
            + np.float32(0.28) * center_f
        )
        absorb = np.float32(0.08) * wall_smooth
        scatter = np.float32(0.28) * wall_smooth + np.float32(0.20) * center_f

        # Streaming chloroplasts contribute refractive OPD + chlorophyll absorption + rim scatter
        if vis_cells:
            bank, hs = _build_chloroplast_bank(scale, self.staining)
            s = 2 * hs + 1
            t_st = float(self._stream_time)
            pad_w = (hs + 2) / max(scale, 0.25)
            chl_opd = np.zeros((h, w), dtype=np.float32)
            for c in vis_cells:
                pts, ang_bins, var_ids = self._eval_cell_chloroplasts(c, t_st, plasm)
                if len(pts) == 0:
                    continue
                vis_m = (
                    (pts[:, 0] >= x0_w - pad_w) & (pts[:, 0] <= x0_w + fov_w + pad_w)
                    & (pts[:, 1] >= y0_w - pad_w) & (pts[:, 1] <= y0_w + fov_w + pad_w)
                )
                if not np.any(vis_m):
                    continue
                px_a = np.rint((pts[vis_m, 0] - x0_w) * scale).astype(np.int32)
                py_a = np.rint((pts[vis_m, 1] - y0_w) * scale).astype(np.int32)
                ab_a = ang_bins[vis_m]
                vi_a = var_ids[vis_m]
                for px, py, ab, vi in zip(px_a.tolist(), py_a.tolist(), ab_a.tolist(), vi_a.tolist()):
                    x0 = px - hs
                    y0 = py - hs
                    x1 = x0 + s
                    y1 = y0 + s
                    if x1 <= 0 or y1 <= 0 or x0 >= w or y0 >= h:
                        continue
                    sx0 = -x0 if x0 < 0 else 0
                    sy0 = -y0 if y0 < 0 else 0
                    sx1 = s - (x1 - w) if x1 > w else s
                    sy1 = s - (y1 - h) if y1 > h else s
                    dx0 = 0 if x0 < 0 else x0
                    dy0 = 0 if y0 < 0 else y0
                    dx1 = w if x1 > w else x1
                    dy1 = h if y1 > h else y1
                    _, _, _, opd_sp = bank[vi][ab]
                    np.maximum(chl_opd[dy0:dy1, dx0:dx1], opd_sp[sy0:sy1, sx0:sx1], out=chl_opd[dy0:dy1, dx0:dx1])

            opd += np.float32(0.54) * chl_opd
            absorb += np.float32(0.10) * chl_opd
            scatter += np.float32(0.24) * chl_opd

        # Plasmolyzed protoplasts & Hechtian strands
        if plasm > 0.01 and vis_cells:
            shrink = 1.0 - 0.44 * plasm
            proto_u8 = np.zeros((h, w), dtype=np.uint8)
            proto_rim_u8 = np.zeros((h, w), dtype=np.uint8)
            hech_u8 = np.zeros((h, w), dtype=np.uint8)
            rim_thick = max(1, int(round(1.1 * s_eff)))
            for c in vis_cells:
                cent = np.array([c["cx"], c["cy"]], dtype=np.float32)
                p_shrunk = cent + shrink * (c["inner_poly"] - cent)
                p_smooth = _chaikin_closed(p_shrunk, iterations=2, ratio=0.25)
                p_sp = self._to_subpx(p_smooth, x0_w, y0_w, scale)
                cv2.fillPoly(proto_u8, [p_sp], 255, cv2.LINE_AA, shift=_SHIFT)
                cv2.polylines(proto_rim_u8, [p_sp], True, 255, rim_thick, cv2.LINE_AA, shift=_SHIFT)
                n_h = max(4, int(round(plasm * len(c["hechtian_targets"]))))
                for target_w, frac, _hi in c["hechtian_targets"][:n_h]:
                    p0_w = cent + shrink * (target_w - cent)
                    p1_w = p0_w + frac * (target_w - p0_w)
                    q0 = (int(round((p0_w[0] - x0_w) * scale * _SHIFT_MULT)),
                          int(round((p0_w[1] - y0_w) * scale * _SHIFT_MULT)))
                    q1 = (int(round((p1_w[0] - x0_w) * scale * _SHIFT_MULT)),
                          int(round((p1_w[1] - y0_w) * scale * _SHIFT_MULT)))
                    cv2.line(hech_u8, q0, q1, 255, 1, cv2.LINE_AA, shift=_SHIFT)
            proto_f = fast_blur(proto_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.65 * s_eff) * interior_f
            rim_f = fast_blur(proto_rim_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.60 * s_eff) * interior_f
            hech_f = (hech_u8.astype(np.float32) * np.float32(1.0 / 255.0)) * np.clip(interior_f - proto_f, 0.0, 1.0)
            opd += np.float32(0.36) * proto_f + np.float32(0.34) * rim_f + np.float32(0.24) * hech_f
            absorb += np.float32(0.08) * proto_f
            scatter += np.float32(0.58) * rim_f + np.float32(0.45) * hech_f
            nuc_m = self._render_bf_nuclei_mask(vis_cells, x0_w, y0_w, scale, h, w, s_eff, plasm, interior_f)
        else:
            opd += np.float32(0.14) * strand_f
            scatter += np.float32(0.22) * strand_f
            nuc_m = nuc_mask_turgid

        opd += np.float32(0.42) * nuc_m
        absorb += np.float32(0.08) * nuc_m
        scatter += np.float32(0.25) * nuc_m

        field = OpticalPathField(
            opd=np.clip(opd, 0.0, 1.85).astype(np.float32),
            absorb=np.clip(absorb, 0.0, 0.55).astype(np.float32),
            scatter=np.clip(scatter, 0.0, 1.60).astype(np.float32),
            rgb_absorb=rgb_absorb,
            scale=float(scale),
        )
        self._tx_fields_cache = (key, field)
        return field

    # ──────────────────────────────────────────────────────────────────
    # SimBase Template Overrides
    # ──────────────────────────────────────────────────────────────────

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render clean viewport-space BGR frame for the active channel (cached)."""
        if mode in self._extra_channels:
            self._direct_viewport_flag = False
            extra = self._extra_channels[mode].get("image")
            if extra is not None:
                if extra.ndim == 2:
                    return cv2.cvtColor(extra, cv2.COLOR_GRAY2BGR)
                return extra

        x0_w, y0_w, fov_w, scale = self._current_fov_window()
        dynamic_mode = mode in (0, 3)
        cache_key = (
            int(mode),
            round(x0_w, 3),
            round(y0_w, 3),
            round(fov_w, 3),
            self.viewport_width,
            self.viewport_height,
            round(self._plasmolysis_level, 4),
            round(self._stream_time, 3) if dynamic_mode else 0.0,
            self.staining,
        )
        cached = self._viewport_cache.get(cache_key)
        if cached is not None:
            self._direct_viewport_flag = True
            return cached

        if mode == 1:
            img = self._render_nuc_viewport(x0_w, y0_w, fov_w, scale)
        elif mode == 2:
            img = self._render_mem_viewport(x0_w, y0_w, fov_w, scale)
        elif mode == 3:
            img = self._render_chlorophyll_viewport(x0_w, y0_w, fov_w, scale)
        else:
            img = self._render_bf_viewport(x0_w, y0_w, fov_w, scale)

        if len(self._viewport_cache) >= 16:
            self._viewport_cache.pop(next(iter(self._viewport_cache)))
        self._viewport_cache[cache_key] = img
        self._direct_viewport_flag = True
        return img

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Bypass full-world cropping when _render_for_mode already rendered viewport."""
        if (self._direct_viewport_flag
                and full.shape[0] == self.viewport_height
                and full.shape[1] == self.viewport_width):
            return full
        return super()._crop_fov(full)

    def _apply_pipeline(self, viewport: np.ndarray, exposure: float) -> np.ndarray:
        """Run SimBase OpticalPipeline (PSF/AO/STED/bleach) + fast sCMOS sensor noise."""
        viewport = super()._apply_pipeline(viewport, exposure)
        return self._apply_sensor_noise(viewport, exposure)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Preserve BGR so living green Elodea chloroplasts survive the pipeline."""
        if viewport.ndim == 2:
            return np.stack([viewport, viewport, viewport], axis=-1)
        return viewport

    # ──────────────────────────────────────────────────────────────────
    # Perfusion, Plasmolysis Physics, Lifecycle & Ground Truth API
    # ──────────────────────────────────────────────────────────────────

    def _sync_perfusion_device(self) -> float:
        """Read PerfusionPumpDevice state and update osmotic target.

        Returns a recovery speed multiplier (>1.0 during active 'Wash' rinse).
        """
        perf = self.state_devices.get("Perfusion")
        if not isinstance(perf, dict):
            return 1.0
        label = str(perf.get("label") or perf.get("Label") or "Off")
        low = label.lower()

        if low == "fix":
            self._fixed = True
            self._perfusion_prev_label = label
            return 0.0

        # Leaving Fix resumes live state
        if self._perfusion_prev_label is not None and self._perfusion_prev_label.lower() == "fix":
            self._fixed = False

        if low in ("drug", "drug_b"):
            self._plasmolysis_target = 0.90 if low == "drug" else 0.72
            self._perfusion_prev_label = label
            return 1.0
        elif low == "wash":
            self._plasmolysis_target = 0.0
            self._perfusion_prev_label = label
            return 1.55
        elif self._perfusion_prev_label is not None and self._perfusion_prev_label.lower() in ("drug", "drug_b", "wash"):
            # Returning Perfusion from Drug/Wash to Off/Slow/Medium/Fast cleanly deplasmolyzes!
            self._plasmolysis_target = 0.0
            self._perfusion_prev_label = label
            return 1.0

        self._perfusion_prev_label = label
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
        """Advance chloroplast cyclosis and reversible osmotic plasmolysis/deplasmolysis."""
        self._accumulate_z_drift(dt)
        wash_mult = self._sync_perfusion_device()
        if self._fixed:
            return

        # Continuous cortical cyclosis slows smoothly under hypertonic osmotic stress
        self._stream_time += float(dt) * (1.0 - 0.72 * self._plasmolysis_level)
        plasm_changed = False

        if abs(self._plasmolysis_level - self._plasmolysis_target) > 0.001:
            if self._plasmolysis_level < self._plasmolysis_target:
                self._plasmolysis_level = min(
                    self._plasmolysis_target,
                    self._plasmolysis_level + self._plasmolysis_rate * float(dt),
                )
            else:
                self._plasmolysis_level = max(
                    self._plasmolysis_target,
                    self._plasmolysis_level - self._deplasmolysis_rate * wash_mult * float(dt),
                )
            plasm_changed = True

        if plasm_changed:
            self._viewport_cache.clear()
            self._tx_fields_cache = None
        elif abs(float(dt)) > 1e-6:
            # BF (mode 0) and chlorophyll (mode 3) move with cyclosis; keep DAPI/CFW cached!
            self._viewport_cache = {k: v for k, v in self._viewport_cache.items() if k[0] not in (0, 3)}
            self._tx_fields_cache = None

    def update(self, dt: float = 0.016):
        pass

    def reset(self, seed: int | None = None):
        if seed is not None:
            self._seed = int(seed)
            self.rng = np.random.default_rng(self._seed)
            self._noise_rng = np.random.default_rng(self._seed + 5555)
            self._tile_fine = make_periodic_tile(self._TILE_SIZE, sigma_px=1.35, seed=self._seed + 4101)
            self._tile_med = make_periodic_tile(self._TILE_SIZE, sigma_px=3.6, seed=self._seed + 4102)
            self._tile_coarse = make_periodic_tile(self._TILE_SIZE, sigma_px=11.0, seed=self._seed + 4103)
            self._plasmolysis_level = 0.0
            self._plasmolysis_target = 0.0
            self._fixed = False
            self._perfusion_prev_label = None
            self._stream_time = 0.0
            self._generate_cells()

    def get_ground_truth(self) -> dict:
        """Return ground truth for grading."""
        obj = self.current_objectiv
        fov = self._FOV_MAP.get(obj, self.width)

        cx = int(self.camera_offset[0]) + self.viewport_width // 2
        cy = int(self.camera_offset[1]) + self.viewport_height // 2
        half = fov // 2
        x0 = max(0, cx - half)
        y0 = max(0, cy - half)
        x1 = min(self.width, x0 + fov)
        y1 = min(self.height, y0 + fov)

        visible_cells = [
            i for i, cell in enumerate(self._cells)
            if x0 <= cell["cx"] <= x1 and y0 <= cell["cy"] <= y1
        ]

        lengths = [self._cells[i]["length"] for i in visible_cells]
        widths = [self._cells[i]["width"] for i in visible_cells]
        total_chl = sum(self._cells[i]["n_chloroplasts"] for i in visible_cells)

        return {
            "n_cells_total": self.n_cells,
            "n_cells_visible": len(visible_cells),
            "n_chloroplasts_visible": int(total_chl),
            "mean_cell_length": float(np.mean(lengths)) if lengths else 0.0,
            "mean_cell_width": float(np.mean(widths)) if widths else 0.0,
            "wall_thickness": self.wall_thickness,
            "staining": self.staining,
            "tissue_angle": self._tissue_angle,
            "plasmolysis_level": round(self._plasmolysis_level, 3),
            "stream_time": round(self._stream_time, 3),
            "cell_positions": [
                {
                    "x": self._cells[i]["cx"],
                    "y": self._cells[i]["cy"],
                    "nuc_x": self._cells[i]["nuc_x"],
                    "nuc_y": self._cells[i]["nuc_y"],
                    "length": self._cells[i]["length"],
                    "width": self._cells[i]["width"],
                    "n_chloroplasts": self._cells[i]["n_chloroplasts"],
                }
                for i in visible_cells
            ],
        }

    def add_channel(self, channel_id, name, filter_label, led_label, image=None):
        self._extra_channels[channel_id] = {
            "name": name,
            "filter": filter_label,
            "led": led_label,
            "image": image,
        }
