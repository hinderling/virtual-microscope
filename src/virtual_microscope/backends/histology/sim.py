"""
HistologySim — Photorealistic H&E stained histopathology simulation.

Uses a physically grounded Beer-Lambert optical density (OD) model with
Ruifrok & Johnston / WSI-calibrated Hematoxylin & Eosin stain vectors:

    I_rgb(x, y) = I_0 * exp(-(OD_H(x, y) * VEC_H + OD_E(x, y) * VEC_E))

where:
  - OD_H(x, y): continuous hematoxylin optical density (basophilic nuclear
    chromatin, nuclear envelopes, nucleoli, mitotic chromosomes, karyorrhexis,
    mildly basophilic cytoplasm in dysplastic/malignant epithelium)
  - OD_E(x, y): continuous eosin optical density (acidophilic fibrous collagen
    stroma, basement membranes, epithelial cytoplasm, smooth muscle/vessel
    walls, bright cherry-pink erythrocytes, coagulative necrosis)

Because all 3 channels derive directly from the cached (OD_H, OD_E) fields:
  - mode 0 ("H-and-E"):     full composite brightfield H&E (RGB)
  - mode 1 ("hematoxylin"): physically deconvolved hematoxylin-only (RGB)
  - mode 2 ("eosin"):       physically deconvolved eosin-only (RGB)

Supported tissue architectures:
  - "glandular":  polarized colonic/breast glandular acini & crypts with
                  basement membrane, basal vesicular nuclei, translucent goblet
                  mucin vacuoles, wavy directional collagenous stroma,
                  capillaries, and tumour grades 0 (normal) -> 3 (high-grade)
  - "epithelium": undulating columnar epithelial ribbons on wavy basement
                  membrane with lamina propria
  - "connective": flowing directional wavy collagen fiber bundles, aligned
                  spindle fibroblasts, and capillaries
  - "adipose":    closely packed clear adipocytes with thin eosinophilic walls,
                  peripheral crescentic nuclei, and vascularized fibrous septa
  - "mixed":      multi-region tissue section combining 3 architectures

Usage via SimulationBridge:
    sim = HistologySim(tissue_type="glandular", seed=42)
    bridge = SimulationBridge(sim)
"""

from __future__ import annotations

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import rgb_to_beer_lambert_absorb
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


# -- Beer-Lambert H&E Stain Vectors (RGB, unit L2 norm) --
#
# Calibrated from Ruifrok & Johnston (2001) / Macenko (2009) whole-slide H&E
# optical-density stain deconvolution:
#   - Incident brightfield illumination I_0: slightly warm clean white slide
#   - VEC_H (Hematoxylin): absorbs G & R strongly, transmits blue-violet
#   - VEC_E (Eosin):       absorbs G strongly, B moderately, R weakly ->
#                          soft rose-pink at OD 0.25-0.55, vivid cherry-pink
#                          erythrocytes at OD 1.25-1.55
HE_I0 = np.array([249.0, 245.0, 247.0], dtype=np.float32)
HE_VEC_H = np.array([0.625, 0.728, 0.281], dtype=np.float32)
HE_VEC_E = np.array([0.085, 0.878, 0.471], dtype=np.float32)

# Precomputed Beer-Lambert transmission LUTs (4096 bins over OD in [0, 3.2])
_OD_LUT_MAX = 3.2
_OD_LUT_N = 4096
_OD_LUT_SCALE = (_OD_LUT_N - 1) / _OD_LUT_MAX
_OD_GRID = np.linspace(0.0, _OD_LUT_MAX, _OD_LUT_N, dtype=np.float32)
_LUT_TH = np.exp(-_OD_GRID[:, None] * HE_VEC_H[None, :]).astype(np.float32)  # (4096, 3)
_LUT_TE = np.exp(-_OD_GRID[:, None] * HE_VEC_E[None, :]).astype(np.float32)  # (4096, 3)

# Tissue-type presets (preserved for backwards compatibility)
TISSUE_TYPES = {
    "epithelium": {
        "description": "Simple columnar epithelium on basement membrane",
        "stroma_intensity": 195,
        "stroma_noise": 8,
    },
    "glandular": {
        "description": "Glandular tissue with polarized epithelial crypts and fibrous stroma",
        "stroma_intensity": 190,
        "stroma_noise": 10,
    },
    "connective": {
        "description": "Fibrous connective tissue with wavy collagen bundles and fibroblasts",
        "stroma_intensity": 200,
        "stroma_noise": 12,
    },
    "adipose": {
        "description": "Adipose tissue — large clear adipocytes with peripheral nuclei",
        "stroma_intensity": 205,
        "stroma_noise": 6,
    },
}

# Nuclear subtype constants
_NUC_EPITHELIAL = 0
_NUC_FIBROBLAST = 1
_NUC_LYMPHOCYTE = 2
_NUC_ENDOTHELIAL = 3
_NUC_ADIPOCYTE = 4


def _fast_pyramid_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for any sigma using power-of-2 pyramid downsampling."""
    if sigma <= 0.3:
        return img
    if sigma < 4.0:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(np.log2(sigma / 2.0))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class HistologySim(SimBase):
    """H&E stained tissue section simulation with Beer-Lambert OD rendering.

    Channels:
      - mode 0: Brightfield H&E composite (RGB)
      - mode 1: Hematoxylin stain channel (RGB)
      - mode 2: Eosin stain channel (RGB)

    Parameters
    ----------
    tissue_type : str
        One of "epithelium", "glandular", "connective", "adipose", or "mixed".
    world_size : int
        Size of the tissue section in world units.
    n_nuclei : int
        Approximate number of structured nuclei.
    internal_scale : int
        Rendering resolution multiplier (default 4). Internal images are
        world_size * internal_scale pixels.
    seed : int
        Random seed for reproducibility.
    grade : int
        Tumour differentiation grade (0 = normal, 1 = low-grade dysplasia,
        2 = moderately differentiated adenocarcinoma, 3 = poorly differentiated).
    """

    instrument_class: str = "compound_microscope"
    wellplate_supported: bool = False

    # Grade-dependent histological & cytological profiles
    GRADE_PROFILES = {
        0: {  # Normal glandular epithelium (colonic crypts + cellular lamina propria)
            "r_range": (2.1, 2.9),
            "od_h_range": (1.05, 1.48),
            "intensity_range": (38, 74),
            "mitotic_frac": (0.004, 0.012),
            "elong_range": (1.50, 2.25),
            "nucleolus_pct": 0.28,
            "gland_noise_amp": 0.08,
            "gland_spacing": 2,
            "necrosis_frac": 0.0,
            "lymphocyte_frac": 0.14,
            "mucin_frac": 0.94,
            "stratification": 1.0,
            "cribriform_prob": 0.0,
            "desmoplasia": 0.0,
        },
        1: {  # Low-grade dysplasia / adenoma
            "r_range": (2.4, 3.6),
            "od_h_range": (1.12, 1.56),
            "intensity_range": (32, 68),
            "mitotic_frac": (0.025, 0.055),
            "elong_range": (1.45, 2.15),
            "nucleolus_pct": 0.52,
            "gland_noise_amp": 0.15,
            "gland_spacing": 2,
            "necrosis_frac": 0.0,
            "lymphocyte_frac": 0.24,
            "mucin_frac": 0.38,
            "stratification": 1.5,
            "cribriform_prob": 0.20,
            "desmoplasia": 0.28,
        },
        2: {  # Moderately differentiated adenocarcinoma
            "r_range": (2.6, 4.5),
            "od_h_range": (1.08, 1.62),
            "intensity_range": (22, 62),
            "mitotic_frac": (0.055, 0.100),
            "elong_range": (1.12, 1.72),
            "nucleolus_pct": 0.76,
            "gland_noise_amp": 0.24,
            "gland_spacing": -2,
            "necrosis_frac": 0.04,
            "lymphocyte_frac": 0.38,
            "mucin_frac": 0.08,
            "stratification": 2.2,
            "cribriform_prob": 0.62,
            "desmoplasia": 0.68,
        },
        3: {  # Poorly differentiated / high-grade carcinoma
            "r_range": (2.7, 5.1),
            "od_h_range": (1.10, 1.72),
            "intensity_range": (16, 54),
            "mitotic_frac": (0.095, 0.160),
            "elong_range": (1.05, 1.78),
            "nucleolus_pct": 0.88,
            "gland_noise_amp": 0.30,
            "gland_spacing": -8,
            "necrosis_frac": 0.09,
            "lymphocyte_frac": 0.55,
            "mucin_frac": 0.02,
            "stratification": 3.0,
            "cribriform_prob": 0.82,
            "desmoplasia": 1.0,
        },
    }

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
                ("mVenus(515/527)", "CYAN"): 2,        # eosin (524/544 nm)
            },
        )

        self.tissue_type = tissue_type
        self.n_nuclei = n_nuclei
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._sensor_rng = np.random.default_rng(seed + 104729)
        self.grade = max(0, min(3, int(grade)))
        self._grade_profile = self.GRADE_PROFILES[self.grade]

        # RGB camera mode — snap_frame returns (H, W, 3) uint8
        self.rgb_mode = True
        self.instrument_class = "compound_microscope"

        # Modular rig optics declarations (H&E Beer-Lambert BF RGB + Phase/DIC/DF + H/E channels)
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 182.0
        self._sample_fluorophores = [
            SampleFluorophore("hematoxylin", 1, "SCFP2", relative_brightness=2.4),
            SampleFluorophore("eosin", 2, "mVenus", relative_brightness=1.25),
        ]
        self._tx_fields_cache: tuple | None = None

        # Optical pipeline: subtle diffraction-limited brightfield PSF
        # (Köhler vignetting + exposure + sensor noise fused in _apply_exposure for <2 ms snap)
        p = OpticalPipeline(psf_sigma=0.45, rng_seed=seed + 17)
        self._pipeline = {0: p, 1: p, 2: p}

        # Cached Köhler illumination vignette & pre-split uint8 sensor noise tiles
        # (for <1 ms SIMD snap_frame)
        self._vignette_strength = 0.12
        self._vignette_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._noise_pos: np.ndarray | None = None
        self._noise_neg: np.ndarray | None = None
        self._dark_pos: np.ndarray | None = None

        # Nuclei storage (world coordinates)
        self._nuclei_x = np.array([], dtype=np.float32)
        self._nuclei_y = np.array([], dtype=np.float32)
        self._nuclei_r = np.array([], dtype=np.float32)
        self._nuclei_intensity = np.array([], dtype=np.float32)
        self._nuclei_elongation = np.array([], dtype=np.float32)
        self._nuclei_angle = np.array([], dtype=np.float32)
        self._nuclei_mitotic = np.array([], dtype=bool)
        self._nuclei_type = np.array([], dtype=np.int8)
        self._nuclei_od_h = np.array([], dtype=np.float32)

        # Tissue-specific structures (world coordinates)
        self._glands = []         # (cx, cy, outer_r, inner_r, n_cells)
        self._gland_specs = []    # rich dict per gland
        self._vessels = []        # (vx, vy, vr)
        self._vessel_specs = []   # rich dict per vessel
        self._adipocytes = []     # (cx, cy, r)
        self._epithelia = []      # (y_base, thickness, x_start, x_end)
        self._regions = []        # (tissue_type, (x0, y0, x1, y1))
        self._necrosis_patches = []

        # Counts for ground truth
        self._n_stromal_infiltrate = 0
        self._n_lymphocytes = 0

        # Tissue boundary (only for world > 512)
        self._tissue_boundary = None
        self._tissue_mask = None

        # Auto-reduce internal_scale for large worlds to stay under memory limits
        max_dim = world_size * self.internal_scale
        if max_dim > 5000:
            self.internal_scale = max(1, 4096 // world_size)
            self._iw = world_size * self.internal_scale
            self._ih = world_size * self.internal_scale

        # Cached optical-density fields & pre-rendered RGB buffers
        self._od_h = None
        self._od_e = None
        self._bf_full = None
        self._nuc_full = None
        self._eos_full = None
        self._flow_angle = None

        if world_size > 512:
            self._generate_tissue_boundary()

        self._generate_tissue()
        self._generate_necrosis()
        self._render_full()

    # ──────────────────────────────────────────────────────────────────────
    # Geometry & smooth contour helpers
    # ──────────────────────────────────────────────────────────────────────

    def _harmonic_params(self, n_harmonics: int, seed: int):
        """Return (ks, amps, phases) for smooth periodic radial deformation."""
        rng = np.random.default_rng(self._seed + seed + 7777)
        ks = np.arange(2, n_harmonics + 2, dtype=np.float32)
        amps = (rng.normal(0.0, 1.0, n_harmonics) / (ks ** 1.15)).astype(np.float32)
        phases = rng.uniform(0.0, 2.0 * np.pi, n_harmonics).astype(np.float32)
        test_t = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False, dtype=np.float32)
        vals = np.zeros_like(test_t)
        for k, a, ph in zip(ks, amps, phases):
            vals += a * np.sin(k * test_t + ph)
        peak = max(float(np.abs(vals).max()), 1e-4)
        return ks, amps / peak, phases

    @staticmethod
    def _eval_harmonics(theta: np.ndarray, ks, amps, phases) -> np.ndarray:
        """Evaluate normalized harmonic deformation in [-1, 1] at angles theta."""
        out = np.zeros_like(theta, dtype=np.float32)
        for k, a, ph in zip(ks, amps, phases):
            out += a * np.sin(k * theta + ph)
        return out

    def _radial_noise(self, n_points, n_harmonics=5, seed=0):
        """Smooth radial noise in [-1, 1] (back-compat helper)."""
        ks, amps, phases = self._harmonic_params(n_harmonics, seed)
        theta = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False, dtype=np.float32)
        return self._eval_harmonics(theta, ks, amps, phases)

    def _circle_contour(self, cx, cy, radius, noise_amp=0.12, n_points=48, seed=0):
        """Irregular closed contour at internal resolution. Returns (N, 2) int32."""
        s = self.internal_scale
        noise = self._radial_noise(n_points, seed=seed)
        theta = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
        r = radius * s * (1.0 + noise_amp * noise)
        xs = cx * s + r * np.cos(theta)
        ys = cy * s + r * np.sin(theta)
        return np.column_stack([xs, ys]).astype(np.int32)

    def _ellipse_contour(self, cx, cy, r_major, r_minor, angle,
                         noise_amp=0.10, n_points=32, seed=0):
        """Irregular ellipse contour at internal resolution. Returns (N, 2) int32."""
        s = self.internal_scale
        noise = self._radial_noise(n_points, seed=seed)
        theta = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
        lx = r_major * s * np.cos(theta) * (1.0 + noise_amp * noise)
        ly = r_minor * s * np.sin(theta) * (1.0 + noise_amp * noise)
        ca, sa = np.cos(angle), np.sin(angle)
        xs = cx * s + lx * ca - ly * sa
        ys = cy * s + lx * sa + ly * ca
        return np.column_stack([xs, ys]).astype(np.int32)

    def _generate_tissue_boundary(self):
        """Generate irregular tissue section boundary for large worlds."""
        w, h = self.width, self.height
        cx, cy = w / 2.0, h / 2.0
        base_r = min(w, h) * 0.42
        n_pts = 128
        noise = self._radial_noise(n_pts, n_harmonics=8, seed=99999)
        theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        radii = base_r * (1.0 + 0.16 * noise)
        xs = cx + radii * np.cos(theta)
        ys = cy + radii * np.sin(theta)
        self._tissue_boundary = np.column_stack([xs, ys]).astype(np.int32)
        self._tissue_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(self._tissue_mask, [self._tissue_boundary], 255)

    def _inside_tissue(self, x, y) -> bool:
        if self._tissue_mask is None:
            return True
        ix = int(np.clip(x, 0, self.width - 1))
        iy = int(np.clip(y, 0, self.height - 1))
        return bool(self._tissue_mask[iy, ix] > 0)

    # ──────────────────────────────────────────────────────────────────────
    # Smooth collagen flow field (deflected tangentially around glands/vessels)
    # ──────────────────────────────────────────────────────────────────────

    def _compute_flow_field(self) -> np.ndarray:
        """Compute smooth world-res collagen orientation angle map (H, W) float32.

        Uses double-angle (nematic) blending so fiber direction has no +/-pi
        discontinuities and wraps smoothly around every gland and vessel.
        """
        w, h = self.width, self.height
        rng = np.random.default_rng(self._seed + 5555)

        base_angle = np.zeros((h, w), dtype=np.float32)
        g_angle = float(rng.uniform(0.0, np.pi))
        for cells, amp in [(3, 0.9), (6, 0.45), (12, 0.22)]:
            gh = max(3, int(h / (512.0 / cells))) + 2
            gw = max(3, int(w / (512.0 / cells))) + 2
            n = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
            n = cv2.GaussianBlur(n, (0, 0), 1.0)
            up = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
            base_angle += up * amp
        base_angle += g_angle

        nx = np.cos(2.0 * base_angle)
        ny = np.sin(2.0 * base_angle)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        # Deflect collagen fibers tangentially around glands
        for spec in self._gland_specs:
            cx, cy = spec["cx"], spec["cy"]
            a, b, phi = spec["a"], spec["b"], spec["phi"]
            r_eff = max(a, b)
            margin = 48.0
            x0 = max(0, int(cx - r_eff - margin))
            x1 = min(w, int(cx + r_eff + margin) + 1)
            y0 = max(0, int(cy - r_eff - margin))
            y1 = min(h, int(cy + r_eff + margin) + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            dx = xx[y0:y1, x0:x1] - cx
            dy = yy[y0:y1, x0:x1] - cy
            cp, sp = np.cos(-phi), np.sin(-phi)
            lx = dx * cp - dy * sp
            ly = dx * sp + dy * cp
            er = np.hypot(lx / max(a, 1.0), ly / max(b, 1.0))
            d_out = (er - 1.0) * np.sqrt(a * b)
            weight = np.where(
                d_out > -4.0,
                0.90 * np.exp(-((np.maximum(d_out, 0.0)) / 26.0) ** 2),
                0.0,
            ).astype(np.float32)

            gx_l = lx / max(a * a, 1.0)
            gy_l = ly / max(b * b, 1.0)
            cp2, sp2 = np.cos(phi), np.sin(phi)
            gx_w = gx_l * cp2 - gy_l * sp2
            gy_w = gx_l * sp2 + gy_l * cp2
            tan_ang = np.arctan2(gy_w, gx_w) + (np.pi * 0.5)

            nx[y0:y1, x0:x1] = nx[y0:y1, x0:x1] * (1.0 - weight) + np.cos(2.0 * tan_ang) * weight
            ny[y0:y1, x0:x1] = ny[y0:y1, x0:x1] * (1.0 - weight) + np.sin(2.0 * tan_ang) * weight

        # Deflect around epithelial bands
        for yb, th, x0_e, x1_e in self._epithelia:
            y0 = max(0, int(yb - th - 40))
            y1 = min(h, int(yb + th + 40))
            x0 = max(0, int(x0_e))
            x1 = min(w, int(x1_e))
            if y1 <= y0 or x1 <= x0:
                continue
            dist = np.abs(yy[y0:y1, x0:x1] - yb) - th * 0.5
            weight = (0.78 * np.exp(-((np.maximum(dist, 0.0)) / 26.0) ** 2)).astype(np.float32)
            nx[y0:y1, x0:x1] = nx[y0:y1, x0:x1] * (1.0 - weight) + weight
            ny[y0:y1, x0:x1] = ny[y0:y1, x0:x1] * (1.0 - weight)

        # Deflect around blood vessels
        for vx, vy, vr in self._vessels:
            margin = 24.0
            x0 = max(0, int(vx - vr - margin))
            x1 = min(w, int(vx + vr + margin) + 1)
            y0 = max(0, int(vy - vr - margin))
            y1 = min(h, int(vy + vr + margin) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            dx = xx[y0:y1, x0:x1] - vx
            dy = yy[y0:y1, x0:x1] - vy
            dist = np.hypot(dx, dy) - vr
            weight = (0.72 * np.exp(-((np.maximum(dist, 0.0)) / 12.0) ** 2)).astype(np.float32)
            tan_ang = np.arctan2(dy, dx) + (np.pi * 0.5)
            nx[y0:y1, x0:x1] = nx[y0:y1, x0:x1] * (1.0 - weight) + np.cos(2.0 * tan_ang) * weight
            ny[y0:y1, x0:x1] = ny[y0:y1, x0:x1] * (1.0 - weight) + np.sin(2.0 * tan_ang) * weight

        return (0.5 * np.arctan2(ny, nx)).astype(np.float32)

    # ──────────────────────────────────────────────────────────────────────
    # Tissue generation (all in world coordinates)
    # ──────────────────────────────────────────────────────────────────────

    def _generate_tissue(self):
        """Generate tissue architecture and place all cellular nuclei."""
        if self.tissue_type == "mixed":
            self._generate_mixed()
        elif self.tissue_type == "glandular":
            self._generate_glandular()
        elif self.tissue_type == "epithelium":
            self._generate_epithelium()
        elif self.tissue_type == "connective":
            self._generate_connective()
        elif self.tissue_type == "adipose":
            self._generate_adipose()
        else:
            raise ValueError(f"Unknown tissue type: {self.tissue_type}")

        self._flow_angle = self._compute_flow_field()
        self._align_stromal_nuclei_to_flow()
        self._add_stromal_infiltrate()

    def _align_stromal_nuclei_to_flow(self):
        """Align existing fibroblast nuclei to the local collagen flow field."""
        if self._flow_angle is None or len(self._nuclei_x) == 0:
            return
        h, w = self._flow_angle.shape
        rng = np.random.default_rng(self._seed + 44111)
        fib = (self._nuclei_type == _NUC_FIBROBLAST)
        if not np.any(fib):
            return
        ix = np.clip(self._nuclei_x[fib].astype(np.int32), 0, w - 1)
        iy = np.clip(self._nuclei_y[fib].astype(np.int32), 0, h - 1)
        flow_a = self._flow_angle[iy, ix]
        self._nuclei_angle[fib] = flow_a + rng.normal(0.0, 0.15, int(fib.sum())).astype(np.float32)

    def _gland_point_inside(self, x: float, y: float, pad: float = 0.0) -> bool:
        """Return True if world point (x, y) is inside any gland (expanded by pad)."""
        for spec in self._gland_specs:
            dx = x - spec["cx"]
            dy = y - spec["cy"]
            cp, sp = np.cos(-spec["phi"]), np.sin(-spec["phi"])
            lx = dx * cp - dy * sp
            ly = dx * sp + dy * cp
            if (lx / (spec["a"] + pad)) ** 2 + (ly / (spec["b"] + pad)) ** 2 < 1.0:
                return True
        return False

    def _generate_glandular(self):
        """Generate polarized glandular crypts/acini (Grade 0) progressing to
        crowded irregular/cribriform invasive adenocarcinoma (Grades 1-3)."""
        rng = self._rng
        w, h = self.width, self.height
        gp = self._grade_profile
        area_scale = (w * h) / (512.0 * 512.0)

        base_glands = int(round([19, 18, 19, 19][self.grade] * area_scale))
        n_target = max(3, base_glands)
        min_gap = gp["gland_spacing"]

        gland_specs = []
        margin = 10.0
        for _ in range(n_target * 65):
            if len(gland_specs) >= n_target:
                break
            cx = float(rng.uniform(margin, w - margin))
            cy = float(rng.uniform(margin, h - margin))
            if not self._inside_tissue(cx, cy):
                continue

            if self.grade == 0:
                b = float(rng.uniform(32.0, 46.0))
                aspect = float(rng.uniform(1.06, 2.55)) if rng.random() < 0.72 else float(rng.uniform(1.0, 1.18))
            elif self.grade == 1:
                b = float(rng.uniform(32.0, 48.0))
                aspect = float(rng.uniform(1.12, 2.35))
            elif self.grade == 2:
                b = float(rng.uniform(28.0, 50.0))
                aspect = float(rng.uniform(1.20, 2.45))
            else:
                b = float(rng.uniform(26.0, 48.0))
                aspect = float(rng.uniform(1.12, 2.25))

            a = min(b * aspect, min(w, h) * 0.28)
            phi = float(rng.uniform(0.0, np.pi))
            r_eff = 0.5 * (a + b)

            ok = True
            for gs in gland_specs:
                dist = float(np.hypot(cx - gs["cx"], cy - gs["cy"]))
                req = (r_eff + gs["r_eff"]) * (0.84 if self.grade <= 1 else 0.76) + min_gap
                if dist < max(16.0, req):
                    ok = False
                    break
            if not ok:
                continue

            if self.grade == 0:
                inner_frac = float(rng.uniform(0.24, 0.36))
                n_lumens = 1
            elif self.grade == 1:
                inner_frac = float(rng.uniform(0.24, 0.38))
                n_lumens = 2 if (rng.random() < gp["cribriform_prob"] and a > 50) else 1
            elif self.grade == 2:
                inner_frac = float(rng.uniform(0.20, 0.36))
                n_lumens = int(rng.choice([1, 2, 3], p=[0.35, 0.42, 0.23])) if rng.random() < gp["cribriform_prob"] else 1
            else:
                if rng.random() < 0.32:
                    inner_frac = 0.0
                    n_lumens = 0
                else:
                    inner_frac = float(rng.uniform(0.16, 0.28))
                    n_lumens = int(rng.choice([1, 2, 3], p=[0.35, 0.40, 0.25]))

            idx = len(gland_specs)
            n_harm = [4, 5, 6, 6][self.grade]
            ks_o, amps_o, ph_o = self._harmonic_params(n_harm, 10000 + idx)
            ks_i, amps_i, ph_i = self._harmonic_params(n_harm, 10500 + idx)

            sub_lumens = []
            if n_lumens == 1:
                l_aspect = float(rng.uniform(1.05, 1.38)) if self.grade <= 1 else float(rng.uniform(1.25, 2.2))
                sub_lumens.append({
                    "u": float(rng.normal(0.0, 0.04 if self.grade == 0 else 0.10)),
                    "v": float(rng.normal(0.0, 0.04 if self.grade == 0 else 0.10)),
                    "ra": inner_frac * a * min(1.28, l_aspect ** 0.4),
                    "rb": inner_frac * b / min(1.28, l_aspect ** 0.4),
                    "ks": ks_i, "amps": amps_i, "phases": ph_i,
                    "has_debris": (self.grade >= 2 and rng.random() < 0.62),
                    "has_mucin": (self.grade <= 1 and rng.random() < 0.78),
                })
            elif n_lumens >= 2:
                for li in range(n_lumens):
                    ang_l = 2.0 * np.pi * li / n_lumens + float(rng.uniform(-0.3, 0.3))
                    off_r = float(rng.uniform(0.28, 0.42))
                    ksl, al, pl = self._harmonic_params(4, 12000 + idx * 10 + li)
                    sub_lumens.append({
                        "u": off_r * np.cos(ang_l),
                        "v": off_r * np.sin(ang_l),
                        "ra": float(rng.uniform(0.15, 0.25)) * a,
                        "rb": float(rng.uniform(0.15, 0.25)) * b,
                        "ks": ksl, "amps": al, "phases": pl,
                        "has_debris": (rng.random() < 0.68),
                        "has_mucin": False,
                    })

            perim = np.pi * (3.0 * (a + b) - np.sqrt((3.0 * a + b) * (a + 3.0 * b)))
            cell_pitch = [4.9, 5.2, 5.8, 5.8][self.grade]
            n_cells = max(22, int(round(perim / cell_pitch)))

            spec = {
                "cx": cx, "cy": cy, "a": a, "b": b, "phi": phi,
                "r_eff": r_eff,
                "inner_r": inner_frac * r_eff,
                "inner_frac": inner_frac,
                "n_cells": n_cells,
                "noise_amp": gp["gland_noise_amp"],
                "ks_o": ks_o, "amps_o": amps_o, "phases_o": ph_o,
                "lumens": sub_lumens,
                "seed": self._seed + 15000 + idx,
            }
            gland_specs.append(spec)
            self._glands.append((cx, cy, r_eff, inner_frac * r_eff, n_cells))

        self._gland_specs = gland_specs

        # Place epithelial nuclei in each gland with grade-dependent polarity & stratification
        nuc_x, nuc_y, nuc_r, nuc_int, nuc_elong, nuc_angle = [], [], [], [], [], []
        nuc_type, nuc_od = [], []
        r_lo, r_hi = gp["r_range"]
        od_lo, od_hi = gp["od_h_range"]
        el_lo, el_hi = gp["elong_range"]
        int_lo, int_hi = gp["intensity_range"]

        for spec in gland_specs:
            cx, cy = spec["cx"], spec["cy"]
            a, b, phi = spec["a"], spec["b"], spec["phi"]
            ca, sa = np.cos(phi), np.sin(phi)
            n_cells = spec["n_cells"]
            ks_o, amps_o, ph_o = spec["ks_o"], spec["amps_o"], spec["phases_o"]
            n_amp = spec["noise_amp"]
            lumens = spec["lumens"]

            n_rows = 1 if self.grade <= 1 else (2 if self.grade == 2 else 3)

            for row in range(n_rows):
                row_count = n_cells if row == 0 else max(8, int(n_cells * (0.74 if row == 1 else 0.46)))
                phase_off = float(rng.uniform(0.0, 2.0 * np.pi / max(row_count, 1)))
                for ci in range(row_count):
                    th = 2.0 * np.pi * ci / row_count + phase_off + float(rng.normal(0.0, 0.04 if self.grade == 0 else 0.09))
                    r_mod = 1.0 + n_amp * float(self._eval_harmonics(np.array([th], dtype=np.float32), ks_o, amps_o, ph_o)[0])

                    if self.grade == 0:
                        r_frac = float(rng.uniform(0.83, 0.93))
                    elif self.grade == 1:
                        r_frac = float(rng.uniform(0.72, 0.93))
                    elif self.grade == 2:
                        r_frac = float(rng.uniform(0.74, 0.92)) if row == 0 else float(rng.uniform(0.46, 0.72))
                    else:
                        if row == 0:
                            r_frac = float(rng.uniform(0.74, 0.92))
                        elif row == 1:
                            r_frac = float(rng.uniform(0.46, 0.72))
                        else:
                            r_frac = float(rng.uniform(0.14, 0.44))

                    lx = r_frac * r_mod * a * np.cos(th)
                    ly = r_frac * r_mod * b * np.sin(th)

                    in_lumen = False
                    for lum in lumens:
                        du = lx - lum["u"] * a
                        dv = ly - lum["v"] * b
                        if np.hypot(du / max(lum["ra"] + 2.8, 1.0), dv / max(lum["rb"] + 2.8, 1.0)) < 1.0:
                            in_lumen = True
                            break
                    if in_lumen:
                        continue

                    nx = cx + lx * ca - ly * sa
                    ny = cy + lx * sa + ly * ca
                    if not (2.0 <= nx < w - 2.0 and 2.0 <= ny < h - 2.0):
                        continue

                    # True outward normal of the ellipse contour (so palisading columnar nuclei
                    # point perpendicular to the basement membrane even on elongated oblique crypts!)
                    nx_loc = (lx / max(a * a, 1.0))
                    ny_loc = (ly / max(b * b, 1.0))
                    rad_world = np.arctan2(nx_loc * sa + ny_loc * ca, nx_loc * ca - ny_loc * sa)
                    if self.grade == 0:
                        ang = rad_world + float(rng.normal(0.0, 0.16))
                    elif self.grade == 1:
                        ang = rad_world + float(rng.normal(0.0, 0.25))
                    else:
                        ang = rad_world + float(rng.normal(0.0, 0.75 if self.grade == 2 else 1.4))

                    nr = float(rng.uniform(r_lo, r_hi))
                    if self.grade >= 2 and rng.random() < 0.16:
                        nr *= float(rng.uniform(1.10, 1.28))
                    el = float(rng.uniform(el_lo, el_hi))
                    od = float(rng.uniform(od_lo, od_hi))
                    inten = float(np.clip(int_hi - (od - od_lo) / max(od_hi - od_lo, 0.1) * (int_hi - int_lo), 18, 90))

                    nuc_x.append(nx)
                    nuc_y.append(ny)
                    nuc_r.append(nr)
                    nuc_int.append(inten)
                    nuc_elong.append(el)
                    nuc_angle.append(ang)
                    nuc_type.append(_NUC_EPITHELIAL)
                    nuc_od.append(od)

            if self.grade == 3 and not lumens:
                n_core = max(4, int(a * b / 280))
                for _ in range(n_core):
                    rr = float(np.sqrt(rng.uniform(0.0, 0.35)))
                    th = float(rng.uniform(0.0, 2.0 * np.pi))
                    lx = rr * a * np.cos(th)
                    ly = rr * b * np.sin(th)
                    nx = cx + lx * ca - ly * sa
                    ny = cy + lx * sa + ly * ca
                    if not (2.0 <= nx < w - 2.0 and 2.0 <= ny < h - 2.0):
                        continue
                    nuc_x.append(nx)
                    nuc_y.append(ny)
                    nuc_r.append(float(rng.uniform(r_lo, r_hi)))
                    nuc_int.append(float(rng.uniform(int_lo, int_hi)))
                    nuc_elong.append(float(rng.uniform(el_lo, el_hi)))
                    nuc_angle.append(float(rng.uniform(0.0, np.pi)))
                    nuc_type.append(_NUC_EPITHELIAL)
                    nuc_od.append(float(rng.uniform(od_lo, od_hi)))

        # Place thin-walled capillaries in interglandular stroma
        n_vessels = max(4, int(round(7 * area_scale)))
        for _ in range(n_vessels * 45):
            if len(self._vessels) >= n_vessels:
                break
            vx = float(rng.uniform(22, w - 22))
            vy = float(rng.uniform(22, h - 22))
            if not self._inside_tissue(vx, vy):
                continue
            vr = float(rng.uniform(6.5, 13.0))
            if self._gland_point_inside(vx, vy, pad=vr + 3.5):
                continue
            if any(np.hypot(vx - ex, vy - ey) < vr + er + 8.0 for ex, ey, er in self._vessels):
                continue
            va = vr * float(rng.uniform(1.15, 2.15))
            vb = vr * float(rng.uniform(0.62, 0.92))
            vphi = float(rng.uniform(0.0, np.pi))
            self._vessels.append((vx, vy, vr))
            self._vessel_specs.append({"cx": vx, "cy": vy, "r": vr, "a": va, "b": vb, "phi": vphi})

        n_stromal_req = max(0, self.n_nuclei - len(nuc_x))
        for _ in range(n_stromal_req * 6):
            if len(nuc_x) >= self.n_nuclei:
                break
            nx = float(rng.uniform(6, w - 6))
            ny = float(rng.uniform(6, h - 6))
            if not self._inside_tissue(nx, ny):
                continue
            if self._gland_point_inside(nx, ny, pad=4.0):
                continue
            if any(np.hypot(nx - vx, ny - vy) < vr + 2.5 for vx, vy, vr in self._vessels):
                continue
            nuc_x.append(nx)
            nuc_y.append(ny)
            nuc_r.append(float(rng.uniform(1.4, 2.1)))
            nuc_int.append(float(rng.uniform(52, 78)))
            nuc_elong.append(float(rng.uniform(2.3, 3.6)))
            nuc_angle.append(float(rng.uniform(0.0, np.pi)))
            nuc_type.append(_NUC_FIBROBLAST)
            nuc_od.append(float(rng.uniform(0.85, 1.15)))

        self._finalize_nuclei(
            nuc_x, nuc_y, nuc_r, nuc_int, nuc_elong, nuc_angle,
            nuc_type=nuc_type, nuc_od=nuc_od,
        )

    def _generate_epithelium(self):
        """Generate undulating columnar epithelial ribbons on a wavy basement membrane."""
        rng = self._rng
        w, h = self.width, self.height
        gp = self._grade_profile

        nuc_x, nuc_y, nuc_r, nuc_int, nuc_elong, nuc_angle = [], [], [], [], [], []
        nuc_type, nuc_od = [], []

        margin = min(45, h * 0.16)
        max_layers = max(1, min(3, int(h / 130)))
        n_layers = int(rng.integers(max(1, max_layers - 1), max_layers + 1))
        layer_ys = np.linspace(margin + 35, h - margin - 35, n_layers) + rng.uniform(-18, 18, n_layers)

        r_lo, r_hi = gp["r_range"]
        od_lo, od_hi = gp["od_h_range"]

        for y_base in layer_ys:
            thickness = float(rng.uniform(32.0, 48.0))
            self._epithelia.append((float(y_base), thickness, 0.0, float(w)))

            pitch = float(rng.uniform(8.0, 10.5))
            n_cells = int(w / pitch)
            n_rows = 1 if self.grade == 0 else (2 if self.grade <= 2 else 3)
            for row in range(n_rows):
                for i in range(n_cells):
                    nx = (i + 0.5) * pitch + float(rng.normal(0.0, 1.0))
                    wave = 6.0 * np.sin(2.0 * np.pi * nx / 180.0 + y_base * 0.05)
                    if row == 0:
                        y_off = thickness * float(rng.uniform(0.22, 0.34))
                    elif row == 1:
                        y_off = thickness * float(rng.uniform(-0.08, 0.16))
                    else:
                        y_off = thickness * float(rng.uniform(-0.34, -0.10))
                    ny = float(y_base) + wave + y_off
                    if not (2 <= nx < w - 2 and 2 <= ny < h - 2):
                        continue
                    nuc_x.append(nx)
                    nuc_y.append(ny)
                    nuc_r.append(float(rng.uniform(r_lo, r_hi)))
                    nuc_int.append(float(rng.uniform(40, 72)))
                    nuc_elong.append(float(rng.uniform(1.2, 1.65)))
                    nuc_angle.append(float(np.pi / 2 + rng.normal(0.0, 0.16)))
                    nuc_type.append(_NUC_EPITHELIAL)
                    nuc_od.append(float(rng.uniform(od_lo, od_hi)))

        for _ in range(18):
            if len(self._vessels) >= 3:
                break
            vx = float(rng.uniform(30, w - 30))
            vy = float(rng.uniform(30, h - 30))
            vr = float(rng.uniform(7.0, 13.0))
            if any(abs(vy - yb) < th * 0.75 + vr for yb, th, _, _ in self._epithelia):
                continue
            self._vessels.append((vx, vy, vr))
            self._vessel_specs.append({
                "cx": vx, "cy": vy, "r": vr,
                "a": vr * float(rng.uniform(1.2, 1.9)),
                "b": vr * float(rng.uniform(0.7, 0.95)),
                "phi": float(rng.uniform(0.0, np.pi)),
            })

        n_stromal = max(0, self.n_nuclei - len(nuc_x))
        for _ in range(n_stromal * 3):
            if len(nuc_x) >= self.n_nuclei:
                break
            nx = float(rng.uniform(8, w - 8))
            ny = float(rng.uniform(8, h - 8))
            if any(abs(ny - yb) < th * 0.65 for yb, th, _, _ in self._epithelia):
                continue
            nuc_x.append(nx)
            nuc_y.append(ny)
            nuc_r.append(float(rng.uniform(1.5, 2.2)))
            nuc_int.append(float(rng.uniform(55, 82)))
            nuc_elong.append(float(rng.uniform(2.2, 3.6)))
            nuc_angle.append(float(rng.uniform(0.0, np.pi)))
            nuc_type.append(_NUC_FIBROBLAST)
            nuc_od.append(float(rng.uniform(0.85, 1.15)))

        self._finalize_nuclei(
            nuc_x, nuc_y, nuc_r, nuc_int, nuc_elong, nuc_angle,
            nuc_type=nuc_type, nuc_od=nuc_od,
        )

    def _generate_connective(self):
        """Generate fibrous connective tissue with wavy collagen bundles and fibroblasts."""
        rng = self._rng
        w, h = self.width, self.height

        nuc_x, nuc_y, nuc_r, nuc_int, nuc_elong, nuc_angle = [], [], [], [], [], []
        nuc_type, nuc_od = [], []

        n_vessels = int(rng.integers(3, 6))
        for _ in range(n_vessels * 15):
            if len(self._vessels) >= n_vessels:
                break
            vx = float(rng.uniform(28, w - 28))
            vy = float(rng.uniform(28, h - 28))
            if not self._inside_tissue(vx, vy):
                continue
            vr = float(rng.uniform(9.0, 18.0))
            if any(np.hypot(vx - ex, vy - ey) < er + vr + 14.0 for ex, ey, er in self._vessels):
                continue
            va = vr * float(rng.uniform(1.2, 2.0))
            vb = vr * float(rng.uniform(0.7, 0.95))
            vphi = float(rng.uniform(0.0, np.pi))
            self._vessels.append((vx, vy, vr))
            self._vessel_specs.append({"cx": vx, "cy": vy, "r": vr, "a": va, "b": vb, "phi": vphi})

        for _ in range(self.n_nuclei * 4):
            if len(nuc_x) >= self.n_nuclei:
                break
            nx = float(rng.uniform(8, w - 8))
            ny = float(rng.uniform(8, h - 8))
            if not self._inside_tissue(nx, ny):
                continue
            if any(np.hypot(nx - vx, ny - vy) < vr + 2.5 for vx, vy, vr in self._vessels):
                continue
            is_lymph = rng.random() < 0.14
            nuc_x.append(nx)
            nuc_y.append(ny)
            if is_lymph:
                nuc_r.append(float(rng.uniform(1.8, 2.5)))
                nuc_int.append(float(rng.uniform(28, 46)))
                nuc_elong.append(float(rng.uniform(1.0, 1.2)))
                nuc_type.append(_NUC_LYMPHOCYTE)
                nuc_od.append(float(rng.uniform(1.25, 1.55)))
            else:
                nuc_r.append(float(rng.uniform(1.5, 2.3)))
                nuc_int.append(float(rng.uniform(48, 78)))
                nuc_elong.append(float(rng.uniform(2.4, 3.8)))
                nuc_type.append(_NUC_FIBROBLAST)
                nuc_od.append(float(rng.uniform(0.88, 1.22)))
            nuc_angle.append(float(rng.uniform(0.0, np.pi)))

        self._finalize_nuclei(
            nuc_x, nuc_y, nuc_r, nuc_int, nuc_elong, nuc_angle,
            nuc_type=nuc_type, nuc_od=nuc_od,
        )

    def _generate_adipose(self):
        """Generate adipose tissue — closely packed clear fat cells with peripheral nuclei."""
        rng = self._rng
        w, h = self.width, self.height

        adipocytes = []
        max_adipo = max(16, int(w * h / (38 * 38)))
        margin_a = 12.0
        for _ in range(max_adipo * 28):
            if len(adipocytes) >= max_adipo:
                break
            cx = float(rng.uniform(margin_a, w - margin_a))
            cy = float(rng.uniform(margin_a, h - margin_a))
            if not self._inside_tissue(cx, cy):
                continue
            r = float(rng.uniform(20.0, 38.0))
            if any(np.hypot(cx - ax, cy - ay) < (r + ar) * 0.90 + 1.5 for ax, ay, ar in adipocytes):
                continue
            adipocytes.append((cx, cy, r))

        self._adipocytes = adipocytes

        nuc_x, nuc_y, nuc_r, nuc_int, nuc_elong, nuc_angle = [], [], [], [], [], []
        nuc_type, nuc_od = [], []

        for cx, cy, r in adipocytes:
            angle = float(rng.uniform(0.0, 2.0 * np.pi))
            nx = cx + (r - 1.8) * np.cos(angle)
            ny = cy + (r - 1.8) * np.sin(angle)
            nuc_x.append(nx)
            nuc_y.append(ny)
            nuc_r.append(float(rng.uniform(1.5, 2.2)))
            nuc_int.append(float(rng.uniform(42, 68)))
            nuc_elong.append(float(rng.uniform(2.3, 3.3)))
            nuc_angle.append(angle + np.pi * 0.5)
            nuc_type.append(_NUC_ADIPOCYTE)
            nuc_od.append(float(rng.uniform(0.95, 1.30)))

        n_extra = max(0, min(self.n_nuclei - len(nuc_x), int(max_adipo * 0.5)))
        for _ in range(n_extra * 8):
            if len(nuc_x) >= len(adipocytes) + n_extra:
                break
            nx = float(rng.uniform(8, w - 8))
            ny = float(rng.uniform(8, h - 8))
            if any(np.hypot(nx - cx, ny - cy) < r - 0.5 for cx, cy, r in adipocytes):
                continue
            nuc_x.append(nx)
            nuc_y.append(ny)
            nuc_r.append(float(rng.uniform(1.4, 2.0)))
            nuc_int.append(float(rng.uniform(50, 76)))
            nuc_elong.append(float(rng.uniform(2.2, 3.4)))
            nuc_angle.append(float(rng.uniform(0.0, np.pi)))
            nuc_type.append(_NUC_FIBROBLAST)
            nuc_od.append(float(rng.uniform(0.88, 1.18)))

        self._finalize_nuclei(
            nuc_x, nuc_y, nuc_r, nuc_int, nuc_elong, nuc_angle,
            nuc_type=nuc_type, nuc_od=nuc_od,
        )

    def _generate_mixed(self):
        """Generate a mixed tissue section with 3 distinct architectural regions."""
        rng = self._rng
        w, h = self.width, self.height

        types = rng.choice(
            ["epithelium", "glandular", "connective", "adipose"],
            size=3,
            replace=False,
        )
        min_h = max(120, h // 4)
        b1 = float(rng.uniform(min_h, h - 2 * min_h))
        b2 = float(rng.uniform(b1 + min_h, h - min_h))
        boundaries = [0.0, b1, b2, float(h)]

        all_nuc = {"x": [], "y": [], "r": [], "int": [], "elong": [], "angle": [], "type": [], "od": []}

        for i, ttype in enumerate(types):
            y_start = boundaries[i]
            y_end = boundaries[i + 1]
            region_h = y_end - y_start
            self._regions.append((str(ttype), (0, y_start, w, y_end)))

            sub = HistologySim.__new__(HistologySim)
            sub._rng = np.random.default_rng(self._seed + i + 100)
            sub.width = w
            sub.height = int(region_h)
            sub.n_nuclei = int(self.n_nuclei * region_h / h)
            sub._glands = []
            sub._gland_specs = []
            sub._vessels = []
            sub._vessel_specs = []
            sub._adipocytes = []
            sub._epithelia = []
            sub._necrosis_patches = []
            sub._tissue_boundary = None
            sub._tissue_mask = None
            sub._grade_profile = self._grade_profile
            sub.grade = self.grade
            sub.internal_scale = self.internal_scale
            sub._seed = self._seed + i + 100
            sub._ih = int(region_h * self.internal_scale)
            sub._iw = int(w * self.internal_scale)

            if ttype == "glandular":
                sub._generate_glandular()
            elif ttype == "epithelium":
                sub._generate_epithelium()
            elif ttype == "connective":
                sub._generate_connective()
            elif ttype == "adipose":
                sub._generate_adipose()

            for j in range(len(sub._nuclei_x)):
                all_nuc["x"].append(float(sub._nuclei_x[j]))
                all_nuc["y"].append(float(sub._nuclei_y[j]) + y_start)
                all_nuc["r"].append(float(sub._nuclei_r[j]))
                all_nuc["int"].append(float(sub._nuclei_intensity[j]))
                all_nuc["elong"].append(float(sub._nuclei_elongation[j]))
                all_nuc["angle"].append(float(sub._nuclei_angle[j]))
                all_nuc["type"].append(int(sub._nuclei_type[j]))
                all_nuc["od"].append(float(sub._nuclei_od_h[j]))

            for g, gs in zip(sub._glands, sub._gland_specs):
                self._glands.append((g[0], g[1] + y_start, g[2], g[3], g[4]))
                gs_copy = dict(gs)
                gs_copy["cy"] = gs["cy"] + y_start
                self._gland_specs.append(gs_copy)
            for v, vs in zip(sub._vessels, sub._vessel_specs):
                self._vessels.append((v[0], v[1] + y_start, v[2]))
                vs_copy = dict(vs)
                vs_copy["cy"] = vs["cy"] + y_start
                self._vessel_specs.append(vs_copy)
            for a in sub._adipocytes:
                self._adipocytes.append((a[0], a[1] + y_start, a[2]))
            for e in sub._epithelia:
                self._epithelia.append((e[0] + y_start, e[1], e[2], e[3]))

        self._finalize_nuclei(
            all_nuc["x"], all_nuc["y"], all_nuc["r"],
            all_nuc["int"], all_nuc["elong"], all_nuc["angle"],
            nuc_type=all_nuc["type"], nuc_od=all_nuc["od"],
        )

    def _finalize_nuclei(self, nuc_x, nuc_y, nuc_r, nuc_int, nuc_elong, nuc_angle,
                         nuc_type=None, nuc_od=None):
        """Convert nuclei lists to arrays and apply grade-dependent mitoses & lymphocytes."""
        self._nuclei_x = np.array(nuc_x, dtype=np.float32)
        self._nuclei_y = np.array(nuc_y, dtype=np.float32)
        self._nuclei_r = np.array(nuc_r, dtype=np.float32)
        self._nuclei_intensity = np.array(nuc_int, dtype=np.float32)
        self._nuclei_elongation = np.array(nuc_elong, dtype=np.float32)
        self._nuclei_angle = np.array(nuc_angle, dtype=np.float32)
        n = len(self._nuclei_x)
        self._nuclei_type = np.zeros(n, dtype=np.int8) if nuc_type is None else np.array(nuc_type, dtype=np.int8)
        self._nuclei_od_h = np.full(n, 1.05, dtype=np.float32) if nuc_od is None else np.array(nuc_od, dtype=np.float32)

        gp = self._grade_profile

        # Mitotic figures (preferentially in epithelial cells)
        self._nuclei_mitotic = np.zeros(n, dtype=bool)
        if n > 0:
            epi_idx = np.where(self._nuclei_type == _NUC_EPITHELIAL)[0]
            pool = epi_idx if len(epi_idx) > 0 else np.arange(n)
            mf_lo, mf_hi = gp["mitotic_frac"]
            n_mitotic = max(0, int(round(len(pool) * float(self._rng.uniform(mf_lo, mf_hi)))))
            if n_mitotic > 0:
                mit_idx = self._rng.choice(pool, size=min(n_mitotic, len(pool)), replace=False)
                self._nuclei_mitotic[mit_idx] = True
                self._nuclei_intensity[mit_idx] = self._rng.uniform(22, 38, len(mit_idx)).astype(np.float32)
                self._nuclei_od_h[mit_idx] = self._rng.uniform(1.62, 1.92, len(mit_idx)).astype(np.float32)
                self._nuclei_r[mit_idx] *= 1.15

        # Lymphocyte infiltrate in stroma (periglandular clusters + scattered cells)
        lymph_frac = gp["lymphocyte_frac"]
        if lymph_frac > 0 and n > 0:
            n_lymph = max(0, int(round(min(n, 240) * lymph_frac)))
            lx, ly, lr, li, le, la, lt_arr, lod = [], [], [], [], [], [], [], []
            n_clusters = max(2, n_lymph // 12)
            clusters = []
            for _ in range(n_clusters * 15):
                if len(clusters) >= n_clusters:
                    break
                cx_c = float(self._rng.uniform(18, self.width - 18))
                cy_c = float(self._rng.uniform(18, self.height - 18))
                if self._inside_tissue(cx_c, cy_c) and not self._gland_point_inside(cx_c, cy_c, pad=3.0):
                    clusters.append((cx_c, cy_c))

            for _ in range(n_lymph * 6):
                if len(lx) >= n_lymph:
                    break
                if clusters and self._rng.random() < 0.65:
                    ccx, ccy = clusters[int(self._rng.integers(0, len(clusters)))]
                    x = ccx + float(self._rng.normal(0.0, 22.0))
                    y = ccy + float(self._rng.normal(0.0, 22.0))
                else:
                    x = float(self._rng.uniform(8, self.width - 8))
                    y = float(self._rng.uniform(8, self.height - 8))
                if not (4 <= x < self.width - 4 and 4 <= y < self.height - 4):
                    continue
                if not self._inside_tissue(x, y):
                    continue
                if self._gland_point_inside(x, y, pad=2.0):
                    continue
                if any(np.hypot(x - vx, y - vy) < vr + 1.5 for vx, vy, vr in self._vessels):
                    continue
                if any(np.hypot(x - ax, y - ay) < ar - 1.0 for ax, ay, ar in self._adipocytes):
                    continue
                lx.append(x)
                ly.append(y)
                lr.append(float(self._rng.uniform(1.5, 2.2)))
                li.append(float(self._rng.uniform(24, 42)))
                le.append(float(self._rng.uniform(1.0, 1.22)))
                la.append(float(self._rng.uniform(0.0, np.pi)))
                lt_arr.append(_NUC_LYMPHOCYTE)
                lod.append(float(self._rng.uniform(1.22, 1.52)))

            if lx:
                self._nuclei_x = np.concatenate([self._nuclei_x, np.array(lx, dtype=np.float32)])
                self._nuclei_y = np.concatenate([self._nuclei_y, np.array(ly, dtype=np.float32)])
                self._nuclei_r = np.concatenate([self._nuclei_r, np.array(lr, dtype=np.float32)])
                self._nuclei_intensity = np.concatenate([self._nuclei_intensity, np.array(li, dtype=np.float32)])
                self._nuclei_elongation = np.concatenate([self._nuclei_elongation, np.array(le, dtype=np.float32)])
                self._nuclei_angle = np.concatenate([self._nuclei_angle, np.array(la, dtype=np.float32)])
                self._nuclei_mitotic = np.concatenate([self._nuclei_mitotic, np.zeros(len(lx), dtype=bool)])
                self._nuclei_type = np.concatenate([self._nuclei_type, np.array(lt_arr, dtype=np.int8)])
                self._nuclei_od_h = np.concatenate([self._nuclei_od_h, np.array(lod, dtype=np.float32)])
                self._n_lymphocytes = len(lx)
            else:
                self._n_lymphocytes = 0
        else:
            self._n_lymphocytes = 0

    def _add_stromal_infiltrate(self):
        """Add biologically realistic, flow-aligned stromal fibroblast and lamina
        propria nuclei in inter-structure spaces."""
        rng = np.random.default_rng(self._seed + 33333)
        w, h = self.width, self.height

        base_density = {
            "glandular":  0.00265,
            "epithelium": 0.00180,
            "connective": 0.00085,
            "adipose":    0.00028,
            "mixed":      0.00150,
        }.get(self.tissue_type, 0.00140)

        density = base_density * (1.0 + 0.14 * self.grade)
        target = int(round(density * w * h))
        if target <= 0:
            self._n_stromal_infiltrate = 0
            return

        occ = np.zeros((h, w), dtype=bool)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        for spec in self._gland_specs:
            dx = xx - spec["cx"]
            dy = yy - spec["cy"]
            cp, sp = np.cos(-spec["phi"]), np.sin(-spec["phi"])
            lx = dx * cp - dy * sp
            ly = dx * sp + dy * cp
            occ |= ((lx / (spec["a"] + 1.8)) ** 2 + (ly / (spec["b"] + 1.8)) ** 2 < 1.0)

        for cx, cy, r in self._adipocytes:
            occ |= (np.hypot(xx - cx, yy - cy) < r - 0.5)

        for vx, vy, vr in self._vessels:
            occ |= (np.hypot(xx - vx, yy - vy) < vr + 1.2)

        for yb, th, x0_e, x1_e in self._epithelia:
            wave = 6.0 * np.sin(2.0 * np.pi * xx / 180.0 + yb * 0.05)
            occ |= ((np.abs(yy - (yb + wave)) < th * 0.52) & (xx >= x0_e) & (xx <= x1_e))

        occ_pad = 3 if self.tissue_type == "glandular" else 5
        for ex, ey in zip(self._nuclei_x, self._nuclei_y):
            ix, iy = int(ex), int(ey)
            if 0 <= ix < w and 0 <= iy < h:
                occ[max(0, iy - occ_pad):min(h, iy + occ_pad + 1), max(0, ix - occ_pad):min(w, ix + occ_pad + 1)] = True

        margin = 4
        cand_x = rng.uniform(margin, w - margin, target * 7)
        cand_y = rng.uniform(margin, h - margin, target * 7)

        min_sep = 4 if self.tissue_type == "glandular" else 6
        new_x, new_y = [], []
        for cx, cy in zip(cand_x, cand_y):
            if len(new_x) >= target:
                break
            ix, iy = int(cx), int(cy)
            if occ[iy, ix] or not self._inside_tissue(cx, cy):
                continue
            new_x.append(cx)
            new_y.append(cy)
            occ[max(0, iy - min_sep):min(h, iy + min_sep + 1), max(0, ix - min_sep):min(w, ix + min_sep + 1)] = True

        if not new_x:
            self._n_stromal_infiltrate = 0
            return

        new_x = np.array(new_x, dtype=np.float32)
        new_y = np.array(new_y, dtype=np.float32)
        n = len(new_x)

        # In colonic/glandular lamina propria, ~62% of interstitial cells are round/ovoid
        # lymphocytes & plasma cells, ~38% are flow-aligned fibroblasts & myofibroblasts!
        fib_prob = 0.38 if self.tissue_type == "glandular" else 0.72
        if self.tissue_type == "glandular" and self.grade >= 2:
            fib_prob = 0.52  # desmoplastic reaction adds plump myofibroblasts alongside TILs
        ct = rng.random(n)
        fib_mask = ct < fib_prob
        round_mask = ~fib_mask

        nuc_r = np.empty(n, dtype=np.float32)
        nuc_int = np.empty(n, dtype=np.float32)
        nuc_elong = np.empty(n, dtype=np.float32)
        nuc_type = np.empty(n, dtype=np.int8)
        nuc_od = np.empty(n, dtype=np.float32)

        nf = int(fib_mask.sum())
        nr = int(round_mask.sum())

        nuc_r[fib_mask] = rng.uniform(1.3, 2.05, nf)
        nuc_elong[fib_mask] = rng.uniform(2.1, 3.6, nf)
        nuc_int[fib_mask] = rng.uniform(44, 72, nf)
        nuc_type[fib_mask] = _NUC_FIBROBLAST
        nuc_od[fib_mask] = rng.uniform(0.95, 1.32, nf)

        nuc_r[round_mask] = rng.uniform(1.65, 2.55, nr)
        nuc_elong[round_mask] = rng.uniform(1.0, 1.35, nr)
        nuc_int[round_mask] = rng.uniform(24, 48, nr)
        nuc_type[round_mask] = _NUC_LYMPHOCYTE
        nuc_od[round_mask] = rng.uniform(1.22, 1.65, nr)

        nuc_angle = rng.uniform(0.0, np.pi, n).astype(np.float32)
        if self._flow_angle is not None and nf > 0:
            ix = np.clip(new_x[fib_mask].astype(np.int32), 0, w - 1)
            iy = np.clip(new_y[fib_mask].astype(np.int32), 0, h - 1)
            nuc_angle[fib_mask] = (
                self._flow_angle[iy, ix] + rng.normal(0.0, 0.14, nf).astype(np.float32)
            )

        self._nuclei_x = np.concatenate([self._nuclei_x, new_x])
        self._nuclei_y = np.concatenate([self._nuclei_y, new_y])
        self._nuclei_r = np.concatenate([self._nuclei_r, nuc_r])
        self._nuclei_intensity = np.concatenate([self._nuclei_intensity, nuc_int])
        self._nuclei_elongation = np.concatenate([self._nuclei_elongation, nuc_elong])
        self._nuclei_angle = np.concatenate([self._nuclei_angle, nuc_angle])
        self._nuclei_mitotic = np.concatenate([self._nuclei_mitotic, np.zeros(n, dtype=bool)])
        self._nuclei_type = np.concatenate([self._nuclei_type, nuc_type])
        self._nuclei_od_h = np.concatenate([self._nuclei_od_h, nuc_od])
        self._n_stromal_infiltrate = n

    def _generate_necrosis(self):
        """Generate subtle irregular coagulative necrosis zones for high-grade tumours."""
        nf = self._grade_profile["necrosis_frac"]
        if nf <= 0:
            return
        rng = self._rng
        w, h = self.width, self.height
        target_area = w * h * nf
        placed_area = 0.0

        for _ in range(35):
            if placed_area >= target_area:
                break
            cx = float(rng.uniform(40, w - 40))
            cy = float(rng.uniform(40, h - 40))
            if not self._inside_tissue(cx, cy):
                continue
            if self._gland_point_inside(cx, cy, pad=10.0):
                continue
            rx = float(rng.uniform(22, 42))
            ry = float(rng.uniform(16, 34))
            angle = float(rng.uniform(0.0, np.pi))
            self._necrosis_patches.append((cx, cy, rx, ry, angle))
            placed_area += np.pi * rx * ry

    # ──────────────────────────────────────────────────────────────────────
    # Beer-Lambert Optical-Density Field Rendering (OD_H, OD_E)
    # ──────────────────────────────────────────────────────────────────────

    def _generate_wavy_collagen_lic(self) -> tuple[np.ndarray, np.ndarray]:
        """Generate silky wavy directional collagen fiber OD_E fields via fast
        2-pass flow-aligned Line Integral Convolution (LIC).

        Computed at 768x768 (or <= iw) for crisp fibrillar flow in ~35 ms.
        """
        iw, ih = self._iw, self._ih
        lw = min(768, iw)
        lh = min(768, ih)
        rng = np.random.default_rng(self._seed + 8800)

        ang_w = self._flow_angle
        c2 = cv2.resize(np.cos(2.0 * ang_w), (lw, lh), interpolation=cv2.INTER_LINEAR)
        s2 = cv2.resize(np.sin(2.0 * ang_w), (lw, lh), interpolation=cv2.INTER_LINEAR)
        ang = 0.5 * np.arctan2(s2, c2)

        # Microscopic collagen crimp (gentle periodic waviness along bundles)
        yy, xx = np.mgrid[0:lh, 0:lw].astype(np.float32)
        crimp_freq = 2.0 * np.pi / max(16.0, lw / 36.0)
        crimp_amp = [0.24, 0.18, 0.12, 0.08][self.grade]
        phase = xx * np.cos(ang) + yy * np.sin(ang)
        ang_wavy = ang + crimp_amp * np.sin(crimp_freq * phase)

        vx = np.cos(ang_wavy).astype(np.float32)
        vy = np.sin(ang_wavy).astype(np.float32)

        # Multi-scale fibrous noise (broad bundles + crisp fine collagen fibrils)
        coarse_n = rng.normal(0.0, 1.0, (lh // 2, lw // 2)).astype(np.float32)
        coarse_n = cv2.GaussianBlur(coarse_n, (0, 0), 0.85)
        coarse_n = cv2.resize(coarse_n, (lw, lh), interpolation=cv2.INTER_LINEAR)

        fine_n = rng.normal(0.0, 1.0, (lh, lw)).astype(np.float32)
        fine_n = cv2.GaussianBlur(fine_n, (0, 0), 0.40)
        field = 0.48 * coarse_n + 0.52 * fine_n

        def _lic_pass(src: np.ndarray, n_steps: int, step_px: float) -> np.ndarray:
            acc = src.copy()
            w_sum = 1.0
            for sign in (-1.0, 1.0):
                px = xx.copy()
                py = yy.copy()
                for st in range(1, n_steps + 1):
                    px = np.clip(px + sign * step_px * vx, 0.0, lw - 1.001)
                    py = np.clip(py + sign * step_px * vy, 0.0, lh - 1.001)
                    sampled = cv2.remap(
                        src, px, py,
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT,
                    )
                    wt = 1.0 - 0.45 * (st / (n_steps + 1))
                    acc += wt * sampled
                    w_sum += wt
            return acc / w_sum

        lic1 = _lic_pass(field, n_steps=4, step_px=1.5)
        lic2 = _lic_pass(lic1, n_steps=4, step_px=2.8)

        lic_norm = (lic2 - float(lic2.mean())) / (float(lic2.std()) + 1e-6)
        wisp_norm = (lic1 - float(lic1.mean())) / (float(lic1.std()) + 1e-6)
        combined = 0.54 * lic_norm + 0.46 * wisp_norm

        if (lw, lh) != (iw, ih):
            combined = cv2.resize(combined, (iw, ih), interpolation=cv2.INTER_CUBIC)
            lic_norm = cv2.resize(lic_norm, (iw, ih), interpolation=cv2.INTER_CUBIC)

        return combined.astype(np.float32), lic_norm.astype(np.float32)

    def _paint_stroma_od(self, od_h: np.ndarray, od_e: np.ndarray):
        """Initialize continuous wavy fibrous eosinophilic stroma optical density."""
        iw, ih = self._iw, self._ih
        rng = np.random.default_rng(self._seed + 8810)

        fib_detail, fib_bundle = self._generate_wavy_collagen_lic()

        desmo = self._grade_profile["desmoplasia"]
        if self.tissue_type == "connective":
            base_e = 0.36 + 0.08 * desmo
            bundle_amp = 0.14
            cleft_thresh = -0.95
        elif self.tissue_type == "adipose":
            base_e = 0.30
            bundle_amp = 0.10
            cleft_thresh = -1.05
        else:
            # Lamina propria is slightly looser, mottled pink-lilac ground substance
            # becoming denser and more fibrous with desmoplasia in grades 2-3
            base_e = 0.28 + 0.11 * desmo
            bundle_amp = 0.095 + 0.055 * desmo
            cleft_thresh = -0.92 - 0.12 * desmo

        # Rich continuous wavy pink collagen bundles + delicate interstitial ground clefts
        stroma_e = base_e + bundle_amp * fib_detail

        # Hairline pale tissue-cleft spaces between collagen ribbons
        cleft = np.clip((cleft_thresh - fib_bundle) / 0.72, 0.0, 1.0)
        stroma_e -= cleft * (0.15 - 0.03 * desmo)

        # Gentle macro staining thickness variation + myxoid/cellular ground mottling
        macro = rng.normal(0.0, 0.042, (max(4, self.height // 20), max(4, self.width // 20))).astype(np.float32)
        macro = cv2.GaussianBlur(macro, (0, 0), 1.1)
        macro = cv2.resize(macro, (iw, ih), interpolation=cv2.INTER_CUBIC)
        stroma_e += macro

        # Subtle patchy basophilic/myxoid lamina propria haze (stronger in reactive desmoplasia)
        myx = rng.normal(0.0, 1.0, (max(4, self.height // 16), max(4, self.width // 16))).astype(np.float32)
        myx = cv2.GaussianBlur(myx, (0, 0), 1.0)
        myx = cv2.resize(myx, (iw, ih), interpolation=cv2.INTER_CUBIC)
        stroma_h = np.clip(
            0.038 + 0.014 * fib_bundle + 0.025 * desmo + 0.022 * np.clip(myx, 0.0, 1.5),
            0.008,
            0.14,
        )

        od_e[:, :] = np.clip(stroma_e, 0.03, 0.85)
        od_h[:, :] = stroma_h

    def _paint_epithelia_od(self, od_h: np.ndarray, od_e: np.ndarray):
        """Paint undulating columnar epithelial bands with basement membrane and mucin droplets."""
        if not self._epithelia:
            return
        s = self.internal_scale
        iw, ih = self._iw, self._ih

        for y_base, thickness, x_start, x_end in self._epithelia:
            x0 = max(0, self._s(x_start))
            x1 = min(iw, self._s(x_end))
            y0 = max(0, self._s(y_base - thickness * 0.85))
            y1 = min(ih, self._s(y_base + thickness * 0.85))
            if y1 <= y0 or x1 <= x0:
                continue

            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            wx = xx / s
            wy = yy / s
            wave = 6.0 * np.sin(2.0 * np.pi * wx / 180.0 + y_base * 0.05)
            v = (wy - (y_base + wave)) / (thickness * 0.5)

            in_band = np.clip((1.0 - np.abs(v)) / 0.08, 0.0, 1.0)
            if not np.any(in_band > 0):
                continue

            pitch = 9.0
            cell_phase = np.cos(2.0 * np.pi * wx / pitch)
            apical_zone = np.exp(-((v + 0.30) / 0.36) ** 2)
            mucin_drop = np.clip(cell_phase, 0.0, 1.0) ** 1.5 * apical_zone * self._grade_profile["mucin_frac"]

            cyto_e = 0.35 + 0.04 * np.sin(2.0 * np.pi * wx / pitch) - 0.26 * mucin_drop
            cyto_h = 0.12 + 0.045 * self.grade - 0.08 * mucin_drop

            bm = np.exp(-((v - 0.99) / 0.055) ** 2)
            brush = np.exp(-((v + 0.98) / 0.045) ** 2)

            od_e[y0:y1, x0:x1] = od_e[y0:y1, x0:x1] * (1.0 - in_band) + cyto_e * in_band + 0.30 * bm + 0.14 * brush
            od_h[y0:y1, x0:x1] = od_h[y0:y1, x0:x1] * (1.0 - in_band) + cyto_h * in_band + 0.03 * bm

            above = np.clip((-1.02 - v) / 0.10, 0.0, 1.0) * np.clip((v + 1.55) / 0.25, 0.0, 1.0)
            od_e[y0:y1, x0:x1] *= (1.0 - 0.86 * above)
            od_h[y0:y1, x0:x1] *= (1.0 - 0.90 * above)

    def _paint_glands_od(self, od_h: np.ndarray, od_e: np.ndarray):
        """Paint smooth polarized glandular acini/crypts with organic goblet mucin
        vacuoles, thin pink basement membrane, and clean/debris-filled lumens."""
        if not self._gland_specs:
            return
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        mucin_frac = self._grade_profile["mucin_frac"]

        for gi, spec in enumerate(self._gland_specs):
            grng = np.random.default_rng(spec["seed"])
            cx, cy = spec["cx"], spec["cy"]
            a, b, phi = spec["a"], spec["b"], spec["phi"]
            n_amp = spec["noise_amp"]
            ks_o, amps_o, ph_o = spec["ks_o"], spec["amps_o"], spec["phases_o"]
            n_cells = spec["n_cells"]
            lumens = spec["lumens"]

            pad = max(a, b) * (1.0 + n_amp) + 8.0
            x0 = max(0, int(np.floor((cx - pad) * s)))
            x1 = min(iw, int(np.ceil((cx + pad) * s)))
            y0 = max(0, int(np.floor((cy - pad) * s)))
            y1 = min(ih, int(np.ceil((cy + pad) * s)))
            if x1 <= x0 or y1 <= y0:
                continue

            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dx = xx / s - cx
            dy = yy / s - cy
            cp, sp = np.cos(-phi), np.sin(-phi)
            lx = dx * cp - dy * sp
            ly = dx * sp + dy * cp

            theta = np.arctan2(ly / max(b, 1.0), lx / max(a, 1.0))
            r_mod = 1.0 + n_amp * self._eval_harmonics(theta, ks_o, amps_o, ph_o)
            r_norm = np.hypot(lx / max(a, 1.0), ly / max(b, 1.0)) / np.maximum(r_mod, 0.35)

            px_w = max(0.015, 1.35 / (min(a, b) * s))
            gh, gw = y1 - y0, x1 - x0

            # 1. Partial subtle periglandular retraction cleft
            cleft_phase = float(grng.uniform(0.0, 2.0 * np.pi))
            cleft_ang_mask = np.clip(
                np.sin(theta + cleft_phase) + 0.35 * np.sin(2.0 * theta - cleft_phase) - 0.30,
                0.0, 1.0,
            )
            cleft_band = np.exp(-((r_norm - 1.03) / 0.022) ** 2) * cleft_ang_mask
            od_e[y0:y1, x0:x1] *= (1.0 - 0.55 * cleft_band)
            od_h[y0:y1, x0:x1] *= (1.0 - 0.45 * cleft_band)

            # 2. Epithelial compartment mask (richer amphophilic/basophilic crypt epithelium)
            gland_mask = np.clip((1.0 - r_norm) / (px_w * 2.0), 0.0, 1.0)

            base_cyto_e = float(grng.uniform(0.36, 0.44)) + 0.035 * self.grade
            base_cyto_h = float(grng.uniform(0.24, 0.32)) + 0.055 * self.grade

            c_noise = grng.normal(0.0, 0.045, (max(4, gh // 4), max(4, gw // 4))).astype(np.float32)
            c_noise = cv2.resize(c_noise, (gw, gh), interpolation=cv2.INTER_LINEAR)

            # Basal collar around packed nuclei is noticeably more basophilic than apical cytoplasm
            radial_grad = np.clip((r_norm - 0.30) / 0.70, 0.0, 1.0)
            basal_collar = np.clip((r_norm - 0.74) / 0.24, 0.0, 1.0)
            cyto_e = base_cyto_e * (0.88 + 0.26 * radial_grad) + c_noise
            cyto_h = base_cyto_h * (0.68 + 0.56 * radial_grad) + 0.16 * basal_collar + 0.45 * c_noise

            # Visible columnar intercellular septa radiating around the crypt wall
            if self.grade <= 1:
                phase_c = float(grng.uniform(0.0, 2.0 * np.pi))
                warp = 0.22 * np.sin(3.0 * theta + phase_c)
                septa = np.clip(-np.cos(n_cells * 0.5 * (theta + warp * 0.05) + phase_c), 0.0, 1.0) ** 3.2
                cyto_e += 0.085 * septa
                cyto_h += 0.075 * septa

            od_e[y0:y1, x0:x1] = od_e[y0:y1, x0:x1] * (1.0 - gland_mask) + cyto_e * gland_mask
            od_h[y0:y1, x0:x1] = od_h[y0:y1, x0:x1] * (1.0 - gland_mask) + cyto_h * gland_mask

            # 3. Tightly packed pale bluish-grey frothy goblet-cell mucin vacuoles
            #    (dominant hallmark of normal colonic crypts, depleted in dysplasia/carcinoma)
            if mucin_frac > 0.08 and len(lumens) == 1:
                inner_f = spec["inner_frac"]
                ca_g, sa_g = np.cos(phi), np.sin(phi)
                wall_span = max(6.0, (0.78 - inner_f) * min(a, b))
                # Primary goblet ring + secondary staggered inner ring on oblique elongated crypts
                n_gob = max(18, int(round(n_cells * 0.72)))
                for vi in range(n_gob):
                    if grng.random() > mucin_frac:
                        continue
                    v_th = 2.0 * np.pi * vi / n_gob + float(grng.normal(0.0, 0.09))
                    rm = 1.0 + n_amp * float(self._eval_harmonics(np.array([v_th], dtype=np.float32), ks_o, amps_o, ph_o)[0])
                    rf = inner_f + (0.78 - inner_f) * float(grng.uniform(0.36, 0.64))
                    vlx = rf * rm * a * np.cos(v_th)
                    vly = rf * rm * b * np.sin(v_th)
                    vwx = cx + vlx * ca_g - vly * sa_g
                    vwy = cy + vlx * sa_g + vly * ca_g
                    # Outward normal angle of ellipse
                    nx_loc = vlx / max(a * a, 1.0)
                    ny_loc = vly / max(b * b, 1.0)
                    rad_ang = float(np.arctan2(nx_loc * sa_g + ny_loc * ca_g, nx_loc * ca_g - ny_loc * sa_g))
                    vr_rad = float(grng.uniform(0.34, 0.49)) * wall_span
                    vr_tan = float(grng.uniform(2.8, 4.6))
                    self._stamp_mucin_vacuole_od(od_h, od_e, vwx, vwy, vr_rad, vr_tan, rad_ang, grng)

                # On elongated oblique crypt cuts, add frothy smaller tangential mucin droplets near the poles
                if a / max(b, 1.0) > 1.45 and self.grade == 0:
                    for pole_s in (-1.0, 1.0):
                        for _ in range(int(grng.integers(4, 9))):
                            u_p = pole_s * float(grng.uniform(0.46, 0.74))
                            v_p = float(grng.uniform(-0.34, 0.34))
                            if u_p * u_p + v_p * v_p > 0.62:
                                continue
                            vlx = u_p * a
                            vly = v_p * b
                            vwx = cx + vlx * ca_g - vly * sa_g
                            vwy = cy + vlx * sa_g + vly * ca_g
                            r_d = float(grng.uniform(2.6, 4.2))
                            self._stamp_mucin_vacuole_od(od_h, od_e, vwx, vwy, r_d * 1.15, r_d * 0.85, phi + float(grng.uniform(-0.6, 0.6)), grng)

            # 4. Distinct continuous thin pink basement membrane right at r_norm ≈ 0.995
            bm_width = max(0.015, 1.35 / min(a, b))
            bm = np.exp(-((r_norm - 0.995) / bm_width) ** 2)
            od_e[y0:y1, x0:x1] += (0.28 - 0.05 * self.grade) * bm
            od_h[y0:y1, x0:x1] += 0.035 * bm

            # 5. Lumens (clean bright white spaces + optional pale mucin / grade 2-3 dirty debris)
            for lum in lumens:
                du = lx - lum["u"] * a
                dv = ly - lum["v"] * b
                l_th = np.arctan2(dv / max(lum["rb"], 1.0), du / max(lum["ra"], 1.0))
                l_amp = min(0.30, n_amp * 1.5 + 0.06)
                l_mod = 1.0 + l_amp * self._eval_harmonics(l_th, lum["ks"], lum["amps"], lum["phases"])
                l_r = np.hypot(du / max(lum["ra"], 1.0), dv / max(lum["rb"], 1.0)) / np.maximum(l_mod, 0.35)

                l_px = max(0.03, 1.2 / (min(lum["ra"], lum["rb"]) * s))
                lumen_mask = np.clip((1.0 - l_r) / (l_px * 2.0), 0.0, 1.0) * gland_mask

                apical_rim = np.exp(-((l_r - 1.01) / max(0.05, l_px * 2.2)) ** 2) * gland_mask
                od_e[y0:y1, x0:x1] += 0.08 * apical_rim

                lum_e = np.full((gh, gw), 0.010, dtype=np.float32)
                lum_h = np.full((gh, gw), 0.003, dtype=np.float32)

                if lum["has_mucin"]:
                    wisp = grng.normal(0.0, 1.0, (max(4, gh // 8), max(4, gw // 8))).astype(np.float32)
                    wisp = cv2.GaussianBlur(wisp, (0, 0), 1.2)
                    wisp = cv2.resize(wisp, (gw, gh), interpolation=cv2.INTER_CUBIC)
                    cloud = np.clip(wisp * 0.65 + 0.10, 0.0, 1.0) * np.clip(1.0 - l_r, 0.0, 1.0)
                    lum_e += 0.085 * cloud
                    lum_h += 0.020 * cloud
                elif lum["has_debris"]:
                    deb = grng.normal(0.0, 1.0, (max(4, gh // 6), max(4, gw // 6))).astype(np.float32)
                    deb = cv2.GaussianBlur(deb, (0, 0), 1.0)
                    deb = cv2.resize(deb, (gw, gh), interpolation=cv2.INTER_CUBIC)
                    gran = grng.normal(0.0, 0.10, (max(4, gh // 2), max(4, gw // 2))).astype(np.float32)
                    gran = cv2.resize(gran, (gw, gh), interpolation=cv2.INTER_LINEAR)
                    blob = np.clip((deb + 0.10) * 1.05, 0.0, 1.0) * np.clip((0.90 - l_r) / 0.32, 0.0, 1.0)
                    lum_e += np.clip(blob * (0.36 + gran), 0.0, 0.72)
                    lum_h += np.clip(blob * 0.06, 0.0, 0.16)

                od_e[y0:y1, x0:x1] = od_e[y0:y1, x0:x1] * (1.0 - lumen_mask) + lum_e * lumen_mask
                od_h[y0:y1, x0:x1] = od_h[y0:y1, x0:x1] * (1.0 - lumen_mask) + lum_h * lumen_mask

                if lum["has_debris"]:
                    n_dots = int(grng.integers(4, 10))
                    cp2, sp2 = np.cos(phi), np.sin(phi)
                    for _ in range(n_dots):
                        da = float(grng.uniform(0.0, 2.0 * np.pi))
                        dr = float(np.sqrt(grng.uniform(0.0, 0.52)))
                        dlx = lum["u"] * a + dr * lum["ra"] * np.cos(da)
                        dly = lum["v"] * b + dr * lum["rb"] * np.sin(da)
                        dwx = cx + dlx * cp2 - dly * sp2
                        dwy = cy + dlx * sp2 + dly * cp2
                        dr_px = max(1, int(grng.uniform(0.55, 1.15) * s))
                        cv2.circle(od_h, (int(dwx * s), int(dwy * s)), dr_px, float(grng.uniform(0.80, 1.28)), -1, cv2.LINE_AA)

    def _stamp_mucin_vacuole_od(
        self, od_h: np.ndarray, od_e: np.ndarray,
        wx: float, wy: float, r_major: float, r_minor: float, angle: float,
        rng: np.random.Generator,
    ):
        """Stamp one translucent pale-lilac apical goblet-cell mucin droplet."""
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        pad = int(np.ceil(max(r_major, r_minor) * 1.25 * s)) + 2
        cx_i, cy_i = int(round(wx * s)), int(round(wy * s))
        x0, x1 = max(0, cx_i - pad), min(iw, cx_i + pad + 1)
        y0, y1 = max(0, cy_i - pad), min(ih, cy_i + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx = (xx - wx * s) / s
        dy = (yy - wy * s) / s
        ca, sa = np.cos(-angle), np.sin(-angle)
        u = (dx * ca - dy * sa) / max(r_major, 1.0)
        v = (dx * sa + dy * ca) / max(r_minor, 1.0)
        # Subtle teardrop taper (plumper toward lumen, narrower toward basal nucleus)
        taper = np.clip(1.0 - 0.18 * u, 0.72, 1.22)
        rho = np.hypot(u, v / taper)
        # Soft translucent pale bluish-lavender frothy goblet-cell mucin clearing
        vac = np.clip((1.0 - rho) / 0.20, 0.0, 1.0)
        rim = np.exp(-((rho - 0.96) / 0.11) ** 2)
        # Intestinal goblet mucin is weakly basophilic (blue-grey/pale-lavender, low eosin!)
        vac_e = float(rng.uniform(0.025, 0.065))
        vac_h = float(rng.uniform(0.115, 0.205))

        sub_e = od_e[y0:y1, x0:x1]
        sub_h = od_h[y0:y1, x0:x1]
        od_e[y0:y1, x0:x1] = sub_e * (1.0 - 0.86 * vac) + vac_e * (0.86 * vac) + 0.075 * rim
        od_h[y0:y1, x0:x1] = sub_h * (1.0 - 0.82 * vac) + vac_h * (0.82 * vac) + 0.065 * rim

    def _paint_adipocytes_od(self, od_h: np.ndarray, od_e: np.ndarray):
        """Paint packed clear adipocytes with thin eosinophilic walls and subtle septal vessels."""
        if not self._adipocytes:
            return
        s = self.internal_scale
        iw, ih = self._iw, self._ih

        # Track adipocyte interior so interstitial septa stay strictly outside lipid droplets
        for ai, (cx, cy, r) in enumerate(self._adipocytes):
            ks, amps, phs = self._harmonic_params(4, 30000 + ai)
            pad = r * 1.15 + 4.0
            x0 = max(0, int(np.floor((cx - pad) * s)))
            x1 = min(iw, int(np.ceil((cx + pad) * s)))
            y0 = max(0, int(np.floor((cy - pad) * s)))
            y1 = min(ih, int(np.ceil((cy + pad) * s)))
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dx = xx / s - cx
            dy = yy / s - cy
            th = np.arctan2(dy, dx)
            r_mod = 1.0 + 0.08 * self._eval_harmonics(th, ks, amps, phs)
            rn = np.hypot(dx, dy) / np.maximum(r * r_mod, 1.0)

            inner = np.clip((0.97 - rn) / 0.05, 0.0, 1.0)
            wall = np.exp(-((rn - 0.99) / 0.032) ** 2)

            od_e[y0:y1, x0:x1] = od_e[y0:y1, x0:x1] * (1.0 - inner) + 0.012 * inner + 0.38 * wall
            od_h[y0:y1, x0:x1] = od_h[y0:y1, x0:x1] * (1.0 - inner) + 0.004 * inner + 0.03 * wall

    def _paint_vessels_od(self, od_h: np.ndarray, od_e: np.ndarray):
        """Paint thin-walled capillaries/venules packed with cherry-pink erythrocytes."""
        if not self._vessel_specs:
            return
        s = self.internal_scale
        iw, ih = self._iw, self._ih

        for vi, vs in enumerate(self._vessel_specs):
            vrng = np.random.default_rng(self._seed + 70000 + vi)
            cx, cy = vs["cx"], vs["cy"]
            a, b, phi = vs["a"], vs["b"], vs["phi"]
            ks, amps, phs = self._harmonic_params(4, 20000 + vi)

            pad = max(a, b) * 1.25 + 6.0
            x0 = max(0, int(np.floor((cx - pad) * s)))
            x1 = min(iw, int(np.ceil((cx + pad) * s)))
            y0 = max(0, int(np.floor((cy - pad) * s)))
            y1 = min(ih, int(np.ceil((cy + pad) * s)))
            if x1 <= x0 or y1 <= y0:
                continue

            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dx = xx / s - cx
            dy = yy / s - cy
            cp, sp = np.cos(-phi), np.sin(-phi)
            lx = dx * cp - dy * sp
            ly = dx * sp + dy * cp
            th = np.arctan2(ly / max(b, 1.0), lx / max(a, 1.0))
            r_mod = 1.0 + 0.10 * self._eval_harmonics(th, ks, amps, phs)
            rn = np.hypot(lx / max(a, 1.0), ly / max(b, 1.0)) / np.maximum(r_mod, 0.4)

            lumen_m = np.clip((0.96 - rn) / 0.08, 0.0, 1.0)
            wall_m = np.exp(-((rn - 1.02) / 0.09) ** 2)

            od_e[y0:y1, x0:x1] = od_e[y0:y1, x0:x1] * (1.0 - lumen_m) + 0.065 * lumen_m + 0.28 * wall_m
            od_h[y0:y1, x0:x1] = od_h[y0:y1, x0:x1] * (1.0 - lumen_m) + 0.012 * lumen_m + 0.04 * wall_m

            rbc_r = float(vrng.uniform(2.3, 2.9))
            n_rbcs = max(5, int(np.pi * a * b / (rbc_r * rbc_r * 1.9)))
            placed = []
            cp2, sp2 = np.cos(phi), np.sin(phi)
            for _ in range(n_rbcs * 6):
                if len(placed) >= n_rbcs:
                    break
                ang_r = float(vrng.uniform(0.0, 2.0 * np.pi))
                rr = float(np.sqrt(vrng.uniform(0.0, 0.72)))
                rlx = rr * a * np.cos(ang_r)
                rly = rr * b * np.sin(ang_r)
                rwx = cx + rlx * cp2 - rly * sp2
                rwy = cy + rlx * sp2 + rly * cp2
                if any(np.hypot(rwx - px, rwy - py) < rbc_r * 1.15 for px, py in placed):
                    continue
                placed.append((rwx, rwy))
                self._stamp_rbc_od(od_h, od_e, rwx, rwy, rbc_r, vrng)

            n_endo = max(2, min(5, int(np.pi * (a + b) / 22.0)))
            for ei in range(n_endo):
                ea = 2.0 * np.pi * ei / n_endo + float(vrng.normal(0.0, 0.25))
                rm = 1.0 + 0.10 * float(self._eval_harmonics(np.array([ea], dtype=np.float32), ks, amps, phs)[0])
                elx = 1.02 * rm * a * np.cos(ea)
                ely = 1.02 * rm * b * np.sin(ea)
                ewx = cx + elx * cp2 - ely * sp2
                ewy = cy + elx * sp2 + ely * cp2
                tx_l = -a * np.sin(ea)
                ty_l = b * np.cos(ea)
                tx_w = tx_l * cp2 - ty_l * sp2
                ty_w = tx_l * sp2 + ty_l * cp2
                e_ang = float(np.arctan2(ty_w, tx_w))
                self._stamp_single_nucleus_od(
                    od_h, od_e, ewx, ewy,
                    wr=1.15, elong=3.2, angle=e_ang,
                    od_peak=1.15, ntype=_NUC_ENDOTHELIAL,
                    is_mitotic=False, seed_i=75000 + vi * 20 + ei,
                )

    def _stamp_rbc_od(self, od_h: np.ndarray, od_e: np.ndarray,
                      wx: float, wy: float, wr: float, rng: np.random.Generator):
        """Stamp a single cherry-pink biconcave erythrocyte into OD_E."""
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        rx = wr * float(rng.uniform(0.92, 1.15))
        ry = wr * float(rng.uniform(0.82, 1.05))
        ang = float(rng.uniform(0.0, np.pi))
        pad = int(np.ceil(max(rx, ry) * s)) + 2
        cx_i, cy_i = int(round(wx * s)), int(round(wy * s))
        x0, x1 = max(0, cx_i - pad), min(iw, cx_i + pad + 1)
        y0, y1 = max(0, cy_i - pad), min(ih, cy_i + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx = (xx - wx * s) / s
        dy = (yy - wy * s) / s
        ca, sa = np.cos(-ang), np.sin(-ang)
        u = (dx * ca - dy * sa) / max(rx, 0.5)
        v = (dy * ca + dx * sa) / max(ry, 0.5)
        rho = np.hypot(u, v)
        mask = np.clip((1.0 - rho) / 0.16, 0.0, 1.0)
        peak_e = float(rng.uniform(1.25, 1.52))
        biconcave = peak_e * (0.62 + 0.38 * np.exp(-((rho - 0.68) / 0.32) ** 2))
        od_e[y0:y1, x0:x1] = od_e[y0:y1, x0:x1] * (1.0 - mask) + biconcave * mask
        od_h[y0:y1, x0:x1] = od_h[y0:y1, x0:x1] * (1.0 - mask) + 0.02 * mask

    def _paint_necrosis_od(self, od_h: np.ndarray, od_e: np.ndarray):
        """Paint softly feathered amorphous eosinophilic coagulative necrosis."""
        if not self._necrosis_patches:
            return
        s = self.internal_scale
        iw, ih = self._iw, self._ih

        for ni, (cx, cy, rx, ry, angle) in enumerate(self._necrosis_patches):
            nrng = np.random.default_rng(self._seed + 80000 + ni)
            ks, amps, phs = self._harmonic_params(5, 80000 + ni)
            pad = max(rx, ry) * 1.45 + 6.0
            x0 = max(0, int(np.floor((cx - pad) * s)))
            x1 = min(iw, int(np.ceil((cx + pad) * s)))
            y0 = max(0, int(np.floor((cy - pad) * s)))
            y1 = min(ih, int(np.ceil((cy + pad) * s)))
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dx = xx / s - cx
            dy = yy / s - cy
            ca, sa = np.cos(-angle), np.sin(-angle)
            lx = dx * ca - dy * sa
            ly = dx * sa + dy * ca
            th = np.arctan2(ly / max(ry, 1.0), lx / max(rx, 1.0))
            rm = 1.0 + 0.25 * self._eval_harmonics(th, ks, amps, phs)
            rn = np.hypot(lx / max(rx, 1.0), ly / max(ry, 1.0)) / np.maximum(rm, 0.35)
            # Soft feathered irregular boundary (blends organically into stroma)
            mask = np.clip((1.0 - rn) / 0.38, 0.0, 1.0) ** 1.4

            gh, gw = y1 - y0, x1 - x0
            gran = nrng.normal(0.0, 0.08, (max(4, gh // 4), max(4, gw // 4))).astype(np.float32)
            gran = cv2.GaussianBlur(gran, (0, 0), 1.0)
            gran = cv2.resize(gran, (gw, gh), interpolation=cv2.INTER_LINEAR)
            nec_e = np.clip(0.54 + gran, 0.30, 0.78)
            nec_h = np.full((gh, gw), 0.04, dtype=np.float32)

            od_e[y0:y1, x0:x1] = od_e[y0:y1, x0:x1] * (1.0 - 0.75 * mask) + nec_e * (0.75 * mask)
            od_h[y0:y1, x0:x1] = od_h[y0:y1, x0:x1] * (1.0 - 0.65 * mask) + nec_h * (0.65 * mask)

            # Sparse fine nuclear dust (karyorrhexis)
            n_frag = max(3, int(np.pi * rx * ry / 140))
            ca2, sa2 = np.cos(angle), np.sin(angle)
            for _ in range(n_frag):
                fa = float(nrng.uniform(0.0, 2.0 * np.pi))
                fr = float(np.sqrt(nrng.uniform(0.0, 0.55)))
                flx = fr * rx * np.cos(fa)
                fly = fr * ry * np.sin(fa)
                fwx = cx + flx * ca2 - fly * sa2
                fwy = cy + flx * sa2 + fly * ca2
                fr_px = max(1, int(nrng.uniform(0.45, 0.95) * s))
                cv2.circle(od_h, (int(fwx * s), int(fwy * s)), fr_px, float(nrng.uniform(0.65, 1.05)), -1, cv2.LINE_AA)

    def _stamp_single_nucleus_od(
        self,
        od_h: np.ndarray,
        od_e: np.ndarray,
        wx: float,
        wy: float,
        wr: float,
        elong: float,
        angle: float,
        od_peak: float,
        ntype: int,
        is_mitotic: bool,
        seed_i: int,
    ):
        """Stamp one photorealistic chromatin-textured nucleus into OD_H & OD_E."""
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        crng = np.random.default_rng(self._seed + seed_i)

        r_minor = float(np.clip(wr, 1.0, 5.4))
        r_major = float(np.clip(wr * elong, r_minor, 9.2))

        pad = int(np.ceil(r_major * 1.28 * s)) + 2
        cx_i = int(round(wx * s))
        cy_i = int(round(wy * s))
        x0, x1 = max(0, cx_i - pad), min(iw, cx_i + pad + 1)
        y0, y1 = max(0, cy_i - pad), min(ih, cy_i + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return

        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx = (xx - wx * s) / s
        dy = (yy - wy * s) / s
        ca, sa = np.cos(-angle), np.sin(-angle)
        u = (dx * ca - dy * sa) / max(r_major, 0.5)
        v = (dx * sa + dy * ca) / max(r_minor, 0.5)

        if ntype in (_NUC_FIBROBLAST, _NUC_ENDOTHELIAL, _NUC_ADIPOCYTE):
            bend = float(crng.uniform(-0.18, 0.18))
            v_curved = v - bend * (u * u - 0.3)
            taper = np.maximum(0.32, 1.0 - 0.55 * np.minimum(u * u, 1.0))
            rho = np.hypot(u, v_curved / taper)
            aa = max(0.14, 0.9 / max(r_minor * s, 2.0))
            mask = np.clip((1.0 - rho) / aa, 0.0, 1.0)
            chrom = od_peak * (0.82 + 0.24 * np.exp(-((rho - 0.72) / 0.28) ** 2))
            nuc_h = chrom * mask
            od_h[y0:y1, x0:x1] = np.maximum(od_h[y0:y1, x0:x1], nuc_h)
            return

        ang_local = np.arctan2(v, u)
        p2 = float(crng.uniform(0.0, 2.0 * np.pi))
        p3 = float(crng.uniform(0.0, 2.0 * np.pi))
        amp_c = 0.05 if (ntype == _NUC_LYMPHOCYTE) else (0.06 + 0.025 * self.grade)
        r_mod = 1.0 + amp_c * (0.65 * np.sin(2.0 * ang_local + p2) + 0.35 * np.sin(3.0 * ang_local + p3))
        rho = np.hypot(u, v) / r_mod

        aa = max(0.11, 0.85 / max(r_minor * s, 2.0))
        mask = np.clip((1.0 - rho) / aa, 0.0, 1.0)

        if is_mitotic:
            halo = np.clip((1.25 - rho) / 0.25, 0.0, 1.0) * (1.0 - mask * 0.5)
            od_e[y0:y1, x0:x1] *= (1.0 - 0.30 * halo)
            arms = 0.55 + 0.45 * np.cos(float(crng.integers(4, 7)) * ang_local + p2)
            mit_core = np.clip((0.88 - rho * (0.85 + 0.35 * arms)) / 0.22, 0.0, 1.0)
            nuc_h = od_peak * (0.55 * mask + 0.62 * mit_core)
            od_h[y0:y1, x0:x1] = np.maximum(od_h[y0:y1, x0:x1], nuc_h)
            return

        if ntype == _NUC_LYMPHOCYTE:
            # Condensed dark-purple chromatin + subtle pale-pinkish plasmacytoid cytoplasmic halo
            chrom = od_peak * (0.82 + 0.26 * np.exp(-((rho - 0.76) / 0.22) ** 2))
            nuc_h = chrom * mask
            od_h[y0:y1, x0:x1] = np.maximum(od_h[y0:y1, x0:x1], nuc_h)
            cyto_halo = np.clip((1.42 - rho) / 0.45, 0.0, 1.0) * (1.0 - mask)
            od_e[y0:y1, x0:x1] += 0.065 * cyto_halo
            return

        # Epithelial nucleus: vesicular euchromatin interior + crisp nuclear membrane rim + clumps + nucleolus
        openness = 0.44 + 0.04 * self.grade
        rim = 0.54 * np.exp(-((rho - 0.87) / 0.13) ** 2)
        chrom = openness + rim

        n_clumps = int(crng.integers(3, 6))
        for _ in range(n_clumps):
            cu = float(crng.uniform(-0.58, 0.58))
            cv_c = float(crng.uniform(-0.58, 0.58))
            csig = float(crng.uniform(0.16, 0.30))
            camp = float(crng.uniform(0.18, 0.34))
            chrom += camp * np.exp(-((u - cu) ** 2 + (v - cv_c) ** 2) / (2.0 * csig * csig))

        has_nucleolus = (crng.random() < self._grade_profile["nucleolus_pct"]) and (r_minor >= 2.0)
        nuc_e_boost = None
        if has_nucleolus:
            nu = float(crng.normal(0.0, 0.22))
            nv = float(crng.normal(0.0, 0.22))
            nsig = 0.15 if self.grade <= 1 else 0.22
            n_dot = np.exp(-((u - nu) ** 2 + (v - nv) ** 2) / (2.0 * nsig * nsig))
            chrom += (0.48 if self.grade <= 1 else 0.65) * n_dot
            nuc_e_boost = (0.28 if self.grade <= 1 else 0.42) * n_dot * mask

        nuc_h = (od_peak * chrom) * mask
        sub_h = od_h[y0:y1, x0:x1]
        # Gentle overlap darkening preserves vesicular chromatin detail even in crowded glands
        od_h[y0:y1, x0:x1] = np.maximum(sub_h, nuc_h) + 0.06 * np.minimum(sub_h, nuc_h)
        if nuc_e_boost is not None:
            od_e[y0:y1, x0:x1] += nuc_e_boost

    def _paint_all_nuclei_od(self, od_h: np.ndarray, od_e: np.ndarray):
        """Stamp all generated nuclei into the optical-density fields."""
        for i in range(len(self._nuclei_x)):
            self._stamp_single_nucleus_od(
                od_h, od_e,
                wx=float(self._nuclei_x[i]),
                wy=float(self._nuclei_y[i]),
                wr=float(self._nuclei_r[i]),
                elong=float(self._nuclei_elongation[i]),
                angle=float(self._nuclei_angle[i]),
                od_peak=float(self._nuclei_od_h[i]),
                ntype=int(self._nuclei_type[i]),
                is_mitotic=bool(self._nuclei_mitotic[i]),
                seed_i=50000 + i,
            )

    def _apply_section_finishing_od(self, od_h: np.ndarray, od_e: np.ndarray):
        """Apply subtle staining-bath gradient, micro-texture, and large-world glass slide."""
        iw, ih = self._iw, self._ih
        grad_rng = np.random.default_rng(self._seed + 99000)

        ang = float(grad_rng.uniform(0.0, 2.0 * np.pi))
        gx = np.linspace(-0.5, 0.5, iw, dtype=np.float32) * np.cos(ang)
        gy = np.linspace(-0.5, 0.5, ih, dtype=np.float32) * np.sin(ang)
        g2d = gx[np.newaxis, :] + gy[:, np.newaxis]
        od_e *= (1.0 + 0.06 * g2d)
        od_h *= (1.0 + 0.04 * g2d)

        micro = grad_rng.normal(0.0, 0.013, (self.height, self.width)).astype(np.float32)
        if self.internal_scale > 1:
            micro = cv2.resize(micro, (iw, ih), interpolation=cv2.INTER_LINEAR)
        od_e = np.clip(od_e + micro, 0.0, _OD_LUT_MAX, out=od_e)
        od_h = np.clip(od_h, 0.0, _OD_LUT_MAX, out=od_h)

        if self._tissue_mask is not None:
            mask_int = cv2.resize(self._tissue_mask, (iw, ih), interpolation=cv2.INTER_LINEAR)
            glass = mask_int < 128
            od_h[glass] = 0.0
            od_e[glass] = 0.0

            dist = cv2.distanceTransform((mask_int >= 128).astype(np.uint8), cv2.DIST_L2, 5)
            edge_w = 14.0 * self.internal_scale
            edge = (dist > 0) & (dist < edge_w)
            if np.any(edge):
                boost = 1.0 + 0.22 * (1.0 - dist[edge] / edge_w)
                od_h[edge] *= boost
                od_e[edge] *= boost

    def _render_full(self):
        """Build cached (OD_H, OD_E) fields and pre-render all 3 Beer-Lambert RGB channels
        via exact LUT transmission multiplication (I_bf = I_0 * T_H * T_E)."""
        iw, ih = self._iw, self._ih
        od_h = np.zeros((ih, iw), dtype=np.float32)
        od_e = np.zeros((ih, iw), dtype=np.float32)

        self._paint_stroma_od(od_h, od_e)
        self._paint_epithelia_od(od_h, od_e)
        self._paint_adipocytes_od(od_h, od_e)
        self._paint_glands_od(od_h, od_e)
        self._paint_vessels_od(od_h, od_e)
        self._paint_necrosis_od(od_h, od_e)
        self._paint_all_nuclei_od(od_h, od_e)
        self._apply_section_finishing_od(od_h, od_e)

        self._od_h = od_h
        self._od_e = od_e

        # Fast exact Beer-Lambert LUT conversion for all 3 RGB channels
        idx_h = np.clip((od_h * _OD_LUT_SCALE).astype(np.int32), 0, _OD_LUT_N - 1)
        idx_e = np.clip((od_e * _OD_LUT_SCALE).astype(np.int32), 0, _OD_LUT_N - 1)

        th = _LUT_TH[idx_h]  # (ih, iw, 3) float32 in (0, 1]
        te = _LUT_TE[idx_e]  # (ih, iw, 3) float32 in (0, 1]

        self._nuc_full = np.clip(th * HE_I0, 0.0, 255.0).astype(np.uint8)
        self._eos_full = np.clip(te * HE_I0, 0.0, 255.0).astype(np.uint8)
        th *= te  # in-place product T_H * T_E = exp(-(OD_H*VEC_H + OD_E*VEC_E))
        th *= HE_I0
        self._bf_full = np.clip(th, 0.0, 255.0).astype(np.uint8)

    # ──────────────────────────────────────────────────────────────────────
    # SimulationBridge / Optics interface
    # ──────────────────────────────────────────────────────────────────────

    def _crop_od_fov(self, od_full: np.ndarray) -> np.ndarray:
        """Crop a 2D float32 optical-density map to the active viewport, padding glass with 0.0."""
        s = self.internal_scale
        ih, iw = od_full.shape[:2]
        out_w, out_h = self.viewport_width, self.viewport_height
        obj = self.current_objectiv

        fov_world = self._FOV_MAP.get(obj, min(512, self.width))
        fov_int = int(fov_world * s)

        cx_world = float(self.camera_offset[0] + self._drift_accumulator[0]) + out_w * 0.5
        cy_world = float(self.camera_offset[1] + self._drift_accumulator[1]) + out_h * 0.5
        x0 = int(round(cx_world * s)) - fov_int // 2
        y0 = int(round(cy_world * s)) - fov_int // 2
        x1 = x0 + fov_int
        y1 = y0 + fov_int

        if x0 >= 0 and y0 >= 0 and x1 <= iw and y1 <= ih:
            crop = od_full[y0:y1, x0:x1]
        else:
            crop = np.zeros((fov_int, fov_int), dtype=np.float32)
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(iw, x1), min(ih, y1)
            if sx1 > sx0 and sy1 > sy0:
                crop[sy0 - y0:sy0 - y0 + (sy1 - sy0), sx0 - x0:sx0 - x0 + (sx1 - sx0)] = od_full[sy0:sy1, sx0:sx1]

        if crop.shape[0] > out_h or crop.shape[1] > out_w:
            return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)
        if crop.shape[0] < out_h or crop.shape[1] < out_w:
            return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR).astype(np.float32, copy=False)
        return crop.astype(np.float32, copy=True)

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space OpticalPathField with Beer-Lambert H&E RGB absorption
        (for Brightfield) and physical unstained tissue OPD & scatter (for Phase/DIC/DF)."""
        key = (
            tuple(np.round(self.camera_offset + self._drift_accumulator, 3)),
            int(self.current_objectiv),
            self.viewport_width,
            self.viewport_height,
        )
        cached = self._tx_fields_cache
        if cached is not None and cached[0] == key:
            return cached[1]

        rgb = self._crop_fov(self._bf_full).astype(np.float32)
        od_h = self._crop_od_fov(self._od_h)
        od_e = self._crop_od_fov(self._od_e)

        bg_max = float(np.max(HE_I0))
        rgb_absorb = rgb_to_beer_lambert_absorb(rgb, bg_max)

        # Physical tissue optical relief: glandular epithelium + stromal collagen + dense nuclei
        opd = np.clip(np.float32(0.38) * od_e + np.float32(0.48) * od_h, 0.0, 1.25).astype(np.float32)
        absorb = np.clip(np.float32(0.12) * od_e + np.float32(0.18) * od_h, 0.0, 0.36).astype(np.float32)
        od_tot = od_e + np.float32(1.1) * od_h
        fine = np.abs(od_tot - cv2.GaussianBlur(od_tot, (0, 0), 1.8))
        # High-angle darkfield scatter comes from sharp refractive discontinuities (chromatin
        # clumps, basement membranes, RBC rims), not uniform bulk tissue absorption.
        scatter = np.clip(
            np.maximum(fine - np.float32(0.22), np.float32(0.0)) * np.float32(0.75),
            0.0,
            0.85,
        ).astype(np.float32)

        field = OpticalPathField(
            opd=opd,
            absorb=absorb,
            scatter=scatter,
            rgb_absorb=rgb_absorb,
            scale=float(self.current_objectiv) / 10.0,
        )
        self._tx_fields_cache = (key, field)
        return field

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render dark-background emission field from hematoxylin (mode 1) or eosin (mode 2) OD."""
        if mode_id == 1:
            return np.clip(self._crop_od_fov(self._od_h) * np.float32(165.0), 0.0, 245.0)
        if mode_id == 2:
            return np.clip(self._crop_od_fov(self._od_e) * np.float32(185.0), 0.0, 245.0)
        return np.zeros((self.viewport_height, self.viewport_width), dtype=np.float32)

    def _render_for_mode(self, mode):
        if mode == 1:
            return self._nuc_full
        if mode == 2:
            return self._eos_full
        return self._bf_full

    def _get_vignette_u8(self, h: int, w: int, ch: int) -> np.ndarray:
        """Cached Köhler illumination radial falloff quantized to uint8 (255 = 1.0)."""
        key = (h, w, ch)
        if key not in self._vignette_cache:
            cy, cx = h * 0.5, w * 0.5
            yy, xx = np.ogrid[:h, :w]
            r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (cx * cx + cy * cy)
            vig_u8 = np.clip(np.round((1.0 - self._vignette_strength * r2) * 255.0), 0, 255).astype(np.uint8)
            if ch > 1:
                vig_u8 = np.repeat(vig_u8[:, :, np.newaxis], ch, axis=2)
            self._vignette_cache[key] = vig_u8
        return self._vignette_cache[key]

    def _ensure_noise_tiles(self, h: int, w: int):
        """Ensure pre-generated 2x sensor noise tiles exist for fast SIMD per-frame noise."""
        th, tw = h * 2, w * 2
        if self._noise_pos is not None and self._noise_pos.shape[0] >= th and self._noise_pos.shape[1] >= tw:
            return
        g = self._sensor_rng.normal(0.0, 1.55, (th, tw)).astype(np.float32)
        pos = np.clip(np.round(np.maximum(g, 0.0)), 0, 255).astype(np.uint8)
        neg = np.clip(np.round(np.maximum(-g, 0.0)), 0, 255).astype(np.uint8)
        dark = np.clip(np.round(np.maximum(g * 0.35, 0.0)), 0, 255).astype(np.uint8)
        self._noise_pos = np.repeat(pos[:, :, np.newaxis], 3, axis=2)
        self._noise_neg = np.repeat(neg[:, :, np.newaxis], 3, axis=2)
        self._dark_pos = np.repeat(dark[:, :, np.newaxis], 3, axis=2)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Exact XY-pan FOV crop with clean brightfield glass padding outside slide bounds."""
        s = self.internal_scale
        ih, iw = full.shape[:2]
        out_w, out_h = self.viewport_width, self.viewport_height
        obj = self.current_objectiv

        fov_world = self._FOV_MAP.get(obj, min(512, self.width))
        fov_int = int(fov_world * s)

        cx_world = float(self.camera_offset[0] + self._drift_accumulator[0]) + out_w * 0.5
        cy_world = float(self.camera_offset[1] + self._drift_accumulator[1]) + out_h * 0.5
        x0 = int(round(cx_world * s)) - fov_int // 2
        y0 = int(round(cy_world * s)) - fov_int // 2
        x1 = x0 + fov_int
        y1 = y0 + fov_int

        if x0 >= 0 and y0 >= 0 and x1 <= iw and y1 <= ih:
            crop = full[y0:y1, x0:x1]
        else:
            bg = np.clip(HE_I0, 0, 255).astype(np.uint8)
            if full.ndim == 3:
                crop = np.broadcast_to(bg, (fov_int, fov_int, 3)).copy()
            else:
                crop = np.full((fov_int, fov_int), int(HE_I0.mean()), dtype=full.dtype)

            sx0 = max(0, x0)
            sy0 = max(0, y0)
            sx1 = min(iw, x1)
            sy1 = min(ih, y1)
            if sx1 > sx0 and sy1 > sy0:
                dx0 = sx0 - x0
                dy0 = sy0 - y0
                crop[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = full[sy0:sy1, sx0:sx1]

        if crop.shape[0] > out_h or crop.shape[1] > out_w:
            return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        if crop.shape[0] < out_h or crop.shape[1] < out_w:
            return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return crop.copy()

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Apply fast pyramid-accelerated Gaussian defocus from Z-stage offset."""
        dz = abs(self.focal_plane - self.tissue_z)
        half_dof = self._dof * 0.5
        if dz <= half_dof:
            return img
        sigma = min((dz - half_dof) * self._blur_scale_table.get(self.current_objectiv, 0.5), 30.0)
        if sigma < 0.3:
            return img
        return _fast_pyramid_blur(img, sigma)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float,
                        intensity: float) -> np.ndarray:
        """SIMD-accelerated Köhler vignette, linear exposure/intensity scaling,
        and subtle CMOS sensor noise (~0.25 ms per 512x512 RGB frame).

        Nominal brightfield exposure is 50 ms at intensity=1.0 -> gain=1.0.
        At intensity=0 (lamp off) or exposure=0, signal goes dark.
        """
        h, w = viewport.shape[:2]
        ch = viewport.shape[2] if viewport.ndim == 3 else 1
        gain = max(0.0, (float(exposure) / 50.0) * float(intensity))
        self._ensure_noise_tiles(h, w)
        oy = int(self._sensor_rng.integers(0, self._noise_pos.shape[0] - h + 1))
        ox = int(self._sensor_rng.integers(0, self._noise_pos.shape[1] - w + 1))

        if gain <= 1e-6:
            d = self._dark_pos[oy:oy + h, ox:ox + w]
            return d.copy() if ch == 3 else d[:, :, 0].copy()

        vig = self._get_vignette_u8(h, w, ch)
        out = cv2.multiply(viewport, vig, scale=gain / 255.0)

        pos = self._noise_pos[oy:oy + h, ox:ox + w]
        neg = self._noise_neg[oy:oy + h, ox:ox + w]
        if ch == 1:
            pos = pos[:, :, 0]
            neg = neg[:, :, 0]
        if gain >= 0.5:
            cv2.add(out, pos, dst=out)
            cv2.subtract(out, neg, dst=out)
        else:
            # Lower shot noise at dim exposure
            s_n = 0.4 + 0.6 * float(np.sqrt(gain))
            cv2.addWeighted(out, 1.0, pos, s_n, 0.0, dst=out)
            cv2.addWeighted(out, 1.0, neg, -s_n, 0.0, dst=out)
        return out

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Return true RGB uint8 output."""
        if viewport.ndim == 2:
            return np.stack([viewport, viewport, viewport], axis=-1)
        return viewport

    # ──────────────────────────────────────────────────────────────────────
    # Ground truth & morphometry APIs (preserved)
    # ──────────────────────────────────────────────────────────────────────

    def _visible_region_world(self):
        """Get visible region in world coordinates for current objective."""
        ox = int(self.camera_offset[0])
        oy = int(self.camera_offset[1])
        obj = self.current_objectiv
        cx = ox + self.viewport_width // 2
        cy = oy + self.viewport_height // 2
        fov = self._FOV_MAP.get(obj, min(512, self.width))
        half = fov // 2
        vx0 = cx - half
        vy0 = cy - half
        return vx0, vy0, fov, fov

    def get_ground_truth(self):
        """Return ground truth metrics for grading."""
        n_total = len(self._nuclei_x)
        n_stromal = getattr(self, "_n_stromal_infiltrate", 0)
        n_structured = n_total - n_stromal

        vx0, vy0, vw, vh = self._visible_region_world()
        visible = (
            (self._nuclei_x >= vx0)
            & (self._nuclei_x < vx0 + vw)
            & (self._nuclei_y >= vy0)
            & (self._nuclei_y < vy0 + vh)
        )
        n_visible = int(visible.sum())

        areas = np.pi * self._nuclei_r**2 * self._nuclei_elongation
        mean_area = float(areas.mean()) if n_total > 0 else 0.0

        n_mitotic = int(self._nuclei_mitotic.sum()) if len(self._nuclei_mitotic) > 0 else 0
        area_cv = float(areas.std() / max(areas.mean(), 1e-6)) if n_total > 1 else 0.0
        mitotic_index = n_mitotic / max(1, n_total)

        result = {
            "tissue_type": self.tissue_type,
            "grade": self.grade,
            "n_nuclei": n_structured,
            "n_nuclei_total": n_total,
            "n_stromal_infiltrate": n_stromal,
            "n_visible": n_visible,
            "n_mitotic": n_mitotic,
            "mitotic_index": round(mitotic_index, 4),
            "n_glands": len(self._glands),
            "n_vessels": len(self._vessels),
            "n_adipocytes": len(self._adipocytes),
            "n_epithelia": len(self._epithelia),
            "mean_nuclear_area_px": round(mean_area, 1),
            "nuclear_area_cv": round(area_cv, 3),
            "n_necrosis_patches": len(self._necrosis_patches),
            "n_lymphocytes": getattr(self, "_n_lymphocytes", 0),
        }

        if self._regions:
            result["regions"] = [
                (t, (int(b[0]), int(b[1]), int(b[2]), int(b[3])))
                for t, b in self._regions
            ]

        return result

    def get_nuclear_morphometry(self):
        """Return detailed nuclear morphometry for the current viewport."""
        vx0, vy0, vw, vh = self._visible_region_world()
        obj = self.current_objectiv
        zoom = {10: 1, 20: 2, 40: 4, 100: 8}.get(obj, 1)

        visible = (
            (self._nuclei_x >= vx0)
            & (self._nuclei_x < vx0 + vw)
            & (self._nuclei_y >= vy0)
            & (self._nuclei_y < vy0 + vh)
        )
        vis_idx = np.where(visible)[0]

        is_epithelial = (self._nuclei_type == _NUC_EPITHELIAL)

        world_areas = np.pi * self._nuclei_r**2 * self._nuclei_elongation
        rendered_areas = world_areas * (zoom**2)

        vis_areas = rendered_areas[vis_idx]
        vis_elong = self._nuclei_elongation[vis_idx]
        vis_epi = is_epithelial[vis_idx]
        vis_mitotic = self._nuclei_mitotic[vis_idx]

        n_vis = len(vis_idx)
        epi_mask = vis_epi
        stro_mask = ~vis_epi

        result = {
            "n_visible": n_vis,
            "objective": obj,
            "zoom": zoom,
            "mean_area_px": float(vis_areas.mean()) if n_vis > 0 else 0.0,
            "std_area_px": float(vis_areas.std()) if n_vis > 0 else 0.0,
            "mean_elongation": float(vis_elong.mean()) if n_vis > 0 else 0.0,
            "fraction_elongated": float((vis_elong > 1.5).sum() / n_vis) if n_vis > 0 else 0.0,
            "n_mitotic_visible": int(vis_mitotic.sum()),
            "n_epithelial": int(epi_mask.sum()),
            "n_stromal": int(stro_mask.sum()),
        }

        if epi_mask.sum() > 0:
            result["mean_area_epithelial"] = float(vis_areas[epi_mask].mean())
            result["mean_elong_epithelial"] = float(vis_elong[epi_mask].mean())
        if stro_mask.sum() > 0:
            result["mean_area_stromal"] = float(vis_areas[stro_mask].mean())
            result["mean_elong_stromal"] = float(vis_elong[stro_mask].mean())

        return result
