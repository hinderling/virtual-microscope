"""
BloodSmearSim — Photorealistic Wright-Giemsa peripheral blood smear simulation.

Simulates a Wright-Giemsa-stained peripheral blood smear with authentic 100x
oil-immersion hematology morphology and real optical / camera physics:
  - Red blood cells (RBCs): Beer-Lambert biconcave discs with crisp smooth
    translucent central pallor (~1/3 diameter), slight anisocytosis and
    anisochromia, organic contours, natural touching/overlapping pairs, and
    overlapping rouleaux coin-stacks.
  - Abnormal RBCs: crescentic sickle cells (drepanocytes), bullseye target cells
    (codocytes), hyperchromic microspherocytes, elliptocytes, schistocytes
    (helmet/triangular fragments), echinocytes (burr cells), polychromatophils,
    Howell-Jolly bodies, and basophilic stippling.
  - White blood cells (WBCs): segmented neutrophils (3-5 dark plum-violet lobes
    linked by delicate chromatin filaments + finely granulated pinkish-tan
    cytoplasm), lymphocytes (condensed clumped round dark-purple nucleus +
    textured robin's-egg sky-blue rim), monocytes (folded kidney-bean lacy
    violet nucleus + abundant slate-gray/blue cytoplasm + translucent pale
    vacuoles), eosinophils (bilobed plum-violet nucleus + tightly packed
    refractile coral-orange granules), and basophils (coarse dark indigo
    metachromatic granules overlying bilobed nucleus).
  - Platelets: irregular translucent pale-lavender hyalomere with central
    azurophilic violet granulomere dots, scattered individually and in loose
    clusters.
  - Optics: warm-white Köhler brightfield illumination with subtle plasma wash
    and uneven vignetting, objective-scaled PSF softness, real Z-focus defocus
    with fast pyramid blur, exact XY stage panning, linear
    ``(exposure / 50.0) * intensity`` scaling (dark read noise at
    ``intensity=0``), photon shot + read noise, and true RGB uint8 output.

Fast viewport-space rendering renders directly at the active objective's native
pixel scale (10x / 20x / 40x / 100x) with spatial culling and caching so both
initialization and ``snap_frame()`` run in a few milliseconds.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


def _fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for 2D or 3D float32 arrays (pyramid for large sigma)."""
    if sigma <= 0.25:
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


def _smooth_noise_field(
    rng: np.random.Generator, h: int, w: int, grid_size: int = 8
) -> np.ndarray:
    """Smooth zero-mean unit-variance 2D noise field of shape (h, w)."""
    g = max(3, min(grid_size, max(h, w)))
    coarse = rng.standard_normal((g, g)).astype(np.float32)
    field = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    std = float(field.std())
    if std > 1e-6:
        field = (field - float(field.mean())) / std
    return field


class BloodSmearSim(SimBase):
    """Peripheral blood smear simulation with photorealistic Wright-Giemsa rendering.

    Channels:
      - mode 0: Brightfield (Wright-Giemsa stain, true RGB)
      - mode 1: "nuclei-aid" — WBC nuclei fluorescence-style training aid
      - mode 2: "membrane-aid" — RBC morphology/membrane training aid
    """

    instrument_class: str = "compound_microscope"
    wellplate_supported: bool = False

    # Hematology-calibrated FOV map (world units across 512 px viewport).
    # RBC diameter ~11.6 world units =>
    #   100x (fov=100): ~59 px RBC (~8.7 across) — textbook 100x oil-immersion
    #   40x  (fov=180): ~33 px RBC (~15.5 across) — high-dry hematology scan
    #   20x  (fov=320): ~18.5 px RBC (~27.5 across) — medium scan
    #   10x  (fov=512): ~11.6 px RBC (~44 across) — low-power smear overview
    _FOV_MAP: dict = {100: 100, 40: 180, 20: 320}

    _RBC_UM: float = 7.5
    _RBC_WORLD_R: float = 5.8

    # WBC subtypes calibrated to real 100x oil-immersion Wright-Giemsa micrographs
    # (muted dusty Romanowsky plum-violet chromatin, translucent cytoplasm, soft dusty granules)
    WBC_TYPES = {
        "neutrophil": {
            "fraction": 0.60,
            "size_um": 13.8,
            "nucleus_lobes": (3, 5),
            "nucleus_rgb": (112, 62, 128),     # muted dusty Romanowsky plum-violet
            "cyto_rgb": (228, 204, 206),       # translucent pale warm rose-lilac
            "granule_rgb": (196, 154, 168),    # delicate sandy dusty pink-mauve granules
        },
        "lymphocyte": {
            "fraction": 0.28,
            "size_um": 9.5,
            "nucleus_lobes": (1, 1),
            "nucleus_rgb": (104, 54, 122),     # condensed clumped dusty plum-purple
            "cyto_rgb": (182, 184, 208),       # soft translucent pale periwinkle-lavender
            "granule_rgb": None,
        },
        "monocyte": {
            "fraction": 0.06,
            "size_um": 17.6,
            "nucleus_lobes": (1, 1),
            "nucleus_rgb": (130, 82, 144),     # lighter lacy dusty mauve-violet chromatin
            "cyto_rgb": (198, 192, 206),       # translucent smoky pale lilac-gray
            "granule_rgb": (176, 164, 184),    # subtle dusty ground-glass azurophilic texture
        },
        "eosinophil": {
            "fraction": 0.04,
            "size_um": 13.8,
            "nucleus_lobes": (2, 2),
            "nucleus_rgb": (114, 66, 134),     # muted plum-violet bilobed nucleus
            "cyto_rgb": (222, 188, 184),       # pale dusty rose-cream matrix
            "granule_rgb": (192, 128, 124),    # muted dusty rose-terracotta-coral granules
        },
        "basophil": {
            "fraction": 0.02,
            "size_um": 12.6,
            "nucleus_lobes": (2, 2),
            "nucleus_rgb": (128, 86, 146),     # paler dusty purple (partially veiled)
            "cyto_rgb": (206, 194, 208),       # soft pale misty lilac matrix
            "granule_rgb": (74, 48, 98),       # soft deep dusky plum-indigo granules
        },
    }

    RBC_MORPHOLOGIES = [
        "normal",
        "sickle",
        "target",
        "spherocyte",
        "elliptocyte",
        "schistocyte",
        "polychromatic",
        "howell_jolly",
        "basophilic_stippling",
        "echinocyte",
    ]

    BASELINE_POLYCHROMASIA = 0.010

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_rbc: int = 600,
        n_wbc: int = 12,
        n_platelets: int = 20,
        wbc_differential: dict = None,
        abnormal_rbc: dict = None,
        rouleaux_fraction: float = 0.0,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=world_size,
            height=world_size,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            seed=seed,
            internal_scale=internal_scale,
            fixed_dt=fixed_dt,
            auto_step=False,
            snaps_per_step=2,
            mode_map={
                ("mScarlet3(569/592)", "GREEN"): 1,   # nuclei-aid
                ("miRFP670(642/670)", "RED"): 2,       # membrane-aid
            },
        )

        self._seed = int(seed)
        self._dof_table = {10: 6.0, 20: 4.0, 40: 1.5, 100: 0.5}
        self._blur_scale_table = {10: 0.35, 20: 0.65, 40: 1.2, 100: 2.2}
        self._psf_table = {10: 0.35, 20: 0.45, 40: 0.58, 100: 0.80}

        self._noise_rng = np.random.default_rng(self._seed + 7777)

        self.n_rbc = int(n_rbc)
        self.n_wbc = int(n_wbc)
        self.n_platelets = int(n_platelets)

        if wbc_differential is not None:
            self._wbc_diff = dict(wbc_differential)
        else:
            self._wbc_diff = {k: v["fraction"] for k, v in self.WBC_TYPES.items()}

        self._abnormal_rbc = dict(abnormal_rbc) if abnormal_rbc else {}
        self._rouleaux_fraction = float(rouleaux_fraction)

        self.rgb_mode = True

        # Modular rig optics declarations (Wright-Giemsa BF RGB + unstained Phase/DIC/DF + aid channels)
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 182.0
        self._sample_fluorophores = [
            SampleFluorophore("nuclei_aid", 1, "mScarlet3"),
            SampleFluorophore("membrane_aid", 2, "miRFP670"),
        ]
        self._tx_fields_cache: tuple | None = None

        # Calibrated Wright-Giemsa optical palette (empirically matched to 100x micrographs)
        # Warm Köhler halogen creamy-ivory plasma background
        self._bg_color = np.array([245.0, 231.0, 215.0], dtype=np.float32)
        # Beer-Lambert hemoglobin optical absorption (delicate translucent dusty rose-peach):
        # Single RBC torus ~ (216, 178, 167), gentle central pallor ~ (237, 217, 203),
        # overlapping pair naturally darkens to dusky warm rose-taupe ~ (190, 141, 131).
        self._hb_alpha = np.array([0.126, 0.282, 0.278], dtype=np.float32)
        self._rbc_body = np.array([216.0, 178.0, 167.0], dtype=np.float32)
        self._rbc_pallor = np.array([237.0, 217.0, 203.0], dtype=np.float32)
        self._rbc_edge = np.array([196.0, 156.0, 147.0], dtype=np.float32)
        self._plt_color = np.array([162.0, 128.0, 178.0], dtype=np.float32)

        # Registered OpticalPipeline instances for SimBase hook compatibility
        p = OpticalPipeline(
            psf_sigma=0.5,
            noise={"photon_scale": 400, "read_noise": 2.0},
            vignette=0.06,
            rng_seed=self._seed + 999,
        )
        self._pipeline = {0: p, 1: p, 2: p}

        # World-locked subtle plasma wash + reusable fast micro-texture & sensor noise pool
        self._bg_wash = self._build_bg_wash()
        tex_rng = np.random.default_rng(self._seed + 42424)
        self._cell_tex_pool = _smooth_noise_field(tex_rng, 256, 256, grid_size=28)
        # Pre-generate reusable Gaussian noise pool (576x576x3) for <0.2ms per-frame sensor noise
        self._noise_pool = self._noise_rng.standard_normal(
            (viewport_height + 64, viewport_width + 64, 3), dtype=np.float32
        )

        # Reusable coordinate grid up to radius 140 px (avoids per-cell mgrid allocations)
        self._grid_max = 140
        g_lin = np.arange(-self._grid_max, self._grid_max + 1, dtype=np.float32)
        self._grid_x, self._grid_y = np.meshgrid(g_lin, g_lin)

        # Caches
        self._vignette_cache: dict[tuple[int, int], np.ndarray] = {}
        self._viewport_cache: dict[tuple, np.ndarray] = {}
        self._rbc_stamp_cache: dict[tuple, np.ndarray] = {}
        self._bf_full_cache: np.ndarray | None = None
        self._nuc_full_cache: np.ndarray | None = None
        self._mem_full_cache: np.ndarray | None = None

        self._generate_cells()

    # ── Lazy full-buffer properties (backwards compatibility) ────────────

    @property
    def _bf_full(self) -> np.ndarray:
        if self._bf_full_cache is None:
            self._bf_full_cache = self._render_full_buffer(0)
        return self._bf_full_cache

    @property
    def _nuc_full(self) -> np.ndarray:
        if self._nuc_full_cache is None:
            self._nuc_full_cache = self._render_full_buffer(1)
        return self._nuc_full_cache

    @property
    def _mem_full(self) -> np.ndarray:
        if self._mem_full_cache is None:
            self._mem_full_cache = self._render_full_buffer(2)
        return self._mem_full_cache

    def _invalidate_caches(self):
        self._viewport_cache.clear()
        self._rbc_stamp_cache.clear()
        self._bf_full_cache = None
        self._nuc_full_cache = None
        self._mem_full_cache = None

    def _local_grid(self, half: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (xs, ys) float32 meshgrid on [-half, half] using preallocated pool."""
        if half <= self._grid_max:
            c = self._grid_max
            return (
                self._grid_x[c - half : c + half + 1, c - half : c + half + 1],
                self._grid_y[c - half : c + half + 1, c - half : c + half + 1],
            )
        ys, xs = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
        return xs, ys

    def _build_bg_wash(self) -> np.ndarray:
        """World-locked subtle plasma / stain wash field (128x128 float32)."""
        rng = np.random.default_rng(self._seed + 31337)
        coarse = rng.standard_normal((14, 14)).astype(np.float32)
        med = rng.standard_normal((28, 28)).astype(np.float32)
        wash = (
            0.72 * cv2.resize(coarse, (128, 128), interpolation=cv2.INTER_CUBIC)
            + 0.28 * cv2.resize(med, (128, 128), interpolation=cv2.INTER_CUBIC)
        )
        std = float(wash.std())
        if std > 1e-6:
            wash = (wash - float(wash.mean())) / std
        return wash

    # ── Cell generation & monolayer packing ──────────────────────────────

    def _generate_cells(self):
        """Generate positions, sizes, and deterministic morphology params."""
        margin = 14.0
        w_eff = max(32.0, self.width - 2.0 * margin)

        # -- WBCs --
        wbc_types: list[str] = []
        remaining = self.n_wbc
        type_names = list(self._wbc_diff.keys())
        total_frac = sum(max(0.0, float(self._wbc_diff[k])) for k in type_names) or 1.0
        for i, name in enumerate(type_names):
            if i == len(type_names) - 1:
                count = remaining
            else:
                count = int(round((float(self._wbc_diff[name]) / total_frac) * self.n_wbc))
                count = min(count, remaining)
            wbc_types.extend([name] * count)
            remaining -= count

        self.rng.shuffle(wbc_types)
        self._wbc_types = wbc_types[: self.n_wbc]

        wbc_margin = min(margin + 16.0, self.width * 0.25)
        self._wbc_x = np.empty(self.n_wbc, dtype=np.float32)
        self._wbc_y = np.empty(self.n_wbc, dtype=np.float32)
        rbc_scale = self._RBC_WORLD_R / (self._RBC_UM / 2.0)
        self._wbc_radius = np.array(
            [
                (self.WBC_TYPES[t]["size_um"] / 2.0)
                * rbc_scale
                * float(self.rng.uniform(0.94, 1.06))
                for t in self._wbc_types
            ],
            dtype=np.float32,
        )
        self._wbc_seeds = self.rng.integers(1, 2**31 - 1, size=self.n_wbc, dtype=np.int64)

        for i in range(self.n_wbc):
            best_x = float(self.rng.uniform(wbc_margin, self.width - wbc_margin))
            best_y = float(self.rng.uniform(wbc_margin, self.height - wbc_margin))
            if i > 0:
                for _ in range(24):
                    cx = float(self.rng.uniform(wbc_margin, self.width - wbc_margin))
                    cy = float(self.rng.uniform(wbc_margin, self.height - wbc_margin))
                    d = np.hypot(self._wbc_x[:i] - cx, self._wbc_y[:i] - cy)
                    if np.all(d > (self._wbc_radius[:i] + self._wbc_radius[i]) * 1.8):
                        best_x, best_y = cx, cy
                        break
            self._wbc_x[i] = best_x
            self._wbc_y[i] = best_y

        # -- RBCs --
        if self.n_rbc > 0:
            grid_n = int(np.ceil(np.sqrt(self.n_rbc)))
            avg_spacing = w_eff / max(1.0, float(grid_n))
            xs = np.linspace(margin + avg_spacing * 0.5, self.width - margin - avg_spacing * 0.5, grid_n)
            ys = np.linspace(margin + avg_spacing * 0.5, self.height - margin - avg_spacing * 0.5, grid_n)
            gx, gy = np.meshgrid(xs, ys)
            gx, gy = gx.ravel(), gy.ravel()
            idx_all = self.rng.permutation(len(gx))[: self.n_rbc]
            self._rbc_x = (
                gx[idx_all] + self.rng.normal(0.0, avg_spacing * 0.48, self.n_rbc)
            ).astype(np.float32)
            self._rbc_y = (
                gy[idx_all] + self.rng.normal(0.0, avg_spacing * 0.48, self.n_rbc)
            ).astype(np.float32)
            np.clip(self._rbc_x, margin, self.width - margin, out=self._rbc_x)
            np.clip(self._rbc_y, margin, self.height - margin, out=self._rbc_y)
        else:
            self._rbc_x = np.zeros(0, dtype=np.float32)
            self._rbc_y = np.zeros(0, dtype=np.float32)

        self._rbc_radius = (
            self.rng.normal(self._RBC_WORLD_R, 0.46, self.n_rbc)
            .clip(4.4, 7.2)
            .astype(np.float32)
        )
        self._rbc_axis_ratio = self.rng.uniform(0.84, 0.99, self.n_rbc).astype(np.float32)
        self._rbc_tint = self.rng.normal(1.0, 0.085, self.n_rbc).clip(0.80, 1.24).astype(np.float32)
        self._rbc_hue_shift = self.rng.normal(0.0, 0.022, self.n_rbc).clip(-0.055, 0.055).astype(np.float32)
        self._rbc_angle = self.rng.uniform(0.0, np.pi, self.n_rbc).astype(np.float32)
        self._rbc_wobble_a2 = self.rng.uniform(0.022, 0.058, self.n_rbc).astype(np.float32)
        self._rbc_wobble_p2 = self.rng.uniform(0.0, 2.0 * np.pi, self.n_rbc).astype(np.float32)
        self._rbc_wobble_a3 = self.rng.uniform(0.014, 0.040, self.n_rbc).astype(np.float32)
        self._rbc_wobble_p3 = self.rng.uniform(0.0, 2.0 * np.pi, self.n_rbc).astype(np.float32)
        self._rbc_wobble_a4 = self.rng.uniform(0.006, 0.022, self.n_rbc).astype(np.float32)
        self._rbc_wobble_p4 = self.rng.uniform(0.0, 2.0 * np.pi, self.n_rbc).astype(np.float32)
        self._rbc_pallor_dx = self.rng.uniform(-0.10, 0.10, self.n_rbc).astype(np.float32)
        self._rbc_pallor_dy = self.rng.uniform(-0.10, 0.10, self.n_rbc).astype(np.float32)
        self._rbc_pallor_c0 = self.rng.uniform(0.14, 0.28, self.n_rbc).astype(np.float32)
        self._rbc_seeds = self.rng.integers(1, 2**31 - 1, size=self.n_rbc, dtype=np.int64)

        # Assign RBC morphologies
        self._rbc_morph = ["normal"] * self.n_rbc
        for morph, frac in self._abnormal_rbc.items():
            if morph in self.RBC_MORPHOLOGIES and frac > 0 and self.n_rbc > 0:
                n_abn = int(round(float(frac) * self.n_rbc))
                normal_avail = [i for i in range(self.n_rbc) if self._rbc_morph[i] == "normal"]
                if normal_avail and n_abn > 0:
                    chosen = self.rng.choice(
                        normal_avail, min(n_abn, len(normal_avail)), replace=False
                    )
                    for idx in chosen:
                        self._rbc_morph[int(idx)] = morph

        if "polychromatic" not in self._abnormal_rbc and self.n_rbc > 0:
            n_base = int(round(self.BASELINE_POLYCHROMASIA * self.n_rbc))
            normal_avail = [i for i in range(self.n_rbc) if self._rbc_morph[i] == "normal"]
            if n_base > 0 and len(normal_avail) >= n_base:
                chosen = self.rng.choice(normal_avail, n_base, replace=False)
                for idx in chosen:
                    self._rbc_morph[int(idx)] = "polychromatic"

        for i in range(self.n_rbc):
            m = self._rbc_morph[i]
            if m == "spherocyte":
                self._rbc_radius[i] *= 0.74
                self._rbc_axis_ratio[i] = float(self.rng.uniform(0.95, 1.0))
            elif m == "polychromatic":
                self._rbc_radius[i] *= 1.12
            elif m == "target":
                self._rbc_radius[i] *= 1.07
            elif m == "elliptocyte":
                self._rbc_radius[i] *= float(self.rng.uniform(1.22, 1.38))
                self._rbc_axis_ratio[i] = float(self.rng.uniform(0.44, 0.56))
            elif m == "schistocyte":
                self._rbc_radius[i] *= float(self.rng.uniform(0.76, 0.92))

        if self.n_rbc > 1:
            self._relax_monolayer(margin)

        # Rouleaux stacks
        self._rbc_in_rouleaux = np.zeros(self.n_rbc, dtype=bool)
        self._rouleaux_stacks = []
        if self._rouleaux_fraction > 0 and self.n_rbc >= 3:
            self._form_rouleaux(margin)

        non_rouleaux = np.where(~self._rbc_in_rouleaux)[0].tolist()
        rouleaux_ordered: list[int] = []
        for stack in self._rouleaux_stacks:
            rouleaux_ordered.extend(stack["indices"])
        self._rbc_draw_order = np.array(non_rouleaux + rouleaux_ordered, dtype=np.int32)

        # -- Platelets --
        self._plt_x = self.rng.uniform(margin, self.width - margin, self.n_platelets).astype(np.float32)
        self._plt_y = self.rng.uniform(margin, self.height - margin, self.n_platelets).astype(np.float32)
        self._plt_radius = self.rng.uniform(1.50, 2.40, self.n_platelets).astype(np.float32)
        self._plt_angle = self.rng.uniform(0.0, 2.0 * np.pi, self.n_platelets).astype(np.float32)
        self._plt_seeds = self.rng.integers(1, 2**31 - 1, size=self.n_platelets, dtype=np.int64)

        if self.n_platelets >= 3:
            n_clusters = max(1, self.n_platelets // 5)
            cluster_cx = self.rng.uniform(margin + 8, self.width - margin - 8, n_clusters)
            cluster_cy = self.rng.uniform(margin + 8, self.height - margin - 8, n_clusters)
            for i in range(self.n_platelets):
                if self.rng.random() < 0.40:
                    ci = int(self.rng.integers(0, n_clusters))
                    self._plt_x[i] = float(
                        np.clip(cluster_cx[ci] + self.rng.normal(0.0, 3.6), margin, self.width - margin)
                    )
                    self._plt_y[i] = float(
                        np.clip(cluster_cy[ci] + self.rng.normal(0.0, 3.6), margin, self.height - margin)
                    )

        # Keep platelets clear of WBC interiors
        if self.n_platelets > 0 and self.n_wbc > 0:
            for j in range(self.n_wbc):
                dx = self._plt_x - self._wbc_x[j]
                dy = self._plt_y - self._wbc_y[j]
                d = np.hypot(dx, dy)
                min_d = self._wbc_radius[j] + 3.2
                hit = d < min_d
                if np.any(hit):
                    ang = np.arctan2(dy[hit], dx[hit])
                    self._plt_x[hit] = np.clip(
                        self._wbc_x[j] + np.cos(ang) * min_d, margin, self.width - margin
                    )
                    self._plt_y[hit] = np.clip(
                        self._wbc_y[j] + np.sin(ang) * min_d, margin, self.height - margin
                    )

        self._invalidate_caches()

    def _relax_monolayer(self, margin: float):
        """Vectorized pairwise relaxation into a crisp monolayer with ~15% touching pairs."""
        max_r = float(np.max(self._rbc_radius)) * 2.2
        # ~85% separate cleanly (1.02-1.12), ~15% lightly kiss/overlap (0.82-0.94)
        kiss_mask = self.rng.random(self.n_rbc) < 0.16
        pair_allow = np.where(
            kiss_mask,
            self.rng.uniform(0.80, 0.94, self.n_rbc),
            self.rng.uniform(1.01, 1.12, self.n_rbc),
        ).astype(np.float32)

        for _ in range(7):
            pts = np.column_stack((self._rbc_x, self._rbc_y))
            tree = cKDTree(pts)
            pairs = tree.query_pairs(r=max_r, output_type="ndarray")
            if len(pairs) > 0:
                i0 = pairs[:, 0]
                i1 = pairs[:, 1]
                dx = self._rbc_x[i1] - self._rbc_x[i0]
                dy = self._rbc_y[i1] - self._rbc_y[i0]
                dist = np.hypot(dx, dy) + 1e-5
                target = (self._rbc_radius[i0] + self._rbc_radius[i1]) * (
                    0.5 * (pair_allow[i0] + pair_allow[i1])
                )
                overlap = target - dist
                mask = overlap > 0.0
                if np.any(mask):
                    push = (overlap[mask] * 0.45) / dist[mask]
                    px = dx[mask] * push
                    py = dy[mask] * push
                    np.add.at(self._rbc_x, i0[mask], -px)
                    np.add.at(self._rbc_y, i0[mask], -py)
                    np.add.at(self._rbc_x, i1[mask], px)
                    np.add.at(self._rbc_y, i1[mask], py)

            for j in range(self.n_wbc):
                dx = self._rbc_x - self._wbc_x[j]
                dy = self._rbc_y - self._wbc_y[j]
                dist = np.hypot(dx, dy) + 1e-5
                min_d = self._wbc_radius[j] + self._rbc_radius * 0.92
                mask = dist < min_d
                if np.any(mask):
                    push = (min_d[mask] - dist[mask]) * 0.80 / dist[mask]
                    self._rbc_x[mask] += dx[mask] * push
                    self._rbc_y[mask] += dy[mask] * push

            np.clip(self._rbc_x, margin, self.width - margin, out=self._rbc_x)
            np.clip(self._rbc_y, margin, self.height - margin, out=self._rbc_y)

    def _form_rouleaux(self, margin: float):
        """Arrange a fraction of normal RBCs into curved rouleaux coin-stacks."""
        n_in_rouleaux = int(self.n_rbc * self._rouleaux_fraction)
        if n_in_rouleaux < 3:
            return

        normal_idx = [i for i in range(self.n_rbc) if self._rbc_morph[i] == "normal"]
        n_available = min(n_in_rouleaux, len(normal_idx))
        if n_available < 3:
            return
        recruited = self.rng.choice(normal_idx, n_available, replace=False)

        stacks: list[list[int]] = []
        ptr = 0
        while ptr < len(recruited):
            remaining = len(recruited) - ptr
            if remaining < 3:
                break
            size = min(remaining, int(self.rng.integers(4, 7)))
            stacks.append([int(x) for x in recruited[ptr : ptr + size]])
            ptr += size

        for stack_idx in stacks:
            n = len(stack_idx)
            anchor = stack_idx[0]
            cx = float(self._rbc_x[anchor])
            cy = float(self._rbc_y[anchor])

            if self.n_wbc > 0:
                for _ in range(10):
                    d_wbc = np.hypot(self._wbc_x - cx, self._wbc_y - cy)
                    if np.all(d_wbc > self._wbc_radius + 16.0):
                        break
                    cx = float(self.rng.uniform(margin + 20, self.width - margin - 20))
                    cy = float(self.rng.uniform(margin + 20, self.height - margin - 20))

            angle = float(self.rng.uniform(0.0, np.pi))
            ca, sa = np.cos(angle), np.sin(angle)
            mean_r = float(np.mean(self._rbc_radius[stack_idx]))
            # Stacked coins: ~45% diameter step => ~55% overlap
            spacing = mean_r * 2.0 * 0.46
            curvature = float(self.rng.uniform(-0.035, 0.035))

            for j, cell_idx in enumerate(stack_idx):
                offset = (j - (n - 1) / 2.0) * spacing
                lat = float(self.rng.normal(0.0, 0.22)) + curvature * offset * offset
                nx = float(np.clip(cx + offset * ca - lat * sa, margin, self.width - margin))
                ny = float(np.clip(cy + offset * sa + lat * ca, margin, self.height - margin))
                self._rbc_x[cell_idx] = nx
                self._rbc_y[cell_idx] = ny
                self._rbc_in_rouleaux[cell_idx] = True
                self._rbc_angle[cell_idx] = (angle + np.pi / 2.0) % np.pi
                self._rbc_axis_ratio[cell_idx] = float(self.rng.uniform(0.76, 0.85))

            self._rouleaux_stacks.append({
                "indices": stack_idx,
                "center": (cx, cy),
                "angle_deg": float(np.degrees(angle)),
                "n_cells": n,
            })

    # ── Viewport coordinate mapping ──────────────────────────────────────

    def _viewport_world_bounds(self) -> tuple[float, float, float, float]:
        """Return (x0, y0, fov_world, scale_px_per_world) for active objective & stage."""
        obj = self.current_objectiv
        fov_world = float(self._FOV_MAP.get(obj, min(512, self.width)))
        out_w = float(self.viewport_width)
        scale = out_w / fov_world

        cx_world = float(self.camera_offset[0] + self._drift_accumulator[0]) + self.viewport_width * 0.5
        cy_world = float(self.camera_offset[1] + self._drift_accumulator[1]) + self.viewport_height * 0.5
        half = fov_world * 0.5
        x0 = cx_world - half
        y0 = cy_world - half
        return x0, y0, fov_world, scale

    # ── RBC Beer-Lambert transmittance rendering ─────────────────────────

    def _make_rbc_transmittance_patch(
        self,
        r_px: float,
        axis_ratio: float,
        angle: float,
        tint: float,
        a2: float = 0.032,
        p2: float = 0.0,
        a3: float = 0.022,
        p3: float = 0.0,
        a4: float = 0.012,
        p4: float = 0.0,
        pdx: float = 0.0,
        pdy: float = 0.0,
        pallor_c0: float = 0.26,
        hue_shift: float = 0.0,
        is_rouleaux: bool = False,
        morph: str = "normal",
        cell_seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """Compute RGB Beer-Lambert transmittance patch T in (0, 1] for an RBC.

        Returns (T_patch, alpha_mask_or_None, half_size).
        """
        pad_mult = 1.20 if morph == "echinocyte" else 1.14
        half = max(2, int(np.ceil(r_px * pad_mult)) + 2)
        size = 2 * half + 1
        xs, ys = self._local_grid(half)

        ca, sa = float(np.cos(-angle)), float(np.sin(-angle))
        xr = xs * ca - ys * sa
        yr = xs * sa + ys * ca

        a = max(1.2, float(r_px))
        b = max(1.0, a * float(axis_ratio))
        ux = xr / a
        uy = yr / b
        rad2 = ux * ux + uy * uy
        rad = np.sqrt(rad2)

        # Organic non-circular contour modulation (never a mathematical circle)
        if morph == "echinocyte":
            theta = np.arctan2(uy, ux)
            n_spic = 11 + (cell_seed % 5)
            phase = float((cell_seed % 628) * 0.01)
            phase2 = float(((cell_seed * 7) % 628) * 0.01)
            # Organically irregular, soft rounded crenations (never sharp comic gear teeth)
            env = 0.72 + 0.28 * np.cos(2.0 * theta + phase2)
            spic = (
                0.068 * env * np.cos(n_spic * theta + phase)
                + 0.026 * np.sin((n_spic + 3) * theta + phase2)
                + 0.018 * np.cos((n_spic - 2) * theta + p3)
            )
            contour = 1.0 + spic + a2 * np.cos(2.0 * theta + p2) + a3 * np.cos(3.0 * theta + p3)
        elif morph == "spherocyte":
            inv_r2 = 1.0 / np.maximum(rad2, 1e-4)
            c1 = ux / np.maximum(rad, 1e-3)
            s1 = uy / np.maximum(rad, 1e-3)
            c2 = (ux * ux - uy * uy) * inv_r2
            s2 = (2.0 * ux * uy) * inv_r2
            c3 = c2 * c1 - s2 * s1
            s3 = s2 * c1 + c2 * s1
            contour = (
                1.0
                + 0.018 * (c2 * float(np.cos(p2)) - s2 * float(np.sin(p2)))
                + 0.012 * (c3 * float(np.cos(p3)) - s3 * float(np.sin(p3)))
            )
        else:
            # Algebraic cos(2*theta), cos(3*theta), cos(4*theta) — fast & organic
            inv_r2 = 1.0 / np.maximum(rad2, 1e-4)
            c1 = ux / np.maximum(rad, 1e-3)
            s1 = uy / np.maximum(rad, 1e-3)
            c2 = (ux * ux - uy * uy) * inv_r2
            s2 = (2.0 * ux * uy) * inv_r2
            c3 = c2 * c1 - s2 * s1
            s3 = s2 * c1 + c2 * s1
            c4 = c2 * c2 - s2 * s2
            s4 = 2.0 * s2 * c2
            contour = (
                1.0
                + a2 * (c2 * float(np.cos(p2)) - s2 * float(np.sin(p2)))
                + a3 * (c3 * float(np.cos(p3)) - s3 * float(np.sin(p3)))
                + a4 * (c4 * float(np.cos(p4)) - s4 * float(np.sin(p4)))
            )

        t = rad / np.maximum(0.65, contour)
        aa_w = max(1.15 / a, 0.042)
        alpha_mask = np.clip((1.0 - t) / aa_w, 0.0, 1.0)
        # Smoothstep anti-aliasing for natural optical diffraction boundary
        alpha_mask = alpha_mask * alpha_mask * (3.0 - 2.0 * alpha_mask)
        inside = alpha_mask > 1e-4

        T = np.ones((size, size, 3), dtype=np.float32)
        if not np.any(inside):
            return T, (alpha_mask if is_rouleaux else None), half

        ti = np.clip(t[inside], 0.0, 1.0)
        ai = alpha_mask[inside]

        t_pal = np.hypot(ux[inside] - pdx, uy[inside] - pdy) / np.maximum(contour[inside], 0.5)
        t_pal = np.clip(t_pal, 0.0, 1.0)

        # Subtle per-cell warm/cool hemoglobin stain hue shift (natural anisochromia)
        hb_cell = self._hb_alpha + np.array([-hue_shift * 0.45, 0.0, hue_shift * 0.65], dtype=np.float32)

        if morph == "spherocyte":
            # Dense hyperchromic microspherocyte: smooth dome with zero central pallor
            thick = 1.52 * tint * np.sqrt(np.maximum(0.0, 1.0 - ti * ti * 0.80))
            thick = np.maximum(thick, 0.72 * tint) * ai
            hb = hb_cell
        elif morph == "target":
            # Authentic soft-transition codocyte (bell/target RBC, not harsh cartoon bullseye)
            outer_rim = np.exp(-((ti - 0.77) / 0.21) ** 2) * 1.02
            center_btn = np.exp(-((t_pal) / 0.28) ** 2) * 0.82
            base = 0.20 + 0.08 * (1.0 - ti * ti)
            thick = (base + outer_rim + center_btn) * tint * ai
            hb = hb_cell
        elif morph == "polychromatic":
            # Translucent young reticulocyte: genuine Beer-Lambert dusty mauve-lavender biconcave disc
            pallor_s = 1.0 / (1.0 + np.exp(-5.0 * (t_pal - 0.34)))
            rim_roll = np.power(np.maximum(0.0, 1.0 - np.power(ti, 4.0)), 0.30)
            thick = (0.58 + 0.44 * pallor_s) * rim_roll * tint * ai
            hb = np.array([0.215, 0.268, 0.190], dtype=np.float32)
        else:
            # Photorealistic Wright-Giemsa biconcave profile matched to real 100x micrographs:
            # Gentle gradual central pallor (no harsh white cutout), lush translucent rose-buff
            # hemoglobin rim, and delicate soft optical roll-off at cell margin.
            pallor_dip = 1.0 / (1.0 + np.exp(-7.6 * (t_pal - 0.38)))
            rim_roll = np.power(np.maximum(0.0, 1.0 - np.power(ti, 4.2)), 0.32)
            biconcave = (pallor_c0 + (1.08 - pallor_c0) * pallor_dip) * rim_roll
            rim_edge = 0.065 * np.exp(-((ti - 0.90) / 0.07) ** 2)
            thick = (biconcave + rim_edge) * tint * ai
            hb = hb_cell

        # Multi-scale subtle internal hemoglobin micro-mottling (high-mag realism)
        if a >= 10.0 and size <= 256:
            ox = int((cell_seed * 17) % (256 - size + 1))
            oy = int((cell_seed * 31) % (256 - size + 1))
            tex = self._cell_tex_pool[oy : oy + size, ox : ox + size][inside]
            thick = np.maximum(0.0, thick * (1.0 + 0.055 * tex))

        T_in = np.exp(-thick[:, None] * np.maximum(0.02, hb)[None, :])
        # Delicate bright Becke diffraction highlight just inside outer meniscus
        if a >= 10.0 and morph != "spherocyte":
            halo = 0.022 * np.exp(-((ti - 0.86) / 0.08) ** 2) * ai
            T_in = np.clip(T_in + halo[:, None], 0.05, 1.0)

        T[inside] = T_in
        return T, (alpha_mask if is_rouleaux else None), half

    def _make_sickle_transmittance_patch(
        self, r_px: float, angle: float, tint: float, cell_seed: int
    ) -> tuple[np.ndarray, int]:
        """Organic curved boat/crescent sickle cell (drepanocyte) Beer-Lambert patch."""
        rng_l = np.random.default_rng(cell_seed & 0xFFFFFFFF)
        elong = float(rng_l.uniform(1.48, 1.88))
        bend = float(rng_l.uniform(0.32, 0.62)) * (1.0 if rng_l.random() < 0.5 else -1.0)
        width_f = float(rng_l.uniform(0.32, 0.44))
        wob_p = float(rng_l.uniform(0.0, 6.28))

        half = max(3, int(np.ceil(r_px * (elong + 0.45))) + 2)
        size = 2 * half + 1
        xs, ys = self._local_grid(half)

        ca, sa = float(np.cos(-angle)), float(np.sin(-angle))
        xr = (xs * ca - ys * sa) / max(1.2, r_px)
        yr = (xs * sa + ys * ca) / max(1.2, r_px)

        u = xr / elong
        spine_y = bend * (u * u - 0.35) + 0.04 * np.sin(3.0 * u + wob_p)
        u_clip = np.clip(np.abs(u), 0.0, 1.0)
        local_w = width_f * np.power(np.maximum(0.0, 1.0 - u_clip * u_clip), 0.72)
        local_w = local_w * (1.0 + 0.10 * u + 0.06 * np.cos(4.0 * u + wob_p))

        dy = np.abs(yr - spine_y)
        valid_u = np.abs(u) < 1.0
        dist_norm = np.where(valid_u & (local_w > 1e-4), dy / np.maximum(local_w, 1e-4), 2.0)

        aa_w = max(1.15 / max(2.0, r_px * width_f), 0.095)
        alpha_mask = np.clip((1.0 - dist_norm) / aa_w, 0.0, 1.0)
        alpha_mask = alpha_mask * alpha_mask * (3.0 - 2.0 * alpha_mask)
        inside = alpha_mask > 1e-4

        T = np.ones((size, size, 3), dtype=np.float32)
        if not np.any(inside):
            return T, half

        dn = np.clip(dist_norm[inside], 0.0, 1.0)
        # Polymerized HbS with organic fold thickness variation (darker folded edge, softer middle)
        thick = (0.76 + 0.56 * np.sqrt(np.maximum(0.0, 1.0 - dn * dn)) + 0.14 * dn) * tint * alpha_mask[inside]
        if size <= 256:
            ox = int((cell_seed * 19) % (256 - size + 1))
            oy = int((cell_seed * 29) % (256 - size + 1))
            tex = self._cell_tex_pool[oy : oy + size, ox : ox + size][inside]
            thick = np.maximum(0.0, thick * (1.0 + 0.07 * tex))
        T[inside] = np.exp(-thick[:, None] * self._hb_alpha[None, :])
        return T, half

    def _make_schistocyte_transmittance_patch(
        self, r_px: float, angle: float, tint: float, cell_seed: int
    ) -> tuple[np.ndarray, int]:
        """Angular helmet / triangular fragmented RBC (schistocyte) transmittance patch."""
        rng_l = np.random.default_rng(cell_seed & 0xFFFFFFFF)
        variant = int(rng_l.integers(0, 2))  # 0 = helmet cell, 1 = triangular keratocyte
        half = max(3, int(np.ceil(r_px * 1.25)) + 2)
        size = 2 * half + 1
        xs, ys = self._local_grid(half)

        ca, sa = float(np.cos(-angle)), float(np.sin(-angle))
        xr = (xs * ca - ys * sa) / max(1.2, r_px)
        yr = (xs * sa + ys * ca) / max(1.2, r_px)
        th = np.arctan2(yr, xr)
        wob = 0.04 * np.cos(3.0 * th + float(rng_l.uniform(0, 6.28)))

        if variant == 0:
            # Helmet cell with eccentric bite & two soft-tipped horns
            r_body = np.hypot(xr * 0.95, yr * 1.05) + wob
            bite_ox = float(rng_l.uniform(0.54, 0.68))
            bite_oy = float(rng_l.uniform(-0.15, 0.15))
            bite_r = float(rng_l.uniform(0.50, 0.62))
            r_bite = np.hypot(xr - bite_ox, yr - bite_oy)
            sdf = np.maximum(r_body - 1.0, bite_r - r_bite)
        else:
            # Triangular/tricorn RBC fragment with scalloped torn edges
            d1 = np.hypot(xr - 1.02, yr - 0.58)
            d2 = np.hypot(xr + 1.02, yr - 0.58)
            d3 = np.hypot(xr, yr + 1.12)
            r_outer = np.hypot(xr, yr) + wob
            sdf = np.maximum.reduce([r_outer - 1.0, 0.54 - d1, 0.54 - d2, 0.50 - d3])

        aa_w = max(1.10 / max(2.0, r_px), 0.065)
        alpha_mask = np.clip(-sdf / aa_w, 0.0, 1.0)
        alpha_mask = alpha_mask * alpha_mask * (3.0 - 2.0 * alpha_mask)
        inside = alpha_mask > 1e-4

        T = np.ones((size, size, 3), dtype=np.float32)
        if not np.any(inside):
            return T, half

        thick = (0.86 + 0.36 * np.clip(-sdf[inside] * 2.0, 0.0, 1.0)) * tint * alpha_mask[inside]
        if size <= 256:
            ox = int((cell_seed * 23) % (256 - size + 1))
            oy = int((cell_seed * 37) % (256 - size + 1))
            tex = self._cell_tex_pool[oy : oy + size, ox : ox + size][inside]
            thick = np.maximum(0.0, thick * (1.0 + 0.06 * tex))
        T[inside] = np.exp(-thick[:, None] * self._hb_alpha[None, :])
        return T, half

    def _composite_rbc_patch(
        self,
        canvas: np.ndarray,
        cx_px: float,
        cy_px: float,
        T_patch: np.ndarray,
        half: int,
        rouleaux_alpha: np.ndarray | None = None,
    ):
        """Composite an RBC transmittance patch into the float32 RGB canvas."""
        h, w = canvas.shape[:2]
        ix = int(round(cx_px))
        iy = int(round(cy_px))
        y0 = iy - half
        x0 = ix - half
        sh, sw = T_patch.shape[:2]
        y1 = y0 + sh
        x1 = x0 + sw

        sy0 = max(0, -y0)
        sx0 = max(0, -x0)
        dy0 = max(0, y0)
        dx0 = max(0, x0)
        dy1 = min(h, y1)
        dx1 = min(w, x1)
        if dy1 <= dy0 or dx1 <= dx0:
            return
        sy1 = sy0 + (dy1 - dy0)
        sx1 = sx0 + (dx1 - dx0)

        T_roi = T_patch[sy0:sy1, sx0:sx1]
        dst = canvas[dy0:dy1, dx0:dx1]

        if rouleaux_alpha is None:
            dst *= T_roi
        else:
            # Rouleaux coin-stack optics: authentic translucent Beer-Lambert overlap
            # with gentle scattering of the upper coin
            a_roi = rouleaux_alpha[sy0:sy1, sx0:sx1, None]
            beer = dst * T_roi
            coin_top = self._bg_color[None, None, :] * T_roi
            blended = beer * 0.72 + coin_top * 0.28
            canvas[dy0:dy1, dx0:dx1] = dst * (1.0 - a_roi) + blended * a_roi

    def _paint_inclusions_viewport(
        self,
        canvas: np.ndarray,
        morph: str,
        cx_px: float,
        cy_px: float,
        r_px: float,
        cell_seed: int,
    ):
        """Paint soft optically-blended Howell-Jolly body or basophilic stippling."""
        h, w = canvas.shape[:2]
        rng_l = np.random.default_rng((cell_seed ^ 0x13579) & 0xFFFFFFFF)
        if morph == "howell_jolly":
            body_r = max(1.2, r_px * 0.13)
            ecc_d = float(rng_l.uniform(0.42, 0.64)) * r_px
            ecc_t = float(rng_l.uniform(0.0, 2.0 * np.pi))
            px = cx_px + np.cos(ecc_t) * ecc_d
            py = cy_px + np.sin(ecc_t) * ecc_d
            pad = int(np.ceil(body_r * 2.2)) + 1
            x0, x1 = max(0, int(px) - pad), min(w, int(px) + pad + 1)
            y0, y1 = max(0, int(py) - pad), min(h, int(py) + pad + 1)
            if x1 > x0 and y1 > y0:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                d = np.hypot(xx - px, yy - py)
                a = np.clip((body_r + 0.8 - d) / 1.5, 0.0, 1.0)
                a = (a * a * (3.0 - 2.0 * a) * 0.84)[:, :, None]
                col = np.array([98.0, 48.0, 118.0], dtype=np.float32)[None, None, :]
                canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - a) + col * a
        elif morph == "basophilic_stippling":
            n_specks = int(rng_l.integers(14, 24))
            speck_r = max(0.75, r_px * 0.040)
            max_rr = r_px * 0.76
            col = np.array([124.0, 88.0, 148.0], dtype=np.float32)
            for _ in range(n_specks):
                t = float(rng_l.uniform(0.0, 2.0 * np.pi))
                rr = max_rr * float(np.sqrt(rng_l.uniform(0.0, 1.0)))
                px = cx_px + np.cos(t) * rr
                py = cy_px + np.sin(t) * rr
                pad = max(1, int(np.ceil(speck_r * 2.0)))
                x0, x1 = max(0, int(px) - pad), min(w, int(px) + pad + 1)
                y0, y1 = max(0, int(py) - pad), min(h, int(py) + pad + 1)
                if x1 > x0 and y1 > y0:
                    yy, xx = np.ogrid[y0:y1, x0:x1]
                    d2 = (xx - px) ** 2 + (yy - py) ** 2
                    a = (np.exp(-0.5 * d2 / max(0.35, (speck_r * 0.72) ** 2)) * 0.62)[:, :, None]
                    canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1.0 - a) + col[None, None, :] * a

    # ── WBC morphology & Romanowsky chromatin rendering ──────────────────

    def _build_wbc_geometry(
        self, wtype: str, r_px: float, wbc_seed: int, half: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """Build deterministic organic cell mask, subtle rim mask, nuclear mask, metadata."""
        size = 2 * half + 1
        xs, ys = self._local_grid(half)
        rng_l = np.random.default_rng(wbc_seed & 0xFFFFFFFF)

        rad = np.hypot(xs, ys)
        theta = np.arctan2(ys, xs)
        ruffle = 0.075 if wtype == "monocyte" else 0.045
        contour = np.ones_like(rad)
        for k in (2, 3, 4, 5, 6):
            amp = float(rng_l.uniform(0.3, 1.0)) * ruffle / (k * 0.42)
            phi = float(rng_l.uniform(0.0, 2.0 * np.pi))
            contour += amp * np.cos(k * theta + phi)
        r_norm = rad / np.maximum(1.0, r_px * contour)
        aa = max(1.0 / max(2.0, r_px), 0.03)
        cell_alpha = np.clip((1.0 - r_norm) / aa, 0.0, 1.0)
        rim_mask = np.exp(-((r_norm - 0.96) / 0.04) ** 2) * cell_alpha

        nuc_mask = np.zeros((size, size), dtype=np.float32)
        meta: dict = {"rng": rng_l, "xs": xs, "ys": ys, "r_norm": r_norm}

        if wtype == "neutrophil":
            # 3-5 plump irregular organic lobes along a sinuous curved arc
            # linked by very delicate hair-thin curved chromatin strands.
            n_lobes = int(rng_l.integers(3, 6))
            arc_span = float(rng_l.uniform(1.25 * np.pi, 1.72 * np.pi))
            base_ang = float(rng_l.uniform(0.0, 2.0 * np.pi))
            ring_r = r_px * float(rng_l.uniform(0.35, 0.44))
            lobe_pts = []
            for j in range(n_lobes):
                frac = j / max(1, n_lobes - 1)
                ang = base_ang + (frac - 0.5) * arc_span + float(rng_l.uniform(-0.22, 0.22))
                rr = ring_r * float(rng_l.uniform(0.76, 1.12))
                lx = float(np.cos(ang) * rr)
                ly = float(np.sin(ang) * rr)
                lobe_pts.append((lx, ly))

                la = r_px * float(rng_l.uniform(0.26, 0.33))
                lb = r_px * float(rng_l.uniform(0.19, 0.25))
                lang = ang + np.pi / 2.0 + float(rng_l.uniform(-0.70, 0.70))
                ca, sa = float(np.cos(-lang)), float(np.sin(-lang))
                dx = xs - lx
                dy = ys - ly
                rx = (dx * ca - dy * sa) / max(1.0, la)
                ry = (dx * sa + dy * ca) / max(1.0, lb)
                lr = np.hypot(rx, ry)
                lth = np.arctan2(ry, rx)
                l_wob = (
                    1.0
                    + 0.13 * np.cos(2.0 * lth + float(rng_l.uniform(0, 6.28)))
                    + 0.09 * np.cos(3.0 * lth + float(rng_l.uniform(0, 6.28)))
                )
                l_alpha = np.clip((1.0 - lr / l_wob) / max(0.06, 1.2 / max(2.0, lb)), 0.0, 1.0)
                nuc_mask = np.maximum(nuc_mask, l_alpha)

            # Very delicate sinuous chromatin strands linking adjacent lobes
            fil_w = max(0.7, r_px * 0.022)
            fil_layer = np.zeros((size, size), dtype=np.float32)
            for j in range(len(lobe_pts) - 1):
                p0 = np.array(lobe_pts[j], dtype=np.float32)
                p2 = np.array(lobe_pts[j + 1], dtype=np.float32)
                mid = 0.5 * (p0 + p2)
                perp = np.array([-(p2[1] - p0[1]), p2[0] - p0[0]], dtype=np.float32)
                ctrl = mid * float(rng_l.uniform(0.82, 1.22)) + perp * float(rng_l.uniform(-0.22, 0.22))
                ts = np.linspace(0.0, 1.0, 14, dtype=np.float32)
                pts_curve = (
                    ((1.0 - ts) ** 2)[:, None] * p0
                    + (2.0 * (1.0 - ts) * ts)[:, None] * ctrl
                    + (ts**2)[:, None] * p2
                )
                pts_i = np.round(pts_curve + half).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(
                    fil_layer, [pts_i], False, 0.74, max(1, int(round(fil_w))), cv2.LINE_AA
                )
            nuc_mask = np.maximum(nuc_mask, fil_layer)
            meta["lobe_pts"] = lobe_pts

        elif wtype == "lymphocyte":
            # Large, slightly eccentric round-to-ovoid deeply condensed nucleus (~83% area)
            ecc_ang = float(rng_l.uniform(0.0, 2.0 * np.pi))
            ecc_d = r_px * float(rng_l.uniform(0.11, 0.16))
            nx = float(np.cos(ecc_ang) * ecc_d)
            ny = float(np.sin(ecc_ang) * ecc_d)
            na = r_px * float(rng_l.uniform(0.78, 0.84))
            nb = r_px * float(rng_l.uniform(0.74, 0.80))
            nang = ecc_ang + np.pi / 2.0
            ca, sa = float(np.cos(-nang)), float(np.sin(-nang))
            dx = xs - nx
            dy = ys - ny
            rx = (dx * ca - dy * sa) / max(1.0, na)
            ry = (dx * sa + dy * ca) / max(1.0, nb)
            lr = np.hypot(rx, ry)
            lth = np.arctan2(ry, rx)
            l_wob = (
                1.0
                + 0.04 * np.cos(2.0 * lth + float(rng_l.uniform(0, 6.28)))
                - 0.055 * np.maximum(0.0, -np.sin(lth))
            )
            nuc_mask = np.clip((1.0 - lr / l_wob) / max(0.04, 1.1 / max(2.0, nb)), 0.0, 1.0)
            meta["nuc_center"] = (nx, ny)

        elif wtype == "monocyte":
            # Authentic folded kidney-bean / U-horseshoe monocyte nucleus:
            # curved ribbon spine with rounded bulbous poles and a clean concave hilum!
            n_ang = float(rng_l.uniform(0.0, 2.0 * np.pi))
            ecc_d = r_px * float(rng_l.uniform(0.06, 0.14))
            nx = float(np.cos(n_ang) * ecc_d)
            ny = float(np.sin(n_ang) * ecc_d)
            ca, sa = float(np.cos(-n_ang)), float(np.sin(-n_ang))
            dx = (xs - nx) / max(1.0, r_px)
            dy = (ys - ny) / max(1.0, r_px)
            ux = dx * ca - dy * sa
            uy = dx * sa + dy * ca

            # Distance to a curved C-arc spine of radius R_arc from -theta_max to +theta_max
            r_arc = float(rng_l.uniform(0.32, 0.38))
            ang_p = np.arctan2(uy, ux + 0.14)
            ang_span = float(rng_l.uniform(1.45, 1.75))
            ang_c = np.clip(ang_p, -ang_span, ang_span)
            sx = -0.14 + r_arc * np.cos(ang_c)
            sy = r_arc * np.sin(ang_c)
            # Slightly thicker bulbous poles at ends of the kidney bean
            pole_swell = 0.24 + 0.08 * (np.abs(ang_c) / ang_span) ** 1.4
            d_spine = np.hypot(ux - sx, uy - sy) - pole_swell
            # Gentle organic nuclear fold wobble
            d_spine += 0.025 * np.cos(3.0 * ang_p + float(rng_l.uniform(0, 6.28)))
            aa_n = max(0.04, 1.1 / max(2.0, r_px * 0.30))
            nuc_mask = np.clip(-d_spine / aa_n, 0.0, 1.0)
            # Open cytoplasm hilum faces (-cos(n_ang), -sin(n_ang))
            meta["hilum_dir"] = (-float(np.cos(n_ang)), -float(np.sin(n_ang)))

        elif wtype == "eosinophil":
            # Lush bilobed "spectacle" nucleus (two large ovoid lobes + delicate bridge)
            b_ang = float(rng_l.uniform(0.0, np.pi))
            off = r_px * float(rng_l.uniform(0.36, 0.43))
            l1 = (-float(np.cos(b_ang) * off), -float(np.sin(b_ang) * off))
            l2 = (float(np.cos(b_ang) * off), float(np.sin(b_ang) * off))
            for lx, ly in (l1, l2):
                la = r_px * float(rng_l.uniform(0.34, 0.40))
                lb = r_px * float(rng_l.uniform(0.26, 0.31))
                lang = b_ang + float(rng_l.uniform(-0.35, 0.35))
                ca, sa = float(np.cos(-lang)), float(np.sin(-lang))
                dx = xs - lx
                dy = ys - ly
                rx = (dx * ca - dy * sa) / max(1.0, la)
                ry = (dx * sa + dy * ca) / max(1.0, lb)
                lr = np.hypot(rx, ry)
                lth = np.arctan2(ry, rx)
                l_wob = 1.0 + 0.075 * np.cos(2.0 * lth + float(rng_l.uniform(0, 6.28)))
                l_alpha = np.clip((1.0 - lr / l_wob) / max(0.06, 1.2 / max(2.0, lb)), 0.0, 1.0)
                nuc_mask = np.maximum(nuc_mask, l_alpha)

            fil_layer = np.zeros((size, size), dtype=np.float32)
            p0 = np.array(l1, dtype=np.float32)
            p2 = np.array(l2, dtype=np.float32)
            perp = np.array([-np.sin(b_ang), np.cos(b_ang)], dtype=np.float32)
            ctrl = perp * (r_px * float(rng_l.uniform(0.10, 0.22)) * (1.0 if rng_l.random() < 0.5 else -1.0))
            ts = np.linspace(0.0, 1.0, 12, dtype=np.float32)
            pts_curve = (
                ((1.0 - ts) ** 2)[:, None] * p0
                + (2.0 * (1.0 - ts) * ts)[:, None] * ctrl
                + (ts**2)[:, None] * p2
            )
            pts_i = np.round(pts_curve + half).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                fil_layer, [pts_i], False, 0.85, max(1, int(round(r_px * 0.040))), cv2.LINE_AA
            )
            nuc_mask = np.maximum(nuc_mask, fil_layer)
            meta["lobes"] = (l1, l2)

        elif wtype == "basophil":
            b_ang = float(rng_l.uniform(0.0, np.pi))
            off = r_px * 0.30
            l1 = (-float(np.cos(b_ang) * off), -float(np.sin(b_ang) * off))
            l2 = (float(np.cos(b_ang) * off), float(np.sin(b_ang) * off))
            for lx, ly in (l1, l2):
                la = r_px * 0.34
                lb = r_px * 0.27
                ca, sa = float(np.cos(-b_ang)), float(np.sin(-b_ang))
                dx = xs - lx
                dy = ys - ly
                lr = np.hypot((dx * ca - dy * sa) / max(1.0, la), (dx * sa + dy * ca) / max(1.0, lb))
                l_alpha = np.clip((1.0 - lr) / max(0.07, 1.2 / max(2.0, lb)), 0.0, 1.0)
                nuc_mask = np.maximum(nuc_mask, l_alpha)

        nuc_mask *= np.clip((0.96 - r_norm) / 0.08, 0.0, 1.0)
        return cell_alpha, rim_mask, nuc_mask, meta

    def _render_wbc_bf_viewport(
        self, canvas: np.ndarray, idx: int, cx_px: float, cy_px: float, r_px: float
    ):
        """Render one photorealistic WBC directly into the RGB float32 viewport."""
        wtype = self._wbc_types[idx]
        params = self.WBC_TYPES[wtype]
        wbc_seed = int(self._wbc_seeds[idx])

        half = max(4, int(np.ceil(r_px * 1.18)) + 2)
        size = 2 * half + 1
        cell_alpha, rim_mask, nuc_mask, meta = self._build_wbc_geometry(
            wtype, r_px, wbc_seed, half
        )
        rng_l = meta["rng"]
        r_norm = meta["r_norm"]

        h, w = canvas.shape[:2]
        ix = int(round(cx_px))
        iy = int(round(cy_px))
        y0, x0 = iy - half, ix - half
        y1, x1 = y0 + size, x0 + size
        sy0, sx0 = max(0, -y0), max(0, -x0)
        dy0, dx0 = max(0, y0), max(0, x0)
        dy1, dx1 = min(h, y1), min(w, x1)
        if dy1 <= dy0 or dx1 <= dx0:
            return
        sy1, sx1 = sy0 + (dy1 - dy0), sx0 + (dx1 - dx0)

        cyto_base = np.array(params["cyto_rgb"], dtype=np.float32)
        nuc_base = np.array(params["nucleus_rgb"], dtype=np.float32)

        # Multi-scale organic cytoplasmic texture (cloudy + fine dusty stipple)
        tex_coarse = _smooth_noise_field(rng_l, size, size, grid_size=7)
        tex_fine = _smooth_noise_field(rng_l, size, size, grid_size=max(12, size // 3))
        tex_sand = rng_l.standard_normal((size, size)).astype(np.float32)

        cyto_img = np.broadcast_to(cyto_base, (size, size, 3)).copy()
        if wtype == "neutrophil":
            # Soft dusty sandy rose-lilac cytoplasmic granulation (like real 100x PMNs)
            sand_blur = cv2.GaussianBlur(tex_sand, (0, 0), 0.85)
            cyto_mod = 1.0 + 0.028 * tex_coarse + 0.032 * tex_fine + 0.036 * sand_blur
            cyto_img *= cyto_mod[:, :, None]
            # Subtle dusty mauve micro-granule blush (no high-contrast pepper)
            cyto_img[..., 1] -= np.maximum(0.0, sand_blur) * 10.0
            cyto_img[..., 2] -= np.maximum(0.0, sand_blur) * 4.0
        elif wtype == "lymphocyte":
            # Translucent pale dusty lavender-periwinkle rim with subtle perinuclear halo
            sand_blur = cv2.GaussianBlur(tex_sand, (0, 0), 0.75)
            cyto_mod = (
                1.0
                + 0.030 * tex_coarse
                + 0.032 * tex_fine
                + 0.025 * sand_blur
                - 0.065 * np.clip((r_norm - 0.72) / 0.28, 0.0, 1.0)
            )
            cyto_img *= cyto_mod[:, :, None]
            # Delicate pale clearing halo near the nuclear margin
            halo_m = np.clip((0.72 - r_norm) / 0.25, 0.0, 1.0) * 0.14
            cyto_img = cyto_img * (1.0 - halo_m[:, :, None]) + np.array([232.0, 224.0, 226.0], dtype=np.float32) * halo_m[:, :, None]
        elif wtype == "monocyte":
            # Translucent smoky ground-glass pale slate-lilac granulation
            sand_blur = cv2.GaussianBlur(tex_sand, (0, 0), 0.85)
            cyto_mod = (
                1.0
                + 0.032 * tex_coarse
                + 0.038 * tex_fine
                + 0.028 * sand_blur
                - 0.045 * np.clip((r_norm - 0.75) / 0.25, 0.0, 1.0)
            )
            cyto_img *= cyto_mod[:, :, None]
        else:
            cyto_mod = 1.0 + 0.028 * tex_coarse + 0.024 * tex_fine
            cyto_img *= cyto_mod[:, :, None]

        # Very delicate soft optical cell membrane edge (NEVER a dark vector outline)
        cyto_img *= (1.0 - 0.042 * rim_mask)[:, :, None]

        # -- Cytoplasmic granules & vacuoles (optically soft, authentic Wright-Giemsa) --
        if wtype == "neutrophil" and r_px >= 6.0:
            # Soft dusty lilac-pink specific/azurophilic micro-granules
            gran_layer = cyto_img.copy()
            n_gran = int(min(180, max(30, r_px * 3.0)))
            g_rgb = np.array(params["granule_rgb"], dtype=np.float32)
            for _ in range(n_gran):
                ang = float(rng_l.uniform(0.0, 2.0 * np.pi))
                rr = r_px * 0.90 * float(np.sqrt(rng_l.uniform(0.0, 1.0)))
                gx = int(round(half + np.cos(ang) * rr))
                gy = int(round(half + np.sin(ang) * rr))
                if 0 <= gx < size and 0 <= gy < size and cell_alpha[gy, gx] > 0.45:
                    jit = float(rng_l.uniform(0.86, 1.10))
                    col = tuple(float(np.clip(c * jit, 0, 255)) for c in g_rgb)
                    cv2.circle(gran_layer, (gx, gy), 1, col, -1, cv2.LINE_AA)
            gran_layer = cv2.GaussianBlur(gran_layer, (0, 0), 0.65)
            cyto_img = cyto_img * 0.38 + gran_layer * 0.62

        elif wtype == "monocyte" and r_px >= 8.0:
            # Translucent soft-edged pale vacuoles clustered in open cytoplasm
            n_vac = int(rng_l.integers(3, 6))
            hx, hy = meta.get("hilum_dir", (1.0, 0.0))
            xs_l, ys_l = meta["xs"], meta["ys"]
            for _ in range(n_vac):
                for _try in range(16):
                    ang = float(np.arctan2(hy, hx) + rng_l.normal(0.0, 0.95))
                    rr = r_px * float(rng_l.uniform(0.30, 0.78))
                    vx = float(np.cos(ang) * rr)
                    vy = float(np.sin(ang) * rr)
                    vxi, vyi = int(round(half + vx)), int(round(half + vy))
                    if (
                        0 <= vxi < size
                        and 0 <= vyi < size
                        and cell_alpha[vyi, vxi] > 0.7
                        and nuc_mask[vyi, vxi] < 0.12
                    ):
                        vr = max(1.8, r_px * float(rng_l.uniform(0.055, 0.105)))
                        dv = np.hypot(xs_l - vx, ys_l - vy) / vr
                        va = np.clip((1.0 - dv) * 2.0, 0.0, 1.0) * 0.72
                        vrim = np.exp(-((dv - 1.0) / 0.25) ** 2) * 0.06
                        vac_col = np.array([239.0, 231.0, 224.0], dtype=np.float32)
                        cyto_img = cyto_img * (1.0 - va[:, :, None]) + vac_col[None, None, :] * va[:, :, None]
                        cyto_img *= (1.0 - vrim)[:, :, None]
                        break

        elif wtype == "eosinophil" and r_px >= 5.0:
            # Tightly packed muted dusty rose-terracotta refractile granules (matched to real 100x micrographs)
            gran_layer = cyto_img.copy()
            gran_r = max(1.1, r_px * 0.054)
            step = max(1.7, gran_r * 1.85)
            g_base = np.array(params["granule_rgb"], dtype=np.float32)
            gy_coords = np.arange(-r_px * 0.93, r_px * 0.93 + step, step * 0.87)
            for row_i, gy_f in enumerate(gy_coords):
                x_shift = (step * 0.5) if (row_i % 2) else 0.0
                gx_coords = np.arange(-r_px * 0.93 + x_shift, r_px * 0.93 + step, step)
                for gx_f in gx_coords:
                    jx = gx_f + float(rng_l.uniform(-step * 0.30, step * 0.30))
                    jy = gy_f + float(rng_l.uniform(-step * 0.30, step * 0.30))
                    px = int(round(half + jx))
                    py = int(round(half + jy))
                    if 0 <= px < size and 0 <= py < size and cell_alpha[py, px] > 0.45:
                        gr_i = max(1, int(round(gran_r * float(rng_l.uniform(0.82, 1.18)))))
                        jit = float(rng_l.uniform(0.86, 1.12))
                        warm = float(rng_l.uniform(-8.0, 10.0))
                        g_col = np.array([
                            g_base[0] * jit + warm * 0.6,
                            g_base[1] * jit - warm * 0.3,
                            g_base[2] * jit - warm * 0.4,
                        ], dtype=np.float32)
                        rim_c = tuple(float(np.clip(c * 0.84, 0, 255)) for c in g_col)
                        body_c = tuple(float(np.clip(c, 0, 255)) for c in g_col)
                        cv2.circle(gran_layer, (px, py), gr_i + (1 if gr_i >= 2 else 0), rim_c, -1, cv2.LINE_AA)
                        cv2.circle(gran_layer, (px, py), gr_i, body_c, -1, cv2.LINE_AA)
                        if gr_i >= 2:
                            hi_c = (
                                float(min(255.0, g_col[0] * 1.08 + 8.0)),
                                float(min(255.0, g_col[1] * 1.15 + 10.0)),
                                float(min(255.0, g_col[2] * 1.12 + 10.0)),
                            )
                            cv2.circle(gran_layer, (px - 1, py - 1), max(1, gr_i // 2), hi_c, -1)
            # Soft optical cohesion so granules look like a real refractile microscopic mosaic
            cyto_img = cv2.GaussianBlur(gran_layer, (0, 0), 0.55)

        # -- Multi-scale Clumped Heterochromatin / Parachromatin Romanowsky Nuclear Texture --
        chrom_coarse = _smooth_noise_field(rng_l, size, size, grid_size=max(6, size // 10))
        chrom_med = _smooth_noise_field(rng_l, size, size, grid_size=max(10, size // 5))
        chrom_fine = _smooth_noise_field(rng_l, size, size, grid_size=max(14, size // 3))
        if wtype == "monocyte":
            chrom = 0.38 * chrom_coarse + 0.36 * chrom_med + 0.26 * chrom_fine
            nuc_dark = nuc_base * 0.74
            nuc_light = np.clip(nuc_base * 1.32 + np.array([24.0, 28.0, 22.0], dtype=np.float32), 0, 255)
            mix = np.clip(0.52 + 0.32 * chrom, 0.0, 1.0)
        elif wtype == "lymphocyte":
            chrom = 0.48 * chrom_coarse + 0.32 * chrom_med + 0.20 * chrom_fine
            nuc_dark = nuc_base * 0.66
            nuc_light = np.clip(nuc_base * 1.44 + np.array([30.0, 28.0, 26.0], dtype=np.float32), 0, 255)
            mix = np.clip(0.38 + 0.36 * chrom, 0.0, 1.0)
        else:
            chrom = 0.46 * chrom_coarse + 0.34 * chrom_med + 0.20 * chrom_fine
            nuc_dark = nuc_base * 0.66
            nuc_light = np.clip(nuc_base * 1.46 + np.array([30.0, 28.0, 26.0], dtype=np.float32), 0, 255)
            mix = np.clip(0.40 + 0.36 * chrom, 0.0, 1.0)

        # Soft nuclear membrane chromatin condensation (no hard black ring)
        nuc_edge_dark = 1.0 - 0.14 * (1.0 - np.clip(nuc_mask * 2.4 - 1.1, 0.0, 1.0))
        nuc_img = (
            nuc_dark[None, None, :] * (1.0 - mix[:, :, None])
            + nuc_light[None, None, :] * mix[:, :, None]
        ) * nuc_edge_dark[:, :, None]

        # Subtle optical blur on nuclear mask for authentic Romanowsky chromatin softness
        nuc_soft = cv2.GaussianBlur(nuc_mask, (0, 0), max(0.35, min(0.85, r_px * 0.018))) if r_px >= 8.0 else nuc_mask
        comp = cyto_img * (1.0 - nuc_soft[:, :, None]) + nuc_img * nuc_soft[:, :, None]

        # Eosinophil: subtle muted granules softly veiling the nuclear bridge/margins
        if wtype == "eosinophil" and r_px >= 8.0:
            g_base = np.array(params["granule_rgb"], dtype=np.float32)
            over_layer = comp.copy()
            gr_i = max(1, int(round(r_px * 0.050)))
            for _ in range(18):
                px = int(round(half + rng_l.normal(0.0, r_px * 0.32)))
                py = int(round(half + rng_l.normal(0.0, r_px * 0.32)))
                if 0 <= px < size and 0 <= py < size and cell_alpha[py, px] > 0.55:
                    if nuc_soft[py, px] > 0.20 and rng_l.random() < 0.50:
                        jit = float(rng_l.uniform(0.88, 1.10))
                        col = tuple(float(np.clip(c * jit, 0, 255)) for c in g_base)
                        cv2.circle(over_layer, (px, py), gr_i, col, -1, cv2.LINE_AA)
            over_layer = cv2.GaussianBlur(over_layer, (0, 0), 0.70)
            comp = comp * 0.40 + over_layer * 0.60

        # Basophil: soft optically-feathered deep dusky plum-indigo metachromatic granules
        if wtype == "basophil" and r_px >= 4.0:
            g_base = np.array(params["granule_rgb"], dtype=np.float32)
            xs_l, ys_l = meta["xs"], meta["ys"]
            n_gran = int(min(90, max(32, r_px * 1.65)))
            base_gr = max(1.3, r_px * 0.082)
            g_alpha = np.zeros((size, size), dtype=np.float32)
            g_dark = np.zeros((size, size), dtype=np.float32)
            for _ in range(n_gran):
                ang = float(rng_l.uniform(0.0, 2.0 * np.pi))
                rr = r_px * 0.88 * float(np.sqrt(rng_l.uniform(0.0, 1.0)))
                gx_f = float(np.cos(ang) * rr)
                gy_f = float(np.sin(ang) * rr)
                gxi, gyi = int(round(half + gx_f)), int(round(half + gy_f))
                if 0 <= gxi < size and 0 <= gyi < size and cell_alpha[gyi, gxi] > 0.45:
                    gr = base_gr * float(rng_l.uniform(0.62, 1.28))
                    d2 = (xs_l - gx_f) ** 2 + (ys_l - gy_f) ** 2
                    gm = np.exp(-0.5 * d2 / max(0.45, (gr * 0.72) ** 2)) * float(rng_l.uniform(0.58, 0.86))
                    g_alpha = np.clip(g_alpha + gm * (1.0 - g_alpha * 0.65), 0.0, 0.90)
                    g_dark = np.maximum(g_dark, gm * float(rng_l.uniform(0.75, 1.20)))
            # Vary granule hue slightly between deep dusky indigo-plum and softer slate-violet
            g_light = np.array([112.0, 82.0, 138.0], dtype=np.float32)
            w_d = np.clip(g_dark, 0.0, 1.0)[:, :, None]
            g_rgb_map = g_light[None, None, :] * (1.0 - w_d) + g_base[None, None, :] * w_d
            comp = comp * (1.0 - g_alpha[:, :, None]) + g_rgb_map * g_alpha[:, :, None]

        # Soft translucent optical compositing into warm brightfield plasma & touching RBCs
        # (Beer-Lambert-like multiplicative hint where cytoplasm overlaps an adjacent RBC)
        cyto_opacity = 0.78 if wtype in ("neutrophil", "monocyte", "lymphocyte") else 0.84
        blend_a = (cell_alpha * (cyto_opacity + (0.94 - cyto_opacity) * nuc_soft))[sy0:sy1, sx0:sx1, None]
        bg_roi = canvas[dy0:dy1, dx0:dx1]
        # Subtle Beer-Lambert stain transmission over background (so underlying RBC edge softly shows through)
        bg_ratio = np.clip(bg_roi / np.maximum(self._bg_color[None, None, :], 1.0), 0.55, 1.04)
        comp_trans = comp[sy0:sy1, sx0:sx1] * (0.68 + 0.32 * bg_ratio)
        canvas[dy0:dy1, dx0:dx1] = bg_roi * (1.0 - blend_a) + comp_trans * blend_a

    # ── Platelet rendering ───────────────────────────────────────────────

    def _render_platelet_bf_viewport(
        self, canvas: np.ndarray, cx_px: float, cy_px: float, r_px: float, angle: float, plt_seed: int
    ):
        """Render a delicate, softly blurred granular pale-lavender platelet."""
        h, w = canvas.shape[:2]
        if r_px < 2.0:
            ix, iy = int(round(cx_px)), int(round(cy_px))
            if 0 <= ix < w and 0 <= iy < h:
                col = np.array([168.0, 136.0, 184.0], dtype=np.float32)
                canvas[iy, ix] = canvas[iy, ix] * 0.45 + col * 0.55
            return

        rng_l = np.random.default_rng(plt_seed & 0xFFFFFFFF)
        half = max(3, int(np.ceil(r_px * 1.55)) + 2)
        size = 2 * half + 1
        xs, ys = self._local_grid(half)

        ix, iy = int(round(cx_px)), int(round(cy_px))
        y0, x0 = iy - half, ix - half
        y1, x1 = y0 + size, x0 + size
        sy0, sx0 = max(0, -y0), max(0, -x0)
        dy0, dx0 = max(0, y0), max(0, x0)
        dy1, dx1 = min(h, y1), min(w, x1)
        if dy1 <= dy0 or dx1 <= dx0:
            return
        sy1, sx1 = sy0 + (dy1 - dy0), sx0 + (dx1 - dx0)

        ca, sa = float(np.cos(-angle)), float(np.sin(-angle))
        xr = xs * ca - ys * sa
        yr = xs * sa + ys * ca
        ax_rat = float(rng_l.uniform(0.70, 1.0))
        rad = np.hypot(xr / max(1.0, r_px), yr / max(1.0, r_px * ax_rat))
        theta = np.arctan2(yr, xr)
        contour = (
            1.0
            + 0.14 * np.cos(2.0 * theta + float(rng_l.uniform(0, 6.28)))
            + 0.13 * np.cos(3.0 * theta + float(rng_l.uniform(0, 6.28)))
            + 0.10 * np.cos(5.0 * theta + float(rng_l.uniform(0, 6.28)))
        )
        t = rad / np.maximum(0.5, contour)
        # Misty translucent pale-lilac hyalomere with soft feathered fringe
        hyal_alpha = np.clip((1.15 - t) / max(0.32, 1.5 / max(1.5, r_px)), 0.0, 1.0)
        hyal_alpha = (hyal_alpha * hyal_alpha * (3.0 - 2.0 * hyal_alpha)) * 0.50

        # Soft Gaussian granulomere stippling concentrated toward center
        gran_a = np.zeros((size, size), dtype=np.float32)
        n_dots = int(rng_l.integers(6, 13))
        dot_r = max(0.85, r_px * 0.22)
        for _ in range(n_dots):
            ang = float(rng_l.uniform(0.0, 2.0 * np.pi))
            rr = r_px * 0.58 * float(np.sqrt(rng_l.uniform(0.0, 1.0)))
            gx_f = float(np.cos(ang) * rr)
            gy_f = float(np.sin(ang) * rr)
            d2 = (xs - gx_f) ** 2 + (ys - gy_f) ** 2
            gm = np.exp(-0.5 * d2 / max(0.35, (dot_r * 0.80) ** 2)) * float(rng_l.uniform(0.35, 0.62))
            gran_a = np.maximum(gran_a, gm)

        hyal_col = np.array([206.0, 182.0, 208.0], dtype=np.float32)
        gran_col = np.array([144.0, 102.0, 162.0], dtype=np.float32)
        total_a = gran_a + hyal_alpha * (1.0 - gran_a)
        safe_a = np.maximum(total_a, 1e-6)
        patch = (
            gran_col[None, None, :] * gran_a[:, :, None]
            + hyal_col[None, None, :] * (hyal_alpha * (1.0 - gran_a))[:, :, None]
        ) / safe_a[:, :, None]

        a_roi = total_a[sy0:sy1, sx0:sx1, None]
        bg_roi = canvas[dy0:dy1, dx0:dx1]
        canvas[dy0:dy1, dx0:dx1] = bg_roi * (1.0 - a_roi) + patch[sy0:sy1, sx0:sx1] * a_roi

    # ── Viewport-space renderers for all 3 modes ─────────────────────────

    def _render_bf_viewport(
        self, x0: float, y0: float, fov_world: float, scale: float, out_w: int, out_h: int
    ) -> np.ndarray:
        """Render Wright-Giemsa RGB brightfield float32 viewport (with subtle PSF)."""
        canvas = np.empty((out_h, out_w, 3), dtype=np.float32)
        canvas[:] = self._bg_color

        wx0 = (x0 / float(self.width)) * 128.0
        wy0 = (y0 / float(self.height)) * 128.0
        wfov = (fov_world / float(self.width)) * 128.0
        map_x = np.linspace(wx0, wx0 + wfov, out_w, dtype=np.float32) % 128.0
        map_y = np.linspace(wy0, wy0 + wfov, out_h, dtype=np.float32) % 128.0
        mx, my = np.meshgrid(map_x, map_y)
        wash = cv2.remap(
            self._bg_wash, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
        )
        canvas[..., 0] += wash * 2.2
        canvas[..., 1] += wash * 1.7
        canvas[..., 2] += wash * 1.4

        if self.n_rbc > 0:
            pad_w = 22.0
            in_fov = (
                (self._rbc_x >= x0 - pad_w)
                & (self._rbc_x <= x0 + fov_world + pad_w)
                & (self._rbc_y >= y0 - pad_w)
                & (self._rbc_y <= y0 + fov_world + pad_w)
            )
            visible_rbc = self._rbc_draw_order[in_fov[self._rbc_draw_order]]
            use_stamp_cache = scale <= 2.2

            for idx_np in visible_rbc:
                i = int(idx_np)
                cx_px = (float(self._rbc_x[i]) - x0) * scale
                cy_px = (float(self._rbc_y[i]) - y0) * scale
                r_px = float(self._rbc_radius[i]) * scale
                morph = self._rbc_morph[i]
                ang = float(self._rbc_angle[i])
                tint = float(self._rbc_tint[i])
                seed_i = int(self._rbc_seeds[i])
                is_roul = bool(self._rbc_in_rouleaux[i])
                roul_alpha = None

                if morph == "sickle":
                    T_patch, half = self._make_sickle_transmittance_patch(r_px, ang, tint, seed_i)
                elif morph == "schistocyte":
                    T_patch, half = self._make_schistocyte_transmittance_patch(r_px, ang, tint, seed_i)
                elif use_stamp_cache and morph in ("normal", "howell_jolly", "basophilic_stippling"):
                    key = (
                        round(r_px * 2.0) / 2.0,
                        round(float(self._rbc_axis_ratio[i]) * 10.0) / 10.0,
                        int(round(ang / (np.pi / 8.0))) % 8,
                        round(tint * 10.0) / 10.0,
                        is_roul,
                    )
                    cached = self._rbc_stamp_cache.get(key)
                    if cached is None:
                        cached = self._make_rbc_transmittance_patch(
                            key[0],
                            key[1],
                            key[2] * (np.pi / 8.0),
                            key[3],
                            is_rouleaux=key[4],
                            morph="normal",
                            cell_seed=seed_i,
                        )
                        if len(self._rbc_stamp_cache) < 512:
                            self._rbc_stamp_cache[key] = cached
                    T_patch, roul_alpha, half = cached
                else:
                    T_patch, roul_alpha, half = self._make_rbc_transmittance_patch(
                        r_px,
                        float(self._rbc_axis_ratio[i]),
                        ang,
                        tint,
                        a2=float(self._rbc_wobble_a2[i]),
                        p2=float(self._rbc_wobble_p2[i]),
                        a3=float(self._rbc_wobble_a3[i]),
                        p3=float(self._rbc_wobble_p3[i]),
                        a4=float(self._rbc_wobble_a4[i]),
                        p4=float(self._rbc_wobble_p4[i]),
                        pdx=float(self._rbc_pallor_dx[i]),
                        pdy=float(self._rbc_pallor_dy[i]),
                        pallor_c0=float(self._rbc_pallor_c0[i]),
                        hue_shift=float(self._rbc_hue_shift[i]),
                        is_rouleaux=is_roul,
                        morph=morph,
                        cell_seed=seed_i,
                    )

                self._composite_rbc_patch(canvas, cx_px, cy_px, T_patch, half, roul_alpha)

                if morph in ("howell_jolly", "basophilic_stippling"):
                    self._paint_inclusions_viewport(canvas, morph, cx_px, cy_px, r_px, seed_i)

        if self.n_wbc > 0:
            pad_wbc = 24.0
            in_wbc = (
                (self._wbc_x >= x0 - pad_wbc)
                & (self._wbc_x <= x0 + fov_world + pad_wbc)
                & (self._wbc_y >= y0 - pad_wbc)
                & (self._wbc_y <= y0 + fov_world + pad_wbc)
            )
            for idx_np in np.where(in_wbc)[0]:
                i = int(idx_np)
                cx_px = (float(self._wbc_x[i]) - x0) * scale
                cy_px = (float(self._wbc_y[i]) - y0) * scale
                r_px = float(self._wbc_radius[i]) * scale
                self._render_wbc_bf_viewport(canvas, i, cx_px, cy_px, r_px)

        if self.n_platelets > 0:
            pad_plt = 8.0
            in_plt = (
                (self._plt_x >= x0 - pad_plt)
                & (self._plt_x <= x0 + fov_world + pad_plt)
                & (self._plt_y >= y0 - pad_plt)
                & (self._plt_y <= y0 + fov_world + pad_plt)
            )
            for idx_np in np.where(in_plt)[0]:
                i = int(idx_np)
                cx_px = (float(self._plt_x[i]) - x0) * scale
                cy_px = (float(self._plt_y[i]) - y0) * scale
                r_px = float(self._plt_radius[i]) * scale
                self._render_platelet_bf_viewport(
                    canvas, cx_px, cy_px, r_px, float(self._plt_angle[i]), int(self._plt_seeds[i])
                )

        # Apply objective PSF softness once before caching the clean optical image
        psf_sigma = float(self._psf_table.get(self.current_objectiv, 0.50))
        if psf_sigma > 0.25:
            canvas = cv2.GaussianBlur(canvas, (0, 0), psf_sigma)

        return np.clip(canvas, 0.0, 255.0)

    def _render_nuc_viewport(
        self, x0: float, y0: float, fov_world: float, scale: float, out_w: int, out_h: int
    ) -> np.ndarray:
        """Render clean nuclei-aid channel (mode 1) at native viewport resolution."""
        img = np.zeros((out_h, out_w), dtype=np.float32)
        if self.n_wbc == 0:
            return img

        pad_wbc = 24.0
        in_wbc = (
            (self._wbc_x >= x0 - pad_wbc)
            & (self._wbc_x <= x0 + fov_world + pad_wbc)
            & (self._wbc_y >= y0 - pad_wbc)
            & (self._wbc_y <= y0 + fov_world + pad_wbc)
        )
        for idx_np in np.where(in_wbc)[0]:
            i = int(idx_np)
            wtype = self._wbc_types[i]
            params = self.WBC_TYPES[wtype]
            cx_px = (float(self._wbc_x[i]) - x0) * scale
            cy_px = (float(self._wbc_y[i]) - y0) * scale
            r_px = float(self._wbc_radius[i]) * scale
            nuc_bright = float(255.0 - float(np.mean(params["nucleus_rgb"])))

            half = max(4, int(np.ceil(r_px * 1.18)) + 2)
            size = 2 * half + 1
            _, _, nuc_mask, _ = self._build_wbc_geometry(wtype, r_px, int(self._wbc_seeds[i]), half)

            ix, iy = int(round(cx_px)), int(round(cy_px))
            y0p, x0p = iy - half, ix - half
            y1p, x1p = y0p + size, x0p + size
            sy0, sx0 = max(0, -y0p), max(0, -x0p)
            dy0, dx0 = max(0, y0p), max(0, x0p)
            dy1, dx1 = min(out_h, y1p), min(out_w, x1p)
            if dy1 <= dy0 or dx1 <= dx0:
                continue
            sy1, sx1 = sy0 + (dy1 - dy0), sx0 + (dx1 - dx0)
            img[dy0:dy1, dx0:dx1] = np.maximum(
                img[dy0:dy1, dx0:dx1], nuc_mask[sy0:sy1, sx0:sx1] * nuc_bright
            )

        psf_sigma = float(self._psf_table.get(self.current_objectiv, 0.50))
        if psf_sigma > 0.25:
            img = cv2.GaussianBlur(img, (0, 0), psf_sigma)
        return np.clip(img, 0.0, 255.0)

    def _render_mem_viewport(
        self, x0: float, y0: float, fov_world: float, scale: float, out_w: int, out_h: int
    ) -> np.ndarray:
        """Render clean organic RBC membrane-aid channel (mode 2) matching each cell's true contour."""
        img = np.zeros((out_h, out_w), dtype=np.float32)
        if self.n_rbc == 0:
            return img

        pad_w = 22.0
        in_fov = (
            (self._rbc_x >= x0 - pad_w)
            & (self._rbc_x <= x0 + fov_world + pad_w)
            & (self._rbc_y >= y0 - pad_w)
            & (self._rbc_y <= y0 + fov_world + pad_w)
        )
        for idx_np in np.where(in_fov)[0]:
            i = int(idx_np)
            cx_px = (float(self._rbc_x[i]) - x0) * scale
            cy_px = (float(self._rbc_y[i]) - y0) * scale
            r_px = float(self._rbc_radius[i]) * scale
            morph = self._rbc_morph[i]
            ang = float(self._rbc_angle[i])
            seed_i = int(self._rbc_seeds[i])

            if morph == "sickle":
                T_patch, half = self._make_sickle_transmittance_patch(r_px, ang, 1.0, seed_i)
            elif morph == "schistocyte":
                T_patch, half = self._make_schistocyte_transmittance_patch(r_px, ang, 1.0, seed_i)
            else:
                T_patch, _, half = self._make_rbc_transmittance_patch(
                    r_px,
                    float(self._rbc_axis_ratio[i]),
                    ang,
                    1.0,
                    a2=float(self._rbc_wobble_a2[i]),
                    p2=float(self._rbc_wobble_p2[i]),
                    a3=float(self._rbc_wobble_a3[i]),
                    p3=float(self._rbc_wobble_p3[i]),
                    a4=float(self._rbc_wobble_a4[i]),
                    p4=float(self._rbc_wobble_p4[i]),
                    pdx=float(self._rbc_pallor_dx[i]),
                    pdy=float(self._rbc_pallor_dy[i]),
                    pallor_c0=float(self._rbc_pallor_c0[i]),
                    morph=morph,
                    cell_seed=seed_i,
                )
            # Extract true organic cell absorbance & membrane edge from Beer-Lambert patch
            abs_map = np.clip((1.0 - T_patch.mean(axis=2)) * 4.5, 0.0, 1.0)
            gx = cv2.Sobel(abs_map, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(abs_map, cv2.CV_32F, 0, 1, ksize=3)
            edge = np.clip(np.hypot(gx, gy) * 1.45, 0.0, 1.0)
            sig = np.clip(edge * 210.0 + abs_map * (130.0 if morph in ("spherocyte", "polychromatic") else 55.0), 0.0, 235.0)

            ix, iy = int(round(cx_px)), int(round(cy_px))
            sh, sw = sig.shape
            y0p, x0p = iy - half, ix - half
            y1p, x1p = y0p + sh, x0p + sw
            sy0, sx0 = max(0, -y0p), max(0, -x0p)
            dy0, dx0 = max(0, y0p), max(0, x0p)
            dy1, dx1 = min(out_h, y1p), min(out_w, x1p)
            if dy1 > dy0 and dx1 > dx0:
                sy1, sx1 = sy0 + (dy1 - dy0), sx0 + (dx1 - dx0)
                img[dy0:dy1, dx0:dx1] = np.maximum(img[dy0:dy1, dx0:dx1], sig[sy0:sy1, sx0:sx1])

        psf_sigma = float(self._psf_table.get(self.current_objectiv, 0.50))
        if psf_sigma > 0.25:
            img = cv2.GaussianBlur(img, (0, 0), psf_sigma)
        return np.clip(img, 0.0, 255.0)

    def _render_viewport(self, mode: int) -> np.ndarray:
        """Render or fetch cached pre-defocus/pre-exposure float32 viewport."""
        if mode in self._extra_channels:
            extra_img = self._extra_channels[mode].get("image")
            if extra_img is not None:
                return self._crop_fov(extra_img).astype(np.float32)

        x0, y0, fov_world, scale = self._viewport_world_bounds()
        out_w, out_h = self.viewport_width, self.viewport_height
        key = (mode, round(x0, 4), round(y0, 4), round(fov_world, 4), out_w, out_h)
        cached = self._viewport_cache.get(key)
        if cached is not None:
            return cached

        if mode == 1:
            vp = self._render_nuc_viewport(x0, y0, fov_world, scale, out_w, out_h)
        elif mode == 2:
            vp = self._render_mem_viewport(x0, y0, fov_world, scale, out_w, out_h)
        else:
            vp = self._render_bf_viewport(x0, y0, fov_world, scale, out_w, out_h)

        if len(self._viewport_cache) >= 8:
            self._viewport_cache.clear()
        self._viewport_cache[key] = vp
        return vp

    def _render_full_buffer(self, mode: int) -> np.ndarray:
        if mode == 1:
            out = self._render_nuc_viewport(0.0, 0.0, float(self.width), 1.0, self.width, self.height)
        elif mode == 2:
            out = self._render_mem_viewport(0.0, 0.0, float(self.width), 1.0, self.width, self.height)
        else:
            out = self._render_bf_viewport(0.0, 0.0, float(self.width), 1.0, self.width, self.height)
        return np.clip(out, 0, 255).astype(np.uint8)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        if mode == 0:
            return self._bf_full
        if mode == 1:
            return self._nuc_full
        if mode == 2:
            return self._mem_full
        if mode in self._extra_channels:
            return self._extra_channels[mode].get("image", self._bf_full)
        return self._bf_full

    # ── Optics, Z-defocus, exposure & fast CMOS sensor noise ─────────────

    def _vignette_map(self, h: int, w: int) -> np.ndarray:
        """Cached subtle off-center Köhler brightfield vignetting map."""
        key = (h, w)
        vig = self._vignette_cache.get(key)
        if vig is None:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r2 = ((xx - w * 0.5) / (w * 0.5) - 0.06) ** 2 + ((yy - h * 0.5) / (h * 0.5) + 0.05) ** 2
            vig = np.clip(1.0 - 0.058 * r2, 0.78, 1.0).astype(np.float32)
            self._vignette_cache[key] = vig
        return vig

    def _sample_noise(self, shape: tuple[int, ...]) -> np.ndarray:
        """Fast stochastic Gaussian noise slice from preallocated pool (~0.1 ms)."""
        h, w = shape[0], shape[1]
        ph, pw = self._noise_pool.shape[:2]
        if h <= ph and w <= pw:
            oy = int(self._noise_rng.integers(0, ph - h + 1))
            ox = int(self._noise_rng.integers(0, pw - w + 1))
            if len(shape) == 3:
                return self._noise_pool[oy : oy + h, ox : ox + w, : shape[2]]
            ch = int(self._noise_rng.integers(0, 3))
            return self._noise_pool[oy : oy + h, ox : ox + w, ch]
        return self._noise_rng.standard_normal(shape, dtype=np.float32)

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Apply realistic Z-focus Gaussian defocus using fast pyramid blur."""
        dz = abs(float(self.focal_plane) - float(self.tissue_z))
        half_dof = float(self._dof) * 0.5
        if dz <= half_dof:
            return img
        blur_scale = float(self._blur_scale_table.get(self.current_objectiv, 0.65))
        sigma = min((dz - half_dof) * blur_scale, 28.0)
        if sigma < 0.25:
            return img
        return _fast_blur(img, sigma)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """Linear (exposure / 50.0) * intensity scaling."""
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        return np.clip(viewport.astype(np.float32) * np.float32(scale), 0.0, 255.0).astype(np.uint8)

    def _apply_optics_and_exposure(
        self, viewport: np.ndarray, exposure: float, intensity: float
    ) -> np.ndarray:
        """Apply Köhler vignetting, linear (exposure/50)*intensity scaling, and CMOS noise."""
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        noise = self._sample_noise(viewport.shape)

        # Dark frame fast path: intensity == 0 or exposure == 0 -> dark read noise only
        if scale <= 1e-6:
            out = np.empty_like(viewport, dtype=np.float32)
            np.multiply(noise, np.float32(1.55), out=out)
            out += np.float32(2.0)
            np.clip(out, 0.0, 255.0, out=out)
            return out.astype(np.uint8)

        h, w = viewport.shape[:2]
        vig = self._vignette_map(h, w)
        if viewport.ndim == 3:
            f = viewport * (np.float32(scale) * vig[:, :, None])
        else:
            f = viewport * (np.float32(scale) * vig)

        # Fast shot + read noise approximation (avoids expensive per-pixel sqrt)
        # At brightfield ~230 ADU, sigma ~ 1.45 + 0.14*sqrt(230) ~ 3.5; at dark ~10 ADU, ~1.9
        sigma_est = np.float32(1.40) + f * np.float32(0.0085)
        f += noise * sigma_est
        np.clip(f, 0.0, 255.0, out=f)
        return f.astype(np.uint8)

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space OpticalPathField combining Beer-Lambert Wright-Giemsa
        colorimetric absorption (for Brightfield) with physical unstained OPD & scatter
        of biconcave RBCs, lobulated WBC nuclei/granules, and platelets (for Phase/DIC/DF)."""
        x0, y0, fov_world, scale = self._viewport_world_bounds()
        out_w, out_h = self.viewport_width, self.viewport_height
        key = (round(x0, 4), round(y0, 4), round(fov_world, 4), out_w, out_h)
        cached = self._tx_fields_cache
        if cached is not None and cached[0] == key:
            return cached[1]

        rgb = self._render_viewport(0).astype(np.float32, copy=False)
        bg_max = float(np.max(self._bg_color))
        rgb_absorb = (-np.log(np.clip(rgb / bg_max, 0.03, 1.0)) / 0.85).astype(np.float32)

        # Physical unstained optical path difference:
        # Hemoglobin Beer-Lambert attenuation tracks exact biconcave RBC thickness
        # (including central pallor, sickle, target, rouleaux, and spherocytes).
        bg_mean = float(np.mean(self._bg_color))
        od_luma = np.maximum(
            -np.log(np.clip(rgb.mean(axis=2) / bg_mean, 0.03, 1.0)), 0.0
        ).astype(np.float32)
        opd = np.clip(od_luma * np.float32(3.2), 0.0, 1.05).astype(np.float32)
        absorb = np.clip(od_luma * np.float32(0.24), 0.0, 0.40).astype(np.float32)
        scatter = np.zeros((out_h, out_w), dtype=np.float32)

        # Explicit physical WBC cytoplasm dome, dense lobulated chromatin & cytoplasmic granules
        if self.n_wbc > 0:
            pad_wbc = 24.0
            in_wbc = (
                (self._wbc_x >= x0 - pad_wbc)
                & (self._wbc_x <= x0 + fov_world + pad_wbc)
                & (self._wbc_y >= y0 - pad_wbc)
                & (self._wbc_y <= y0 + fov_world + pad_wbc)
            )
            for idx_np in np.where(in_wbc)[0]:
                i = int(idx_np)
                wtype = self._wbc_types[i]
                cx_px = (float(self._wbc_x[i]) - x0) * scale
                cy_px = (float(self._wbc_y[i]) - y0) * scale
                r_px = float(self._wbc_radius[i]) * scale
                half = max(4, int(np.ceil(r_px * 1.18)) + 2)
                size = 2 * half + 1
                cell_alpha, _, nuc_mask, _ = self._build_wbc_geometry(
                    wtype, r_px, int(self._wbc_seeds[i]), half
                )
                ix, iy = int(round(cx_px)), int(round(cy_px))
                y0p, x0p = iy - half, ix - half
                y1p, x1p = y0p + size, x0p + size
                sy0, sx0 = max(0, -y0p), max(0, -x0p)
                dy0, dx0 = max(0, y0p), max(0, x0p)
                dy1, dx1 = min(out_h, y1p), min(out_w, x1p)
                if dy1 <= dy0 or dx1 <= dx0:
                    continue
                sy1, sx1 = sy0 + (dy1 - dy0), sx0 + (dx1 - dx0)
                ca = cell_alpha[sy0:sy1, sx0:sx1]
                nm = nuc_mask[sy0:sy1, sx0:sx1]
                wbc_opd = np.float32(0.58) * ca + np.float32(0.58) * nm
                opd[dy0:dy1, dx0:dx1] = np.maximum(opd[dy0:dy1, dx0:dx1], wbc_opd)
                gran_gain = 0.65 if wtype in ("neutrophil", "eosinophil", "basophil") else 0.25
                scatter[dy0:dy1, dx0:dx1] += (
                    np.float32(gran_gain) * ca * (np.float32(1.0) - np.float32(0.55) * nm)
                    + np.float32(0.35) * nm
                )

        # Refractile platelets (small dense OPD domes + strong high-angle darkfield scatter)
        if self.n_platelets > 0:
            pad_plt = 8.0
            in_plt = (
                (self._plt_x >= x0 - pad_plt)
                & (self._plt_x <= x0 + fov_world + pad_plt)
                & (self._plt_y >= y0 - pad_plt)
                & (self._plt_y <= y0 + fov_world + pad_plt)
            )
            plt_u8 = np.zeros((out_h, out_w), dtype=np.uint8)
            for idx_np in np.where(in_plt)[0]:
                i = int(idx_np)
                px = int(round((float(self._plt_x[i]) - x0) * scale))
                py = int(round((float(self._plt_y[i]) - y0) * scale))
                rp = max(1, int(round(float(self._plt_radius[i]) * scale)))
                cv2.circle(plt_u8, (px, py), rp, 255, -1, cv2.LINE_AA)
            if np.any(plt_u8):
                plt_f = cv2.GaussianBlur(plt_u8.astype(np.float32) * np.float32(1.0 / 255.0), (0, 0), 0.7)
                opd = np.maximum(opd, plt_f * np.float32(0.55))
                scatter += plt_f * np.float32(0.95)

        fine_s = np.abs(opd - cv2.GaussianBlur(opd, (0, 0), 1.6))
        scatter = np.clip(scatter + fine_s * np.float32(0.55), 0.0, 1.4).astype(np.float32)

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
        """Render clean float32 viewport field for nuclei_aid / membrane_aid."""
        return self._render_viewport(mode_id).astype(np.float32, copy=False)

    def snap_frame(
        self, mask=None, exposure: float = 50.0, intensity: float = 1.0, **kwargs
    ) -> np.ndarray:
        """Capture a true-RGB (512, 512, 3) uint8 frame at active objective/stage/focus."""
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

        viewport = self._render_viewport(self.mode)
        viewport = self._apply_defocus(viewport)
        viewport = self._apply_off_axis_lateral_shift(viewport)
        viewport = self._apply_sample_rotation(viewport)
        viewport = self._apply_lightsheet_envelope(viewport)
        viewport = self._apply_sim_pattern(viewport)
        viewport = self._apply_optics_and_exposure(viewport, exposure, intensity)
        return self._finalize_output(viewport)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Return true RGB uint8 array for all channels."""
        if viewport.ndim == 2:
            return np.stack([viewport, viewport, viewport], axis=-1)
        return viewport

    def reset(self, seed: int = None):
        if seed is not None:
            self._seed = int(seed)
            self.rng = np.random.default_rng(self._seed)
            self._noise_rng = np.random.default_rng(self._seed + 7777)
            self._bg_wash = self._build_bg_wash()
            self._noise_pool = self._noise_rng.standard_normal(
                self._noise_pool.shape, dtype=np.float32
            )
            self._generate_cells()
        self._tx_fields_cache = None
        if self._spectral_mixer is not None:
            self._spectral_mixer.invalidate()

    # ── Ground truth ─────────────────────────────────────────────────────

    def get_ground_truth(self) -> dict:
        """Return ground truth for grading."""
        differential: dict[str, int] = {}
        for wtype in self._wbc_types:
            differential[wtype] = differential.get(wtype, 0) + 1

        wbc_positions = [
            {
                "x": float(self._wbc_x[i]),
                "y": float(self._wbc_y[i]),
                "type": self._wbc_types[i],
            }
            for i in range(self.n_wbc)
        ]

        rbc_morphology: dict[str, int] = {}
        for morph in self._rbc_morph:
            rbc_morphology[morph] = rbc_morphology.get(morph, 0) + 1

        gt = {
            "n_rbc": self.n_rbc,
            "n_wbc": self.n_wbc,
            "n_platelets": self.n_platelets,
            "wbc_differential": differential,
            "wbc_positions": wbc_positions,
            "wbc_types": list(set(self._wbc_types)),
            "rbc_morphology": rbc_morphology,
        }
        if self._rouleaux_stacks:
            gt["n_rouleaux_stacks"] = len(self._rouleaux_stacks)
            gt["n_rbc_in_rouleaux"] = int(np.sum(self._rbc_in_rouleaux))
            gt["rouleaux_stacks"] = self._rouleaux_stacks
        return gt

    # ── Convenience ──────────────────────────────────────────────────────

    def add_channel(
        self,
        channel_id: int,
        name: str,
        filter_label: str,
        led_label: str,
        image: np.ndarray = None,
    ):
        """Register an extra imaging channel."""
        self._extra_channels[channel_id] = {
            "name": name,
            "filter": filter_label,
            "led": led_label,
            "image": image,
        }
