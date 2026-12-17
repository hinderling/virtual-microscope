"""
GelDocSim — Photorealistic gel electrophoresis / Western blot imaging simulator.

Simulates raw ChemiDoc / Bio-Rad gel documentation camera frames across three
distinct physical modalities:
  - ``western``   : Chemiluminescent Western blot (ECL on PVDF/nitrocellulose,
                    cool-neutral sCMOS CCD with optical PSF + widefield bloom)
  - ``agarose`` / ``dna`` : UV-transilluminated EtBr/SYBR agarose DNA gel
                    (translucent glowing amber slab, refractive bevel, 3D wells,
                    size-dependent band diffusion, primer-dimer cloud)
  - ``coomassie`` : White-light transilluminated Coomassie Brilliant Blue
                    SDS-PAGE polyacrylamide protein gel (comb-tooth wells,
                    uneven destaining clouds, Beer-Lambert royal-blue absorption,
                    curved bromophenol blue dye front)

Supports linear ``(exposure / 50) * intensity`` optical scaling, real Z-focus
defocus blur, exact XY stage panning, objective zoom (10x / 20x / 40x), and
authentic camera bias + hot pixels + shot/read noise. Produces pure camera
sensor data only (zero baked-in text or annotations).

Usage via SimulationBridge:
    sim = GelDocSim(n_lanes=8, gel_type='western', seed=42)
    bridge = SimulationBridge(sim)
"""

from __future__ import annotations

import cv2
import numpy as np


# Molecular weight ladder (kDa) — standard protein ladder
MW_LADDER_BROAD = [250, 150, 100, 75, 50, 37, 25, 20, 15, 10]
MW_LADDER_PRECISION = [260, 160, 110, 80, 60, 50, 40, 30, 20, 15, 10]

# DNA size ladder (bp)
DNA_LADDER_1KB = [10000, 8000, 6000, 5000, 4000, 3000, 2000, 1500, 1000, 750, 500, 250]
DNA_LADDER_100BP = [1000, 900, 800, 700, 600, 500, 400, 300, 200, 100]

# Migration distance follows log-linear relationship:
# distance = a - b * log10(MW)   (higher MW -> less migration)

# Legacy gel color constants (preserved for external callers / back-compat)
COOMASSIE_BG = np.array([224, 226, 232], dtype=np.float32)       # lightbox / pale gel
COOMASSIE_BAND = np.array([32, 46, 138], dtype=np.float32)       # Coomassie royal blue
COOMASSIE_LANE_BG = np.array([214, 220, 234], dtype=np.float32)  # translucent gel tint

WESTERN_BG = np.array([8, 9, 10], dtype=np.float32)              # dark CCD stage
WESTERN_BAND = np.array([246, 248, 252], dtype=np.float32)       # cool-white ECL
WESTERN_LANE_BG = np.array([21, 22, 24], dtype=np.float32)       # membrane auto-bg

AGAROSE_BG = np.array([8, 5, 4], dtype=np.float32)               # UV dark platen
AGAROSE_BAND = np.array([255, 140, 34], dtype=np.float32)        # EtBr amber-orange
AGAROSE_LANE_BG = np.array([78, 35, 13], dtype=np.float32)       # glowing agarose slab


# ── Protein experiment presets ──────────────────────────────────────────

DEFAULT_EXPERIMENT = {
    "name": "Drug dose-response",
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Control", "bands": {50: 1.0, 37: 0.8, 25: 0.3}},
        {"label": "Drug 1x", "bands": {50: 0.7, 37: 0.8, 25: 0.3}},
        {"label": "Drug 2x", "bands": {50: 0.4, 37: 0.7, 25: 0.3}},
        {"label": "Drug 4x", "bands": {50: 0.15, 37: 0.6, 25: 0.3}},
        {"label": "Drug 8x", "bands": {50: 0.05, 37: 0.4, 25: 0.3}},
        {"label": "Recovery", "bands": {50: 0.6, 37: 0.75, 25: 0.3}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

APOPTOSIS_EXPERIMENT = {
    "name": "Apoptosis markers (UV-induced)",
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Ctrl 2h", "bands": {116: 0.9, 89: 0.05, 42: 0.85, 26: 0.7, 19: 0.05, 17: 0.05, 12: 0.1}},
        {"label": "UV 2h", "bands": {116: 0.5, 89: 0.4, 42: 0.80, 26: 0.4, 19: 0.3, 17: 0.25, 12: 0.5}},
        {"label": "UV 4h", "bands": {116: 0.2, 89: 0.7, 42: 0.75, 26: 0.2, 19: 0.6, 17: 0.5, 12: 0.8}},
        {"label": "UV 6h", "bands": {116: 0.08, 89: 0.85, 42: 0.70, 26: 0.08, 19: 0.8, 17: 0.7, 12: 0.9}},
        {"label": "UV+zVAD", "bands": {116: 0.8, 89: 0.1, 42: 0.82, 26: 0.6, 19: 0.08, 17: 0.06, 12: 0.2}},
        {"label": "Ctrl 6h", "bands": {116: 0.85, 89: 0.06, 42: 0.83, 26: 0.65, 19: 0.06, 17: 0.05, 12: 0.12}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

SIGNALING_EXPERIMENT = {
    "name": "EGF signaling time course",
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Serum-", "bands": {60: 0.05, 56: 0.8, 54: 0.05, 46: 0.05, 44: 0.08, 42: 0.85}},
        {"label": "EGF 5m", "bands": {60: 0.9, 56: 0.8, 54: 0.1, 46: 0.15, 44: 0.95, 42: 0.85}},
        {"label": "EGF 15m", "bands": {60: 0.7, 56: 0.8, 54: 0.08, 46: 0.1, 44: 0.75, 42: 0.85}},
        {"label": "EGF 30m", "bands": {60: 0.35, 56: 0.8, 54: 0.05, 46: 0.06, 44: 0.4, 42: 0.85}},
        {"label": "EGF 60m", "bands": {60: 0.15, 56: 0.8, 54: 0.04, 46: 0.05, 44: 0.15, 42: 0.85}},
        {"label": "EGF+U0", "bands": {60: 0.85, 56: 0.8, 54: 0.04, 46: 0.05, 44: 0.05, 42: 0.85}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

EXPRESSION_EXPERIMENT = {
    "name": "Recombinant protein expression",
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Uninduced", "bands": {75: 0.3, 50: 0.5, 37: 0.15, 25: 0.6, 20: 0.4, 15: 0.3}},
        {"label": "IPTG 1h", "bands": {75: 0.3, 50: 0.5, 37: 0.45, 25: 0.6, 20: 0.4, 15: 0.3}},
        {"label": "IPTG 2h", "bands": {75: 0.28, 50: 0.45, 37: 0.75, 25: 0.55, 20: 0.38, 15: 0.28}},
        {"label": "IPTG 4h", "bands": {75: 0.25, 50: 0.4, 37: 1.05, 25: 0.5, 20: 0.35, 15: 0.25}},
        {"label": "Soluble", "bands": {75: 0.1, 50: 0.3, 37: 0.85, 25: 0.4, 20: 0.2, 15: 0.15}},
        {"label": "Pellet", "bands": {75: 0.15, 50: 0.1, 37: 0.45, 25: 0.1, 20: 0.15, 15: 0.1}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

# ── DNA experiment presets ──────────────────────────────────────────────

# Restriction digest: plasmid cut with different enzymes
# Vector = 4500 bp, insert = 1200 bp. Different enzymes yield different fragments.
RESTRICTION_DIGEST_EXPERIMENT = {
    "name": "Restriction digest verification",
    "is_dna": True,
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Uncut", "bands": {5700: 0.9}},
        {"label": "EcoRI", "bands": {4500: 0.85, 1200: 0.6}},
        {"label": "BamHI", "bands": {3200: 0.8, 2500: 0.75}},
        {"label": "EcoRI+BamHI", "bands": {3200: 0.8, 1300: 0.65, 1200: 0.6}},
        {"label": "HindIII", "bands": {5700: 0.85}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

# Default 8-lane DNA digest/PCR gel used when gel_type in ("dna", "agarose")
# and no explicit experiment is supplied.
DEFAULT_DNA_EXPERIMENT = {
    "name": "Restriction digest & PCR panel",
    "is_dna": True,
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Uncut", "bands": {5700: 0.92, 3100: 0.28}},
        {"label": "EcoRI", "bands": {4500: 0.88, 1200: 0.72}},
        {"label": "BamHI", "bands": {3200: 0.85, 2500: 0.80}},
        {"label": "Double", "bands": {3200: 0.82, 1300: 0.74, 1200: 0.68}},
        {"label": "PCR-A", "bands": {1500: 0.95}},
        {"label": "PCR-B", "bands": {850: 0.90, 420: 0.65}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

# PCR product analysis: different primer pairs, expected sizes
PCR_EXPERIMENT = {
    "name": "PCR product analysis",
    "is_dna": True,
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Gene A", "bands": {850: 0.9}},
        {"label": "Gene B", "bands": {1200: 0.85}},
        {"label": "Gene C", "bands": {420: 0.95}},
        {"label": "Multiplex", "bands": {1200: 0.6, 850: 0.7, 420: 0.8}},
        {"label": "No template", "bands": {}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

# Cloning verification: colony PCR screening for insert
CLONING_EXPERIMENT = {
    "name": "Colony PCR insert screening",
    "is_dna": True,
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Clone 1", "bands": {1500: 0.8}},
        {"label": "Clone 2", "bands": {300: 0.7}},
        {"label": "Clone 3", "bands": {1500: 0.75}},
        {"label": "Clone 4", "bands": {1500: 0.85}},
        {"label": "Clone 5", "bands": {300: 0.65}},
        {"label": "+ctrl", "bands": {1500: 0.9}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

# RT-PCR: gene expression across tissues
RT_PCR_EXPERIMENT = {
    "name": "RT-PCR tissue expression",
    "is_dna": True,
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Brain", "bands": {600: 0.9, 300: 0.85}},
        {"label": "Liver", "bands": {600: 0.3, 300: 0.9}},
        {"label": "Heart", "bands": {600: 0.7, 300: 0.4}},
        {"label": "Kidney", "bands": {600: 0.5, 300: 0.6}},
        {"label": "Lung", "bands": {600: 0.15, 300: 0.75}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

# Lookup by name
EXPERIMENT_PRESETS = {
    "dose_response": DEFAULT_EXPERIMENT,
    "apoptosis": APOPTOSIS_EXPERIMENT,
    "signaling": SIGNALING_EXPERIMENT,
    "expression": EXPRESSION_EXPERIMENT,
    "restriction_digest": RESTRICTION_DIGEST_EXPERIMENT,
    "dna_default": DEFAULT_DNA_EXPERIMENT,
    "pcr": PCR_EXPERIMENT,
    "cloning": CLONING_EXPERIMENT,
    "rt_pcr": RT_PCR_EXPERIMENT,
}


# ── Fast pyramid Gaussian blur & camera hot-pixel cache ─────────────────

_HOT_SEED = 20260924
_HOT_FRACTION = 1.2e-4
_hot_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast pyramid Gaussian blur for 2D or 3D float32 arrays.

    Large kernels downsample by a power of two (INTER_AREA), blur at low
    resolution, and upsample back (INTER_LINEAR) so cost stays ~constant.
    """
    if sigma <= 0.3:
        return img
    if sigma < 0.7:
        return cv2.GaussianBlur(img, (3, 3), sigma)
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


def _hot_pixels(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(flat pixel indices, dark-current amplitude at 50 ms) cached by shape."""
    if shape not in _hot_cache:
        rng = np.random.default_rng(_HOT_SEED + shape[0] * 31 + shape[1])
        n = max(1, int(_HOT_FRACTION * shape[0] * shape[1]))
        idx = rng.choice(shape[0] * shape[1], n, replace=False)
        amp = rng.uniform(10.0, 34.0, n).astype(np.float32)
        _hot_cache[shape] = (idx, amp)
    return _hot_cache[shape]


def _smooth_noise(
    rng: np.random.Generator,
    ih: int,
    iw: int,
    grid_div: int,
    std: float,
    post_sigma: float,
) -> np.ndarray:
    """Lattice-free smooth 2D Gaussian mottle field."""
    gh = max(4, ih // grid_div)
    gw = max(4, iw // grid_div)
    field = rng.normal(0.0, std, (gh, gw)).astype(np.float32)
    field = cv2.GaussianBlur(field, (0, 0), 1.4)
    field = cv2.resize(field, (iw, ih), interpolation=cv2.INTER_CUBIC)
    return _fast_blur(field, post_sigma)


def _smooth_1d_wave(
    rng: np.random.Generator,
    length: int,
    n_knots: int,
    amplitude: float,
) -> np.ndarray:
    """Smooth 1D organic waviness curve (e.g., gel edge or dye front)."""
    knots = rng.normal(0.0, amplitude, max(3, n_knots)).astype(np.float32)
    knots = cv2.GaussianBlur(knots.reshape(1, -1), (1, 5), 0).ravel()
    curve = cv2.resize(
        knots.reshape(1, -1), (length, 1), interpolation=cv2.INTER_CUBIC
    ).ravel()
    return curve


class GelDocSim:
    """Gel electrophoresis / western blot imaging simulator.

    Parameters
    ----------
    n_lanes : int
        Number of lanes (including ladder lanes).
    gel_type : str
        'western' (chemiluminescent blot), 'dna' / 'agarose' (UV EtBr/SYBR
        agarose DNA gel), or 'coomassie' (white-light SDS-PAGE protein gel).
    experiment : dict or str, optional
        Experiment definition dict or preset name from EXPERIMENT_PRESETS.
    ladder : list of float, optional
        Molecular weight (kDa) or DNA fragment size (bp) ladder markers.
    seed : int
        Random seed for reproducible gel structure, artifacts, and sensor noise.
    viewport_width, viewport_height : int
        Output camera image dimensions.
    """

    instrument_class: str = "gel_doc"
    supports_transmitted: bool = False
    continuous: bool = False
    wellplate_supported: bool = False
    sample_capabilities: dict = {
        "instrument_class": "gel_doc",
        "supports_transmitted": False,
        "supports_epi": False,
    }

    def __init__(
        self,
        n_lanes: int = 8,
        gel_type: str = "western",
        experiment=None,
        ladder: list | None = None,
        seed: int = 42,
        viewport_width: int = 512,
        viewport_height: int = 512,
        migration_progress: float = 1.0,
        migration_speed: float = 0.014,
    ):
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._cam_rng = np.random.default_rng(seed + 10007)
        self.n_lanes = n_lanes
        self.rgb_mode = True
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self._migration_progress = float(np.clip(migration_progress, 0.02, 1.0))
        self._migration_speed = float(max(1e-4, migration_speed))
        self._time = 0.0

        # Normalize requested gel modality
        raw_type = str(gel_type).lower().strip()
        if raw_type in ("dna", "agarose", "etbr", "sybr"):
            self._modality = "agarose"
            self.gel_type = "agarose" if raw_type == "agarose" else raw_type
        elif raw_type == "western":
            self._modality = "western"
            self.gel_type = "western"
        else:
            self._modality = "coomassie"
            self.gel_type = "coomassie"

        # SimulationBridge interface
        self.mode = 0
        self.width = 512
        self.height = 512
        self._gel_width = 512
        self._gel_height = 512
        self.camera_offset = np.array([0.0, 0.0], dtype=np.float64)
        self.focal_plane = 0.0
        self.state_devices = {}
        self.current_objectiv = 10
        self._objectif_dict = {"10x": 10, "20x": 20, "40x": 40}

        # Internal supersampled render buffer (2x -> 1024x1024, fast & crisp)
        self.internal_scale = 2
        self._iw = self._gel_width * self.internal_scale
        self._ih = self._gel_height * self.internal_scale

        # Experiment (accept dict or preset name string)
        if isinstance(experiment, str):
            self._experiment = EXPERIMENT_PRESETS.get(experiment, DEFAULT_EXPERIMENT)
        elif experiment is not None:
            self._experiment = experiment
        elif self._modality == "agarose":
            self._experiment = (
                DEFAULT_DNA_EXPERIMENT if n_lanes >= 8 else RESTRICTION_DIGEST_EXPERIMENT
            )
        else:
            self._experiment = DEFAULT_EXPERIMENT

        self._is_dna = bool(
            self._experiment.get("is_dna", False) or self._modality == "agarose"
        )
        self._conditions = list(self._experiment["conditions"][:n_lanes])
        while len(self._conditions) < n_lanes:
            self._conditions.append({"label": "Empty", "bands": {}})

        # Auto-select agarose modality when a DNA experiment is supplied
        if self._experiment.get("is_dna", False) and self._modality != "agarose":
            self._modality = "agarose"
            self.gel_type = "agarose"

        # Ladder — auto-select DNA or protein ladder
        if ladder:
            self._ladder = list(ladder)
        elif self._is_dna:
            self._ladder = list(DNA_LADDER_1KB)
        else:
            self._ladder = list(MW_LADDER_BROAD)

        # Modality palettes (linear radiance units before exposure & bias)
        if self._modality == "western":
            self._bg = WESTERN_BG.copy()
            self._band_color = WESTERN_BAND.copy()
            self._lane_bg = WESTERN_LANE_BG.copy()
        elif self._modality == "agarose":
            self._bg = AGAROSE_BG.copy()
            self._band_color = AGAROSE_BAND.copy()
            self._lane_bg = AGAROSE_LANE_BG.copy()
        else:
            self._bg = COOMASSIE_BG.copy()
            self._band_color = COOMASSIE_BAND.copy()
            self._lane_bg = COOMASSIE_LANE_BG.copy()

        # Migration parameters (log-linear: dist = a - b * log10(size))
        if self._is_dna:
            self._mig_a = 1.6
            self._mig_b = 0.38
        else:
            self._mig_a = 1.4
            self._mig_b = 0.58

        # Slab & lane geometry (slab framed naturally inside the imager platen)
        self._slab_margin_x = float(self._rng.uniform(0.055, 0.072))
        self._slab_margin_y = float(self._rng.uniform(0.055, 0.072))
        self._lane_margin = self._slab_margin_x + 0.032
        self._lane_gap = 0.015
        self._compute_lane_geometry()

        # Gel "smile" (or occasional slight frown) — thermal gradient across gel
        center = (n_lanes - 1) / 2.0
        smile_strength = float(self._rng.uniform(0.014, 0.044))
        smile_sign = 1.0 if self._rng.random() > 0.16 else -0.45
        self._smile_strength = smile_strength
        self._smile_sign = smile_sign
        self._lane_mig_offset = np.array(
            [
                smile_sign * smile_strength * ((i - center) / max(1.0, center)) ** 2
                for i in range(n_lanes)
            ],
            dtype=np.float64,
        )
        # Per-lane slight migration jitter (loading / buffer variation)
        self._lane_mig_offset += self._rng.normal(0.0, 0.0085, n_lanes)

        # Per-seed gel-running calibration variation (gel %, voltage, run time)
        self._mig_a_jitter = float(self._rng.uniform(-0.035, 0.035))
        self._mig_b_jitter = float(self._rng.uniform(-0.020, 0.020))

        # Per-lane loading concentration variation
        self._lane_loading = np.exp(self._rng.normal(0.0, 0.14, n_lanes))

        # Pre-rendered linear radiance buffer (HDR float32) + uint8 compat copy
        self._gel_linear: np.ndarray | None = None
        self._gel_full: np.ndarray | None = None
        self._static_cache: dict | None = None
        self._vignette_cache: dict[tuple[int, int], np.ndarray] = {}
        self._vignette_center = (
            float(self._rng.uniform(-0.08, 0.08)),
            float(self._rng.uniform(-0.08, 0.08)),
        )
        self._render_full()

    def start_electrophoresis(self, progress: float = 0.08, speed: float = 0.014) -> None:
        """Start continuous electrophoretic migration from loading wells."""
        self._migration_progress = float(np.clip(progress, 0.02, 1.0))
        self._migration_speed = float(max(1e-4, speed))
        self._time = 0.0
        self._render_dynamic_bands()

    def step(self, dt: float = 1.0) -> None:
        """Advance electrophoretic migration smoothly (or subtle ECL/UV drift at endpoint)."""
        dt = float(dt)
        if dt <= 0.0:
            return
        self._time += dt
        if self._migration_progress < 1.0:
            self._migration_progress = float(
                min(1.0, self._migration_progress + self._migration_speed * dt)
            )
            self._render_dynamic_bands()

    def step_autonomous(self, dt: float = 1.0) -> None:
        """Background dynamics — same as step."""
        self.step(dt)

    def reset(self, seed: int | None = None) -> None:
        """Reset camera noise RNG (and optionally re-render with a new seed)."""
        if seed is not None and seed != self._seed:
            self._seed = seed
            self._rng = np.random.default_rng(seed)
            self._cam_rng = np.random.default_rng(seed + 10007)
            self._static_cache = None
            self._render_full()
        else:
            self._cam_rng = np.random.default_rng(self._seed + 10007)

    def _compute_lane_geometry(self):
        """Compute lane centers and slightly varied comb-tooth lane widths."""
        n = self.n_lanes
        total_margin = 2.0 * self._lane_margin
        total_gap = (n - 1) * self._lane_gap
        available = 1.0 - total_margin - total_gap
        nominal_w = available / n
        self._lane_width = nominal_w

        scales = self._rng.normal(1.0, 0.045, n)
        scales = np.clip(scales, 0.88, 1.12)
        scales = scales / scales.mean()
        self._lane_widths = nominal_w * scales

        self._lane_centers = []
        x = self._lane_margin
        for i in range(n):
            cx = x + self._lane_widths[i] / 2.0
            self._lane_centers.append(float(cx))
            x += self._lane_widths[i] + self._lane_gap

    def _mw_to_distance(self, mw_kda: float) -> float:
        """Convert molecular weight (kDa) or DNA size (bp) to migration fraction."""
        if mw_kda <= 0:
            return 1.0
        a = self._mig_a + getattr(self, "_mig_a_jitter", 0.0)
        b = self._mig_b + getattr(self, "_mig_b_jitter", 0.0)
        d = a - b * np.log10(mw_kda)
        return float(np.clip(d, 0.03, 0.94))

    # ── Slab / Membrane / Platen Masks ──────────────────────────────────

    def _build_slab_mask(
        self,
        ih: int,
        iw: int,
        x0: int,
        x1: int,
        y0: int,
        y1: int,
        rng: np.random.Generator,
        cut_corner: bool = False,
        wave_amp: float = 1.6,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build a soft-antialiased gel/membrane slab mask and its rim edge mask.

        Returns (slab_mask, rim_mask) as float32 arrays in [0, 1].
        """
        s = self.internal_scale
        yy, xx = np.mgrid[0:ih, 0:iw].astype(np.float32)

        # Organic gentle waviness along the 4 cut edges (very subtle, nearly straight)
        top_w = _smooth_1d_wave(rng, iw, 5, wave_amp * s)
        bot_w = _smooth_1d_wave(rng, iw, 5, wave_amp * s)
        left_w = _smooth_1d_wave(rng, ih, 5, wave_amp * s)
        right_w = _smooth_1d_wave(rng, ih, 5, wave_amp * s)

        d_left = xx - (x0 + left_w[:, None])
        d_right = (x1 + right_w[:, None]) - xx
        d_top = yy - (y0 + top_w[None, :])
        d_bot = (y1 + bot_w[None, :]) - yy

        signed_dist = np.minimum(np.minimum(d_left, d_right), np.minimum(d_top, d_bot))

        # Authentic 45-degree chamfered orientation cut corner (Western membrane)
        if cut_corner:
            cut_sz = float(0.052 * iw)
            # Distance inward from top-right chamfer plane
            d_chamfer = ((x1 - xx) + (yy - y0) - cut_sz) * 0.7071
            signed_dist = np.minimum(signed_dist, d_chamfer)

        # Smooth antialiased interior mask
        edge_soft = max(1.0, 0.9 * s)
        slab_mask = np.clip((signed_dist + 0.5 * edge_soft) / edge_soft, 0.0, 1.0)
        # Thin perimeter rim centered near signed_dist = 0..1.5*s
        rim_width = max(1.2, 1.3 * s)
        rim_mask = np.exp(-0.5 * ((signed_dist - 0.5 * s) / rim_width) ** 2).astype(
            np.float32
        )
        return slab_mask.astype(np.float32), rim_mask

    # ── Main Pre-Render ─────────────────────────────────────────────────

    def _render_full(self):
        """Pre-render the complete linear HDR gel image at internal resolution."""
        self._static_cache = None
        if self._modality == "western":
            linear = self._render_western()
        elif self._modality == "agarose":
            linear = self._render_agarose()
        else:
            linear = self._render_coomassie()

        self._gel_linear = linear.astype(np.float32)
        self._gel_full = np.clip(linear, 0.0, 255.0).astype(np.uint8)

    def _render_dynamic_bands(self):
        """Fast re-render of migrating bands onto the cached static slab/background."""
        if self._static_cache is None:
            self._render_full()
            return
        if self._modality == "agarose":
            linear = self._compose_agarose_bands(self._static_cache)
        elif self._modality == "western":
            linear = self._compose_western_bands(self._static_cache)
        else:
            linear = self._compose_coomassie_bands(self._static_cache)
        self._gel_linear = linear.astype(np.float32)
        self._gel_full = np.clip(linear, 0.0, 255.0).astype(np.uint8)

    def _lane_geometry_px(self):
        """Return (slab_x0, slab_x1, slab_y0, slab_y1, gel_top, gel_bot, gel_h)."""
        iw, ih = self._iw, self._ih
        sx0 = int(self._slab_margin_x * iw)
        sx1 = iw - sx0
        sy0 = int(self._slab_margin_y * ih)
        sy1 = ih - sy0

        if self._modality == "western":
            gel_top = sy0 + int(0.055 * (sy1 - sy0))
            gel_bot = sy1 - int(0.055 * (sy1 - sy0))
        elif self._modality == "coomassie":
            # Shallow authentic comb-tooth cutout at top of polyacrylamide slab
            gel_top = sy0 + int(0.058 * (sy1 - sy0))
            gel_bot = sy1 - int(0.052 * (sy1 - sy0))
        else:
            # Leave room at top of agarose slab for indented loading wells
            gel_top = sy0 + int(0.090 * (sy1 - sy0))
            gel_bot = sy1 - int(0.048 * (sy1 - sy0))
        return sx0, sx1, sy0, sy1, gel_top, gel_bot, gel_bot - gel_top

    # ── Modality 1: Chemiluminescent Western Blot ───────────────────────

    def _render_western(self) -> np.ndarray:
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        rng = self._rng
        sx0, sx1, sy0, sy1, gel_top, gel_bot, gel_h = self._lane_geometry_px()

        # 1. Pitch-dark imager platen background (cool-neutral sCMOS floor)
        img = np.empty((ih, iw, 3), dtype=np.float32)
        img[:, :] = np.array([7.0, 7.5, 8.2], dtype=np.float32)
        stage_mottle = _smooth_noise(rng, ih, iw, 24 * s, 1.4, 8.0 * s)
        img += stage_mottle[:, :, None]

        # 2. PVDF / nitrocellulose membrane with cut orientation corner
        slab_mask, rim_mask = self._build_slab_mask(
            ih, iw, sx0, sx1, sy0, sy1, rng, cut_corner=True, wave_amp=0.35
        )

        # Membrane auto-background: slightly brighter than platen due to ECL
        # chemiluminescent reagent + blocking moisture + settling gradient
        mem_base = np.array([22.0, 22.6, 23.6], dtype=np.float32)
        mem_lo = _smooth_noise(rng, ih, iw, 20 * s, 5.8, 10.0 * s)
        mem_mid = _smooth_noise(rng, ih, iw, 6 * s, 2.5, 3.2 * s)
        # Subtle top-to-bottom antibody incubation settling gradient
        ab_grad = np.linspace(-2.8, 5.2, ih, dtype=np.float32)[:, None]
        # Subtle organic wet-ECL blotch patches near edges
        wet_patch = np.clip(_smooth_noise(rng, ih, iw, 14 * s, 7.5, 7.0 * s) - 2.5, 0.0, 16.0)
        mem_lum = mem_lo + mem_mid + ab_grad + wet_patch * (0.28 + 0.72 * (1.0 - _fast_blur(slab_mask, 16.0 * s)))
        mem_rgb = mem_base[None, None, :] + mem_lum[:, :, None] * np.array([0.98, 0.99, 1.01], dtype=np.float32)

        # Composite membrane onto dark imager stage
        img = img * (1.0 - slab_mask[:, :, None]) + mem_rgb * slab_mask[:, :, None]

        # Subtle faint brighter/darker membrane cut edge (reagent pools slightly at edge)
        edge_var = np.clip(0.50 + _smooth_noise(rng, ih, iw, 12 * s, 0.48, 4.5 * s), 0.1, 1.35)
        img += (rim_mask * edge_var * 9.0)[:, :, None] * np.array([0.97, 0.98, 1.0], dtype=np.float32)

        # Ultra-faint horizontal resolving-gel transfer top edge (no comb boxes!)
        tx_y = gel_top - int(0.010 * ih)
        yy = np.arange(ih, dtype=np.float32)
        transfer_line = np.exp(-0.5 * ((yy - tx_y) / (2.5 * s)) ** 2)[:, None] * slab_mask
        img += (transfer_line * 2.5)[:, :, None]

        # Consistent faint non-specific cross-reactive ghost bands across sample lanes
        n_ghosts = int(rng.integers(2, 4))
        ghost_mws = rng.uniform(18.0, 140.0, n_ghosts)
        ghost_ints = rng.uniform(0.032, 0.072, n_ghosts)

        # Subtle membrane dust / reagent precipitate specks baked into static membrane base
        self._add_specks(img, rng, n_specks=5, bright=True, tint=np.array([150.0, 153.0, 158.0], dtype=np.float32), slab_mask=slab_mask)

        self._static_cache = {
            "base": img.copy(),
            "slab_mask": slab_mask,
            "gel_top": gel_top,
            "gel_h": gel_h,
            "ghost_mws": ghost_mws,
            "ghost_ints": ghost_ints,
            "band_seed": int(rng.integers(0, 2**31 - 1)),
        }
        return self._compose_western_bands(self._static_cache)

    def _compose_western_bands(self, cache: dict) -> np.ndarray:
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        slab_mask = cache["slab_mask"]
        gel_top = cache["gel_top"]
        gel_h = cache["gel_h"]
        rng = np.random.default_rng(cache["band_seed"])
        prog = float(self._migration_progress)

        signal = np.zeros((ih, iw), dtype=np.float32)
        for lane_idx, (cx_frac, condition) in enumerate(
            zip(self._lane_centers, self._conditions)
        ):
            lw = self._lane_widths[lane_idx]
            lane_left = int((cx_frac - lw / 2.0) * iw)
            lane_right = int((cx_frac + lw / 2.0) * iw)
            mig_offset = float(self._lane_mig_offset[lane_idx]) * prog

            if condition.get("is_ladder"):
                self._draw_ladder_lane(
                    signal, lane_left, lane_right, gel_top, gel_h,
                    lane_idx, rng, mig_offset=mig_offset, prog=prog,
                )
            elif condition.get("bands"):
                self._draw_sample_lane(
                    signal, lane_left, lane_right, gel_top, gel_h,
                    condition, lane_idx, rng, mig_offset=mig_offset,
                    ghost_mws=cache["ghost_mws"], ghost_ints=cache["ghost_ints"],
                    prog=prog,
                )

        signal *= slab_mask
        tight = _fast_blur(signal, 2.0 * s)
        medium = _fast_blur(signal, 6.2 * s)
        wide = _fast_blur(signal, 16.5 * s)
        bloomed = signal + 0.28 * tight + 0.13 * medium + 0.036 * wide

        img = cache["base"] + bloomed[:, :, None] * self._band_color[None, None, :]
        return np.clip(img, 0.0, 650.0)

    # ── Modality 2: UV-Transilluminated Agarose DNA Gel (EtBr / SYBR) ───

    def _render_agarose(self) -> np.ndarray:
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        rng = self._rng
        sx0, sx1, sy0, sy1, gel_top, gel_bot, gel_h = self._lane_geometry_px()

        # 1. Dark UV transilluminator stage / platen border
        img = np.empty((ih, iw, 3), dtype=np.float32)
        img[:, :] = np.array([7.0, 4.2, 3.0], dtype=np.float32)
        # Subtle recessed UV glass window slightly outside the agarose slab
        pad_g = int(0.025 * iw)
        win_mask = np.zeros((ih, iw), dtype=np.float32)
        win_mask[max(0, sy0 - pad_g):min(ih, sy1 + pad_g),
                 max(0, sx0 - pad_g):min(iw, sx1 + pad_g)] = 1.0
        win_mask = _fast_blur(win_mask, 2.5 * s)
        img += win_mask[:, :, None] * np.array([4.0, 2.2, 1.5], dtype=np.float32)

        # 2. Translucent glowing agarose slab
        slab_mask, rim_mask = self._build_slab_mask(
            ih, iw, sx0, sx1, sy0, sy1, rng, cut_corner=False, wave_amp=0.42
        )

        # UV transilluminator soft illumination field + faint fluorescent UV lamp tube glow
        yy, xx = np.mgrid[0:ih, 0:iw].astype(np.float32)
        xn = (xx - iw / 2.0) / (iw / 2.0)
        yn = (yy - ih / 2.0) / (ih / 2.0)
        uv_field = np.clip(1.06 - 0.20 * (xn * xn + 0.85 * yn * yn), 0.70, 1.10)
        # Subtle parallel UV transilluminator tube modulation under the frosted filter glass
        n_tubes = float(rng.choice([4.0, 5.0, 6.0]))
        tube_phase = float(rng.uniform(0.0, np.pi))
        tube_glow = 1.0 + 0.048 * np.cos(n_tubes * np.pi * (yy / ih) + tube_phase)
        uv_field = uv_field * tube_glow

        # Agarose matrix uneven EtBr thickness / background fluorescence
        gel_lo = _smooth_noise(rng, ih, iw, 20 * s, 0.085, 10.0 * s)
        gel_mid = _smooth_noise(rng, ih, iw, 6 * s, 0.035, 3.0 * s)

        # Authentic EtBr/SYBR counter-migration dye-depletion boundary!
        # Positively charged EtBr migrates UPWARD toward cathode, leaving a clearly
        # visible smooth darker depleted zone across the lower ~24% of the slab.
        y_slab_frac = np.clip((yy - sy0) / max(1.0, float(sy1 - sy0)), 0.0, 1.0)
        smile_curve = self._smile_sign * self._smile_strength * 0.45 * (xn * xn)
        dye_wave = _smooth_1d_wave(rng, iw, 12, 0.012)[None, :]
        dye_front_y = 0.74 + smile_curve + dye_wave
        etbr_counter = 1.04 - 0.36 * 0.5 * (1.0 + np.tanh((y_slab_frac - dye_front_y) / 0.055))
        # Also subtle upper enrichment just below the wells
        etbr_counter += 0.06 * np.exp(-((y_slab_frac - 0.38) / 0.26) ** 2)

        slab_base = np.array([84.0, 37.5, 13.5], dtype=np.float32)
        slab_gain = np.clip(uv_field * etbr_counter + gel_lo + gel_mid, 0.40, 1.38)
        slab_rgb = slab_base[None, None, :] * slab_gain[:, :, None]

        # Subtle inner shadow just inside the gel meniscus wall
        inner_dist_blur = _fast_blur(slab_mask, 5.5 * s)
        inner_wall = np.clip((1.0 - inner_dist_blur) * slab_mask * 2.2, 0.0, 1.0)
        slab_rgb *= (1.0 - 0.16 * inner_wall[:, :, None])

        # Composite glowing agarose slab onto UV platen
        img = img * (1.0 - slab_mask[:, :, None]) + slab_rgb * slab_mask[:, :, None]

        # Softer, organically varied translucent agarose bevel rim (stronger near corners/meniscus)
        rim_soft = _fast_blur(rim_mask, 0.75 * s)
        rim_mod = np.clip(0.75 + _smooth_noise(rng, ih, iw, 10 * s, 0.34, 4.0 * s), 0.32, 1.45)
        corner_boost = 1.0 + 0.38 * np.clip(xn * xn + yn * yn - 0.7, 0.0, 1.0)
        rim_glow = (rim_soft * rim_mod * corner_boost)[:, :, None] * np.array([56.0, 28.0, 11.0], dtype=np.float32)
        img += rim_glow

        # 3. Loading wells (3D beveled rounded-corner comb slots + trapped genomic DNA)
        well_h = max(5, int(0.026 * ih))
        well_top = gel_top - int(0.036 * ih)
        well_bot = well_top + well_h

        wells_signal = np.zeros((ih, iw), dtype=np.float32)
        for lane_idx, (cx_frac, condition) in enumerate(
            zip(self._lane_centers, self._conditions)
        ):
            lw = self._lane_widths[lane_idx]
            lane_left = int((cx_frac - lw / 2.0) * iw)
            lane_right = int((cx_frac + lw / 2.0) * iw)
            pad = max(2, int(0.08 * (lane_right - lane_left)))
            wl = lane_left + pad
            wr = lane_right - pad
            has_sample = bool(condition.get("is_ladder") or condition.get("bands"))
            loading = float(self._lane_loading[lane_idx])
            self._draw_agarose_well(
                img, wells_signal, wl, wr, well_top, well_bot, has_sample, loading, rng
            )

        # Tiny occasional air-bubble specks inside the agarose slab
        self._add_agarose_bubbles(img, rng, slab_mask, n_bubbles=7)

        self._static_cache = {
            "base": img.copy(),
            "slab_mask": slab_mask,
            "wells_signal": wells_signal,
            "gel_top": gel_top,
            "gel_h": gel_h,
            "band_seed": int(rng.integers(0, 2**31 - 1)),
        }
        return self._compose_agarose_bands(self._static_cache)

    def _compose_agarose_bands(self, cache: dict) -> np.ndarray:
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        slab_mask = cache["slab_mask"]
        gel_top = cache["gel_top"]
        gel_h = cache["gel_h"]
        rng = np.random.default_rng(cache["band_seed"])
        prog = float(self._migration_progress)

        signal = cache["wells_signal"].copy()
        for lane_idx, (cx_frac, condition) in enumerate(
            zip(self._lane_centers, self._conditions)
        ):
            lw = self._lane_widths[lane_idx]
            lane_left = int((cx_frac - lw / 2.0) * iw)
            lane_right = int((cx_frac + lw / 2.0) * iw)
            mig_offset = float(self._lane_mig_offset[lane_idx]) * prog
            loading = float(self._lane_loading[lane_idx])

            if condition.get("is_ladder"):
                self._draw_ladder_lane(
                    signal, lane_left, lane_right, gel_top, gel_h,
                    lane_idx, rng, mig_offset=mig_offset, prog=prog,
                )
            elif condition.get("bands"):
                self._draw_sample_lane(
                    signal, lane_left, lane_right, gel_top, gel_h,
                    condition, lane_idx, rng, mig_offset=mig_offset, prog=prog,
                )

            # Faint lower-MW primer-dimer / dye-front cloud migrating near bottom of loaded lanes
            if condition.get("bands"):
                cx = (lane_left + lane_right) // 2
                cloud_dist = np.clip((0.865 + mig_offset * 0.7) * prog, 0.04, 0.94)
                cloud_y = gel_top + int(cloud_dist * gel_h)
                cloud_rx = max(4.0, (lane_right - lane_left) * (0.40 + 0.06 * prog))
                cloud_ry = max(5.0, (0.016 + 0.022 * prog) * gel_h)
                cloud_amp = float(rng.uniform(0.12, 0.24) * np.clip(loading, 0.65, 1.4))
                self._add_gaussian_cloud(signal, cx, cloud_y, cloud_rx, cloud_ry, cloud_amp)

        signal *= slab_mask

        # EtBr optical bloom + natural orange-to-yellow-white bright core rolloff
        tight = _fast_blur(signal, 1.5 * s)
        medium = _fast_blur(signal, 4.8 * s)
        wide = _fast_blur(signal, 14.0 * s)
        bloomed = signal + 0.22 * tight + 0.11 * medium + 0.035 * wide

        etbr_primary = np.array([255.0, 128.0, 26.0], dtype=np.float32)
        img = cache["base"] + bloomed[:, :, None] * etbr_primary[None, None, :]

        core_excess = np.clip(bloomed - 0.62, 0.0, None)
        img[:, :, 1] += core_excess * 118.0
        img[:, :, 2] += core_excess * 96.0
        return np.clip(img, 0.0, 650.0)

    def _draw_agarose_well(
        self,
        img: np.ndarray,
        signal: np.ndarray,
        wl: int,
        wr: int,
        wt: int,
        wb: int,
        has_sample: bool,
        loading: float,
        rng: np.random.Generator,
    ) -> None:
        """Render a translucent 3D beveled rounded-corner agarose loading well."""
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        y0 = max(0, wt - 4 * s)
        y1 = min(ih, wb + 5 * s)
        x0 = max(0, wl - 4 * s)
        x1 = min(iw, wr + 4 * s)
        if y0 >= y1 or x0 >= x1:
            return

        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        cx_w = 0.5 * (wl + wr)
        cy_w = 0.5 * (wt + wb)
        hx = max(2.0, 0.5 * (wr - wl))
        hy = max(2.0, 0.5 * (wb - wt))
        rc = min(2.4 * s, hy * 0.45)

        # Rounded-rectangle signed distance (negative inside pocket, positive outside)
        qx = np.abs(xx - cx_w) - (hx - rc)
        qy = np.abs(yy - cy_w) - (hy - rc)
        sd = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - rc

        # Softly beveled recessed pocket interior (comb slot depth)
        pocket = np.clip((-sd + 0.6 * s) / (1.8 * s), 0.0, 1.0)
        # Inner floor bevel shadow (darker near top comb wall, subtle inner meniscus bottom wall)
        top_shadow = np.exp(-0.5 * ((yy - (wt + 1.4 * s)) / (1.8 * s)) ** 2) * pocket
        inner_floor = np.clip((-sd - 1.2 * s) / (1.8 * s), 0.0, 1.0)
        img[y0:y1, x0:x1] *= (1.0 - 0.30 * pocket - 0.14 * inner_floor - 0.16 * top_shadow)[:, :, None]

        # Subtle asymmetric meniscus rim: gentle dark inner wall + soft bright outer/bottom lip
        outer_rim = np.exp(-0.5 * ((sd - 0.6 * s) / (1.2 * s)) ** 2)
        bot_bias = 0.55 + 0.65 * np.clip((yy - cy_w) / max(1.0, hy), -0.5, 1.0)
        img[y0:y1, x0:x1] += (outer_rim * bot_bias)[:, :, None] * np.array([22.0, 10.5, 4.2], dtype=np.float32)

        # Residual trapped high-MW genomic/template DNA fluorescence along the bottom lip
        if has_sample:
            trap_amp = float(rng.uniform(0.16, 0.46) * np.clip(loading, 0.6, 1.5))
            hx_m = np.clip((xx - wl) / max(1.0, 2.2 * s), 0.0, 1.0) * np.clip(
                (wr - xx) / max(1.0, 2.2 * s), 0.0, 1.0
            )
            vy = np.exp(-0.5 * ((yy - (wb + 0.4 * s)) / (1.5 * s)) ** 2)
            wob = 0.72 + 0.48 * np.sin((xx - wl) / max(3.0, (wr - wl) * 0.24) + rng.uniform(0, 6.28))
            signal[y0:y1, x0:x1] += trap_amp * hx_m * vy * wob

    def _add_gaussian_cloud(
        self,
        buf: np.ndarray,
        cx: int,
        cy: int,
        rx: float,
        ry: float,
        amp: float,
    ) -> None:
        ih, iw = buf.shape
        x0 = max(0, int(cx - 3.0 * rx))
        x1 = min(iw, int(cx + 3.0 * rx) + 1)
        y0 = max(0, int(cy - 3.0 * ry))
        y1 = min(ih, int(cy + 3.0 * ry) + 1)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        g = np.exp(-0.5 * (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
        buf[y0:y1, x0:x1] += amp * g

    def _add_agarose_bubbles(
        self,
        img: np.ndarray,
        rng: np.random.Generator,
        slab_mask: np.ndarray,
        n_bubbles: int = 6,
    ) -> None:
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        for _ in range(n_bubbles):
            by = int(rng.integers(int(0.12 * ih), int(0.88 * ih)))
            bx = int(rng.integers(int(0.10 * iw), int(0.90 * iw)))
            if slab_mask[by, bx] < 0.8:
                continue
            r = float(rng.uniform(1.0, 2.4) * s)
            pad = int(r * 2.5) + 2
            y0, y1 = max(0, by - pad), min(ih, by + pad + 1)
            x0, x1 = max(0, bx - pad), min(iw, bx + pad + 1)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dist = np.hypot(xx - bx, yy - by)
            ring = np.exp(-0.5 * ((dist - r) / (0.45 * s)) ** 2)
            core = np.exp(-0.5 * (dist / (0.6 * r)) ** 2)
            img[y0:y1, x0:x1] *= (1.0 - 0.18 * core[:, :, None])
            img[y0:y1, x0:x1] += ring[:, :, None] * np.array([42.0, 20.0, 8.0], dtype=np.float32)

    # ── Modality 3: White-Light Coomassie SDS-PAGE Gel ──────────────────

    def _render_coomassie(self) -> np.ndarray:
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        rng = self._rng
        sx0, sx1, sy0, sy1, gel_top, gel_bot, gel_h = self._lane_geometry_px()

        # 1. White-light transilluminator lightbox surface
        yy, xx = np.mgrid[0:ih, 0:iw].astype(np.float32)
        xn = (xx - iw / 2.0) / (iw / 2.0)
        yn = (yy - ih / 2.0) / (ih / 2.0)
        # Authentic smooth lightbox illumination falloff toward corners (no artificial inset frame)
        r2 = (xn - self._vignette_center[0]) ** 2 + (yn - self._vignette_center[1]) ** 2
        lightbox_falloff = np.clip(1.03 - 0.14 * r2, 0.76, 1.04)
        lightbox_mottle = _smooth_noise(rng, ih, iw, 28 * s, 2.2, 12.0 * s)
        lightbox = (
            np.array([234.0, 235.0, 232.0], dtype=np.float32)[None, None, :]
            * lightbox_falloff[:, :, None]
            + lightbox_mottle[:, :, None]
        )

        # 2. Polyacrylamide gel slab with shallow comb-tooth cutout wells along top edge
        base_slab, _ = self._build_slab_mask(
            ih, iw, sx0, sx1, sy0, sy1, rng, cut_corner=False, wave_amp=0.45
        )

        # Carve shallow U-shaped comb-tooth wells into the top edge of the polyacrylamide gel
        well_floor_y = gel_top - int(0.014 * ih)
        notch_mask = np.zeros((ih, iw), dtype=np.float32)
        well_rim_od = np.zeros((ih, iw), dtype=np.float32)
        for lane_idx, (cx_frac, condition) in enumerate(
            zip(self._lane_centers, self._conditions)
        ):
            lw = self._lane_widths[lane_idx]
            lane_left = int((cx_frac - lw / 2.0) * iw)
            lane_right = int((cx_frac + lw / 2.0) * iw)
            pad = max(1, int(0.07 * (lane_right - lane_left)))
            wl = lane_left + pad
            wr = lane_right - pad

            y0 = max(0, sy0 - 4 * s)
            y1 = min(ih, well_floor_y + 6 * s)
            x0 = max(0, wl - 4 * s)
            x1 = min(iw, wr + 4 * s)
            wy, wx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            corner_r = max(2.5, 2.8 * s)
            dx_in = np.minimum(wx - wl, wr - wx)
            dy_in = well_floor_y - wy
            d_notch = np.minimum(dx_in, dy_in)
            bl = (wx < wl + corner_r) & (wy > well_floor_y - corner_r)
            br = (wx > wr - corner_r) & (wy > well_floor_y - corner_r)
            if np.any(bl):
                d_notch = np.where(
                    bl,
                    corner_r - np.hypot(wl + corner_r - wx, wy - (well_floor_y - corner_r)),
                    d_notch,
                )
            if np.any(br):
                d_notch = np.where(
                    br,
                    corner_r - np.hypot(wx - (wr - corner_r), wy - (well_floor_y - corner_r)),
                    d_notch,
                )
            cut = np.clip((d_notch + 0.5 * s) / (1.0 * s), 0.0, 1.0)
            notch_mask[y0:y1, x0:x1] = np.maximum(notch_mask[y0:y1, x0:x1], cut)

            # Faint Coomassie residue line along the bottom floor of loaded wells
            has_sample = bool(condition.get("is_ladder") or condition.get("bands"))
            if has_sample:
                hx = np.clip((wx - wl) / (2.0 * s), 0.0, 1.0) * np.clip(
                    (wr - wx) / (2.0 * s), 0.0, 1.0
                )
                vy = np.exp(-0.5 * ((wy - (well_floor_y + 0.8 * s)) / (1.2 * s)) ** 2)
                well_rim_od[y0:y1, x0:x1] += float(rng.uniform(0.14, 0.30)) * hx * vy

        slab_mask = np.clip(base_slab * (1.0 - notch_mask), 0.0, 1.0)

        # Delicate glass-like refractive bevel along the gel silhouette
        grad_x = cv2.Sobel(slab_mask, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(slab_mask, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = np.clip(np.hypot(grad_x, grad_y) * 0.45, 0.0, 1.0)
        edge_mag = _fast_blur(edge_mag, 0.65 * s)

        # 3. Uneven Coomassie destaining optical density cloudiness inside slab
        destain_lo = _smooth_noise(rng, ih, iw, 18 * s, 0.048, 12.0 * s)
        destain_mid = _smooth_noise(rng, ih, iw, 6 * s, 0.020, 4.0 * s)
        edge_pool = np.clip(1.0 - _fast_blur(slab_mask, 16.0 * s), 0.0, 1.0) * slab_mask
        bg_od = np.clip(0.052 + destain_lo + destain_mid + 0.048 * edge_pool, 0.015, 0.22) * slab_mask

        # Subtle minor host-protein background bands in sample lanes
        n_minor = int(rng.integers(2, 4))
        minor_mws = rng.uniform(16.0, 160.0, n_minor)
        minor_ints = rng.uniform(0.035, 0.075, n_minor)

        # Precompute dye front curves for smooth migration
        xs_norm = np.linspace(-1.0, 1.0, iw, dtype=np.float32)
        dye_wave = _smooth_1d_wave(rng, iw, 18, 1.2 * s)
        dye_var = np.clip(0.85 + _smooth_1d_wave(rng, iw, 20, 0.22), 0.45, 1.35)
        spec = np.clip((-grad_x - grad_y) * 0.35, 0.0, 1.0)

        self._static_cache = {
            "lightbox": lightbox,
            "slab_mask": slab_mask,
            "bg_od": bg_od,
            "well_rim_od": well_rim_od,
            "edge_mag": edge_mag,
            "spec": spec,
            "gel_top": gel_top,
            "gel_bot": gel_bot,
            "gel_h": gel_h,
            "minor_mws": minor_mws,
            "minor_ints": minor_ints,
            "xs_norm": xs_norm,
            "dye_wave": dye_wave,
            "dye_var": dye_var,
            "band_seed": int(rng.integers(0, 2**31 - 1)),
            "speck_seed": int(rng.integers(0, 2**31 - 1)),
        }
        return self._compose_coomassie_bands(self._static_cache)

    def _compose_coomassie_bands(self, cache: dict) -> np.ndarray:
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        slab_mask = cache["slab_mask"]
        gel_top = cache["gel_top"]
        gel_h = cache["gel_h"]
        rng = np.random.default_rng(cache["band_seed"])
        prog = float(self._migration_progress)

        band_od = cache["well_rim_od"] * slab_mask
        for lane_idx, (cx_frac, condition) in enumerate(
            zip(self._lane_centers, self._conditions)
        ):
            lw = self._lane_widths[lane_idx]
            lane_left = int((cx_frac - lw / 2.0) * iw)
            lane_right = int((cx_frac + lw / 2.0) * iw)
            mig_offset = float(self._lane_mig_offset[lane_idx]) * prog

            if condition.get("is_ladder"):
                self._draw_ladder_lane(
                    band_od, lane_left, lane_right, gel_top, gel_h,
                    lane_idx, rng, mig_offset=mig_offset, prog=prog,
                )
            elif condition.get("bands"):
                self._draw_sample_lane(
                    band_od, lane_left, lane_right, gel_top, gel_h,
                    condition, lane_idx, rng, mig_offset=mig_offset,
                    ghost_mws=cache["minor_mws"], ghost_ints=cache["minor_ints"],
                    prog=prog,
                )

        # Curved, slightly wavy bromophenol blue dye front migrating smoothly
        yy = np.arange(ih, dtype=np.float32)[:, None]
        dye_y_base = gel_top + int(0.982 * gel_h * prog)
        smile_px = self._smile_sign * self._smile_strength * gel_h * 0.55 * prog
        dye_y_col = dye_y_base + smile_px * (cache["xs_norm"] * cache["xs_norm"]) + cache["dye_wave"]
        dye_sigma = max(1.2, 1.5 * s)
        dye_profile = np.exp(-0.5 * ((yy - dye_y_col[None, :]) / dye_sigma) ** 2).astype(np.float32)
        band_od += (0.44 * dye_profile * cache["dye_var"][None, :]) * slab_mask

        total_od = (cache["bg_od"] + band_od * 1.15) * slab_mask
        total_od = 0.88 * total_od + 0.12 * _fast_blur(total_od, 1.4 * s)

        abs_coeff = np.array([2.25, 1.85, 0.62], dtype=np.float32)
        transmittance = np.exp(-total_od[:, :, None] * abs_coeff[None, None, :])
        img = cache["lightbox"] * transmittance

        img *= (1.0 - 0.16 * cache["edge_mag"][:, :, None])
        img += cache["spec"][:, :, None] * np.array([14.0, 15.0, 16.0], dtype=np.float32)

        speck_rng = np.random.default_rng(cache["speck_seed"])
        self._add_specks(img, speck_rng, n_specks=4, bright=False, tint=np.array([75.0, 78.0, 92.0], dtype=np.float32), slab_mask=None)
        return np.clip(img, 0.0, 255.0)

    def _add_specks(
        self,
        img: np.ndarray,
        rng: np.random.Generator,
        n_specks: int,
        bright: bool,
        tint: np.ndarray,
        slab_mask: np.ndarray | None,
    ) -> None:
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        for _ in range(n_specks):
            dy = int(rng.integers(int(0.05 * ih), int(0.95 * ih)))
            dx = int(rng.integers(int(0.05 * iw), int(0.95 * iw)))
            if slab_mask is not None and slab_mask[dy, dx] < 0.5:
                continue
            r = max(1, int(rng.uniform(0.8, 1.8) * s))
            y0, y1 = max(0, dy - r - 1), min(ih, dy + r + 2)
            x0, x1 = max(0, dx - r - 1), min(iw, dx + r + 2)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            mask = np.exp(-((yy - dy) ** 2 + (xx - dx) ** 2) / max(0.8, r * r))
            alpha = 0.28 * mask[:, :, None]
            if bright:
                img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1.0 - alpha) + tint[None, None, :] * alpha
            else:
                img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1.0 - 0.35 * alpha) + tint[None, None, :] * (0.35 * alpha)

    # ── Vectorized Band & Lane Rendering ────────────────────────────────

    def _draw_band(
        self,
        buf: np.ndarray,
        cx: int,
        cy: int,
        band_width: int,
        band_sigma_y: float,
        intensity: float,
        lane_idx: int,
        rng: np.random.Generator,
        smear: float = 0.0,
        doublet: float = 0.0,
    ) -> None:
        """Draw a physically realistic electrophoresis band into a 2D signal/OD buffer.

        Fully vectorized for speed. Incorporates:
        - Smooth rounded lateral edges + slight overloaded mid-band pillow bulge
        - Natural u-shape / cupped tips (center leads slightly downward, edges curl slightly up)
        - Outer-lane edge-drag tilt consistent with gel smiling
        - Asymmetric vertical profile (sharper leading front, softer trailing edge)
        - Optional downward smear tail and subtle doublet/shoulder fuzziness
        - Organic intra-band horizontal loading undulation + micro-granularity
        """
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        if intensity <= 1e-4 or band_width < 4:
            return

        # Overloaded bands bulge slightly wider horizontally & vertically
        overload = max(0.0, intensity - 0.65)
        eff_w = int(band_width * (1.0 + 0.10 * min(overload, 0.9)))

        # Center-of-band u-shape curvature: edges curl subtly UPWARD toward wells ("smile/horns")
        if self._modality == "agarose":
            cup_amp = -(1.45 + 1.55 * min(intensity, 1.35)) * s + rng.uniform(-0.35, 0.35) * s
        elif self._modality == "coomassie":
            cup_amp = (0.75 + 1.10 * overload) * s + rng.uniform(-0.40, 0.40) * s
        else:
            cup_amp = -(0.65 + 0.95 * min(intensity, 1.25)) * s + rng.uniform(-0.30, 0.30) * s

        # Subtle outer-lane tilt matching gel smile (outermost edges drag slightly up)
        center_lane = (self.n_lanes - 1) / 2.0
        lane_rel = (lane_idx - center_lane) / max(1.0, center_lane)  # -1..+1
        edge_tilt = -self._smile_sign * self._smile_strength * 34.0 * s * lane_rel

        x0 = max(0, cx - eff_w // 2)
        x1 = min(iw, cx + eff_w // 2)
        if x0 >= x1:
            return

        xs = np.arange(x0, x1, dtype=np.float32)
        half_w = max(1.0, eff_w / 2.0)
        x_norm = (xs - cx) / half_w  # -1..+1

        # Smooth rounded horizontal edges + subtle bright edge-"horns" on agarose DNA bands
        edge_soft = 0.14 if self._modality == "agarose" else 0.17
        h_profile = 0.5 * (1.0 + np.tanh((1.0 - np.abs(x_norm)) / edge_soft))
        if self._modality == "agarose":
            # Characteristic agarose DNA edge-curl concentration ("horns" at |x_norm| ~ 0.82)
            horns = 0.16 * np.exp(-((np.abs(x_norm) - 0.82) / 0.14) ** 2) * min(1.0, intensity)
            h_profile = np.clip(h_profile * (1.0 + horns), 0.0, 1.22).astype(np.float32)
        else:
            h_profile = np.clip(h_profile, 0.0, 1.0).astype(np.float32)

        # Per-column vertical offset (quartic+quadratic cup for realistic curved tips + outer tilt)
        y_offsets = (
            cup_amp * (0.45 * (x_norm ** 2) + 0.55 * (x_norm ** 4))
            + edge_tilt * (x_norm * 0.5)
        ).astype(np.float32)

        # Local vertical sigma swells in the middle for bright/overloaded bands
        swell = 0.26 * np.clip(intensity - 0.35, 0.0, 1.2) + 0.36 * min(overload, 0.9)
        bulge = 1.0 + swell * np.exp(-2.0 * x_norm * x_norm)

        max_curve = int(np.ceil(np.max(np.abs(y_offsets)))) + 2
        sig_max = float(band_sigma_y * np.max(bulge))
        up_tail_pad = int(smear * sig_max * 9.0) if self._modality == "agarose" else 0
        y0 = max(0, int(cy - sig_max * 4.0 - up_tail_pad) - max_curve)
        y1 = min(ih, int(cy + sig_max * 4.0 + smear * sig_max * 6.0) + max_curve + 1)
        if y0 >= y1:
            return

        ys = np.arange(y0, y1, dtype=np.float32)
        dy = ys[:, None] - (cy + y_offsets[None, :])  # (H, W)

        # Asymmetric vertical profile: sharper leading front (dy >= 0), softer trailing edge (dy < 0)
        sigma_lead = np.maximum(0.8, band_sigma_y * 0.74 * bulge)[None, :]
        sigma_trail = np.maximum(0.9, band_sigma_y * 1.30 * bulge)[None, :]
        sigma_map = np.where(dy >= 0.0, sigma_lead, sigma_trail)
        band_2d = np.exp(-0.5 * (dy / sigma_map) ** 2).astype(np.float32)

        # Optional subtle doublet / micro-shoulder fuzziness (phosphorylation / degradation)
        if doublet > 0.01:
            d_shift = float(rng.choice([-1.0, 1.0]) * band_sigma_y * rng.uniform(1.0, 1.6))
            dy2 = dy - d_shift
            band_2d += (doublet * np.exp(-0.5 * (dy2 / (band_sigma_y * 1.05)) ** 2)).astype(np.float32)

        # Optional smear tail: overloaded agarose DNA bands trail UPWARD (dy < 0) behind band
        # due to entangled/slow high-MW DNA + gentle forward diffusion tail
        if smear > 0.015:
            if self._modality == "agarose":
                up_len = max(3.0, smear * band_sigma_y * 8.5)
                up_tail = np.where(dy < 0.0, np.exp(dy / up_len), 0.0).astype(np.float32)
                dn_len = max(2.0, smear * band_sigma_y * 3.5)
                dn_tail = np.where(dy > 0.0, np.exp(-dy / dn_len), 0.0).astype(np.float32)
                band_2d = np.maximum(band_2d, np.maximum(up_tail * (0.26 * smear), dn_tail * (0.14 * smear)))
            else:
                tail_len = max(2.0, smear * band_sigma_y * 5.0)
                tail = np.where(dy > 0.0, np.exp(-dy / tail_len), 0.0).astype(np.float32)
                band_2d = np.maximum(band_2d, tail * (0.28 * smear))

        band_2d *= h_profile[None, :] * float(intensity)

        # Organic horizontal loading undulation (a few smooth lobes across the lane)
        bw = x1 - x0
        if bw >= 6:
            n_lobes = max(3, bw // (6 * s))
            col_wobble = rng.normal(1.0, 0.085, n_lobes).astype(np.float32)
            col_wobble = cv2.resize(
                col_wobble.reshape(1, -1), (bw, 1), interpolation=cv2.INTER_LINEAR
            ).ravel()
            band_2d *= np.clip(col_wobble, 0.72, 1.28)[None, :]

        # Subtle micro-granularity (slightly richer dye-precipitate speckle on Coomassie)
        grain_std = 0.09 if self._modality == "coomassie" else 0.035
        grain = rng.normal(1.0, grain_std, band_2d.shape).astype(np.float32)
        if self._modality == "coomassie":
            grain = cv2.GaussianBlur(grain, (0, 0), 0.55)
        band_2d *= np.clip(grain, 0.75, 1.28)

        buf[y0:y1, x0:x1] += band_2d

    def _band_sigma_y(self, size: float, dist: float, intensity: float, is_ladder: bool) -> float:
        """Physically accurate vertical band sigma (internal px).

        Higher-MW / top bands migrate slowly and stay razor-sharp; lower-MW /
        bottom bands diffuse further and appear visibly broader and softer.
        """
        s = self.internal_scale
        # Base diffusion broadening increases monotonically with migration distance
        if self._modality == "agarose":
            base = (0.85 + 2.15 * (dist ** 1.45)) * s
        elif self._modality == "western":
            base = (1.20 + 1.55 * (dist ** 1.28)) * s
        else:  # coomassie
            base = (1.15 + 1.45 * (dist ** 1.28)) * s

        # Sample bands slightly wider than commercial ladders; bright bands broaden more
        if not is_ladder:
            base *= 1.22 + 0.38 * np.clip(intensity - 0.30, 0.0, 1.1)
        elif self._modality == "coomassie":
            base *= 1.15
        return float(max(0.85 * s, base))

    def _draw_lane_smear(
        self,
        buf: np.ndarray,
        left: int,
        right: int,
        gel_top: int,
        gel_h: int,
        amplitude: float,
        rng: np.random.Generator,
    ) -> None:
        """Draw subtle authentic vertical lane background smear with smooth ends."""
        s = self.internal_scale
        cx = (left + right) / 2.0
        streak_top = gel_top
        streak_bot = gel_top + int(0.96 * gel_h)
        streak_h = streak_bot - streak_top
        if streak_h <= 4 or right <= left:
            return

        xs = np.arange(left, right, dtype=np.float32) - cx
        lane_half = max(1.0, (right - left) * 0.36)
        # Soft organic lane profile (no harsh rectangular side walls)
        lane_profile = np.exp(-0.5 * np.abs(xs / lane_half) ** 2.6).astype(np.float32)

        ys = np.linspace(0.0, 1.0, streak_h, dtype=np.float32)
        # Smooth fade-in at top & fade-out near bottom so zero hard horizontal seams
        fade_top = np.clip(ys / 0.10, 0.0, 1.0)
        fade_top = fade_top * fade_top * (3.0 - 2.0 * fade_top)
        fade_bot = np.clip((1.0 - ys) / 0.14, 0.0, 1.0)
        fade_bot = fade_bot * fade_bot * (3.0 - 2.0 * fade_bot)
        envelope = fade_top * fade_bot

        if self._modality == "agarose":
            vert = (0.70 + 0.45 * np.exp(-((ys - 0.28) / 0.32) ** 2)) * (1.0 - 0.40 * ys)
        elif self._modality == "coomassie":
            vert = 0.55 + 0.55 * np.exp(-((ys - 0.48) / 0.32) ** 2)
        else:
            vert = 0.95 - 0.45 * ys

        wob_n = max(6, streak_h // (10 * s))
        wob = rng.normal(1.0, 0.24, wob_n).astype(np.float32)
        wob = cv2.GaussianBlur(wob.reshape(-1, 1), (1, 5), 0).ravel()
        wob = cv2.resize(wob.reshape(-1, 1), (1, streak_h), interpolation=cv2.INTER_LINEAR).ravel()
        vert = (vert * envelope * np.clip(wob, 0.40, 1.65)).astype(np.float32)

        buf[streak_top:streak_bot, left:right] += (
            amplitude * vert[:, None] * lane_profile[None, :]
        )

    def _draw_ladder_lane(
        self,
        buf: np.ndarray,
        left: int,
        right: int,
        gel_top: int,
        gel_h: int,
        lane_idx: int,
        rng: np.random.Generator,
        mig_offset: float = 0.0,
        prog: float = 1.0,
    ) -> None:
        """Draw molecular weight / DNA size ladder bands."""
        s = self.internal_scale
        band_w = max(4, right - left - 3 * s)
        cx = (left + right) // 2

        max_size = max(self._ladder)
        min_size = min(self._ladder)
        log_min = float(np.log10(min_size))
        log_max = float(np.log10(max_size))

        # Very faint ladder lane smear (scales smoothly with migration progress)
        smear_amp = (0.018 if self._modality == "western" else (0.028 if self._modality == "agarose" else 0.035)) * prog
        self._draw_lane_smear(buf, left, right, gel_top, int(max(12, gel_h * prog)), smear_amp, rng)

        for idx, mw in enumerate(self._ladder):
            dist = float(np.clip(self._mw_to_distance(mw) * prog + mig_offset, 0.015, 0.94))
            cy = gel_top + int(dist * gel_h)
            # Subtle lateral diffusion widening as smaller fragments travel further down
            bw_loc = int(band_w * (1.0 + 0.045 * dist))
            lf = float(np.log10(mw))
            log_norm = (lf - log_min) / max(1e-3, log_max - log_min)

            if self._modality == "agarose":
                ref_boost = 0.25 if mw in (3000, 1000, 500) else 0.0
                base_int = 0.56 + 0.14 * (1.0 - log_norm) + ref_boost
            elif self._modality == "western":
                ref_boost = 0.24 if mw in (75, 50, 25) else 0.0
                base_int = 0.42 - 0.12 * abs(log_norm - 0.5) * 2.0 + ref_boost
            else:
                ref_boost = 0.24 if mw in (75, 50, 25) else 0.0
                base_int = 0.55 - 0.12 * abs(log_norm - 0.5) * 2.0 + ref_boost

            intensity = float(np.clip(base_int + rng.uniform(-0.05, 0.05), 0.22, 1.05))
            sigma_y = self._band_sigma_y(float(mw), dist, intensity, is_ladder=True)
            self._draw_band(
                buf, cx, cy, bw_loc, sigma_y, intensity, lane_idx, rng
            )

    def _draw_sample_lane(
        self,
        buf: np.ndarray,
        left: int,
        right: int,
        gel_top: int,
        gel_h: int,
        condition: dict,
        lane_idx: int,
        rng: np.random.Generator,
        mig_offset: float = 0.0,
        ghost_mws: np.ndarray | None = None,
        ghost_ints: np.ndarray | None = None,
        prog: float = 1.0,
    ) -> None:
        """Draw sample bands, lane smear, and subtle non-specific background bands."""
        s = self.internal_scale
        band_w = max(4, right - left - 3 * s)
        cx = (left + right) // 2

        loading = (
            float(self._lane_loading[lane_idx])
            if lane_idx < len(self._lane_loading)
            else float(np.exp(rng.normal(0.0, 0.14)))
        )

        bands = condition.get("bands", {})
        total_signal = float(sum(bands.values())) * loading

        # Authentic subtle vertical lane background smear
        if total_signal > 0.05:
            if self._modality == "western":
                streak_amp = float(np.clip(total_signal * 0.015, 0.009, 0.036)) * prog
            elif self._modality == "agarose":
                streak_amp = float(np.clip(total_signal * 0.044, 0.022, 0.095)) * prog
            else:  # coomassie lysate background trail
                streak_amp = float(np.clip(total_signal * 0.024, 0.014, 0.056)) * prog
            self._draw_lane_smear(buf, left, right, gel_top, int(max(12, gel_h * prog)), streak_amp, rng)

        # Ultra-faint non-specific ghost / host-lysate bands (Western & Coomassie)
        if ghost_mws is not None and ghost_ints is not None and total_signal > 0.05:
            for g_mw, g_int in zip(ghost_mws, ghost_ints):
                g_dist = float(np.clip(self._mw_to_distance(float(g_mw)) * prog + mig_offset, 0.02, 0.92))
                g_cy = gel_top + int(g_dist * gel_h)
                g_amp = float(g_int * loading * rng.uniform(0.65, 1.35))
                g_sig = self._band_sigma_y(float(g_mw), g_dist, g_amp, is_ladder=True) * 0.85
                self._draw_band(buf, cx, g_cy, band_w, g_sig, g_amp, lane_idx, rng)

        # Primary target sample bands
        for mw_kda, rel_intensity in bands.items():
            mw_val = float(mw_kda)
            dist = float(np.clip(self._mw_to_distance(mw_val) * prog + mig_offset, 0.015, 0.94))
            cy = gel_top + int(dist * gel_h)
            bw_loc = int(band_w * (1.0 + 0.05 * dist))

            intensity = float(rel_intensity) * loading * float(rng.uniform(0.90, 1.12))
            if self._modality in ("western", "agarose") and intensity > 0.65:
                intensity *= 1.0 + 0.35 * (intensity - 0.65)

            sigma_y = self._band_sigma_y(mw_val, dist, intensity, is_ladder=False)
            # Overloaded high-MW agarose bands leave authentic faint upward tailing smear
            if self._modality == "agarose":
                hi_mw_factor = 1.0 + 0.6 * max(0.0, 0.45 - dist)
                smear = max(0.0, (intensity - 0.58) * 0.36 * hi_mw_factor) + float(rng.uniform(0.0, 0.05))
            else:
                smear = max(0.0, (intensity - 0.68) * 0.28) + float(rng.uniform(0.0, 0.04))
            doublet = (
                float(rng.uniform(0.06, 0.16))
                if (self._modality in ("western", "coomassie") and intensity > 0.45 and rng.random() < 0.25)
                else 0.0
            )
            self._draw_band(
                buf, cx, cy, bw_loc, sigma_y, intensity, lane_idx, rng,
                smear=smear, doublet=doublet,
            )

    # ── SimulationBridge interface & Camera Optics ──────────────────────

    def _update_objectif(self):
        """Update objective magnification from state_devices."""
        if "Objective" not in self.state_devices:
            return
        obj = self.state_devices["Objective"]
        lbl = obj.get("label", obj.get("Label", ""))
        if lbl in self._objectif_dict:
            self.current_objectiv = self._objectif_dict[lbl]

    def set_focal_plane(self, z: float):
        """Set camera lens focus Z position (0.0 = sharp in-focus)."""
        self.focal_plane = float(z)

    def _vignette_map(self, shape: tuple[int, int]) -> np.ndarray:
        """Cached radial lens vignette map for camera optics."""
        if shape not in self._vignette_cache:
            h, w = shape
            cx, cy = self._vignette_center
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r2 = ((xx - w / 2.0) / (w / 2.0) - cx) ** 2 + (
                (yy - h / 2.0) / (h / 2.0) - cy
            ) ** 2
            # Subtle realistic camera lens vignette (strongest on UV/lightbox)
            v_strength = 0.09 if self._modality == "western" else 0.13
            self._vignette_cache[shape] = np.clip(
                1.0 - v_strength * r2, 0.65, 1.0
            ).astype(np.float32)
        return self._vignette_cache[shape]

    def snap_frame(
        self,
        mask=None,
        exposure: float = 50.0,
        intensity: float = 1.0,
        **kwargs,
    ) -> np.ndarray:
        """Capture a raw sensor frame with real exposure, intensity, Z-focus, and XY pan.

        Parameters
        ----------
        mask : optional
            Unused SLM mask (SimulationBridge contract).
        exposure : float
            Camera exposure time in ms (50.0 ms = nominal). Scales radiance linearly.
        intensity : float
            Illumination / excitation multiplier (1.0 = nominal, 0.0 = dark bias frame).

        Returns
        -------
        np.ndarray
            (viewport_height, viewport_width, 3) uint8 RGB sensor frame.
        """
        self._update_objectif()

        # 1. Exact XY pan + objective FOV crop from linear HDR buffer
        f = self._crop_fov_linear(self._gel_linear)

        # 2. Optical PSF + Z-focus defocus blur (in output sensor pixels)
        scale = float(self.current_objectiv) / 10.0
        psf_base = 0.42 if self._modality == "coomassie" else 0.48
        defocus_px = abs(float(self.focal_plane)) * 0.45 * scale
        sigma = psf_base * (scale ** 0.5) + defocus_px
        if sigma > 0.35:
            f = _fast_blur(f, sigma)

        # 3. Linear exposure & illumination scaling: (exposure / 50) * intensity
        gain = max(0.0, (float(exposure) / 50.0) * float(intensity))
        if gain == 0.0:
            f = np.zeros_like(f, dtype=np.float32)
        else:
            f = f * gain
            # Subtle camera lens vignetting
            f *= self._vignette_map(f.shape[:2])[:, :, None]

        # 4. Camera sensor model: dark current hot pixels, baseline bias, shot + read noise
        h, w = f.shape[:2]
        exp_scale = max(0.0, float(exposure) / 50.0)
        if exp_scale > 0.0:
            idx, amp = _hot_pixels((h, w))
            hot_add = amp * exp_scale
            f_flat = f.reshape(-1, 3)
            f_flat[idx, :] += hot_add[:, None]

        # Camera dark offset (bias ADU, independent of exposure/intensity)
        offset = 3.0
        f += offset

        # Read noise + photon shot noise (fast in-place computation)
        if self._modality == "western":
            read_std = 2.0
            photon_k = 0.28
            noise = self._cam_rng.standard_normal((h, w, 1), dtype=np.float32)
            sigma_n = np.sqrt(np.maximum(f[:, :, 1:2], 0.0))
            sigma_n *= photon_k
            sigma_n += read_std
            noise *= sigma_n
            f += noise
        else:
            read_std = 1.6 if self._modality == "coomassie" else 1.8
            photon_k = 0.22 if self._modality == "coomassie" else 0.28
            noise = self._cam_rng.standard_normal((h, w, 3), dtype=np.float32)
            sigma_n = np.sqrt(np.maximum(f[:, :, 1:2], 0.0))
            sigma_n *= photon_k
            sigma_n += read_std
            noise *= sigma_n
            f += noise

        np.clip(f, 0.0, 255.0, out=f)
        return f.astype(np.uint8)

    def _crop_fov_linear(self, full: np.ndarray) -> np.ndarray:
        """Crop FOV from linear high-res buffer with exact XY pan and objective zoom."""
        s = float(self.internal_scale)
        ih, iw = full.shape[:2]
        out_w, out_h = self.viewport_width, self.viewport_height
        obj = self.current_objectiv

        if obj == 40:
            fov_world = 128.0
        elif obj == 20:
            fov_world = 256.0
        else:
            fov_world = 512.0

        # World center of viewport: (width/2 + ox, height/2 + oy)
        ox = float(self.camera_offset[0])
        oy = float(self.camera_offset[1])
        cx_i = (self.width / 2.0 + ox) * s
        cy_i = (self.height / 2.0 + oy) * s

        fov_i = fov_world * s
        x0 = cx_i - fov_i / 2.0
        y0 = cy_i - fov_i / 2.0

        # Border value outside the gel platen when panned past the edge
        if self._modality == "coomassie":
            border_val = (145.0, 146.0, 143.0)  # outer lightbox dark bezel
        elif self._modality == "agarose":
            border_val = (6.0, 3.8, 2.8)
        else:
            border_val = (6.5, 7.0, 7.8)

        # Affine transform mapping output pixel (u, v) -> source internal pixel (x, y)
        # Fast single C++ pass supporting exact sub-pixel XY panning & zoom!
        scale_x = out_w / fov_i
        scale_y = out_h / fov_i
        M = np.array(
            [
                [scale_x, 0.0, -x0 * scale_x],
                [0.0, scale_y, -y0 * scale_y],
            ],
            dtype=np.float32,
        )
        interp = cv2.INTER_AREA if scale_x < 1.0 else cv2.INTER_LINEAR
        return cv2.warpAffine(
            full,
            M,
            (out_w, out_h),
            flags=interp,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_val,
        )

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Back-compat wrapper around _crop_fov_linear."""
        cropped = self._crop_fov_linear(full.astype(np.float32))
        return np.clip(cropped, 0.0, 255.0).astype(full.dtype)

    def get_ground_truth(self) -> dict:
        """Return ground truth for grading and calibration.

        Returns dict with:
        - conditions: list of {label, is_ladder, bands: {mw: intensity}}
        - ladder_sizes / ladder_mw: list of ladder molecular weights / bp
        - n_lanes: number of lanes
        - gel_type: 'western', 'agarose'/'dna', or 'coomassie'
        - is_dna: bool
        - experiment_name: name of the experiment
        - band_positions: {mw_kda: migration_fraction} for all MWs
        """
        all_mws = set(self._ladder)
        for cond in self._conditions:
            if cond.get("bands"):
                all_mws.update(float(mw) for mw in cond["bands"].keys())

        band_positions = {}
        for mw in sorted(all_mws, reverse=True):
            band_positions[float(mw)] = round(self._mw_to_distance(mw), 4)

        result = {
            "experiment_name": self._experiment.get("name", "Unknown"),
            "gel_type": self.gel_type,
            "is_dna": self._is_dna,
            "n_lanes": self.n_lanes,
            "ladder_sizes": sorted(self._ladder, reverse=True),
            "size_unit": "bp" if self._is_dna else "kDa",
            "conditions": [
                {
                    "label": c.get("label", f"Lane {i+1}"),
                    "is_ladder": c.get("is_ladder", False),
                    "bands": {
                        float(k): round(float(v), 3)
                        for k, v in c.get("bands", {}).items()
                    },
                }
                for i, c in enumerate(self._conditions)
            ],
            "band_positions": band_positions,
        }
        result["ladder_mw"] = result["ladder_sizes"]
        return result
