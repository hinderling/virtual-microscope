"""CleavageFurrowSim — continuous asynchronous interphase <-> mitosis cytokinesis backend.

Simulates a confluent living mammalian epithelial monolayer (HeLa / NRK-like) in
40x Nomarski DIC / phase-DIC transmitted light + Myosin-II-mRFP fluorescence, in
which ``n_cells`` (default 12) asynchronously cycle between sculpted flat
polygonal interphase and full actomyosin cytokinesis with C2-continuous morphing:

  0. INTERPHASE:   sculpted flat scalloped polygonal epithelial cell with 3D
                   perinuclear optical dome, thin delicate margins, smooth oval
                   nucleus with raised 3D hemispherical nucleoli, and discrete
                   glistening perinuclear vesicles/granules.
  1. ROUNDING:     prophase/metaphase mitotic rounding (~20 steps, C2 quintic
                   smootherstep) — actual spread polygon vertices smoothly pull
                   inward into a rounded 3D optical dome while taut retraction
                   fibers remain anchored to peripheral tips, nuclear envelope
                   & 3D nucleoli dissolve (NEBD), chromosomes condense at the
                   metaphase plate, and cortical Myosin-II-mRFP recruits.
  2. INGRESSION:   anaphase chromatid separation + smooth equatorial elongation
                   & actomyosin contractile ring constriction (~0.30 px/step at
                   20 deg C, modelling ~2-4 um/min per Mabuchi 1994 / Carvalho
                   2009), converging central spindle, and bright beaded myosin
                   ring peaking mid-ingression (Schroeder 1968).
  3. ABSCISSION:   smooth furrow-to-bridge thinning & dense refractile Flemming
                   midbody, decondensing polar chromatids -> reforming daughter
                   nuclei with nascent nucleoli, bridge scission.
  4. FLATTENING:   post-mitotic daughter spreading (~24 steps, C2 quintic
                   smootherstep) — both rounded daughter domes continuously
                   lower their 3D height, extend organic scalloped polygonal
                   lamellipodia outward into interphase footprints, reform full
                   oval nuclei + 3D nucleoli, and fade cortical myosin to 0
                   before seamlessly handing off to interphase (zero popping!).

Homeostatic stochastic mitotic entry maintains ~2-4 actively dividing cells at
staggered stages indefinitely (t=0 through t=500+), making this a true
continuous (``continuous = True``) smart-microscopy digital twin ideal for
event-triggered mitosis imaging.

Channels:
  - mode 0 (brightfield):    40x Nomarski DIC / phase-DIC live-cell imaging
  - mode 1 (myosin-mRFP):    widefield/confocal fluorescence — cortical myosin-II
                              rim + bright equatorial contractile ring

Active control:
  - Perfusion=Drug   (state 4) = blebbistatin (myosin II inhibitor)
                                  -> ingression_rate -> 0 (Straight 2003)
  - Perfusion=Drug_B (state 5) = Y-27632 (ROCK inhibitor)
                                  -> ingression_rate scaled to 0.5x (Kosako 2000)
  - Perfusion=Wash             -> recovery (rate restored)
  - Temperature                -> Q10 = 2.3 on rate, ref 20 deg C
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur, vignette_map
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


# ── Module-level periodic Fourier texture cache ──────────────────────────────

_TEX_WORLD_PX = 128.0        # periodic tile side in world pixels
_TEX_BASE_RES = 3.0          # base generation resolution (px per world px)
_BASE_TILES: tuple[np.ndarray, np.ndarray] | None = None
_SCALED_TILES: dict[float, tuple[np.ndarray, np.ndarray]] = {}


def _get_texture_tiles(scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Return cached (fine, coarse) periodic zero-mean unit-std float32 tiles
    resampled to ``scale`` output px per world px."""
    global _BASE_TILES
    if _BASE_TILES is None:
        rng = np.random.default_rng(20260602)
        n = int(_TEX_WORLD_PX * _TEX_BASE_RES)
        k = np.fft.fftfreq(n)
        k2 = k[:, None] ** 2 + k[None, :] ** 2

        def _make_tile(sig_world: float) -> np.ndarray:
            sig = sig_world * _TEX_BASE_RES
            filt = np.exp(-2.0 * (np.pi * sig) ** 2 * k2)
            raw = rng.standard_normal((n, n))
            t = np.real(np.fft.ifft2(np.fft.fft2(raw) * filt))
            t = (t - t.mean()) / (t.std() + 1e-6)
            return t.astype(np.float32)

        _BASE_TILES = (_make_tile(0.45), _make_tile(1.55))

    key = round(float(scale), 3)
    pair = _SCALED_TILES.get(key)
    if pair is None:
        n_out = max(16, int(round(_TEX_WORLD_PX * scale)))
        interp = cv2.INTER_AREA if scale < _TEX_BASE_RES else cv2.INTER_LINEAR
        fine = cv2.resize(_BASE_TILES[0], (n_out, n_out), interpolation=interp).astype(np.float32)
        coarse = cv2.resize(_BASE_TILES[1], (n_out, n_out), interpolation=interp).astype(np.float32)
        pair = (fine, coarse)
        _SCALED_TILES[key] = pair
    return pair


def _smootherstep(x: float) -> float:
    """C2-continuous quintic easing in [0, 1] (zero 1st & 2nd derivatives at endpoints)."""
    u = float(np.clip(x, 0.0, 1.0))
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def _eval_polar_contour(
    u: np.ndarray,
    v: np.ndarray,
    contour: dict,
) -> np.ndarray:
    """Evaluate organic scalloped polygonal spread radius R_spread(u, v) in float32.

    Uses Chebyshev polynomial identities on rotated unit vector ``(ul, vl)`` —
    zero ``atan2`` or trig calls per pixel.
    """
    cr = np.float32(contour["cos_rot"])
    sr = np.float32(contour["sin_rot"])
    ul = u * cr + v * sr
    vl = -u * sr + v * cr

    a = np.float32(contour["major"])
    b = np.float32(contour["minor"])
    r_ell = (a * b) / np.sqrt((b * ul) ** 2 + (a * vl) ** 2 + np.float32(1e-6))

    ul2 = ul * ul
    vl2 = vl * vl
    c2 = ul2 - vl2
    s2 = np.float32(2.0) * ul * vl
    c3 = ul * (np.float32(4.0) * ul2 - np.float32(3.0))
    s3 = vl * (np.float32(3.0) - np.float32(4.0) * vl2)
    c4 = c2 * c2 - s2 * s2
    s4 = np.float32(2.0) * c2 * s2
    c5 = c3 * c2 - s3 * s2
    s5 = s3 * c2 + c3 * s2

    mod = (
        np.float32(1.0)
        + np.float32(contour["c2"]) * c2
        + np.float32(contour["s2"]) * s2
        + np.float32(contour["c3"]) * c3
        + np.float32(contour["s3"]) * s3
        + np.float32(contour["c4"]) * c4
        + np.float32(contour["s4"]) * s4
        + np.float32(contour["c5"]) * c5
        + np.float32(contour["s5"]) * s5
    )
    return r_ell * mod


def _eval_polar_contour_scalar(theta: float, contour: dict) -> float:
    """Scalar version of ``_eval_polar_contour`` for polygon/fiber generation."""
    u = math.cos(theta)
    v = math.sin(theta)
    cr = contour["cos_rot"]
    sr = contour["sin_rot"]
    ul = u * cr + v * sr
    vl = -u * sr + v * cr
    a = contour["major"]
    b = contour["minor"]
    r_ell = (a * b) / math.sqrt(b * b * ul * ul + a * a * vl * vl + 1e-9)
    ul2 = ul * ul
    vl2 = vl * vl
    c2 = ul2 - vl2
    s2 = 2.0 * ul * vl
    c3 = ul * (4.0 * ul2 - 3.0)
    s3 = vl * (3.0 - 4.0 * vl2)
    c4 = c2 * c2 - s2 * s2
    s4 = 2.0 * c2 * s2
    c5 = c3 * c2 - s3 * s2
    s5 = s3 * c2 + c3 * s2
    mod = (
        1.0
        + contour["c2"] * c2 + contour["s2"] * s2
        + contour["c3"] * c3 + contour["s3"] * s3
        + contour["c4"] * c4 + contour["s4"] * s4
        + contour["c5"] * c5 + contour["s5"] * s5
    )
    return r_ell * mod


def _lerp_contour(c0: dict, c1: dict, t: float) -> dict:
    """Smoothly interpolate two polar spread contour dicts (angle-wrapped)."""
    if t <= 0.0:
        return c0
    if t >= 1.0:
        return c1
    om = 1.0 - t
    # Shortest nematic angle interpolation
    da = (c1["rot"] - c0["rot"] + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    rot = c0["rot"] + t * da
    return {
        "rot": rot,
        "cos_rot": math.cos(rot),
        "sin_rot": math.sin(rot),
        "major": om * c0["major"] + t * c1["major"],
        "minor": om * c0["minor"] + t * c1["minor"],
        "c2": om * c0["c2"] + t * c1["c2"],
        "s2": om * c0["s2"] + t * c1["s2"],
        "c3": om * c0["c3"] + t * c1["c3"],
        "s3": om * c0["s3"] + t * c1["s3"],
        "c4": om * c0["c4"] + t * c1["c4"],
        "s4": om * c0["s4"] + t * c1["s4"],
        "c5": om * c0["c5"] + t * c1["c5"],
        "s5": om * c0["s5"] + t * c1["s5"],
        "max_r": om * c0["max_r"] + t * c1["max_r"],
        "nuc_rx": om * c0["nuc_rx"] + t * c1["nuc_rx"],
        "nuc_ry": om * c0["nuc_ry"] + t * c1["nuc_ry"],
        "nuc_ox": om * c0["nuc_ox"] + t * c1["nuc_ox"],
        "nuc_oy": om * c0["nuc_oy"] + t * c1["nuc_oy"],
        "nucleoli": c0["nucleoli"] if t < 0.5 else c1["nucleoli"],
        "organelles": c0["organelles"],
        "ret_angles": c0["ret_angles"],
        "ret_radii": c0["ret_radii"],
        "ret_curv": c0.get("ret_curv"),
        "ret_amp": c0.get("ret_amp"),
    }


# ── Fast OpticalPipeline (zero-overhead sCMOS read noise) ────────────────────

class _FastOpticalPipeline(OpticalPipeline):
    """OpticalPipeline with fast float32 shot/read noise for low-latency live DIC."""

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
            z = self.rng.standard_normal(f.shape, dtype=np.float32)
            f += z * std

        if banding_std > 0:
            row_offsets = self.rng.normal(0, banding_std, f.shape[0]).astype(np.float32)
            f += row_offsets[:, None] if f.ndim == 2 else row_offsets[:, None, None]

        return np.clip(f, 0.0, 255.0).astype(np.uint8)


# ── CleavageFurrowSim ────────────────────────────────────────────────────────

class CleavageFurrowSim(SimBase):
    """Continuous asynchronous interphase <-> mitosis cytokinesis monolayer in 40x DIC."""

    continuous = True
    _default_temperature = 20.0
    wellplate_world_scaling = (2048, "n_cells", 12, 120)

    # Asynchronous cell-cycle phases
    PHASE_INTERPHASE = 0
    PHASE_ROUNDING = 1
    PHASE_INGRESSION = 2
    PHASE_ABSCISSION = 3
    PHASE_FLATTENING = 4
    _PHASE_NAMES = ("interphase", "rounding", "ingressing", "abscission", "flattening")

    # Stage durations (in sim steps at reference temperature 20 deg C)
    _ROUNDING_DUR = 20.0
    _ABSCISSION_DUR = 18.0
    _FLATTENING_DUR = 24.0
    _REMODEL_DUR = 56.0

    # Nomarski DIC optical baseline (matches fibroblast 40x DIC neutral glass)
    _DIC_BG = 143.0

    def __init__(
        self,
        n_cells: int = 12,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
        cell_radius_range_px: tuple = (20.0, 28.0),
        base_ingression_rate_px: float = 0.30,
        ingression_rate_jitter: float = 0.08,
        ring_initial_fraction: float = 0.95,
        scission_fraction: float = 0.10,
        myosin_peak_fraction: float = 0.50,
        asymmetry_jitter_px: float = 1.5,
        q10: float = 2.3,
        ref_temperature_c: float = 20.0,
        continuous: bool = True,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("Open", "WHITE"): 0,                     # brightfield / Nomarski DIC
                ("mScarlet3(569/592)", "GREEN"): 1,      # myosin-mRFP
            },
        )

        self.continuous = bool(continuous)
        self.n_cells = int(n_cells)
        self._step_count = 0
        self._ring_initial_frac = float(ring_initial_fraction)
        self._scission_frac = float(scission_fraction)
        self._myosin_peak_frac = float(myosin_peak_fraction)
        self._q10 = float(q10)
        self._ref_T = float(ref_temperature_c)

        # ── Place mitosis-capable monolayer cells without overlap ──
        margin = 42.0
        radii = self.rng.uniform(*cell_radius_range_px, self.n_cells)
        centres: list[tuple[float, float, float]] = []
        attempts = 0
        max_attempts = 6000
        n_central_seed = min(self.n_cells, max(3, self.n_cells // 3))
        cx_w, cy_w = world_size * 0.5, world_size * 0.5
        central_span = min(105.0, world_size * 0.24)
        while len(centres) < self.n_cells and attempts < max_attempts:
            if len(centres) < n_central_seed and attempts < 1500:
                cx = float(np.clip(cx_w + self.rng.uniform(-central_span, central_span), margin, world_size - margin))
                cy = float(np.clip(cy_w + self.rng.uniform(-central_span, central_span), margin, world_size - margin))
            else:
                cx = float(self.rng.uniform(margin, world_size - margin))
                cy = float(self.rng.uniform(margin, world_size - margin))
            r = float(radii[len(centres)])
            ok = True
            min_gap = 28.0 if attempts < 3000 else 18.0
            for (px, py, pr) in centres:
                if (cx - px) ** 2 + (cy - py) ** 2 < (r + pr + min_gap) ** 2:
                    ok = False
                    break
            if ok:
                centres.append((cx, cy, r))
            attempts += 1
        if len(centres) < self.n_cells:
            self.n_cells = len(centres)
        n_cells = self.n_cells

        self._mother_cx = np.array([c[0] for c in centres], dtype=np.float64)
        self._mother_cy = np.array([c[1] for c in centres], dtype=np.float64)
        self._R_equator = np.array([c[2] for c in centres], dtype=np.float64)

        # ── Per-cell division axis (random orientation) ──
        self._division_axis = self.rng.uniform(0.0, np.pi, n_cells)
        self._ax_x = np.cos(self._division_axis).astype(np.float32)
        self._ax_y = np.sin(self._division_axis).astype(np.float32)
        self._asymmetry = self.rng.uniform(
            -asymmetry_jitter_px, asymmetry_jitter_px, n_cells
        )

        # ── Per-cell ingression rate ──
        self._baseline_rate = self.rng.normal(
            base_ingression_rate_px, ingression_rate_jitter, n_cells
        ).clip(0.08, base_ingression_rate_px * 2.0)
        self._effective_rate = self._baseline_rate.copy()

        # ── Asynchronous cell-cycle state arrays ──
        self._phase = np.full(n_cells, self.PHASE_INTERPHASE, dtype=np.int32)
        self._round_prog = np.zeros(n_cells, dtype=np.float64)
        self._ring_radius = np.zeros(n_cells, dtype=np.float64)
        self._has_completed = np.zeros(n_cells, dtype=bool)
        self._scission_age = np.zeros(n_cells, dtype=np.float64)
        self._flatten_prog = np.zeros(n_cells, dtype=np.float64)
        self._interphase_timer = np.zeros(n_cells, dtype=np.float64)
        self._remodel_age = np.full(n_cells, self._REMODEL_DUR, dtype=np.float64)
        self._has_daughter_pair = np.zeros(n_cells, dtype=bool)

        # Homeostatic telemetry counters
        self._total_mitoses_started = 0
        self._total_scissions = 0
        self._total_flattenings = 0

        # Target active mitotic count (~30% of cycling pool -> ~3-4 active for n_cells=12)
        self._target_active = max(2, min(n_cells, int(round(n_cells * 0.30))))
        self._init_staggered_phases()

        # ── Drug state ──
        self._drug_label = "Off"
        self._drug_scale = 1.0

        # ── Dedicated visual-appearance RNG ──
        vis_rng = np.random.default_rng(int(seed) * 10007 + 99991)
        self._myosin_expr = np.clip(
            np.exp(vis_rng.normal(0.0, 0.16, n_cells)), 0.72, 1.32
        ).astype(np.float32)

        # Gentle organic mitotic sphere harmonic wobble
        a2 = vis_rng.uniform(0.010, 0.022, (n_cells, 2))
        p2 = vis_rng.uniform(0.0, 2.0 * np.pi, (n_cells, 2))
        a3 = vis_rng.uniform(0.007, 0.015, (n_cells, 2))
        p3 = vis_rng.uniform(0.0, 2.0 * np.pi, (n_cells, 2))
        self._w_c2 = (a2 * np.cos(p2)).astype(np.float32)
        self._w_s2 = (a2 * np.sin(p2)).astype(np.float32)
        self._w_c3 = (a3 * np.cos(p3)).astype(np.float32)
        self._w_s3 = (a3 * np.sin(p3)).astype(np.float32)
        self._tex_off = vis_rng.uniform(0.0, 1.0, (n_cells, 2)).astype(np.float32)
        self._ring_tilt = vis_rng.uniform(0.06, 0.14, n_cells).astype(np.float32)
        self._bead_f1 = vis_rng.uniform(0.60, 1.00, n_cells).astype(np.float32)
        self._bead_p1 = vis_rng.uniform(0.0, 2.0 * np.pi, n_cells).astype(np.float32)
        self._bead_f2 = vis_rng.uniform(1.25, 1.85, n_cells).astype(np.float32)
        self._bead_p2 = vis_rng.uniform(0.0, 2.0 * np.pi, n_cells).astype(np.float32)

        # Subtle polar membrane blebs during late anaphase / early abscission
        n_blebs = 4
        self._bleb_lobe = vis_rng.choice([-1.0, 1.0], size=(n_cells, n_blebs)).astype(np.float32)
        self._bleb_ang = vis_rng.uniform(-0.92, 0.92, size=(n_cells, n_blebs)).astype(np.float32)
        self._bleb_rad = vis_rng.uniform(0.040, 0.072, size=(n_cells, n_blebs)).astype(np.float32)
        self._bleb_phase = vis_rng.uniform(0.0, 2.0 * np.pi, size=(n_cells, n_blebs)).astype(np.float32)
        self._bleb_freq = vis_rng.uniform(0.14, 0.26, size=(n_cells, n_blebs)).astype(np.float32)

        # Condensed chromatid arms (2 poles x 6 arms)
        n_arms = 6
        self._chrom_t = vis_rng.uniform(-0.86, 0.86, size=(n_cells, 2, n_arms)).astype(np.float32)
        self._chrom_s = vis_rng.uniform(-0.26, 0.34, size=(n_cells, 2, n_arms)).astype(np.float32)
        self._chrom_ang = vis_rng.uniform(-0.55, 0.55, size=(n_cells, 2, n_arms)).astype(np.float32)
        self._chrom_len = vis_rng.uniform(0.15, 0.28, size=(n_cells, 2, n_arms)).astype(np.float32)
        self._chrom_wid = vis_rng.uniform(0.052, 0.088, size=(n_cells, 2, n_arms)).astype(np.float32)
        self._chrom_amp = vis_rng.uniform(0.68, 1.12, size=(n_cells, 2, n_arms)).astype(np.float32)

        # ── Precomputed smooth polar-harmonic spread profiles for cycling cells & daughters ──
        self._cell_spread_profiles: list[dict] = []
        self._daughter_spread_profiles: list[list[dict]] = []
        for i in range(n_cells):
            R_i = float(self._R_equator[i])
            self._cell_spread_profiles.append(
                self._make_spread_profile(
                    vis_rng,
                    major=float(vis_rng.uniform(1.52, 1.82) * R_i),
                    minor_ratio=float(vis_rng.uniform(0.68, 0.88)),
                    rot=float(vis_rng.uniform(0.0, math.pi)),
                )
            )
            d_pair = []
            for _ in range(2):
                d_pair.append(
                    self._make_spread_profile(
                        vis_rng,
                        major=float(vis_rng.uniform(1.22, 1.46) * R_i),
                        minor_ratio=float(vis_rng.uniform(0.70, 0.88)),
                        rot=float(vis_rng.uniform(0.0, math.pi)),
                    )
                )
            self._daughter_spread_profiles.append(d_pair)

        # ── Confluent living interphase epithelial monolayer in background ──
        # Placed cleanly around cycling slots so cycling cells fit like organic
        # puzzle pieces and naturally expose clean glass + retraction fibers when rounding!
        self._bg_monolayer = self._build_bg_monolayer(vis_rng, world_size)

        # Sparse tiny crisp glass coverslip debris specks
        n_debris = max(16, int(world_size * world_size / 14000))
        self._debris = np.column_stack([
            vis_rng.uniform(10.0, world_size - 10.0, n_debris),
            vis_rng.uniform(10.0, world_size - 10.0, n_debris),
            vis_rng.uniform(0.40, 1.05, n_debris),
            vis_rng.uniform(0.50, 0.95, n_debris),
        ]).astype(np.float32)
        self._bg_grad_x = float(vis_rng.uniform(-1.6, 1.6))
        self._bg_grad_y = float(vis_rng.uniform(-1.6, 1.6))
        self._vig_center = (
            float(vis_rng.uniform(-0.14, 0.14)),
            float(vis_rng.uniform(-0.14, 0.14)),
        )
        self._opt_bg_cache: tuple[tuple, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._interphase_geom_cache: dict[tuple, tuple] = {}

        # Modular rig optics declarations (40x Nomarski DIC default + Myosin-II mScarlet3)
        self._default_transmitted_modality = "dic"
        self._transmitted_bg_level = float(self._DIC_BG)
        self._sample_fluorophores = [
            SampleFluorophore("myosin", 1, "mScarlet3", relative_brightness=1.15),
        ]

        # ── Optical pipelines (crisp 40x DIC PSF + authentic low-noise sCMOS) ──
        self._pipeline[0] = _FastOpticalPipeline(
            psf_sigma=0.36,
            noise={"photon_scale": 30.0, "read_std": 1.15},
            vignette=0.025,
            rng_seed=seed,
        )
        self._pipeline[1] = _FastOpticalPipeline(
            psf_sigma=0.82,
            noise={"read_std": 1.9},
            rng_seed=seed + 1,
        )

    # ──────────────────────────────────────────────────────────
    # Organic epithelial spread profile & monolayer builders
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _make_spread_profile(
        rng: np.random.Generator,
        major: float,
        minor_ratio: float,
        rot: float,
    ) -> dict:
        """Build an analytical scalloped polygonal epithelial spread cell profile."""
        minor = major * minor_ratio
        # Smooth organic polygonal epithelial harmonics (slightly sculpted concave flanks)
        a2 = float(rng.uniform(0.01, 0.05))
        p2 = float(rng.uniform(0.0, 2.0 * math.pi))
        a3 = float(rng.uniform(0.09, 0.16))
        p3 = float(rng.uniform(0.0, 2.0 * math.pi))
        a4 = float(rng.uniform(0.05, 0.11))
        p4 = float(rng.uniform(0.0, 2.0 * math.pi))
        a5 = float(rng.uniform(0.03, 0.07))
        p5 = float(rng.uniform(0.0, 2.0 * math.pi))

        contour = {
            "rot": rot,
            "cos_rot": math.cos(rot),
            "sin_rot": math.sin(rot),
            "major": float(major),
            "minor": float(minor),
            "c2": a2 * math.cos(p2),
            "s2": a2 * math.sin(p2),
            "c3": a3 * math.cos(p3),
            "s3": a3 * math.sin(p3),
            "c4": a4 * math.cos(p4),
            "s4": a4 * math.sin(p4),
            "c5": a5 * math.cos(p5),
            "s5": a5 * math.sin(p5),
        }

        # Measure max radius over 36 angles for tight AABBs
        test_angs = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
        r_vals = [_eval_polar_contour_scalar(float(th), contour) for th in test_angs]
        contour["max_r"] = float(max(r_vals))

        # Prominent smooth oval nucleus aligned with cell major axis
        nuc_rx = float(rng.uniform(10.8, 14.0)) * (major / 39.0)
        nuc_ry = nuc_rx * float(rng.uniform(0.66, 0.84))
        nuc_ox = float(rng.uniform(-2.2, 2.2))
        nuc_oy = float(rng.uniform(-1.6, 1.6))
        contour["nuc_rx"] = nuc_rx
        contour["nuc_ry"] = nuc_ry
        contour["nuc_ox"] = nuc_ox
        contour["nuc_oy"] = nuc_oy

        # 2-3 crisp well-spaced 3D hemispherical marble nucleoli strictly inside nucleus
        n_nl = int(rng.choice([2, 2, 3]))
        nucleoli: list[tuple[float, float, float]] = []
        for _ in range(n_nl):
            for _try in range(28):
                fx = float(rng.uniform(-0.48, 0.48))
                fy = float(rng.uniform(-0.38, 0.38))
                if fx * fx + fy * fy > 0.38:
                    continue
                if all(math.hypot(fx - ex, fy - ey) > 0.44 for ex, ey, _ in nucleoli):
                    nr = float(rng.uniform(1.65, 2.55)) * (major / 39.0)
                    nucleoli.append((fx, fy, nr))
                    break
        if not nucleoli:
            nucleoli.append((0.0, 0.0, 2.0 * (major / 39.0)))
        contour["nucleoli"] = nucleoli

        # 55-80 discrete cell-local glistening perinuclear vesicles/granules/lipid droplets
        # Stored in polar/local form (theta, r_frac_of_spread, r_um, amp, phase) so they
        # ride smoothly inward/outward with the morphing cell boundary!
        n_org = int(rng.integers(58, 82))
        orgs = []
        cr, sr = contour["cos_rot"], contour["sin_rot"]
        tries = 0
        while len(orgs) < n_org and tries < n_org * 6:
            tries += 1
            th = float(rng.uniform(0.0, 2.0 * math.pi))
            r_bound = _eval_polar_contour_scalar(th, contour)
            # Perinuclear collar distribution (dense outside nucleus, sparse near outer rim)
            r_frac = float(np.clip(rng.beta(2.2, 2.4), 0.24, 0.86))
            r_w = r_frac * r_bound
            wx = r_w * math.cos(th)
            wy = r_w * math.sin(th)
            # Exclude smooth oval nucleus interior!
            dx = wx - nuc_ox
            dy = wy - nuc_oy
            u_n = dx * cr + dy * sr
            v_n = -dx * sr + dy * cr
            if (u_n / (nuc_rx * 1.08)) ** 2 + (v_n / (nuc_ry * 1.08)) ** 2 < 1.0:
                continue
            p_k = rng.random()
            if p_k < 0.72:
                r_um = float(rng.uniform(0.38, 0.72))
                amp = float(rng.uniform(0.30, 0.55))
            elif p_k < 0.94:
                r_um = float(rng.uniform(0.72, 1.06))
                amp = float(rng.uniform(0.45, 0.72))
            else:
                r_um = float(rng.uniform(1.06, 1.42))
                amp = float(rng.uniform(0.65, 0.92))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            orgs.append((th, r_frac, r_bound, r_um, amp, ph))
        contour["organelles"] = np.asarray(orgs, dtype=np.float32) if orgs else np.zeros((0, 6), dtype=np.float32)

        # 11-16 organic clustered adhesion anchor angles + curvatures for mitotic retraction fibers
        n_ret = int(rng.integers(11, 17))
        base_ret = np.linspace(0.0, 2.0 * math.pi, n_ret, endpoint=False)
        ret_angs = base_ret + rng.uniform(-0.28, 0.28, n_ret)
        ret_rads = np.array(
            [_eval_polar_contour_scalar(float(a), contour) * float(rng.uniform(0.92, 1.14)) for a in ret_angs],
            dtype=np.float32,
        )
        contour["ret_angles"] = ret_angs.astype(np.float32)
        contour["ret_radii"] = ret_rads
        contour["ret_curv"] = rng.uniform(-0.22, 0.22, n_ret).astype(np.float32)
        contour["ret_amp"] = rng.uniform(0.55, 1.00, n_ret).astype(np.float32)
        return contour

    def _build_bg_monolayer(self, rng: np.random.Generator, world_size: int) -> list[dict]:
        """Build confluent static epithelial neighbor cells cleanly tiling around cycling slots."""
        grid_step = 58.0
        gx_vals = np.arange(14.0, world_size + 24.0, grid_step)
        gy_vals = np.arange(14.0, world_size + 24.0, grid_step)
        bg_cells: list[dict] = []
        n_v = 40
        angs = np.linspace(0.0, 2.0 * math.pi, n_v, endpoint=False)
        ca_v = np.cos(angs)
        sa_v = np.sin(angs)

        for row_i, gy0 in enumerate(gy_vals):
            x_shift = 0.5 * grid_step if (row_i % 2 == 1) else 0.0
            for gx0 in gx_vals:
                bx = float(gx0 + x_shift + rng.uniform(-13.0, 13.0))
                by = float(gy0 + rng.uniform(-13.0, 13.0))
                if self.n_cells > 0:
                    d_div = np.hypot(self._mother_cx - bx, self._mother_cy - by)
                    # Leave clean room for each cycling cell's spread footprint
                    if float(np.min(d_div - self._R_equator * 1.85)) < 2.0:
                        continue
                prof = self._make_spread_profile(
                    rng,
                    major=float(rng.uniform(33.0, 44.0)),
                    minor_ratio=float(rng.uniform(0.64, 0.86)),
                    rot=float(rng.uniform(0.0, math.pi)),
                )
                # Evaluate 40-vertex world polygon and gently indent away from cycling cells'
                # retracted mitotic zone so neighbors have natural organic borders (no oval eraser!)
                vx = np.empty(n_v, dtype=np.float32)
                vy = np.empty(n_v, dtype=np.float32)
                for k in range(n_v):
                    rk = _eval_polar_contour_scalar(float(angs[k]), prof)
                    px = bx + rk * ca_v[k]
                    py = by + rk * sa_v[k]
                    if self.n_cells > 0:
                        for ci in range(self.n_cells):
                            mx, my = float(self._mother_cx[ci]), float(self._mother_cy[ci])
                            r_keep = float(self._R_equator[ci]) * 1.24
                            ddx = px - mx
                            ddy = py - my
                            dd = math.hypot(ddx, ddy)
                            if dd < r_keep and dd > 1e-4:
                                # Smoothly indent vertex along ray from cell center
                                push = r_keep / dd
                                px = mx + ddx * push
                                py = my + ddy * push
                    vx[k] = px
                    vy[k] = py
                # Light 3-point cyclic smoothing on polygon vertices so indented borders stay silky
                vx_s = 0.25 * np.roll(vx, -1) + 0.50 * vx + 0.25 * np.roll(vx, 1)
                vy_s = 0.25 * np.roll(vy, -1) + 0.50 * vy + 0.25 * np.roll(vy, 1)
                bg_cells.append({
                    "bx": bx,
                    "by": by,
                    "vx": vx_s.astype(np.float32),
                    "vy": vy_s.astype(np.float32),
                    "prof": prof,
                })
        return bg_cells

    def _init_staggered_phases(self) -> None:
        """Initialize asynchronous homeostatic phase distribution at t=0.

        Guarantees ~2-4 staggered actively dividing cells (prophase rounding,
        early/mid/late anaphase furrow ingression, abscission) amidst a
        confluent interphase monolayer, with central FOV well represented.
        """
        n = self.n_cells
        if n <= 0:
            return
        d_ctr = np.hypot(
            self._mother_cx - self.width * 0.5,
            self._mother_cy - self.height * 0.5,
        )
        order = np.argsort(d_ctr)

        n_active = self._target_active
        if n <= n_active:
            active_idx = list(order)
            inter_idx = []
        else:
            active_idx = [int(order[0]), int(order[1])]
            rem_pool = list(order[2:])
            need = n_active - 2
            if need > 0 and rem_pool:
                stride = max(1, len(rem_pool) // max(1, need))
                picked = []
                for k in range(need):
                    pos = min(len(rem_pool) - 1, k * stride + (1 if k == 0 and len(rem_pool) > 2 else 0))
                    if pos not in picked:
                        picked.append(pos)
                while len(picked) < need:
                    for pos in range(len(rem_pool)):
                        if pos not in picked:
                            picked.append(pos)
                            break
                active_idx.extend(int(rem_pool[p]) for p in picked)
                picked_set = set(active_idx)
                inter_idx = [int(idx) for idx in order if int(idx) not in picked_set]
            else:
                inter_idx = [int(idx) for idx in rem_pool]

        n_ing = max(2, int(round(len(active_idx) * 0.65)))
        n_rnd = max(1, int(round(len(active_idx) * 0.20))) if len(active_idx) >= 3 else 0
        ing_fracs = np.linspace(0.56, 0.86, max(1, n_ing))
        if n_ing >= 3:
            ing_fracs = np.concatenate([[0.56, 0.86, 0.30], np.linspace(0.40, 0.82, n_ing - 3)])

        for k, ci in enumerate(active_idx):
            if k < n_ing:
                self._phase[ci] = self.PHASE_INGRESSION
                frac = float(np.clip(ing_fracs[k] + self.rng.uniform(-0.04, 0.04), 0.22, self._ring_initial_frac))
                self._ring_radius[ci] = self._R_equator[ci] * frac
                self._round_prog[ci] = 1.0
                self._has_completed[ci] = False
                self._scission_age[ci] = 0.0
            elif k < n_ing + n_rnd:
                self._phase[ci] = self.PHASE_ROUNDING
                self._round_prog[ci] = float(self.rng.uniform(0.32, 0.78))
                self._ring_radius[ci] = self._R_equator[ci] * self._ring_initial_frac
                self._has_completed[ci] = False
            else:
                self._phase[ci] = self.PHASE_ABSCISSION
                self._round_prog[ci] = 1.0
                self._ring_radius[ci] = 0.0
                self._has_completed[ci] = True
                self._scission_age[ci] = float(self.rng.uniform(3.0, 11.0))

        if inter_idx:
            timers = np.linspace(20.0, 185.0, len(inter_idx))
            for k, ci in enumerate(inter_idx):
                self._phase[ci] = self.PHASE_INTERPHASE
                self._ring_radius[ci] = 0.0
                self._has_completed[ci] = False
                self._interphase_timer[ci] = float(
                    max(12.0, timers[k] + self.rng.uniform(-5.0, 5.0))
                )

    # ──────────────────────────────────────────────────────────
    # Active control
    # ──────────────────────────────────────────────────────────

    def _sync_perfusion_drug(self):
        """Read Perfusion state -> set rate scaling."""
        if "Perfusion" not in self.state_devices:
            return
        label = str(self.state_devices["Perfusion"].get("label", "Off"))
        self._drug_label = label
        if label == "Drug":         # blebbistatin
            self._drug_scale = 0.0
        elif label == "Drug_B":     # Y-27632
            self._drug_scale = 0.5
        else:                       # Off, Slow, Medium, Fast, Wash, Probe, Fix
            self._drug_scale = 1.0

    def _temperature_factor(self) -> float:
        """Q10 scaling on mitotic & ring closure rate."""
        T = self._get_temperature()
        return float(self._q10 ** ((T - self._ref_T) / 10.0))

    # ──────────────────────────────────────────────────────────
    # Dynamics
    # ──────────────────────────────────────────────────────────

    def step(self, dt: float = 1.0):
        self._sync_perfusion_drug()
        T_factor = self._temperature_factor()
        self._effective_rate = (
            self._baseline_rate * self._drug_scale * T_factor
        )
        dt_t = float(dt) * T_factor

        n_mitotic = int(np.sum((self._phase >= self.PHASE_ROUNDING) & (self._phase <= self.PHASE_ABSCISSION)))
        target = self._target_active
        if self._drug_scale == 0.0:
            entry_mult = 0.15 if n_mitotic >= max(2, target - 1) else 0.85
        elif n_mitotic < max(2, target - 1):
            entry_mult = 1.85
        elif n_mitotic > target + 1:
            entry_mult = 0.35
        else:
            entry_mult = 1.0

        for i in range(self.n_cells):
            ph = int(self._phase[i])
            if ph == self.PHASE_INTERPHASE:
                if self._has_daughter_pair[i]:
                    # Advance daughter remodeling at least as fast as interphase countdown
                    # so cell is ALWAYS cleanly settled at (mother_cx, mother_cy) before next rounding!
                    self._remodel_age[i] += dt_t * max(1.0, entry_mult)
                    if self._remodel_age[i] >= self._REMODEL_DUR:
                        self._remodel_age[i] = self._REMODEL_DUR
                        self._has_daughter_pair[i] = False
                self._interphase_timer[i] -= dt_t * entry_mult
                if self._interphase_timer[i] <= 0.0 and not self._has_daughter_pair[i]:
                    self._phase[i] = self.PHASE_ROUNDING
                    self._round_prog[i] = 0.0
                    self._has_completed[i] = False
                    self._scission_age[i] = 0.0
                    self._flatten_prog[i] = 0.0
                    self._division_axis[i] = float(self.rng.uniform(0.0, np.pi))
                    self._ax_x[i] = np.float32(np.cos(self._division_axis[i]))
                    self._ax_y[i] = np.float32(np.sin(self._division_axis[i]))
                    self._ring_radius[i] = self._R_equator[i] * self._ring_initial_frac
                    self._total_mitoses_started += 1

            elif ph == self.PHASE_ROUNDING:
                self._round_prog[i] += dt_t / self._ROUNDING_DUR
                self._ring_radius[i] = self._R_equator[i] * self._ring_initial_frac
                if self._round_prog[i] >= 1.0:
                    self._round_prog[i] = 1.0
                    self._phase[i] = self.PHASE_INGRESSION

            elif ph == self.PHASE_INGRESSION:
                delta = float(self._effective_rate[i]) * float(dt)
                self._ring_radius[i] = max(0.0, float(self._ring_radius[i]) - delta)
                if self._ring_radius[i] < self._scission_frac * float(self._R_equator[i]):
                    self._has_completed[i] = True
                    self._scission_age[i] = 0.0
                    self._phase[i] = self.PHASE_ABSCISSION
                    self._total_scissions += 1

            elif ph == self.PHASE_ABSCISSION:
                abs_scale = 0.15 if self._drug_scale == 0.0 else 1.0
                self._scission_age[i] += dt_t * abs_scale
                if self._scission_age[i] >= self._ABSCISSION_DUR:
                    self._scission_age[i] = self._ABSCISSION_DUR
                    self._phase[i] = self.PHASE_FLATTENING
                    self._flatten_prog[i] = 0.0

            elif ph == self.PHASE_FLATTENING:
                self._flatten_prog[i] += dt_t / self._FLATTENING_DUR
                if self._flatten_prog[i] >= 1.0:
                    self._flatten_prog[i] = 1.0
                    self._phase[i] = self.PHASE_INTERPHASE
                    self._has_completed[i] = False
                    self._ring_radius[i] = 0.0
                    self._scission_age[i] = 0.0
                    self._has_daughter_pair[i] = True
                    self._remodel_age[i] = 0.0
                    self._interphase_timer[i] = float(self.rng.uniform(110.0, 200.0))
                    self._total_flattenings += 1

        self._step_count += 1
        self._time += float(dt)

    def fast_forward(self, lag: float) -> None:
        """Bounded-cost catch-up for multi-well continuous mode."""
        lag = float(lag)
        if lag <= 0.0:
            return
        n_steps = min(60, max(1, int(np.ceil(lag / 2.0))))
        step_dt = lag / n_steps
        for _ in range(n_steps):
            self.step(step_dt)

    # ──────────────────────────────────────────────────────────
    # Direct viewport helpers & C2-continuous phase kinematics
    # ──────────────────────────────────────────────────────────

    def _fov_transform(self) -> tuple[float, float, float, int, int]:
        """Compute (origin_x, origin_y, scale, out_h, out_w) matching SimBase._crop_fov."""
        out_w, out_h = int(self.viewport_width), int(self.viewport_height)
        fov_world = self._FOV_MAP.get(self.current_objectiv, min(512, self.width))
        cx_world = int(self.camera_offset[0] + self._drift_accumulator[0]) + out_w // 2
        cy_world = int(self.camera_offset[1] + self._drift_accumulator[1]) + out_h // 2
        half = fov_world / 2.0
        x0 = max(0.0, min(cx_world - half, float(self.width - fov_world)))
        y0 = max(0.0, min(cy_world - half, float(self.height - fov_world)))
        scale = out_w / float(fov_world)
        return x0, y0, scale, out_h, out_w

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Pass-through when already rendered directly at viewport resolution."""
        if full.shape[0] == self.viewport_height and full.shape[1] == self.viewport_width:
            return full
        return cv2.resize(
            full, (self.viewport_width, self.viewport_height),
            interpolation=cv2.INTER_AREA,
        )

    def _ingression_endpoints(self, R: float) -> tuple[float, float, float, float]:
        """Return exact (r_L_end, d_end, k_end, d_abs) matched across INGRESSION/ABSCISSION/FLATTENING."""
        f_s = self._scission_frac
        r_L_end = R * 0.74
        d_end = R * (math.sqrt(max(0.0, 0.74 * 0.74 - f_s * f_s)) + 0.070)
        k_end = 4.0 * max(0.0, math.hypot(d_end, f_s * R) - r_L_end)
        d_abs = d_end + 0.15 * R
        return r_L_end, d_end, k_end, d_abs

    def _ingression_progress(self, i: int) -> tuple[float, float]:
        """Return (f = rr/R, p in [0, 1]) where p=0 at ring_initial_frac and p=1 at scission_frac."""
        R = float(self._R_equator[i])
        f = float(np.clip(float(self._ring_radius[i]) / max(R, 1e-6), 0.0, 1.0))
        denom = max(self._ring_initial_frac - self._scission_frac, 1e-6)
        p = float(np.clip((self._ring_initial_frac - f) / denom, 0.0, 1.0))
        return f, p

    def _eval_wobble(
        self, i: int, lobe_idx: int, u: np.ndarray, v: np.ndarray, s_rel: np.ndarray, r_L: float, R: float
    ) -> np.ndarray:
        """Gentle organic mitotic sphere wobble vanishing smoothly at the equatorial furrow."""
        s2 = s_rel * s_rel
        damp = (np.float32(r_L) * s2) / (s2 + np.float32((0.28 * R) ** 2))
        u2 = u * u
        v2 = v * v
        return (
            self._w_c2[i, lobe_idx] * (u2 - v2)
            - self._w_s2[i, lobe_idx] * (np.float32(2.0) * u * v)
            + self._w_c3[i, lobe_idx] * (u * (np.float32(4.0) * u2 - np.float32(3.0)))
            - self._w_s3[i, lobe_idx] * (v * (np.float32(3.0) - np.float32(4.0) * v2))
        ) * damp

    # ──────────────────────────────────────────────────────────
    # Cached Static Confluent Epithelial Monolayer Optical Fields
    # ──────────────────────────────────────────────────────────

    def _optical_bg_layers(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cached static glass + sculpted 40x DIC confluent epithelial monolayer + debris."""
        key = (round(origin_x, 3), round(origin_y, 3), round(scale, 4), H, W)
        if self._opt_bg_cache is not None and self._opt_bg_cache[0] == key:
            return self._opt_bg_cache[1], self._opt_bg_cache[2], self._opt_bg_cache[3]

        f32 = np.float32
        sqrt_s = math.sqrt(max(scale, 0.25))
        opd = np.zeros((H, W), dtype=f32)
        absorb = np.zeros((H, W), dtype=f32)
        scatter = np.zeros((H, W), dtype=f32)

        # Sparse tiny crisp coverslip debris specks
        dbr_u8 = np.zeros((H, W), dtype=np.uint8)
        has_dbr = False
        for dx, dy, dr, amp in self._debris:
            px = (float(dx) - origin_x) * scale
            py = (float(dy) - origin_y) * scale
            rp = float(dr) * scale
            if -rp - 2.0 < px < W + rp + 2.0 and -rp - 2.0 < py < H + rp + 2.0 and rp >= 0.40:
                cv2.circle(
                    dbr_u8,
                    (int(round(px * 4.0)), int(round(py * 4.0))),
                    max(1, int(round(rp * 4.0))),
                    int(np.clip(float(amp) * 230.0, 60, 255)),
                    -1, lineType=cv2.LINE_AA, shift=2,
                )
                has_dbr = True
        if has_dbr:
            d_f = cv2.GaussianBlur(dbr_u8.astype(f32) * (1.0 / 255.0), (0, 0), max(0.32, 0.28 * sqrt_s))
            opd += f32(0.52) * d_f
            absorb += f32(0.15) * d_f
            scatter += f32(0.48) * d_f

        tile_fine, tile_coarse = _get_texture_tiles(scale)
        n_t = tile_fine.shape[0]
        ox_px = int(round(origin_x * scale))
        oy_px = int(round(origin_y * scale))
        ix = (np.arange(W) + ox_px) % n_t
        iy = (np.arange(H) + oy_px) % n_t
        tf_full = tile_fine[iy[:, None], ix[None, :]]
        tc_full = tile_coarse[iy[:, None], ix[None, :]]

        if self._bg_monolayer:
            mask_u8 = np.zeros((H, W), dtype=np.uint8)
            dome_u8 = np.zeros((H, W), dtype=np.uint8)
            rim_u8 = np.zeros((H, W), dtype=np.uint8)
            nuc_u8 = np.zeros((H, W), dtype=np.uint8)
            org_u8 = np.zeros((H, W), dtype=np.uint8)
            lip_u8 = np.zeros((H, W), dtype=np.uint8)
            nucl_dome = np.zeros((H, W), dtype=f32)

            pad_m = 68.0 * scale
            ring_specs = (
                (1.00, 38),
                (0.76, 108),
                (0.54, 180),
                (0.34, 240),
            )
            has_org = False
            has_lip = False
            lw_rim = max(1, int(round(0.95 * scale)))

            for bc in self._bg_monolayer:
                bx, by = bc["bx"], bc["by"]
                px_c = (bx - origin_x) * scale
                py_c = (by - origin_y) * scale
                if px_c < -pad_m or px_c > W + pad_m or py_c < -pad_m or py_c > H + pad_m:
                    continue

                prof = bc["prof"]
                px_v = (bc["vx"] - origin_x) * scale
                py_v = (bc["vy"] - origin_y) * scale
                poly_f = np.column_stack([px_v, py_v])
                poly_i = np.rint(poly_f).astype(np.int32)
                cv2.fillPoly(mask_u8, [poly_i], 255, lineType=cv2.LINE_AA)
                cv2.polylines(rim_u8, [np.rint(poly_f * 4.0).astype(np.int32)], True, 210, lw_rim, lineType=cv2.LINE_AA, shift=2)

                nc_x = px_c + prof["nuc_ox"] * scale
                nc_y = py_c + prof["nuc_oy"] * scale
                anchor = np.array([nc_x, nc_y], dtype=np.float32)
                for s_ring, val_r in ring_specs:
                    r_pts = np.rint(anchor + np.float32(s_ring) * (poly_f - anchor)).astype(np.int32)
                    cv2.fillPoly(dome_u8, [r_pts], val_r, lineType=cv2.LINE_AA)

                # Smooth lens-domed oval nucleus
                ctr_n = (int(round(nc_x)), int(round(nc_y)))
                ang_deg = math.degrees(prof["rot"])
                ax_n = (max(2, int(round(prof["nuc_rx"] * scale))), max(2, int(round(prof["nuc_ry"] * scale))))
                ax_n_in = (max(1, int(round(prof["nuc_rx"] * 0.62 * scale))), max(1, int(round(prof["nuc_ry"] * 0.62 * scale))))
                cv2.ellipse(dome_u8, ctr_n, ax_n, ang_deg, 0, 360, 255, -1, lineType=cv2.LINE_AA)
                cv2.ellipse(nuc_u8, ctr_n, ax_n, ang_deg, 0, 360, 194, -1, lineType=cv2.LINE_AA)
                cv2.ellipse(nuc_u8, ctr_n, ax_n_in, ang_deg, 0, 360, 255, -1, lineType=cv2.LINE_AA)

                # Analytical 3D hemispherical marble nucleoli (crisp DIC domes!)
                cr, sr = prof["cos_rot"], prof["sin_rot"]
                nrx, nry = prof["nuc_rx"], prof["nuc_ry"]
                for fx, fy, nr_um in prof["nucleoli"]:
                    rpx = nr_um * scale
                    if rpx < 0.70:
                        continue
                    ux = fx * nrx
                    uy = fy * nry
                    npx = nc_x + (ux * cr - uy * sr) * scale
                    npy = nc_y + (ux * sr + uy * cr) * scale
                    rad = int(math.ceil(rpx)) + 1
                    x0 = max(0, int(npx) - rad)
                    y0 = max(0, int(npy) - rad)
                    x1 = min(W, int(npx) + rad + 1)
                    y1 = min(H, int(npy) + rad + 1)
                    if x1 <= x0 or y1 <= y0:
                        continue
                    yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
                    rr2 = ((xx - f32(npx)) ** 2 + (yy - f32(npy)) ** 2) * f32(1.0 / (rpx * rpx))
                    hemi = np.sqrt(np.clip(f32(1.0) - rr2, f32(0.0), f32(1.0)))
                    np.maximum(nucl_dome[y0:y1, x0:x1], hemi, out=nucl_dome[y0:y1, x0:x1])

                # Discrete glistening perinuclear vesicles & small lipid droplets
                orgs = prof["organelles"]
                if len(orgs) > 0:
                    th = orgs[:, 0]
                    r_w = orgs[:, 1] * orgs[:, 2]
                    opx = px_c + r_w * np.cos(th) * scale
                    opy = py_c + r_w * np.sin(th) * scale
                    orp = orgs[:, 3] * scale
                    vis = (opx >= -3.0) & (opx <= W + 3.0) & (opy >= -3.0) & (opy <= H + 3.0) & (orp >= 0.36)
                    if np.any(vis):
                        has_org = True
                        px_s = np.rint(opx[vis] * 4.0).astype(np.int32)
                        py_s = np.rint(opy[vis] * 4.0).astype(np.int32)
                        rp_s = np.maximum(2, np.rint(orp[vis] * 4.0).astype(np.int32))
                        val_s = np.clip(np.rint(orgs[vis, 4] * 235.0), 65, 255).astype(np.int32)
                        is_lip = orgs[vis, 3] >= 1.02
                        for xk, yk, rk, vk, lk in zip(
                            px_s.tolist(), py_s.tolist(), rp_s.tolist(), val_s.tolist(), is_lip.tolist()
                        ):
                            cv2.circle(org_u8, (xk, yk), rk, vk, -1, lineType=cv2.LINE_AA, shift=2)
                            if lk:
                                has_lip = True
                                cv2.circle(lip_u8, (xk, yk), rk, vk, -1, lineType=cv2.LINE_AA, shift=2)

            mask_f = mask_u8.astype(f32) * (1.0 / 255.0)
            mask_sharp = cv2.GaussianBlur(mask_f, (0, 0), max(0.35, 0.36 * sqrt_s))
            dome_f = fast_blur(dome_u8.astype(f32) * (1.0 / 255.0), max(1.6, 2.6 * scale))
            T_bg = np.maximum(dome_f, f32(0.10) * mask_f) * mask_sharp
            rim_f = cv2.GaussianBlur(rim_u8.astype(f32) * (1.0 / 255.0), (0, 0), max(0.38, 0.42 * sqrt_s))

            nm = fast_blur(nuc_u8.astype(f32) * (1.0 / 255.0), max(0.55, 0.72 * scale))
            nm_strict = np.clip((nm - f32(0.10)) * f32(1.45), f32(0.0), f32(1.0))
            nuc_rim = np.clip(cv2.GaussianBlur(nm, (0, 0), max(0.65, 0.78 * sqrt_s)) - nm, f32(0.0), None)
            non_nuc = np.clip(f32(1.0) - f32(0.98) * nm_strict, f32(0.0), f32(1.0))

            org_f = (
                cv2.GaussianBlur(org_u8.astype(f32) * (1.0 / 255.0), (0, 0), max(0.32, 0.28 * scale))
                * mask_sharp * non_nuc
                if has_org else np.zeros((H, W), dtype=f32)
            )
            lip_f = (
                cv2.GaussianBlur(lip_u8.astype(f32) * (1.0 / 255.0), (0, 0), max(0.38, 0.34 * scale))
                * mask_sharp * non_nuc
                if has_lip else np.zeros((H, W), dtype=f32)
            )

            er_env = np.clip(T_bg * non_nuc, f32(0.0), f32(1.0)) * mask_sharp
            fine_er = np.clip(f32(0.68) * tf_full + f32(0.32) * tc_full, f32(-2.0), f32(2.0)) * er_env

            opd += (
                f32(0.13) * mask_sharp
                + f32(0.36) * T_bg
                + f32(0.085) * rim_f
                + f32(0.22) * nm
                + f32(0.22) * nuc_rim
                + f32(0.72) * nucl_dome
                + f32(0.38) * org_f
                + f32(0.20) * lip_f
                + f32(0.078) * fine_er
            )
            absorb += (
                f32(0.035) * T_bg
                + f32(0.032) * rim_f
                + f32(0.10) * nuc_rim
                + f32(0.18) * nucl_dome
                + f32(0.11) * org_f
                + f32(0.10) * lip_f
            )
            scatter += (
                f32(0.10) * rim_f
                + f32(0.20) * nuc_rim
                + f32(0.42) * nucl_dome
                + f32(0.42) * org_f
                + f32(0.50) * lip_f
            )

        self._opt_bg_cache = (key, opd, absorb, scatter)
        return opd, absorb, scatter

    # ──────────────────────────────────────────────────────────
    # Unified C2-Continuous Single-Cell & Dividing-Cell Optical Stamping
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _add_nucleoli_domes_local(
        nucl_dome: np.ndarray,
        x0: int,
        y0: int,
        origin_x: float,
        origin_y: float,
        scale: float,
        ncx_w: float,
        ncy_w: float,
        rot: float,
        nrx: float,
        nry: float,
        nucleoli: list[tuple[float, float, float]],
        nuc_scale: float,
        vis_amp: float,
    ) -> None:
        """Stamp analytical 3D hemispherical marble nucleoli into local patch ``nucl_dome``."""
        if vis_amp <= 0.01:
            return
        bh, bw = nucl_dome.shape
        cr = math.cos(rot)
        sr = math.sin(rot)
        f32 = np.float32
        amp_f = f32(vis_amp)
        for fx, fy, nr_um in nucleoli:
            rpx = nr_um * nuc_scale * scale
            if rpx < 0.60:
                continue
            ux = fx * nrx * nuc_scale
            uy = fy * nry * nuc_scale
            wx = ncx_w + ux * cr - uy * sr
            wy = ncy_w + ux * sr + uy * cr
            px = (wx - origin_x) * scale - x0
            py = (wy - origin_y) * scale - y0
            rad = int(math.ceil(rpx)) + 1
            bx0 = max(0, int(px) - rad)
            by0 = max(0, int(py) - rad)
            bx1 = min(bw, int(px) + rad + 1)
            by1 = min(bh, int(py) + rad + 1)
            if bx1 <= bx0 or by1 <= by0:
                continue
            yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(f32)
            rr2 = ((xx - f32(px)) ** 2 + (yy - f32(py)) ** 2) * f32(1.0 / (rpx * rpx))
            hemi = np.sqrt(np.clip(f32(1.0) - rr2, f32(0.0), f32(1.0))) * amp_f
            np.maximum(nucl_dome[by0:by1, bx0:bx1], hemi, out=nucl_dome[by0:by1, bx0:bx1])

    def _draw_retraction_fibers_local(
        self,
        opd: np.ndarray,
        absorb: np.ndarray,
        scatter: np.ndarray,
        cx_w: float,
        cy_w: float,
        contour: dict,
        r_inner: float,
        ret_vis: float,
        origin_x: float,
        origin_y: float,
        scale: float,
        H: int,
        W: int,
    ) -> None:
        """Draw crisp organic gently-curved mitotic retraction fibers from rim to spread tips."""
        if ret_vis <= 0.015:
            return
        angs = contour["ret_angles"]
        rads = contour["ret_radii"]
        curvs = contour.get("ret_curv")
        amps = contour.get("ret_amp")
        if len(angs) == 0:
            return
        max_tip = float(rads.max()) + 4.0
        px_c = (cx_w - origin_x) * scale
        py_c = (cy_w - origin_y) * scale
        pad = int(math.ceil(max_tip * scale)) + 4
        x0 = max(0, int(math.floor(px_c - pad)))
        y0 = max(0, int(math.floor(py_c - pad)))
        x1 = min(W, int(math.ceil(px_c + pad)))
        y1 = min(H, int(math.ceil(py_c + pad)))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return

        bh, bw = y1 - y0, x1 - x0
        fib_u8 = np.zeros((bh, bw), dtype=np.uint8)
        lx_c = px_c - x0
        ly_c = py_c - y0
        drawn = False
        lw = max(1, int(round(0.30 * scale)))
        u_q = np.linspace(0.0, 1.0, 6, dtype=np.float64)
        om_q = 1.0 - u_q
        for idx_r, (ang_f, r_tip_f) in enumerate(zip(angs.tolist(), rads.tolist())):
            if r_tip_f <= r_inner + 1.2:
                continue
            ca, sa = math.cos(ang_f), math.sin(ang_f)
            r0 = max(0.0, r_inner - 0.8) * scale
            r1 = r_tip_f * scale
            flen = r1 - r0
            curv = float(curvs[idx_r]) if curvs is not None else 0.0
            amp = float(amps[idx_r]) if amps is not None else 0.85
            p0x, p0y = lx_c + r0 * ca, ly_c + r0 * sa
            p1x = lx_c + r1 * ca - curv * flen * 0.45 * sa
            p1y = ly_c + r1 * sa + curv * flen * 0.45 * ca
            ctrlx = 0.5 * (p0x + p1x) - curv * flen * 0.28 * sa
            ctrly = 0.5 * (p0y + p1y) + curv * flen * 0.28 * ca
            qx = (om_q * om_q) * p0x + (2.0 * om_q * u_q) * ctrlx + (u_q * u_q) * p1x
            qy = (om_q * om_q) * p0y + (2.0 * om_q * u_q) * ctrly + (u_q * u_q) * p1y
            pts_s = np.rint(np.stack([qx, qy], axis=1) * 4.0).astype(np.int32)
            v_root = int(np.clip(round(188.0 * ret_vis * amp), 1, 255))
            v_tip = int(np.clip(round(92.0 * ret_vis * amp), 1, 255))
            cv2.polylines(fib_u8, [pts_s[:4]], False, v_root, lw, lineType=cv2.LINE_AA, shift=2)
            cv2.polylines(fib_u8, [pts_s[3:]], False, v_tip, 1, lineType=cv2.LINE_AA, shift=2)
            drawn = True
        if not drawn:
            return
        sqrt_s = math.sqrt(max(scale, 0.25))
        fib_f = cv2.GaussianBlur(fib_u8.astype(np.float32) * (1.0 / 255.0), (0, 0), max(0.24, 0.24 * sqrt_s))
        sl = (slice(y0, y1), slice(x0, x1))
        opd[sl] += np.float32(0.20) * fib_f
        absorb[sl] += np.float32(0.045) * fib_f
        scatter[sl] += np.float32(0.28) * fib_f

    def _stamp_single_morph_cell(
        self,
        opd: np.ndarray,
        absorb: np.ndarray,
        scatter: np.ndarray,
        mitotic_halo: np.ndarray,
        i: int,
        lobe_idx: int,
        cx_w: float,
        cy_w: float,
        contour: dict,
        r_round: float,
        morph_t: float,
        mitotic_h: float,
        nuc_vis: float,
        nucl_vis: float,
        nuc_scale: float,
        chrom_vis: float,
        spindle_w: float,
        ret_vis: float,
        opacity: float,
        origin_x: float,
        origin_y: float,
        scale: float,
        H: int,
        W: int,
        tile_fine: np.ndarray,
        tile_coarse: np.ndarray,
    ) -> None:
        """Render ONE continuously morphing cell (INTERPHASE / ROUNDING / FLATTENING daughter).

        ``morph_t = 0`` renders the exact scalloped polygonal spread contour;
        ``morph_t = 1`` renders the exact mitotic sphere of radius ``r_round`` + wobble.
        """
        if opacity <= 0.005:
            return
        f32 = np.float32
        R = float(self._R_equator[i])
        max_rad = max(float(contour["max_r"]) * (1.0 - morph_t) + r_round * morph_t, r_round) + 5.0
        px_c = (cx_w - origin_x) * scale
        py_c = (cy_w - origin_y) * scale
        x0 = max(0, int(math.floor(px_c - max_rad * scale - 2.0)))
        y0 = max(0, int(math.floor(py_c - max_rad * scale - 2.0)))
        x1 = min(W, int(math.ceil(px_c + max_rad * scale + 2.0)))
        y1 = min(H, int(math.ceil(py_c + max_rad * scale + 2.0)))
        if x1 <= x0 + 1 or y1 <= y0 + 1:
            return

        # Draw subtle taut retraction fibers first (so cell body sits cleanly over their roots!)
        if ret_vis > 0.015 and morph_t > 0.02:
            r_eff_mean = float(contour["major"] * 0.82) * (1.0 - morph_t) + r_round * morph_t
            self._draw_retraction_fibers_local(
                opd, absorb, scatter, cx_w, cy_w, contour, r_eff_mean,
                ret_vis * opacity, origin_x, origin_y, scale, H, W,
            )

        # Fast static cache for settled interphase cycling cells (zero per-frame recompute!)
        is_static_inter = (
            morph_t == 0.0
            and mitotic_h == 0.0
            and chrom_vis == 0.0
            and spindle_w == 0.0
            and opacity == 1.0
            and contour is self._cell_spread_profiles[i]
        )
        if is_static_inter:
            ckey = (i, round(origin_x, 3), round(origin_y, 3), round(scale, 4), H, W)
            cached = self._interphase_geom_cache.get(ckey)
            if cached is not None:
                cx0, cy0, cx1, cy1, c_opd, c_abs, c_scat, c_mask = cached
                inv_m = f32(1.0) - c_mask
                sl = (slice(cy0, cy1), slice(cx0, cx1))
                opd[sl] = opd[sl] * inv_m + c_opd * c_mask
                absorb[sl] = absorb[sl] * inv_m + c_abs * c_mask
                scatter[sl] = scatter[sl] * inv_m + c_scat * c_mask
                return

        bh, bw = y1 - y0, x1 - x0
        inv_s = f32(1.0 / scale)
        wx = (np.arange(x0, x1, dtype=f32) + f32(0.5)) * inv_s + f32(origin_x - cx_w)
        wy = (np.arange(y0, y1, dtype=f32) + f32(0.5)) * inv_s + f32(origin_y - cy_w)

        ax_xf, ax_yf = f32(self._ax_x[i]), f32(self._ax_y[i])
        eq_xf, eq_yf = f32(-self._ax_y[i]), f32(self._ax_x[i])
        s_rel = wx[None, :] * ax_xf + wy[:, None] * ax_yf
        t = wx[None, :] * eq_xf + wy[:, None] * eq_yf

        r_dist = np.sqrt(wx[None, :] ** 2 + wy[:, None] ** 2 + f32(1e-6))
        inv_r = f32(1.0) / r_dist
        uw = wx[None, :] * inv_r
        vw = wy[:, None] * inv_r

        # Morph boundary radius continuously between spread polygon and rounded sphere
        if morph_t < 0.9999:
            r_spread = _eval_polar_contour(uw, vw, contour)
        else:
            r_spread = f32(r_round)

        if morph_t > 0.0001:
            u_ax = s_rel * inv_r
            v_ax = t * inv_r
            w_m = self._eval_wobble(i, lobe_idx, u_ax, v_ax, s_rel, r_round, R)
            r_mit = f32(r_round) + w_m
        else:
            r_mit = f32(r_round)

        mt = f32(morph_t)
        r_eff = (f32(1.0) - mt) * r_spread + mt * r_mit
        sdf_e = r_dist - r_eff

        # Anti-aliased boundary mask (smooth across all magnifications)
        mask = np.clip(f32(0.5) - sdf_e * f32(scale), f32(0.0), f32(1.0))

        # Normalized inward depth from rim -> center
        u_depth = np.clip(-sdf_e / np.maximum(r_eff, f32(2.0)), f32(0.0), f32(1.0))
        T_flat = f32(0.13) + f32(0.32) * np.power(u_depth, f32(0.82))
        T_sphere = np.sqrt(np.maximum(f32(0.0), u_depth * (f32(2.0) - u_depth)))

        mh = f32(mitotic_h)
        opd_body = ((f32(1.0) - mh) * T_flat + mh * (f32(0.18) + f32(1.16) * T_sphere)) * mask

        # Crisp delicate cell margin ridge (flat cortex -> tight mitotic cortex)
        inv_wc = f32(1.0 / max(0.75, 0.040 * R))
        c_arg = (np.maximum(f32(0.0), -sdf_e) - f32(0.45)) * inv_wc
        c_u = np.maximum(f32(0.0), f32(1.0) - f32(0.45) * (c_arg * c_arg))
        cortex = mask * (c_u * c_u)

        # Smooth oval nucleus + crisp nuclear envelope ridge + 3D hemispherical marble nucleoli
        nuc_mask = np.zeros((bh, bw), dtype=f32)
        nuc_rim = np.zeros((bh, bw), dtype=f32)
        nucl_dome = np.zeros((bh, bw), dtype=f32)
        if nuc_vis > 0.01:
            # Smoothly center nucleus toward cell center as cell rounds up
            off_w = 1.0 - morph_t
            nox = contour["nuc_ox"] * off_w
            noy = contour["nuc_oy"] * off_w
            cr, sr = f32(contour["cos_rot"]), f32(contour["sin_rot"])
            dx_n = wx[None, :] - f32(nox)
            dy_n = wy[:, None] - f32(noy)
            u_n = dx_n * cr + dy_n * sr
            v_n = -dx_n * sr + dy_n * cr
            nrx = max(2.2, contour["nuc_rx"] * nuc_scale)
            nry = max(2.0, contour["nuc_ry"] * nuc_scale)
            rn2 = (u_n * u_n) * f32(1.0 / (nrx * nrx)) + (v_n * v_n) * f32(1.0 / (nry * nry))
            nv = f32(nuc_vis)
            nuc_mask = np.sqrt(np.maximum(f32(0.0), f32(1.0) - rn2)) * mask * nv
            d_rim = rn2 - f32(0.92)
            rim_u = np.maximum(f32(0.0), f32(1.0) - d_rim * d_rim * f32(8.0))
            nuc_rim = (rim_u * rim_u) * mask * nv
            if nucl_vis > 0.01:
                self._add_nucleoli_domes_local(
                    nucl_dome, x0, y0, origin_x, origin_y, scale,
                    cx_w + nox, cy_w + noy, contour["rot"],
                    contour["nuc_rx"], contour["nuc_ry"],
                    contour["nucleoli"], nuc_scale, nucl_vis,
                )
                nucl_dome *= mask

        # Condensed metaphase chromosomes (emerge smoothly during late ROUNDING)
        if chrom_vis > 0.01:
            d_ch = f32(0.05 * R)
            ch_span = f32(max(4.0, 0.48 * r_round))
            chrom_acc = np.zeros((bh, bw), dtype=f32)
            for p_idx, p_sgn in ((0, -1.0), (1, 1.0)):
                s_pole = f32(p_sgn * float(d_ch))
                for a_k in range(self._chrom_t.shape[2]):
                    ct0 = f32(float(self._chrom_t[i, p_idx, a_k]) * float(ch_span))
                    cs0 = s_pole + f32(p_sgn * float(self._chrom_s[i, p_idx, a_k]) * float(ch_span) * 0.45)
                    ang_k = float(self._chrom_ang[i, p_idx, a_k])
                    ca_k, sa_k = f32(math.cos(ang_k)), f32(math.sin(ang_k))
                    ds_a = s_rel - cs0
                    dt_a = t - ct0
                    u_a = ds_a * ca_k + dt_a * sa_k
                    v_a = -ds_a * sa_k + dt_a * ca_k
                    inv_l2 = f32(0.5 / (max(1.0, float(self._chrom_len[i, p_idx, a_k]) * r_round) ** 2))
                    inv_w2 = f32(0.5 / (max(0.7, float(self._chrom_wid[i, p_idx, a_k]) * r_round) ** 2))
                    arm_g = f32(self._chrom_amp[i, p_idx, a_k]) * np.exp(-(u_a * u_a * inv_l2 + v_a * v_a * inv_w2))
                    np.maximum(chrom_acc, arm_g, out=chrom_acc)
            chromatids = np.clip(chrom_acc, f32(0.0), f32(1.15)) * mask * f32(chrom_vis)
        else:
            chromatids = f32(0.0)

        # Metaphase spindle fibers (emerge smoothly during late ROUNDING, match INGRESSION p=0)
        if spindle_w > 0.01:
            d_sp = f32(0.68 * R)
            w_local = f32(0.42 * R)
            s_sp = np.maximum(f32(0.0), f32(1.0) - (s_rel / d_sp) ** 2)
            t_norm = t / w_local
            t_sp = np.maximum(f32(0.0), f32(1.0) - t_norm * t_norm)
            spindle_mask = (s_sp * np.sqrt(np.maximum(f32(0.0), s_sp))) * (t_sp * t_sp) * mask * f32(spindle_w)
            spindle_fib = spindle_mask * (
                f32(0.60) * np.sin(t_norm * f32(20.0) + self._bead_p1[i])
                + f32(0.40) * np.cos(t_norm * f32(34.0) - self._bead_p2[i])
            )
        else:
            spindle_mask = f32(0.0)
            spindle_fib = f32(0.0)

        # Discrete cell-local perinuclear vesicles moving coherently with morphing cytoplasm
        org_f = np.zeros((bh, bw), dtype=f32)
        orgs = contour["organelles"]
        if len(orgs) > 0:
            org_u8 = np.zeros((bh, bw), dtype=np.uint8)
            th = orgs[:, 0]
            r_frac = orgs[:, 1]
            r_spread_o = orgs[:, 2]
            r_eff_o = (1.0 - morph_t) * r_spread_o + morph_t * (r_round * 0.92)
            r_w = r_frac * r_eff_o
            t_now = float(self._time)
            jig_amp = 0.22 * morph_t
            ox_w = r_w * np.cos(th) + jig_amp * np.sin(0.42 * t_now + orgs[:, 5])
            oy_w = r_w * np.sin(th) + jig_amp * np.cos(0.37 * t_now + orgs[:, 5] * 1.3)
            opx = (cx_w + ox_w - origin_x) * scale - x0
            opy = (cy_w + oy_w - origin_y) * scale - y0
            orp = orgs[:, 3] * scale
            vis = (opx >= -2.0) & (opx <= bw + 2.0) & (opy >= -2.0) & (opy <= bh + 2.0) & (orp >= 0.36)
            if np.any(vis):
                px_s = np.rint(opx[vis] * 4.0).astype(np.int32)
                py_s = np.rint(opy[vis] * 4.0).astype(np.int32)
                rp_s = np.maximum(2, np.rint(orp[vis] * 4.0).astype(np.int32))
                val_s = np.clip(np.rint(orgs[vis, 4] * 235.0), 65, 255).astype(np.int32)
                for xk, yk, rk, vk in zip(px_s.tolist(), py_s.tolist(), rp_s.tolist(), val_s.tolist()):
                    cv2.circle(org_u8, (xk, yk), rk, vk, -1, lineType=cv2.LINE_AA, shift=2)
                org_f = cv2.GaussianBlur(org_u8.astype(f32) * (1.0 / 255.0), (0, 0), max(0.32, 0.28 * scale))

        # Strictly exclude cytoplasmic granules from smooth nucleus, spindle & condensed chromatin
        nm_strict = np.clip((nuc_mask - f32(0.08)) * f32(1.55), f32(0.0), f32(1.0))
        clear_zone = np.minimum(
            f32(0.95),
            f32(0.95) * nm_strict + f32(0.65) * spindle_mask + f32(0.80) * chromatids,
        )
        org_masked = org_f * mask * (f32(1.0) - clear_zone)

        # Subtle cell-local ER cytoplasmic micro-texture
        n_t = tile_fine.shape[0]
        px_m = int(round((cx_w - origin_x) * scale))
        py_m = int(round((cy_w - origin_y) * scale))
        ox_t = int(self._tex_off[i, 0] * n_t)
        oy_t = int(self._tex_off[i, 1] * n_t)
        ix = (np.arange(x0, x1) - px_m + ox_t) % n_t
        iy = (np.arange(y0, y1) - py_m + oy_t) % n_t
        tf = tile_fine[iy[:, None], ix[None, :]]
        tc = tile_coarse[iy[:, None], ix[None, :]]
        T_env = (f32(1.0) - mh) * (u_depth * f32(0.85) + f32(0.15)) + mh * T_sphere
        fine_er = np.clip(f32(0.65) * tf + f32(0.35) * tc, f32(-2.0), f32(2.0)) * T_env * mask * (f32(1.0) - clear_zone)

        # Combine into physical OPD, absorption, scatter (calibrated to match _optical_bg_layers at h=0!)
        cell_opd = (
            opd_body
            + (f32(0.085) + f32(0.12) * mh) * cortex
            + f32(0.22) * nuc_mask
            + f32(0.22) * nuc_rim
            + f32(0.72) * nucl_dome
            + f32(0.42) * chromatids
            + f32(0.055) * spindle_mask
            + f32(0.095) * spindle_fib
            + (f32(0.38) + f32(0.06) * mh) * org_masked
            + f32(0.078) * fine_er
        )
        cell_abs = (
            (f32(0.032) + f32(0.025) * mh) * T_env * mask
            + (f32(0.032) + f32(0.095) * mh) * cortex
            + f32(0.10) * nuc_rim
            + f32(0.18) * nucl_dome
            + f32(0.62) * chromatids
            + f32(0.11) * org_masked
        )
        cell_scat = (
            (f32(0.10) + f32(0.55) * mh) * cortex
            + f32(0.12) * T_sphere * mh
            + f32(0.20) * nuc_rim
            + f32(0.42) * nucl_dome
            + f32(0.40) * chromatids
            + f32(0.30) * np.abs(spindle_fib)
            + f32(0.42) * org_masked
        )

        # Composite cleanly onto viewport fields
        if is_static_inter:
            if len(self._interphase_geom_cache) > 64:
                self._interphase_geom_cache.clear()
            self._interphase_geom_cache[(i, round(origin_x, 3), round(origin_y, 3), round(scale, 4), H, W)] = (
                x0, y0, x1, y1, cell_opd, cell_abs, cell_scat, mask,
            )
        m_eff = mask * f32(opacity)
        inv_m = f32(1.0) - m_eff
        sl = (slice(y0, y1), slice(x0, x1))
        opd[sl] = opd[sl] * inv_m + cell_opd * m_eff
        absorb[sl] = absorb[sl] * inv_m + cell_abs * m_eff
        scatter[sl] = scatter[sl] * inv_m + cell_scat * m_eff

        if mitotic_h > 0.01:
            cell_halo = (f32(0.38) * mask + f32(0.62) * T_sphere) * f32((mitotic_h ** 1.35) * opacity)
            np.maximum(mitotic_halo[sl], cell_halo, out=mitotic_halo[sl])

    def _dividing_cell_sdf(
        self,
        i: int,
        origin_x: float,
        origin_y: float,
        scale: float,
        H: int,
        W: int,
        need_blebs: bool,
    ):
        """Evaluate exact C2-continuous dumbbell / abscission-bridge SDF for INGRESSION & ABSCISSION."""
        f32 = np.float32
        ph = int(self._phase[i])
        R = float(self._R_equator[i])
        cx = float(self._mother_cx[i])
        cy = float(self._mother_cy[i])
        ax_x = float(self._ax_x[i])
        ax_y = float(self._ax_y[i])
        eq_x = -ax_y
        eq_y = ax_x

        r_L_end, d_end, k_end, d_abs = self._ingression_endpoints(R)

        if ph == self.PHASE_INGRESSION:
            f, p = self._ingression_progress(i)
            rr = float(self._ring_radius[i])
            u_anaph = _smootherstep(min(1.0, p / 0.16))
            asym_eff = float(self._asymmetry[i]) * _smootherstep(min(1.0, p / 0.25))
            r_L = R * (0.74 + 0.26 * ((1.0 - p) ** 1.65))
            # Smoothly transition waist radius from R (at p=0) to rr (for p>=0.16)
            r_w = (1.0 - u_anaph) * R + u_anaph * rr
            d_min = math.sqrt(max(0.0, r_L * r_L - rr * rr))
            d_pad = R * (0.045 + 0.055 * math.sin(math.pi * p) + 0.025 * p)
            d = u_anaph * (d_min + d_pad)
            k = 4.0 * max(0.0, math.hypot(d, r_w) - r_L)
            w2_blend = u_anaph
            bleb_w = _smootherstep(min(1.0, p / 0.20))
            age_norm = 0.0
        else:  # PHASE_ABSCISSION
            f = 0.0
            p = 1.0
            rr = 0.0
            age_norm = float(np.clip(float(self._scission_age[i]) / self._ABSCISSION_DUR, 0.0, 1.0))
            s_a = _smootherstep(age_norm)
            asym_eff = float(self._asymmetry[i])
            r_L = R * (0.74 + 0.03 * s_a)
            d = d_end + 0.15 * R * s_a
            k = k_end
            w2_blend = 1.0
            bleb_w = 1.0 - _smootherstep(min(1.0, age_norm / 0.72))

        furrow_x = cx + asym_eff * ax_x
        furrow_y = cy + asym_eff * ax_y
        half_len = d + r_L + 6.5
        half_wid = r_L + 6.5
        hx = half_len * abs(ax_x) + half_wid * abs(eq_x)
        hy = half_len * abs(ax_y) + half_wid * abs(eq_y)

        px_f = (furrow_x - origin_x) * scale
        py_f = (furrow_y - origin_y) * scale
        x0 = max(0, int(math.floor(px_f - hx * scale - 2.0)))
        y0 = max(0, int(math.floor(py_f - hy * scale - 2.0)))
        x1 = min(W, int(math.ceil(px_f + hx * scale + 2.0)))
        y1 = min(H, int(math.ceil(py_f + hy * scale + 2.0)))
        if x1 <= x0 + 1 or y1 <= y0 + 1:
            return None

        inv_s = f32(1.0 / scale)
        wx = (np.arange(x0, x1, dtype=f32) + f32(0.5)) * inv_s + f32(origin_x - furrow_x)
        wy = (np.arange(y0, y1, dtype=f32) + f32(0.5)) * inv_s + f32(origin_y - furrow_y)

        ax_xf, ax_yf = f32(ax_x), f32(ax_y)
        eq_xf, eq_yf = f32(eq_x), f32(eq_y)
        s_rel = wx[None, :] * ax_xf + wy[:, None] * ax_yf
        t = wx[None, :] * eq_xf + wy[:, None] * eq_yf
        t2 = t * t

        df = f32(d)
        rLf = f32(r_L)
        s1 = s_rel + df
        s2 = s_rel - df
        r1 = np.sqrt(s1 * s1 + t2 + f32(1e-6))
        r2 = np.sqrt(s2 * s2 + t2 + f32(1e-6))
        inv_r1 = f32(1.0) / r1
        inv_r2 = f32(1.0) / r2
        u1, v1 = s1 * inv_r1, t * inv_r1
        u2, v2 = s2 * inv_r2, t * inv_r2

        w1 = self._eval_wobble(i, 0, u1, v1, s_rel, r_L, R)
        w2_raw = self._eval_wobble(i, 1, u2, v2, s_rel, r_L, R)
        w2 = (f32(1.0 - w2_blend) * w1 + f32(w2_blend) * w2_raw) if w2_blend < 0.999 else w2_raw

        d1 = r1 - (rLf + w1)
        d2 = r2 - (rLf + w2)

        def _smin_lobes(k_val: float) -> np.ndarray:
            if k_val <= 1e-4:
                return np.minimum(d1, d2)
            kf = f32(k_val)
            h = np.clip(f32(0.5) + f32(0.5 / k_val) * (d2 - d1), f32(0.0), f32(1.0))
            omh = f32(1.0) - h
            sdf_raw = d2 * omh + d1 * h - kf * h * omh
            gs = h * u1 + omh * u2
            gt = h * v1 + omh * v2
            gnorm = np.sqrt(gs * gs + gt * gt)
            min_gnorm = f32(max(0.14, max(rr, self._scission_frac * R) / max(d + r_L, 1.0)))
            return sdf_raw / np.maximum(gnorm, min_gnorm)

        if ph == self.PHASE_INGRESSION:
            sdf_e = _smin_lobes(k)
        else:
            sdf_lobes = np.minimum(d1, d2)
            # Smoothly morph from pinched furrow (a=0) -> slender bridge (a=0.35..0.85) -> severed (a=1)
            w_br = _smootherstep(min(1.0, age_norm / 0.32))
            bridge_sever = _smootherstep(max(0.0, (age_norm - 0.80) / 0.20))
            bridge_w = max(0.50, (self._scission_frac * R) * (1.0 - 0.72 * age_norm))
            bridge_len = max(1.0, d - 0.62 * r_L)
            ds_b = np.maximum(f32(0.0), np.abs(s_rel) - f32(bridge_len))
            d_bridge = np.sqrt(ds_b * ds_b + t2 + f32(1e-6)) - f32(bridge_w)
            kb_br = f32(1.35 * (1.0 - 0.65 * age_norm))
            if kb_br > 1e-3:
                h_br = np.clip(f32(0.5) + f32(0.5 / float(kb_br)) * (sdf_lobes - d_bridge), f32(0.0), f32(1.0))
                sdf_with_br = sdf_lobes * (f32(1.0) - h_br) + d_bridge * h_br - kb_br * h_br * (f32(1.0) - h_br)
            else:
                sdf_with_br = np.minimum(sdf_lobes, d_bridge)
            sdf_abs = f32(1.0 - bridge_sever) * sdf_with_br + f32(bridge_sever) * sdf_lobes
            if w_br < 0.999:
                sdf_ing0 = _smin_lobes(k_end)
                sdf_e = f32(1.0 - w_br) * sdf_ing0 + f32(w_br) * sdf_abs
            else:
                sdf_e = sdf_abs

        if need_blebs and bleb_w > 0.02:
            t_now = float(self._time)
            kb = f32(3.0)
            for b in range(self._bleb_lobe.shape[1]):
                breath = 0.5 + 0.5 * math.sin(t_now * float(self._bleb_freq[i, b]) + float(self._bleb_phase[i, b]))
                rb = float(self._bleb_rad[i, b]) * r_L * (0.4 + 0.6 * breath) * bleb_w
                if rb < 0.65:
                    continue
                sgn = float(self._bleb_lobe[i, b])
                ang_b = float(self._bleb_ang[i, b])
                dist_b = r_L - 0.65 * rb
                bs = f32(sgn * (d + dist_b * math.cos(ang_b)))
                bt = f32(dist_b * math.sin(ang_b))
                db = np.sqrt((s_rel - bs) ** 2 + (t - bt) ** 2 + f32(1e-5)) - f32(rb)
                hb = np.clip(f32(0.5) + f32(0.5 / 3.0) * (sdf_e - db), f32(0.0), f32(1.0))
                sdf_e = sdf_e * (f32(1.0) - hb) + db * hb - kb * hb * (f32(1.0) - hb)

        mask = np.clip(f32(0.5) - sdf_e * f32(scale), f32(0.0), f32(1.0))
        u_depth = np.clip(-sdf_e * f32(1.0 / max(r_L, 1.0)), f32(0.0), f32(1.0))
        T = np.sqrt(np.maximum(f32(0.0), u_depth * (f32(2.0) - u_depth))) * mask

        return (
            x0, y0, x1, y1,
            furrow_x, furrow_y, s_rel, t, t2, sdf_e, mask, T,
            R, rr, r_L, d, f, p, age_norm,
        )

    def _stamp_dividing_cell(
        self,
        opd: np.ndarray,
        absorb: np.ndarray,
        scatter: np.ndarray,
        mitotic_halo: np.ndarray,
        i: int,
        origin_x: float,
        origin_y: float,
        scale: float,
        H: int,
        W: int,
        tile_fine: np.ndarray,
        tile_coarse: np.ndarray,
    ) -> None:
        """Render dividing mitotic cell in INGRESSION or ABSCISSION into optical fields."""
        res = self._dividing_cell_sdf(i, origin_x, origin_y, scale, H, W, need_blebs=True)
        if res is None:
            return
        (
            x0, y0, x1, y1,
            furrow_x, furrow_y, s_rel, t, t2, sdf_e, mask, T,
            R, rr, r_L, d, f, p, age_norm,
        ) = res
        f32 = np.float32
        ph = int(self._phase[i])
        bh, bw = y1 - y0, x1 - x0
        ax_x, ax_y = float(self._ax_x[i]), float(self._ax_y[i])
        cx_m, cy_m = float(self._mother_cx[i]), float(self._mother_cy[i])

        # Draw taut retraction fibers anchored at original spread tips around mother center
        self._draw_retraction_fibers_local(
            opd, absorb, scatter, cx_m, cy_m, self._cell_spread_profiles[i],
            r_L + 0.55 * d, 1.0, origin_x, origin_y, scale, H, W,
        )

        inv_wc = f32(1.0 / max(0.75, 0.040 * R))
        c_arg = (np.maximum(f32(0.0), -sdf_e) - f32(0.45)) * inv_wc
        c_u = np.maximum(f32(0.0), f32(1.0) - f32(0.45) * (c_arg * c_arg))
        cortex = mask * (c_u * c_u)

        # Reforming daughter nuclei & 3D marble nucleoli (C2-continuous into FLATTENING!)
        d_profs = self._daughter_spread_profiles[i]
        if ph == self.PHASE_INGRESSION:
            nuc_vis = 0.45 * _smootherstep(max(0.0, (p - 0.62) / 0.38))
            nucl_vis = 0.12 * _smootherstep(max(0.0, (p - 0.78) / 0.22))
            nuc_scale = 0.62 + 0.08 * p
            d_nuc = 0.90 * d
            chrom_vis = 0.95 * (1.0 - 0.65 * _smootherstep(max(0.0, (p - 0.55) / 0.45)))
            d_ch = 0.05 * R + (max(0.36 * R, 0.80 * d) - 0.05 * R) * _smootherstep(min(1.0, p / 0.42))
            spindle_w = (0.70 + 0.30 * _smootherstep(min(1.0, p / 0.25))) * (1.0 - 0.75 * _smootherstep(max(0.0, (p - 0.72) / 0.28)))
        else:  # PHASE_ABSCISSION
            s_a = _smootherstep(age_norm)
            nuc_vis = 0.45 + 0.35 * s_a
            nucl_vis = 0.12 + 0.33 * s_a
            nuc_scale = 0.70 + 0.06 * s_a
            d_nuc = (0.90 + 0.10 * s_a) * d
            chrom_vis = 0.3325 * (1.0 - _smootherstep(min(1.0, age_norm / 0.75)))
            d_ch = max(0.36 * R, 0.80 * d)
            spindle_w = 0.25 * (1.0 - _smootherstep(min(1.0, age_norm / 0.40)))

        # Daughter nuclei aligned with daughter interphase profiles (exact match at FLATTENING fe=0!)
        nuc_mask = np.zeros((bh, bw), dtype=f32)
        nuc_rim = np.zeros((bh, bw), dtype=f32)
        nucl_dome = np.zeros((bh, bw), dtype=f32)
        if nuc_vis > 0.01:
            inv_s = f32(1.0 / scale)
            wx_g = (np.arange(x0, x1, dtype=f32) + f32(0.5)) * inv_s + f32(origin_x)
            wy_g = (np.arange(y0, y1, dtype=f32) + f32(0.5)) * inv_s + f32(origin_y)
            nv = f32(nuc_vis)
            for d_idx, sgn in ((0, -1.0), (1, 1.0)):
                dp = d_profs[d_idx]
                ncx = furrow_x + sgn * d_nuc * ax_x
                ncy = furrow_y + sgn * d_nuc * ax_y
                cr, sr = f32(dp["cos_rot"]), f32(dp["sin_rot"])
                dx_n = wx_g[None, :] - f32(ncx)
                dy_n = wy_g[:, None] - f32(ncy)
                u_n = dx_n * cr + dy_n * sr
                v_n = -dx_n * sr + dy_n * cr
                nrx = max(2.2, dp["nuc_rx"] * nuc_scale)
                nry = max(2.0, dp["nuc_ry"] * nuc_scale)
                rn2 = (u_n * u_n) * f32(1.0 / (nrx * nrx)) + (v_n * v_n) * f32(1.0 / (nry * nry))
                nm_d = np.sqrt(np.maximum(f32(0.0), f32(1.0) - rn2)) * mask * nv
                d_rim = rn2 - f32(0.92)
                rim_u = np.maximum(f32(0.0), f32(1.0) - d_rim * d_rim * f32(8.0))
                nr_d = (rim_u * rim_u) * mask * nv
                np.maximum(nuc_mask, nm_d, out=nuc_mask)
                np.maximum(nuc_rim, nr_d, out=nuc_rim)
                if nucl_vis > 0.01:
                    self._add_nucleoli_domes_local(
                        nucl_dome, x0, y0, origin_x, origin_y, scale,
                        ncx, ncy, dp["rot"], dp["nuc_rx"], dp["nuc_ry"],
                        dp["nucleoli"], nuc_scale, nucl_vis,
                    )
            nucl_dome *= mask

        # Condensed anaphase chromatids
        if chrom_vis > 0.01:
            ch_span = f32(max(3.6, (0.48 - 0.06 * p) * r_L))
            s_spread_fac = 0.45 + 0.55 * _smootherstep(min(1.0, p / 0.35))
            chrom_acc = np.zeros((bh, bw), dtype=f32)
            for p_idx, p_sgn in ((0, -1.0), (1, 1.0)):
                s_pole = f32(p_sgn * d_ch)
                for a_k in range(self._chrom_t.shape[2]):
                    ct0 = f32(float(self._chrom_t[i, p_idx, a_k]) * float(ch_span))
                    cs0 = s_pole + f32(p_sgn * float(self._chrom_s[i, p_idx, a_k]) * float(ch_span) * s_spread_fac)
                    ang_k = float(self._chrom_ang[i, p_idx, a_k])
                    ca_k, sa_k = f32(math.cos(ang_k)), f32(math.sin(ang_k))
                    ds_a = s_rel - cs0
                    dt_a = t - ct0
                    u_a = ds_a * ca_k + dt_a * sa_k
                    v_a = -ds_a * sa_k + dt_a * ca_k
                    inv_l2 = f32(0.5 / (max(1.0, float(self._chrom_len[i, p_idx, a_k]) * r_L) ** 2))
                    inv_w2 = f32(0.5 / (max(0.7, float(self._chrom_wid[i, p_idx, a_k]) * r_L) ** 2))
                    arm_g = f32(self._chrom_amp[i, p_idx, a_k]) * np.exp(-(u_a * u_a * inv_l2 + v_a * v_a * inv_w2))
                    np.maximum(chrom_acc, arm_g, out=chrom_acc)
            chromatids = np.clip(chrom_acc, f32(0.0), f32(1.15)) * mask * f32(chrom_vis)
        else:
            chromatids = f32(0.0)

        # Converging central spindle (matches ROUNDING rp=1 at p=0!)
        if spindle_w > 0.01:
            u_sp = _smootherstep(min(1.0, p / 0.25))
            d_sp = f32((1.0 - u_sp) * (0.68 * R) + u_sp * max(0.52 * R, 1.02 * d))
            w_eq = (1.0 - u_sp) * (0.42 * R) + u_sp * max(1.8, 0.72 * max(rr, self._scission_frac * R))
            w_local = f32(w_eq) + np.abs(s_rel) * f32(0.42 * u_sp)
            s_sp = np.maximum(f32(0.0), f32(1.0) - (s_rel / d_sp) ** 2)
            t_norm = t / w_local
            t_sp = np.maximum(f32(0.0), f32(1.0) - t_norm * t_norm)
            spindle_mask = (s_sp * np.sqrt(np.maximum(f32(0.0), s_sp))) * (t_sp * t_sp) * mask * f32(spindle_w)
            spindle_fib = spindle_mask * (
                f32(0.60) * np.sin(t_norm * f32(20.0) + self._bead_p1[i])
                + f32(0.40) * np.cos(t_norm * f32(34.0) - self._bead_p2[i])
            )
        else:
            spindle_mask = f32(0.0)
            spindle_fib = f32(0.0)

        # Perinuclear organelles: in INGRESSION split mother pool smoothly into both lobes;
        # in ABSCISSION smoothly transition from mother pool -> daughter pools so
        # ABSCISSION(a=1) -> FLATTENING(fp=0) is pixel-continuous!
        org_f = np.zeros((bh, bw), dtype=f32)
        t_now = float(self._time)
        m_org_w = 1.0 if ph == self.PHASE_INGRESSION else (1.0 - _smootherstep(age_norm))
        d_org_w = 0.0 if ph == self.PHASE_INGRESSION else _smootherstep(age_norm)
        org_u8 = np.zeros((bh, bw), dtype=np.uint8)
        has_any_org = False

        if m_org_w > 0.02:
            orgs = self._cell_spread_profiles[i]["organelles"]
            if len(orgs) > 0:
                th = orgs[:, 0]
                r_w = orgs[:, 1] * (r_L * 0.92)
                lx_o = r_w * np.cos(th) + 0.22 * np.sin(0.42 * t_now + orgs[:, 5])
                ly_o = r_w * np.sin(th) + 0.22 * np.cos(0.37 * t_now + orgs[:, 5] * 1.3)
                proj = lx_o * ax_x + ly_o * ax_y
                pole_sgn = np.where(proj >= 0.0, 1.0, -1.0)
                wx_o = furrow_x + lx_o + pole_sgn * d * ax_x
                wy_o = furrow_y + ly_o + pole_sgn * d * ax_y
                opx = (wx_o - origin_x) * scale - x0
                opy = (wy_o - origin_y) * scale - y0
                orp = orgs[:, 3] * scale
                vis = (opx >= -2.0) & (opx <= bw + 2.0) & (opy >= -2.0) & (opy <= bh + 2.0) & (orp >= 0.36)
                if np.any(vis):
                    has_any_org = True
                    px_s = np.rint(opx[vis] * 4.0).astype(np.int32)
                    py_s = np.rint(opy[vis] * 4.0).astype(np.int32)
                    rp_s = np.maximum(2, np.rint(orp[vis] * 4.0).astype(np.int32))
                    val_s = np.clip(np.rint(orgs[vis, 4] * 235.0 * m_org_w), 1, 255).astype(np.int32)
                    for xk, yk, rk, vk in zip(px_s.tolist(), py_s.tolist(), rp_s.tolist(), val_s.tolist()):
                        cv2.circle(org_u8, (xk, yk), rk, vk, -1, lineType=cv2.LINE_AA, shift=2)

        if d_org_w > 0.02:
            for d_idx, sgn in ((0, -1.0), (1, 1.0)):
                orgs_d = d_profs[d_idx]["organelles"]
                if len(orgs_d) == 0:
                    continue
                th = orgs_d[:, 0]
                r_w = orgs_d[:, 1] * (r_L * 0.92)
                wx_o = (furrow_x + sgn * d * ax_x) + r_w * np.cos(th) + 0.22 * np.sin(0.42 * t_now + orgs_d[:, 5])
                wy_o = (furrow_y + sgn * d * ax_y) + r_w * np.sin(th) + 0.22 * np.cos(0.37 * t_now + orgs_d[:, 5] * 1.3)
                opx = (wx_o - origin_x) * scale - x0
                opy = (wy_o - origin_y) * scale - y0
                orp = orgs_d[:, 3] * scale
                vis = (opx >= -2.0) & (opx <= bw + 2.0) & (opy >= -2.0) & (opy <= bh + 2.0) & (orp >= 0.36)
                if np.any(vis):
                    has_any_org = True
                    px_s = np.rint(opx[vis] * 4.0).astype(np.int32)
                    py_s = np.rint(opy[vis] * 4.0).astype(np.int32)
                    rp_s = np.maximum(2, np.rint(orp[vis] * 4.0).astype(np.int32))
                    val_s = np.clip(np.rint(orgs_d[vis, 4] * 235.0 * d_org_w), 1, 255).astype(np.int32)
                    for xk, yk, rk, vk in zip(px_s.tolist(), py_s.tolist(), rp_s.tolist(), val_s.tolist()):
                        cv2.circle(org_u8, (xk, yk), rk, vk, -1, lineType=cv2.LINE_AA, shift=2)

        if has_any_org:
            org_f = cv2.GaussianBlur(org_u8.astype(f32) * (1.0 / 255.0), (0, 0), max(0.32, 0.28 * scale))

        nm_strict = np.clip((nuc_mask - f32(0.08)) * f32(1.55), f32(0.0), f32(1.0))
        clear_zone = np.minimum(
            f32(0.95),
            f32(0.95) * nm_strict + f32(0.65) * spindle_mask + f32(0.80) * chromatids,
        )
        org_masked = org_f * mask * (f32(1.0) - clear_zone)

        n_t = tile_fine.shape[0]
        px_m = int(round((cx_m - origin_x) * scale))
        py_m = int(round((cy_m - origin_y) * scale))
        ox_t = int(self._tex_off[i, 0] * n_t)
        oy_t = int(self._tex_off[i, 1] * n_t)
        ix = (np.arange(x0, x1) - px_m + ox_t) % n_t
        iy = (np.arange(y0, y1) - py_m + oy_t) % n_t
        tf = tile_fine[iy[:, None], ix[None, :]]
        tc = tile_coarse[iy[:, None], ix[None, :]]
        fine_er = np.clip(f32(0.65) * tf + f32(0.35) * tc, f32(-2.0), f32(2.0)) * T * (f32(1.0) - clear_zone)

        cell_opd = (
            (f32(0.18) * mask + f32(1.16) * T)
            + f32(0.205) * cortex
            + f32(0.22) * nuc_mask
            + f32(0.22) * nuc_rim
            + f32(0.72) * nucl_dome
            + f32(0.42) * chromatids
            + f32(0.055) * spindle_mask
            + f32(0.095) * spindle_fib
            + f32(0.44) * org_masked
            + f32(0.078) * fine_er
        )
        cell_abs = (
            f32(0.057) * T
            + f32(0.127) * cortex
            + f32(0.10) * nuc_rim
            + f32(0.18) * nucl_dome
            + f32(0.62) * chromatids
            + f32(0.11) * org_masked
        )
        cell_scat = (
            f32(0.12) * T
            + f32(0.65) * cortex
            + f32(0.20) * nuc_rim
            + f32(0.42) * nucl_dome
            + f32(0.40) * chromatids
            + f32(0.30) * np.abs(spindle_fib)
            + f32(0.42) * org_masked
        )

        # Flemming midbody (smoothly builds in late ingression, persists through abscission)
        mb_w = 0.0
        if ph == self.PHASE_INGRESSION and f < 0.55:
            mb_w = _smootherstep(min(1.0, (0.55 - f) / 0.35))
        elif ph == self.PHASE_ABSCISSION:
            mb_w = 1.0 - 0.72 * _smootherstep(max(0.0, (age_norm - 0.30) / 0.70))

        if mb_w > 0.01:
            rr_mb = max(rr, self._scission_frac * R)
            inv_mbs2 = f32(1.0 / (max(1.1, 0.064 * R) ** 2))
            inv_mbt2 = f32(1.0 / (max(1.3, 0.85 * rr_mb) ** 2))
            mb_env = np.exp(-(s_rel * s_rel * inv_mbs2 + t2 * inv_mbt2))
            # Mask midbody softly inside body during ingression, allow persistent remnant during abscission
            mb_env = mb_env * (mask if ph == self.PHASE_INGRESSION else np.maximum(mask, f32(0.85)))
            cell_opd += f32(0.42 * mb_w) * mb_env
            cell_abs += f32(0.36 * mb_w) * mb_env
            cell_scat += f32(0.80 * mb_w) * mb_env

        inv_m = f32(1.0) - mask
        sl = (slice(y0, y1), slice(x0, x1))
        opd[sl] = opd[sl] * inv_m + cell_opd * mask
        absorb[sl] = absorb[sl] * inv_m + cell_abs * mask
        scatter[sl] = scatter[sl] * inv_m + cell_scat * mask

        cell_halo = f32(0.38) * mask + f32(0.62) * T
        np.maximum(mitotic_halo[sl], cell_halo, out=mitotic_halo[sl])

    def _build_full_optical_fields(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> tuple[OpticalPathField, np.ndarray, bool]:
        """Build unified physical OpticalPathField + mitotic halo field for viewport."""
        opd_base, abs_base, scat_base = self._optical_bg_layers(origin_x, origin_y, scale, H, W)
        opd = opd_base.copy()
        absorb = abs_base.copy()
        scatter = scat_base.copy()
        mitotic_halo = np.zeros((H, W), dtype=np.float32)
        has_halo = False

        tile_fine, tile_coarse = _get_texture_tiles(scale)

        # Pass 1: Flat interphase & flattening cells first (so raised mitotic domes render cleanly on top)
        for pass_mitotic in (False, True):
            for i in range(self.n_cells):
                ph = int(self._phase[i])
                is_mitotic_pass = ph in (self.PHASE_ROUNDING, self.PHASE_INGRESSION, self.PHASE_ABSCISSION)
                if is_mitotic_pass != pass_mitotic:
                    continue

                cx = float(self._mother_cx[i])
                cy = float(self._mother_cy[i])
                R = float(self._R_equator[i])
                ax_x = float(self._ax_x[i])
                ax_y = float(self._ax_y[i])
                asym = float(self._asymmetry[i])
                _, _, _, d_abs = self._ingression_endpoints(R)
                r_abs = R * 0.77

                if ph == self.PHASE_INTERPHASE:
                    if self._has_daughter_pair[i]:
                        rem = float(np.clip(self._remodel_age[i] / self._REMODEL_DUR, 0.0, 1.0))
                        # First 35% of interphase: both flat daughters sit at 100% contrast!
                        # Remaining 65%: daughter 0 gently crawls back to (cx, cy) morphing
                        # into the mother spread contour, while daughter 1 gently drifts outward
                        # and softly recedes into the monolayer without any pop.
                        crawl_e = _smootherstep(max(0.0, (rem - 0.15) / 0.85))
                        fade_d1 = 1.0 - _smootherstep(max(0.0, (rem - 0.35) / 0.65))
                        d_flat = d_abs + 0.12 * R
                        fx0 = cx + asym * ax_x
                        fy0 = cy + asym * ax_y

                        # Daughter 1 (recedes slowly after settling)
                        if fade_d1 > 0.01:
                            d1_x = fx0 + (d_flat + 12.0 * crawl_e) * ax_x
                            d1_y = fy0 + (d_flat + 12.0 * crawl_e) * ax_y
                            self._stamp_single_morph_cell(
                                opd, absorb, scatter, mitotic_halo,
                                i, 1, d1_x, d1_y, self._daughter_spread_profiles[i][1],
                                r_round=r_abs, morph_t=0.0, mitotic_h=0.0,
                                nuc_vis=1.0, nucl_vis=1.0, nuc_scale=1.0,
                                chrom_vis=0.0, spindle_w=0.0, ret_vis=0.0,
                                opacity=fade_d1,
                                origin_x=origin_x, origin_y=origin_y, scale=scale, H=H, W=W,
                                tile_fine=tile_fine, tile_coarse=tile_coarse,
                            )

                        # Daughter 0 (gently crawls back to (cx, cy) & morphs into mother profile)
                        d0_start_x = fx0 - d_flat * ax_x
                        d0_start_y = fy0 - d_flat * ax_y
                        d0_x = (1.0 - crawl_e) * d0_start_x + crawl_e * cx
                        d0_y = (1.0 - crawl_e) * d0_start_y + crawl_e * cy
                        prof_d0 = _lerp_contour(
                            self._daughter_spread_profiles[i][0],
                            self._cell_spread_profiles[i],
                            crawl_e,
                        )
                        self._stamp_single_morph_cell(
                            opd, absorb, scatter, mitotic_halo,
                            i, 0, d0_x, d0_y, prof_d0,
                            r_round=R, morph_t=0.0, mitotic_h=0.0,
                            nuc_vis=1.0, nucl_vis=1.0, nuc_scale=1.0,
                            chrom_vis=0.0, spindle_w=0.0, ret_vis=0.0,
                            opacity=1.0,
                            origin_x=origin_x, origin_y=origin_y, scale=scale, H=H, W=W,
                            tile_fine=tile_fine, tile_coarse=tile_coarse,
                        )
                    else:
                        self._stamp_single_morph_cell(
                            opd, absorb, scatter, mitotic_halo,
                            i, 0, cx, cy, self._cell_spread_profiles[i],
                            r_round=R, morph_t=0.0, mitotic_h=0.0,
                            nuc_vis=1.0, nucl_vis=1.0, nuc_scale=1.0,
                            chrom_vis=0.0, spindle_w=0.0, ret_vis=0.0,
                            opacity=1.0,
                            origin_x=origin_x, origin_y=origin_y, scale=scale, H=H, W=W,
                            tile_fine=tile_fine, tile_coarse=tile_coarse,
                        )

                elif ph == self.PHASE_ROUNDING:
                    has_halo = True
                    rp = float(np.clip(self._round_prog[i], 0.0, 1.0))
                    re = _smootherstep(rp)
                    # Smooth NEBD (nuclear envelope & 3D nucleoli dissolve over rp in [0, 0.55])
                    nuc_vis = 1.0 - _smootherstep(min(1.0, rp / 0.55))
                    nucl_vis = 1.0 - _smootherstep(min(1.0, rp / 0.45))
                    nuc_scale = 1.0 - 0.18 * re
                    # Smooth chromosome condensation (rp in [0.32, 0.92]) & metaphase spindle (rp in [0.48, 1.0])
                    chrom_vis = 0.95 * _smootherstep(max(0.0, (rp - 0.32) / 0.60))
                    spindle_w = 0.70 * _smootherstep(max(0.0, (rp - 0.48) / 0.52))
                    ret_vis = _smootherstep(min(1.0, rp / 0.55))
                    self._stamp_single_morph_cell(
                        opd, absorb, scatter, mitotic_halo,
                        i, 0, cx, cy, self._cell_spread_profiles[i],
                        r_round=R, morph_t=re, mitotic_h=re,
                        nuc_vis=nuc_vis, nucl_vis=nucl_vis, nuc_scale=nuc_scale,
                        chrom_vis=chrom_vis, spindle_w=spindle_w, ret_vis=ret_vis,
                        opacity=1.0,
                        origin_x=origin_x, origin_y=origin_y, scale=scale, H=H, W=W,
                        tile_fine=tile_fine, tile_coarse=tile_coarse,
                    )

                elif ph in (self.PHASE_INGRESSION, self.PHASE_ABSCISSION):
                    has_halo = True
                    self._stamp_dividing_cell(
                        opd, absorb, scatter, mitotic_halo,
                        i, origin_x, origin_y, scale, H, W,
                        tile_fine, tile_coarse,
                    )

                elif ph == self.PHASE_FLATTENING:
                    fp = float(np.clip(self._flatten_prog[i], 0.0, 1.0))
                    fe = _smootherstep(fp)
                    mit_h = 1.0 - fe
                    if mit_h > 0.01:
                        has_halo = True
                    fx0 = cx + asym * ax_x
                    fy0 = cy + asym * ax_y
                    d_cur = d_abs + 0.12 * R * fe
                    nuc_vis = 0.80 + 0.20 * fe
                    nucl_vis = 0.45 + 0.55 * fe
                    nuc_scale = 0.76 + 0.24 * fe
                    ret_vis = 1.0 - _smootherstep(min(1.0, fp / 0.55))

                    # Mother retraction fibers fade smoothly as daughters spread over them (exact match at fp=0!)
                    if ret_vis > 0.015:
                        self._draw_retraction_fibers_local(
                            opd, absorb, scatter, cx, cy, self._cell_spread_profiles[i],
                            r_abs + 0.55 * d_cur, ret_vis, origin_x, origin_y, scale, H, W,
                        )

                    # Subtle residual midbody remnant fading smoothly over fp in [0, 0.35]
                    mb_rem_w = 0.28 * (1.0 - _smootherstep(min(1.0, fp / 0.35)))
                    if mb_rem_w > 0.01:
                        px_mb = (fx0 - origin_x) * scale
                        py_mb = (fy0 - origin_y) * scale
                        r_mb = max(1.2, 0.064 * R) * scale
                        pad_mb = int(math.ceil(r_mb * 3.0)) + 2
                        bx0 = max(0, int(px_mb) - pad_mb)
                        by0 = max(0, int(py_mb) - pad_mb)
                        bx1 = min(W, int(px_mb) + pad_mb + 1)
                        by1 = min(H, int(py_mb) + pad_mb + 1)
                        if bx1 > bx0 and by1 > by0:
                            yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
                            env = np.exp(-(((xx - np.float32(px_mb)) ** 2 + (yy - np.float32(py_mb)) ** 2) * np.float32(1.0 / (r_mb * r_mb))))
                            opd[by0:by1, bx0:bx1] += np.float32(0.36 * mb_rem_w) * env
                            absorb[by0:by1, bx0:bx1] += np.float32(0.30 * mb_rem_w) * env
                            scatter[by0:by1, bx0:bx1] += np.float32(0.68 * mb_rem_w) * env

                    # Both daughters continuously lower 3D dome & morph outward into spread polygons!
                    for d_idx, sgn in ((0, -1.0), (1, 1.0)):
                        dx_c = fx0 + sgn * d_cur * ax_x
                        dy_c = fy0 + sgn * d_cur * ax_y
                        self._stamp_single_morph_cell(
                            opd, absorb, scatter, mitotic_halo,
                            i, d_idx, dx_c, dy_c, self._daughter_spread_profiles[i][d_idx],
                            r_round=r_abs, morph_t=mit_h, mitotic_h=mit_h,
                            nuc_vis=nuc_vis, nucl_vis=nucl_vis, nuc_scale=nuc_scale,
                            chrom_vis=0.0, spindle_w=0.0, ret_vis=0.0,
                            opacity=1.0,
                            origin_x=origin_x, origin_y=origin_y, scale=scale, H=H, W=W,
                            tile_fine=tile_fine, tile_coarse=tile_coarse,
                        )

        np.clip(opd, 0.0, None, out=opd)
        np.clip(absorb, 0.0, None, out=absorb)
        np.clip(scatter, 0.0, None, out=scatter)
        field = OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=float(scale))
        return field, mitotic_halo, has_halo

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space physical OpticalPathField for unified condenser optics."""
        origin_x, origin_y, scale, H, W = self._fov_transform()
        field, _halo, _has_halo = self._build_full_optical_fields(origin_x, origin_y, scale, H, W)
        return field

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport Myosin-II photon field without sCMOS read noise."""
        origin_x, origin_y, scale, H, W = self._fov_transform()
        raw = self._render_myosin(origin_x, origin_y, scale, H, W).astype(np.float32)
        return np.maximum(raw - np.float32(4.5), np.float32(0.0))

    # ──────────────────────────────────────────────────────────
    # Rendering (Mode 0: 40x Nomarski DIC, Mode 1: Myosin-II-mRFP)
    # ──────────────────────────────────────────────────────────

    def _render_for_mode(self, mode: int) -> np.ndarray:
        origin_x, origin_y, scale, H, W = self._fov_transform()
        if mode == 0:
            return self._render_bf(origin_x, origin_y, scale, H, W)
        return self._render_myosin(origin_x, origin_y, scale, H, W)

    def _render_bf(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> np.ndarray:
        """Photorealistic 40x Nomarski DIC + subtle refractive mitotic dome rim."""
        field, mitotic_halo, has_halo = self._build_full_optical_fields(
            origin_x, origin_y, scale, H, W
        )
        sqrt_s = math.sqrt(max(scale, 0.25))

        # Dual-scale 45 deg Nomarski Wollaston directional shear derivative
        # (upper-left facing slopes -> crisp bright highlight; lower-right -> deep shadow)
        opd = field.opd
        opd_fine = cv2.GaussianBlur(opd, (0, 0), max(0.30, 0.32 * sqrt_s))
        opd_broad = fast_blur(opd, max(1.15, 1.55 * sqrt_s))
        abs_s = cv2.GaussianBlur(field.absorb, (0, 0), max(0.45, 0.42 * sqrt_s))

        cs = np.float32(0.70710678)
        sn = np.float32(0.70710678)
        gx_f = cv2.Sobel(opd_fine, cv2.CV_32F, 1, 0, ksize=3)
        gy_f = cv2.Sobel(opd_fine, cv2.CV_32F, 0, 1, ksize=3)
        gx_b = cv2.Sobel(opd_broad, cv2.CV_32F, 1, 0, ksize=3)
        gy_b = cv2.Sobel(opd_broad, cv2.CV_32F, 0, 1, ksize=3)

        gain_f = np.float32(0.125 * 5.8 * sqrt_s)
        gain_b = np.float32(0.125 * 4.2 * sqrt_s)
        shear = (gx_f * cs + gy_f * sn) * gain_f + (gx_b * cs + gy_b * sn) * gain_b

        yy = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
        img = np.full((H, W), self._DIC_BG, dtype=np.float32)
        img += np.float32(self._bg_grad_x) * xx + np.float32(self._bg_grad_y) * yy
        img += np.tanh(shear) * np.float32(96.0) - abs_s * np.float32(26.0)

        # Subtle tight pearlescent refractive rim ONLY on raised 3D mitotic domes
        if has_halo:
            halo_diff = fast_blur(mitotic_halo, max(1.1, 1.65 * scale)) - mitotic_halo
            img += np.float32(56.0) * np.maximum(np.float32(0.0), halo_diff)

        img *= vignette_map((H, W), 0.035, center=self._vig_center, clip=(0.86, 1.03))
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def _stamp_single_myosin(
        self,
        sig: np.ndarray,
        i: int,
        lobe_idx: int,
        cx_w: float,
        cy_w: float,
        contour: dict,
        r_round: float,
        morph_t: float,
        cort_amp: float,
        cyto_amp: float,
        eq_ring_amp: float,
        origin_x: float,
        origin_y: float,
        scale: float,
        H: int,
        W: int,
        tile_fine: np.ndarray,
        tile_coarse: np.ndarray,
    ) -> None:
        """Render cortical & nascent equatorial Myosin-II-mRFP on a single morphing cell."""
        if cort_amp <= 0.1 and cyto_amp <= 0.1 and eq_ring_amp <= 0.1:
            return
        f32 = np.float32
        R = float(self._R_equator[i])
        max_rad = max(float(contour["max_r"]) * (1.0 - morph_t) + r_round * morph_t, r_round) + 5.0
        px_c = (cx_w - origin_x) * scale
        py_c = (cy_w - origin_y) * scale
        x0 = max(0, int(math.floor(px_c - max_rad * scale - 2.0)))
        y0 = max(0, int(math.floor(py_c - max_rad * scale - 2.0)))
        x1 = min(W, int(math.ceil(px_c + max_rad * scale + 2.0)))
        y1 = min(H, int(math.ceil(py_c + max_rad * scale + 2.0)))
        if x1 <= x0 + 1 or y1 <= y0 + 1:
            return

        inv_s = f32(1.0 / scale)
        wx = (np.arange(x0, x1, dtype=f32) + f32(0.5)) * inv_s + f32(origin_x - cx_w)
        wy = (np.arange(y0, y1, dtype=f32) + f32(0.5)) * inv_s + f32(origin_y - cy_w)

        ax_xf, ax_yf = f32(self._ax_x[i]), f32(self._ax_y[i])
        eq_xf, eq_yf = f32(-self._ax_y[i]), f32(self._ax_x[i])
        s_rel = wx[None, :] * ax_xf + wy[:, None] * ax_yf
        t = wx[None, :] * eq_xf + wy[:, None] * eq_yf

        r_dist = np.sqrt(wx[None, :] ** 2 + wy[:, None] ** 2 + f32(1e-6))
        inv_r = f32(1.0) / r_dist
        uw = wx[None, :] * inv_r
        vw = wy[:, None] * inv_r

        r_spread = _eval_polar_contour(uw, vw, contour) if morph_t < 0.9999 else f32(r_round)
        if morph_t > 0.0001:
            u_ax = s_rel * inv_r
            v_ax = t * inv_r
            r_mit = f32(r_round) + self._eval_wobble(i, lobe_idx, u_ax, v_ax, s_rel, r_round, R)
        else:
            r_mit = f32(r_round)

        mt = f32(morph_t)
        r_eff = (f32(1.0) - mt) * r_spread + mt * r_mit
        sdf_e = r_dist - r_eff

        mask = np.clip(f32(0.5) - sdf_e * f32(scale), f32(0.0), f32(1.0))
        u_depth = np.clip(-sdf_e / np.maximum(r_eff, f32(2.0)), f32(0.0), f32(1.0))
        T = np.sqrt(np.maximum(f32(0.0), u_depth * (f32(2.0) - u_depth))) * mask

        n_t = tile_fine.shape[0]
        px_m = int(round((float(self._mother_cx[i]) - origin_x) * scale))
        py_m = int(round((float(self._mother_cy[i]) - origin_y) * scale))
        ox_t = int(self._tex_off[i, 0] * n_t)
        oy_t = int(self._tex_off[i, 1] * n_t)
        ix = (np.arange(x0, x1) - px_m + ox_t) % n_t
        iy = (np.arange(y0, y1) - py_m + oy_t) % n_t
        tex_f = tile_fine[iy[:, None], ix[None, :]]
        tex_c = tile_coarse[iy[:, None], ix[None, :]]

        inv_wc = f32(1.0 / max(0.95, 0.048 * R))
        c_arg = (sdf_e + f32(0.42)) * inv_wc
        c_u = np.maximum(f32(0.0), f32(1.0) - f32(0.36) * (c_arg * c_arg))
        cort = c_u * c_u
        cort_tex = np.clip(f32(0.74) + f32(0.34) * tex_f + f32(0.20) * tex_c, f32(0.32), f32(1.75))
        cyto_puncta = np.clip(tex_f - f32(0.35), f32(0.0), f32(2.4))
        cyto_tex = np.clip(f32(0.75) + f32(0.28) * tex_c + f32(0.55) * cyto_puncta, f32(0.35), f32(2.15))

        cell_sig = f32(cort_amp) * cort * cort_tex + f32(cyto_amp) * T * cyto_tex

        if eq_ring_amp > 0.1:
            rr_eq = R * self._ring_initial_frac
            inv_rr = f32(1.0 / max(rr_eq, 0.5))
            u_c = np.clip(t * inv_rr, f32(-0.995), f32(0.995))
            u_c2 = u_c * u_c
            tilt_amp = f32(float(self._ring_tilt[i]) * rr_eq)
            arc_s = tilt_amp * np.sqrt(np.maximum(f32(0.0), f32(1.0) - u_c2))
            inv_sig2 = f32(1.0 / (max(1.25, 0.078 * R) ** 2))
            ds_f = s_rel - arc_s
            ds_b = s_rel + arc_s
            ring_s = f32(0.66) * np.exp(-(ds_f * ds_f) * inv_sig2) + f32(0.40) * np.exp(-(ds_b * ds_b) * inv_sig2)
            inv_tw = f32(1.0 / max(1.3, 1.1 / scale))
            tip_u = np.clip(f32(0.5) - (np.abs(t) - f32(rr_eq)) * inv_tw, f32(0.0), f32(1.0))
            tip_mask = tip_u * tip_u * (f32(3.0) - f32(2.0) * tip_u)
            limb = f32(0.84) + f32(0.42) * (u_c2 * u_c2)
            bead = np.clip(
                f32(0.86)
                + f32(0.16) * np.sin(t * self._bead_f1[i] + self._bead_p1[i])
                + f32(0.11) * np.cos(t * self._bead_f2[i] + self._bead_p2[i])
                + f32(0.18) * tex_f,
                f32(0.55), f32(1.48),
            )
            cell_sig = cell_sig + f32(eq_ring_amp) * ring_s * tip_mask * limb * bead

        sig[y0:y1, x0:x1] += cell_sig

    def _render_myosin(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> np.ndarray:
        """Myosin-II-mRFP fluorescence: C2-continuous cortical rim + blazing contractile ring."""
        f32 = np.float32
        sig = np.zeros((H, W), dtype=f32)
        tile_fine, tile_coarse = _get_texture_tiles(scale)

        for i in range(self.n_cells):
            ph = int(self._phase[i])
            if ph == self.PHASE_INTERPHASE:
                continue

            expr = float(self._myosin_expr[i])
            R = float(self._R_equator[i])
            cx = float(self._mother_cx[i])
            cy = float(self._mother_cy[i])
            ax_x = float(self._ax_x[i])
            ax_y = float(self._ax_y[i])
            asym = float(self._asymmetry[i])
            _, _, _, d_abs = self._ingression_endpoints(R)
            r_abs = R * 0.77

            if ph == self.PHASE_ROUNDING:
                rp = float(np.clip(self._round_prog[i], 0.0, 1.0))
                re = _smootherstep(rp)
                # Smoothly ramp nascent equatorial myosin ring to exact INGRESSION(p=0) amp!
                f0 = self._ring_initial_frac
                env0 = float(np.clip((1.0 - f0) / max(1.0 - self._myosin_peak_frac, 1e-6), 0.0, 1.0))
                ring_amp_0 = (88.0 + 185.0 * env0) * expr
                eq_w = _smootherstep(max(0.0, (rp - 0.65) / 0.35))
                self._stamp_single_myosin(
                    sig, i, 0, cx, cy, self._cell_spread_profiles[i],
                    r_round=R, morph_t=re,
                    cort_amp=48.0 * expr * re,
                    cyto_amp=14.0 * expr * re,
                    eq_ring_amp=ring_amp_0 * eq_w,
                    origin_x=origin_x, origin_y=origin_y, scale=scale, H=H, W=W,
                    tile_fine=tile_fine, tile_coarse=tile_coarse,
                )

            elif ph == self.PHASE_FLATTENING:
                fp = float(np.clip(self._flatten_prog[i], 0.0, 1.0))
                fe = _smootherstep(fp)
                mit_h = 1.0 - fe
                fade = (1.0 - fe) ** 1.5
                if fade <= 0.005:
                    continue
                fx0 = cx + asym * ax_x
                fy0 = cy + asym * ax_y
                d_cur = d_abs + 0.12 * R * fe
                for d_idx, sgn in ((0, -1.0), (1, 1.0)):
                    self._stamp_single_myosin(
                        sig, i, d_idx,
                        fx0 + sgn * d_cur * ax_x, fy0 + sgn * d_cur * ax_y,
                        self._daughter_spread_profiles[i][d_idx],
                        r_round=r_abs, morph_t=mit_h,
                        cort_amp=30.0 * expr * fade,
                        cyto_amp=8.5 * expr * fade,
                        eq_ring_amp=0.0,
                        origin_x=origin_x, origin_y=origin_y, scale=scale, H=H, W=W,
                        tile_fine=tile_fine, tile_coarse=tile_coarse,
                    )

            else:  # PHASE_INGRESSION or PHASE_ABSCISSION
                res = self._dividing_cell_sdf(i, origin_x, origin_y, scale, H, W, need_blebs=False)
                if res is None:
                    continue
                (
                    x0, y0, x1, y1,
                    _fx, _fy, s_rel, t, t2, sdf_e, mask, T,
                    R, rr, r_L, d, f, p, age_norm,
                ) = res

                n_t = tile_fine.shape[0]
                px_m = int(round((cx - origin_x) * scale))
                py_m = int(round((cy - origin_y) * scale))
                ox_t = int(self._tex_off[i, 0] * n_t)
                oy_t = int(self._tex_off[i, 1] * n_t)
                ix = (np.arange(x0, x1) - px_m + ox_t) % n_t
                iy = (np.arange(y0, y1) - py_m + oy_t) % n_t
                tex_f = tile_fine[iy[:, None], ix[None, :]]
                tex_c = tile_coarse[iy[:, None], ix[None, :]]

                inv_wc = f32(1.0 / max(0.95, 0.048 * R))
                c_arg = (sdf_e + f32(0.42)) * inv_wc
                c_u = np.maximum(f32(0.0), f32(1.0) - f32(0.36) * (c_arg * c_arg))
                cort = c_u * c_u
                cort_tex = np.clip(f32(0.74) + f32(0.34) * tex_f + f32(0.20) * tex_c, f32(0.32), f32(1.75))
                cyto_puncta = np.clip(tex_f - f32(0.35), f32(0.0), f32(2.4))
                cyto_tex = np.clip(f32(0.75) + f32(0.28) * tex_c + f32(0.55) * cyto_puncta, f32(0.35), f32(2.15))

                if ph == self.PHASE_INGRESSION:
                    sh_on = _smootherstep(min(1.0, p / 0.20)) * (1.0 - _smootherstep(max(0.0, (p - 0.80) / 0.20)))
                    inv_sh2 = f32(0.38 / ((0.38 * R) ** 2))
                    sh_u = np.maximum(f32(0.0), f32(1.0) - s_rel * s_rel * inv_sh2)
                    shoulder = f32(1.0) + f32(0.62 * sh_on) * (sh_u * sh_u)
                    cell_sig = (
                        f32(48.0 * expr) * cort * shoulder * cort_tex
                        + f32(14.0 * expr) * T * cyto_tex
                    )

                    peak_frac = self._myosin_peak_frac
                    if f >= 1.0:
                        envelope = 0.0
                    elif f > peak_frac:
                        envelope = (1.0 - f) / max(1.0 - peak_frac, 1e-6)
                    else:
                        envelope = f / max(peak_frac, 1e-6)
                    envelope = float(np.clip(envelope, 0.0, 1.0))
                    ring_amp = f32((88.0 + 185.0 * envelope) * expr)

                    rr_eff = max(rr, 0.8)
                    inv_rr = f32(1.0 / rr_eff)
                    u_c = np.clip(t * inv_rr, f32(-0.995), f32(0.995))
                    u_c2 = u_c * u_c
                    tilt_amp = f32(float(self._ring_tilt[i]) * rr_eff)
                    arc_s = tilt_amp * np.sqrt(np.maximum(f32(0.0), f32(1.0) - u_c2))
                    inv_sig2 = f32(1.0 / (max(1.25, 0.078 * R) ** 2))
                    ds_f = s_rel - arc_s
                    ds_b = s_rel + arc_s
                    ring_s = f32(0.66) * np.exp(-(ds_f * ds_f) * inv_sig2) + f32(0.40) * np.exp(-(ds_b * ds_b) * inv_sig2)
                    inv_tw = f32(1.0 / max(1.3, 1.1 / scale))
                    tip_u = np.clip(f32(0.5) - (np.abs(t) - f32(rr_eff)) * inv_tw, f32(0.0), f32(1.0))
                    tip_mask = tip_u * tip_u * (f32(3.0) - f32(2.0) * tip_u)
                    limb = f32(0.84) + f32(0.42) * (u_c2 * u_c2)
                    bead = np.clip(
                        f32(0.86)
                        + f32(0.16) * np.sin(t * self._bead_f1[i] + self._bead_p1[i])
                        + f32(0.11) * np.cos(t * self._bead_f2[i] + self._bead_p2[i])
                        + f32(0.18) * tex_f,
                        f32(0.55), f32(1.48),
                    )
                    cell_sig = cell_sig + ring_amp * ring_s * tip_mask * limb * bead

                else:  # PHASE_ABSCISSION (smooth handoff from INGRESSION p=1 -> FLATTENING fe=0)
                    s_a = _smootherstep(age_norm)
                    cort_a = (48.0 - 18.0 * s_a) * expr
                    cyto_a = (14.0 - 5.5 * s_a) * expr
                    cell_sig = f32(cort_a) * cort * cort_tex + f32(cyto_a) * T * cyto_tex

                    # Smoothly decay final ingression ring into glowing midbody spot -> 0
                    ring_decay = 1.0 - _smootherstep(min(1.0, age_norm / 0.45))
                    if ring_decay > 0.01:
                        rr_s = max(self._scission_frac * R, 0.8)
                        env_s = float(np.clip(self._scission_frac / max(self._myosin_peak_frac, 1e-6), 0.0, 1.0))
                        ring_amp_s = f32((88.0 + 185.0 * env_s) * expr * ring_decay)
                        inv_rr = f32(1.0 / rr_s)
                        u_c = np.clip(t * inv_rr, f32(-0.995), f32(0.995))
                        u_c2 = u_c * u_c
                        tilt_amp = f32(float(self._ring_tilt[i]) * rr_s)
                        arc_s = tilt_amp * np.sqrt(np.maximum(f32(0.0), f32(1.0) - u_c2))
                        inv_sig2 = f32(1.0 / (max(1.25, 0.078 * R) ** 2))
                        ring_s = (
                            f32(0.66) * np.exp(-((s_rel - arc_s) ** 2) * inv_sig2)
                            + f32(0.40) * np.exp(-((s_rel + arc_s) ** 2) * inv_sig2)
                        )
                        inv_tw = f32(1.0 / max(1.3, 1.1 / scale))
                        tip_u = np.clip(f32(0.5) - (np.abs(t) - f32(rr_s)) * inv_tw, f32(0.0), f32(1.0))
                        tip_mask = tip_u * tip_u * (f32(3.0) - f32(2.0) * tip_u)
                        cell_sig = cell_sig + ring_amp_s * ring_s * tip_mask

                    mb_fade = _smootherstep(min(1.0, age_norm / 0.25)) * (1.0 - _smootherstep(max(0.0, (age_norm - 0.30) / 0.70)))
                    if mb_fade > 0.01:
                        inv_mb2 = f32(1.0 / (max(1.3, 0.068 * R) ** 2))
                        mb_glow = np.exp(-(s_rel * s_rel + t2) * inv_mb2)
                        cell_sig = cell_sig + f32(72.0 * expr * mb_fade) * mb_glow

                sig[y0:y1, x0:x1] += cell_sig

        sig += f32(0.22) * fast_blur(sig, 4.4 * scale) + f32(0.08) * fast_blur(sig, 10.5 * scale)
        sig *= vignette_map((H, W), 0.04, center=self._vig_center, clip=(0.82, 1.03))
        sig += f32(4.5)
        over = np.maximum(sig - f32(238.0), f32(0.0))
        sig = np.minimum(sig, f32(238.0)) + f32(16.0) * (f32(1.0) - np.exp(-over / f32(24.0)))
        return np.clip(sig, 0.0, 255.0).astype(np.uint8)

    # ──────────────────────────────────────────────────────────
    # Ground-truth API
    # ──────────────────────────────────────────────────────────

    def get_ring_state(self) -> dict:
        """Per-cell mitotic & contractile-ring state for cytokinesis scenarios."""
        n_inter = int(np.sum(self._phase == self.PHASE_INTERPHASE))
        n_round = int(np.sum(self._phase == self.PHASE_ROUNDING))
        n_ing = int(np.sum(self._phase == self.PHASE_INGRESSION))
        n_abs = int(np.sum(self._phase == self.PHASE_ABSCISSION))
        n_flat = int(np.sum(self._phase == self.PHASE_FLATTENING))
        return {
            "mother_positions": np.stack(
                [self._mother_cx, self._mother_cy], axis=-1
            ).tolist(),
            "R_equator_px": self._R_equator.tolist(),
            "ring_radius_px": self._ring_radius.tolist(),
            "ring_fraction": (
                self._ring_radius / np.maximum(self._R_equator, 1e-6)
            ).tolist(),
            "division_axis_rad": self._division_axis.tolist(),
            "asymmetry_px": self._asymmetry.tolist(),
            "baseline_rate_px_per_step": self._baseline_rate.tolist(),
            "effective_rate_px_per_step": self._effective_rate.tolist(),
            "drug_label": self._drug_label,
            "drug_scale": float(self._drug_scale),
            "temperature_c": float(self._get_temperature()),
            "temperature_factor": float(self._temperature_factor()),
            "has_completed": self._has_completed.tolist(),
            "phase_ids": self._phase.tolist(),
            "phases": [self._PHASE_NAMES[int(p)] for p in self._phase],
            "n_cells": int(self.n_cells),
            "n_completed": int(self._has_completed.sum()),
            "n_interphase": n_inter,
            "n_rounding": n_round,
            "n_ingressing": n_ing,
            "n_abscission": n_abs,
            "n_flattening": n_flat,
            "n_active_mitotic": n_round + n_ing + n_abs,
            "total_mitoses_started": int(self._total_mitoses_started),
            "total_scissions": int(self._total_scissions),
            "total_flattenings": int(self._total_flattenings),
            "t_sim": float(self._time),
        }
