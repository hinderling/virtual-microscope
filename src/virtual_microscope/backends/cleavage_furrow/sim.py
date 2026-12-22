"""CleavageFurrowSim — cytokinesis inside a living, mechanically coupled monolayer.

A confluent epithelial monolayer (NRK / HeLa-like) imaged in Nomarski DIC and
Myosin-II-mRFP fluorescence.  All cells — dividing or not — belong to one
:class:`~.tissue.Tissue`: they share borders, push and pull on each other, and
are drawn by the same renderer, so a cell cannot be recognised as a future
divider before it actually rounds up.

``n_cells`` (default 12) *cycling slots* run asynchronously through:

  0. INTERPHASE:   flat polygonal cell; perinuclear dome, thin lamella, oval
                   nucleus with nucleoli, vesicles and mitochondria.
  1. ROUNDING:     footprint shrinks and height rises (~20 steps); neighbours
                   creep into the freed area while retraction fibres stay
                   anchored where the old edge was.  The envelope breaks down
                   (NEBD) and chromosomes congress to the metaphase plate.
  2. INGRESSION:   anaphase A/B, elongation, and actomyosin ring constriction
                   (~0.30 px/step at 20 deg C, modelling ~2-4 um/min per Mabuchi
                   1994 / Carvalho 2009); ring myosin peaks mid-ingression
                   (Schroeder 1968).
  3. ABSCISSION:   furrow thins to a bridge with a Flemming midbody and severs;
                   daughter nuclei reform.
  4. FLATTENING:   both daughters respread (~24 steps) as independent cells and
                   shove the neighbours that had moved in back out again.

Daughters start at half the area and grow over the following interphase.  The
slot then moves on to another mature cell, so any cell of the layer may divide
next.  Every division adds a cell; crowding-induced extrusion of the most
compressed quiescent cell (Eisenhoffer et al. 2012) keeps the number constant.

The spindle axis follows the long axis of the interphase cell (Hertwig's rule)
with some scatter.

Channels:
  - mode 0 (brightfield):    Nomarski DIC
  - mode 1 (myosin-mRFP):    cortical / junctional myosin-II + contractile ring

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

from virtual_microscope.backends.cleavage_furrow import tissue as ts
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur, vignette_map
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

# Mature flat radius / mitotic sphere radius
_FLAT_OVER_ROUND = 1.45

# Optical path of inclusions (cell body constants live in ``tissue``)
_OPD_GRANULE = 0.24
_OPD_NUCLEOLUS = 0.36
_OPD_CHROMOSOME = 0.62

# Nomarski contrast: shear distance x phase slope, per unit OPD gradient
_DIC_SHEAR = 8.5
# ── Module-level periodic Fourier texture cache ──────────────────────────────

_TEX_WORLD_PX = 128.0        # periodic tile side in world pixels
_TEX_BASE_RES = 3.0          # base generation resolution (px per world px)
_BASE_TILES: tuple[np.ndarray, np.ndarray] | None = None


def _get_base_tiles() -> tuple[np.ndarray, np.ndarray]:
    """Return cached (fine, coarse) periodic zero-mean unit-std float32 noise tiles."""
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
    return _BASE_TILES


_WARP_TILE: np.ndarray | None = None


def _get_warp_tiles() -> np.ndarray:
    """Four periodic 256-px displacement maps (world px) for organic cell borders."""
    global _WARP_TILE
    if _WARP_TILE is None:
        rng = np.random.default_rng(20260603)
        k = np.fft.fftfreq(256)
        k2 = k[:, None] ** 2 + k[None, :] ** 2

        def _noise(sig: float) -> np.ndarray:
            f = np.fft.fft2(rng.standard_normal((256, 256))) * np.exp(-2.0 * (np.pi * sig) ** 2 * k2)
            t = np.real(np.fft.ifft2(f))
            return (t - t.mean()) / t.std()

        _WARP_TILE = np.stack([2.6 * _noise(9.0) + 0.65 * _noise(3.2) for _ in range(4)]).astype(np.float32)
    return _WARP_TILE


def _clip01(x: float) -> float:
    """Scalar clip to [0, 1]; np.clip is ~20x slower on single numbers."""
    return min(1.0, max(0.0, float(x)))


def _smootherstep(x: float) -> float:
    """C2-continuous quintic easing in [0, 1] (zero 1st & 2nd derivatives at endpoints)."""
    u = _clip01(x)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)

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

        # Thin strands between separating sisters: (angle on either cell, snapping time, sag)
        self._tethers = np.random.default_rng(int(seed) * 3001 + 5).uniform(
            (-0.6, -0.6, 0.20, -0.25), (0.6, 0.6, 0.85, 0.25), (n_cells, 4, 4))
        self._cytosol = ts.CytosolNoise(_get_base_tiles(), _TEX_WORLD_PX, seed)
        self._ring_tilt = vis_rng.uniform(0.06, 0.14, n_cells).astype(np.float32)
        self._bead_f1 = vis_rng.uniform(0.60, 1.00, n_cells).astype(np.float32)
        self._bead_p1 = vis_rng.uniform(0.0, 2.0 * np.pi, n_cells).astype(np.float32)
        self._bead_f2 = vis_rng.uniform(1.25, 1.85, n_cells).astype(np.float32)
        self._bead_p2 = vis_rng.uniform(0.0, 2.0 * np.pi, n_cells).astype(np.float32)

        # Polar membrane blebs during late anaphase / early abscission
        n_blebs = 6
        self._bleb_lobe = vis_rng.choice([-1.0, 1.0], size=(n_cells, n_blebs)).astype(np.float32)
        self._bleb_ang = vis_rng.uniform(-1.25, 1.25, size=(n_cells, n_blebs)).astype(np.float32)
        self._bleb_rad = vis_rng.uniform(0.09, 0.17, size=(n_cells, n_blebs)).astype(np.float32)
        self._bleb_phase = vis_rng.uniform(0.0, 2.0 * np.pi, size=(n_cells, n_blebs)).astype(np.float32)
        self._bleb_freq = vis_rng.uniform(0.11, 0.24, size=(n_cells, n_blebs)).astype(np.float32)

        # Chromosome arms: 2 sister sets x 11 arms spread along the metaphase plate
        n_arms = 11
        shape = (n_cells, 2, n_arms)
        self._chrom_t = (np.linspace(-0.92, 0.92, n_arms) + vis_rng.uniform(-0.08, 0.08, shape)).astype(np.float32)
        self._chrom_s = vis_rng.uniform(-1.0, 1.0, shape).astype(np.float32)
        self._chrom_scatter = vis_rng.normal(0.0, 0.34, (*shape, 2)).astype(np.float32)
        self._chrom_ang = vis_rng.uniform(-0.55, 0.55, shape).astype(np.float32)
        self._chrom_len = vis_rng.uniform(0.070, 0.115, shape).astype(np.float32)
        self._chrom_wid = vis_rng.uniform(0.046, 0.068, shape).astype(np.float32)
        self._chrom_amp = vis_rng.uniform(0.80, 1.05, shape).astype(np.float32)

        # ── The monolayer all cells live in ──
        self._tissue = ts.Tissue(
            world_size,
            np.column_stack([self._mother_cx, self._mother_cy]),
            self._R_equator * _FLAT_OVER_ROUND,
            seed,
        )
        self._slot_cell = np.arange(n_cells, dtype=np.int64)
        self._slot_daughters = np.full((n_cells, 2), -1, dtype=np.int64)
        for i in np.flatnonzero(np.isin(self._phase, (self.PHASE_INGRESSION, self.PHASE_ABSCISSION))):
            self._begin_division(int(i))
        self._sync_tissue()
        self._tissue.relax(260, 0.14)
        self._pull_positions()

        # Retraction-fibre anchors: fixed points on the glass, (x, y, curvature, brightness)
        n_fib = 15
        self._fibres = np.zeros((n_cells, n_fib, 4))
        for i in range(n_cells):
            self._anchor_fibres(i, vis_rng)
        self._fibre_rng = vis_rng

        # Sparse tiny coverslip debris specks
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
        self._view_cache: tuple | None = None
        self._geom_cache: tuple | None = None

        # Modular rig optics declarations (Nomarski DIC default + Myosin-II mScarlet3)
        self._default_transmitted_modality = "dic"
        self._transmitted_bg_level = float(self._DIC_BG)
        self._sample_fluorophores = [
            SampleFluorophore("myosin", 1, "mScarlet3", relative_brightness=1.15),
        ]

        # ── Optical pipelines (crisp DIC PSF + low-noise sCMOS) ──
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

        # Load / compile the raster kernels now rather than on the first snap
        self._render_bf(0.0, 0.0, 0.25, 16, 16)
        self._render_myosin(0.0, 0.0, 0.25, 16, 16)
        self._view_cache = self._geom_cache = None

    # ──────────────────────────────────────────────────────────
    # Coupling between cell-cycle slots and the tissue
    # ──────────────────────────────────────────────────────────

    def _begin_division(self, i: int) -> None:
        """Turn the slot's cell into a two-lobed body and prepare both daughters."""
        t = self._tissue
        m = int(self._slot_cell[i])
        t.state[m] = ts.DIVIDING
        for k in range(2):
            d = t.allocate()
            t.r_flat[d] = np.clip(t.r_flat[m] * t.rng.uniform(0.92, 1.08), 29.0, 41.0)
            t.myosin[d] = t.myosin[m]
            self._slot_daughters[i, k] = d

    def _split_daughters(self, i: int) -> None:
        """Release both daughters as independent cells at the lobe positions."""
        t = self._tissue
        m = int(self._slot_cell[i])
        _, _, _, d_abs = self._ingression_endpoints(float(self._R_equator[i]))
        for k, sgn in enumerate((-1.0, 1.0)):
            d = int(self._slot_daughters[i, k])
            off = float(self._asymmetry[i]) + sgn * d_abs
            t.x[d] = t.x[m] + off * float(self._ax_x[i])
            t.y[d] = t.y[m] + off * float(self._ax_y[i])
            t.state[d] = ts.CELL
        t.separate(int(self._slot_daughters[i, 0]), int(self._slot_daughters[i, 1]))
        t.state[m] = ts.FREE

    def _choose_next_cell(self, i: int) -> None:
        """Hand the slot to a random mature cell away from the other cycling cells."""
        t = self._tissue
        others = np.delete(self._slot_cell, i)
        margin = 42.0
        ok = (
            (t.state == ts.CELL) & (t.extrude == 0.0) & (t.mh == 0.0) & (t.age >= ts.GROWTH_DUR)
            & (t.x > margin) & (t.x < self.width - margin)
            & (t.y > margin) & (t.y < self.height - margin)
        )
        ok[self._slot_daughters[self._slot_daughters >= 0]] = False
        ok[others] = False
        cand = np.flatnonzero(ok)
        if len(cand) == 0:
            cand = self._slot_daughters[i, :1]
        elif self.n_cells > 1:
            ox, oy = np.delete(self._mother_cx, i), np.delete(self._mother_cy, i)
            gap = np.min(np.hypot(t.x[cand, None] - ox, t.y[cand, None] - oy), axis=1)
            roomy = cand[gap > 95.0]
            cand = roomy if len(roomy) else cand[[int(np.argmax(gap))]]
        c = int(t.rng.choice(cand))
        self._slot_cell[i] = c
        self._slot_daughters[i] = -1
        self._R_equator[i] = float(t.r_flat[c]) / _FLAT_OVER_ROUND

    def _long_axis(self, i: int) -> tuple[float, np.ndarray]:
        """Orientation of the slot cell's long axis and its outline radii."""
        t = self._tissue
        c = int(self._slot_cell[i])
        v = t.view(float(t.x[c]), float(t.y[c]), 0.0, 0.0, 0.0)
        ext = v["ext"][int(np.flatnonzero(v["ids"] == c)[0])]
        th = 2.0 * np.pi * np.arange(ts.N_DIR) / ts.N_DIR
        ang = 0.5 * math.atan2(float(np.sum(ext ** 4 * np.sin(2 * th))), float(np.sum(ext ** 4 * np.cos(2 * th))))
        return ang, ext

    def _anchor_fibres(self, i: int, rng: np.random.Generator, ext: np.ndarray | None = None) -> None:
        """Pin retraction-fibre tips where the spread cell's edge currently is."""
        n = self._fibres.shape[1]
        th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False) + rng.uniform(-0.22, 0.22, n)
        if ext is None:
            r = np.full(n, float(self._R_equator[i]) * _FLAT_OVER_ROUND)
        else:
            r = np.interp(th % (2.0 * np.pi), 2.0 * np.pi * np.arange(ts.N_DIR + 1) / ts.N_DIR, np.append(ext, ext[0]))
        r = r * rng.uniform(0.80, 1.02, n)
        self._fibres[i, :, 0] = self._mother_cx[i] + r * np.cos(th)
        self._fibres[i, :, 1] = self._mother_cy[i] + r * np.sin(th)
        self._fibres[i, :, 2] = rng.uniform(-0.16, 0.16, n)
        self._fibres[i, :, 3] = rng.uniform(0.45, 1.0, n)

    def _lobe_geometry(self, i: int) -> tuple[float, float, float]:
        """Return (half distance d, lobe radius r_L, axial shift) of a dividing cell."""
        R = float(self._R_equator[i])
        r_L_end, d_end, _, _ = self._ingression_endpoints(R)
        if self._phase[i] == self.PHASE_INGRESSION:
            _, p = self._ingression_progress(i)
            rr = float(self._ring_radius[i])
            r_L = R * (0.74 + 0.26 * ((1.0 - p) ** 1.65))
            d_min = math.sqrt(max(0.0, r_L * r_L - rr * rr))
            d_pad = R * (0.045 + 0.055 * math.sin(math.pi * p) + 0.025 * p)
            d = _smootherstep(p / 0.16) * (d_min + d_pad)
            return d, r_L, float(self._asymmetry[i]) * _smootherstep(p / 0.25)
        s_a = _smootherstep(float(self._scission_age[i]) / self._ABSCISSION_DUR)
        return d_end + 0.15 * R * s_a, R * (0.74 + 0.03 * s_a), float(self._asymmetry[i])

    def _sync_tissue(self) -> None:
        """Push cell-cycle state (height, footprint, nuclear state) into the tissue."""
        t = self._tissue
        for i in range(self.n_cells):
            ph = int(self._phase[i])
            c = int(self._slot_cell[i])
            R = float(self._R_equator[i])
            if ph == self.PHASE_INTERPHASE:
                t.mh[c] = 0.0
            elif ph == self.PHASE_ROUNDING:
                rp = _clip01(self._round_prog[i])
                re = _smootherstep(rp)
                t.mh[c] = re
                t.r_mit[c] = R
                t.nuc_vis[c] = 1.0 - _smootherstep(rp / 0.60)
                t.nucl_vis[c] = 1.0 - _smootherstep(rp / 0.45)
                t.nuc_scale[c] = 1.0 - 0.12 * re
            elif ph in (self.PHASE_INGRESSION, self.PHASE_ABSCISSION):
                d, r_L, shift = self._lobe_geometry(i)
                t.lobes[c] = float(self._ax_x[i]), float(self._ax_y[i]), d, r_L, shift
                t.lobe_kids[c] = self._slot_daughters[i]
                t.lobe_mix[c] = (
                    _smootherstep(self._ingression_progress(i)[1] / 0.5) if ph == self.PHASE_INGRESSION else 1.0)
            elif ph == self.PHASE_FLATTENING:
                fe = _smootherstep(float(self._flatten_prog[i]))
                for d in self._slot_daughters[i]:
                    t.mh[d] = 1.0 - fe
                    t.r_mit[d] = 0.77 * R
                    t.nuc_vis[d] = 0.80 + 0.20 * fe
                    t.nucl_vis[d] = 0.45 + 0.55 * fe
                    t.nuc_scale[d] = 0.76 + 0.24 * fe

    def _pull_positions(self) -> None:
        """Slot positions follow the cells (midpoint of the daughters while they respread)."""
        t = self._tissue
        respreading = self._phase == self.PHASE_FLATTENING
        a = np.where(respreading, self._slot_daughters[:, 0], self._slot_cell)
        b = np.where(respreading, self._slot_daughters[:, 1], self._slot_cell)
        self._mother_cx[:] = 0.5 * (t.x[a] + t.x[b])
        self._mother_cy[:] = 0.5 * (t.y[a] + t.y[b])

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

        tissue = self._tissue
        for i in range(self.n_cells):
            ph = int(self._phase[i])
            if ph == self.PHASE_INTERPHASE:
                self._interphase_timer[i] -= dt_t * entry_mult
                # G1 size control: a daughter must have grown back before dividing again
                if self._interphase_timer[i] <= 0.0 and tissue.age[self._slot_cell[i]] >= ts.GROWTH_DUR:
                    self._phase[i] = self.PHASE_ROUNDING
                    self._round_prog[i] = 0.0
                    self._has_completed[i] = False
                    self._scission_age[i] = 0.0
                    self._flatten_prog[i] = 0.0
                    # Hertwig's rule: divide along the interphase long axis, with scatter
                    long_axis, ext = self._long_axis(i)
                    self._division_axis[i] = float((long_axis + self.rng.normal(0.0, 0.35)) % np.pi)
                    self._ax_x[i] = np.float32(np.cos(self._division_axis[i]))
                    self._ax_y[i] = np.float32(np.sin(self._division_axis[i]))
                    self._anchor_fibres(i, self._fibre_rng, ext)
                    self._ring_radius[i] = self._R_equator[i] * self._ring_initial_frac
                    self._total_mitoses_started += 1

            elif ph == self.PHASE_ROUNDING:
                self._round_prog[i] += dt_t / self._ROUNDING_DUR
                self._ring_radius[i] = self._R_equator[i] * self._ring_initial_frac
                if self._round_prog[i] >= 1.0:
                    self._round_prog[i] = 1.0
                    self._phase[i] = self.PHASE_INGRESSION
                    self._begin_division(i)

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
                    self._split_daughters(i)

            elif ph == self.PHASE_FLATTENING:
                self._flatten_prog[i] += dt_t / self._FLATTENING_DUR
                if self._flatten_prog[i] >= 1.0:
                    self._flatten_prog[i] = 1.0
                    self._sync_tissue()
                    self._phase[i] = self.PHASE_INTERPHASE
                    self._has_completed[i] = False
                    self._ring_radius[i] = 0.0
                    self._scission_age[i] = 0.0
                    self._interphase_timer[i] = float(self.rng.uniform(110.0, 200.0))
                    self._total_flattenings += 1
                    self._choose_next_cell(i)

        self._sync_tissue()
        tissue.step(float(dt), dt_t, self._slot_cell)
        self._pull_positions()
        self._cytosol.step(float(dt))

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
        f = _clip01(float(self._ring_radius[i]) / max(R, 1e-6))
        denom = max(self._ring_initial_frac - self._scission_frac, 1e-6)
        p = _clip01((self._ring_initial_frac - f) / denom)
        return f, p

    # ──────────────────────────────────────────────────────────
    # Rasterised monolayer
    # ──────────────────────────────────────────────────────────

    def _view_layers(self, origin_x: float, origin_y: float, scale: float, H: int, W: int):
        """Per-viewport static layers: coverslip debris and membrane-undulation maps."""
        key = (round(origin_x, 3), round(origin_y, 3), round(scale, 4), H, W)
        if self._view_cache is not None and self._view_cache[0] == key:
            return self._view_cache[1:]
        dbr = np.zeros((H, W), dtype=np.uint8)
        for dx, dy, dr, amp in self._debris.tolist():
            px, py, rp = (dx - origin_x) * scale, (dy - origin_y) * scale, dr * scale
            if -rp - 2.0 < px < W + rp + 2.0 and -rp - 2.0 < py < H + rp + 2.0 and rp >= 0.40:
                cv2.circle(
                    dbr, (int(round(px * 4.0)), int(round(py * 4.0))), max(1, int(round(rp * 4.0))),
                    int(np.clip(amp * 230.0, 60, 255)), -1, lineType=cv2.LINE_AA, shift=2,
                )
        sig = max(0.32, 0.28 * math.sqrt(max(scale, 0.25)))
        debris = cv2.GaussianBlur(dbr.astype(np.float32) * np.float32(1.0 / 255.0), (0, 0), sig)

        # Four smooth noise maps; pairs are rotated into each other over time so that
        # cell borders undulate slowly instead of being straight Voronoi edges.
        tiles = _get_warp_tiles()
        n = tiles.shape[1]
        ix, iy = int(math.floor(origin_x)) - 1, int(math.floor(origin_y)) - 1
        cols = np.arange(ix, ix + int(math.ceil(W / scale)) + 4) % n
        rows = np.arange(iy, iy + int(math.ceil(H / scale)) + 4) % n
        inv = 1.0 / scale
        M = np.array([[inv, 0.0, origin_x - ix + 0.5 * inv], [0.0, inv, origin_y - iy + 0.5 * inv]])
        warps = [
            cv2.warpAffine(
                t[rows[:, None], cols[None, :]], M, (W, H),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
            )
            for t in tiles
        ]
        self._view_cache = (key, debris, warps)
        return debris, warps

    def _focus_offset(self) -> float:
        """Signed distance (um) of the focal plane from the mid-plane of the layer."""
        return float(self.focal_plane - self.tissue_z)

    def _monolayer_geometry(self, origin_x: float, origin_y: float, scale: float, H: int, W: int) -> dict:
        """Rasterise all non-dividing cells; cached so that both channels share one pass."""
        focus = self._focus_offset()
        key = (self._step_count, self._time, focus, round(origin_x, 3), round(origin_y, 3), round(scale, 4), H, W)
        if self._geom_cache is not None and self._geom_cache[0] == key:
            return self._geom_cache[1]
        f32 = np.float32
        tis = self._tissue
        debris, warps = self._view_layers(origin_x, origin_y, scale, H, W)
        c, s = f32(math.cos(0.012 * self._time)), f32(math.sin(0.012 * self._time))
        wx = warps[0] * c + warps[1] * s
        wy = warps[2] * c + warps[3] * s
        tf, tc = self._cytosol.at(scale)
        n_t = tf.shape[0]

        v = tis.view(origin_x, origin_y, W / scale, H / scale, float(self._time))
        out = {k: np.zeros((H, W), dtype=f32) for k in ("opd", "absorb", "scatter", "edge", "body", "tf", "tc")}
        own = np.full((H, W), -1, dtype=np.int32)

        def _f(a):
            return np.ascontiguousarray(a, dtype=f32)

        off = tis.tex_off[v["ids"]] * n_t
        ts.raster_cells(
            float(origin_x), float(origin_y), float(scale),
            v["px"], v["py"], _f(v["w"]), _f(v["r"]), _f(v["cut"]), _f(v["mh"]), _f(v["bulge"]),
            v["shape"], _f(v["wob"]), v["lobe"], _f(v["hv"]), _f(v["dh"]),
            _f(v["peel"]), _f(v["sdx"]), _f(v["sdy"]), _f(v["face"]), v["nform"], self._cytosol.chromatin(scale),
            v["nx"], v["ny"], _f(np.cos(v["rot"])), _f(np.sin(v["rot"])),
            _f(v["nrx"]), _f(v["nry"]), _f(v["nvis"]), off[:, 0].copy(), off[:, 1].copy(),
            tf, tc, wx, wy,
            out["opd"], out["absorb"], out["scatter"], own, out["edge"], out["body"], out["tf"], out["tc"],
            height=H,
        )
        gran = np.zeros((H, W), dtype=f32)
        nucl = np.zeros((H, W), dtype=f32)
        if len(v["ids"]):
            ts.stamp_granules(gran, own, out["edge"], float(scale), *tis.granules_in_view(v, origin_x, origin_y, scale, focus))
            ts.stamp_granules(nucl, own, out["edge"], float(scale), *tis.nucleoli_in_view(v, origin_x, origin_y, scale, focus))
        glass = (own < 0).astype(f32)
        out["opd"] += f32(0.52) * debris * glass
        out["absorb"] += f32(0.15) * debris * glass
        out["scatter"] += f32(0.48) * debris * glass
        out.update(own=own, gran=gran, nucl=nucl, view=v)
        self._geom_cache = (key, out)
        return out

    def _draw_retraction_fibres(
        self, fields: tuple, own: np.ndarray, i: int, centres: list, radius: float, vis: float,
        origin_x: float, origin_y: float, scale: float,
    ) -> None:
        """Taut fibres from the rounded body to the old adhesion sites on the glass.

        Neighbours that have moved into the gap lie on top of the fibres.
        """
        if vis <= 0.015:
            return
        H, W = own.shape
        fib = self._fibres[i]
        pts = np.concatenate([fib[:, :2], np.asarray(centres)])
        x0 = max(0, int((pts[:, 0].min() - origin_x) * scale) - 6)
        y0 = max(0, int((pts[:, 1].min() - origin_y) * scale) - 6)
        x1 = min(W, int((pts[:, 0].max() - origin_x) * scale) + 7)
        y1 = min(H, int((pts[:, 1].max() - origin_y) * scale) + 7)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return
        img = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        u = np.linspace(0.0, 1.0, 7)
        for ax, ay, curv, amp in fib.tolist():
            cx, cy = min(centres, key=lambda c: (c[0] - ax) ** 2 + (c[1] - ay) ** 2)
            dx, dy = ax - cx, ay - cy
            dist = math.hypot(dx, dy)
            if dist <= radius + 1.5:
                continue
            f0 = (radius - 1.0) / dist
            q = f0 + (1.0 - f0) * u
            bow = curv * (1.0 - f0) * u * (1.0 - u)
            qx = (cx + dx * q - dy * bow - origin_x) * scale - x0
            qy = (cy + dy * q + dx * bow - origin_y) * scale - y0
            line = np.rint(np.column_stack([qx, qy]) * 4.0).astype(np.int32)
            cv2.polylines(img, [line], False, int(200 * vis * amp), max(1, int(round(0.28 * scale))),
                          lineType=cv2.LINE_AA, shift=2)
        sl = (slice(y0, y1), slice(x0, x1))
        f = cv2.GaussianBlur(img.astype(np.float32) * np.float32(1.0 / 255.0), (0, 0), max(0.3, 0.24 * math.sqrt(scale)))
        f *= np.where(own[sl] < 0, np.float32(1.0), np.float32(0.10))
        opd, absorb, scatter = fields
        opd[sl] += np.float32(0.17) * f
        absorb[sl] += np.float32(0.03) * f
        scatter[sl] += np.float32(0.25) * f

    def _draw_tethers(self, fields, own, i: int, centres: list, fp: float, origin_x, origin_y, scale) -> None:
        """Membrane strands stretched across the gap between separating sisters until they snap."""
        H, W = fields[0].shape
        (ax, ay), (bx, by) = centres
        dist = math.hypot(bx - ax, by - ay)
        if dist < 1.0:
            return
        ex, ey = (bx - ax) / dist, (by - ay) / dist
        rad = min(0.5 * dist, float(self._tissue.r[self._slot_daughters[i]].mean())) - 1.0
        half = 0.5 * dist
        cx, cy = 0.5 * (ax + bx), 0.5 * (ay + by)
        x0, x1 = max(0, int((cx - half - origin_x) * scale)), min(W, int((cx + half - origin_x) * scale) + 1)
        y0, y1 = max(0, int((cy - half - origin_y) * scale)), min(H, int((cy + half - origin_y) * scale) + 1)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return
        img = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        u = np.linspace(-1.0, 1.0, 9)
        for ang_a, ang_b, snap, sag in self._tethers[i].tolist():
            vis = _smootherstep(fp / 0.12) * (1.0 - _smootherstep((fp - snap) / 0.10))
            if vis <= 0.02:
                continue
            s0, s1 = rad * math.cos(ang_a) - half, half - rad * math.cos(ang_b)
            q0, q1 = rad * math.sin(ang_a), rad * math.sin(ang_b)
            s = s0 + (s1 - s0) * 0.5 * (1.0 + u)
            q = q0 + (q1 - q0) * 0.5 * (1.0 + u) + sag * half * 0.4 * (1.0 - u * u)
            line = np.column_stack([
                (cx + s * ex - q * ey - origin_x) * scale - x0, (cy + s * ey + q * ex - origin_y) * scale - y0])
            cv2.polylines(img, [np.rint(line * 4.0).astype(np.int32)], False, int(190 * vis),
                          max(1, int(round(0.26 * scale))), lineType=cv2.LINE_AA, shift=2)
        f = cv2.GaussianBlur(img.astype(np.float32) * np.float32(1.0 / 255.0), (0, 0), max(0.3, 0.24 * math.sqrt(scale)))
        f *= np.where(own[y0:y1, x0:x1] < 0, np.float32(1.0), np.float32(0.2))
        for a, amp in zip(fields, (0.17, 0.03, 0.25)):
            a[y0:y1, x0:x1] += np.float32(amp) * f

    def _spindle_and_chromosomes(
        self, i: int, s_rel: np.ndarray, t: np.ndarray, mask: np.ndarray, R: float,
        d_ch: float, anaphase: float, congress: float, chrom_vis: float,
        spindle_len: float, spindle_wid, spindle_w: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Condensed chromosomes and the granule-free spindle zone, in spindle coordinates.

        ``congress`` runs 0 (scattered prometaphase) -> 1 (aligned plate); ``anaphase``
        0 -> 1 compacts each sister set and trails its outer arms towards the equator.
        """
        f32 = np.float32
        chrom = np.zeros(s_rel.shape, dtype=f32)
        if chrom_vis > 0.01:
            span = R * (0.60 - 0.20 * anaphase)
            sgn = np.array([-1.0, 1.0])[:, None]
            tn = self._chrom_t[i]
            loose = 1.0 - congress
            cs = sgn * (d_ch - 0.34 * anaphase * span * tn ** 2) + 0.035 * R * self._chrom_s[i]
            ct = span * tn
            cs = congress * cs + loose * R * self._chrom_scatter[i, ..., 0]
            ct = congress * ct + loose * R * self._chrom_scatter[i, ..., 1]
            ang = self._chrom_ang[i] * (1.0 + 2.0 * loose) - sgn * tn * 0.55 * anaphase
            ln = R * self._chrom_len[i] * (1.0 + 0.45 * anaphase)
            wd = np.maximum(R * self._chrom_wid[i], 0.55)

            def _a(x):
                return np.ascontiguousarray(x, dtype=f32).ravel()

            ts.stamp_chromosomes(
                chrom, np.ascontiguousarray(s_rel), np.ascontiguousarray(t), _a(cs), _a(ct),
                _a(np.cos(ang)), _a(np.sin(ang)), _a(0.5 / ln ** 2), _a(0.5 / wd ** 2), _a(self._chrom_amp[i]),
            )
            chrom *= mask * f32(chrom_vis)
        spindle = np.zeros(s_rel.shape, dtype=f32)
        if spindle_w > 0.01:
            s_sp = np.maximum(f32(0.0), f32(1.0) - (s_rel * f32(1.0 / spindle_len)) ** 2)
            tn = t / spindle_wid
            t_sp = np.maximum(f32(0.0), f32(1.0) - tn * tn)
            spindle = s_sp * t_sp * mask * f32(spindle_w)
            # Kinetochore bundles are only just visible in DIC
            spindle *= f32(1.0) + f32(0.45) * np.sin(tn * f32(17.0) + self._bead_p1[i])
        return chrom, spindle

    def _bridge_bend(self, i: int) -> float:
        """Lateral sag (world px) of the intercellular bridge; it develops after the furrow closes."""
        if self._phase[i] == self.PHASE_INGRESSION:
            return 0.0
        slack = _smootherstep(float(self._scission_age[i]) / (0.6 * self._ABSCISSION_DUR))
        return 0.11 * float(self._R_equator[i]) * math.sin(float(self._bead_p1[i])) * slack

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

        r_L_end, d_end, k_end, _ = self._ingression_endpoints(R)
        d, r_L, asym_eff = self._lobe_geometry(i)

        if ph == self.PHASE_INGRESSION:
            f, p = self._ingression_progress(i)
            rr = float(self._ring_radius[i])
            u_anaph = _smootherstep(p / 0.16)
            # Smoothly transition waist radius from R (at p=0) to rr (for p>=0.16)
            r_w = (1.0 - u_anaph) * R + u_anaph * rr
            k = 4.0 * max(0.0, math.hypot(d, r_w) - r_L)
            bleb_w = _smootherstep(p / 0.20)
            pinch = u_anaph
            age_norm = 0.0
        else:  # PHASE_ABSCISSION
            f = 0.0
            p = 1.0
            rr = 0.0
            age_norm = _clip01(float(self._scission_age[i]) / self._ABSCISSION_DUR)
            k = k_end
            bleb_w = 1.0 - _smootherstep(age_norm / 0.72)
            pinch = 1.0 - _smootherstep(age_norm)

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

        # Irregular outlines, evaluated exactly as in the tissue renderer.  ``pinch``
        # suppresses them next to the furrow while the lobes are still joined.
        shape = self._tissue.lobe_outlines(int(self._slot_cell[i]))
        s_sq = s_rel * s_rel
        damp = f32(1.0) - f32(pinch) * (f32(1.0) - s_sq / (s_sq + f32((0.28 * R) ** 2)))
        d1 = r1 - rLf - damp * ts.outline_offset(s1, t, ax_xf, ax_yf, rLf, shape, 0)
        d2 = r2 - rLf - damp * ts.outline_offset(s2, t, ax_xf, ax_yf, rLf, shape, 1)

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
            # A slack, slightly bent thread that widens towards the cell bodies
            arc = np.minimum(f32(1.0), (s_rel * f32(1.0 / bridge_len)) ** 2)
            tb = t - f32(self._bridge_bend(i)) * (f32(1.0) - arc)
            d_bridge = np.sqrt(ds_b * ds_b + tb * tb + f32(1e-6)) - f32(bridge_w) * (f32(0.80) + f32(0.7) * arc)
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
            kb = f32(2.0)
            for b in range(self._bleb_lobe.shape[1]):
                breath = 0.5 + 0.5 * math.sin(t_now * float(self._bleb_freq[i, b]) + float(self._bleb_phase[i, b]))
                rb = float(self._bleb_rad[i, b]) * r_L * (0.25 + 0.75 * breath * breath) * bleb_w
                if rb < 0.65:
                    continue
                sgn = float(self._bleb_lobe[i, b])
                ang_b = float(self._bleb_ang[i, b])
                dist_b = r_L - 0.30 * rb
                bs = f32(sgn * (d + dist_b * math.cos(ang_b)))
                bt = f32(dist_b * math.sin(ang_b))
                db = np.sqrt((s_rel - bs) ** 2 + (t - bt) ** 2 + f32(1e-5)) - f32(rb)
                hb = np.clip(f32(0.5) + f32(0.5 / 2.0) * (sdf_e - db), f32(0.0), f32(1.0))
                sdf_e = sdf_e * (f32(1.0) - hb) + db * hb - kb * hb * (f32(1.0) - hb)

        t2 = (t - f32(self._bridge_bend(i))) ** 2  # the midbody rides on the bridge
        mask = np.clip(f32(0.5) - sdf_e * f32(scale), f32(0.0), f32(1.0))
        u_depth = np.clip(-sdf_e * f32(1.0 / max(r_L, 1.0)), f32(0.0), f32(1.0))
        T = np.sqrt(np.maximum(f32(0.0), u_depth * (f32(2.0) - u_depth))) * mask

        return (
            x0, y0, x1, y1,
            furrow_x, furrow_y, s_rel, t, t2, sdf_e, mask, T,
            R, rr, r_L, d, f, p, age_norm,
        )

    def _daughter_nuclei(self, i: int, cx: float, cy: float, d_nuc: float, nuc_scale: float):
        """Pose of both reforming nuclei: (nx, ny, rot, nrx, nry), each of length 2."""
        t = self._tissue
        k = self._slot_daughters[i]
        size = t.r_flat[k] * ts.DAUGHTER_SIZE * nuc_scale
        sgn = np.array([-1.0, 1.0])
        return (
            cx + sgn * d_nuc * float(self._ax_x[i]), cy + sgn * d_nuc * float(self._ax_y[i]), t.rot[k],
            np.maximum(t.nuc_axes[k, 0] * size, 1.0), np.maximum(t.nuc_axes[k, 1] * size, 1.0),
        )

    def _dividing_granules(
        self, i: int, fx: float, fy: float, d: float, r_L: float, split: float,
        sdf: np.ndarray, x0: int, y0: int, origin_x: float, origin_y: float, scale: float,
    ) -> np.ndarray:
        """Granules partitioned into both lobes; ``split`` cross-fades mother -> daughter pools."""
        t = self._tissue
        ax_x, ax_y = float(self._ax_x[i]), float(self._ax_y[i])
        out = np.zeros(sdf.shape, dtype=np.float32)
        own = np.zeros(sdf.shape, dtype=np.int32)
        depth = np.maximum(-sdf, np.float32(0.0)).astype(np.float32)
        ox, oy = origin_x + x0 / scale, origin_y + y0 / scale
        pools = [(int(self._slot_cell[i]), 0.0, 1.0 - split)]
        pools += [(int(k), s, split) for k, s in zip(self._slot_daughters[i], (-1.0, 1.0))]
        for cell, sgn, weight in pools:
            if weight <= 0.02:
                continue
            g = t.granules[cell]
            rad = g[:, 1] * r_L * 0.92
            jx, jy, ang = t.granule_pose(cell)
            lx, ly = rad * np.cos(g[:, 0]), rad * np.sin(g[:, 0])
            side = sgn if sgn else np.where(lx * ax_x + ly * ax_y >= 0.0, 1.0, -1.0)
            args = ts.granule_args(
                fx + lx + jx + side * d * ax_x, fy + ly + jy + side * d * ax_y,
                g, ang, g[:, 4] * weight, np.zeros(len(g)), ox, oy, scale, self._focus_offset(),
            )
            ts.stamp_granules(out, own, depth, float(scale), *args)
        return out

    def _lobe_textures(self, i: int, x0, y0, s_rel, origin_x, origin_y, scale, split: float):
        """Cytoplasmic texture riding with the mother, handed over to the daughters."""
        t = self._tissue
        tf, tc = self._cytosol.at(scale)
        n_t = tf.shape[0]
        shape = s_rel.shape

        def _sample(cell, cx, cy):
            return ts.sample_texture(
                tf, tc, shape[0], shape[1],
                x0 + 0.5 - (cx - origin_x) * scale + t.tex_off[cell, 0] * n_t,
                y0 + 0.5 - (cy - origin_y) * scale + t.tex_off[cell, 1] * n_t,
            )

        m = int(self._slot_cell[i])
        fine, coarse = _sample(m, t.x[m], t.y[m])
        if split > 0.01:
            d, _, shift = self._lobe_geometry(i)
            w = np.float32(split)
            for k, sgn in zip(self._slot_daughters[i], (-1.0, 1.0)):
                off = shift + sgn * d
                f, c = _sample(int(k), t.x[m] + off * float(self._ax_x[i]), t.y[m] + off * float(self._ax_y[i]))
                side = (s_rel * np.float32(sgn)) > 0.0
                fine = np.where(side, fine + w * (f - fine), fine)
                coarse = np.where(side, coarse + w * (c - coarse), coarse)
        return fine, coarse

    def _stamp_dividing_cell(
        self, opd: np.ndarray, absorb: np.ndarray, scatter: np.ndarray, own: np.ndarray, i: int,
        origin_x: float, origin_y: float, scale: float, H: int, W: int,
    ) -> None:
        """Render a cell in INGRESSION or ABSCISSION into the optical fields."""
        res = self._dividing_cell_sdf(i, origin_x, origin_y, scale, H, W, need_blebs=True)
        if res is None:
            return
        (
            x0, y0, x1, y1,
            furrow_x, furrow_y, s_rel, t, t2, sdf_e, mask, T,
            R, rr, r_L, d, f, p, age_norm,
        ) = res
        f32 = np.float32
        ingressing = int(self._phase[i]) == self.PHASE_INGRESSION
        ax_x, ax_y = float(self._ax_x[i]), float(self._ax_y[i])

        lobes = [(furrow_x + s * d * ax_x, furrow_y + s * d * ax_y) for s in (-1.0, 1.0)]
        self._draw_retraction_fibres(
            (opd, absorb, scatter), own, i, lobes, r_L, 1.0, origin_x, origin_y, scale)

        if ingressing:
            s_a = 0.0
            nuc_vis = 0.45 * _smootherstep((p - 0.62) / 0.38)
            nucl_vis = 0.12 * _smootherstep((p - 0.78) / 0.22)
            nuc_scale = 0.62 + 0.08 * p
            d_nuc = 0.90 * d
            chrom_vis = 1.0 - 0.60 * _smootherstep((p - 0.55) / 0.45)
            anaphase = _smootherstep(p / 0.42)
            spindle_w = 1.0 - 0.75 * _smootherstep((p - 0.72) / 0.28)
        else:
            s_a = _smootherstep(age_norm)
            nuc_vis = 0.45 + 0.35 * s_a
            nucl_vis = 0.12 + 0.33 * s_a
            nuc_scale = 0.70 + 0.06 * s_a
            d_nuc = (0.90 + 0.10 * s_a) * d
            chrom_vis = 0.40 * (1.0 - _smootherstep(age_norm / 0.75))
            anaphase = 1.0
            spindle_w = 0.25 * (1.0 - _smootherstep(age_norm / 0.40))
        d_ch = 0.045 * R + (max(0.36 * R, 0.86 * d) - 0.045 * R) * anaphase

        # Reforming nuclei, posed exactly like the daughters' nuclei at FLATTENING onset
        nuc = np.zeros_like(mask)
        rim = np.zeros_like(mask)
        chro = np.zeros_like(mask)
        nucl = np.zeros_like(mask)
        if nuc_vis > 0.01:
            nx, ny, rot, nrx, nry = self._daughter_nuclei(i, furrow_x, furrow_y, d_nuc, nuc_scale)
            nuc, rim, chro = ts.nucleus_fields(
                *mask.shape, origin_x + x0 / scale, origin_y + y0 / scale, float(scale), nx, ny,
                np.cos(rot).astype(f32), np.sin(rot).astype(f32), nrx.astype(f32), nry.astype(f32),
                self._tissue.nuclear_outline(self._slot_daughters[i]), f32(nuc_vis), self._cytosol.chromatin(scale),
            )
            args = ts.nucleoli_args(
                self._tissue.nucleolus_pose(self._slot_daughters[i]), nx, ny, rot, nrx, nry,
                np.full(2, nucl_vis), np.zeros(2), origin_x + x0 / scale, origin_y + y0 / scale, scale,
                self._focus_offset(),
            )
            ts.stamp_granules(nucl, np.zeros(mask.shape, np.int32), np.full(mask.shape, 9.0, f32), float(scale), *args)

        u_sp = _smootherstep(p / 0.25)
        spindle_len = (1.0 - u_sp) * (0.68 * R) + u_sp * max(0.52 * R, 1.02 * d)
        w_eq = (1.0 - u_sp) * (0.42 * R) + u_sp * max(1.8, 0.72 * max(rr, self._scission_frac * R))
        chrom, spindle = self._spindle_and_chromosomes(
            i, s_rel, t, mask, R, d_ch, anaphase, 1.0, chrom_vis,
            spindle_len, f32(w_eq) + np.abs(s_rel) * f32(0.42 * u_sp), spindle_w,
        )
        clear = np.minimum(f32(0.95), f32(0.80) * spindle + f32(0.80) * chrom)
        gran = self._dividing_granules(
            i, furrow_x, furrow_y, d, r_L, s_a, sdf_e, x0, y0, origin_x, origin_y, scale)
        gran *= mask * (f32(1.0) - np.maximum(clear, np.minimum(f32(1.0), f32(2.5) * nuc)))
        fine, coarse = self._lobe_textures(i, x0, y0, s_rel, origin_x, origin_y, scale, s_a)
        er = (f32(0.62) * fine + f32(0.38) * coarse) * T * (f32(1.0) - np.minimum(f32(0.92), f32(1.7) * nuc))

        depth = np.maximum(-sdf_e, f32(0.0))
        cortex = np.exp(-depth * depth)
        cell_opd = (
            f32(ts.DOME_EDGE) + f32(ts.DOME_H) * T + f32(0.155) * cortex
            + f32(0.10) * nuc + f32(0.075) * rim + f32(0.062) * er + f32(ts.CHROMATIN) * chro
            + f32(_OPD_NUCLEOLUS) * nucl + f32(_OPD_GRANULE) * gran
            + f32(_OPD_CHROMOSOME) * chrom + f32(0.05) * spindle
        )
        cell_abs = (
            f32(0.035) * T + f32(0.13) * cortex + f32(0.05) * rim
            + f32(0.10) * nucl + f32(0.08) * gran + f32(0.22) * chrom
        )
        cell_scat = (
            f32(0.12) * T + f32(0.63) * cortex + f32(0.10) * rim
            + f32(0.30) * nucl + f32(0.35) * gran + f32(0.40) * chrom
        )

        # Flemming midbody (builds up in late ingression, persists through abscission)
        mb_w = 0.0
        if ingressing and f < 0.55:
            mb_w = _smootherstep((0.55 - f) / 0.35)
        elif not ingressing:
            mb_w = 1.0 - 0.72 * _smootherstep((age_norm - 0.30) / 0.70)
        if mb_w > 0.01:
            rr_mb = max(rr, self._scission_frac * R)
            mb = np.exp(-(s_rel * s_rel * f32(1.0 / max(1.1, 0.064 * R) ** 2)
                          + t2 * f32(1.0 / max(1.3, 0.85 * rr_mb) ** 2)))
            cell_opd += f32(0.42 * mb_w) * mb
            cell_abs += f32(0.25 * mb_w) * mb
            cell_scat += f32(0.80 * mb_w) * mb

        inv_m = f32(1.0) - mask
        sl = (slice(y0, y1), slice(x0, x1))
        opd[sl] = opd[sl] * inv_m + cell_opd * mask
        absorb[sl] = absorb[sl] * inv_m + cell_abs * mask
        scatter[sl] = scatter[sl] * inv_m + cell_scat * mask

    def _local_patch(self, i: int, radius: float, origin_x, origin_y, scale, H, W):
        """Pixel slice around slot ``i`` with spindle coordinates (along, across)."""
        cx, cy = float(self._mother_cx[i]), float(self._mother_cy[i])
        x0 = max(0, int(math.floor((cx - radius - origin_x) * scale)))
        y0 = max(0, int(math.floor((cy - radius - origin_y) * scale)))
        x1 = min(W, int(math.ceil((cx + radius - origin_x) * scale)))
        y1 = min(H, int(math.ceil((cy + radius - origin_y) * scale)))
        if x1 <= x0 + 1 or y1 <= y0 + 1:
            return None
        f32 = np.float32
        wx = (np.arange(x0, x1, dtype=f32) + f32(0.5)) * f32(1.0 / scale) + f32(origin_x - cx)
        wy = (np.arange(y0, y1, dtype=f32) + f32(0.5)) * f32(1.0 / scale) + f32(origin_y - cy)
        ax, ay = f32(self._ax_x[i]), f32(self._ax_y[i])
        s_rel = wx[None, :] * ax + wy[:, None] * ay
        t = wx[None, :] * -ay + wy[:, None] * ax
        return (slice(y0, y1), slice(x0, x1)), s_rel, t

    def _build_full_optical_fields(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> OpticalPathField:
        """Physical optical fields (OPD, absorption, scatter) of the whole viewport."""
        f32 = np.float32
        geo = self._monolayer_geometry(origin_x, origin_y, scale, H, W)
        opd, absorb, scatter = geo["opd"].copy(), geo["absorb"].copy(), geo["scatter"].copy()
        gran, nucl, own = geo["gran"].copy(), geo["nucl"], geo["own"]
        fields = (opd, absorb, scatter)

        for i in range(self.n_cells):
            ph = int(self._phase[i])
            R = float(self._R_equator[i])
            if ph == self.PHASE_ROUNDING:
                rp = _clip01(self._round_prog[i])
                c = int(self._slot_cell[i])
                self._draw_retraction_fibres(
                    fields, own, i, [(float(self._mother_cx[i]), float(self._mother_cy[i]))],
                    float(self._tissue.r[c]), _smootherstep((rp - 0.25) / 0.55), origin_x, origin_y, scale)
                chrom_vis = _smootherstep((rp - 0.28) / 0.45)
                spindle_w = _smootherstep((rp - 0.55) / 0.45)
                patch = self._local_patch(i, 1.15 * R, origin_x, origin_y, scale, H, W)
                if patch is None or chrom_vis <= 0.01:
                    continue
                sl, s_rel, t = patch
                k = np.flatnonzero((geo["view"]["ids"] == c) & ~geo["view"]["lobe"])
                mask = (own[sl] == (k[0] if len(k) else -2)).astype(f32)
                chrom, spindle = self._spindle_and_chromosomes(
                    i, s_rel, t, mask, R, 0.045 * R, 0.0, _smootherstep((rp - 0.45) / 0.55), chrom_vis,
                    0.68 * R, f32(0.42 * R), spindle_w,
                )
                gran[sl] *= f32(1.0) - np.minimum(f32(0.95), f32(0.80) * spindle + f32(0.80) * chrom)
                opd[sl] += f32(_OPD_CHROMOSOME) * chrom + f32(0.05) * spindle
                absorb[sl] += f32(0.22) * chrom
                scatter[sl] += f32(0.40) * chrom
            elif ph == self.PHASE_FLATTENING:
                fp = _clip01(self._flatten_prog[i])
                pair = self._slot_daughters[i]
                centres = [(float(self._tissue.x[k]), float(self._tissue.y[k])) for k in pair]
                self._draw_retraction_fibres(
                    fields, own, i, centres, float(self._tissue.r[pair].mean()),
                    1.0 - _smootherstep(fp / 0.55), origin_x, origin_y, scale)
                self._draw_tethers(fields, own, i, centres, fp, origin_x, origin_y, scale)
                self._stamp_midbody_remnant(fields, centres, self._bridge_bend(i), R, 0.28 * (1.0 - _smootherstep(fp / 0.6)),
                                            origin_x, origin_y, scale)

        opd += f32(_OPD_GRANULE) * gran + f32(_OPD_NUCLEOLUS) * nucl
        absorb += f32(0.08) * gran + f32(0.10) * nucl
        scatter += f32(0.35) * gran + f32(0.30) * nucl

        for i in range(self.n_cells):
            if self._phase[i] in (self.PHASE_INGRESSION, self.PHASE_ABSCISSION):
                self._stamp_dividing_cell(opd, absorb, scatter, own, i, origin_x, origin_y, scale, H, W)

        for a in fields:
            np.maximum(a, f32(0.0), out=a)
        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=float(scale))

    @staticmethod
    def _stamp_midbody_remnant(fields, centres, bend, R, weight, origin_x, origin_y, scale) -> None:
        """Dense midbody remnant left between the respreading daughters."""
        if weight <= 0.01:
            return
        H, W = fields[0].shape
        dx, dy = centres[1][0] - centres[0][0], centres[1][1] - centres[0][1]
        b = bend / max(math.hypot(dx, dy), 1e-6)
        px = (0.5 * (centres[0][0] + centres[1][0]) - b * dy - origin_x) * scale
        py = (0.5 * (centres[0][1] + centres[1][1]) + b * dx - origin_y) * scale
        r = max(1.2, 0.064 * R) * scale
        pad = int(math.ceil(3.0 * r)) + 2
        x0, y0 = max(0, int(px) - pad), max(0, int(py) - pad)
        x1, y1 = min(W, int(px) + pad + 1), min(H, int(py) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        env = np.exp(-((xx + 0.5 - px) ** 2 + (yy + 0.5 - py) ** 2) / (r * r)).astype(np.float32)
        for a, amp in zip(fields, (0.42, 0.25, 0.80)):
            a[y0:y1, x0:x1] += np.float32(amp * weight) * env

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space physical OpticalPathField for unified condenser optics."""
        return self._build_full_optical_fields(*self._fov_transform())

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport Myosin-II photon field without sCMOS read noise."""
        origin_x, origin_y, scale, H, W = self._fov_transform()
        raw = self._render_myosin(origin_x, origin_y, scale, H, W).astype(np.float32)
        return np.maximum(raw - np.float32(4.5), np.float32(0.0))

    # ──────────────────────────────────────────────────────────
    # Rendering (Mode 0: Nomarski DIC, Mode 1: Myosin-II-mRFP)
    # ──────────────────────────────────────────────────────────

    def _render_for_mode(self, mode: int) -> np.ndarray:
        origin_x, origin_y, scale, H, W = self._fov_transform()
        if mode == 0:
            return self._render_bf(origin_x, origin_y, scale, H, W)
        return self._render_myosin(origin_x, origin_y, scale, H, W)

    def _render_bf(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> np.ndarray:
        """Nomarski DIC: interference of two images sheared along 45 deg.

        Intensity follows the optical-path gradient along the shear axis (slopes
        facing the upper left bright, lower right dark) and saturates where the
        phase step approaches the fringe maximum.  DIC has no phase halo.
        """
        f32 = np.float32
        field = self._build_full_optical_fields(origin_x, origin_y, scale, H, W)
        sqrt_s = math.sqrt(max(scale, 0.25))
        opd = cv2.GaussianBlur(field.opd, (0, 0), max(0.32, 0.34 * sqrt_s))
        # The weak broad term is the out-of-focus light from above / below the focal plane
        opd += f32(0.35) * cv2.GaussianBlur(opd, (0, 0), max(1.2, 1.6 * sqrt_s))
        absorb = cv2.GaussianBlur(field.absorb, (0, 0), max(0.45, 0.42 * sqrt_s))
        gain = 0.7071 * 0.125 * _DIC_SHEAR * sqrt_s
        shear = cv2.Sobel(opd, cv2.CV_32F, 1, 0, ksize=3, scale=gain)
        shear += cv2.Sobel(opd, cv2.CV_32F, 0, 1, ksize=3, scale=gain)

        yy = np.linspace(-1.0, 1.0, H, dtype=f32)[:, None]
        xx = np.linspace(-1.0, 1.0, W, dtype=f32)[None, :]
        img = np.tanh(shear) * f32(96.0) - absorb * f32(26.0)
        img += f32(self._DIC_BG) + f32(self._bg_grad_x) * xx + f32(self._bg_grad_y) * yy
        img *= vignette_map((H, W), 0.035, center=self._vig_center, clip=(0.86, 1.03))
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def _ring_signal(self, i: int, s_rel: np.ndarray, t: np.ndarray, tex: np.ndarray, frac: float, R: float):
        """Contractile ring seen edge-on: two tilted arcs, limb-brightened and beaded."""
        f32 = np.float32
        rr = max(frac * R, 0.8)
        peak = self._myosin_peak_frac
        env = (1.0 - frac) / max(1.0 - peak, 1e-6) if frac > peak else frac / max(peak, 1e-6)
        amp = 88.0 + 185.0 * float(np.clip(env, 0.0, 1.0))
        u2 = np.clip(t * f32(1.0 / rr), f32(-0.995), f32(0.995)) ** 2
        arc = f32(float(self._ring_tilt[i]) * rr) * np.sqrt(f32(1.0) - u2)
        inv_sig2 = f32(1.0 / (max(1.25, 0.078 * R) ** 2))
        ring = f32(0.66) * np.exp(-((s_rel - arc) ** 2) * inv_sig2) + f32(0.40) * np.exp(-((s_rel + arc) ** 2) * inv_sig2)
        tip = np.clip(f32(0.5) - (np.abs(t) - f32(rr)) * f32(1.0 / 1.3), f32(0.0), f32(1.0))
        bead = np.clip(
            f32(0.86)
            + f32(0.16) * np.sin(t * self._bead_f1[i] + self._bead_p1[i])
            + f32(0.11) * np.cos(t * self._bead_f2[i] + self._bead_p2[i])
            + f32(0.18) * tex,
            f32(0.55), f32(1.48),
        )
        return f32(amp) * ring * tip * tip * (f32(3.0) - f32(2.0) * tip) * (f32(0.84) + f32(0.42) * u2 * u2) * bead

    def _render_myosin(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> np.ndarray:
        """Myosin-II-mRFP: junctional belts of the layer, mitotic cortex, contractile ring."""
        f32 = np.float32
        geo = self._monolayer_geometry(origin_x, origin_y, scale, H, W)
        tis = self._tissue
        sig = np.zeros((H, W), dtype=f32)

        # Interphase cells carry a faint junctional belt; the mitotic cortex is ~5x brighter
        cort = np.full(tis.cap, 9.0)
        cyto = np.full(tis.cap, 4.0)
        out = tis.extrude > 0.0
        cort[out] += 24.0 * np.sin(np.pi * tis.extrude[out])
        for i in range(self.n_cells):
            ph = int(self._phase[i])
            if ph == self.PHASE_ROUNDING:
                re = _smootherstep(float(self._round_prog[i]))
                c = int(self._slot_cell[i])
                cort[c], cyto[c] = 9.0 + 39.0 * re, 4.0 + 10.0 * re
            elif ph == self.PHASE_FLATTENING:
                fe = _smootherstep(float(self._flatten_prog[i]))
                cort[self._slot_daughters[i]] = 30.0 - 21.0 * fe
                cyto[self._slot_daughters[i]] = 8.5 - 4.5 * fe
        ids = geo["view"]["ids"]
        expr = tis.myosin[ids]
        width = np.maximum(1.15 + 0.35 * geo["view"]["mh"], 0.9 / scale)
        ts.raster_myosin(
            sig, geo["own"], geo["edge"], geo["body"], geo["tf"], geo["tc"],
            (cort[ids] * expr).astype(f32), (cyto[ids] * expr).astype(f32), width.astype(f32),
        )

        for i in range(self.n_cells):
            ph = int(self._phase[i])
            expr_i = float(tis.myosin[self._slot_cell[i]])
            if ph == self.PHASE_ROUNDING:
                eq_w = _smootherstep((float(self._round_prog[i]) - 0.65) / 0.35)
                patch = self._local_patch(i, 1.15 * float(self._R_equator[i]), origin_x, origin_y, scale, H, W)
                if patch is not None and eq_w > 0.01:
                    sl, s_rel, t = patch
                    sig[sl] += f32(eq_w * expr_i) * self._ring_signal(
                        i, s_rel, t, geo["tf"][sl], self._ring_initial_frac, float(self._R_equator[i]))
                continue
            if ph not in (self.PHASE_INGRESSION, self.PHASE_ABSCISSION):
                continue
            res = self._dividing_cell_sdf(i, origin_x, origin_y, scale, H, W, need_blebs=False)
            if res is None:
                continue
            (
                x0, y0, x1, y1,
                _fx, _fy, s_rel, t, t2, sdf_e, mask, T,
                R, _rr, _r_L, _d, f, p, age_norm,
            ) = res
            ingressing = ph == self.PHASE_INGRESSION
            s_a = 0.0 if ingressing else _smootherstep(age_norm)
            fine, coarse = self._lobe_textures(i, x0, y0, s_rel, origin_x, origin_y, scale, s_a)
            a = np.maximum(-sdf_e, f32(0.0)) * f32(1.0 / max(1.5, 0.9 / scale))
            belt = np.exp(-a * a) * mask
            belt *= np.clip(f32(0.74) + f32(0.34) * fine + f32(0.20) * coarse, f32(0.32), f32(1.75))
            pool = np.clip(
                f32(0.75) + f32(0.28) * coarse + f32(0.55) * np.maximum(fine - f32(0.35), f32(0.0)),
                f32(0.35), f32(2.15),
            )
            if ingressing:
                # Cortical flow piles myosin up on the shoulders of the furrow
                sh_on = _smootherstep(p / 0.20) * (1.0 - _smootherstep((p - 0.80) / 0.20))
                sh = np.maximum(f32(0.0), f32(1.0) - s_rel * s_rel * f32(0.38 / (0.38 * R) ** 2))
                belt *= f32(1.0) + f32(0.62 * sh_on) * sh * sh
                ring = self._ring_signal(i, s_rel, t, fine, f, R)
            else:
                ring = f32(1.0 - _smootherstep(age_norm / 0.45)) * self._ring_signal(
                    i, s_rel, t, fine, self._scission_frac, R)
                mb = _smootherstep(age_norm / 0.25) * (1.0 - _smootherstep((age_norm - 0.30) / 0.70))
                ring += f32(72.0 * mb) * np.exp(-(s_rel * s_rel + t2) * f32(1.0 / max(1.3, 0.068 * R) ** 2))
            sig[y0:y1, x0:x1] += f32(expr_i) * (
                f32(48.0 - 18.0 * s_a) * belt + f32(14.0 - 5.5 * s_a) * T * pool + ring
            )

        # Widefield out-of-focus haze, camera offset, soft full-well roll-off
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
            "n_monolayer_cells": int(np.sum(np.isin(self._tissue.state, (ts.CELL, ts.DIVIDING)))),
            "n_extruding": int(np.sum((self._tissue.state == ts.CELL) & (self._tissue.extrude > 0.0))),
            "total_extrusions": int(self._tissue.total_extrusions),
            "t_sim": float(self._time),
        }
