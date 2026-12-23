"""CleavageFurrowSim — cytokinesis inside a living, mechanically coupled monolayer.

A confluent epithelial monolayer (NRK / HeLa-like) imaged in Nomarski DIC and
Myosin-II-mRFP fluorescence.  All cells — dividing or not — belong to one
:class:`~.layer.Tissue`: they share borders, push and pull on each other, and
are drawn by the same renderer, so a cell cannot be recognised as a future
divider before it actually rounds up.

``n_cells`` (default 12) *cycling slots* run asynchronously through:

  0. INTERPHASE:   flat, elongated cell; perinuclear body, thin lamella that may slip
                   under or over its neighbours, vesicles riding microtubules, wriggling
                   mitochondria, stress fibres that come and go.
  1. ROUNDING:     chromatin condenses, the footprint shrinks and the height rises
                   (~20 steps); neighbours creep into the freed area while retraction
                   fibres stay anchored where the old edge was.  The envelope breaks down
                   (NEBD), chromosomes congress one by one and the metaphase plate
                   oscillates and rocks (~28 steps) until anaphase.
  2. INGRESSION:   sisters part (anaphase A/B) on their own clock, while a broad
                   equatorial myosin band narrows into a ring that constricts
                   (~0.30 px/step at 20 deg C, modelling ~2-4 um/min per Mabuchi
                   1994 / Carvalho 2009); ring myosin peaks mid-ingression
                   (Schroeder 1968).  The poles bleb (Sedzinski 2011).
  3. ABSCISSION:   the furrow is closed; a thin bridge with a Flemming midbody remains
                   and daughter nuclei reform.
  4. FLATTENING:   both daughters respread (~24 steps) as independent cells and
                   shove the neighbours that had moved in back out again.  The bridge is
                   stretched between them until it is cut on one side of the midbody; the
                   remnant stays on one daughter for minutes to hours.

Daughters start at half the area and grow over the following interphase.  The
slot then moves on to another mature cell, so any cell of the layer may divide
next.  Every division adds a cell; crowding-induced extrusion of the most
compressed quiescent cell (Eisenhoffer et al. 2012) keeps the number constant.
Extruded cells round up on top of the layer, bleb, let go and float out of focus.

The spindle axis follows the long axis of the interphase cell (Hertwig's rule)
with some scatter.

Channels:
  - mode 0 (brightfield):    Nomarski DIC
  - mode 1 (myosin-mRFP):    junctional belts, stress fibres, mitotic cortex, contractile ring

Active control:
  - Perfusion=Drug   (state 4) = blebbistatin (myosin II inhibitor)
                                  -> ingression_rate -> 0 (Straight 2003); chromosomes still
                                  segregate, blebs and stress fibres fade
  - Perfusion=Drug_B (state 5) = Y-27632 (ROCK inhibitor)
                                  -> ingression_rate scaled to 0.5x (Kosako 2000)
  - Perfusion=Wash             -> recovery (rate restored)
  - any flow                   -> carries floating particles along
  - Temperature                -> Q10 = 2.3 on rate, ref 20 deg C
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.backends.cleavage_furrow import bodies as bd
from virtual_microscope.backends.cleavage_furrow import litter as lt
from virtual_microscope.backends.cleavage_furrow import optics as op
from virtual_microscope.backends.cleavage_furrow import organelles as og
from virtual_microscope.backends.cleavage_furrow import sheet as sh
from virtual_microscope.backends.cleavage_furrow import tissue as ts
from virtual_microscope.backends.cleavage_furrow.layer import Tissue
from virtual_microscope.backends.cleavage_furrow.texture import TILE_WORLD, Churn, warp_tiles
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

# Mature flat radius / mitotic sphere radius
_FLAT_OVER_ROUND = 1.45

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
    _METAPHASE_DUR = 21.0, 34.0
    _ABSCISSION_DUR = 18.0
    _FLATTENING_DUR = 24.0
    _NEBD = 0.52                # fraction of rounding at which the envelope breaks down
    _BRIDGE_LIFE = 34.0, 62.0   # steps from furrow closure to the cut
    _REMNANT_LIFE = 320.0

    # Nomarski DIC optical baseline (matches fibroblast 40x DIC neutral glass)
    _DIC_BG = op.DIC_BG
    # Diffraction-limited spot (sigma, output px) and relative blur per um of defocus
    _PSF = {10: 0.52, 20: 0.72, 40: 0.95, 100: 1.6}
    _BLUR_PER_UM = {10: 0.07, 20: 0.16, 40: 0.34, 100: 0.55}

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
        self._seed = int(seed)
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
        self._ax_x = np.cos(self._division_axis)
        self._ax_y = np.sin(self._division_axis)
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
        self._contractility = 1.0        # what the cells feel: follows the drug with a delay

        # ── Dedicated visual-appearance RNG ──
        self._vis_rng = vis_rng = np.random.default_rng(int(seed) * 10007 + 99991)
        self._chromosomes = bd.Chromosomes(n_cells, vis_rng)
        self._blebs = bd.Blebs(n_cells, 7, vis_rng)
        self._ring_tilt = vis_rng.uniform(0.06, 0.16, n_cells)
        self._lobe_ratio = vis_rng.normal(0.0, 0.035, n_cells).clip(-0.07, 0.07)
        self._rock_phase = vis_rng.uniform(0.0, 2.0 * np.pi, (n_cells, 2))

        # Mitotic clocks: metaphase, chromosomes since NEBD, chromosomes since anaphase
        self._meta_age = np.zeros(n_cells)
        self._meta_dur = vis_rng.uniform(*self._METAPHASE_DUR, n_cells)
        self._nebd_age = np.zeros(n_cells)
        self._ana_age = np.zeros(n_cells)
        self._rock = np.zeros(n_cells)       # how freely the spindle rocks (0..1)
        self._start_clocks()

        # Thin strands between separating sisters: (angle on either cell, snapping time, sag)
        self._tethers = np.random.default_rng(int(seed) * 3001 + 5).uniform(
            (-0.6, -0.6, 0.20, -0.25), (0.6, 0.6, 0.85, 0.25), (n_cells, 4, 4))
        self._bridges: list[dict] = []
        self._remnants: list[dict] = []
        self._dead: list[lt.DeadCell] = []
        self._dead_blebs = bd.Blebs(16, 6, vis_rng, life=(16.0, 40.0))
        self._cytosol = Churn(seed)
        self._litter = lt.Litter(world_size, seed)

        # ── The monolayer all cells live in ──
        self._tissue = Tissue(
            world_size,
            np.column_stack([self._mother_cx, self._mother_cy]),
            self._R_equator * _FLAT_OVER_ROUND,
            seed,
        )
        self._slot_cell = np.arange(n_cells, dtype=np.int64)
        self._slot_daughters = np.full((n_cells, 2), -1, dtype=np.int64)
        for i in np.flatnonzero(np.isin(self._phase, (self.PHASE_INGRESSION, self.PHASE_ABSCISSION))):
            self._begin_division(int(i))
            self._tissue.tele[self._slot_daughters[i]] = self._ana_age[i]
        self._sync_tissue()
        self._tissue.relax(260, 0.14)
        self._pull_positions()
        t = self._tissue
        t.fibres.step(0.0, t.state == ts.CELL, t.x, t.y, t.r_flat * t.size(), t.long_axis)

        # Retraction-fibre anchors: fixed points on the glass, (x, y, curvature, brightness)
        self._fibres = np.zeros((n_cells, 22, 4))
        for i in range(n_cells):
            self._anchor_fibres(i, vis_rng)
        self._scatter_history(vis_rng)

        self._light = {
            0: lambda shape, obj: lt.light_field(shape, seed, 0.105) * lt.dust_map(shape, seed, obj),
            1: lambda shape, obj: lt.light_field(shape, seed + 1, 0.15) * lt.dust_map(shape, seed, 0),
        }
        self._light_cache: dict = {}
        self._warp_cache: tuple | None = None
        self._scene_cache: tuple | None = None

        # Modular rig optics declarations (Nomarski DIC default + Myosin-II mScarlet3)
        self._default_transmitted_modality = "dic"
        self._transmitted_bg_level = float(self._DIC_BG)
        self._sample_fluorophores = [
            SampleFluorophore("myosin", 1, "mScarlet3", relative_brightness=1.15),
        ]

        # ── Optical pipelines (low-noise sCMOS; diffraction is part of the renderer) ──
        self._pipeline[0] = _FastOpticalPipeline(
            noise={"photon_scale": 30.0, "read_std": 1.15},
            rng_seed=seed,
        )
        self._pipeline[1] = _FastOpticalPipeline(
            noise={"photon_scale": 14.0, "read_std": 1.7},
            rng_seed=seed + 1,
        )

        # Load / compile the raster kernels now rather than on the first snap
        self._render_bf(0.0, 0.0, 0.25, 16, 16)
        self._render_myosin(0.0, 0.0, 0.25, 16, 16)
        self._warp_cache = self._scene_cache = None

    def _start_clocks(self) -> None:
        """Set the mitotic clocks of the slots that start out in mitosis."""
        for i in range(self.n_cells):
            ph = self._phase[i]
            if ph == self.PHASE_ROUNDING:
                # One cell is already in metaphase when the shutter opens
                if self._round_prog[i] > 0.45:
                    self._round_prog[i] = 1.0
                    self._meta_age[i] = (0.55 + 0.40 * ((0.618 * i) % 1.0)) * self._meta_dur[i]
                self._nebd_age[i] = max(0.0, self._round_prog[i] - self._NEBD) * self._ROUNDING_DUR + self._meta_age[i]
            elif ph in (self.PHASE_INGRESSION, self.PHASE_ABSCISSION):
                closed = self._ring_initial_frac * self._R_equator[i] - self._ring_radius[i]
                self._ana_age[i] = closed / self._baseline_rate[i] + self._scission_age[i]
                self._nebd_age[i] = 40.0 + self._ana_age[i]
            self._rock[i] = float(ph == self.PHASE_ROUNDING)

    def _scatter_history(self, rng: np.random.Generator) -> None:
        """Traces of earlier events, so that the dish does not look brand new."""
        t = self._tissue
        flat = np.flatnonzero((t.state == ts.CELL) & (t.mh == 0.0))
        for c in rng.choice(flat, min(len(flat), max(2, len(flat) // 30)), replace=False):
            self._add_remnant(int(c), None, rng.uniform(0.0, 0.6) * self._REMNANT_LIFE, rng)
        for _ in range(max(1, len(flat) // 70)):
            c = int(rng.choice(flat))
            self._shed_cell(float(t.x[c] + rng.normal(0.0, 12.0)), float(t.y[c] + rng.normal(0.0, 12.0)),
                            float(rng.uniform(9.0, 14.0)), rng.normal(0.0, 1.0, 8), rng.uniform(0.0, 1.0, 2), rng)

    # ──────────────────────────────────────────────────────────
    # Coupling between cell-cycle slots and the tissue
    # ──────────────────────────────────────────────────────────

    def _begin_division(self, i: int) -> None:
        """Turn the slot's cell into a two-lobed body and prepare both daughters."""
        t = self._tissue
        m = int(self._slot_cell[i])
        t.state[m] = ts.DIVIDING
        axis = float(self._ax_x[i]), float(self._ax_y[i])
        for k, side in enumerate((-1.0, 1.0)):
            d = t.allocate()
            t.r_flat[d] = np.clip(0.75 * t.r_flat[m] + 0.25 * t._mature_radius() * t.rng.uniform(0.9, 1.1), 26.0, 46.0)
            t.myosin[d] = t.myosin[m] * float(np.exp(t.rng.normal(0.0, 0.05)))
            t.tex_off[d] = t.tex_off[m] + side * np.array([0.11, 0.07])
            t.organelles.inherit(d, m, side, axis)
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
            & (t.twin[:, 2] == 0.0)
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
        # Mitotic size varies less than spread area
        self._R_equator[i] = ts.R_MATURE / _FLAT_OVER_ROUND * (float(t.r_flat[c]) / ts.R_MATURE) ** 0.75

    def _long_axis(self, i: int) -> tuple[float, np.ndarray]:
        """Orientation of the slot cell's long axis and its outline radii."""
        t = self._tissue
        c = int(self._slot_cell[i])
        x, y = float(t.x[c]), float(t.y[c])
        v = t.table(x, y, x, y)
        ext = v["ext"][int(np.flatnonzero(v["ids"] == c)[0])].astype(np.float64)
        th = 2.0 * np.pi * np.arange(ts.N_EXT) / ts.N_EXT
        ang = 0.5 * math.atan2(float(np.sum(ext ** 4 * np.sin(2 * th))), float(np.sum(ext ** 4 * np.cos(2 * th))))
        return ang, ext

    def _anchor_fibres(self, i: int, rng: np.random.Generator, ext: np.ndarray | None = None) -> None:
        """Pin retraction-fibre tips where the spread cell's edge currently is."""
        n = self._fibres.shape[1]
        th = np.sort(rng.uniform(0.0, 2.0 * np.pi, n))
        if ext is None:
            r = np.full(n, float(self._R_equator[i]) * _FLAT_OVER_ROUND)
        else:
            m = len(ext)
            r = np.interp(th, 2.0 * np.pi * np.arange(m + 1) / m, np.append(ext, ext[0]))
        r = r * rng.uniform(0.72, 1.03, n)
        self._fibres[i, :, 0] = self._mother_cx[i] + r * np.cos(th)
        self._fibres[i, :, 1] = self._mother_cy[i] + r * np.sin(th)
        self._fibres[i, :, 2] = rng.uniform(-0.30, 0.30, n)
        self._fibres[i, :, 3] = np.clip(rng.lognormal(-0.85, 0.55, n), 0.10, 0.9)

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

    def _lobe_radii(self, i: int) -> tuple[float, float]:
        """Radii of both lobes; divisions are never perfectly symmetric."""
        _, r_L, _ = self._lobe_geometry(i)
        p = self._ingression_progress(i)[1] if self._phase[i] == self.PHASE_INGRESSION else 1.0
        e = float(self._lobe_ratio[i]) * _smootherstep(p / 0.6)
        return r_L * (1.0 - e), r_L * (1.0 + e)

    def _sync_tissue(self) -> None:
        """Push cell-cycle state (height, footprint, nuclear state) into the tissue."""
        t = self._tissue
        for i in range(self.n_cells):
            ph = int(self._phase[i])
            c = int(self._slot_cell[i])
            R = float(self._R_equator[i])
            if ph == self.PHASE_INTERPHASE:
                t.mh[c] = t.lift[c] = 0.0
            elif ph == self.PHASE_ROUNDING:
                # The body draws together first, the thin margin follows
                rp = _clip01(self._round_prog[i])
                t.mh[c] = _smootherstep((rp - 0.06) / 0.94)
                t.lift[c] = _smootherstep(rp / 0.92)
                t.r_mit[c] = R
                t.nuc_vis[c] = 1.0 - _smootherstep((rp - self._NEBD + 0.12) / 0.26)
            elif ph in (self.PHASE_INGRESSION, self.PHASE_ABSCISSION):
                d, _, shift = self._lobe_geometry(i)
                t.lobes[c] = float(self._ax_x[i]), float(self._ax_y[i]), d, *self._lobe_radii(i), shift
                t.lobe_kids[c] = self._slot_daughters[i]
                t.lobe_mix[c] = (
                    _smootherstep(self._ingression_progress(i)[1] / 0.5) if ph == self.PHASE_INGRESSION else 1.0)
            elif ph == self.PHASE_FLATTENING:
                # Lamellipodia spread first, the body sinks down behind them
                fp = float(self._flatten_prog[i])
                e = float(self._lobe_ratio[i])
                for d, sgn in zip(self._slot_daughters[i], (-1.0, 1.0)):
                    t.mh[d] = 1.0 - _smootherstep(fp / 0.88)
                    t.lift[d] = 1.0 - _smootherstep(fp)
                    t.r_mit[d] = 0.77 * R * (1.0 + sgn * e)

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
        dt = float(dt)
        dt_t = dt * T_factor
        self._contractility += (self._drug_scale - self._contractility) * (1.0 - math.exp(-dt / 6.0))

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
            wants_rock = 0.0
            if ph == self.PHASE_INTERPHASE:
                self._interphase_timer[i] -= dt_t * entry_mult
                # G1 size control: a daughter must have grown back before dividing again
                if self._interphase_timer[i] <= 0.0 and tissue.age[self._slot_cell[i]] >= ts.GROWTH_DUR:
                    self._enter_mitosis(i)

            elif ph == self.PHASE_ROUNDING:
                before = float(self._round_prog[i])
                self._round_prog[i] = min(1.0, before + dt_t / self._ROUNDING_DUR)
                self._ring_radius[i] = self._R_equator[i] * self._ring_initial_frac
                if self._round_prog[i] > self._NEBD:
                    self._nebd_age[i] += dt_t
                if before >= 1.0:
                    self._meta_age[i] += dt_t
                left = self._meta_dur[i] - self._meta_age[i]
                wants_rock = 1.0 if left > 7.0 else 0.0
                if left <= 0.0:
                    self._phase[i] = self.PHASE_INGRESSION
                    self._ana_age[i] = 0.0
                    self._begin_division(i)

            elif ph == self.PHASE_INGRESSION:
                delta = float(self._effective_rate[i]) * dt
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
                    self._interphase_timer[i] = float(self.rng.uniform(85.0, 175.0))
                    self._total_flattenings += 1
                    self._choose_next_cell(i)

            if self._phase[i] in (self.PHASE_INGRESSION, self.PHASE_ABSCISSION, self.PHASE_FLATTENING):
                # Chromosomes keep their own time: they segregate even when the furrow is stalled
                self._ana_age[i] += dt_t
                self._nebd_age[i] += dt_t
            self._rock[i] += (wants_rock - self._rock[i]) * (1.0 - math.exp(-dt_t / 2.5))
            if self._phase[i] in (self.PHASE_INGRESSION, self.PHASE_ABSCISSION):
                kids = self._slot_daughters[i]
                if not any(b["kids"][0] == kids[0] for b in self._bridges):
                    f, _ = self._ingression_progress(i)
                    if self._phase[i] == self.PHASE_ABSCISSION or f < 0.34:
                        self._bridges.append(self._new_bridge(i))

        self._sync_tissue()
        x0, y0 = tissue.x.copy(), tissue.y.copy()
        tissue.step(dt, dt_t, self._slot_cell)
        self._pull_positions()
        self._cytosol.step(dt)
        self._blebs.step(dt_t)
        self._dead_blebs.step(dt)
        self._advance_surroundings(dt, dt_t, tissue.x - x0, tissue.y - y0)

        self._step_count += 1
        self._time += dt

    def _enter_mitosis(self, i: int) -> None:
        self._phase[i] = self.PHASE_ROUNDING
        self._round_prog[i] = 0.0
        self._has_completed[i] = False
        self._scission_age[i] = self._flatten_prog[i] = 0.0
        self._meta_age[i] = self._nebd_age[i] = self._ana_age[i] = 0.0
        rng = self._vis_rng
        self._meta_dur[i] = rng.uniform(*self._METAPHASE_DUR)
        self._lobe_ratio[i] = np.clip(rng.normal(0.0, 0.035), -0.07, 0.07)
        self._chromosomes.renew(i)
        # Hertwig's rule: divide along the interphase long axis, with scatter
        long_axis, ext = self._long_axis(i)
        self._division_axis[i] = float((long_axis + self.rng.normal(0.0, 0.35)) % np.pi)
        self._ax_x[i] = np.cos(self._division_axis[i])
        self._ax_y[i] = np.sin(self._division_axis[i])
        self._anchor_fibres(i, rng, ext)
        self._ring_radius[i] = self._R_equator[i] * self._ring_initial_frac
        self._total_mitoses_started += 1

    # ── Bridges, midbody remnants, shed cells, dirt ──

    def _new_bridge(self, i: int) -> dict:
        rng = self._vis_rng
        return {
            "kids": tuple(int(k) for k in self._slot_daughters[i]), "slot": i, "age": 0.0,
            "cut": float(rng.uniform(*self._BRIDGE_LIFE)) + 12.0, "keeper": int(rng.integers(0, 2)),
            "bend": float(rng.uniform(0.35, 1.0) * rng.choice([-1.0, 1.0])), "sway": rng.uniform(0.0, 6.28, 2),
            "R": float(self._R_equator[i]), "shed": False,
        }

    def _add_remnant(self, cell: int, at: tuple[float, float] | None, age: float, rng: np.random.Generator) -> None:
        a, q = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.35, 0.8)
        t = self._tissue
        seat = q * float(t.r_flat[cell]) * np.array([math.cos(a), math.sin(a)])
        x, y = at if at is not None else (t.x[cell] + seat[0], t.y[cell] + seat[1])
        self._remnants.append({
            "cell": cell, "x": float(x), "y": float(y), "seat": seat, "age": float(age),
            "size": float(rng.uniform(0.85, 1.25)), "phase": rng.uniform(0.0, 6.28, 2), "loose": 0.0})

    def _shed_cell(self, x, y, r, shape, tex_off, rng, myosin: float = 0.0) -> None:
        """A cell squeezed out of the layer stays on top for a while and then floats off."""
        used = {d.slot for d in self._dead}
        free = [k for k in range(len(self._dead_blebs.par)) if k not in used]
        if not free:
            return
        a = rng.uniform(0.0, 2.0 * math.pi)
        self._dead.append(lt.DeadCell(
            x, y, r, np.asarray(shape, np.float32), np.asarray(tex_off), float(rng.uniform(8.0, 40.0)),
            slot=free[0], myosin=myosin, z=bd.BODY_Z, drift=(0.30 * math.cos(a), 0.30 * math.sin(a))))

    def _advance_surroundings(self, dt: float, dt_t: float, dx: np.ndarray, dy: np.ndarray) -> None:
        t, rng = self._tissue, self._vis_rng
        for c in t.shed:
            self._shed_cell(float(t.x[c]), float(t.y[c]), float(t.r_mit[c]), t.shape[c].copy(), t.tex_off[c].copy(), rng,
                            float(t.myosin[c]))
        flow = lt.FLOW.get(self._drug_label, 0.0)
        live = np.flatnonzero((t.state == ts.CELL) | (t.state == ts.DIVIDING))
        # Freshly split daughters start from a new array slot: their jump is not a movement
        jump = np.hypot(dx[live], dy[live]) > 4.0 * max(dt, 0.25) + 3.0
        dx, dy = np.where(jump, 0.0, dx[live]), np.where(jump, 0.0, dy[live])

        def move(x, y):
            if len(live) == 0:
                return np.zeros_like(x), np.zeros_like(x)
            k = np.argmin((x[:, None] - t.x[live]) ** 2 + (y[:, None] - t.y[live]) ** 2, axis=1)
            return dx[k], dy[k]

        self._litter.step(dt, flow, move)
        if self._dead:
            mx, my = move(np.array([d.x for d in self._dead]), np.array([d.y for d in self._dead]))
            for d, ux, uy in zip(self._dead, mx, my):
                d.step(dt, flow, rng, float(ux), float(uy))
            far = lt.MARGIN + 40.0
            self._dead = [d for d in self._dead if d.weight > 0.0 and -far < d.x < self.width + far and -far < d.y < self.height + far]

        for b in self._bridges:
            b["age"] += dt_t
            if b["age"] >= b["cut"] and not b["shed"]:
                b["shed"] = True
                course = self._bridge_path(b, np.array([0.5]))
                if course is not None:
                    self._add_remnant(b["kids"][b["keeper"]], tuple(course[0][0]), 0.0, rng)
        self._bridges = [b for b in self._bridges if b["age"] < b["cut"] + 10.0]

        for r in self._remnants:
            c = r["cell"]
            r["age"] += dt
            wob = 2.5 * np.sin(2.0 * math.pi * self._time / np.array([71.0, 97.0]) + r["phase"])
            if t.state[c] == ts.CELL and t.extrude[c] == 0.0 and t.mh[c] < 0.999:
                goal = np.array([t.x[c], t.y[c]]) + r["seat"] * float(t.size()[c]) * (1.0 - 0.5 * t.mh[c]) + wob
                a = 1.0 - math.exp(-dt / 22.0)
                r["x"] += a * (goal[0] - r["x"])
                r["y"] += a * (goal[1] - r["y"])
            else:
                r["age"] += 12.0 * dt      # its cell is gone: it is washed off
        self._remnants = [r for r in self._remnants if r["age"] < self._REMNANT_LIFE]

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

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Layers at different heights are defocused one by one while rendering."""
        return img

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
    # Scene: flat layer and raised bodies, shared by both channels
    # ──────────────────────────────────────────────────────────

    def _focus_offset(self) -> float:
        """Signed distance (um) of the focal plane from the mid-plane of the flat layer."""
        return float(self.focal_plane - self.tissue_z)

    def _blur_px(self, dz: float) -> float:
        """Blur (sigma, output px) of a plane ``dz`` um out of focus, beyond the depth of field."""
        obj = self.current_objectiv
        beyond = abs(dz) - 0.5 * self._dof_table.get(obj, 6.0)
        return min(max(beyond, 0.0) * self._blur_scale_table.get(obj, 0.5), 30.0)

    def _warps(self, origin_x: float, origin_y: float, scale: float, H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
        """Displacement maps of this view.

        Pairs of noise maps are rotated into each other over time, so that cell borders
        undulate slowly instead of being straight Voronoi edges.
        """
        key = (round(origin_x, 3), round(origin_y, 3), round(scale, 4), H, W)
        if self._warp_cache is None or self._warp_cache[0] != key:
            tiles = warp_tiles()
            n = tiles.shape[1]
            ix, iy = int(math.floor(origin_x)) - 1, int(math.floor(origin_y)) - 1
            cols = np.arange(ix, ix + int(math.ceil(W / scale)) + 4) % n
            rows = np.arange(iy, iy + int(math.ceil(H / scale)) + 4) % n
            inv = 1.0 / scale
            M = np.array([[inv, 0.0, origin_x - ix + 0.5 * inv - 0.5], [0.0, inv, origin_y - iy + 0.5 * inv - 0.5]])
            self._warp_cache = (key, [
                cv2.warpAffine(
                    t[rows[:, None], cols[None, :]], M, (W, H),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
                )
                for t in tiles
            ])
        w = self._warp_cache[1]
        c, s = math.cos(0.016 * self._time), math.sin(0.016 * self._time)
        return cv2.addWeighted(w[0], c, w[1], s, 0.0), cv2.addWeighted(w[2], c, w[3], s, 0.0)

    def _spindle(self, i: int) -> dict:
        """State of chromosomes and spindle of slot ``i``."""
        R = float(self._R_equator[i])
        ph = int(self._phase[i])
        ana = float(self._ana_age[i])
        rock = 0.17 * math.sin(2.0 * math.pi * self._time / 21.0 + self._rock_phase[i, 0])
        rock += 0.09 * math.sin(2.0 * math.pi * self._time / 8.6 + self._rock_phase[i, 1])
        out = {"axis": float(self._division_axis[i]) + rock * float(self._rock[i]), "R": R}
        if ph == self.PHASE_ROUNDING:
            rp = float(self._round_prog[i])
            out.update(anaphase=0.0, compact=0.0, d=0.0, dch=(0.0, 0.0), shift=0.0,
                       vis=_smootherstep((rp - 0.22) / 0.30), spindle=_smootherstep((rp - self._NEBD) / 0.40))
        else:
            d, _, shift = self._lobe_geometry(i)
            # Pole-ward movement first (anaphase A), then the sets ride with the lobes
            a = _smootherstep(ana / 15.0)
            near, far = 0.50 * R * a, 0.93 * d
            dch = 0.5 * (near + far + math.sqrt((near - far) ** 2 + (0.10 * R) ** 2 * a))
            # The new nuclei have settled in the middle of the daughters when these part
            dch += (d - dch) * _smootherstep(float(self._scission_age[i]) / self._ABSCISSION_DUR)
            out.update(anaphase=a, d=d, shift=shift, dch=(dch, dch),
                       compact=_smootherstep((ana - 15.0) / 22.0),
                       vis=1.0 - _smootherstep((ana - 30.0) / 24.0),
                       spindle=1.0 - _smootherstep((ana - 14.0) / 20.0))
        out["half_len"] = 0.64 * R + 0.7 * out["dch"][0]
        out["half_wid"] = 0.47 * R * (1.0 - 0.15 * out["anaphase"])
        return out

    def _collect_bodies(self, v: dict) -> list[dict]:
        """Geometry of everything that stands up from the flat layer."""
        t = self._tissue
        slot_of = {}
        for i in range(self.n_cells):
            if self._phase[i] == self.PHASE_ROUNDING:
                slot_of[int(self._slot_cell[i])] = (i, 0)
            elif self._phase[i] == self.PHASE_FLATTENING:
                for k in range(2):
                    slot_of[int(self._slot_daughters[i, k])] = (i, k)
        out = []
        ids, lobe = v["ids"], v["lobe"]
        lift = np.where(lobe, 1.0, t.lift[ids])
        done = set()
        for j in np.flatnonzero(lift > 0.004):
            c = int(ids[j])
            g = np.zeros(bd.G_NCOL)
            body = {"g": g, "lift": float(lift[j]), "z": bd.BODY_Z * float(lift[j]), "weight": 1.0,
                    "blebs": bd.NO_BLEBS, "spindle": None, "slot": -1, "cell": c, "grain": 1.0, "sigma": 0.0, "afloat": False}
            if lobe[j]:
                if c in done:
                    continue
                done.add(c)
                i = int(np.flatnonzero(self._slot_cell == c)[0])
                self._dividing_body(i, body)
                body["gids"] = (j, j + 1)
                off = t.tex_off[c]
                mix = _smootherstep(self._ingression_progress(i)[1] / 0.9)
                body["tex"] = np.array([off - mix * np.array([0.11, 0.07]), off + mix * np.array([0.11, 0.07])])
            else:
                g[bd.G_CX], g[bd.G_CY], g[bd.G_AX] = t.x[c], t.y[c], 1.0
                g[bd.G_R1] = g[bd.G_R2] = max(float(t.r_mit[c]), 1.0)
                g[bd.G_ROUND] = _smootherstep(float(lift[j]))
                g[bd.G_MING], g[bd.G_PART] = 1.0, 1.0
                body["shape"] = np.repeat(t.outline(np.array([c])), 2, axis=0).astype(np.float32)
                body["foot"] = (0.95 * v["ext"][j] - 1.0).clip(1.0)
                body["gids"], body["tex"] = (j, j), np.repeat(t.tex_off[c][None], 2, axis=0)
                if c in slot_of:
                    i, k = slot_of[c]
                    body["slot"] = i
                    if self._phase[i] == self.PHASE_ROUNDING:
                        body["spindle"] = self._spindle(i)
                        g[bd.G_AX], g[bd.G_AY] = self._ax_x[i], self._ax_y[i]
                elif t.extrude[c] > 0.0:
                    # Leaving the layer: neighbours close the gap underneath
                    body.update(grain=1.0 + 1.2 * float(lift[j]), afloat=True)
            out.append(body)
        return out

    def _dividing_body(self, i: int, body: dict) -> None:
        """Two lobes and the furrow between them (INGRESSION and ABSCISSION)."""
        R = float(self._R_equator[i])
        r_L_end, d_end, k_end, _ = self._ingression_endpoints(R)
        d, r_L, shift = self._lobe_geometry(i)
        g = body["g"]
        rr = float(self._ring_radius[i])
        ana = float(self._ana_age[i])
        if self._phase[i] == self.PHASE_INGRESSION:
            _, p = self._ingression_progress(i)
            u = _smootherstep(p / 0.16)
            waist = (1.0 - u) * R + u * rr     # from the round cell to the ring
            k = 4.0 * max(0.0, math.hypot(d, waist) - r_L)
            part, pinch = 0.0, u
            bleb = _smootherstep(p / 0.15)
        else:
            age = _clip01(float(self._scission_age[i]) / self._ABSCISSION_DUR)
            k, rr = k_end, 0.0
            part, pinch = _smootherstep(age / 0.5), 1.0 - _smootherstep(age)
            bleb = 1.0 - _smootherstep(age / 0.8)
        cx = float(self._mother_cx[i]) + shift * float(self._ax_x[i])
        cy = float(self._mother_cy[i]) + shift * float(self._ax_y[i])
        g[:] = (cx, cy, self._ax_x[i], self._ax_y[i], d, *self._lobe_radii(i), k,
                max(0.14, max(rr, self._scission_frac * R) / max(d + r_L, 1.0)), pinch, 1.0, part)
        shape = self._tissue.lobe_outlines(int(self._slot_cell[i]))
        body.update(
            slot=i, shape=shape, foot=np.ones(ts.N_EXT, np.float32),
            blebs=self._blebs.table(i, d, self._lobe_radii(i), (g[bd.G_AX], g[bd.G_AY]), shape,
                                    bleb * float(np.clip(self._contractility, 0.0, 1.0))),
            spindle=self._spindle(i), anaphase_age=ana)

    def _dead_bodies(self) -> list[dict]:
        out = []
        for d in self._dead:
            g = np.zeros(bd.G_NCOL)
            g[bd.G_CX], g[bd.G_CY], g[bd.G_AX] = d.x, d.y, 1.0
            g[bd.G_R1] = g[bd.G_R2] = d.r
            g[bd.G_ROUND] = g[bd.G_MING] = g[bd.G_PART] = 1.0
            shape = np.repeat((d.shape * ts.SHAPE_SD * ts.MOTHER_ROUGHNESS)[None], 2, axis=0).astype(np.float32)
            out.append({
                "g": g, "lift": 1.0, "z": d.z, "weight": d.weight, "slot": -1, "cell": -1, "spindle": None,
                "shape": shape,
                "foot": np.ones(ts.N_EXT, np.float32), "gids": (-1, -1), "tex": np.repeat(d.tex_off[None], 2, axis=0),
                "blebs": self._dead_blebs.table(d.slot, 0.0, (d.r, d.r), (1.0, 0.0), shape, ts._smooth(min(d.age / 10.0, 1.0))), "grain": 2.2,
                "afloat": True, "myosin": d.myosin, "alive": 1.0 - ts._smooth(d.age / 40.0)})
        return out

    def _body_patch(self, b: dict, ox, oy, scale, H, W) -> tuple[int, int, int, int] | None:
        """Pixel rectangle (x0, y0, x1, y1) of the view that a body can touch."""
        g = b["g"]
        r = max(g[bd.G_R1], g[bd.G_R2])
        reach = r * 1.35 + 5.0
        if g[bd.G_ROUND] < 0.999:
            reach = max(reach, float(b["foot"].max()) + 3.0)
        reach += 3.0 * b["sigma"] / scale
        hx = reach + g[bd.G_D] * abs(g[bd.G_AX])
        hy = reach + g[bd.G_D] * abs(g[bd.G_AY])
        x0, x1 = max(0, int((g[bd.G_CX] - hx - ox) * scale)), min(W, int((g[bd.G_CX] + hx - ox) * scale) + 1)
        y0, y1 = max(0, int((g[bd.G_CY] - hy - oy) * scale)), min(H, int((g[bd.G_CY] + hy - oy) * scale) + 1)
        return (x0, y0, x1, y1) if x1 > x0 + 1 and y1 > y0 + 1 else None

    def _monolayer_geometry(self, ox: float, oy: float, scale: float, H: int, W: int) -> dict:
        """Rasterise the flat layer and the bodies on it; cached for both channels."""
        focus = self._focus_offset()
        key = (self._step_count, self._time, focus, round(ox, 3), round(oy, 3), round(scale, 4), H, W)
        if self._scene_cache is not None and self._scene_cache[0] == key:
            return self._scene_cache[1]
        t = self._tissue
        f32 = np.float32
        tf, tc, res = self._cytosol.at(scale)
        v = t.table(ox, oy, ox + W / scale, oy + H / scale)
        c = v["c"]
        c[:, sh.TOX], c[:, sh.TOY] = (t.tex_off[v["ids"]] * TILE_WORLD * res).T
        # Under high magnification the flat layer has no detail that needs every pixel
        z = 2 if scale >= 3.5 else 1
        h, w = -(-H // z), -(-W // z)
        wx, wy = self._warps(ox, oy, scale / z, h, w)
        m = {k: np.zeros((h, w), f32) for k in ("opd", "env", "edge", "tf", "tc")}
        own = np.full((h, w), -1, np.int32)
        sh.raster_sheet(ox, oy, scale / z, c, v["shape"], wx, wy, tf, tc, f32(res),
                        m["opd"], m["env"], own, m["edge"], m["tf"], m["tc"], height=h)
        if z > 1:
            for k in m:
                how = cv2.INTER_CUBIC if k == "opd" else cv2.INTER_LINEAR
                m[k] = np.ascontiguousarray(cv2.resize(m[k], (z * w, z * h), interpolation=how)[:H, :W])
            own = np.ascontiguousarray(own.repeat(z, 0).repeat(z, 1)[:H, :W])
        m["wall"] = np.zeros((H, W), f32)
        sigma = self._blur_px(focus)
        if sigma >= 0.3:
            m["opd"] = fast_blur(m["opd"], sigma)
        flat = own.copy()
        bodies = []
        for b in self._collect_bodies(v) + self._dead_bodies():
            b["sigma"] = self._blur_px(b["z"] - focus)
            box = self._body_patch(b, ox, oy, scale, H, W)
            if box is None:
                continue
            x0, y0, x1, y1 = box
            h, w = y1 - y0, x1 - x0
            at = ox + x0 / scale, oy + y0 / scale, 1.0 / scale
            b.update(box=box, at=at, sdf=bd.body_sdf(h, w, *at, b["g"], b["shape"], b["foot"].astype(f32), b["blebs"]))
            bodies.append(b)
        self._press_together(bodies)
        for b in bodies:
            (x0, y0, x1, y1), at, sdf = b["box"], b["at"], b["sdf"]
            h, w = sdf.shape
            s = b["spindle"]
            spindle = (1.0, 1.0, 1.0, 0.0, 0.0) if s is None else (
                s["half_len"], s["half_wid"], math.cos(s["axis"]), math.sin(s["axis"]), s["spindle"])
            opd, wall = np.empty((h, w), f32), np.empty((h, w), f32)
            tex = (b["tex"] * TILE_WORLD * res).astype(f32)
            bd.paint_body(sdf, b["lift"], x0, y0, *at, b["g"], np.array(b["gids"], np.int64), tex[:, 0], tex[:, 1],
                          *spindle, min(1.0, b["g"][bd.G_R1] / 19.0), b["grain"], b["afloat"], tf, tc, f32(res),
                          opd, wall, own, m["edge"], m["env"], m["tf"], m["tc"])
            if b["sigma"] >= 0.3:
                opd, wall = fast_blur(opd, b["sigma"]), fast_blur(wall, b["sigma"])
            m["opd"][y0:y1, x0:x1] += f32(b["weight"]) * opd
            m["wall"][y0:y1, x0:x1] += f32(b["weight"]) * wall
        m.update(own=own, flat=flat, view=v, bodies=bodies)
        self._scene_cache = (key, m)
        return m

    @staticmethod
    def _press_together(bodies: list[dict]) -> None:
        """Raised cells that meet flatten against each other instead of interpenetrating."""
        cells = [b for b in bodies if not b["afloat"]]
        for k, a in enumerate(cells):
            for b in cells[k + 1:]:
                x0, y0 = max(a["box"][0], b["box"][0]), max(a["box"][1], b["box"][1])
                x1, y1 = min(a["box"][2], b["box"][2]), min(a["box"][3], b["box"][3])
                if x1 > x0 and y1 > y0:
                    pa, pb = (q["sdf"][y0 - q["box"][1]:y1 - q["box"][1], x0 - q["box"][0]:x1 - q["box"][0]] for q in (a, b))
                    bd.press(pa, pb, a["lift"], b["lift"])

    # ──────────────────────────────────────────────────────────
    # Contents of the cells
    # ──────────────────────────────────────────────────────────

    def _hosts(self, scene: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Organelle hosts, their outlines, and all nuclei with nucleoli."""
        t, v = self._tissue, scene["view"]
        ids, lobe = v["ids"], v["lobe"]
        n = len(ids)
        host = np.zeros((n, og.H_NCOL), np.float32)
        lift = np.where(lobe, 1.0, t.lift[ids])
        host[:, og.H_X], host[:, og.H_Y] = v["nx"], v["ny"]
        host[:, og.H_C], host[:, og.H_S] = np.cos(t.rot[ids]), np.sin(t.rot[ids])
        twin = np.where(t.twin[ids, 2] > 0.0, 1.35, 1.0)
        host[:, og.H_RX], host[:, og.H_RY] = v["nrx"] * twin, v["nry"] * twin
        host[:, og.H_NVIS], host[:, og.H_GID], host[:, og.H_CELL] = v["nvis"], np.arange(n), ids
        host[:, og.H_LIFT], host[:, og.H_Z] = lift, bd.BODY_Z * lift
        host[:, og.H_MIX] = 1.0
        host[:, og.H_NEW] = ts._smooth((t.size()[ids] - ts.DAUGHTER_SIZE) / (1.0 - ts.DAUGHTER_SIZE))
        ext = (v["about"] * (1.0 - lift)[:, None]).astype(np.float32)
        ext += (lift * 0.95 * np.where(lobe, v["c"][:, sh.R], np.maximum(t.r_mit[ids], 1.0)))[:, None].astype(np.float32)
        nuc, form, nucl = t.nuclei(v, np.arange(n))
        extra: list[tuple] = []
        for b in scene["bodies"]:
            i, s = b["slot"], b["spindle"]
            if i < 0 or s is None:
                continue
            cx, cy = b["g"][bd.G_CX], b["g"][bd.G_CY]
            rows = sorted(set(b["gids"]))
            for j in rows:
                host[j, [og.H_MX, og.H_MY, og.H_AX, og.H_AY]] = cx, cy, math.cos(s["axis"]), math.sin(s["axis"])
                w = s["spindle"]
                if w > 0.0:
                    # A weak spindle is small and leaky: organelles leave and return gradually
                    host[j, og.H_SPC] = ts._smooth(min(w / 0.6, 1.0))
                    host[j, og.H_SPL], host[j, og.H_SPW] = s["half_len"] * (0.3 + 0.7 * w), s["half_wid"] * (0.3 + 0.7 * w)
            if not lobe[rows[0]]:
                # Condensing chromatin of prophase
                nuc[nuc[:, sh.N_GID] == rows[0], sh.N_COARSE] = _smootherstep(float(self._round_prog[i]) / 0.42)
                continue
            mix = _smootherstep(self._ingression_progress(i)[1] / 0.55) if self._phase[i] == self.PHASE_INGRESSION else 1.0
            for k, (j, side) in enumerate(zip(b["gids"], (-1.0, 1.0))):
                kid = int(self._slot_daughters[i, k])
                vis, grown = (float(a[0]) for a in t.reformed(np.array([kid])))
                rx = t.nuc_axes[kid, 0] * t.r_flat[kid] * ts.DAUGHTER_SIZE * grown
                ry = rx * t.nuc_axes[kid, 1] / t.nuc_axes[kid, 0]
                at = side * s["dch"][k]
                x, y = cx + at * self._ax_x[i], cy + at * self._ax_y[i]
                extra.append((x, y, math.cos(t.rot[kid]), math.sin(t.rot[kid]), rx, ry, vis, j, 0.35 * (1.0 - vis),
                              211.0 * t.tex_off[kid, 0], kid))
                host[j, [og.H_X, og.H_Y]] = v["c"][j, [sh.PX, sh.PY]]
                host[j, [og.H_C, og.H_S, og.H_RX, og.H_RY]] = math.cos(t.rot[kid]), math.sin(t.rot[kid]), rx, ry
                host[j, og.H_NVIS], host[j, og.H_CELL] = vis, kid
                host[j, og.H_MIX], host[j, og.H_MR] = mix, 0.95 * self._R_equator[i] - 0.8
                host[j, og.H_NEW] = 0.0
        if extra:
            e = np.array(extra)
            kid = e[:, -1].astype(np.int64)
            nuc = np.concatenate([nuc, e[:, :sh.N_NCOL].astype(np.float32)])
            form = np.concatenate([form, t.nuclear_outline(kid)])
            nucl = np.concatenate([nucl, t.organelles.nucleolus_pose(kid)])
        return host, ext, nuc, form, nucl

    def _threads(self, scene: dict, ox: float, oy: float, scale: float) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        """Retraction fibres, strands between sisters, intercellular bridges and midbodies.

        Returns polylines, their parameters, how many of them run underneath the cells, and dots.
        """
        t = self._tissue
        lines: list[tuple] = []        # points (5 x 2, world), half width, amplitude
        dots: list[tuple] = []
        u = np.linspace(0.0, 1.0, og.N_PTS)
        for b in scene["bodies"]:
            i = b["slot"]
            if i < 0 or (self._phase[i] == self.PHASE_FLATTENING and b["cell"] != self._slot_daughters[i, 0]):
                continue
            ph = int(self._phase[i])
            pair = self._slot_daughters[i]
            if ph == self.PHASE_FLATTENING:
                fp = float(self._flatten_prog[i])
                vis = 1.0 - _smootherstep(fp / 0.6)
                centres, radius = [(t.x[k], t.y[k]) for k in pair], t.r[pair]
                lines += self._tether_lines(i, centres, fp, u)
            else:
                vis = _smootherstep((float(self._round_prog[i]) - 0.25) / 0.55)
                g = b["g"]
                centres = [(g[bd.G_CX] + s * g[bd.G_D] * g[bd.G_AX], g[bd.G_CY] + s * g[bd.G_D] * g[bd.G_AY]) for s in (-1, 1)]
                radius = (g[bd.G_R1], g[bd.G_R2])
            if vis < 0.02:
                continue
            for ax, ay, curv, amp in self._fibres[i].tolist():
                k = 0 if math.hypot(centres[0][0] - ax, centres[0][1] - ay) <= math.hypot(centres[1][0] - ax, centres[1][1] - ay) else 1
                (cx, cy), r = centres[k], float(radius[k])
                dx, dy = ax - cx, ay - cy
                dist = math.hypot(dx, dy)
                show = vis * amp * _smootherstep((dist - r - 1.0) / 4.0)
                if show < 0.03:
                    continue
                f0 = r / dist
                q = f0 + (1.0 - f0) * u
                bow = curv * (1.0 - f0) * u * (1.0 - u)
                lines.append((np.column_stack([cx + dx * q - dy * bow, cy + dy * q + dx * bow]), 0.20, 0.10 * show))
                dots.append((ax, ay, 0.38, 0.05 * show, 0.5))     # its adhesion site

        below = len(lines)
        for br in self._bridges:
            course = self._bridge_path(br, u)
            if course is None:
                continue
            path, vis, cut = course
            mid = path[og.N_PTS // 2]
            R = br["R"]
            thin = 1.0 - 0.45 * _smootherstep(br["age"] / 40.0)
            half = 0.055 * R * thin
            dots.append((*mid, 0.075 * R, 0.15 * vis * (1.0 - cut), 0.5))      # midbody
            if cut < 0.001:
                lines.append((path, half, 0.085 * vis))
            else:
                # Cut beside the midbody: both stumps are reeled in
                far, near = (path[::-1], path) if br["keeper"] == 0 else (path, path[::-1])
                n = og.N_PTS
                stump = np.column_stack([np.interp(u * 0.45 * (1.0 - cut), np.linspace(0, 1, n), far[:, a]) for a in (0, 1)])
                other = np.column_stack([np.interp(u * 0.50 * (1.0 - 0.8 * cut), np.linspace(0, 1, n), near[:, a]) for a in (0, 1)])
                lines.append((stump, half, 0.085 * (1.0 - cut)))
                lines.append((other, half, 0.085 * (1.0 - cut)))
        for r in self._remnants:
            # It takes over from the midbody that has just been cut off
            show = _smootherstep(r["age"] / 9.0) * _smootherstep((self._REMNANT_LIFE - r["age"]) / 90.0)
            dots.append((r["x"], r["y"], 1.65 * r["size"], 0.19 * show, 0.4))
            dots.append((r["x"] + 1.1 * math.cos(r["phase"][0]), r["y"] + 1.1 * math.sin(r["phase"][0]), 0.8 * r["size"], 0.12 * show, 0.3))

        n = len(lines)
        pts = np.empty((n, og.N_PTS, 2), np.float32)
        par = np.empty((n, 3), np.float32)
        for k, (p, hw, amp) in enumerate(lines):
            pts[k] = (p - (ox, oy)) * scale
            par[k] = hw * scale, amp, -1.0
        d = np.array(dots, np.float32).reshape(-1, 5)
        table = np.column_stack([(d[:, 0] - ox) * scale, (d[:, 1] - oy) * scale, d[:, 2] * scale, d[:, 3], d[:, 4],
                                 np.full(len(d), -1.0)]).astype(np.float32)
        return pts, par, below, np.ascontiguousarray(table)

    def _tether_lines(self, i: int, centres: list, fp: float, u: np.ndarray) -> list[tuple]:
        """Membrane strands stretched across the gap between separating sisters until they snap."""
        (ax, ay), (bx, by) = centres
        dist = math.hypot(bx - ax, by - ay)
        if dist < 1.0:
            return []
        ex, ey = (bx - ax) / dist, (by - ay) / dist
        rad = min(0.5 * dist, float(self._tissue.r[self._slot_daughters[i]].mean())) - 1.0
        half = 0.5 * dist
        cx, cy = 0.5 * (ax + bx), 0.5 * (ay + by)
        w = 2.0 * u - 1.0
        out = []
        for ang_a, ang_b, snap, sag in self._tethers[i].tolist():
            vis = _smootherstep(fp / 0.12) * (1.0 - _smootherstep((fp - snap) / 0.10))
            if vis <= 0.02:
                continue
            s0, s1 = rad * math.cos(ang_a) - half, half - rad * math.cos(ang_b)
            q0, q1 = rad * math.sin(ang_a), rad * math.sin(ang_b)
            s = s0 + (s1 - s0) * u
            q = q0 + (q1 - q0) * u + sag * half * 0.4 * (1.0 - w * w)
            out.append((np.column_stack([cx + s * ex - q * ey, cy + s * ey + q * ex]), 0.22, 0.11 * vis))
        return out

    def _bridge_path(self, br: dict, u: np.ndarray):
        """Course of an intercellular bridge between the daughters' rims, visibility and cut."""
        t = self._tissue
        a, b = br["kids"]
        i = br["slot"]
        R = br["R"]
        if t.state[a] == ts.RESERVED:                       # still inside the mother
            d, _, shift = self._lobe_geometry(i)
            r1, r2 = self._lobe_radii(i)
            ex, ey = float(self._ax_x[i]), float(self._ax_y[i])
            cx, cy = self._mother_cx[i] + shift * ex, self._mother_cy[i] + shift * ey
            p, q = np.array([cx - d * ex, cy - d * ey]), np.array([cx + d * ex, cy + d * ey])
            ra, rb = 0.86 * r1, 0.86 * r2
        elif t.state[a] == ts.CELL and t.state[b] == ts.CELL:
            p, q = np.array([t.x[a], t.y[a]]), np.array([t.x[b], t.y[b]])
            ra, rb = (float(t.lift[c] * 0.86 * t.r_mit[c] + (1.0 - t.lift[c]) * 0.72 * t.r[c]) for c in (a, b))
        else:
            return None
        span = q - p
        dist = float(np.hypot(*span)) + 1e-6
        e = span / dist
        if ra + rb > dist - 1.0:
            ra = rb = 0.5 * (dist - 1.0)
        vis = _smootherstep(br["age"] / 10.0)
        cut = _smootherstep((br["age"] - br["cut"]) / 9.0)
        # The slack thread sways a little, and straightens as the daughters pull away
        sag = br["bend"] * R * (0.16 + 0.05 * math.sin(self._time / 7.0 + br["sway"][0])) * _smootherstep((br["age"] - 8.0) / 16.0)
        twist = 0.05 * R * math.sin(self._time / 11.0 + br["sway"][1]) * _smootherstep((br["age"] - 8.0) / 16.0)
        along = ra + (dist - ra - rb) * u
        side = sag * np.sin(math.pi * u) + twist * np.sin(2.0 * math.pi * u)
        path = p + along[:, None] * e + side[:, None] * np.array([-e[1], e[0]])
        return path, vis, cut

    # ──────────────────────────────────────────────────────────
    # Transmitted light
    # ──────────────────────────────────────────────────────────

    def _build_full_optical_fields(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> OpticalPathField:
        """Physical optical fields (OPD, absorption, scatter) of the whole viewport."""
        f32 = np.float32
        scene = self._monolayer_geometry(origin_x, origin_y, scale, H, W)
        focus = self._focus_offset()
        relative_blur = self._BLUR_PER_UM.get(self.current_objectiv, 0.1)
        org = self._tissue.organelles
        opd, own, edge = scene["opd"].copy(), scene["own"], scene["edge"]
        nuc, gran, nucl, chrom, specks, dark = (np.zeros((H, W), f32) for _ in range(6))

        host, ext, table, form, spots = self._hosts(scene)
        tf, tc, res = self._cytosol.still(scale)      # chromatin is far less mobile than the cytosol
        sh.stamp_nuclei(opd, nuc, own, origin_x, origin_y, scale, table, form, tf, tc, f32(res))
        og.stamp_nucleoli(nucl, own, table, spots, origin_x, origin_y, scale, focus, 2.2 * relative_blur)
        # Until the ring has closed both halves are one cell, whose organelles may lie across
        # the equator
        whole = own
        for b in scene["bodies"]:
            if b["slot"] >= 0 and self._phase[b["slot"]] == self.PHASE_INGRESSION:
                whole = own.copy() if whole is own else whole
                (x0, y0, x1, y1), (j, k) = b["box"], b["gids"]
                patch = whole[y0:y1, x0:x1]
                patch[patch == k] = j
                host[k, og.H_GID] = j
        view = origin_x, origin_y, scale, focus, relative_blur
        dots = og.place_vesicles(org.ves, org.jig, org.ves_new, org.ves_from, host, ext, *view)
        dots[:, 3] *= op.VESICLE_OPD
        og.stamp_dots(gran, whole, edge, dots)
        pts, par = og.place_mitochondria(org.mito, org.worm, org.mito_new, org.mito_from, host, ext, *view)
        par[:, 1] *= op.MITO_OPD
        no_beads = np.zeros((0, 3), f32)
        og.stamp_lines(gran, whole, edge, pts, par, no_beads, 0.0)

        for b in scene["bodies"]:
            s = b["spindle"]
            if s is None or s["vis"] < 0.01:
                continue
            i, g = b["slot"], b["g"]
            seg, wid = self._chromosomes.segments(
                i, s["R"], s["axis"], float(self._division_axis[i]), 0.92 * float(self._tissue.nuc_axes[self._slot_cell[i], 0]) * s["R"] * _FLAT_OVER_ROUND,
                float(self._nebd_age[i]), self._time, s["anaphase"], s["dch"], s["compact"])
            soft = 0.5 * self._blur_px(b["z"] - focus) + 0.16 * scale
            bd.stamp_chromosomes(chrom, own, np.array(b["gids"], np.int64), seg, wid, g[bd.G_CX], g[bd.G_CY],
                                 origin_x, origin_y, scale, soft, 0.26 * s["vis"])

        pts, par, below, knots = self._threads(scene, origin_x, origin_y, scale)
        taper = np.zeros((below, 3), f32)
        taper[:, 2] = 1e-6                    # not beaded, but thinning out towards both ends
        og.stamp_lines(specks, scene["flat"], edge, pts[:below], par[:below], taper, 0.35)
        og.stamp_lines(specks, own, edge, pts[below:], par[below:], no_beads, 1.0)
        og.stamp_dots(specks, own, edge, knots)
        # Debris sits well above the layer, where even weak objectives lose focus
        haze = 0.5 * relative_blur + 0.13
        og.stamp_lines(specks, own, edge, *self._litter.fibres(origin_x, origin_y, scale, focus, haze), 1.0)
        bright, absorbing = self._litter.dots(origin_x, origin_y, W / scale, H / scale, scale, focus, haze)
        bright[:, 3] *= 0.42
        og.stamp_dots(specks, own, edge, bright)
        absorbing[:, 3] *= 0.5
        og.stamp_dots(dark, own, edge, absorbing)

        absorb, scatter = np.empty((H, W), f32), np.empty((H, W), f32)
        op.compose(opd, scene["env"], nuc, own, edge, scene["tf"], scene["tc"], gran, nucl, chrom, scene["wall"],
                   specks, dark, absorb, scatter)
        scene.update(nucl=nucl, chrom=chrom, nuc=nuc)
        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=float(scale))

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space physical OpticalPathField for unified condenser optics."""
        return self._build_full_optical_fields(*self._fov_transform())

    def _illumination(self, mode: int, H: int, W: int) -> np.ndarray:
        """Fixed pattern of lamp, condenser and dust for the current objective."""
        key = (mode, int(self.current_objectiv), H, W)
        if key not in self._light_cache:
            self._light_cache[key] = self._light[mode]((H, W), key[1]).astype(np.float32)
        return self._light_cache[key]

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
        """Nomarski DIC image of the whole viewport (see :func:`.optics.nomarski`)."""
        field = self._build_full_optical_fields(origin_x, origin_y, scale, H, W)
        root = math.sqrt(max(scale, 0.25))
        opd = cv2.GaussianBlur(field.opd, (0, 0), self._PSF.get(self.current_objectiv, 0.6))
        # The weak broad term is the out-of-focus light from above / below the focal plane
        broad = cv2.GaussianBlur(opd, (0, 0), max(1.2, 1.6 * root))
        absorb = cv2.GaussianBlur(field.absorb, (0, 0), max(0.45, 0.42 * root))
        tie = 26.0 * float(np.tanh(self._focus_offset() / 3.0))
        img = op.nomarski(opd, broad, absorb, op.DIC_SHEAR * root, tie, self._illumination(0, H, W))
        return img.astype(np.uint8)

    def _render_myosin(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> np.ndarray:
        """Myosin-II-mRFP: belts and stress fibres of the layer, mitotic cortex, contractile ring."""
        f32 = np.float32
        scene = self._monolayer_geometry(origin_x, origin_y, scale, H, W)
        t, v = self._tissue, scene["view"]
        ids = v["ids"]
        expr = t.myosin[ids]
        flat = np.where(v["lobe"], 0.0, 1.0 - t.lift[ids])
        focus = self._focus_offset()
        # Blebbistatin takes myosin off the filaments: belts and fibres dim, the pool brightens
        tone = float(np.clip(self._contractility, 0.0, 1.0))
        sig = np.zeros((H, W), f32)
        belt = (20.0 + 24.0 * np.sin(np.pi * t.extrude[ids])) * expr * flat * (0.45 + 0.55 * tone)
        op.myosin_sheet(sig, scene["flat"], scene["edge"], scene["env"], scene["tf"], scene["tc"],
                        belt.astype(f32), ((12.0 + 4.0 * (1.0 - tone)) * expr * flat).astype(f32), f32(max(1.05, 0.8 / scale)))
        single = np.flatnonzero(~v["lobe"])
        weight = 19.0 * expr[single] * flat[single] ** 2 * (0.12 + 0.88 * tone)
        pts, par, beads = t.fibres.lines(ids[single], single.astype(np.float32), weight, origin_x, origin_y, scale)
        og.stamp_lines(sig, scene["flat"], scene["edge"], pts, par, beads, 0.0)
        sigma = self._blur_px(focus)
        if sigma >= 0.3:
            sig = fast_blur(sig, sigma)

        for b in scene["bodies"]:
            self._add_body_myosin(sig, b, scene, scale, tone)

        sig = cv2.GaussianBlur(sig, (0, 0), 1.15 * self._PSF.get(self.current_objectiv, 0.6))
        # Widefield out-of-focus haze, camera offset, soft full-well roll-off
        sig += f32(0.20) * fast_blur(sig, 4.4 * scale) + f32(0.10) * fast_blur(sig, 12.0 * scale)
        sig *= self._illumination(1, H, W)
        sig += f32(4.5)
        over = np.maximum(sig - f32(238.0), f32(0.0))
        sig = np.minimum(sig, f32(238.0)) + f32(16.0) * (f32(1.0) - np.exp(-over / f32(24.0)))
        return np.clip(sig, 0.0, 255.0).astype(np.uint8)

    def _add_body_myosin(self, sig: np.ndarray, b: dict, scene: dict, scale: float, tone: float) -> None:
        """Myosin of one raised body: cortex, equatorial band and ring."""
        t = self._tissue
        i, c, g = b["slot"], b["cell"], b["g"]
        lift = b["lift"]
        R = max(g[bd.G_R1], 1.0)
        cortex, pool, band, polar, width = 58.0, 15.0, 0.0, 0.0, 0.5 * R
        ring = ring_r = 0.0
        ring_w = 0.08 * R
        if c < 0:                          # dead cells: dim, diffuse autofluorescence
            u, expr = b["alive"], b["weight"]
            cortex, pool = (q * b["myosin"] * u + dead * (1.0 - u) for q, dead in ((cortex, 10.0), (pool, 26.0)))
        else:
            expr = float(t.myosin[c])
        if i >= 0 and self._phase[i] in (self.PHASE_INGRESSION, self.PHASE_ABSCISSION):
            R = float(self._R_equator[i])
            if self._phase[i] == self.PHASE_INGRESSION:
                f, p = self._ingression_progress(i)
                late = 0.0
            else:
                f, p = self._scission_frac, 1.0
                late = _smootherstep(float(self._scission_age[i]) / (0.5 * self._ABSCISSION_DUR))
            # Anaphase: the equator is enriched in a broad zone and the poles are cleared,
            # then the zone narrows into the ring
            focusing = _smootherstep(p / 0.32)
            band = 1.5 * _smootherstep(p / 0.10) * (1.0 - 0.8 * _smootherstep((p - 0.7) / 0.3)) * (1.0 - late)
            polar = 0.42 * _smootherstep(p / 0.15) * (1.0 - late)
            width = R * (0.62 - 0.30 * focusing)
            peak = self._myosin_peak_frac
            env = (1.0 - f) / max(1.0 - peak, 1e-6) if f > peak else f / max(peak, 1e-6)
            ring = (80.0 + 185.0 * _clip01(env)) * _smootherstep(p / 0.26) * (1.0 - late) * (0.35 + 0.65 * tone)
            ring_r = max(f * R, 0.8)
            ring_w = max(1.15, R * (0.066 + 0.24 * (1.0 - focusing)))
        elif i >= 0 and self._phase[i] == self.PHASE_FLATTENING:
            cortex -= 10.0 * _smootherstep(float(self._flatten_prog[i]) / 0.3)
        x0, y0, x1, y1 = b["box"]
        patch = np.empty((y1 - y0, x1 - x0), np.float32)
        tilt = float(self._ring_tilt[i]) if i >= 0 else 0.1
        bd.body_myosin(patch, b["sdf"], x0, y0, *b["at"], g, cortex * (0.5 + 0.5 * tone), pool, lift, band, polar, width,
                       ring, ring_r, ring_w, tilt, scene["tf"], scene["tc"])
        if b["sigma"] >= 0.3:
            patch = fast_blur(patch, b["sigma"])
        sig[y0:y1, x0:x1] += np.float32(expr) * patch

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
