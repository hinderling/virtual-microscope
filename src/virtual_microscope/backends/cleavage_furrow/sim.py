"""CleavageFurrowSim — actomyosin contractile-ring cytokinesis backend.

Simulates ~12 dividing cells in a 512x512 world.  Each cell is at
*anaphase + 1 frame* on initialisation: an equatorial contractile ring
of actin/myosin II has just nucleated and begins to constrict, driving
the cleavage furrow inward.  Ring radius shrinks at a per-cell rate
(~0.3 px/step at default temperature, modelling ~2-4 um/min ingression
per Mabuchi 1994 sea-urchin live; Carvalho 2009 C. elegans embryo).

Channels:
  - mode 0 (brightfield):    phase-contrast live-cell imaging — organic
                              dumbbell / figure-8 dividing cells with 3D
                              optical thickness domes, bright refractive
                              phase halos, dark cortical rims, granular
                              cytoplasm, reforming daughter nuclei /
                              central spindle clearing, and late midbody
  - mode 1 (myosin-mRFP):    widefield/confocal fluorescence — faint
                              cortical myosin-II rim + bright, slightly
                              beaded/filamentous 3D contractile ring at
                              the cleavage furrow waist whose intensity
                              peaks mid-ingression then fades at scission
                              (Schroeder 1968)

Active control:
  - Perfusion=Drug   (state 4) = blebbistatin (myosin II inhibitor)
                                  -> ingression_rate -> 0 (Straight 2003)
  - Perfusion=Drug_B (state 5) = Y-27632       (ROCK inhibitor)
                                  -> ingression_rate scaled to 0.5x
                                  (slowed but not abolished; Kosako 2000)
  - Perfusion=Wash             -> recovery (rate restored)
  - Temperature                -> Q10 = 2.3 on rate, ref 20 deg C
                                  (mesophilic actomyosin)

Workflow class: ring-closure kinetics — measure
  - ingression rate (px/step) from per-cell ring-radius timeseries
  - time-to-scission (steps) per cell
  - drug response (% rate reduction under Drug or Drug_B)

References:
  Mabuchi 1994 J Cell Sci 107:1853 (sea urchin live).
  Carvalho et al. 2009 Cell 137:926 (C. elegans P0 furrow).
  Straight et al. 2003 Science 299:1743 (blebbistatin).
  Kosako et al. 2000 Oncogene 19:6059 (Y-27632 / ROCK).
  Schroeder 1968 J Cell Biol 38:79 (myosin band peak intensity).
  Wu & Pollard 2005 Science 310:310 (ring-closure kinetics).
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


# ── Fast pyramid Gaussian blur & module-level texture cache ───────────────────

_TEX_WORLD_PX = 128.0        # periodic tile side in world pixels
_TEX_BASE_RES = 3.0          # base generation resolution (px per world px)
_BASE_TILES: tuple[np.ndarray, np.ndarray] | None = None
_SCALED_TILES: dict[float, tuple[np.ndarray, np.ndarray]] = {}


def _fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur of a float32 image; O(N) for any sigma via pyramid."""
    if sigma <= 0.3:
        return img
    if sigma < 3.5:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape
    k = 1 << int(np.log2(sigma / 2.0))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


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

        # Fine cytoplasmic granules (~0.48 world px) & medium vesicles (~1.5 world px)
        _BASE_TILES = (_make_tile(0.48), _make_tile(1.5))

    key = round(float(scale), 3)
    pair = _SCALED_TILES.get(key)
    if pair is None:
        n_out = max(16, int(round(_TEX_WORLD_PX * scale)))
        interp = cv2.INTER_AREA if scale < _TEX_BASE_RES else cv2.INTER_LINEAR
        fine = cv2.resize(_BASE_TILES[0], (n_out, n_out), interpolation=interp)
        coarse = cv2.resize(_BASE_TILES[1], (n_out, n_out), interpolation=interp)
        pair = (fine.astype(np.float32), coarse.astype(np.float32))
        _SCALED_TILES[key] = pair
    return pair


class CleavageFurrowSim(SimBase):
    """Dividing cells with actomyosin contractile ring + ingressing furrow."""

    # Frame-driven (NOT wall-clock-driven) — same fix pattern as
    # pollen_tube (51b277a) and yeast (a3e72c4). Agent reported ch655
    # cleavage_furrow frozen with all cells already completed
    # cytokinesis: at 10 ticks/sec with 0.3 px/step ingression, rings
    # shrink to scission in ~6 wall-clock seconds. Long queue-wait
    # between serve and connect leaves the agent looking at a static
    # post-cytokinesis world (myosin rings == 0 because
    # _has_completed; BF dumbbells fully separated).
    # ``continuous=False`` keeps engine off; ``auto_step=True``
    # advances one sim-step per snap.
    continuous = False
    _default_temperature = 20.0

    # Phase-contrast optical parameters (neutral mid-gray background so both
    # dark cortical rims / granules and bright refractive halos have full range)
    _PHASE_BG = 148.0
    _PHASE_THICK = 18.0
    _PHASE_CORTEX = 45.0
    _PHASE_HALO = 152.0
    _PHASE_GRANULE = 26.0
    _PHASE_MOTTLE = 9.5
    _PHASE_NUC_LIGHT = 19.0
    _PHASE_NUC_RIM = 14.0
    _PHASE_NUCLEOLUS = 22.0
    _PHASE_SPINDLE = 10.0
    _PHASE_MIDBODY = 58.0
    _HALO_WORLD_PX = 1.9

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
        ring_initial_fraction: float = 0.95,    # ring_radius = 0.95 * R_equator at start
        scission_fraction: float = 0.10,        # ring < 10% R_equator -> complete
        myosin_peak_fraction: float = 0.50,     # ring at ~50% R_equator -> brightest
        asymmetry_jitter_px: float = 1.5,       # ring-center offset from cell center
        q10: float = 2.3,
        ref_temperature_c: float = 20.0,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("Electra1(402/454)", "CYAN"): 0,         # brightfield
                ("mScarlet3(569/582)", "ORANGE"): 1,      # myosin-mRFP
            },
        )

        self.n_cells = n_cells
        self._step_count = 0
        self._scission_frac = scission_fraction
        self._myosin_peak_frac = myosin_peak_fraction
        self._q10 = q10
        self._ref_T = ref_temperature_c

        # ── Place mother cells without overlap (Poisson-disk-ish) ──
        margin = 32
        radii = self.rng.uniform(*cell_radius_range_px, n_cells)
        centres = []
        attempts = 0
        max_attempts = 5000
        while len(centres) < n_cells and attempts < max_attempts:
            cx = self.rng.uniform(margin, world_size - margin)
            cy = self.rng.uniform(margin, world_size - margin)
            r = radii[len(centres)]
            ok = True
            for (px, py, pr) in centres:
                if (cx - px) ** 2 + (cy - py) ** 2 < (r + pr + 6) ** 2:
                    ok = False
                    break
            if ok:
                centres.append((cx, cy, r))
            attempts += 1
        if len(centres) < n_cells:
            # Fallback: keep what we have, drop extras to avoid overlap.
            self.n_cells = n_cells = len(centres)
        self._mother_cx = np.array([c[0] for c in centres])
        self._mother_cy = np.array([c[1] for c in centres])
        self._R_equator = np.array([c[2] for c in centres])

        # ── Per-cell division axis (random orientation) ──
        self._division_axis = self.rng.uniform(0, np.pi, n_cells)
        self._ax_x = np.cos(self._division_axis).astype(np.float32)
        self._ax_y = np.sin(self._division_axis).astype(np.float32)
        # Ring-center offset along axis (mild asymmetry)
        self._asymmetry = self.rng.uniform(
            -asymmetry_jitter_px, asymmetry_jitter_px, n_cells
        )

        # ── Per-cell ingression rate ──
        self._baseline_rate = self.rng.normal(
            base_ingression_rate_px, ingression_rate_jitter, n_cells
        ).clip(0.05, base_ingression_rate_px * 2.0)
        self._effective_rate = self._baseline_rate.copy()

        # ── Ring state ──
        self._ring_radius = self._R_equator * ring_initial_fraction
        self._has_completed = np.zeros(n_cells, dtype=bool)

        # ── Drug state ──
        self._drug_label = "Off"
        self._drug_scale = 1.0   # mult applied to baseline_rate

        # ── Dedicated visual-appearance RNG (preserves physics RNG stream) ──
        vis_rng = np.random.default_rng(int(seed) * 10007 + 99991)
        # Per-cell myosin-mRFP expression variation (lognormal, clipped cleanly)
        self._myosin_expr = np.clip(
            np.exp(vis_rng.normal(0.0, 0.16, n_cells)), 0.72, 1.32
        ).astype(np.float32)
        # Precomputed trig-free Chebyshev wobble coeffs for 2nd & 3rd harmonics
        a2 = vis_rng.uniform(0.012, 0.025, (n_cells, 2))
        p2 = vis_rng.uniform(0.0, 2.0 * np.pi, (n_cells, 2))
        a3 = vis_rng.uniform(0.008, 0.017, (n_cells, 2))
        p3 = vis_rng.uniform(0.0, 2.0 * np.pi, (n_cells, 2))
        self._w_c2 = (a2 * np.cos(p2)).astype(np.float32)
        self._w_s2 = (a2 * np.sin(p2)).astype(np.float32)
        self._w_c3 = (a3 * np.cos(p3)).astype(np.float32)
        self._w_s3 = (a3 * np.sin(p3)).astype(np.float32)
        # Per-cell texture tile offsets (fraction of tile)
        self._tex_off = vis_rng.uniform(0.0, 1.0, (n_cells, 2)).astype(np.float32)
        # Per-cell 3D ring tilt & filamentous beading parameters
        self._ring_tilt = vis_rng.uniform(0.06, 0.14, n_cells).astype(np.float32)
        self._bead_f1 = vis_rng.uniform(0.60, 1.00, n_cells).astype(np.float32)
        self._bead_p1 = vis_rng.uniform(0.0, 2.0 * np.pi, n_cells).astype(np.float32)
        self._bead_f2 = vis_rng.uniform(1.25, 1.85, n_cells).astype(np.float32)
        self._bead_p2 = vis_rng.uniform(0.0, 2.0 * np.pi, n_cells).astype(np.float32)
        # Off-center nucleolus offsets inside each daughter nucleus
        self._nucleolus_off = vis_rng.uniform(-0.28, 0.28, (n_cells, 2, 2)).astype(np.float32)
        # Subtle static substrate debris in phase-contrast (x, y, radius, amp)
        n_debris = 30
        self._debris = np.column_stack([
            vis_rng.uniform(10.0, world_size - 10.0, n_debris),
            vis_rng.uniform(10.0, world_size - 10.0, n_debris),
            vis_rng.uniform(0.35, 0.90, n_debris),
            vis_rng.uniform(0.45, 0.95, n_debris),
        ]).astype(np.float32)
        # Off-center illumination vignette hotspot + caches
        self._vig_center = (
            float(vis_rng.uniform(-0.18, 0.18)),
            float(vis_rng.uniform(-0.18, 0.18)),
        )
        self._vignette_cache: dict[tuple[int, int, float], np.ndarray] = {}
        self._debris_cache: tuple[tuple, np.ndarray, np.ndarray] | None = None

        # ── Optical pipelines ──
        # Use fast read_std post-PSF camera noise (with subtle shot noise on
        # myosin applied in-renderer) to avoid slow float64 rng.poisson while
        # keeping authentic crisp pixel-level sensor grain and zero banding.
        self._pipeline[0] = OpticalPipeline(
            psf_sigma=0.60,
            noise={"read_std": 2.4},
            rng_seed=seed,
        )
        self._pipeline[1] = OpticalPipeline(
            psf_sigma=0.85,
            noise={"read_std": 2.0},
            rng_seed=seed + 1,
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
        """Q10 scaling on ring closure rate."""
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
        # Cells that haven't completed contract their ring
        active = ~self._has_completed
        # Ring radius decreases by effective rate per step (no retraction)
        delta = self._effective_rate * dt
        self._ring_radius = np.where(
            active,
            np.maximum(self._ring_radius - delta, 0.0),
            self._ring_radius,
        )
        # Mark completion when ring < scission_fraction * R_equator
        self._has_completed |= (
            self._ring_radius < self._scission_frac * self._R_equator
        )

        self._step_count += 1
        self._time += dt

    # ──────────────────────────────────────────────────────────
    # Direct viewport rendering helpers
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

    def _vignette_map(self, h: int, w: int, strength: float) -> np.ndarray:
        """Cached off-center radial illumination fall-off map."""
        key = (h, w, strength)
        v = self._vignette_cache.get(key)
        if v is None:
            cx, cy = self._vig_center
            yy = (np.arange(h, dtype=np.float32) - h * 0.5) / (h * 0.5) - cy
            xx = (np.arange(w, dtype=np.float32) - w * 0.5) / (w * 0.5) - cx
            r2 = yy[:, None] ** 2 + xx[None, :] ** 2
            v = np.clip(1.0 - strength * r2, 0.78, 1.04).astype(np.float32)
            self._vignette_cache[key] = v
        return v

    def _debris_layers(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cached (bf_base, extra_base) substrate debris layers for current FOV."""
        key = (round(origin_x, 3), round(origin_y, 3), round(scale, 4), H, W)
        if self._debris_cache is not None and self._debris_cache[0] == key:
            return self._debris_cache[1], self._debris_cache[2]

        bf_base = np.full((H, W), self._PHASE_BG, dtype=np.float32)
        extra_base = np.zeros((H, W), dtype=np.float32)
        dbr = np.zeros((H, W), dtype=np.float32)
        has_dbr = False
        for dx, dy, dr, amp in self._debris:
            px = (dx - origin_x) * scale
            py = (dy - origin_y) * scale
            rp = dr * scale
            if -rp - 2.0 < px < W + rp + 2.0 and -rp - 2.0 < py < H + rp + 2.0 and rp >= 0.3:
                cv2.circle(
                    dbr,
                    (int(round(px * 4.0)), int(round(py * 4.0))),
                    max(1, int(round(rp * 4.0))),
                    float(amp),
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
                has_dbr = True
        if has_dbr:
            dbr_s = _fast_blur(dbr, max(0.35, 0.35 * scale))
            bf_base -= 16.0 * dbr_s
            extra_base += 0.22 * dbr_s
        self._debris_cache = (key, bf_base, extra_base)
        return bf_base, extra_base

    def _cell_lobe_params(self, i: int) -> tuple[float, float, float, float, float, bool]:
        """Compute smooth dumbbell geometry parameters for cell ``i``."""
        R = float(self._R_equator[i])
        rr = float(self._ring_radius[i])
        completed = bool(self._has_completed[i])
        if completed:
            return R, 0.0, 0.74 * R, 0.85 * R, 0.0, True

        f = float(np.clip(rr / max(R, 1e-6), 0.0, 1.0))
        prog = 1.0 - f
        r_L = R * (0.74 + 0.26 * (f ** 1.8))
        d_min = float(np.sqrt(max(0.0, r_L * r_L - rr * rr)))
        d_pad = R * (0.045 + 0.065 * float(np.sin(np.pi * prog)) + 0.015 * prog)
        d = d_min + d_pad
        k = 4.0 * max(0.0, float(np.hypot(d, rr)) - r_L)
        return R, rr, r_L, d, k, False

    def _cell_local_fields(
        self,
        i: int,
        origin_x: float,
        origin_y: float,
        scale: float,
        H: int,
        W: int,
        tile_fine: np.ndarray,
        tile_coarse: np.ndarray,
        need_bf_internals: bool,
    ):
        """Evaluate local tight-AABB SDF, 3D thickness dome, nuclei, and
        textures for cell ``i`` directly in camera pixels (float32, trig-free)."""
        R, rr, r_L, d, k, completed = self._cell_lobe_params(i)
        cx = float(self._mother_cx[i])
        cy = float(self._mother_cy[i])
        ax_x = float(self._ax_x[i])
        ax_y = float(self._ax_y[i])
        eq_x = -ax_y
        eq_y = ax_x
        asym = float(self._asymmetry[i])

        # Tight oriented bounding box projected onto world X/Y
        furrow_x = cx + asym * ax_x
        furrow_y = cy + asym * ax_y
        half_len = d + r_L + 3.0
        half_wid = r_L + 3.0
        hx = half_len * abs(ax_x) + half_wid * abs(eq_x)
        hy = half_len * abs(ax_y) + half_wid * abs(eq_y)

        px_f = (furrow_x - origin_x) * scale
        py_f = (furrow_y - origin_y) * scale
        x0 = max(0, int(np.floor(px_f - hx * scale - 1.0)))
        y0 = max(0, int(np.floor(py_f - hy * scale - 1.0)))
        x1 = min(W, int(np.ceil(px_f + hx * scale + 1.0)))
        y1 = min(H, int(np.ceil(py_f + hy * scale + 1.0)))
        if x1 <= x0 or y1 <= y0:
            return None

        # Local world offsets relative to furrow centre (s_rel = 0 at furrow plane)
        inv_s = np.float32(1.0 / scale)
        wx = (np.arange(x0, x1, dtype=np.float32) + np.float32(0.5)) * inv_s + np.float32(origin_x - furrow_x)
        wy = (np.arange(y0, y1, dtype=np.float32) + np.float32(0.5)) * inv_s + np.float32(origin_y - furrow_y)

        ax_xf, ax_yf = np.float32(ax_x), np.float32(ax_y)
        eq_xf, eq_yf = np.float32(eq_x), np.float32(eq_y)
        s_rel = wx[None, :] * ax_xf + wy[:, None] * ax_yf
        t = wx[None, :] * eq_xf + wy[:, None] * eq_yf
        t2 = t * t

        df = np.float32(d)
        rLf = np.float32(r_L)
        s1 = s_rel + df
        s2 = s_rel - df
        r1 = np.sqrt(s1 * s1 + t2 + np.float32(1e-6))
        r2 = np.sqrt(s2 * s2 + t2 + np.float32(1e-6))
        inv_r1 = np.float32(1.0) / r1
        inv_r2 = np.float32(1.0) / r2

        # Trig-free Chebyshev 2nd & 3rd harmonic organic wobble (damped at furrow)
        s_rel2 = s_rel * s_rel
        damp = (rLf * s_rel2) / (s_rel2 + np.float32((0.28 * R) ** 2))
        u1 = s1 * inv_r1
        v1 = t * inv_r1
        u1_2 = u1 * u1
        v1_2 = v1 * v1
        w1 = (
            self._w_c2[i, 0] * (u1_2 - v1_2)
            - self._w_s2[i, 0] * (np.float32(2.0) * u1 * v1)
            + self._w_c3[i, 0] * (u1 * (np.float32(4.0) * u1_2 - np.float32(3.0)))
            - self._w_s3[i, 0] * (v1 * (np.float32(3.0) - np.float32(4.0) * v1_2))
        ) * damp

        u2 = s2 * inv_r2
        v2 = t * inv_r2
        u2_2 = u2 * u2
        v2_2 = v2 * v2
        w2 = (
            self._w_c2[i, 1] * (u2_2 - v2_2)
            - self._w_s2[i, 1] * (np.float32(2.0) * u2 * v2)
            + self._w_c3[i, 1] * (u2 * (np.float32(4.0) * u2_2 - np.float32(3.0)))
            - self._w_s3[i, 1] * (v2 * (np.float32(3.0) - np.float32(4.0) * v2_2))
        ) * damp

        d1 = r1 - (rLf + w1)
        d2 = r2 - (rLf + w2)

        if completed or k <= 1e-4:
            sdf_e = np.minimum(d1, d2)
        else:
            kf = np.float32(k)
            h = np.clip(
                np.float32(0.5) + np.float32(0.5 / k) * (d2 - d1),
                np.float32(0.0), np.float32(1.0),
            )
            omh = np.float32(1.0) - h
            sdf_raw = d2 * omh + d1 * h - kf * h * omh
            # Envelope-theorem unit gradient normalization for crisp narrow bridges
            gs = h * u1 + omh * u2
            gt = h * v1 + omh * v2
            gnorm = np.sqrt(gs * gs + gt * gt)
            min_gnorm = np.float32(max(0.14, rr / max(d + r_L, 1.0)))
            sdf_e = sdf_raw / np.maximum(gnorm, min_gnorm)

        # Sub-pixel AA mask and exact 3D spherical dome optical thickness T
        mask = np.clip(
            np.float32(0.5) - sdf_e * np.float32(scale),
            np.float32(0.0), np.float32(1.0),
        )
        u_depth = np.clip(-sdf_e * np.float32(1.0 / max(r_L, 1.0)), np.float32(0.0), np.float32(1.0))
        T = np.sqrt(np.maximum(np.float32(0.0), u_depth * (np.float32(2.0) - u_depth))) * mask

        # Reforming daughter nuclei (squared distances -> no extra hypot)
        f = 0.0 if completed else float(np.clip(rr / max(R, 1e-6), 0.0, 1.0))
        prog = 1.0 - f
        d_nuc = np.float32(max(0.32 * R, 0.90 * d))
        r_nuc = (0.31 + 0.09 * prog) * r_L
        inv_rn_s2 = np.float32(1.0 / ((r_nuc * (0.80 + 0.20 * prog)) ** 2))
        inv_rn_t2 = np.float32(1.0 / (r_nuc * r_nuc))
        nuc_vis = np.float32(0.42 + 0.58 * prog)

        t_rn2 = t2 * inv_rn_t2
        rn1_2 = (s_rel + d_nuc) ** 2 * inv_rn_s2 + t_rn2
        rn2_2 = (s_rel - d_nuc) ** 2 * inv_rn_s2 + t_rn2
        rn2 = np.minimum(rn1_2, rn2_2)
        nuc_mask = np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - rn2)) * (mask * nuc_vis)

        if need_bf_internals:
            # Thin nuclear envelope rim around rn2 ≈ 0.92 (compact algebraic peak)
            d_rim = rn2 - np.float32(0.92)
            rim_u = np.maximum(np.float32(0.0), np.float32(1.0) - d_rim * d_rim * np.float32(6.5))
            nuc_rim = (rim_u * rim_u) * (mask * nuc_vis)
            # Reforming nucleoli inside each daughter nucleus
            n1_s = np.float32(-float(d_nuc) + float(self._nucleolus_off[i, 0, 0]) * r_nuc)
            n1_t = np.float32(float(self._nucleolus_off[i, 0, 1]) * r_nuc)
            n2_s = np.float32(float(d_nuc) + float(self._nucleolus_off[i, 1, 0]) * r_nuc)
            n2_t = np.float32(float(self._nucleolus_off[i, 1, 1]) * r_nuc)
            inv_rnl2 = np.float32(0.35 / (max(1.05, 0.22 * r_nuc) ** 2))
            nl_u = np.maximum(
                np.float32(0.0),
                np.float32(1.0) - np.minimum(
                    (s_rel - n1_s) ** 2 + (t - n1_t) ** 2,
                    (s_rel - n2_s) ** 2 + (t - n2_t) ** 2,
                ) * inv_rnl2,
            )
            nucleoli = (nl_u * nl_u) * (mask * np.float32(0.35 + 0.65 * prog))
        else:
            nuc_rim = None
            nucleoli = None

        # Periodic cytoplasmic texture anchored to mother centre
        n_tile = tile_fine.shape[0]
        px_m = int(round((cx - origin_x) * scale))
        py_m = int(round((cy - origin_y) * scale))
        ox = int(self._tex_off[i, 0] * n_tile)
        oy = int(self._tex_off[i, 1] * n_tile)
        ix = (np.arange(x0, x1) - px_m + ox) % n_tile
        iy = (np.arange(y0, y1) - py_m + oy) % n_tile
        tex_f = tile_fine[iy[:, None], ix[None, :]]
        tex_c = tile_coarse[iy[:, None], ix[None, :]]

        return (
            x0, y0, x1, y1,
            s_rel, t, t2, sdf_e, mask, T,
            nuc_mask, nuc_rim, nucleoli,
            tex_f, tex_c,
            R, rr, r_L, d, f, completed,
        )

    # ──────────────────────────────────────────────────────────
    # Rendering
    # ──────────────────────────────────────────────────────────

    def _render_for_mode(self, mode: int) -> np.ndarray:
        origin_x, origin_y, scale, H, W = self._fov_transform()
        if mode == 0:
            return self._render_bf(origin_x, origin_y, scale, H, W)
        return self._render_myosin(origin_x, origin_y, scale, H, W)

    def _render_bf(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> np.ndarray:
        """Phase-contrast brightfield rendering of dividing cells."""
        bf_base, extra_base = self._debris_layers(origin_x, origin_y, scale, H, W)
        img = bf_base.copy()
        extra = extra_base.copy()
        tile_fine, tile_coarse = _get_texture_tiles(scale)

        for i in range(self.n_cells):
            fields = self._cell_local_fields(
                i, origin_x, origin_y, scale, H, W,
                tile_fine, tile_coarse, need_bf_internals=True,
            )
            if fields is None:
                continue
            (
                x0, y0, x1, y1,
                s_rel, t, t2, sdf_e, mask, T,
                nuc_mask, nuc_rim, nucleoli,
                tex_f, tex_c,
                R, rr, r_L, d, f, completed,
            ) = fields

            # Crisp thin dark phase-dense cortical rim right inside plasma membrane
            inv_wc = np.float32(1.0 / max(0.85, 0.048 * R))
            c_arg = (np.maximum(np.float32(0.0), -sdf_e) - np.float32(0.35)) * inv_wc
            c_u = np.maximum(np.float32(0.0), np.float32(1.0) - np.float32(0.38) * (c_arg * c_arg))
            cortex = mask * (c_u * c_u)

            # Central mitotic spindle clearing & delicate microtubule striations
            if (not completed) and f > 0.08:
                d_sp = np.float32(max(0.30 * R, 0.85 * d))
                w_sp = np.float32(max(2.0, 0.50 * rr))
                s_sp = np.maximum(np.float32(0.0), np.float32(1.0) - (s_rel / d_sp) ** 2)
                t_sp = np.maximum(np.float32(0.0), np.float32(1.0) - t2 / (w_sp * w_sp))
                spindle_mask = (s_sp * s_sp) * (t_sp * t_sp) * mask
                spindle_str = spindle_mask * np.cos(t * np.float32(2.2) + self._bead_p1[i])
            else:
                spindle_mask = np.float32(0.0)
                spindle_str = np.float32(0.0)

            clear_zone = np.minimum(
                np.float32(0.86),
                np.float32(0.76) * nuc_mask + np.float32(0.42) * spindle_mask,
            )
            granules = (
                np.float32(0.68) * np.maximum(np.float32(0.0), tex_f - np.float32(0.50))
                + np.float32(0.50) * np.maximum(np.float32(0.0), tex_c - np.float32(0.68))
            ) * T * (np.float32(1.0) - clear_zone)
            mottle = (
                (np.float32(0.58) * tex_f + np.float32(0.42) * tex_c)
                * T * (np.float32(1.0) - np.float32(0.50) * nuc_mask)
            )

            # Compose local phase-contrast signal
            delta = (
                np.float32(-self._PHASE_THICK) * (np.float32(0.42) * mask + np.float32(0.58) * T)
                - np.float32(self._PHASE_CORTEX) * cortex
                + np.float32(self._PHASE_NUC_LIGHT) * nuc_mask
                - np.float32(self._PHASE_NUC_RIM) * nuc_rim
                - np.float32(self._PHASE_NUCLEOLUS) * nucleoli
                + np.float32(self._PHASE_SPINDLE) * spindle_mask
                - np.float32(3.5) * spindle_str
                - np.float32(self._PHASE_GRANULE) * granules
                - np.float32(self._PHASE_MOTTLE) * mottle
            )

            # Dark phase-dense midbody (Flemming body) in late cytokinesis / bridge
            if (not completed) and f < 0.36:
                mb_strength = np.float32(min(1.0, (0.36 - f) / 0.24) * self._PHASE_MIDBODY)
                inv_mbs2 = np.float32(1.0 / (max(1.0, 0.065 * R) ** 2))
                inv_mbt2 = np.float32(1.0 / (max(1.2, 0.82 * rr) ** 2))
                delta -= mb_strength * np.exp(-(s_rel * s_rel * inv_mbs2 + t2 * inv_mbt2)) * mask
            elif completed:
                inv_mb2 = np.float32(1.0 / (max(1.0, 0.055 * R) ** 2))
                delta -= np.float32(0.32 * self._PHASE_MIDBODY) * np.exp(-(s_rel * s_rel + t2) * inv_mb2)

            img[y0:y1, x0:x1] += delta

            # Optical path length field for bright refractive phase halo
            cell_extra = np.float32(0.50) * mask + np.float32(0.55) * T
            np.maximum(extra[y0:y1, x0:x1], cell_extra, out=extra[y0:y1, x0:x1])

        # Bright refractive phase-contrast halo from blur(extra) - extra
        halo_diff = _fast_blur(extra, self._HALO_WORLD_PX * scale) - extra
        img += np.float32(self._PHASE_HALO) * np.maximum(np.float32(0.0), halo_diff)
        img -= np.float32(24.0) * np.maximum(np.float32(0.0), -halo_diff)

        # Subtle off-center Köhler illumination vignetting
        img *= self._vignette_map(H, W, strength=0.04)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def _render_myosin(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> np.ndarray:
        """Myosin-II-mRFP fluorescence: faint cortical rim + bright beaded 3D ring."""
        sig = np.zeros((H, W), dtype=np.float32)
        tile_fine, tile_coarse = _get_texture_tiles(scale)

        for i in range(self.n_cells):
            fields = self._cell_local_fields(
                i, origin_x, origin_y, scale, H, W,
                tile_fine, tile_coarse, need_bf_internals=False,
            )
            if fields is None:
                continue
            (
                x0, y0, x1, y1,
                s_rel, t, t2, sdf_e, mask, T,
                nuc_mask, _nuc_rim, _nucleoli,
                tex_f, tex_c,
                R, rr, r_L, d, f, completed,
            ) = fields

            expr = np.float32(self._myosin_expr[i])

            # 1. Faint, crisp cortical myosin-II rim wrapping the dividing cortex
            inv_wc = np.float32(1.0 / max(0.85, 0.042 * R))
            c_arg = (sdf_e + np.float32(0.35)) * inv_wc
            c_u = np.maximum(np.float32(0.0), np.float32(1.0) - np.float32(0.38) * (c_arg * c_arg))
            cort = c_u * c_u
            cort_tex = np.clip(
                np.float32(0.76) + np.float32(0.28) * tex_f + np.float32(0.18) * tex_c,
                np.float32(0.35), np.float32(1.65),
            )
            cyto_tex = np.clip(
                np.float32(0.85) + np.float32(0.26) * tex_c,
                np.float32(0.45), np.float32(1.45),
            )

            if completed:
                # Post-scission: dim cortical myosin on daughters, NO contractile ring
                cell_sig = (
                    (np.float32(16.0) * expr) * cort * cort_tex
                    + (np.float32(4.2) * expr) * T * (np.float32(1.0) - np.float32(0.55) * nuc_mask) * cyto_tex
                )
            else:
                inv_sh2 = np.float32(0.38 / ((0.38 * R) ** 2))
                sh_u = np.maximum(np.float32(0.0), np.float32(1.0) - s_rel * s_rel * inv_sh2)
                shoulder = np.float32(1.0) + np.float32(0.55 * (1.0 - 0.45 * f)) * (sh_u * sh_u)
                cell_sig = (
                    (np.float32(28.0) * expr) * cort * shoulder * cort_tex
                    + (np.float32(7.0) * expr) * T * (np.float32(1.0) - np.float32(0.60) * nuc_mask) * cyto_tex
                )

                # 2. Bright, slightly beaded/filamentous 3D contractile ring at waist
                if rr >= 0.8:
                    peak_frac = self._myosin_peak_frac
                    if f >= 1.0:
                        envelope = 0.0
                    elif f > peak_frac:
                        envelope = (1.0 - f) / max(1.0 - peak_frac, 1e-6)
                    else:
                        envelope = f / max(peak_frac, 1e-6)
                    envelope = float(np.clip(envelope, 0.0, 1.0))
                    ring_amp = np.float32((72.0 + 168.0 * envelope) * float(expr))

                    inv_rr = np.float32(1.0 / max(rr, 0.5))
                    u_c = np.clip(t * inv_rr, np.float32(-0.995), np.float32(0.995))
                    u_c2 = u_c * u_c
                    # Subtle 3D tilted-ring projection (front + dimmer back arc)
                    tilt_amp = np.float32(float(self._ring_tilt[i]) * rr)
                    arc_s = tilt_amp * np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - u_c2))
                    inv_sig2 = np.float32(1.0 / (max(1.0, 0.062 * R) ** 2))
                    ds_f = s_rel - arc_s
                    ds_b = s_rel + arc_s
                    ring_s = (
                        np.float32(0.65) * np.exp(-(ds_f * ds_f) * inv_sig2)
                        + np.float32(0.39) * np.exp(-(ds_b * ds_b) * inv_sig2)
                    )
                    # Smooth algebraic tip cutoff at |t| = rr
                    inv_tw = np.float32(1.0 / max(1.3, 1.1 / scale))
                    tip_u = np.clip(
                        np.float32(0.5) - (np.abs(t) - np.float32(rr)) * inv_tw,
                        np.float32(0.0), np.float32(1.0),
                    )
                    tip_mask = tip_u * tip_u * (np.float32(3.0) - np.float32(2.0) * tip_u)
                    # 3D tangent limb-brightening at the two furrow tips
                    limb = np.float32(0.84) + np.float32(0.38) * (u_c2 * u_c2)
                    # Actomyosin filamentous beading along the contractile ring
                    bead = np.clip(
                        np.float32(0.86)
                        + np.float32(0.15) * np.sin(t * self._bead_f1[i] + self._bead_p1[i])
                        + np.float32(0.10) * np.cos(t * self._bead_f2[i] + self._bead_p2[i])
                        + np.float32(0.16) * tex_f,
                        np.float32(0.55), np.float32(1.45),
                    )
                    cell_sig = cell_sig + ring_amp * ring_s * tip_mask * limb * bead

            sig[y0:y1, x0:x1] += cell_sig

        # Subtle widefield out-of-focus glow around bright contractile rings
        sig += np.float32(0.16) * _fast_blur(sig, 4.8 * scale)

        # Subtle off-center epi-illumination fall-off + camera dark baseline
        sig *= self._vignette_map(H, W, strength=0.05)
        sig += np.float32(4.5)
        return np.clip(sig, 0.0, 255.0).astype(np.uint8)

    # ──────────────────────────────────────────────────────────
    # Ground-truth API
    # ──────────────────────────────────────────────────────────

    def get_ring_state(self) -> dict:
        """Per-cell ring state — for GT in cytokinesis scenarios."""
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
            "n_cells": int(self.n_cells),
            "n_completed": int(self._has_completed.sum()),
            "t_sim": float(self._time),
        }
