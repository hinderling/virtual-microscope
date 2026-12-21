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
from virtual_microscope.pipeline.image_utils import fast_blur, vignette_map
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore


# ── Fast pyramid Gaussian blur & module-level texture cache ───────────────────

_TEX_WORLD_PX = 128.0        # periodic tile side in world pixels
_TEX_BASE_RES = 3.0          # base generation resolution (px per world px)
_BASE_TILES: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
_SCALED_TILES: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_texture_tiles(scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached (fine, coarse, dic_vesicles) periodic float32 tiles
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

        fine_b = _make_tile(0.45)
        coarse_b = _make_tile(1.45)

        # Periodic glistening DIC micro-vesicles (bright upper-left, dark lower-right)
        ves = np.zeros((n, n), dtype=np.float32)
        n_dots = 980
        xs = rng.uniform(0, n, n_dots)
        ys = rng.uniform(0, n, n_dots)
        rs = rng.uniform(0.24, 0.82, n_dots) * _TEX_BASE_RES
        amps = rng.uniform(0.40, 1.0, n_dots)
        for vx, vy, vr, va in zip(xs, ys, rs, amps):
            for ox in (-n, 0, n):
                for oy in (-n, 0, n):
                    cx, cy = vx + ox, vy + oy
                    if -vr - 2 < cx < n + vr + 2 and -vr - 2 < cy < n + vr + 2:
                        cv2.circle(
                            ves,
                            (int(round(cx * 4)), int(round(cy * 4))),
                            max(1, int(round(vr * 4))),
                            float(va), -1, lineType=cv2.LINE_AA, shift=2,
                        )
        ves = cv2.GaussianBlur(ves, (0, 0), 0.65)
        # Directional DIC shear gradient: bright upper-left, dark lower-right
        dic_ves = (
            np.roll(np.roll(ves, shift=-1, axis=0), shift=-1, axis=1)
            - np.roll(np.roll(ves, shift=1, axis=0), shift=1, axis=1)
        )
        dic_ves = (dic_ves / (dic_ves.std() + 1e-6)).astype(np.float32)

        _BASE_TILES = (fine_b, coarse_b, dic_ves)

    key = round(float(scale), 3)
    triple = _SCALED_TILES.get(key)
    if triple is None:
        n_out = max(16, int(round(_TEX_WORLD_PX * scale)))
        interp = cv2.INTER_AREA if scale < _TEX_BASE_RES else cv2.INTER_LINEAR
        fine = cv2.resize(_BASE_TILES[0], (n_out, n_out), interpolation=interp).astype(np.float32)
        coarse = cv2.resize(_BASE_TILES[1], (n_out, n_out), interpolation=interp).astype(np.float32)
        dic_v = cv2.resize(_BASE_TILES[2], (n_out, n_out), interpolation=interp).astype(np.float32)
        triple = (fine, coarse, dic_v)
        _SCALED_TILES[key] = triple
    return triple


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
    wellplate_world_scaling = (2048, "n_cells", 12, 120)

    # DIC / brightfield live-cell optical parameters (matching 40x mammalian cytokinesis)
    _PHASE_BG = 166.0
    _PHASE_THICK = 22.0
    _PHASE_CORTEX = 64.0
    _PHASE_HALO = 128.0
    _PHASE_GRANULE = 16.0
    _PHASE_MOTTLE = 7.5
    _PHASE_NUC_LIGHT = 14.0
    _PHASE_NUC_RIM = 11.0
    _PHASE_NUCLEOLUS = 18.0
    _PHASE_SPINDLE = 16.0
    _PHASE_MIDBODY = 56.0
    _HALO_WORLD_PX = 2.1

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
                ("Open", "WHITE"): 0,                     # brightfield
                ("mScarlet3(569/592)", "GREEN"): 1,      # myosin-mRFP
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
        self._scission_age = np.zeros(n_cells, dtype=np.float64)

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

        # Subtle smooth polar cortical undulations (NO fixed spiky nipple-blebs!)
        n_blebs = 4
        self._bleb_lobe = vis_rng.choice([-1.0, 1.0], size=(n_cells, n_blebs)).astype(np.float32)
        self._bleb_ang = vis_rng.uniform(-0.95, 0.95, size=(n_cells, n_blebs)).astype(np.float32)
        self._bleb_rad = vis_rng.uniform(0.045, 0.080, size=(n_cells, n_blebs)).astype(np.float32)
        self._bleb_phase = vis_rng.uniform(0.0, 2.0 * np.pi, size=(n_cells, n_blebs)).astype(np.float32)
        self._bleb_freq = vis_rng.uniform(0.14, 0.26, size=(n_cells, n_blebs)).astype(np.float32)
        # Per-cell organic sister chromatid clumps (6 irregular chromosome arms per pole,
        # precomputed offsets/tilts/widths -> zero synthetic sine-comb striping!)
        n_arms = 6
        self._chrom_t = vis_rng.uniform(-0.88, 0.88, size=(n_cells, 2, n_arms)).astype(np.float32)
        self._chrom_s = vis_rng.uniform(-0.28, 0.38, size=(n_cells, 2, n_arms)).astype(np.float32)
        self._chrom_ang = vis_rng.uniform(-0.55, 0.55, size=(n_cells, 2, n_arms)).astype(np.float32)
        self._chrom_len = vis_rng.uniform(0.16, 0.30, size=(n_cells, 2, n_arms)).astype(np.float32)
        self._chrom_wid = vis_rng.uniform(0.055, 0.095, size=(n_cells, 2, n_arms)).astype(np.float32)
        self._chrom_amp = vis_rng.uniform(0.65, 1.15, size=(n_cells, 2, n_arms)).astype(np.float32)

        # Spread flat interphase mammalian monolayer in background (visual context only!)
        # Placed cleanly in the glass substrate outside dividing cells' mitotic retraction zones.
        grid_step = 62.0
        gx_vals = np.arange(14.0, world_size + 24.0, grid_step)
        gy_vals = np.arange(14.0, world_size + 24.0, grid_step)
        bg_cells = []
        for gy0 in gy_vals:
            for gx0 in gx_vals:
                bx = float(gx0 + vis_rng.uniform(-18.0, 18.0))
                by = float(gy0 + vis_rng.uniform(-18.0, 18.0))
                # Skip monolayer seed right underneath a dividing cell center
                if n_cells > 0:
                    d_div = np.hypot(self._mother_cx - bx, self._mother_cy - by)
                    if float(np.min(d_div - self._R_equator)) < 16.0:
                        continue
                # Create 22-vertex irregular scalloped spread polygon (HeLa/NRK-like)
                n_v = 22
                angs = np.linspace(0.0, 2.0 * np.pi, n_v, endpoint=False)
                major = float(vis_rng.uniform(32.0, 48.0))
                minor = major * float(vis_rng.uniform(0.55, 0.85))
                rot = float(vis_rng.uniform(0.0, np.pi))
                p1 = float(vis_rng.uniform(0.0, 2.0 * np.pi))
                p2 = float(vis_rng.uniform(0.0, 2.0 * np.pi))
                p3 = float(vis_rng.uniform(0.0, 2.0 * np.pi))
                mod = (
                    1.0
                    + 0.16 * np.sin(3.0 * angs + p1)
                    + 0.11 * np.cos(5.0 * angs + p2)
                    + 0.06 * np.sin(7.0 * angs + p3)
                )
                lx = major * mod * np.cos(angs)
                ly = minor * mod * np.sin(angs)
                cr, sr = np.cos(rot), np.sin(rot)
                vx = (bx + cr * lx - sr * ly).astype(np.float32)
                vy = (by + sr * lx + cr * ly).astype(np.float32)
                # Interphase nucleus + 2-3 small nucleoli
                nuc_rx = float(vis_rng.uniform(10.5, 14.5))
                nuc_ry = nuc_rx * float(vis_rng.uniform(0.65, 0.86))
                n_nl = int(vis_rng.integers(2, 4))
                nls = [
                    (
                        float(vis_rng.uniform(-0.42, 0.42) * nuc_rx),
                        float(vis_rng.uniform(-0.42, 0.42) * nuc_ry),
                        float(vis_rng.uniform(1.5, 2.6)),
                    )
                    for _ in range(n_nl)
                ]
                bg_cells.append((bx, by, rot, vx, vy, nuc_rx, nuc_ry, nls))
        self._bg_monolayer = bg_cells

        # Subtle static substrate debris in phase-contrast (x, y, radius, amp)
        n_debris = 36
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
        self._debris_cache: tuple[tuple, np.ndarray, np.ndarray] | None = None
        self._opt_bg_cache: tuple[tuple, np.ndarray, np.ndarray, np.ndarray] | None = None

        # Modular rig optics declarations (DIC default + FPbase Myosin-II mScarlet3)
        self._default_transmitted_modality = "dic"
        self._transmitted_bg_level = float(self._PHASE_BG)
        self._sample_fluorophores = [
            SampleFluorophore("myosin", 1, "mScarlet3", relative_brightness=1.15),
        ]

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
        # Track smooth post-scission maturation for intercellular bridge & midbody thinning
        self._scission_age = np.where(
            self._has_completed, self._scission_age + dt, 0.0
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

    def _debris_layers(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cached static substrate + spread interphase monolayer + debris for current FOV."""
        key = (round(origin_x, 3), round(origin_y, 3), round(scale, 4), H, W)
        if self._debris_cache is not None and self._debris_cache[0] == key:
            return self._debris_cache[1], self._debris_cache[2]

        f32 = np.float32
        bf_base = np.full((H, W), self._PHASE_BG, dtype=f32)
        extra_base = np.zeros((H, W), dtype=f32)

        # ── Spread flat interphase mammalian monolayer (authentic DIC context) ─
        tile_fine, tile_coarse, tile_dic = _get_texture_tiles(scale)
        n_t = tile_fine.shape[0]
        ox_px = int(round(origin_x * scale))
        oy_px = int(round(origin_y * scale))
        ix = (np.arange(W) + ox_px) % n_t
        iy = (np.arange(H) + oy_px) % n_t
        tf_full = tile_fine[iy[:, None], ix[None, :]]
        tc_full = tile_coarse[iy[:, None], ix[None, :]]
        td_full = tile_dic[iy[:, None], ix[None, :]]

        if getattr(self, "_bg_monolayer", None):
            mono_u8 = np.zeros((H, W), dtype=np.uint8)
            nuc_u8 = np.zeros((H, W), dtype=np.uint8)
            nuc_rim_u8 = np.zeros((H, W), dtype=np.uint8)
            nl_u8 = np.zeros((H, W), dtype=np.uint8)
            peri_u8 = np.zeros((H, W), dtype=np.uint8)

            pad_m = 64.0 * scale
            for bx, by, rot, vx, vy, nrx, nry, nls in self._bg_monolayer:
                px = (bx - origin_x) * scale
                py = (by - origin_y) * scale
                if px < -pad_m or px > W + pad_m or py < -pad_m or py > H + pad_m:
                    continue
                poly = np.rint(np.column_stack([
                    (vx - origin_x) * scale,
                    (vy - origin_y) * scale,
                ])).astype(np.int32)
                cv2.fillPoly(mono_u8, [poly], 220, lineType=cv2.LINE_AA)

                ctr = (int(round(px)), int(round(py)))
                ang_deg = float(np.degrees(rot))
                ax_n = (max(2, int(round(nrx * scale))), max(2, int(round(nry * scale))))
                ax_p = (max(3, int(round(nrx * 2.1 * scale))), max(3, int(round(nry * 2.1 * scale))))
                cv2.ellipse(peri_u8, ctr, ax_p, ang_deg, 0, 360, 220, -1, lineType=cv2.LINE_AA)
                cv2.ellipse(nuc_u8, ctr, ax_n, ang_deg, 0, 360, 220, -1, lineType=cv2.LINE_AA)
                cv2.ellipse(nuc_rim_u8, ctr, ax_n, ang_deg, 0, 360, 220, max(1, int(round(0.85 * scale))), lineType=cv2.LINE_AA)

                cr, sr = np.cos(rot), np.sin(rot)
                for nlx, nly, nlr in nls:
                    nx_p = px + (cr * nlx - sr * nly) * scale
                    ny_p = py + (sr * nlx + cr * nly) * scale
                    cv2.circle(
                        nl_u8,
                        (int(round(nx_p * 4)), int(round(ny_p * 4))),
                        max(1, int(round(nlr * scale * 4))),
                        220, -1, lineType=cv2.LINE_AA, shift=2,
                    )

            # Carve natural mitotic rounding retraction spaces around dividing cells
            clear_u8 = np.zeros((H, W), dtype=np.uint8)
            for i in range(self.n_cells):
                mx = (float(self._mother_cx[i]) - origin_x) * scale
                my = (float(self._mother_cy[i]) - origin_y) * scale
                r_clr = float(self._R_equator[i]) * 1.44 * scale
                if -r_clr - 4 < mx < W + r_clr + 4 and -r_clr - 4 < my < H + r_clr + 4:
                    ang_d = float(np.degrees(float(self._division_axis[i])))
                    cv2.ellipse(
                        clear_u8,
                        (int(round(mx)), int(round(my))),
                        (max(2, int(round(r_clr * 1.24))), max(2, int(round(r_clr * 0.96)))),
                        ang_d, 0, 360, 255, -1, lineType=cv2.LINE_AA,
                    )
            clear_f = fast_blur(clear_u8.astype(f32) * (1.0 / 255.0), min(3.8, max(1.6, 2.4 * scale)))
            keep = np.clip(1.0 - clear_f, 0.0, 1.0)

            # Soft Z-defocus on flat adherent interphase monolayer (focal plane is up at
            # the rounded mitotic cell equator ~8-10 um above the coverslip!)
            edge_sig = min(2.2, max(0.95, 1.15 * scale))
            mono_raw = fast_blur(mono_u8.astype(f32) * (1.0 / 255.0), edge_sig) * keep
            # Subtle bright phase-contrast margin halo along flat interphase cell borders
            mono_halo = np.clip(fast_blur(mono_raw, min(3.8, max(1.5, 2.0 * scale))) - mono_raw, 0.0, None)
            sh = max(1, min(3, int(round(1.1 * scale))))
            mono_dic = (
                np.roll(np.roll(mono_raw, shift=-sh, axis=0), shift=-sh, axis=1)
                - np.roll(np.roll(mono_raw, shift=sh, axis=0), shift=sh, axis=1)
            )
            peri_f = fast_blur(peri_u8.astype(f32) * (1.0 / 255.0), min(5.5, max(2.2, 3.2 * scale))) * mono_raw
            nuc_f = fast_blur(nuc_u8.astype(f32) * (1.0 / 255.0), min(2.2, max(0.95, 1.25 * scale))) * keep
            nuc_r = fast_blur(nuc_rim_u8.astype(f32) * (1.0 / 255.0), min(1.5, max(0.65, 0.78 * scale))) * keep
            nl_f = fast_blur(nl_u8.astype(f32) * (1.0 / 255.0), min(1.4, max(0.60, 0.72 * scale))) * keep

            nuc_dic = (
                np.roll(np.roll(nuc_f, shift=-sh, axis=0), shift=-sh, axis=1)
                - np.roll(np.roll(nuc_f, shift=sh, axis=0), shift=sh, axis=1)
            )
            nl_dic = (
                np.roll(np.roll(nl_f, shift=-1, axis=0), shift=-1, axis=1)
                - np.roll(np.roll(nl_f, shift=1, axis=0), shift=1, axis=1)
            )

            # Rich phase-dense spread epithelial cells with dark perinuclear organelles,
            # lighter oval nuclei, crisp dark nucleoli, and soft luminous cell-edge halos!
            gran_mask = np.clip(mono_raw * (0.45 + 1.05 * peri_f) * (1.0 - 0.85 * nuc_f), 0.0, 1.0)
            dark_gran = np.clip(tf_full - 0.55, 0.0, None) * gran_mask
            bright_gran = np.clip(-tf_full - 1.25, 0.0, None) * gran_mask
            bf_base += (
                -26.0 * mono_raw
                + 18.0 * mono_dic
                + 48.0 * mono_halo
                - 28.0 * dark_gran
                + 22.0 * bright_gran
                + 8.5 * td_full * gran_mask
                + (5.2 * tf_full + 4.4 * tc_full) * mono_raw * (1.0 - 0.65 * nuc_f)
                + 17.0 * nuc_f
                + 12.0 * nuc_dic
                - 13.5 * nuc_r
                - 24.0 * nl_f
                + 12.0 * nl_dic
            )

        dbr = np.zeros((H, W), dtype=f32)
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
            dbr_s = fast_blur(dbr, max(0.35, 0.35 * scale))
            bf_base -= 14.0 * dbr_s
            extra_base += 0.16 * dbr_s
        self._debris_cache = (key, bf_base, extra_base)
        return bf_base, extra_base

    def _cell_lobe_params(self, i: int) -> tuple[float, float, float, float, float, bool]:
        """Compute smooth dumbbell geometry parameters for cell ``i``."""
        R = float(self._R_equator[i])
        rr = float(self._ring_radius[i])
        completed = bool(self._has_completed[i])
        if completed:
            # Smoothly transition daughter separation after scission (zero jump!)
            age = float(self._scission_age[i])
            sep_t = min(1.0, age / 14.0)
            sep_e = sep_t * sep_t * (3.0 - 2.0 * sep_t)
            r_L = R * (0.74 + 0.02 * sep_e)
            d_base = R * (0.79 + 0.14 * sep_e)
            return R, 0.0, r_L, d_base, 0.0, True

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
        tile_dic: np.ndarray,
        need_bf_internals: bool,
    ):
        """Evaluate local tight-AABB SDF (including dynamic polar cortical blebs),
        3D thickness dome, nuclei, and DIC textures for cell ``i``."""
        R, rr, r_L, d, k, completed = self._cell_lobe_params(i)
        cx = float(self._mother_cx[i])
        cy = float(self._mother_cy[i])
        ax_x = float(self._ax_x[i])
        ax_y = float(self._ax_y[i])
        eq_x = -ax_y
        eq_y = ax_x
        asym = float(self._asymmetry[i])

        # Tight oriented bounding box projected onto world X/Y (pad for polar blebs)
        furrow_x = cx + asym * ax_x
        furrow_y = cy + asym * ax_y
        half_len = d + r_L + 6.5
        half_wid = r_L + 6.5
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
            sdf_lobes = np.minimum(d1, d2)
            # Persistent thinning intercellular bridge during early post-scission
            age = float(self._scission_age[i]) if completed else 0.0
            if completed and age < 16.0:
                bridge_w = float(max(0.65, 1.9 * (1.0 - age / 16.0)))
                bridge_len = float(max(1.0, d - 0.65 * r_L))
                ds_b = np.maximum(np.float32(0.0), np.abs(s_rel) - np.float32(bridge_len))
                d_bridge = np.sqrt(ds_b * ds_b + t2 + np.float32(1e-6)) - np.float32(bridge_w)
                kb_br = np.float32(1.4)
                h_br = np.clip(np.float32(0.5) + np.float32(0.5 / 1.4) * (sdf_lobes - d_bridge), np.float32(0.0), np.float32(1.0))
                sdf_e = sdf_lobes * (np.float32(1.0) - h_br) + d_bridge * h_br - kb_br * h_br * (np.float32(1.0) - h_br)
            else:
                sdf_e = sdf_lobes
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

        # Gentle broad polar cortical undulations (smooth taut cortex, zero spiky pimples!)
        sdf_body = sdf_e
        if need_bf_internals:
            t_now = float(self._time)
            kb = np.float32(3.2)
            for b in range(self._bleb_lobe.shape[1]):
                breath = 0.5 + 0.5 * float(np.sin(t_now * float(self._bleb_freq[i, b]) + float(self._bleb_phase[i, b])))
                rb = float(self._bleb_rad[i, b]) * r_L * (0.4 + 0.6 * breath)
                if rb < 0.7:
                    continue
                sgn = float(self._bleb_lobe[i, b])
                ang_b = float(self._bleb_ang[i, b])
                dist_b = r_L - 0.65 * rb
                bs = np.float32(sgn * (d + dist_b * float(np.cos(ang_b))))
                bt = np.float32(dist_b * float(np.sin(ang_b)))
                db = np.sqrt((s_rel - bs) ** 2 + (t - bt) ** 2 + np.float32(1e-5)) - np.float32(rb)
                hb = np.clip(np.float32(0.5) + np.float32(0.5 / 3.2) * (sdf_e - db), np.float32(0.0), np.float32(1.0))
                sdf_e = sdf_e * (np.float32(1.0) - hb) + db * hb - kb * hb * (np.float32(1.0) - hb)

        # Sub-pixel AA mask and exact 3D spherical dome optical thickness T
        mask = np.clip(
            np.float32(0.5) - sdf_e * np.float32(scale),
            np.float32(0.0), np.float32(1.0),
        )
        u_depth = np.clip(-sdf_e * np.float32(1.0 / max(r_L, 1.0)), np.float32(0.0), np.float32(1.0))
        T = np.sqrt(np.maximum(np.float32(0.0), u_depth * (np.float32(2.0) - u_depth))) * mask

        # Condensed anaphase/telophase sister chromatid masses -> decondensing daughter nuclei!
        f = 0.0 if completed else float(np.clip(rr / max(R, 1e-6), 0.0, 1.0))
        prog = 1.0 - f
        age_norm = min(1.0, float(self._scission_age[i]) / 12.0) if completed else 0.0
        # Condensed chromatids are sharpest during anaphase/mid-ingression, gradually decondensing
        # into translucent reforming daughter nuclei during late telophase / post-scission
        chrom_vis = np.float32(max(0.0, (1.0 - 0.72 * (prog ** 1.6)) * (1.0 - 0.85 * age_norm)))
        d_nuc = np.float32(max(0.34 * R, 0.88 * d))
        r_nuc = (0.31 + 0.10 * prog) * r_L
        inv_rn_s2 = np.float32(1.0 / ((r_nuc * (0.78 + 0.22 * prog)) ** 2))
        inv_rn_t2 = np.float32(1.0 / (r_nuc * r_nuc))
        nuc_vis = np.float32(0.22 + 0.78 * (prog ** 1.2))

        t_rn2 = t2 * inv_rn_t2
        rn1_2 = (s_rel + d_nuc) ** 2 * inv_rn_s2 + t_rn2
        rn2_2 = (s_rel - d_nuc) ** 2 * inv_rn_s2 + t_rn2
        rn2 = np.minimum(rn1_2, rn2_2)
        nuc_mask = np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - rn2)) * (mask * nuc_vis)

        if need_bf_internals:
            d_rim = rn2 - np.float32(0.92)
            rim_u = np.maximum(np.float32(0.0), np.float32(1.0) - d_rim * d_rim * np.float32(6.5))
            nuc_rim = (rim_u * rim_u) * (mask * nuc_vis)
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
            nucleoli = (nl_u * nl_u) * (mask * np.float32(0.15 + 0.85 * (prog ** 1.4)))

            # Organic condensed sister chromatid rosettes (irregular clumped dark chromatin
            # arms pulled toward each spindle pole, matching real mammalian anaphase/telophase!)
            if float(chrom_vis) > 0.03:
                d_ch = np.float32(max(0.35 * R, 0.78 * d))
                ch_span = np.float32(max(3.5, 0.42 * r_L))
                chrom_acc = np.zeros_like(s_rel)
                for p_idx, p_sgn in ((0, -1.0), (1, 1.0)):
                    s_pole = np.float32(p_sgn * float(d_ch))
                    for a_k in range(self._chrom_t.shape[2]):
                        ct0 = np.float32(float(self._chrom_t[i, p_idx, a_k]) * float(ch_span))
                        cs0 = s_pole + np.float32(p_sgn * float(self._chrom_s[i, p_idx, a_k]) * float(ch_span))
                        ang_k = float(self._chrom_ang[i, p_idx, a_k])
                        ca_k, sa_k = np.float32(np.cos(ang_k)), np.float32(np.sin(ang_k))
                        ds_a = s_rel - cs0
                        dt_a = t - ct0
                        u_a = ds_a * ca_k + dt_a * sa_k
                        v_a = -ds_a * sa_k + dt_a * ca_k
                        inv_l2 = np.float32(0.5 / (max(1.0, float(self._chrom_len[i, p_idx, a_k]) * float(r_L)) ** 2))
                        inv_w2 = np.float32(0.5 / (max(0.7, float(self._chrom_wid[i, p_idx, a_k]) * float(r_L)) ** 2))
                        arm_g = np.float32(self._chrom_amp[i, p_idx, a_k]) * np.exp(-(u_a * u_a * inv_l2 + v_a * v_a * inv_w2))
                        np.maximum(chrom_acc, arm_g, out=chrom_acc)
                # Subtle organic chromatin clumping modulation (zero regular comb!)
                chromatids = np.clip(chrom_acc, np.float32(0.0), np.float32(1.15)) * mask * chrom_vis
            else:
                chromatids = np.float32(0.0)
        else:
            nuc_rim = None
            nucleoli = None
            chromatids = None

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
        tex_d = tile_dic[iy[:, None], ix[None, :]]

        return (
            x0, y0, x1, y1,
            s_rel, t, t2, sdf_e, sdf_body, mask, T,
            nuc_mask, nuc_rim, nucleoli, chromatids,
            tex_f, tex_c, tex_d,
            R, rr, r_L, d, f, completed,
        )

    # ──────────────────────────────────────────────────────────
    # Physical Optical Path Fields & Modular Spectral Hooks
    # ──────────────────────────────────────────────────────────

    def _optical_bg_layers(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cached static substrate + flat spread interphase monolayer + debris optical fields."""
        key = (round(origin_x, 3), round(origin_y, 3), round(scale, 4), H, W)
        if self._opt_bg_cache is not None and self._opt_bg_cache[0] == key:
            return self._opt_bg_cache[1], self._opt_bg_cache[2], self._opt_bg_cache[3]

        f32 = np.float32
        opd_base = np.zeros((H, W), dtype=f32)
        abs_base = np.zeros((H, W), dtype=f32)
        scat_base = np.zeros((H, W), dtype=f32)

        tile_fine, tile_coarse, tile_dic = _get_texture_tiles(scale)
        n_t = tile_fine.shape[0]
        ox_px = int(round(origin_x * scale))
        oy_px = int(round(origin_y * scale))
        ix = (np.arange(W) + ox_px) % n_t
        iy = (np.arange(H) + oy_px) % n_t
        tf_full = tile_fine[iy[:, None], ix[None, :]]
        tc_full = tile_coarse[iy[:, None], ix[None, :]]
        td_full = tile_dic[iy[:, None], ix[None, :]]

        if getattr(self, "_bg_monolayer", None):
            mono_u8 = np.zeros((H, W), dtype=np.uint8)
            nuc_u8 = np.zeros((H, W), dtype=np.uint8)
            nuc_rim_u8 = np.zeros((H, W), dtype=np.uint8)
            nl_u8 = np.zeros((H, W), dtype=np.uint8)
            peri_u8 = np.zeros((H, W), dtype=np.uint8)

            pad_m = 64.0 * scale
            for bx, by, rot, vx, vy, nrx, nry, nls in self._bg_monolayer:
                px = (bx - origin_x) * scale
                py = (by - origin_y) * scale
                if px < -pad_m or px > W + pad_m or py < -pad_m or py > H + pad_m:
                    continue
                poly = np.rint(np.column_stack([
                    (vx - origin_x) * scale,
                    (vy - origin_y) * scale,
                ])).astype(np.int32)
                cv2.fillPoly(mono_u8, [poly], 220, lineType=cv2.LINE_AA)

                ctr = (int(round(px)), int(round(py)))
                ang_deg = float(np.degrees(rot))
                ax_n = (max(2, int(round(nrx * scale))), max(2, int(round(nry * scale))))
                ax_p = (max(3, int(round(nrx * 2.1 * scale))), max(3, int(round(nry * 2.1 * scale))))
                cv2.ellipse(peri_u8, ctr, ax_p, ang_deg, 0, 360, 220, -1, lineType=cv2.LINE_AA)
                cv2.ellipse(nuc_u8, ctr, ax_n, ang_deg, 0, 360, 220, -1, lineType=cv2.LINE_AA)
                cv2.ellipse(nuc_rim_u8, ctr, ax_n, ang_deg, 0, 360, 220, max(1, int(round(0.85 * scale))), lineType=cv2.LINE_AA)

                cr, sr = np.cos(rot), np.sin(rot)
                for nlx, nly, nlr in nls:
                    nx_p = px + (cr * nlx - sr * nly) * scale
                    ny_p = py + (sr * nlx + cr * nly) * scale
                    cv2.circle(
                        nl_u8,
                        (int(round(nx_p * 4)), int(round(ny_p * 4))),
                        max(1, int(round(nlr * scale * 4))),
                        220, -1, lineType=cv2.LINE_AA, shift=2,
                    )

            clear_u8 = np.zeros((H, W), dtype=np.uint8)
            for i in range(self.n_cells):
                mx = (float(self._mother_cx[i]) - origin_x) * scale
                my = (float(self._mother_cy[i]) - origin_y) * scale
                r_clr = float(self._R_equator[i]) * 1.48 * scale
                if -r_clr - 4 < mx < W + r_clr + 4 and -r_clr - 4 < my < H + r_clr + 4:
                    ang_d = float(np.degrees(float(self._division_axis[i])))
                    cv2.ellipse(
                        clear_u8,
                        (int(round(mx)), int(round(my))),
                        (max(2, int(round(r_clr * 1.24))), max(2, int(round(r_clr * 0.96)))),
                        ang_d, 0, 360, 255, -1, lineType=cv2.LINE_AA,
                    )
            clear_f = fast_blur(clear_u8.astype(f32) * (1.0 / 255.0), min(3.2, max(1.4, 2.0 * scale)))
            keep = np.clip(1.0 - clear_f, 0.0, 1.0)

            edge_sig = min(1.5, max(0.65, 0.72 * scale))
            mono_raw = fast_blur(mono_u8.astype(f32) * (1.0 / 255.0), edge_sig) * keep
            peri_f = fast_blur(peri_u8.astype(f32) * (1.0 / 255.0), min(5.0, max(2.0, 3.0 * scale))) * mono_raw
            nuc_f = fast_blur(nuc_u8.astype(f32) * (1.0 / 255.0), min(1.8, max(0.8, 1.0 * scale))) * keep
            nuc_r = fast_blur(nuc_rim_u8.astype(f32) * (1.0 / 255.0), min(1.2, max(0.50, 0.58 * scale))) * keep
            nl_f = fast_blur(nl_u8.astype(f32) * (1.0 / 255.0), min(1.2, max(0.50, 0.58 * scale))) * keep

            gran_mask = np.clip(mono_raw * (0.42 + 0.90 * peri_f) * (1.0 - 0.80 * nuc_f), 0.0, 1.0)
            # Flat spread interphase monolayer (~0.20–0.32 OPD) with oval nuclei & dense nucleoli
            opd_base += (
                0.20 * mono_raw
                + 0.07 * peri_f
                + 0.10 * nuc_f
                + 0.07 * nuc_r
                + 0.15 * nl_f
                + (0.022 * tf_full + 0.018 * tc_full) * mono_raw * (1.0 - 0.65 * nuc_f)
            )
            abs_base += 0.025 * mono_raw + 0.03 * nuc_r + 0.06 * nl_f
            scat_base += (
                0.08 * mono_raw
                + 0.16 * np.clip(np.abs(td_full), 0.0, 2.0) * gran_mask
                + 0.14 * nuc_r
                + 0.22 * nl_f
            )

        dbr = np.zeros((H, W), dtype=f32)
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
                    float(amp), -1, lineType=cv2.LINE_AA, shift=2,
                )
                has_dbr = True
        if has_dbr:
            dbr_s = fast_blur(dbr, max(0.35, 0.35 * scale))
            opd_base += 0.16 * dbr_s
            abs_base += 0.05 * dbr_s
            scat_base += 0.26 * dbr_s

        self._opt_bg_cache = (key, opd_base, abs_base, scat_base)
        return opd_base, abs_base, scat_base

    def _render_transmitted_fields(self):
        """Return viewport-space physical OpticalPathField for unified condenser optics."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        origin_x, origin_y, scale, H, W = self._fov_transform()
        opd_base, abs_base, scat_base = self._optical_bg_layers(origin_x, origin_y, scale, H, W)
        opd = opd_base.copy()
        absorb = abs_base.copy()
        scatter = scat_base.copy()
        tile_fine, tile_coarse, tile_dic = _get_texture_tiles(scale)

        for i in range(self.n_cells):
            fields = self._cell_local_fields(
                i, origin_x, origin_y, scale, H, W,
                tile_fine, tile_coarse, tile_dic, need_bf_internals=True,
            )
            if fields is None:
                continue
            (
                x0, y0, x1, y1,
                s_rel, t, t2, sdf_e, _sdf_body, mask, T,
                nuc_mask, nuc_rim, nucleoli, chromatids,
                tex_f, tex_c, tex_d,
                R, rr, r_L, d, f, completed,
            ) = fields

            inv_wc = np.float32(1.0 / max(0.72, 0.036 * R))
            c_arg = (np.maximum(np.float32(0.0), -sdf_e) - np.float32(0.32)) * inv_wc
            c_u = np.maximum(np.float32(0.0), np.float32(1.0) - np.float32(0.45) * (c_arg * c_arg))
            cortex = mask * (c_u * c_u)

            if (not completed) and f > 0.05:
                d_sp = np.float32(max(0.45 * R, 1.05 * d))
                w_local = np.float32(max(1.8, 0.72 * rr)) + np.abs(s_rel) * np.float32(0.42)
                s_sp = np.maximum(np.float32(0.0), np.float32(1.0) - (s_rel / d_sp) ** 2)
                t_norm = t / w_local
                t_sp = np.maximum(np.float32(0.0), np.float32(1.0) - t_norm * t_norm)
                spindle_mask = (s_sp * np.sqrt(np.maximum(np.float32(0.0), s_sp))) * (t_sp * t_sp) * mask
                spindle_fib = spindle_mask * (
                    np.float32(0.60) * np.sin(t_norm * np.float32(20.0) + self._bead_p1[i])
                    + np.float32(0.40) * np.cos(t_norm * np.float32(34.0) - self._bead_p2[i])
                )
            else:
                spindle_mask = np.float32(0.0)
                spindle_fib = np.float32(0.0)

            clear_zone = np.minimum(
                np.float32(0.88),
                np.float32(0.65) * nuc_mask + np.float32(0.62) * spindle_mask,
            )
            ves_amp = np.clip(np.abs(tex_d), np.float32(0.0), np.float32(2.2)) * T * (np.float32(1.0) - clear_zone)
            fine_gran = (
                np.float32(0.55) * tex_f + np.float32(0.45) * tex_c
            ) * T * (np.float32(1.0) - np.float32(0.55) * spindle_mask)

            # Tall rounded mitotic OPD dome (~1.05–1.25) with condensed chromatids, spindle, & vesicles
            cell_opd = (
                np.float32(0.28) * mask
                + np.float32(0.86) * T
                + np.float32(0.16) * cortex
                - np.float32(0.10) * nuc_mask
                + np.float32(0.08) * nuc_rim
                + np.float32(0.16) * nucleoli
                + np.float32(0.26) * chromatids
                + np.float32(0.05) * spindle_mask
                + np.float32(0.068) * spindle_fib
                + np.float32(0.065) * fine_gran
                + np.float32(0.070) * ves_amp
            )
            cell_abs = (
                np.float32(0.05) * mask
                + np.float32(0.10) * cortex
                + np.float32(0.05) * nucleoli
                + np.float32(0.22) * chromatids
            )
            cell_scat = (
                np.float32(0.14) * T
                + np.float32(0.76) * cortex
                + np.float32(0.24) * nuc_rim
                + np.float32(0.26) * nucleoli
                + np.float32(0.32) * chromatids
                + np.float32(0.28) * np.abs(spindle_fib)
                + np.float32(0.45) * ves_amp
            )

            # Dense midbody / Flemming body bridge at pinching furrow waist
            if (not completed) and f < 0.55:
                mb_prog = min(1.0, (0.55 - f) / 0.35)
                inv_mbs2 = np.float32(1.0 / (max(1.1, 0.068 * R) ** 2))
                inv_mbt2 = np.float32(1.0 / (max(1.4, 0.88 * rr) ** 2))
                mb_env = np.exp(-(s_rel * s_rel * inv_mbs2 + t2 * inv_mbt2)) * mask
                cell_opd += np.float32(0.38 * mb_prog) * mb_env
                cell_abs += np.float32(0.28 * mb_prog) * mb_env
                cell_scat += np.float32(0.82 * mb_prog) * mb_env
            elif completed:
                inv_mb2 = np.float32(1.0 / (max(1.0, 0.055 * R) ** 2))
                mb_rem = np.exp(-(s_rel * s_rel + t2) * inv_mb2)
                cell_opd += np.float32(0.18) * mb_rem
                cell_abs += np.float32(0.10) * mb_rem
                cell_scat += np.float32(0.35) * mb_rem

            inv_m = np.float32(1.0) - mask
            opd[y0:y1, x0:x1] = opd[y0:y1, x0:x1] * inv_m + cell_opd * mask
            absorb[y0:y1, x0:x1] = absorb[y0:y1, x0:x1] * inv_m + cell_abs * mask
            scatter[y0:y1, x0:x1] = scatter[y0:y1, x0:x1] * inv_m + cell_scat * mask

        return OpticalPathField(
            opd=opd,
            absorb=absorb,
            scatter=scatter,
            scale=float(scale),
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport Myosin-II photon field without sCMOS read noise."""
        origin_x, origin_y, scale, H, W = self._fov_transform()
        raw = self._render_myosin(origin_x, origin_y, scale, H, W).astype(np.float32)
        return np.maximum(raw - np.float32(4.5), np.float32(0.0))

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
        """40x DIC / phase-contrast brightfield rendering of dividing mammalian cells."""
        bf_base, extra_base = self._debris_layers(origin_x, origin_y, scale, H, W)
        img = bf_base.copy()
        extra = extra_base.copy()
        tile_fine, tile_coarse, tile_dic = _get_texture_tiles(scale)
        sh_dic = max(1, int(round(1.5 * scale)))

        for i in range(self.n_cells):
            fields = self._cell_local_fields(
                i, origin_x, origin_y, scale, H, W,
                tile_fine, tile_coarse, tile_dic, need_bf_internals=True,
            )
            if fields is None:
                continue
            (
                x0, y0, x1, y1,
                s_rel, t, t2, sdf_e, sdf_body, mask, T,
                nuc_mask, nuc_rim, nucleoli, chromatids,
                tex_f, tex_c, tex_d,
                R, rr, r_L, d, f, completed,
            ) = fields

            # 3D spherical DIC relief shading across rounded mitotic daughters
            # Bright pearly highlight on upper-left hemisphere, shaded lower-right hemisphere
            T_shift = np.roll(np.roll(T, shift=sh_dic, axis=0), shift=sh_dic, axis=1)
            T_neg = np.roll(np.roll(T, shift=-sh_dic, axis=0), shift=-sh_dic, axis=1)
            dic_dome = (T_neg - T_shift) * mask

            # Crisp dark outer refractive plasma membrane + bright inner cortical gleam
            inv_wc = np.float32(1.0 / max(0.72, 0.036 * R))
            c_arg = (np.maximum(np.float32(0.0), -sdf_e) - np.float32(0.32)) * inv_wc
            c_u = np.maximum(np.float32(0.0), np.float32(1.0) - np.float32(0.45) * (c_arg * c_arg))
            cortex = mask * (c_u * c_u)

            # Bright inner refractive sub-membrane pearly highlight ring
            g_arg = (np.maximum(np.float32(0.0), -sdf_e) - np.float32(max(1.3, 0.085 * R))) * inv_wc
            g_u = np.maximum(np.float32(0.0), np.float32(1.0) - np.float32(0.35) * (g_arg * g_arg))
            inner_gleam = mask * (g_u * g_u)

            # Delicate fibrillar mitotic spindle / central-spindle bundles converging into midzone
            if (not completed) and f > 0.05:
                d_sp = np.float32(max(0.45 * R, 1.05 * d))
                # Fan narrows toward the furrow (s_rel = 0) and widens slightly toward daughter poles
                w_local = np.float32(max(1.8, 0.72 * rr)) + np.abs(s_rel) * np.float32(0.42)
                s_sp = np.maximum(np.float32(0.0), np.float32(1.0) - (s_rel / d_sp) ** 2)
                t_norm = t / w_local
                t_sp = np.maximum(np.float32(0.0), np.float32(1.0) - t_norm * t_norm)
                spindle_mask = (s_sp * np.sqrt(np.maximum(np.float32(0.0), s_sp))) * (t_sp * t_sp) * mask
                # Converging fibrillar microtubule rays (phase constant along ray t/w_local!)
                spindle_fib = spindle_mask * (
                    np.float32(0.60) * np.sin(t_norm * np.float32(20.0) + self._bead_p1[i])
                    + np.float32(0.40) * np.cos(t_norm * np.float32(34.0) - self._bead_p2[i])
                )
            else:
                spindle_mask = np.float32(0.0)
                spindle_fib = np.float32(0.0)

            # Fine glistening DIC cytoplasmic vesicles/granules (avoid central spindle clearing)
            clear_zone = np.minimum(
                np.float32(0.88),
                np.float32(0.65) * nuc_mask + np.float32(0.62) * spindle_mask,
            )
            # Crisp refractive glistening vesicles (bright-dark DIC pairs) + subtle micro-granules
            ves_dic = tex_d * T * (np.float32(1.0) - clear_zone)
            fine_gran = (
                np.float32(0.55) * tex_f + np.float32(0.45) * tex_c
            ) * T * (np.float32(1.0) - np.float32(0.55) * spindle_mask)

            # Luminous translucent mitotic sphere tone:
            # Phase-dense rounded mitotic daughter lobes with condensed sister chromatids,
            # fibrillar central-spindle bundles spanning the cleavage furrow, fine cytoplasmic
            # granules, subtle 3D DIC shading, and bright outer phase halo!
            cell_base = (
                np.float32(12.0) * T
                - np.float32(28.0) * mask
                + np.float32(44.0) * dic_dome
                + np.float32(16.0) * inner_gleam
                - np.float32(self._PHASE_CORTEX) * cortex
                + np.float32(self._PHASE_NUC_LIGHT) * nuc_mask
                - np.float32(self._PHASE_NUC_RIM) * nuc_rim
                - np.float32(self._PHASE_NUCLEOLUS) * nucleoli
                - np.float32(62.0) * chromatids
                + np.float32(self._PHASE_SPINDLE) * spindle_mask
                + np.float32(15.0) * spindle_fib
                + np.float32(15.0) * ves_dic
                - np.float32(self._PHASE_MOTTLE + 5.0) * fine_gran
            )

            # Dense midbody / central-spindle bridge right at pinching furrow waist
            if (not completed) and f < 0.55:
                mb_prog = min(1.0, (0.55 - f) / 0.35)
                mb_strength = np.float32(mb_prog * self._PHASE_MIDBODY)
                inv_mbs2 = np.float32(1.0 / (max(1.1, 0.068 * R) ** 2))
                inv_mbt2 = np.float32(1.0 / (max(1.4, 0.88 * rr) ** 2))
                mb_env = np.exp(-(s_rel * s_rel * inv_mbs2 + t2 * inv_mbt2)) * mask
                mb_flank = np.exp(-((np.abs(s_rel) - np.float32(max(1.4, 0.09 * R))) ** 2) * inv_mbs2 - t2 * inv_mbt2) * mask
                cell_base += np.float32(24.0 * mb_prog) * mb_flank - mb_strength * mb_env
            elif completed:
                mb_fade = float(max(0.18, 1.0 - self._scission_age[i] / 22.0))
                inv_mb2 = np.float32(1.0 / (max(1.2, 0.062 * R) ** 2))
                cell_base -= np.float32(0.75 * mb_fade * self._PHASE_MIDBODY) * np.exp(-(s_rel * s_rel + t2) * inv_mb2)

            # Composite dividing cell cleanly over substrate/monolayer
            roi = img[y0:y1, x0:x1]
            target = np.float32(self._PHASE_BG) + cell_base
            img[y0:y1, x0:x1] = roi * (np.float32(1.0) - mask) + target * mask

            # Optical path length field for crisp luminous outer phase halo
            cell_extra = np.float32(0.45) * mask + np.float32(0.60) * T
            np.maximum(extra[y0:y1, x0:x1], cell_extra, out=extra[y0:y1, x0:x1])

        # Bright refractive phase-contrast outer halo from blur(extra) - extra
        halo_diff = fast_blur(extra, self._HALO_WORLD_PX * scale) - extra
        img += np.float32(self._PHASE_HALO + 26.0) * np.maximum(np.float32(0.0), halo_diff)
        img -= np.float32(20.0) * np.maximum(np.float32(0.0), -halo_diff)

        # Subtle off-center Köhler illumination vignetting
        img *= vignette_map((H, W), 0.05, center=self._vig_center, clip=(0.78, 1.04))
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def _render_myosin(
        self, origin_x: float, origin_y: float, scale: float, H: int, W: int
    ) -> np.ndarray:
        """Myosin-II-mRFP fluorescence: faint cortical rim + bright beaded 3D ring."""
        sig = np.zeros((H, W), dtype=np.float32)
        tile_fine, tile_coarse, tile_dic = _get_texture_tiles(scale)

        for i in range(self.n_cells):
            fields = self._cell_local_fields(
                i, origin_x, origin_y, scale, H, W,
                tile_fine, tile_coarse, tile_dic, need_bf_internals=False,
            )
            if fields is None:
                continue
            (
                x0, y0, x1, y1,
                s_rel, t, t2, sdf_e, _sdf_body, mask, T,
                nuc_mask, _nuc_rim, _nucleoli, _chromatids,
                tex_f, tex_c, _tex_d,
                R, rr, r_L, d, f, completed,
            ) = fields

            expr = np.float32(self._myosin_expr[i])

            # 1. Punctate/granular cortical myosin-II rim + cytoplasmic actomyosin mini-filaments
            inv_wc = np.float32(1.0 / max(0.95, 0.048 * R))
            c_arg = (sdf_e + np.float32(0.42)) * inv_wc
            c_u = np.maximum(np.float32(0.0), np.float32(1.0) - np.float32(0.36) * (c_arg * c_arg))
            cort = c_u * c_u
            cort_tex = np.clip(
                np.float32(0.74) + np.float32(0.34) * tex_f + np.float32(0.20) * tex_c,
                np.float32(0.32), np.float32(1.75),
            )
            # Fine speckled cytosolic myosin-II mini-filament pool (authentic live mRFP texture!)
            cyto_puncta = np.clip(tex_f - np.float32(0.35), np.float32(0.0), np.float32(2.4))
            cyto_tex = np.clip(
                np.float32(0.75) + np.float32(0.28) * tex_c + np.float32(0.55) * cyto_puncta,
                np.float32(0.35), np.float32(2.15),
            )

            if completed:
                # Post-scission: cortical myosin on daughters + fading midbody remnant
                mb_rem_fade = np.float32(max(0.0, 1.0 - float(self._scission_age[i]) / 18.0))
                inv_mb2 = np.float32(1.0 / (max(1.3, 0.068 * R) ** 2))
                mb_glow = np.exp(-(s_rel * s_rel + t2) * inv_mb2) * mb_rem_fade
                cell_sig = (
                    (np.float32(24.0) * expr) * cort * cort_tex
                    + (np.float32(8.5) * expr) * T * (np.float32(1.0) - np.float32(0.55) * nuc_mask) * cyto_tex
                    + (np.float32(72.0) * expr) * mb_glow
                )
            else:
                inv_sh2 = np.float32(0.38 / ((0.38 * R) ** 2))
                sh_u = np.maximum(np.float32(0.0), np.float32(1.0) - s_rel * s_rel * inv_sh2)
                shoulder = np.float32(1.0) + np.float32(0.62 * (1.0 - 0.45 * f)) * (sh_u * sh_u)
                cell_sig = (
                    (np.float32(42.0) * expr) * cort * shoulder * cort_tex
                    + (np.float32(14.5) * expr) * T * (np.float32(1.0) - np.float32(0.55) * nuc_mask) * cyto_tex
                )

                # 2. Bright, beaded/filamentous 3D contractile ring at waist
                if rr >= 0.8:
                    peak_frac = self._myosin_peak_frac
                    if f >= 1.0:
                        envelope = 0.0
                    elif f > peak_frac:
                        envelope = (1.0 - f) / max(1.0 - peak_frac, 1e-6)
                    else:
                        envelope = f / max(peak_frac, 1e-6)
                    envelope = float(np.clip(envelope, 0.0, 1.0))
                    ring_amp = np.float32((80.0 + 178.0 * envelope) * float(expr))

                    inv_rr = np.float32(1.0 / max(rr, 0.5))
                    u_c = np.clip(t * inv_rr, np.float32(-0.995), np.float32(0.995))
                    u_c2 = u_c * u_c
                    # Subtle 3D tilted-ring projection (front + dimmer back arc)
                    tilt_amp = np.float32(float(self._ring_tilt[i]) * rr)
                    arc_s = tilt_amp * np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - u_c2))
                    inv_sig2 = np.float32(1.0 / (max(1.25, 0.078 * R) ** 2))
                    ds_f = s_rel - arc_s
                    ds_b = s_rel + arc_s
                    ring_s = (
                        np.float32(0.66) * np.exp(-(ds_f * ds_f) * inv_sig2)
                        + np.float32(0.40) * np.exp(-(ds_b * ds_b) * inv_sig2)
                    )
                    # Smooth algebraic tip cutoff at |t| = rr
                    inv_tw = np.float32(1.0 / max(1.3, 1.1 / scale))
                    tip_u = np.clip(
                        np.float32(0.5) - (np.abs(t) - np.float32(rr)) * inv_tw,
                        np.float32(0.0), np.float32(1.0),
                    )
                    tip_mask = tip_u * tip_u * (np.float32(3.0) - np.float32(2.0) * tip_u)
                    # 3D tangent limb-brightening at the two furrow tips
                    limb = np.float32(0.84) + np.float32(0.42) * (u_c2 * u_c2)
                    # Actomyosin filamentous beading along the contractile ring
                    bead = np.clip(
                        np.float32(0.86)
                        + np.float32(0.16) * np.sin(t * self._bead_f1[i] + self._bead_p1[i])
                        + np.float32(0.11) * np.cos(t * self._bead_f2[i] + self._bead_p2[i])
                        + np.float32(0.18) * tex_f,
                        np.float32(0.55), np.float32(1.48),
                    )
                    cell_sig = cell_sig + ring_amp * ring_s * tip_mask * limb * bead

            sig[y0:y1, x0:x1] += cell_sig

        # Authentic widefield PSF bloom around luminous Myosin-II contractile ring
        sig += np.float32(0.22) * fast_blur(sig, 4.4 * scale) + np.float32(0.08) * fast_blur(sig, 10.5 * scale)

        # Subtle off-center epi-illumination fall-off + soft highlight roll-off + camera dark baseline
        sig *= vignette_map((H, W), 0.05, center=self._vig_center, clip=(0.78, 1.04))
        sig += np.float32(4.5)
        over = np.maximum(sig - np.float32(238.0), np.float32(0.0))
        sig = np.minimum(sig, np.float32(238.0)) + np.float32(16.0) * (
            np.float32(1.0) - np.exp(-over / np.float32(24.0))
        )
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
