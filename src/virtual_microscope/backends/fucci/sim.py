"""FUCCI cell-cycle reporter — backend-specific tissue simulation.

Photorealistic 3-color FUCCI2 + Far-Red H2B live-cell epifluorescence microscopy:
  - mCherry-hCdt1(30/120): nuclear G1 marker (accumulates after post-mitotic
    dark gap, degrades via SCF^Skp2 during early/mid S phase).
  - mVenus-hGem(1/110): nuclear S/G2 marker (rises across S/G2, disperses
    diffusely into rounded cytoplasm upon nuclear-envelope breakdown in
    prometaphase/metaphase with exact equatorial chromosome exclusion, then
    degrades via APC/Cdh1 across anaphase).
  - H2B-miRFP670 (642/670 nm, Far-Red): constitutive chromatin marker visible
    across all cell-cycle phases, rendering mottled interphase chromatin with
    lamina rim, chromocenters & dark nucleoli, PLUS continuous textbook
    mitotic chromosome dynamics (prophase condensation -> prometaphase/metaphase
    plate congression -> anaphase V/C-arched sister-chromatid separation ->
    telophase decondensation -> seamless zero-pop handoff into two growing G1
    daughter nuclei).
  - Phase-contrast monolayer: exact VoronoiSim organic epithelial morphology
    with subtle mitotic cell rounding halos during M-phase.
"""

from __future__ import annotations

import copy

import cv2
import numpy as np

from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.sims.voronoi.voronoi import (
    _NUC_ANGLES,
    _NUC_COS,
    _NUC_SIN,
    _fast_blur,
    _get_texture_tiles,
    _paint_quantized,
)


def _smoothstep(x: float) -> float:
    """C1-smooth Hermite ramp from 0 to 1 on [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


def _fast_psf_bloom(sig: np.ndarray, s: float,
                    w1: float = 0.13, sig1: float = 4.0,
                    w2: float = 0.045, sig2: float = 10.5) -> np.ndarray:
    """Fast 2-scale widefield optical PSF bloom via 2x/4x pyramid downsampling.

    Mathematically equivalent to full-res Gaussian blur for sigma >= 7 px
    (zero Nyquist aliasing) while running ~5x faster on 1024x1024 canvases.
    """
    h, w = sig.shape
    half = cv2.resize(sig, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    b1_half = _fast_blur(half, sig1 * s * 0.5)
    qtr = cv2.resize(half, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    b2_qtr = _fast_blur(qtr, sig2 * s * 0.25)
    b2_half = cv2.resize(b2_qtr, (half.shape[1], half.shape[0]), interpolation=cv2.INTER_LINEAR)
    comb_half = w1 * b1_half + w2 * b2_half
    return cv2.resize(comb_half, (w, h), interpolation=cv2.INTER_LINEAR)


def _polygon_long_axis(poly: np.ndarray, fallback_angle: float) -> float:
    """Return long-axis orientation angle (radians) of a 2D polygon (Hertwig's rule)."""
    if poly is None or len(poly) < 3:
        return float(fallback_angle)
    pts = np.asarray(poly, dtype=np.float64)
    mean = pts.mean(axis=0)
    d = pts - mean
    cxx = float(np.mean(d[:, 0] * d[:, 0]))
    cyy = float(np.mean(d[:, 1] * d[:, 1]))
    cxy = float(np.mean(d[:, 0] * d[:, 1]))
    if np.hypot(cxx - cyy, 2.0 * cxy) < 1e-3:
        return float(fallback_angle)
    return float(0.5 * np.arctan2(2.0 * cxy, cxx - cyy))


def _clip_polygon_halfplane(
    poly: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
    keep_positive: bool = True,
) -> np.ndarray:
    """Sutherland-Hodgman clip of a 2D polygon by a half-plane through ``origin``."""
    n = len(poly)
    if n < 3:
        return np.empty((0, 2), dtype=np.float64)
    sign = 1.0 if keep_positive else -1.0
    ox, oy = float(origin[0]), float(origin[1])
    nx, ny = float(normal[0]) * sign, float(normal[1]) * sign

    out = []
    px, py = float(poly[-1, 0]), float(poly[-1, 1])
    pd = (px - ox) * nx + (py - oy) * ny
    for i in range(n):
        cx, cy = float(poly[i, 0]), float(poly[i, 1])
        cd = (cx - ox) * nx + (cy - oy) * ny
        if cd >= 0.0:
            if pd < 0.0:
                denom = pd - cd
                t = pd / denom if abs(denom) > 1e-12 else 0.5
                out.append((px + t * (cx - px), py + t * (cy - py)))
            out.append((cx, cy))
        elif pd >= 0.0:
            denom = pd - cd
            t = pd / denom if abs(denom) > 1e-12 else 0.5
            out.append((px + t * (cx - px), py + t * (cy - py)))
        px, py, pd = cx, cy, cd

    if len(out) < 3:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(out, dtype=np.float64)


def _polygon_area_centroid(
    poly: np.ndarray, fallback_center: np.ndarray
) -> tuple[float, np.ndarray]:
    """Exact shoelace area and area-weighted centroid for a 2D polygon."""
    if len(poly) < 3:
        return 0.0, np.asarray(fallback_center, dtype=np.float64).copy()
    x = poly[:, 0]
    y = poly[:, 1]
    x2 = np.roll(x, -1)
    y2 = np.roll(y, -1)
    cross = x * y2 - x2 * y
    signed_area = 0.5 * float(np.sum(cross))
    area = abs(signed_area)
    if area <= 1e-6:
        return 0.0, np.asarray(fallback_center, dtype=np.float64).copy()
    inv_6a = 1.0 / (6.0 * signed_area)
    cx = float(np.sum((x + x2) * cross)) * inv_6a
    cy = float(np.sum((y + y2) * cross)) * inv_6a
    return area, np.array([cx, cy], dtype=np.float64)


def _bisect_polygon_halves(
    poly: np.ndarray | None,
    origin: np.ndarray,
    axis_vec: np.ndarray,
    width: float,
    height: float,
    fallback_r: float,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Compute exact half-polygon centroids, areas, and symmetric Voronoi seeds.

    Bisects ``poly`` along the line through ``origin`` perpendicular to
    ``axis_vec``. Placing the two daughter Voronoi seeds symmetrically at
    ``origin ± d_seed * axis_vec`` preserves the exact cleavage bisector while
    centering each seed inside its half-polygon so ``cell_centroids`` after
    division land within ~1 px of the telophase nuclear targets ``c_minus``
    and ``c_plus``.
    """
    orig = np.asarray(origin, dtype=np.float64)
    ax = np.asarray(axis_vec, dtype=np.float64)
    fallback_half_a = max(120.0, 0.5 * np.pi * fallback_r * fallback_r)
    fallback_d = float(np.clip(0.40 * fallback_r, 5.5, 18.0))

    if poly is not None and len(poly) >= 3:
        pts = np.asarray(poly, dtype=np.float64)
        p_minus = _clip_polygon_halfplane(pts, orig, ax, keep_positive=False)
        p_plus = _clip_polygon_halfplane(pts, orig, ax, keep_positive=True)
        a_minus, c_minus = _polygon_area_centroid(p_minus, orig - fallback_d * ax)
        a_plus, c_plus = _polygon_area_centroid(p_plus, orig + fallback_d * ax)
    else:
        a_minus, a_plus = 0.0, 0.0
        c_minus = orig - fallback_d * ax
        c_plus = orig + fallback_d * ax

    if a_minus < 40.0 or a_plus < 40.0:
        a_minus = fallback_half_a
        a_plus = fallback_half_a
        c_minus = orig - fallback_d * ax
        c_plus = orig + fallback_d * ax

    d_minus = max(0.0, float(-np.dot(c_minus - orig, ax)))
    d_plus = max(0.0, float(np.dot(c_plus - orig, ax)))
    d_seed = float(np.clip(
        0.5 * (d_minus + d_plus),
        max(5.0, 0.30 * fallback_r),
        min(0.54 * fallback_r, 22.0),
    ))

    # Clamp telophase targets safely inside FOV margins.
    # Placing Voronoi seeds directly at the exact half-polygon centroids
    # (c_minus, c_plus) minimizes Lloyd energy so post-division cell_centroids
    # land right on the telophase daughter nuclei with minimal recoil.
    pad = 10.0
    c_minus = np.array([
        np.clip(c_minus[0], pad, width - pad),
        np.clip(c_minus[1], pad, height - pad),
    ], dtype=np.float64)
    c_plus = np.array([
        np.clip(c_plus[0], pad, width - pad),
        np.clip(c_plus[1], pad, height - pad),
    ], dtype=np.float64)
    seed_minus = c_minus.copy()
    seed_plus = c_plus.copy()
    return c_minus, c_plus, float(a_minus), float(a_plus), seed_minus, seed_plus


class FucciSim(DynamicVoronoiSim):
    """DynamicVoronoiSim with photorealistic 3-color FUCCI2 + Far-Red H2B."""

    wellplate_step_dt: float = 0.5

    # ── Exposure & sCMOS sensor model ─────────────────────────────────────

    def _apply_exposure(self, viewport: np.ndarray, exposure: float,
                        intensity: float) -> np.ndarray:
        """Linear photon-collection scaling: ``(exposure / 50.0) * intensity``.

        ``intensity=0`` (or ``exposure=0``) produces a dark frame.
        ``exposure=50, intensity=1`` is unity gain (full 8-bit dynamic range
        without arbitrary 2x ceiling), so ``exposure=10 / 50 / 150`` and
        ``intensity=0 / 1 / 2`` scale proportionally.
        """
        scale = max(0.0, float(exposure) / 50.0) * max(0.0, float(intensity))
        self._last_exposure_scale = scale
        if scale <= 1e-6:
            return np.zeros_like(viewport)
        return np.clip(viewport.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)

    def _make_fucci_fpn(self, shape: tuple[int, int]) -> np.ndarray:
        """Cached sCMOS fixed-pattern dark-frame texture at viewport resolution.

        Models per-pixel dark-offset variation plus subtle line-by-line column
        FPN characteristic of scientific CMOS cameras (Orca-Flash / Zyla).
        """
        cache = getattr(self, "_fucci_fpn_cache", None)
        if cache is not None and cache[0] == shape:
            return cache[1]
        rng = np.random.default_rng(int(self.seed) + 5151)
        fpn = rng.normal(0.0, 0.75, shape).astype(np.float32)
        col = rng.normal(0.0, 0.28, (1, shape[1])).astype(np.float32)
        composite = fpn + col
        self._fucci_fpn_cache = (shape, composite)
        return composite

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Apply viewport-scale sCMOS shot+read noise and FPN on FUCCI/H2B channels.

        BF / phase-contrast (mode 0) is already noised by VoronoiSim's optical
        pipeline. FUCCI/H2B fluorescence modes bypass that pipeline, so we apply
        realistic signal-dependent shot noise, read noise, faint column FPN,
        and a minimal dark-current bias here at viewport scale.
        """
        if viewport.ndim == 3:
            viewport = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)

        gem_id = getattr(self, "_geminin_mode_id", None)
        cdt1_id = getattr(self, "_cdt1_mode_id", None)
        h2b_id = getattr(self, "_h2b_mode_id", None)
        if self.mode in (gem_id, cdt1_id, h2b_id) and self.mode is not None:
            scale = float(getattr(self, "_last_exposure_scale", 1.0))
            if scale <= 1e-6:
                return np.zeros(viewport.shape, dtype=np.uint8)
            shape = viewport.shape
            sig = viewport.astype(np.float32)
            fpn = self._make_fucci_fpn(shape)
            ch_salt = 8888 if self.mode == gem_id else (9999 if self.mode == cdt1_id else 7777)
            shot_rng = np.random.default_rng(
                int(self.seed)
                + int(getattr(self, "_snap_count", 0)) * 97
                + ch_salt
            )
            # Signal-dependent Poisson-like shot noise + read noise floor
            sigma_map = np.sqrt(np.maximum(sig, 0.0) * 0.12 + 0.85)
            shot = shot_rng.normal(0.0, 1.0, shape).astype(np.float32) * sigma_map
            # Subtle camera dark-bias pedestal (scales gently to 0 at dark)
            pedestal = 2.2 * min(scale, 1.0)
            out = sig + fpn * min(scale, 1.0) + shot + pedestal
            return np.clip(out, 0.0, 255.0).astype(np.uint8)
        return super()._finalize_output(viewport)

    # ── FUCCI reporter setup ──────────────────────────────────────────────

    def enable_fucci_reporter(self, g1_duration: int = 8, s_duration: int = 5,
                               g2_duration: int = 4, m_duration: int = 2,
                               division_on_m: bool = True, core=None,
                               max_cells: int | None = None):
        """Enable 3-color FUCCI2 + Far-Red H2B-miRFP670 cell-cycle reporter.

        Assigns each cell a continuous cell-cycle state (G1/S/G2/M) and tracks
        smooth progression across phases:
          - mCherry-Cdt1 (ORANGE LED + mCherry(587/610) filter): bright nuclear
            G1, smoothly degrades through early/mid S (yellow/amber overlap).
          - mVenus-Geminin (CYAN LED + mVenus(515/527) filter): rises through
            S/G2, redistributes diffusely through rounded cytoplasm upon NEBD
            in prometaphase/metaphase (with exact equatorial chromosome
            exclusion), then degrades smoothly via APC/C across anaphase.
          - H2B-miRFP670 (RED LED + miRFP670(642/670) filter): constitutive
            far-red chromatin marker visible in every cell across all phases,
            showing continuous textbook prophase -> metaphase -> anaphase ->
            telophase chromosome segregation with seamless post-mitotic handoff.

        Args:
            g1_duration: Time units in G1 phase (default 8).
            s_duration: Time units in S phase (default 5).
            g2_duration: Time units in G2 phase (default 4).
            m_duration: Time units in M phase (default 2).
            division_on_m: If True, cells divide at end of M phase.
            core: Optional PyMMCore-like core object for channel registration.
            max_cells: Contact-inhibition carrying capacity (default
                ``max(int(initial_n_cells * 2.5), 180)``). Once reached,
                cells arrest in G1/quiescence instead of dividing unboundedly.
        """
        # Snapshot RNG state on first enable so calling enable_fucci_reporter()
        # again (e.g. to override phase durations) is deterministic & idempotent.
        if getattr(self, "_fucci_rng_init_state", None) is None:
            self._fucci_rng_init_state = copy.deepcopy(self.rng.bit_generator.state)
        else:
            self.rng.bit_generator.state = copy.deepcopy(self._fucci_rng_init_state)

        self._fucci_enabled = True
        self.exclude_ghosts_from_voronoi = True
        self._fucci_division_on_m = division_on_m
        self._fucci_perfusion_arrest = False
        self._fucci_max_cells = (
            int(max_cells)
            if max_cells is not None
            else max(int(self.n_cells * 1.45), 185)
        )
        self._fucci_total_divisions = 0
        self._fucci_total_extrusions = 0
        self._fucci_extrusion_accum = 0.0

        # All FUCCI/H2B channels register as custom extra channels so none
        # routes to generic mode 1 (DAPI) or mode 2 (membrane).
        self._mode_map = {}

        # Phase durations (in simulation time units)
        self._fucci_durations = {
            0: g1_duration,   # G1
            1: s_duration,    # S
            2: g2_duration,   # G2
            3: m_duration,    # M
        }
        total_cycle = float(g1_duration + s_duration + g2_duration + m_duration)

        # Phase names for ground truth
        self._fucci_phase_names = {0: "G1", 1: "S", 2: "G2", 3: "M"}

        # Per-cell continuous phase state
        self._fucci_phase = np.zeros(self.n_cells, dtype=int)
        self._fucci_timer = np.zeros(self.n_cells, dtype=float)

        # Asynchronous continuous initialization across full cell cycle
        for i in range(self.n_cells):
            if not self.alive[i]:
                continue
            t = float(self.rng.uniform(0.0, total_cycle))
            if t < g1_duration:
                self._fucci_phase[i] = 0
                self._fucci_timer[i] = t
            elif t < g1_duration + s_duration:
                self._fucci_phase[i] = 1
                self._fucci_timer[i] = t - g1_duration
            elif t < g1_duration + s_duration + g2_duration:
                self._fucci_phase[i] = 2
                self._fucci_timer[i] = t - g1_duration - s_duration
            else:
                self._fucci_phase[i] = 3
                self._fucci_timer[i] = t - g1_duration - s_duration - g2_duration

        # Per-cell mitotic spindle axis (Hertwig's rule: cell long axis)
        self._fucci_mitosis_axis = np.zeros(self.n_cells, dtype=float)
        for i in range(self.n_cells):
            fallback = float(self._nuc_orient[i]) if i < len(self._nuc_orient) else 0.0
            poly = self.cell_polygons[i] if i < len(self.cell_polygons) else None
            self._fucci_mitosis_axis[i] = _polygon_long_axis(poly, fallback)

        # Representative phase lookup tables (kept for backward compatibility)
        self._fucci_nuc_intensity = {
            0: 0.95,   # G1: mCherry-Cdt1 bright
            1: 0.58,   # S: degrading Cdt1 → amber/yellow overlap
            2: 0.015,  # G2: Cdt1 fully degraded
            3: 0.015,  # M: Cdt1 absent
        }
        self._fucci_mem_intensity = {
            0: 0.05, 1: 0.05, 2: 0.05, 3: 0.05,
        }
        self._fucci_geminin_intensity_values = {
            0: 0.015, 1: 0.55, 2: 0.92, 3: 0.95,
        }

        self._geminin_intensity = np.full(self.n_cells, 0.015, dtype=float)
        self._fucci_mitotic_blend = np.zeros(self.n_cells, dtype=float)

        # Post-mitotic dark gap (~15% of G1) and seamless birth-handoff relaxation
        self._fucci_post_mitotic_gap_steps = max(
            1.0, 0.15 * float(self._fucci_durations[0])
        )
        self._fucci_post_mitotic_timer = np.zeros(self.n_cells, dtype=float)
        self._fucci_birth_relax_dur = max(2.0, 0.22 * float(self._fucci_durations[0]))
        self._fucci_birth_age = np.full(self.n_cells, 999.0, dtype=float)
        self._fucci_birth_r_ratio = np.ones(self.n_cells, dtype=float)
        self._fucci_pending_handoffs: list[tuple[int, np.ndarray, float, float, float]] = []

        # Natural intercellular expression heterogeneity (lognormal, lineage-stable)
        self._fucci_expr_noise = self.rng.lognormal(
            mean=0.0, sigma=0.26, size=self.n_cells
        ).clip(0.50, 1.48)
        # Subtle independent per-fluorophore expression ratio (creates rich
        # orange → amber → chartreuse variety in early-S double-positive cells)
        self._fucci_cdt1_bias = self.rng.lognormal(
            mean=0.0, sigma=0.10, size=self.n_cells
        ).clip(0.80, 1.25)
        self._fucci_gem_bias = self.rng.lognormal(
            mean=0.0, sigma=0.10, size=self.n_cells
        ).clip(0.80, 1.25)
        # Constitutive H2B-miRFP670 histone expression (tighter heterogeneity)
        self._fucci_h2b_expr = self.rng.lognormal(
            mean=0.0, sigma=0.13, size=self.n_cells
        ).clip(0.76, 1.28)
        # Biological per-cell G1 progression-rate heterogeneity (keeps confluent
        # monolayers permanently asynchronous instead of phase-locking over time;
        # S/G2/M stay tightly conserved as in real mammalian cell cycles).
        self._fucci_g1_rate = self.rng.lognormal(
            mean=0.0, sigma=0.22, size=self.n_cells
        ).clip(0.58, 1.65)

        # Lazy render caches
        self._fucci_shared_cache = None
        self._fucci_mitosis_cache = None
        self._fucci_cdt1_dirty = True
        self._fucci_geminin_dirty = True
        self._fucci_h2b_dirty = True

        # Populate initial continuous intensities BEFORE registering channels
        self._apply_fucci_intensities()

        # Register (or reuse) FUCCI + Far-Red H2B channels (FPbase exact:
        # mVenus 515/527, mCherry 587/610, miRFP670 642/670)
        if getattr(self, "_geminin_mode_id", None) in self._extra_channels:
            self._extra_channels[self._geminin_mode_id]["image"] = None
        else:
            self._geminin_mode_id = self.add_channel(
                "mVenus-Geminin", None,
                filter_label="mVenus(515/527)", led_label="CYAN",
            )
        if getattr(self, "_cdt1_mode_id", None) in self._extra_channels:
            self._extra_channels[self._cdt1_mode_id]["image"] = None
        else:
            self._cdt1_mode_id = self.add_channel(
                "mCherry-Cdt1", None,
                filter_label="mCherry(587/610)", led_label="ORANGE",
            )
        if getattr(self, "_h2b_mode_id", None) in self._extra_channels:
            self._extra_channels[self._h2b_mode_id]["image"] = None
        else:
            self._h2b_mode_id = self.add_channel(
                "H2B-miRFP670", None,
                filter_label="miRFP670(642/670)", led_label="RED",
            )
        if core is not None:
            core.defineConfig("Channel", "mVenus-Geminin",
                              "LED", "Label", "CYAN")
            core.defineConfig("Channel", "mVenus-Geminin",
                              "Filter Wheel", "Label", "mVenus(515/527)")
            core.defineConfig("Channel", "mCherry-Cdt1",
                              "LED", "Label", "ORANGE")
            core.defineConfig("Channel", "mCherry-Cdt1",
                              "Filter Wheel", "Label", "mCherry(587/610)")
            core.defineConfig("Channel", "H2B-miRFP670",
                              "LED", "Label", "RED")
            core.defineConfig("Channel", "H2B-miRFP670",
                              "Filter Wheel", "Label", "miRFP670(642/670)")

        # Register simulation hooks (guard against duplicate registration)
        if self._advance_fucci not in self._step_hooks:
            self._step_hooks.append(self._advance_fucci)
        self._render_hooks[self._geminin_mode_id] = self._render_fucci_geminin_full
        self._render_hooks[self._cdt1_mode_id] = self._render_fucci_cdt1_full
        self._render_hooks[self._h2b_mode_id] = self._render_fucci_h2b_full
        if self._fucci_on_divide not in self._divide_hooks:
            self._divide_hooks.append(self._fucci_on_divide)

        # Declare FPbase sample fluorophores for modular MicroscopeRig spectral mixing
        self._sample_fluorophores = [
            SampleFluorophore("cdt1", self._cdt1_mode_id, "mCherry"),
            SampleFluorophore("geminin", self._geminin_mode_id, "mVenus"),
            SampleFluorophore("h2b", self._h2b_mode_id, "miRFP670"),
        ]
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None

    def on_mount(self, rig) -> None:
        """Auto-enable FUCCI2 + Far-Red H2B reporters when mounted directly onto a MicroscopeRig."""
        if not getattr(self, "_fucci_enabled", False):
            kw = getattr(self, "_fucci_init_kwargs", None) or {}
            self.enable_fucci_reporter(
                g1_duration=kw.get("g1_duration", 30),
                s_duration=kw.get("s_duration", 15),
                g2_duration=kw.get("g2_duration", 10),
                m_duration=kw.get("m_duration", 8),
                division_on_m=kw.get("division_on_m", True),
                core=None,
            )

    # ── Lazy per-channel caching & invalidation ───────────────────────────

    def _invalidate_fucci_cache(self) -> None:
        """Mark FUCCI/H2B fluorescence channels and shared caches dirty."""
        self._fucci_shared_cache = None
        self._fucci_mitosis_cache = None
        self._fucci_cdt1_dirty = True
        self._fucci_geminin_dirty = True
        self._fucci_h2b_dirty = True

    def _recompute_tissue(self):
        """Recompute Voronoi tessellation and apply seamless mitotic handoff."""
        super()._recompute_tissue()

        if getattr(self, "_fucci_enabled", False):
            # 1. Exact zero-discontinuity handoff for freshly divided daughters
            handoffs = getattr(self, "_fucci_pending_handoffs", None)
            if handoffs:
                for idx, target_pos, target_r, target_ori, target_asp in handoffs:
                    if idx >= self.n_cells or not self.alive[idx]:
                        continue
                    self._nuc_orient[idx] = float(target_ori)
                    self._nuc_aspect[idx] = float(target_asp)
                    r_vor = max(3.0, float(self.nucleus_radii[idx]))
                    r_ratio = float(np.clip(target_r / r_vor, 0.52, 1.20))
                    if idx < len(self._fucci_birth_r_ratio):
                        self._fucci_birth_r_ratio[idx] = r_ratio
                    r_eff = max(3.0, r_vor * r_ratio)
                    # Pin daughter nucleus center EXACTLY to telophase target_pos
                    # (relaxes smoothly back toward cell center over early G1)
                    dx = float(target_pos[0]) - float(self.cell_centroids[idx, 0])
                    dy = float(target_pos[1]) - float(self.cell_centroids[idx, 1])
                    dist = float(np.hypot(dx, dy))
                    self._nuc_offset_frac[idx] = min(dist / max(r_eff, 1.0), 1.45)
                    self._nuc_offset_angle[idx] = float(np.arctan2(dy, dx))
                handoffs.clear()

            # 2. Smooth post-mitotic nuclear growth from compact telophase -> G1
            birth_age = getattr(self, "_fucci_birth_age", None)
            birth_ratio = getattr(self, "_fucci_birth_r_ratio", None)
            relax_dur = float(getattr(self, "_fucci_birth_relax_dur", 6.0))
            if birth_age is not None and birth_ratio is not None and relax_dur > 0.0:
                m = min(self.n_cells, len(birth_age), len(birth_ratio))
                for idx in range(m):
                    if not self.alive[idx]:
                        continue
                    age = float(birth_age[idx])
                    if age < relax_dur:
                        b = _smoothstep(age / relax_dur)
                        scale = float(birth_ratio[idx]) * (1.0 - b) + b
                        self.nucleus_radii[idx] = max(
                            3.0, float(self.nucleus_radii[idx]) * scale
                        )

        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None
        self._invalidate_fucci_cache()

    def _invalidate_render_cache(self) -> None:
        """Invalidate all cached renders (e.g. on modality switch)."""
        super()._invalidate_render_cache()
        self._invalidate_fucci_cache()

    def _render_for_mode(self, mode):
        """True lazy per-channel rendering for FUCCI + Far-Red H2B.

        Only renders the requested channel on cache miss — avoiding redundant
        rendering of unused Voronoi channels (DAPI mode 1, membrane mode 2)
        and avoiding rendering sibling fluorescence channels when only one is
        snapped.
        """
        want_ws = self._voronoi_work_scale()
        last_ws = getattr(self, "_voronoi_last_ws", None)
        if last_ws is not None and last_ws != want_ws:
            self._invalidate_render_cache()

        if getattr(self, "_fucci_enabled", False) and not self.live_pipeline:
            gem_id = getattr(self, "_geminin_mode_id", None)
            cdt1_id = getattr(self, "_cdt1_mode_id", None)
            h2b_id = getattr(self, "_h2b_mode_id", None)
            if mode == 0:
                if self._bf_full is None:
                    self._bf_full = self._render_bf_full()
                return self._bf_full
            if mode == gem_id and gem_id is not None:
                if (getattr(self, "_fucci_geminin_dirty", True)
                        or self._extra_channels[gem_id]["image"] is None):
                    self._extra_channels[gem_id]["image"] = (
                        self._render_fucci_geminin_full()
                    )
                    self._fucci_geminin_dirty = False
                return self._extra_channels[gem_id]["image"]
            if mode == cdt1_id and cdt1_id is not None:
                if (getattr(self, "_fucci_cdt1_dirty", True)
                        or self._extra_channels[cdt1_id]["image"] is None):
                    self._extra_channels[cdt1_id]["image"] = (
                        self._render_fucci_cdt1_full()
                    )
                    self._fucci_cdt1_dirty = False
                return self._extra_channels[cdt1_id]["image"]
            if mode == h2b_id and h2b_id is not None:
                if (getattr(self, "_fucci_h2b_dirty", True)
                        or self._extra_channels[h2b_id]["image"] is None):
                    self._extra_channels[h2b_id]["image"] = (
                        self._render_fucci_h2b_full()
                    )
                    self._fucci_h2b_dirty = False
                return self._extra_channels[h2b_id]["image"]
        return super()._render_for_mode(mode)

    # ── Phase-contrast & unified transmitted-optics mitotic rounding ──────

    def _augment_transmitted_fields_full(
        self,
        opd: np.ndarray,
        absorb: np.ndarray,
        scatter: np.ndarray,
        tx_scale: int,
    ) -> None:
        """Add elevated spherical refractive mitotic cell domes during M-phase."""
        if not getattr(self, "_fucci_enabled", False):
            return
        phases = getattr(self, "_fucci_phase", None)
        if phases is None or not np.any((phases[:self.n_cells] == 3) & self.alive[:self.n_cells]):
            return

        s = float(tx_scale)
        h, w = opd.shape
        m_dur = max(1e-3, float(self._fucci_durations.get(3, 8)))
        arrest_phase = getattr(self, "_fucci_arrest_phase", None)

        for idx in range(self.n_cells):
            if not self.alive[idx] or int(phases[idx]) != 3:
                continue
            timer = float(self._fucci_timer[idx])
            u = min(1.0, max(0.0, timer / m_dur))
            if arrest_phase == 3 and timer >= m_dur:
                u = 0.44
            if u < 0.20:
                round_w = 0.0
            elif u < 0.36:
                round_w = _smoothstep((u - 0.20) / 0.16)
            elif u < 0.80:
                round_w = 1.0
            else:
                round_w = 1.0 - _smoothstep((u - 0.80) / 0.20)
            if round_w <= 0.02:
                continue

            _theta, origin, _cm, _cp, _rm, _rp, _, _ = (
                self._compute_cell_mitosis_geometry(idx)
            )
            r_nuc = float(self.nucleus_radii[idx]) if idx < len(self.nucleus_radii) else 9.0
            r_mit = max(10.0, r_nuc * 1.50) * s
            cx = float(origin[0]) * s
            cy = float(origin[1]) * s

            pad = int(np.ceil(r_mit * 1.45)) + 3
            x0 = max(0, int(cx) - pad)
            y0 = max(0, int(cy) - pad)
            x1 = min(w, int(cx) + pad + 1)
            y1 = min(h, int(cy) + pad + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            yy, xx = np.ogrid[y0:y1, x0:x1]
            dx = (xx - cx).astype(np.float32)
            dy = (yy - cy).astype(np.float32)
            rr = np.hypot(dx, dy)
            rn = rr / max(float(r_mit), 1.0)
            inside_m = rn < 1.0
            sphere = np.zeros_like(rr, dtype=np.float32)
            sphere[inside_m] = np.sqrt(np.clip(1.0 - rn[inside_m] ** 2, 0.0, 1.0))
            cortex_ring = np.exp(-((rn - 0.96) / 0.11) ** 2).astype(np.float32)
            body_blend = np.clip((1.05 - rn) / 0.25, 0.0, 1.0)
            body_blend = body_blend * body_blend * (3.0 - 2.0 * body_blend)

            # Smooth spherical mitotic dome replaces flattened interphase nucleus
            roi_opd = opd[y0:y1, x0:x1]
            target_opd = np.float32(0.42) + np.float32(0.72) * sphere + np.float32(0.14) * cortex_ring
            opd[y0:y1, x0:x1] = (
                roi_opd * (np.float32(1.0) - np.float32(0.72 * round_w) * body_blend)
                + target_opd * np.float32(0.72 * round_w) * body_blend
            )
            scatter[y0:y1, x0:x1] += np.float32(0.55 * round_w) * cortex_ring
            absorb[y0:y1, x0:x1] += np.float32(0.08 * round_w) * sphere

    def _render_bf_full(self) -> np.ndarray:
        """Render phase-contrast monolayer with realistic mitotic rounding halos."""
        bf = super()._render_bf_full()
        if not getattr(self, "_fucci_enabled", False):
            return bf

        phases = getattr(self, "_fucci_phase", None)
        if phases is None or not np.any((phases[:self.n_cells] == 3) & self.alive[:self.n_cells]):
            return bf

        s = float(self.internal_scale)
        is_bgr = (bf.ndim == 3)
        out_u8 = (bf[:, :, 0] if is_bgr else bf).copy()
        h, w = out_u8.shape
        modified = False

        m_dur = max(1e-3, float(self._fucci_durations.get(3, 8)))
        arrest_phase = getattr(self, "_fucci_arrest_phase", None)

        for idx in range(self.n_cells):
            if not self.alive[idx] or int(phases[idx]) != 3:
                continue
            timer = float(self._fucci_timer[idx])
            u = min(1.0, max(0.0, timer / m_dur))
            if arrest_phase == 3 and timer >= m_dur:
                u = 0.44
            # Mitotic rounding envelope: ramps in during prometaphase, softens in late telophase
            if u < 0.20:
                round_w = 0.0
            elif u < 0.36:
                round_w = _smoothstep((u - 0.20) / 0.16)
            elif u < 0.80:
                round_w = 1.0
            else:
                round_w = 1.0 - _smoothstep((u - 0.80) / 0.20)
            if round_w <= 0.02:
                continue

            theta, origin, c_minus, c_plus, r_tm, r_tp, _, _ = (
                self._compute_cell_mitosis_geometry(idx)
            )
            r_nuc = float(self.nucleus_radii[idx]) if idx < len(self.nucleus_radii) else 9.0
            r_mit = max(10.0, r_nuc * 1.55) * s
            cx = float(origin[0]) * s
            cy = float(origin[1]) * s

            # Local ROI for fast O(1) mitotic phase-bright halo + NEBD clearing
            pad = int(np.ceil(r_mit * 1.75)) + 4
            x0 = max(0, int(cx) - pad)
            y0 = max(0, int(cy) - pad)
            x1 = min(w, int(cx) + pad + 1)
            y1 = min(h, int(cy) + pad + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            yy, xx = np.ogrid[y0:y1, x0:x1]
            dx = (xx - cx).astype(np.float32)
            dy = (yy - cy).astype(np.float32)
            rr = np.hypot(dx, dy)
            ang_m = np.arctan2(dy, dx)
            # Subtle organic wobble so the rounded mitotic cell never reads as a geometric circle
            r_eff = r_mit * (1.0 + 0.045 * np.cos(2.0 * ang_m + float(idx) * 1.3) + 0.03 * np.sin(3.0 * ang_m - float(idx) * 0.7))
            rn = rr / np.maximum(r_eff, np.float32(1.0))

            # Soft rounded mitotic dome clears the dissolved interphase nucleus while keeping subtle grain
            body_mask = np.clip((1.04 - rn) / 0.28, 0.0, 1.0)
            body_mask = body_mask * body_mask * (3.0 - 2.0 * body_mask)
            # Organic phase-contrast mitotic rounding halo: crisp narrow dark cortex + luminous outer Becke halo
            cortex_dark = np.exp(-((rn - 0.94) / 0.10) ** 2).astype(np.float32)
            halo_ring = np.exp(-((rn - 1.12) / 0.19) ** 2).astype(np.float32) * (0.85 + 0.15 * np.cos(ang_m + float(idx)))
            # Delicate central optical-density dimple over condensed metaphase plate
            center_shad = np.exp(-(rn / 0.42) ** 2).astype(np.float32)

            roi = out_u8[y0:y1, x0:x1].astype(np.float32)
            mean_bg = float(np.clip(np.median(roi), 102.0, 148.0))
            roi_new = roi * (1.0 - 0.52 * round_w * body_mask) + (mean_bg + 6.0) * (0.52 * round_w * body_mask)
            roi_new += (30.0 * round_w) * halo_ring - (16.0 * round_w) * cortex_dark - (7.0 * round_w) * center_shad
            out_u8[y0:y1, x0:x1] = np.clip(roi_new, 0.0, 255.0).astype(np.uint8)
            modified = True

        if not modified:
            return bf
        if is_bgr:
            return cv2.cvtColor(out_u8, cv2.COLOR_GRAY2BGR)
        return out_u8

    # ── Shared nuclear geometry & chromatin cache (exact voronoi match) ───

    def _compute_cell_mitosis_geometry(
        self, idx: int
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray]:
        """Compute exact mitotic spindle axis, telophase daughter nuclear targets,
        radii, and symmetric Voronoi seeds for cell ``idx`` (in world coordinates).

        Shared between the continuous H2B/Geminin renderer and ``_advance_fucci``
        so the telophase end-state at ``u == 1.0`` matches the newborn G1
        daughters with 0.0 px discontinuity.
        """
        if hasattr(self, "_fucci_mitosis_axis") and idx < len(self._fucci_mitosis_axis):
            theta = float(self._fucci_mitosis_axis[idx])
        elif idx < len(self._nuc_orient):
            theta = float(self._nuc_orient[idx]) + 0.5 * np.pi
        else:
            theta = 0.0
        axis_vec = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)

        if idx < len(self.cell_centroids):
            origin = self.cell_centroids[idx].astype(np.float64)
        else:
            origin = self.centers[idx].astype(np.float64)

        poly = self.cell_polygons[idx] if idx < len(self.cell_polygons) else None
        cell_area = float(self.cell_areas[idx]) if idx < len(self.cell_areas) else 1600.0
        cell_r = float(np.sqrt(max(cell_area, 100.0) / np.pi))

        c_minus, c_plus, a_minus, a_plus, seed_minus, seed_plus = _bisect_polygon_halves(
            poly, origin, axis_vec, float(self.width), float(self.height), cell_r
        )
        # Telophase daughter nuclei start slightly compact (~0.88x steady-state G1 radius)
        # and grow smoothly over early G1
        r_telo_minus = max(
            3.2, 0.88 * float(np.sqrt(max(a_minus, 60.0) / np.pi)) * float(self.nucleus_fraction)
        )
        r_telo_plus = max(
            3.2, 0.88 * float(np.sqrt(max(a_plus, 60.0) / np.pi)) * float(self.nucleus_fraction)
        )
        return theta, origin, c_minus, c_plus, r_telo_minus, r_telo_plus, seed_minus, seed_plus

    def _sample_tile_at_scale(
        self, tile2x: np.ndarray, tile_n: int, h: int, w: int,
        idxs: np.ndarray, polys_list: list, anchors: np.ndarray,
    ) -> np.ndarray:
        """Anchor a periodic texture tile per nucleus on an (h, w) canvas."""
        tex = np.zeros((h, w), dtype=np.float32)
        for idx, pts, anc in zip(idxs, polys_list, anchors):
            if len(pts) < 3:
                continue
            x0 = max(0, int(pts[:, 0].min()) - 1)
            y0 = max(0, int(pts[:, 1].min()) - 1)
            x1 = min(w, int(pts[:, 0].max()) + 2)
            y1 = min(h, int(pts[:, 1].max()) + 2)
            bw, bh = x1 - x0, y1 - y0
            if bw <= 0 or bh <= 0:
                continue
            ox_cell = int(self._cell_tex_off[idx, 0] * tile_n)
            oy_cell = int(self._cell_tex_off[idx, 1] * tile_n)
            ox = (x0 - int(round(float(anc[0]))) + ox_cell) % tile_n
            oy = (y0 - int(round(float(anc[1]))) + oy_cell) % tile_n
            if bw <= tile_n and bh <= tile_n:
                tex[y0:y1, x0:x1] = tile2x[oy:oy + bh, ox:ox + bw]
            else:
                ix = (np.arange(bw) + ox) % tile_n
                iy = (np.arange(bh) + oy) % tile_n
                tex[y0:y1, x0:x1] = tile2x[:tile_n, :tile_n][iy[:, None], ix[None, :]]
        return tex

    def _render_nucleoli_at_scale(
        self, h: int, w: int, r_scale: float,
        idxs: np.ndarray, centers: np.ndarray, radii: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        """Render VoronoiSim's exact nucleoli coordinates on an (h, w) canvas."""
        canvas = np.zeros((h, w), dtype=np.uint8)
        meta_all = getattr(self, "_cell_nucleoli_meta", [])
        for j, (idx, (ncx, ncy), r_i) in enumerate(zip(idxs, centers, radii)):
            wj = float(weights[j]) if weights is not None else 1.0
            if wj <= 0.01:
                continue
            asp = float(self._nuc_aspect[idx])
            ori = float(self._nuc_orient[idx])
            co, so = np.cos(ori), np.sin(ori)
            meta_i = meta_all[idx] if idx < len(meta_all) else None
            for ni, (ang, dist_f, rad_f) in enumerate(self._cell_nucleoli[idx]):
                nr = rad_f * r_i
                if nr < 0.5:
                    continue
                lx = dist_f * r_i * asp * np.cos(ang)
                ly = dist_f * r_i * np.sin(ang)
                px = ncx + lx * co - ly * so
                py = ncy + lx * so + ly * co
                if meta_i is not None and ni < len(meta_i):
                    e_asp, e_deg, dens = meta_i[ni]
                else:
                    e_asp, e_deg, dens = 1.22, 25.0 * ni, 0.85
                ax_maj = max(1, int(round(nr * np.sqrt(e_asp) * 4.0)))
                ax_min = max(1, int(round((nr / np.sqrt(e_asp)) * 4.0)))
                val = int(np.clip(round(dens * wj * 255.0), 0, 255))
                if val <= 0:
                    continue
                cv2.ellipse(
                    canvas,
                    (int(round(px * 4.0)), int(round(py * 4.0))),
                    (ax_maj, ax_min),
                    float(e_deg), 0.0, 360.0,
                    val, -1, lineType=cv2.LINE_AA, shift=2,
                )
        return _fast_blur(canvas.astype(np.float32) * (1.0 / 255.0), 0.564 * r_scale)

    def _get_fucci_shared_cache(self) -> dict:
        """Build or return cached nuclear geometry, nucleoli, and chromatin.

        Uses VoronoiSim's exact `_build_nucleus_geometry` and `_cell_nucleoli`
        so all fluorescence channels align pixel-for-pixel with the
        phase-contrast nuclei and nucleoli. Renders at `r_scale = min(s, 2)`
        (2x super-sampled over world pixels, strictly above Nyquist for the
        widefield optical PSF) for fast fluorescence synthesis.
        """
        cache = getattr(self, "_fucci_shared_cache", None)
        if cache is not None:
            return cache

        r_scale_int = max(1, min(int(self.internal_scale), 2))
        r_scale = float(r_scale_int)
        ratio = r_scale / float(self.internal_scale)
        h = int(self.height * r_scale_int)
        w = int(self.width * r_scale_int)
        n = self.n_cells
        self._ensure_cell_looks()

        renderable = getattr(self, "_renderable", None)
        alive_mask = np.asarray(self.alive[:n], dtype=bool)
        if renderable is not None:
            vis_mask = alive_mask & np.asarray(renderable[:n], dtype=bool)
        else:
            vis_mask = alive_mask

        tiles = _get_texture_tiles(r_scale_int)
        tile_n = tiles["n"]

        # Faint cytoplasmic autofluorescence silhouette (gives subtle dark-
        # charcoal tissue depth instead of sterile pure-zero void)
        autofluo = np.zeros((h, w), dtype=np.float32)
        cell_polys = [
            np.rint(poly * r_scale).astype(np.int32)
            for i, poly in enumerate(self.render_polygons[:n])
            if len(poly) >= 3 and vis_mask[i]
        ]
        if cell_polys:
            cm = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(cm, cell_polys, 255, lineType=cv2.LINE_AA)
            cyto_med = tiles["cyto_med"][:tile_n, :tile_n]
            cyto_fine = tiles["cyto_fine"][:tile_n, :tile_n]
            ry = (h + tile_n - 1) // tile_n
            rx = (w + tile_n - 1) // tile_n
            cyto_tiled = np.tile(cyto_med, (ry, rx))[:h, :w]
            fine_tiled = np.tile(cyto_fine, (ry, rx))[:h, :w]
            # Subtle intercellular dark seams so contiguous monolayer silhouettes read organically
            seam_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.polylines(seam_u8, cell_polys, True, 255, thickness=max(1, int(round(0.75 * r_scale))), lineType=cv2.LINE_AA)
            seam_f = _fast_blur(seam_u8.astype(np.float32) * (1.0 / 255.0), 0.65 * r_scale)
            autofluo = (
                (cm.astype(np.float32) * (1.0 / 255.0))
                * np.clip(7.5 + 1.8 * cyto_tiled + 1.0 * fine_tiled, 2.0, 12.0)
                * np.clip(1.0 - 0.72 * seam_f, 0.18, 1.0)
            )

        # Exact organic oval nuclear geometry matching voronoi.py phase contrast
        nuc_idxs, nuc_centers_i, nuc_radii_i, nuc_polys_i = self._build_nucleus_geometry(
            renderable=vis_mask,
            positive_mask=self.has_nucleus_marker,
        )
        nuc_centers = nuc_centers_i * ratio
        nuc_radii = nuc_radii_i * ratio
        nuc_polys_f = nuc_polys_i * ratio

        if len(nuc_idxs) > 0:
            # 4 concentric shells for smooth 3D oblate-spheroid dome integral
            c_exp = nuc_centers[:, None, :]
            d_poly = nuc_polys_f - c_exp
            polys_outer = [np.rint(c_exp[j] + 1.02 * d_poly[j]).astype(np.int32)
                           for j in range(len(nuc_idxs))]
            polys_mid1 = [np.rint(c_exp[j] + 0.85 * d_poly[j]).astype(np.int32)
                          for j in range(len(nuc_idxs))]
            polys_mid2 = [np.rint(c_exp[j] + 0.66 * d_poly[j]).astype(np.int32)
                          for j in range(len(nuc_idxs))]
            polys_core = [np.rint(c_exp[j] + 0.44 * d_poly[j]).astype(np.int32)
                          for j in range(len(nuc_idxs))]

            # Shared chromatin texture anchored to each nucleus
            chrom_tex = self._sample_tile_at_scale(
                tiles["chromatin"], tile_n, h, w, nuc_idxs, polys_outer, nuc_centers,
            )
            fine_tex = self._sample_tile_at_scale(
                tiles["cyto_fine"], tile_n, h, w, nuc_idxs, polys_outer, nuc_centers,
            )

            # Per-cell nucleoli visibility weight (dissolves smoothly during prophase,
            # starts soft in newborn early-G1 daughters and deepens over early G1)
            nucl_weights = np.ones(len(nuc_idxs), dtype=np.float32)
            phases = getattr(self, "_fucci_phase", None)
            timers = getattr(self, "_fucci_timer", None)
            m_dur = max(1e-3, float(self._fucci_durations.get(3, 8))) if hasattr(self, "_fucci_durations") else 8.0
            birth_age = getattr(self, "_fucci_birth_age", None)
            relax_dur = float(getattr(self, "_fucci_birth_relax_dur", 6.0))
            arrest_phase = getattr(self, "_fucci_arrest_phase", None)
            if phases is not None and timers is not None:
                for j, idx in enumerate(nuc_idxs):
                    if idx < len(phases):
                        ph = int(phases[idx])
                        if ph == 3:
                            tm = float(timers[idx])
                            u = 0.44 if (arrest_phase == 3 and tm >= m_dur) else min(1.0, max(0.0, tm / m_dur))
                            nucl_weights[j] = float(1.0 - _smoothstep(u / 0.16))
                        elif ph == 0 and birth_age is not None and idx < len(birth_age):
                            age = float(birth_age[idx])
                            if age < relax_dur:
                                b = _smoothstep(age / relax_dur)
                                nucl_weights[j] = float(0.54 + 0.46 * b)

            # Exact nucleolar voids (pixel-for-pixel match with phase contrast!)
            nucleoli = self._render_nucleoli_at_scale(
                h, w, r_scale, nuc_idxs, nuc_centers, nuc_radii,
                weights=nucl_weights,
            )
            nucleoli_wide = _fast_blur(nucleoli, 0.95 * r_scale)
            perinuc_rim = np.maximum(0.0, nucleoli_wide - nucleoli)

            # Precompute combined chromatin + perinucleolar + crisp dark nucleolar cavities
            # once per step so Cdt1, Geminin, and H2B skip redundant full-frame array ops
            fucci_chrom = np.clip(
                1.0 + 0.30 * chrom_tex + 0.15 * fine_tex + 0.18 * np.maximum(chrom_tex - 0.45, 0.0),
                0.44, 1.56,
            )
            fucci_mod = fucci_chrom * (1.0 + 0.34 * perinuc_rim) * (1.0 - 0.80 * nucleoli)
            h2b_chrom = np.clip(
                1.0 + 0.32 * chrom_tex + 0.16 * fine_tex + 0.30 * np.maximum(chrom_tex - 0.40, 0.0),
                0.44, 1.62,
            )
            h2b_mod = h2b_chrom * (1.0 + 0.42 * perinuc_rim) * (1.0 - 0.88 * nucleoli)
        else:
            polys_outer = []
            polys_mid1 = []
            polys_mid2 = []
            polys_core = []
            chrom_tex = np.zeros((h, w), dtype=np.float32)
            fine_tex = np.zeros((h, w), dtype=np.float32)
            nucleoli = np.zeros((h, w), dtype=np.float32)
            perinuc_rim = np.zeros((h, w), dtype=np.float32)
            fucci_mod = np.ones((h, w), dtype=np.float32)
            h2b_mod = np.ones((h, w), dtype=np.float32)

        cache = {
            "h": h,
            "w": w,
            "r_scale": r_scale,
            "autofluo": autofluo,
            "nuc_idxs": nuc_idxs,
            "nuc_centers": nuc_centers,
            "nuc_radii": nuc_radii,
            "nuc_polys_f": nuc_polys_f,
            "polys_outer": polys_outer,
            "polys_mid1": polys_mid1,
            "polys_mid2": polys_mid2,
            "polys_core": polys_core,
            "chrom_tex": chrom_tex,
            "fine_tex": fine_tex,
            "nucleoli": nucleoli,
            "perinuc_rim": perinuc_rim,
            "fucci_mod": fucci_mod,
            "h2b_mod": h2b_mod,
            "tiles": tiles,
            "tile_n": tile_n,
        }
        self._fucci_shared_cache = cache
        return cache

    # ── Continuous textbook mitotic chromatin synthesis (H2B + Geminin) ───

    def _get_fucci_mitosis_cache(self, shared: dict) -> dict:
        """Synthesize continuous prophase -> telophase chromatin for all M-phase cells.

        Renders each mitotic cell on a tight local ROI (~96x96 px) rather than
        blurring full 1024x1024 canvases (~15x faster) and caches the result
        per step so H2B-miRFP670 and mVenus-Geminin share exact chromosome
        geometry pixel-for-pixel.
        """
        cache = getattr(self, "_fucci_mitosis_cache", None)
        if cache is not None:
            return cache

        h, w = shared["h"], shared["w"]
        s = float(shared["r_scale"])
        nuc_idxs = shared["nuc_idxs"]
        nuc_centers = shared["nuc_centers"]
        nuc_radii = shared["nuc_radii"]
        tiles = shared["tiles"]
        tile_n = shared["tile_n"]

        mit_h2b = np.zeros((h, w), dtype=np.float32)
        mit_excl = np.zeros((h, w), dtype=np.float32)
        inter_h2b_weight = np.ones(len(nuc_idxs), dtype=np.float32)

        phases = getattr(self, "_fucci_phase", None)
        timers = getattr(self, "_fucci_timer", None)
        if phases is None or timers is None or len(nuc_idxs) == 0:
            res = {
                "mit_h2b": mit_h2b,
                "mit_excl": mit_excl,
                "inter_h2b_weight": inter_h2b_weight,
            }
            self._fucci_mitosis_cache = res
            return res

        m_dur = max(1e-3, float(self._fucci_durations.get(3, 8)))
        arrest_phase = getattr(self, "_fucci_arrest_phase", None)
        h2b_expr = getattr(self, "_fucci_h2b_expr", None)
        division_on_m = bool(getattr(self, "_fucci_division_on_m", True))
        # Homeostatic extrusion balances ongoing mitoses at carrying capacity so
        # dividing cells ALWAYS separate sister chromatids cleanly in anaphase/telophase.
        can_split = division_on_m

        base_scale = 122.0  # Interphase G1 H2B brightness baseline (~122/255)
        chrom_tile2x = tiles["chromatin"]
        golden = 2.399963229728653

        for j, idx in enumerate(nuc_idxs):
            if idx >= len(phases) or int(phases[idx]) != 3:
                continue

            tm = float(timers[idx])
            arrested_m = (arrest_phase == 3 and tm >= m_dur)
            u = 0.44 if arrested_m else min(1.0, max(0.0, tm / m_dur))

            expr_i = float(h2b_expr[idx]) if (h2b_expr is not None and idx < len(h2b_expr)) else 1.0
            base_g1 = base_scale * expr_i

            # Smoothly dissolve the interphase oval background during prophase (u: 0 -> 0.30)
            inter_h2b_weight[j] = float(1.0 - _smoothstep(u / 0.30))

            # Shared mitotic geometry (exact match with _advance_fucci at u == 1.0!)
            theta, _, c_minus_w, c_plus_w, r_tm_w, r_tp_w, _, _ = (
                self._compute_cell_mitosis_geometry(int(idx))
            )
            ax = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
            eq = np.array([-np.sin(theta), np.cos(theta)], dtype=np.float64)

            nc_inter = nuc_centers[j].astype(np.float64)
            r_inter = float(nuc_radii[j])
            c_minus = c_minus_w * s
            c_plus = c_plus_w * s
            if can_split:
                mid_c = 0.5 * (c_minus + c_plus)
                r_tm = r_tm_w * s
                r_tp = r_tp_w * s
            else:
                mid_c = nc_inter.copy()
                c_minus = nc_inter.copy()
                c_plus = nc_inter.copy()
                r_tm = r_inter
                r_tp = r_inter

            # Smooth center glide from interphase nuclear center -> spindle midpoint
            c_glide = _smoothstep(u / 0.34)
            cell_c = nc_inter * (1.0 - c_glide) + mid_c * c_glide

            # ── Stage weights (all C1-continuous across [0, 1]) ───────────
            # Smooth overlap between condensing chromosomes & reforming telophase domes
            if u < 0.25:
                w_chrom = _smoothstep(u / 0.25)
            elif u < 0.74:
                w_chrom = 1.0
            else:
                w_chrom = 1.0 - _smoothstep((u - 0.74) / 0.20)

            # Condensation brightness multiplier (interphase G2=1.14 -> prophase 1.54
            # -> metaphase 1.98 -> anaphase 1.88 -> early telophase 1.38)
            if u < 0.25:
                cond_gain = 1.14 + 0.40 * _smoothstep(u / 0.25)
            elif u < 0.45:
                cond_gain = 1.54 + 0.44 * _smoothstep((u - 0.25) / 0.20)
            elif u < 0.74:
                cond_gain = 1.98 - 0.10 * _smoothstep((u - 0.45) / 0.29)
            else:
                cond_gain = 1.88 - 0.50 * _smoothstep((u - 0.74) / 0.20)

            cong = _smoothstep((u - 0.20) / 0.24)
            sep = _smoothstep((u - 0.45) / 0.32) if can_split else 0.0
            drag = _smoothstep(sep / 0.24) if sep > 0.0 else 0.0
            t_telo = _smoothstep((u - 0.70) / 0.28)
            arm_tuck = 1.0 - 0.62 * _smoothstep((u - 0.74) / 0.18)

            # Tight local ROI bounding mother nucleus + both daughter telophase poles
            all_x = (nc_inter[0], c_minus[0], c_plus[0], mid_c[0])
            all_y = (nc_inter[1], c_minus[1], c_plus[1], mid_c[1])
            pad = int(np.ceil(max(r_inter, r_tm, r_tp) * 2.2 + 8.0 * s))
            x0 = max(0, int(np.floor(min(all_x))) - pad)
            y0 = max(0, int(np.floor(min(all_y))) - pad)
            x1 = min(w, int(np.ceil(max(all_x))) + pad + 1)
            y1 = min(h, int(np.ceil(max(all_y))) + pad + 1)
            rw, rh = x1 - x0, y1 - y0
            if rw <= 2 or rh <= 2:
                continue
            off_roi = np.array([float(x0), float(y0)], dtype=np.float64)

            # ── 1. Condensed parametric chromosomes (Prophase -> Early Telophase) ──
            if w_chrom > 0.01:
                arms_roi = np.zeros((rh, rw), dtype=np.float32)
                core_roi = np.zeros((rh, rw), dtype=np.float32)

                crng = np.random.default_rng(int(self.seed) + int(idx) * 997 + 313)
                n_chrom = 18
                asp_i = float(self._nuc_aspect[idx])
                ori_i = float(self._nuc_orient[idx])
                co_i, so_i = np.cos(ori_i), np.sin(ori_i)
                plate_half = 1.14 * r_inter

                # Crisp feathery individual chromosome arms (avoids solid white bar fusion!)
                thick_arm = max(1, int(round(0.068 * r_inter)))
                core_rad_px = max(1, int(round(0.095 * r_inter * 4.0)))
                chrom_amp = base_g1 * cond_gain * w_chrom

                # Generate prophase anchors & sort by equatorial projection so
                # congression glides smoothly onto the plate with ZERO center crossing!
                pro_list = []
                for k in range(n_chrom):
                    frac_r = np.sqrt((k + 0.5) / n_chrom) * 0.80
                    ang_f = k * golden + float(crng.uniform(-0.35, 0.35))
                    lx_p = frac_r * r_inter * asp_i * np.cos(ang_f)
                    ly_p = frac_r * r_inter * np.sin(ang_f)
                    pro_off = np.array([
                        lx_p * co_i - ly_p * so_i,
                        lx_p * so_i + ly_p * co_i,
                    ], dtype=np.float64)
                    pro_ang = float(crng.uniform(0.0, 2.0 * np.pi))
                    pro_bend = float(crng.uniform(-1.0, 1.0)) * (0.20 * r_inter)
                    pro_len = float(crng.uniform(0.40, 0.60)) * r_inter
                    eq_proj = float(np.dot(pro_off, eq))
                    pro_list.append((eq_proj, pro_off, pro_ang, pro_bend, pro_len))
                pro_list.sort(key=lambda item: item[0])

                for k, (_, pro_off, pro_ang, pro_bend, pro_len) in enumerate(pro_list):
                    y_norm = -1.0 + 2.0 * (k + 0.5) / n_chrom
                    y_slot = (y_norm + float(crng.uniform(-0.08, 0.08))) * plate_half
                    x_jit = float(crng.uniform(-0.15, 0.15)) * r_inter
                    arm_len1 = float(crng.uniform(0.36, 0.58)) * r_inter
                    arm_len2 = float(crng.uniform(0.34, 0.54)) * r_inter
                    flare1 = float(crng.uniform(0.18, 0.58))
                    flare2 = float(crng.uniform(-0.58, -0.18))
                    meta_sign = 1.0 if crng.random() < 0.5 else -1.0
                    bend_k = float(crng.uniform(-0.16, 0.16))
                    cb = float(crng.uniform(0.78, 1.18))

                    meta_off = x_jit * ax + y_slot * eq
                    base_off = pro_off * (1.0 - cong) + meta_off * cong

                    if sep <= 1e-4:
                        ctr = cell_c + base_off - off_roi
                        u_dir = np.array([np.cos(pro_ang), np.sin(pro_ang)], dtype=np.float64)
                        u_perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)
                        t_vals = (-1.0, -0.5, 0.0, 0.5, 1.0)
                        pro_pts = [
                            ctr + (0.5 * tv * pro_len) * u_dir + (pro_bend * np.sin(np.pi * tv)) * u_perp
                            for tv in t_vals
                        ]

                        a_dir1 = ax * meta_sign + flare1 * eq
                        a_dir1 /= max(np.linalg.norm(a_dir1), 1e-6)
                        a_dir2 = -ax * meta_sign + flare2 * eq
                        a_dir2 /= max(np.linalg.norm(a_dir2), 1e-6)
                        meta_pts = [
                            ctr + arm_len1 * a_dir1 + (bend_k * arm_len1) * eq,
                            ctr + 0.52 * arm_len1 * a_dir1,
                            ctr,
                            ctr + 0.52 * arm_len2 * a_dir2,
                            ctr + arm_len2 * a_dir2 - (bend_k * arm_len2) * eq,
                        ]
                        pts_f = np.array([
                            pp * (1.0 - cong) + mp * cong
                            for pp, mp in zip(pro_pts, meta_pts)
                        ], dtype=np.float64)
                        pts_i = np.rint(pts_f * 4.0).astype(np.int32).reshape(-1, 1, 2)

                        val_arm = float(chrom_amp * cb * (0.80 + 0.14 * cong))
                        val_core = float(chrom_amp * cb * (0.35 + 0.62 * cong))
                        cv2.polylines(
                            arms_roi, [pts_i], False, val_arm,
                            thickness=thick_arm, lineType=cv2.LINE_AA, shift=2,
                        )
                        if cong > 0.12:
                            kc = (int(round(ctr[0] * 4.0)), int(round(ctr[1] * 4.0)))
                            cv2.circle(
                                core_roi, kc, core_rad_px,
                                val_core, -1, lineType=cv2.LINE_AA, shift=2,
                            )
                    else:
                        y_lat = y_slot * (1.0 - 0.34 * sep) * (1.0 - 0.38 * (1.0 - arm_tuck))
                        bow = 0.16 * (y_norm * y_norm) * r_inter * sep

                        for pole_sign, target_pole in ((-1.0, c_minus), (1.0, c_plus)):
                            pole_vec = target_pole - mid_c
                            pole_dist = float(np.linalg.norm(pole_vec))
                            dir_pole = (
                                pole_vec / pole_dist if pole_dist > 1e-4 else pole_sign * ax
                            )
                            eq_pole = np.array([-dir_pole[1], dir_pole[0]], dtype=np.float64)
                            # Keep clean dark equatorial spindle gap between separating chromatid brushes
                            sep_eff = min(1.0, sep * 1.12 + 0.14 * _smoothstep(sep / 0.18))
                            kin_pos = (
                                mid_c - off_roi
                                + (sep_eff * pole_dist - bow) * dir_pole
                                + (x_jit * (1.0 - 0.85 * sep)) * dir_pole
                                + y_lat * eq_pole
                            )

                            fan_base = 0.24 * y_norm * (1.0 - 0.30 * sep)
                            trail_dir1 = -dir_pole + (flare1 * 0.80 + fan_base) * eq_pole
                            trail_dir1 /= max(np.linalg.norm(trail_dir1), 1e-6)
                            trail_dir2 = -dir_pole + (flare2 * 0.80 + fan_base) * eq_pole
                            trail_dir2 /= max(np.linalg.norm(trail_dir2), 1e-6)

                            m_dir1 = ax * meta_sign + flare1 * eq
                            m_dir1 /= max(np.linalg.norm(m_dir1), 1e-6)
                            m_dir2 = -ax * meta_sign + flare2 * eq
                            m_dir2 /= max(np.linalg.norm(m_dir2), 1e-6)

                            d1 = m_dir1 * (1.0 - drag) + trail_dir1 * drag
                            d1 /= max(np.linalg.norm(d1), 1e-6)
                            d2 = m_dir2 * (1.0 - drag) + trail_dir2 * drag
                            d2 /= max(np.linalg.norm(d2), 1e-6)

                            # Compact trailing arms so opposing sister chromatids never overlap mid-spindle
                            ana_stretch = 0.68 + 0.14 * np.sin(np.pi * min(1.0, sep))
                            l1 = arm_len1 * ana_stretch * arm_tuck
                            l2 = arm_len2 * ana_stretch * arm_tuck

                            tip1 = kin_pos + l1 * d1
                            mid1 = kin_pos + 0.52 * l1 * d1 + (0.07 * l1 * y_norm) * eq_pole
                            tip2 = kin_pos + l2 * d2
                            mid2 = kin_pos + 0.52 * l2 * d2 + (0.07 * l2 * y_norm) * eq_pole

                            pts_v = np.array([tip1, mid1, kin_pos, mid2, tip2], dtype=np.float64)
                            pts_vi = np.rint(pts_v * 4.0).astype(np.int32).reshape(-1, 1, 2)

                            val_arm = float(chrom_amp * cb * 0.84)
                            val_core = float(chrom_amp * cb * 0.94)
                            cv2.polylines(
                                arms_roi, [pts_vi], False, val_arm,
                                thickness=thick_arm, lineType=cv2.LINE_AA, shift=2,
                            )
                            kc = (int(round(kin_pos[0] * 4.0)), int(round(kin_pos[1] * 4.0)))
                            cv2.circle(
                                core_roi, kc, max(2, int(round(core_rad_px * 0.90))),
                                val_core, -1, lineType=cv2.LINE_AA, shift=2,
                            )

                arms_soft = _fast_blur(arms_roi, 0.26 * s)
                core_soft = _fast_blur(core_roi, 0.36 * s)
                chrom_sig = np.maximum(arms_soft, 0.72 * core_soft) + 0.22 * core_soft
                mit_h2b[y0:y1, x0:x1] += chrom_sig
                excl_roi = np.clip(_fast_blur(chrom_sig, 0.95 * s) / 170.0, 0.0, 1.0)
                mit_excl[y0:y1, x0:x1] = np.maximum(mit_excl[y0:y1, x0:x1], excl_roi)

            # ── 2. Reforming Telophase Daughter Nuclei (u: 0.70 -> 1.00) ──
            if t_telo > 0.01:
                dome_roi = np.zeros((rh, rw), dtype=np.float32)
                rim_roi = np.zeros((rh, rw), dtype=np.float32)
                nucl_roi = np.zeros((rh, rw), dtype=np.float32)

                telo_ori = theta + 0.5 * np.pi
                telo_asp = 1.18
                co_t, so_t = np.cos(telo_ori), np.sin(telo_ori)
                telo_amp = base_g1 * (1.50 - 0.28 * t_telo) * t_telo
                telo_nucl_w = 0.54 * _smoothstep((u - 0.78) / 0.22)

                poles = (
                    [(0, c_minus, r_tm), (1, c_plus, r_tp)]
                    if can_split
                    else [(0, nc_inter, r_inter)]
                )
                for pole_id, pc_world, r_target in poles:
                    pc = pc_world - off_roi
                    r_cur = r_target * (0.76 + 0.24 * t_telo)
                    lx = (r_cur * telo_asp) * _NUC_COS
                    ly = r_cur * _NUC_SIN
                    px = pc[0] + lx * co_t - ly * so_t
                    py = pc[1] + lx * so_t + ly * co_t
                    poly_f = np.column_stack([px, py])

                    for frac, shell_w in ((1.02, 0.34), (0.85, 0.62), (0.66, 0.85), (0.44, 1.00)):
                        sp_f = pc[None, :] + frac * (poly_f - pc[None, :])
                        sp_i = np.rint(sp_f * 4.0).astype(np.int32)
                        cv2.fillPoly(
                            dome_roi, [sp_i], float(telo_amp * shell_w),
                            lineType=cv2.LINE_AA, shift=2,
                        )

                    rim_f = pc[None, :] + 0.90 * (poly_f - pc[None, :])
                    rim_i = np.rint(rim_f * 4.0).astype(np.int32)
                    cv2.polylines(
                        rim_roi, [rim_i], True, float(telo_amp * 0.22),
                        thickness=max(1, int(round(0.65 * s))),
                        lineType=cv2.LINE_AA, shift=2,
                    )

                    if telo_nucl_w > 0.02:
                        if pole_id == 0 and idx < len(self._cell_nucleoli):
                            n_specs = self._cell_nucleoli[idx]
                        else:
                            nrng = np.random.default_rng(int(self.seed) + int(idx) * 733 + 19)
                            n_cnt = int(nrng.integers(2, 4))
                            n_specs = [
                                (float(nrng.uniform(0, 2 * np.pi)),
                                 float(nrng.uniform(0.18, 0.45)),
                                 float(nrng.uniform(0.16, 0.24)))
                                for _ in range(n_cnt)
                            ]
                        for ang_n, dist_n, rad_n in n_specs:
                            nr = rad_n * r_cur
                            if nr < 0.5:
                                continue
                            nlx = dist_n * r_cur * telo_asp * np.cos(ang_n)
                            nly = dist_n * r_cur * np.sin(ang_n)
                            npx = pc[0] + nlx * co_t - nly * so_t
                            npy = pc[1] + nlx * so_t + nly * co_t
                            ax_n = max(1, int(round(nr * 4.0)))
                            cv2.ellipse(
                                nucl_roi,
                                (int(round(npx * 4.0)), int(round(npy * 4.0))),
                                (ax_n, ax_n), 0.0, 0.0, 360.0,
                                float(0.85 * telo_nucl_w), -1,
                                lineType=cv2.LINE_AA, shift=2,
                            )

                telo_dome = _fast_blur(dome_roi, 1.10 * s)
                telo_rim = _fast_blur(rim_roi, 0.80 * s)
                # Sample anchored chromatin tile directly on the local ROI
                ox_c = int(self._cell_tex_off[idx, 0] * tile_n)
                oy_c = int(self._cell_tex_off[idx, 1] * tile_n)
                ox = (x0 - int(round(float(mid_c[0]))) + ox_c) % tile_n
                oy = (y0 - int(round(float(mid_c[1]))) + oy_c) % tile_n
                if rw <= tile_n and rh <= tile_n:
                    telo_tex = chrom_tile2x[oy:oy + rh, ox:ox + rw]
                else:
                    ix = (np.arange(rw) + ox) % tile_n
                    iy = (np.arange(rh) + oy) % tile_n
                    telo_tex = chrom_tile2x[:tile_n, :tile_n][iy[:, None], ix[None, :]]

                telo_chrom_mod = np.clip(
                    1.0 + 0.25 * telo_tex + 0.26 * np.maximum(telo_tex - 0.44, 0.0),
                    0.56, 1.52,
                )
                telo_nucl = _fast_blur(_fast_blur(nucl_roi, 0.45 * s), 0.34 * s)
                telo_nucl_wide = _fast_blur(telo_nucl, 0.95 * s)
                telo_perinuc = np.maximum(0.0, telo_nucl_wide - telo_nucl)

                telo_sig = (telo_dome + telo_rim) * telo_chrom_mod
                telo_sig *= (1.0 + 0.32 * telo_perinuc)
                telo_sig *= (1.0 - 0.78 * np.clip(telo_nucl, 0.0, 1.0))
                mit_h2b[y0:y1, x0:x1] += telo_sig

        res = {
            "mit_h2b": mit_h2b,
            "mit_excl": mit_excl,
            "inter_h2b_weight": inter_h2b_weight,
        }
        self._fucci_mitosis_cache = res
        return res

    # ── Photorealistic FUCCI & H2B fluorescence renderers ─────────────────

    def _render_mitotic_cytoplasm(
        self,
        h: int,
        w: int,
        r_scale: float,
        mit_idxs: np.ndarray,
        mit_centers: np.ndarray,
        mit_radii: np.ndarray,
        mit_vals: np.ndarray,
        tiles: dict,
        tile_n: int,
        mit_excl: np.ndarray | None = None,
    ) -> np.ndarray:
        """Render diffuse cytoplasmic mVenus-Geminin for post-NEBD mitotic cells.

        Real M-phase cells round up as the nuclear envelope breaks down,
        diluting the nuclear Geminin pool into a softer, wider spherical
        cytoplasmic glow (~0.44x peak intensity of compact G2 nuclei) with
        equatorial chromosome exclusion aligned pixel-for-pixel with the
        Far-Red H2B mitotic chromosomes.
        """
        s = float(r_scale)
        if len(mit_idxs) == 0:
            return np.zeros((h, w), dtype=np.float32)

        vmax = max(1.0, float(mit_vals.max()))
        v_norm = np.clip(mit_vals / vmax, 0.0, 1.0).astype(np.float32)

        # Center rounded mitotic cytoplasm on each cell's spindle midpoint
        cyto_centers = mit_centers.copy()
        for j, idx in enumerate(mit_idxs):
            _, origin_w, c_minus_w, c_plus_w, _, _, _, _ = (
                self._compute_cell_mitosis_geometry(int(idx))
            )
            cyto_centers[j] = 0.5 * (c_minus_w + c_plus_w) * s

        # Rounded mitotic cell polygons (~1.62x nuclear radius, subtle wobble)
        r_mit = mit_radii * 1.62
        ori = self._nuc_orient[mit_idxs]
        harm = self._cell_nuc_harmonics[mit_idxs]
        wobble = (
            1.0
            + 0.45 * harm[:, 0:1] * np.cos(2.0 * _NUC_ANGLES[None, :] + harm[:, 1:2])
            + 0.45 * harm[:, 2:3] * np.cos(3.0 * _NUC_ANGLES[None, :] + harm[:, 3:4])
        )
        lx = (r_mit * 1.04)[:, None] * wobble * _NUC_COS[None, :]
        ly = (r_mit * 0.96)[:, None] * wobble * _NUC_SIN[None, :]
        co = np.cos(ori)[:, None]
        so = np.sin(ori)[:, None]

        polys_f = np.empty((len(mit_idxs), len(_NUC_ANGLES), 2), dtype=np.float32)
        polys_f[..., 0] = cyto_centers[:, 0:1] + lx * co - ly * so
        polys_f[..., 1] = cyto_centers[:, 1:2] + lx * so + ly * co

        c_exp = cyto_centers[:, None, :]
        d_poly = polys_f - c_exp
        p_out = [np.rint(c_exp[j] + d_poly[j]).astype(np.int32)
                 for j in range(len(mit_idxs))]
        p_mid = [np.rint(c_exp[j] + 0.78 * d_poly[j]).astype(np.int32)
                 for j in range(len(mit_idxs))]
        p_core = [np.rint(c_exp[j] + 0.50 * d_poly[j]).astype(np.int32)
                  for j in range(len(mit_idxs))]

        # Soft 3D spherical dome (computed only inside the tight bounding box of mitotic cells)
        all_pts = np.vstack(p_out)
        pad_b = int(np.ceil(6.0 * s)) + 4
        bx0 = max(0, int(all_pts[:, 0].min()) - pad_b)
        by0 = max(0, int(all_pts[:, 1].min()) - pad_b)
        bx1 = min(w, int(all_pts[:, 0].max()) + pad_b + 1)
        by1 = min(h, int(all_pts[:, 1].max()) + pad_b + 1)
        bw, bh = bx1 - bx0, by1 - by0
        if bw <= 0 or bh <= 0:
            return np.zeros((h, w), dtype=np.float32)

        off_b = np.array([bx0, by0], dtype=np.int32)
        p_out_r = [p - off_b for p in p_out]
        p_mid_r = [p - off_b for p in p_mid]
        p_core_r = [p - off_b for p in p_core]

        dome_u8 = np.zeros((bh, bw), dtype=np.uint8)
        _paint_quantized(dome_u8, p_out_r, 0.36 * v_norm, bins=48)
        _paint_quantized(dome_u8, p_mid_r, 0.74 * v_norm, bins=48)
        _paint_quantized(dome_u8, p_core_r, 1.00 * v_norm, bins=48)
        dome = _fast_blur(dome_u8.astype(np.float32) * (1.0 / 255.0), 1.85 * s) * vmax

        # Subtle mitotic cell cortex rim (softly defines the rounded cell edge)
        rim_u8 = np.zeros((bh, bw), dtype=np.uint8)
        rim_t = max(1, int(round(0.75 * s)))
        q_rim = np.clip(np.rint(v_norm * 16), 0, 16).astype(np.int32)
        for k in np.unique(q_rim):
            if k <= 0:
                continue
            grp = [p_out_r[j] for j in np.flatnonzero(q_rim == k)]
            cv2.polylines(
                rim_u8, grp, True, int(round(k * 255.0 / 16.0)),
                thickness=rim_t, lineType=cv2.LINE_AA,
            )
        rim = _fast_blur(rim_u8.astype(np.float32) * (1.0 / 255.0), 1.1 * s) * vmax

        mit_roi = dome + 0.14 * rim

        # Granular cytoplasmic texture inside mitotic sphere
        cyto_tex = self._sample_tile_at_scale(
            tiles["cyto_med"], tile_n, bh, bw,
            mit_idxs, p_out_r, cyto_centers - off_b.astype(np.float32),
        )
        mit_roi *= np.clip(1.0 + 0.16 * cyto_tex, 0.72, 1.30)

        # Exact chromosome exclusion aligned pixel-for-pixel with H2B mitotic plate
        if mit_excl is not None:
            mit_roi *= (1.0 - 0.52 * mit_excl[by0:by1, bx0:bx1])

        mit_sig = np.zeros((h, w), dtype=np.float32)
        mit_sig[by0:by1, bx0:bx1] = mit_roi
        return mit_sig

    def _render_fucci_nuclear_full(self, intensity_arr,
                                    rng_offset: int = 0,
                                    brightness_scale: float = 200.0,
                                    apply_expr_noise: bool = True,
                                    mitotic_redistribute: bool = False) -> np.ndarray:
        """Render a photorealistic FUCCI nuclear fluorescence channel.

        Features:
          - Exact VoronoiSim organic oval nuclear geometry & nucleolar voids.
          - Smooth 4-shell 3D lens-shaped intensity dome.
          - Cached periodic Fourier chromatin mottling + heterochromatin foci.
          - Perinucleolar heterochromatin rim + crisp dark nucleolar voids.
          - Smooth post-NEBD cytoplasmic dispersion in M-phase (Geminin only),
            with chromosome exclusion aligned pixel-for-pixel with H2B.
          - Multi-scale widefield epifluorescence PSF bloom.
        """
        shared = self._get_fucci_shared_cache()
        h, w = shared["h"], shared["w"]
        s = shared["r_scale"]

        img = shared["autofluo"].copy()
        nuc_idxs = shared["nuc_idxs"]
        if len(nuc_idxs) == 0 or intensity_arr is None:
            img_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
            if (h, w) != (self._ih, self._iw):
                img_u8 = cv2.resize(img_u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
            return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)

        arr = np.asarray(intensity_arr, dtype=np.float32)
        valid_len = len(arr)
        vals = np.where(
            nuc_idxs < valid_len,
            arr[np.minimum(nuc_idxs, max(0, valid_len - 1))],
            0.015,
        ).astype(np.float32)

        if apply_expr_noise:
            expr = getattr(self, "_fucci_expr_noise", None)
            if expr is not None:
                e_len = len(expr)
                vals = vals * expr[np.minimum(nuc_idxs, max(0, e_len - 1))].astype(np.float32)
            if mitotic_redistribute:
                bias = getattr(self, "_fucci_gem_bias", None)
                if bias is not None:
                    b_len = len(bias)
                    vals = vals * bias[np.minimum(nuc_idxs, max(0, b_len - 1))].astype(np.float32)

        vals = np.clip(vals, 0.0, 1.55)

        # Split nuclear vs post-NEBD mitotic cytoplasmic pool (Geminin only)
        if mitotic_redistribute and hasattr(self, "_fucci_mitotic_blend"):
            mb_arr = self._fucci_mitotic_blend
            m_len = len(mb_arr)
            mit_blend = mb_arr[np.minimum(nuc_idxs, max(0, m_len - 1))].astype(np.float32)
            mit_blend = np.clip(mit_blend, 0.0, 1.0)
        else:
            mit_blend = np.zeros(len(nuc_idxs), dtype=np.float32)

        inter_vals = vals * (1.0 - mit_blend)
        sig = np.zeros((h, w), dtype=np.float32)

        # ── 1. Interphase 3D domed chromatin-textured nuclei ──────────────
        max_inter = float(inter_vals.max()) if len(inter_vals) else 0.0
        if max_inter > 1e-4:
            vmax = max(1.0, max_inter)
            v_norm = np.clip(inter_vals / vmax, 0.0, 1.0)

            dome_u8 = np.zeros((h, w), dtype=np.uint8)
            _paint_quantized(dome_u8, shared["polys_outer"], 0.48 * v_norm, bins=64)
            _paint_quantized(dome_u8, shared["polys_mid1"], 0.74 * v_norm, bins=64)
            _paint_quantized(dome_u8, shared["polys_mid2"], 0.90 * v_norm, bins=64)
            _paint_quantized(dome_u8, shared["polys_core"], 1.00 * v_norm, bins=64)
            dome = (
                _fast_blur(dome_u8.astype(np.float32) * (1.0 / 255.0), 0.60 * s)
                * (brightness_scale * vmax)
            )
            dome *= shared["fucci_mod"]
            sig += dome

        # ── 2. Post-NEBD mitotic diffuse cytoplasmic dispersion (Geminin) ─
        if mitotic_redistribute:
            mit_mask = (mit_blend > 0.02) & (vals > 0.02)
            if np.any(mit_mask):
                mit_cache = self._get_fucci_mitosis_cache(shared)
                mit_vals = vals[mit_mask] * mit_blend[mit_mask] * (brightness_scale * 0.44)
                mit_sig = self._render_mitotic_cytoplasm(
                    h, w, s,
                    nuc_idxs[mit_mask],
                    shared["nuc_centers"][mit_mask],
                    shared["nuc_radii"][mit_mask],
                    mit_vals,
                    shared["tiles"],
                    shared["tile_n"],
                    mit_excl=mit_cache["mit_excl"],
                )
                sig += mit_sig

        # ── 3. Soft widefield epifluorescence PSF bloom ───────────────────
        if float(sig.max()) > 0.5:
            img += sig + _fast_psf_bloom(sig, s, w1=0.13, sig1=4.0, w2=0.045, sig2=10.5)

        img_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
        if (h, w) != (self._ih, self._iw):
            img_u8 = cv2.resize(img_u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)

    def _render_fucci_h2b_full(self) -> np.ndarray:
        """Render constitutive Far-Red H2B-miRFP670 chromatin channel.

        Visible in EVERY cell across ALL cell-cycle phases:
          - Interphase (G1/S/G2): mottled chromatin with peripheral nuclear
            lamina rim, bright heterochromatin chromocenters, perinucleolar
            rings, and crisp dark DNA-depleted nucleoli, plus gentle DNA-content
            brightening across S -> G2 and smooth post-mitotic relaxation in
            newborn early-G1 daughters.
          - Mitosis (M-phase): continuous textbook chromosome condensation,
            metaphase plate congression, anaphase V/C-arched sister-chromatid
            separation, and telophase decondensation into two daughter nuclei.
        """
        shared = self._get_fucci_shared_cache()
        mit_cache = self._get_fucci_mitosis_cache(shared)
        h, w = shared["h"], shared["w"]
        s = float(shared["r_scale"])

        img = shared["autofluo"].copy()
        nuc_idxs = shared["nuc_idxs"]
        if len(nuc_idxs) == 0:
            img_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
            if (h, w) != (self._ih, self._iw):
                img_u8 = cv2.resize(img_u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
            return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)

        # Compute per-cell continuous interphase H2B level:
        #   - Newborn G1 (birth_age 0 -> relax_dur): 1.22 -> 1.00 (matches telophase!)
        #   - S phase (0 -> 1): 1.00 -> 1.14 (DNA replication 2N -> 4N)
        #   - G2 phase: 1.14
        #   - M phase: dissolves smoothly via inter_h2b_weight (1 -> 0 over prophase)
        h2b_expr = getattr(self, "_fucci_h2b_expr", None)
        phases = getattr(self, "_fucci_phase", None)
        timers = getattr(self, "_fucci_timer", None)
        birth_age = getattr(self, "_fucci_birth_age", None)
        relax_dur = float(getattr(self, "_fucci_birth_relax_dur", 6.0))
        s_dur = max(1e-3, float(self._fucci_durations.get(1, 15))) if hasattr(self, "_fucci_durations") else 15.0

        inter_vals = np.ones(len(nuc_idxs), dtype=np.float32)
        for j, idx in enumerate(nuc_idxs):
            expr_i = float(h2b_expr[idx]) if (h2b_expr is not None and idx < len(h2b_expr)) else 1.0
            dna_factor = 1.0
            if phases is not None and idx < len(phases):
                ph = int(phases[idx])
                if ph == 0:
                    if birth_age is not None and idx < len(birth_age):
                        age = float(birth_age[idx])
                        if age < relax_dur:
                            b = _smoothstep(age / relax_dur)
                            dna_factor = 1.22 - 0.22 * b
                elif ph == 1 and timers is not None:
                    p_s = min(1.0, max(0.0, float(timers[idx]) / s_dur))
                    dna_factor = 1.0 + 0.14 * _smoothstep(p_s)
                else:
                    dna_factor = 1.14
            inter_vals[j] = float(expr_i * dna_factor * mit_cache["inter_h2b_weight"][j])

        sig = np.zeros((h, w), dtype=np.float32)

        # ── 1. Interphase & dissolving-prophase H2B chromatin nuclei ──────
        max_inter = float(inter_vals.max()) if len(inter_vals) else 0.0
        if max_inter > 1e-4:
            vmax = max(1.0, max_inter)
            v_norm = np.clip(inter_vals / vmax, 0.0, 1.0)

            dome_u8 = np.zeros((h, w), dtype=np.uint8)
            _paint_quantized(dome_u8, shared["polys_outer"], 0.48 * v_norm, bins=64)
            _paint_quantized(dome_u8, shared["polys_mid1"], 0.74 * v_norm, bins=64)
            _paint_quantized(dome_u8, shared["polys_mid2"], 0.90 * v_norm, bins=64)
            _paint_quantized(dome_u8, shared["polys_core"], 1.00 * v_norm, bins=64)
            dome = (
                _fast_blur(dome_u8.astype(np.float32) * (1.0 / 255.0), 0.60 * s)
                * vmax
            )

            # Subtle peripheral nuclear-lamina heterochromatin rim
            rim_u8 = np.zeros((h, w), dtype=np.uint8)
            rim_t = max(1, int(round(0.65 * s)))
            q_rim = np.clip(np.rint(v_norm * 24), 0, 24).astype(np.int32)
            for k in np.unique(q_rim):
                if k <= 0:
                    continue
                grp = [shared["polys_mid1"][j] for j in np.flatnonzero(q_rim == k)]
                cv2.polylines(
                    rim_u8, grp, True, int(round(k * 255.0 / 24.0)),
                    thickness=rim_t, lineType=cv2.LINE_AA,
                )
            lamina_rim = (
                _fast_blur(rim_u8.astype(np.float32) * (1.0 / 255.0), 0.80 * s)
                * (0.22 * vmax)
            )
            dome += lamina_rim
            dome *= 108.0
            dome *= shared["h2b_mod"]
            sig += dome

        # ── 2. Continuous mitotic chromosomes & reforming telophase nuclei ──
        sig += mit_cache["mit_h2b"]

        # ── 3. Widefield far-red optical PSF bloom ────────────────────────
        if float(sig.max()) > 0.5:
            img += sig + _fast_psf_bloom(sig, s, w1=0.11, sig1=3.6, w2=0.04, sig2=9.5)

        img_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
        if (h, w) != (self._ih, self._iw):
            img_u8 = cv2.resize(img_u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)

    def _render_fucci_geminin_full(self) -> np.ndarray:
        """Render mVenus-Geminin channel (nuclear S/G2, diffuse cytoplasmic M)."""
        return self._render_fucci_nuclear_full(
            getattr(self, "_geminin_intensity", None),
            rng_offset=0,
            brightness_scale=192.0,
            apply_expr_noise=True,
            mitotic_redistribute=True,
        )

    def _render_fucci_cdt1_full(self) -> np.ndarray:
        """Render mCherry-Cdt1 channel (nuclear G1, degrading through early S).

        Reads from `nucleus_intensity` where `_apply_fucci_intensities` has
        already applied expression heterogeneity and Cdt1 bias.
        """
        return self._render_fucci_nuclear_full(
            self.nucleus_intensity,
            rng_offset=4242,
            brightness_scale=188.0,
            apply_expr_noise=False,
            mitotic_redistribute=False,
        )

    # ── Continuous C1-smooth FUCCI cell-cycle kinetics ────────────────────

    @staticmethod
    def _fucci_phase_levels(phase: int, progress: float,
                            arrested: bool = False) -> tuple[float, float, float]:
        """Compute continuous (cdt1, geminin, mitotic_blend) for a cell.

        All phase boundaries (G1->S, S->G2, G2->M, M->G1) are value-continuous
        so high-FPS animation (dt=0.2 or dt=1.0) shows silky-smooth color
        progression with zero blinking or sudden popping.

        Mitosis (phase 3) sub-phases:
          - u in [0.00, 0.25] Prophase: nuclear envelope intact (mit_blend=0),
            mVenus-Geminin stays bright nuclear.
          - u in [0.25, 0.45] Prometaphase -> Metaphase: NEBD disperses
            mVenus-Geminin smoothly into rounded cytoplasm (mit_blend 0 -> 1).
          - u in [0.45, 0.72] Anaphase: APC/C degrades mVenus-Geminin smoothly
            from 1.00 -> 0.015 while sister chromatids separate.
          - u in [0.72, 1.00] Telophase & Cytokinesis: Geminin depleted,
            Cdt1 still in post-mitotic dark gap (0.015), daughter nuclei reform.
        """
        p = 0.0 if progress < 0.0 else (1.0 if progress > 1.0 else progress)

        if phase == 0:  # G1
            if arrested:
                return 0.95, 0.015, 0.0
            # Post-mitotic dark gap (0..0.10) -> smooth G1 ramp (0.10..0.40) -> plateau
            if p < 0.10:
                cdt1 = 0.015 + 0.055 * _smoothstep(p / 0.10)
            elif p < 0.40:
                cdt1 = 0.07 + 0.88 * _smoothstep((p - 0.10) / 0.30)
            else:
                cdt1 = 0.95
            # Tiny continuous pre-S rise at very end of G1
            if p > 0.88:
                gem = 0.015 + 0.085 * _smoothstep((p - 0.88) / 0.12)
            else:
                gem = 0.015
            return cdt1, gem, 0.0

        if phase == 1:  # S (G1->S yellow/amber transition -> green)
            if arrested:
                # Thymidine S-phase block: double-positive amber/yellow arrest
                return 0.62, 0.58, 0.0
            # Cdt1 degrades smoothly via SCF^Skp2 across S phase
            if p < 0.12:
                cdt1 = 0.95 - 0.09 * _smoothstep(p / 0.12)
            elif p < 0.88:
                cdt1 = 0.86 - 0.83 * _smoothstep((p - 0.12) / 0.76)
            else:
                cdt1 = 0.03 - 0.015 * _smoothstep((p - 0.88) / 0.12)
            # Geminin rises smoothly from 0.10 -> 0.84 across S (slightly early
            # onset gives rich golden-amber / yellow G1->S overlap window)
            gem = 0.10 + 0.74 * _smoothstep(p ** 0.80)
            return cdt1, gem, 0.0

        if phase == 2:  # G2
            if arrested:
                return 0.015, 0.96, 0.0
            cdt1 = 0.015
            gem = 0.84 + 0.16 * _smoothstep(p)
            return cdt1, gem, 0.0

        # Phase 3: M (Prophase -> NEBD Metaphase -> Anaphase APC/C -> Telophase)
        if arrested:
            # Nocodazole mitotic block: arrested in rounded metaphase
            return 0.015, 0.96, 1.0
        cdt1 = 0.015
        if p < 0.22:
            mit_blend = 0.0
        elif p < 0.42:
            mit_blend = _smoothstep((p - 0.22) / 0.20)
        elif p < 0.74:
            mit_blend = 1.0
        elif p < 0.90:
            mit_blend = 1.0 - _smoothstep((p - 0.74) / 0.16)
        else:
            mit_blend = 0.0

        if p < 0.45:
            gem = 1.00
        elif p < 0.72:
            gem = 1.00 - 0.985 * _smoothstep((p - 0.45) / 0.27)
        else:
            gem = 0.015
        return cdt1, gem, mit_blend

    def _apply_fucci_intensities(self):
        """Update per-cell Cdt1, Geminin, and mitotic dispersion smoothly."""
        if not getattr(self, "_fucci_enabled", False):
            return

        arrest_phase = getattr(self, "_fucci_arrest_phase", None)
        expr_noise = getattr(self, "_fucci_expr_noise", None)
        cdt1_bias = getattr(self, "_fucci_cdt1_bias", None)

        if (not hasattr(self, "_fucci_mitotic_blend")
                or len(self._fucci_mitotic_blend) < self.n_cells):
            old = getattr(self, "_fucci_mitotic_blend", np.zeros(0, dtype=float))
            pad = np.zeros(self.n_cells - len(old), dtype=float)
            self._fucci_mitotic_blend = np.concatenate([old, pad])

        for i in range(self.n_cells):
            if not self.alive[i]:
                self.nucleus_intensity[i] = 0.0
                if hasattr(self, "_geminin_intensity") and i < len(self._geminin_intensity):
                    self._geminin_intensity[i] = 0.0
                self._fucci_mitotic_blend[i] = 0.0
                continue

            phase = int(self._fucci_phase[i])
            timer = float(self._fucci_timer[i])
            duration = max(1e-3, float(self._fucci_durations[phase]))
            progress = min(1.0, max(0.0, timer / duration))

            arrested = (
                arrest_phase is not None
                and phase == arrest_phase
                and timer >= duration
            )

            cdt1_val, gem_val, mit_blend = self._fucci_phase_levels(
                phase, progress, arrested=arrested
            )

            # Apply per-cell expression heterogeneity + Cdt1 bias on nucleus_intensity
            if expr_noise is not None and i < len(expr_noise):
                cdt1_val *= float(expr_noise[i])
            if cdt1_bias is not None and i < len(cdt1_bias):
                cdt1_val *= float(cdt1_bias[i])

            self.nucleus_intensity[i] = float(np.clip(cdt1_val, 0.0, 1.55))
            self.membrane_intensity[i] = self._fucci_mem_intensity.get(phase, 0.05)

            if hasattr(self, "_geminin_intensity") and i < len(self._geminin_intensity):
                self._geminin_intensity[i] = float(np.clip(gem_val, 0.0, 1.0))

            self._fucci_mitotic_blend[i] = float(mit_blend)

    def _sync_fucci_perfusion_arrest(self) -> None:
        """Couple Perfusion device states to FUCCI cell-cycle inhibitors.

        - ``Drug`` (state 4): thymidine-like S-phase arrest (arrest_phase=1)
        - ``Drug_B`` (state 5): nocodazole-like M-phase arrest (arrest_phase=3)
        - Other states (``Off``/``Medium``/``Wash``): clear perfusion-driven arrest
        Manual ``set_drug_arrest()`` calls always take precedence.
        """
        perf = self.state_devices.get("Perfusion")
        if not isinstance(perf, dict):
            return
        label = str(perf.get("label") or perf.get("Label") or "")
        state = str(perf.get("state", "0"))
        perf_driven = getattr(self, "_fucci_perfusion_arrest", False)
        manual_arrest = (
            getattr(self, "_fucci_arrest_phase", None) is not None
            and not perf_driven
        )
        if manual_arrest:
            return
        if label == "Drug" or state == "4":
            self._fucci_arrest_phase = 1
            self._fucci_arrest_delay = 0
            self._fucci_arrest_step = 0.0
            self._fucci_perfusion_arrest = True
        elif label == "Drug_B" or state == "5":
            self._fucci_arrest_phase = 3
            self._fucci_arrest_delay = 0
            self._fucci_arrest_step = 0.0
            self._fucci_perfusion_arrest = True
        elif perf_driven:
            self._fucci_arrest_phase = None
            self._fucci_arrest_delay = 0
            self._fucci_perfusion_arrest = False

    def _advance_fucci(self, dt: float):
        """Advance cell cycle phases smoothly by dt time units."""
        if not getattr(self, "_fucci_enabled", False):
            return

        self._sync_fucci_perfusion_arrest()

        # Track drug arrest delay (accumulated time, not step count)
        arrest_phase = getattr(self, "_fucci_arrest_phase", None)
        if arrest_phase is not None:
            delay = getattr(self, "_fucci_arrest_delay", 0)
            elapsed = getattr(self, "_fucci_arrest_step", 0.0)
            self._fucci_arrest_step = elapsed + dt
            drug_active = (elapsed >= delay)
        else:
            drug_active = False

        divisions: list[tuple[int, float]] = []
        max_cells = int(getattr(self, "_fucci_max_cells", max(int(self.n_cells * 1.45), 185)))
        n_alive_now = int(self.alive[:self.n_cells].sum())

        if hasattr(self, "_fucci_post_mitotic_timer"):
            self._fucci_post_mitotic_timer = np.maximum(
                0.0, self._fucci_post_mitotic_timer - dt
            )
        if hasattr(self, "_fucci_birth_age"):
            self._fucci_birth_age = np.minimum(999.0, self._fucci_birth_age + dt)
            # Gently relax any large post-handoff nuclear offset over early G1
            relax_dur = float(getattr(self, "_fucci_birth_relax_dur", 6.0))
            m_b = min(self.n_cells, len(self._fucci_birth_age), len(self._nuc_offset_frac))
            for i in range(m_b):
                if self._fucci_birth_age[i] < relax_dur and self._nuc_offset_frac[i] > 0.16:
                    self._nuc_offset_frac[i] = max(
                        0.16,
                        float(self._nuc_offset_frac[i]) * (1.0 - min(0.25, 0.12 * dt)),
                    )

        g1_rate = getattr(self, "_fucci_g1_rate", None)
        for i in range(self.n_cells):
            if not self.alive[i]:
                continue
            if self.apoptosis_stage[i] > 0:
                continue

            phase = int(self._fucci_phase[i])
            step_rate = float(g1_rate[i]) if (phase == 0 and g1_rate is not None and i < len(g1_rate)) else 1.0
            self._fucci_timer[i] += dt * step_rate
            duration = float(self._fucci_durations[phase])

            if self._fucci_timer[i] >= duration:
                if drug_active and phase == arrest_phase:
                    self._fucci_timer[i] = duration
                    continue

                excess = self._fucci_timer[i] - duration
                if phase == 3:  # M -> G1 (completed mitosis)
                    self._fucci_phase[i] = 0
                    next_dur = float(self._fucci_durations[0])
                    excess_clamped = min(excess, max(0.0, next_dur - 1e-3))
                    self._fucci_timer[i] = excess_clamped
                    if self._fucci_division_on_m:
                        divisions.append((i, excess_clamped))
                else:
                    next_phase = phase + 1
                    self._fucci_phase[i] = next_phase
                    next_dur = float(self._fucci_durations[next_phase])
                    self._fucci_timer[i] = min(excess, max(0.0, next_dur - 1e-3))
                    # Lock mitotic spindle axis on G2 -> M entry (Hertwig's rule)
                    if next_phase == 3 and hasattr(self, "_fucci_mitosis_axis") and i < len(self._fucci_mitosis_axis):
                        fallback = float(self._nuc_orient[i]) if i < len(self._nuc_orient) else 0.0
                        poly = self.cell_polygons[i] if i < len(self.cell_polygons) else None
                        self._fucci_mitosis_axis[i] = _polygon_long_axis(poly, fallback)

        # True homeostatic turnover at confluence: balance ongoing mitoses with
        # crowding-induced physiological cell extrusion so the monolayer cycles
        # G1 -> S -> G2 -> M indefinitely at steady density instead of freezing
        # at carrying capacity. Extruded slots are recycled by divisions below so
        # n_cells remains tightly bounded (<= max_cells + 5) over long runs.
        n_div = len(divisions)
        crowd_thresh = int(0.88 * max_cells)
        if self._fucci_division_on_m and (n_alive_now + n_div) > crowd_thresh:
            n_need_hard = max(0, (n_alive_now + n_div) - max_cells)
            n_phys = 0
            if not drug_active and n_alive_now > int(0.92 * max_cells):
                crowd_frac = (n_alive_now - 0.92 * max_cells) / max(1.0, 0.08 * max_cells)
                accum = float(getattr(self, "_fucci_extrusion_accum", 0.0)) + 0.14 * crowd_frac * dt
                n_phys = int(accum)
                self._fucci_extrusion_accum = accum - n_phys
            n_extrude = max(n_need_hard, n_phys)
            # Never drop below 86% of carrying capacity due to background extrusion
            max_allowed = max(n_need_hard, (n_alive_now + n_div) - int(0.86 * max_cells))
            n_extrude = min(n_extrude, max(0, max_allowed))

            if n_extrude > 0:
                div_parents = {p for p, _ in divisions}
                birth_age = getattr(self, "_fucci_birth_age", None)
                areas = getattr(self, "cell_areas", None)
                cands = []
                for idx in range(self.n_cells):
                    if not self.alive[idx] or idx in div_parents:
                        continue
                    ph_i = int(self._fucci_phase[idx])
                    if ph_i == 3:
                        continue  # Never extrude an actively dividing mitotic cell
                    age_i = float(birth_age[idx]) if (birth_age is not None and idx < len(birth_age)) else 999.0
                    if age_i < 8.0:
                        continue
                    area_i = float(areas[idx]) if (areas is not None and idx < len(areas)) else 1000.0
                    # Prefer physically squeezed (smaller-area) G1/S cells with mild jitter
                    phase_pen = 1.0 if ph_i in (0, 1) else 1.35
                    score = area_i * phase_pen * float(self.rng.uniform(0.82, 1.18))
                    cands.append((score, idx))
                if len(cands) < n_extrude:
                    # Fallback if almost all cells are newborn or G2
                    cand_set = {idx for _, idx in cands}
                    for idx in range(self.n_cells):
                        if self.alive[idx] and idx not in div_parents and idx not in cand_set:
                            cands.append((1e9 + float(idx), idx))
                cands.sort(key=lambda item: item[0])
                for _, victim in cands[:n_extrude]:
                    self.alive[victim] = False
                    if hasattr(self, "_renderable") and victim < len(self._renderable):
                        self._renderable[victim] = False
                    self.nucleus_intensity[victim] = 0.0
                    if hasattr(self, "_geminin_intensity") and victim < len(self._geminin_intensity):
                        self._geminin_intensity[victim] = 0.0
                    if hasattr(self, "_fucci_mitotic_blend") and victim < len(self._fucci_mitotic_blend):
                        self._fucci_mitotic_blend[victim] = 0.0
                    self._fucci_total_extrusions = int(getattr(self, "_fucci_total_extrusions", 0)) + 1

        # Handle divisions from M-phase completion with ZERO visual discontinuity:
        # place daughter Voronoi seeds symmetrically at the exact telophase
        # half-polygon targets so exterior boundaries stay smooth and both
        # daughter nuclei inherit exact telophase position, radius, orientation,
        # aspect, and H2B brightness on handoff.
        gap_steps = float(getattr(self, "_fucci_post_mitotic_gap_steps", 1.0))
        if not hasattr(self, "_fucci_pending_handoffs"):
            self._fucci_pending_handoffs = []

        for parent, excess_clamped in divisions:
            self._fucci_total_divisions = int(getattr(self, "_fucci_total_divisions", 0)) + 1
            # Re-sample independent G1 rate for parent & daughter (natural sister desynchronization)
            if hasattr(self, "_fucci_g1_rate") and parent < len(self._fucci_g1_rate):
                self._fucci_g1_rate[parent] = float(
                    np.clip(self.rng.lognormal(0.0, 0.22), 0.58, 1.65)
                )
            theta, _, c_minus, c_plus, r_tm, r_tp, seed_minus, seed_plus = (
                self._compute_cell_mitosis_geometry(parent)
            )
            telo_ori = theta + 0.5 * np.pi
            telo_asp = 1.18

            self.centers[parent] = seed_minus
            if (hasattr(self, "_fucci_post_mitotic_timer")
                    and parent < len(self._fucci_post_mitotic_timer)):
                self._fucci_post_mitotic_timer[parent] = gap_steps
            if hasattr(self, "_fucci_birth_age") and parent < len(self._fucci_birth_age):
                self._fucci_birth_age[parent] = float(excess_clamped)

            ghost_indices = np.where(~self.alive & ~self._renderable)[0]
            if len(ghost_indices) > 0:
                child_idx = int(ghost_indices[0])
                self.centers[child_idx] = seed_plus
                self.alive[child_idx] = True
                self._renderable[child_idx] = True
                self.has_nucleus_marker[child_idx] = self.has_nucleus_marker[parent]
                self.has_membrane_marker[child_idx] = self.has_membrane_marker[parent]
                self.apoptosis_stage[child_idx] = 0
                self._fucci_phase[child_idx] = 0
                self._fucci_timer[child_idx] = float(excess_clamped)
                if (hasattr(self, "_fucci_post_mitotic_timer")
                        and child_idx < len(self._fucci_post_mitotic_timer)):
                    self._fucci_post_mitotic_timer[child_idx] = gap_steps
                if hasattr(self, "_fucci_birth_age") and child_idx < len(self._fucci_birth_age):
                    self._fucci_birth_age[child_idx] = float(excess_clamped)
                if hasattr(self, "_fucci_birth_r_ratio") and child_idx < len(self._fucci_birth_r_ratio):
                    self._fucci_birth_r_ratio[child_idx] = 1.0
                if hasattr(self, "_fucci_expr_noise") and child_idx < len(self._fucci_expr_noise):
                    self._fucci_expr_noise[child_idx] = self._fucci_expr_noise[parent]
                if hasattr(self, "_fucci_h2b_expr") and child_idx < len(self._fucci_h2b_expr):
                    self._fucci_h2b_expr[child_idx] = self._fucci_h2b_expr[parent]
                if hasattr(self, "_fucci_mitotic_blend") and child_idx < len(self._fucci_mitotic_blend):
                    self._fucci_mitotic_blend[child_idx] = 0.0
                if hasattr(self, "_fucci_mitosis_axis") and child_idx < len(self._fucci_mitosis_axis):
                    self._fucci_mitosis_axis[child_idx] = theta
                if hasattr(self, "_fucci_g1_rate") and child_idx < len(self._fucci_g1_rate):
                    self._fucci_g1_rate[child_idx] = float(
                        np.clip(self.rng.lognormal(0.0, 0.22), 0.58, 1.65)
                    )
            else:
                self._divide_append_one(parent, seed_plus)
                child_idx = self.n_cells - 1
                self._fucci_timer[child_idx] = float(excess_clamped)
                if hasattr(self, "_fucci_birth_age") and child_idx < len(self._fucci_birth_age):
                    self._fucci_birth_age[child_idx] = float(excess_clamped)

            # Queue exact pixel-level nuclear handoff for _recompute_tissue()
            self._fucci_pending_handoffs.append(
                (parent, c_minus.copy(), float(r_tm), float(telo_ori), float(telo_asp))
            )
            self._fucci_pending_handoffs.append(
                (child_idx, c_plus.copy(), float(r_tp), float(telo_ori), float(telo_asp))
            )

        # Update continuous intensities and mark channels dirty for lazy render
        self._apply_fucci_intensities()
        self._fucci_mitosis_cache = None
        self._fucci_cdt1_dirty = True
        self._fucci_geminin_dirty = True
        self._fucci_h2b_dirty = True

    # ── Ground truth & drug arrest APIs ───────────────────────────────────

    def get_fucci_state(self):
        """Return per-cell FUCCI reporter state for ground truth."""
        if not getattr(self, "_fucci_enabled", False):
            return {"error": "FUCCI not enabled"}

        alive_mask = self.alive[:self.n_cells]
        phases = self._fucci_phase[:self.n_cells]
        timers = self._fucci_timer[:self.n_cells]

        phase_counts = {}
        for phase_idx, name in self._fucci_phase_names.items():
            phase_counts[name] = int(((phases == phase_idx) & alive_mask).sum())

        phase_names = np.array([self._fucci_phase_names[int(p)] for p in phases])

        return {
            "phases": phases.copy(),
            "phase_names": phase_names,
            "phase_counts": phase_counts,
            "timers": timers.copy(),
            "mean_nuc_intensity": float(self.nucleus_intensity[alive_mask].mean())
                if alive_mask.any() else 0.0,
            "mean_mem_intensity": float(self.membrane_intensity[alive_mask].mean())
                if alive_mask.any() else 0.0,
            "n_alive": int(alive_mask.sum()),
            "n_mitotic": int(phase_counts.get("M", 0)),
            "total_divisions": int(getattr(self, "_fucci_total_divisions", 0)),
            "total_extrusions": int(getattr(self, "_fucci_total_extrusions", 0)),
        }

    def set_drug_arrest(self, arrest_phase: int, arrest_delay: int = 0):
        """Block cell cycle progression at a specific phase (0=G1,1=S,2=G2,3=M)."""
        if not getattr(self, "_fucci_enabled", False):
            raise RuntimeError("Must enable FUCCI reporter before setting drug arrest")
        self._fucci_arrest_phase = arrest_phase
        self._fucci_arrest_delay = arrest_delay
        self._fucci_arrest_step = 0.0
        self._fucci_perfusion_arrest = False

    def clear_drug_arrest(self):
        """Remove drug arrest, allowing cells to resume cycling."""
        self._fucci_arrest_phase = None
        self._fucci_arrest_delay = 0
        self._fucci_perfusion_arrest = False

    def _fucci_on_divide(self, parent_idx: int):
        """Propagate FUCCI + H2B state to newly appended daughter cell."""
        if hasattr(self, "_geminin_intensity"):
            self._geminin_intensity = np.concatenate([
                self._geminin_intensity, [0.015]
            ])
        if hasattr(self, "_fucci_mitotic_blend"):
            self._fucci_mitotic_blend = np.concatenate([
                self._fucci_mitotic_blend, [0.0]
            ])
        if hasattr(self, "_fucci_expr_noise"):
            parent_noise = (
                float(self._fucci_expr_noise[parent_idx])
                if parent_idx < len(self._fucci_expr_noise) else 1.0
            )
            child_rng = np.random.default_rng(self.seed + parent_idx * 311 + self.n_cells)
            child_noise = float(np.clip(
                parent_noise * child_rng.lognormal(0.0, 0.10), 0.50, 1.48
            ))
            self._fucci_expr_noise = np.concatenate([
                self._fucci_expr_noise, [child_noise]
            ])
        if hasattr(self, "_fucci_cdt1_bias"):
            parent_cb = (
                float(self._fucci_cdt1_bias[parent_idx])
                if parent_idx < len(self._fucci_cdt1_bias) else 1.0
            )
            self._fucci_cdt1_bias = np.concatenate([
                self._fucci_cdt1_bias, [parent_cb]
            ])
        if hasattr(self, "_fucci_gem_bias"):
            parent_gb = (
                float(self._fucci_gem_bias[parent_idx])
                if parent_idx < len(self._fucci_gem_bias) else 1.0
            )
            self._fucci_gem_bias = np.concatenate([
                self._fucci_gem_bias, [parent_gb]
            ])
        if hasattr(self, "_fucci_h2b_expr"):
            parent_h2b = (
                float(self._fucci_h2b_expr[parent_idx])
                if parent_idx < len(self._fucci_h2b_expr) else 1.0
            )
            # Inherit exact parent H2B expression for zero brightness jump at handoff
            self._fucci_h2b_expr = np.concatenate([
                self._fucci_h2b_expr, [parent_h2b]
            ])
        if hasattr(self, "_fucci_g1_rate"):
            child_g1_rate = float(np.clip(self.rng.lognormal(0.0, 0.22), 0.58, 1.65))
            self._fucci_g1_rate = np.concatenate([
                self._fucci_g1_rate, [child_g1_rate]
            ])
        if hasattr(self, "_fucci_mitosis_axis"):
            parent_ax = (
                float(self._fucci_mitosis_axis[parent_idx])
                if parent_idx < len(self._fucci_mitosis_axis) else 0.0
            )
            self._fucci_mitosis_axis = np.concatenate([
                self._fucci_mitosis_axis, [parent_ax]
            ])
        if hasattr(self, "_fucci_birth_age"):
            self._fucci_birth_age = np.concatenate([
                self._fucci_birth_age, [0.0]
            ])
        if hasattr(self, "_fucci_birth_r_ratio"):
            self._fucci_birth_r_ratio = np.concatenate([
                self._fucci_birth_r_ratio, [1.0]
            ])
        if hasattr(self, "_fucci_post_mitotic_timer"):
            gap_steps = float(getattr(self, "_fucci_post_mitotic_gap_steps", 1.0))
            if parent_idx < len(self._fucci_post_mitotic_timer):
                self._fucci_post_mitotic_timer[parent_idx] = gap_steps
            self._fucci_post_mitotic_timer = np.concatenate([
                self._fucci_post_mitotic_timer, [gap_steps]
            ])
        if (hasattr(self, "_fucci_phase")
                and len(self._fucci_phase) < self.n_cells):
            n_missing = self.n_cells - len(self._fucci_phase)
            self._fucci_phase = np.concatenate([
                self._fucci_phase, np.zeros(n_missing, dtype=int)
            ])
            self._fucci_timer = np.concatenate([
                self._fucci_timer, np.zeros(n_missing, dtype=float)
            ])
