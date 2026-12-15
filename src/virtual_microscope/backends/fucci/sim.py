"""FUCCI cell-cycle reporter — backend-specific tissue simulation.

Photorealistic dual-color FUCCI2 live-cell epifluorescence microscopy:
  - mCherry-hCdt1(30/120): nuclear G1 marker (accumulates after post-mitotic
    dark gap, degrades via SCF^Skp2 during early/mid S phase).
  - mVenus-hGem(1/110): nuclear S/G2 marker (rises across S/G2, disperses
    diffusely into rounded cytoplasm upon nuclear-envelope breakdown in M
    phase with equatorial metaphase-plate exclusion, then degrades via
    APC/Cdh1 in late M before cytokinesis).
  - Phase-contrast monolayer: exact VoronoiSim organic epithelial morphology.

Both fluorescence channels share VoronoiSim's exact organic nuclear geometry
(`_build_nucleus_geometry`) and nucleolar positions (`_render_nucleoli_field`)
so phase-contrast nucleoli and FUCCI dark nucleolar voids align pixel-for-pixel.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim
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


class FucciSim(DynamicVoronoiSim):
    """DynamicVoronoiSim with photorealistic FUCCI2 cell-cycle reporter."""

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
        """Apply viewport-scale sCMOS shot+read noise and FPN on FUCCI channels.

        BF / phase-contrast (mode 0) is already noised by VoronoiSim's optical
        pipeline. FUCCI fluorescence modes bypass that pipeline, so we apply
        realistic signal-dependent shot noise, read noise, faint column FPN,
        and a minimal dark-current bias here at viewport scale.
        """
        if viewport.ndim == 3:
            viewport = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)

        gem_id = getattr(self, "_geminin_mode_id", None)
        cdt1_id = getattr(self, "_cdt1_mode_id", None)
        if self.mode in (gem_id, cdt1_id) and self.mode is not None:
            scale = float(getattr(self, "_last_exposure_scale", 1.0))
            if scale <= 1e-6:
                return np.zeros(viewport.shape, dtype=np.uint8)
            shape = viewport.shape
            sig = viewport.astype(np.float32)
            fpn = self._make_fucci_fpn(shape)
            shot_rng = np.random.default_rng(
                int(self.seed)
                + int(getattr(self, "_snap_count", 0)) * 97
                + (8888 if self.mode == gem_id else 9999)
            )
            # Signal-dependent Poisson-like shot noise + read noise floor
            sigma_map = np.sqrt(np.maximum(sig, 0.0) * 0.12 + 0.85)
            shot = shot_rng.normal(0.0, 1.0, shape).astype(np.float32) * sigma_map
            # Subtle camera dark-bias pedestal (scales gently to 0 at dark)
            pedestal = 2.2 * min(scale, 1.0)
            out = sig + fpn * min(scale, 1.0) + shot + pedestal
            return np.clip(out, 0.0, 255.0).astype(np.uint8)
        return viewport

    # ── FUCCI reporter setup ──────────────────────────────────────────────

    def enable_fucci_reporter(self, g1_duration: int = 8, s_duration: int = 5,
                               g2_duration: int = 4, m_duration: int = 2,
                               division_on_m: bool = True, core=None):
        """Enable FUCCI2 (Fluorescent Ubiquitination-based Cell Cycle Indicator).

        Assigns each cell a continuous cell-cycle state (G1/S/G2/M) and tracks
        smooth progression across phases:
          - mCherry-Cdt1 (ORANGE LED + mScarlet3 filter): bright nuclear G1,
            smoothly degrades through early/mid S (yellow/amber co-expression).
          - mVenus-Geminin (GREEN LED + TagGFP2 filter): rises through S/G2,
            redistributes diffusely through rounded cytoplasm on M-phase NEBD
            (with equatorial metaphase-plate exclusion), then degrades in late M.

        Args:
            g1_duration: Time units in G1 phase (default 8).
            s_duration: Time units in S phase (default 5).
            g2_duration: Time units in G2 phase (default 4).
            m_duration: Time units in M phase (default 2).
            division_on_m: If True, cells divide at end of M phase.
            core: Optional PyMMCore-like core object for channel registration.
        """
        self._fucci_enabled = True
        self._fucci_division_on_m = division_on_m
        self._fucci_perfusion_arrest = False

        # Both FUCCI channels register as custom extra channels so neither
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

        # Post-mitotic dark gap (~15% of G1) tracked per cell for division continuity
        self._fucci_post_mitotic_gap_steps = max(
            1.0, 0.15 * float(self._fucci_durations[0])
        )
        self._fucci_post_mitotic_timer = np.zeros(self.n_cells, dtype=float)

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

        # Lazy render caches
        self._fucci_shared_cache = None
        self._fucci_cdt1_dirty = True
        self._fucci_geminin_dirty = True

        # Populate initial continuous intensities BEFORE registering channels
        self._apply_fucci_intensities()

        # Register both FUCCI fluorescence extra channels (FPbase exact: mVenus 515/527, mCherry 587/610)
        self._geminin_mode_id = self.add_channel(
            "mVenus-Geminin", None,
            filter_label="mVenus(515/527)", led_label="CYAN",
        )
        self._cdt1_mode_id = self.add_channel(
            "mCherry-Cdt1", None,
            filter_label="mCherry(587/610)", led_label="ORANGE",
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

        # Register simulation hooks
        self._step_hooks.append(self._advance_fucci)
        self._render_hooks[self._geminin_mode_id] = self._render_fucci_geminin_full
        self._render_hooks[self._cdt1_mode_id] = self._render_fucci_cdt1_full
        self._divide_hooks.append(self._fucci_on_divide)

    # ── Lazy per-channel caching & invalidation ───────────────────────────

    def _invalidate_fucci_cache(self) -> None:
        """Mark FUCCI fluorescence channels and shared nuclear cache dirty."""
        self._fucci_shared_cache = None
        self._fucci_cdt1_dirty = True
        self._fucci_geminin_dirty = True

    def _recompute_tissue(self):
        """Recompute Voronoi tessellation and mark FUCCI caches dirty."""
        super()._recompute_tissue()
        self._invalidate_fucci_cache()

    def _invalidate_render_cache(self) -> None:
        """Invalidate all cached renders (e.g. on modality switch)."""
        super()._invalidate_render_cache()
        self._invalidate_fucci_cache()

    def _render_for_mode(self, mode):
        """True lazy per-channel rendering for FUCCI.

        Only renders the requested channel on cache miss — avoiding redundant
        rendering of unused Voronoi channels (DAPI mode 1, membrane mode 2)
        and avoiding rendering both FUCCI channels when only one is snapped.
        """
        if getattr(self, "_fucci_enabled", False) and not self.live_pipeline:
            gem_id = getattr(self, "_geminin_mode_id", None)
            cdt1_id = getattr(self, "_cdt1_mode_id", None)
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
        return super()._render_for_mode(mode)

    # ── Shared nuclear geometry & chromatin cache (exact voronoi match) ───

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
    ) -> np.ndarray:
        """Render VoronoiSim's exact nucleoli coordinates on an (h, w) canvas."""
        canvas = np.zeros((h, w), dtype=np.uint8)
        for idx, (ncx, ncy), r_i in zip(idxs, centers, radii):
            asp = float(self._nuc_aspect[idx])
            ori = float(self._nuc_orient[idx])
            co, so = np.cos(ori), np.sin(ori)
            for ang, dist_f, rad_f in self._cell_nucleoli[idx]:
                nr = rad_f * r_i
                if nr < 0.5:
                    continue
                lx = dist_f * r_i * asp * np.cos(ang)
                ly = dist_f * r_i * np.sin(ang)
                px = ncx + lx * co - ly * so
                py = ncy + lx * so + ly * co
                cv2.circle(
                    canvas,
                    (int(round(px * 4.0)), int(round(py * 4.0))),
                    max(1, int(round(nr * 4.0))),
                    255, -1, lineType=cv2.LINE_AA, shift=2,
                )
        raw = _fast_blur(canvas.astype(np.float32) * (1.0 / 255.0), 0.42 * r_scale)
        return _fast_blur(raw, 0.32 * r_scale)

    def _get_fucci_shared_cache(self) -> dict:
        """Build or return cached nuclear geometry, nucleoli, and chromatin.

        Uses VoronoiSim's exact `_build_nucleus_geometry` and `_cell_nucleoli`
        so both FUCCI fluorescence channels align pixel-for-pixel with the
        phase-contrast nuclei and nucleoli. Renders at `r_scale = min(s, 2)`
        (2x super-sampled over world pixels, strictly above Nyquist for the
        widefield optical PSF) for ~4x faster fluorescence synthesis.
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
            ry = (h + tile_n - 1) // tile_n
            rx = (w + tile_n - 1) // tile_n
            cyto_tiled = np.tile(cyto_med, (ry, rx))[:h, :w]
            autofluo = (
                (cm.astype(np.float32) * (1.0 / 255.0))
                * np.clip(1.8 + 0.55 * cyto_tiled, 0.5, 3.0)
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

            # Exact nucleolar voids (pixel-for-pixel match with phase contrast!)
            nucleoli = self._render_nucleoli_at_scale(
                h, w, r_scale, nuc_idxs, nuc_centers, nuc_radii,
            )
            nucleoli_wide = _fast_blur(nucleoli, 0.95 * r_scale)
            perinuc_rim = np.maximum(0.0, nucleoli_wide - nucleoli)
        else:
            polys_outer = []
            polys_mid1 = []
            polys_mid2 = []
            polys_core = []
            chrom_tex = np.zeros((h, w), dtype=np.float32)
            fine_tex = np.zeros((h, w), dtype=np.float32)
            nucleoli = np.zeros((h, w), dtype=np.float32)
            perinuc_rim = np.zeros((h, w), dtype=np.float32)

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
            "tiles": tiles,
            "tile_n": tile_n,
        }
        self._fucci_shared_cache = cache
        return cache

    # ── Photorealistic FUCCI fluorescence renderer ────────────────────────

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
    ) -> np.ndarray:
        """Render diffuse cytoplasmic mVenus-Geminin for post-NEBD mitotic cells.

        Real M-phase cells round up as the nuclear envelope breaks down,
        diluting the nuclear Geminin pool into a softer, wider spherical
        cytoplasmic glow (~0.40x peak intensity of compact G2 nuclei) with
        a darker equatorial metaphase-plate band where condensed chromosomes
        exclude soluble protein.
        """
        s = float(r_scale)
        if len(mit_idxs) == 0:
            return np.zeros((h, w), dtype=np.float32)

        vmax = max(1.0, float(mit_vals.max()))
        v_norm = np.clip(mit_vals / vmax, 0.0, 1.0).astype(np.float32)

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
        polys_f[..., 0] = mit_centers[:, 0:1] + lx * co - ly * so
        polys_f[..., 1] = mit_centers[:, 1:2] + lx * so + ly * co

        c_exp = mit_centers[:, None, :]
        d_poly = polys_f - c_exp
        p_out = [np.rint(c_exp[j] + d_poly[j]).astype(np.int32)
                 for j in range(len(mit_idxs))]
        p_mid = [np.rint(c_exp[j] + 0.78 * d_poly[j]).astype(np.int32)
                 for j in range(len(mit_idxs))]
        p_core = [np.rint(c_exp[j] + 0.50 * d_poly[j]).astype(np.int32)
                  for j in range(len(mit_idxs))]

        # Soft 3D spherical dome
        dome_u8 = np.zeros((h, w), dtype=np.uint8)
        _paint_quantized(dome_u8, p_out, 0.36 * v_norm, bins=48)
        _paint_quantized(dome_u8, p_mid, 0.74 * v_norm, bins=48)
        _paint_quantized(dome_u8, p_core, 1.00 * v_norm, bins=48)
        dome = _fast_blur(dome_u8.astype(np.float32) * (1.0 / 255.0), 1.85 * s) * vmax

        # Subtle mitotic cell cortex rim (softly defines the rounded cell edge)
        rim_u8 = np.zeros((h, w), dtype=np.uint8)
        rim_t = max(1, int(round(0.75 * s)))
        q_rim = np.clip(np.rint(v_norm * 16), 0, 16).astype(np.int32)
        for k in np.unique(q_rim):
            if k <= 0:
                continue
            grp = [p_out[j] for j in np.flatnonzero(q_rim == k)]
            cv2.polylines(
                rim_u8, grp, True, int(round(k * 255.0 / 16.0)),
                thickness=rim_t, lineType=cv2.LINE_AA,
            )
        rim = _fast_blur(rim_u8.astype(np.float32) * (1.0 / 255.0), 1.1 * s) * vmax

        mit_sig = dome + 0.14 * rim

        # Granular cytoplasmic texture inside mitotic sphere
        cyto_tex = self._sample_tile_at_scale(
            tiles["cyto_med"], tile_n, h, w, mit_idxs, p_out, mit_centers,
        )
        mit_sig *= np.clip(1.0 + 0.16 * cyto_tex, 0.72, 1.30)

        # Organic equatorial metaphase-plate exclusion band (condensed
        # chromosomes along the spindle midline exclude soluble Geminin)
        plate_u8 = np.zeros((h, w), dtype=np.uint8)
        for j, idx in enumerate(mit_idxs):
            cx, cy = float(mit_centers[j, 0]), float(mit_centers[j, 1])
            rm = float(r_mit[j])
            ang = float(self._nuc_orient[idx])
            ca, sa = np.cos(ang), np.sin(ang)
            prng = np.random.default_rng(int(self.seed) + int(idx) * 131 + 701)
            # 5 slightly irregular chromosome-cluster blobs along the midline
            for frac in (-0.52, -0.26, 0.0, 0.26, 0.52):
                along = (frac + float(prng.uniform(-0.07, 0.07))) * rm
                perp = float(prng.uniform(-0.08, 0.08)) * rm
                bx = cx + along * ca - perp * sa
                by = cy + along * sa + perp * ca
                br_a = max(2, int(round(rm * float(prng.uniform(0.18, 0.27)))))
                br_b = max(2, int(round(rm * float(prng.uniform(0.15, 0.24)))))
                b_ang = float(np.degrees(ang) + prng.uniform(-25.0, 25.0))
                cv2.ellipse(
                    plate_u8,
                    (int(round(bx)), int(round(by))),
                    (br_a, br_b),
                    b_ang, 0, 360, 255, -1, lineType=cv2.LINE_AA,
                )
        plate = _fast_blur(plate_u8.astype(np.float32) * (1.0 / 255.0), 1.65 * s)
        mit_sig *= (1.0 - 0.50 * plate)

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
          - Smooth post-NEBD cytoplasmic dispersion in M-phase (Geminin only).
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
            _paint_quantized(dome_u8, shared["polys_outer"], 0.34 * v_norm, bins=64)
            _paint_quantized(dome_u8, shared["polys_mid1"], 0.62 * v_norm, bins=64)
            _paint_quantized(dome_u8, shared["polys_mid2"], 0.85 * v_norm, bins=64)
            _paint_quantized(dome_u8, shared["polys_core"], 1.00 * v_norm, bins=64)
            dome = (
                _fast_blur(dome_u8.astype(np.float32) * (1.0 / 255.0), 1.10 * s)
                * vmax
            )

            # Subtle chromatin mottling (shared heterochromatin clumps +
            # slightly channel-specific fine nucleoplasmic speckle)
            chrom_tex = shared["chrom_tex"]
            fine_tex = shared["fine_tex"]
            fine_ch = -fine_tex if rng_offset else fine_tex

            chrom_mod = np.clip(
                1.0
                + 0.23 * chrom_tex
                + 0.06 * fine_ch
                + 0.14 * np.maximum(chrom_tex - 0.50, 0.0),
                0.55,
                1.46,
            )

            nuc_sig = (brightness_scale * dome) * chrom_mod
            # Subtle perinucleolar heterochromatin ring + soft widefield nucleolar voids
            nuc_sig *= (1.0 + 0.24 * shared["perinuc_rim"])
            nuc_sig *= (1.0 - 0.62 * shared["nucleoli"])
            sig += nuc_sig

        # ── 2. Post-NEBD mitotic diffuse cytoplasmic dispersion (Geminin) ─
        if mitotic_redistribute:
            mit_mask = (mit_blend > 0.02) & (vals > 0.02)
            if np.any(mit_mask):
                mit_vals = vals[mit_mask] * mit_blend[mit_mask] * (brightness_scale * 0.44)
                mit_sig = self._render_mitotic_cytoplasm(
                    h, w, s,
                    nuc_idxs[mit_mask],
                    shared["nuc_centers"][mit_mask],
                    shared["nuc_radii"][mit_mask],
                    mit_vals,
                    shared["tiles"],
                    shared["tile_n"],
                )
                sig += mit_sig

        # ── 3. Soft widefield epifluorescence PSF bloom ───────────────────
        if float(sig.max()) > 0.5:
            bloom = (
                0.13 * _fast_blur(sig, 4.0 * s)
                + 0.045 * _fast_blur(sig, 10.5 * s)
            )
            img += sig + bloom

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

        All phase boundaries (G1→S, S→G2, G2→M, M→G1) are value-continuous
        so high-FPS animation (dt=0.2 or dt=1.0) shows silky-smooth color
        progression with zero blinking or sudden popping.
        """
        p = 0.0 if progress < 0.0 else (1.0 if progress > 1.0 else progress)

        if phase == 0:  # G1
            if arrested:
                return 0.95, 0.015, 0.0
            # Post-mitotic dark gap (0..0.14) → smooth G1 ramp (0.14..0.58) → plateau
            if p < 0.14:
                cdt1 = 0.015 + 0.065 * _smoothstep(p / 0.14)
            elif p < 0.58:
                cdt1 = 0.08 + 0.87 * _smoothstep((p - 0.14) / 0.44)
            else:
                cdt1 = 0.95
            # Tiny continuous pre-S rise at very end of G1
            if p > 0.88:
                gem = 0.015 + 0.085 * _smoothstep((p - 0.88) / 0.12)
            else:
                gem = 0.015
            return cdt1, gem, 0.0

        if phase == 1:  # S (G1→S yellow/amber transition → green)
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
            # Geminin rises smoothly from 0.10 → 0.84 across S (slightly early
            # onset gives rich golden-amber / yellow G1→S overlap window)
            gem = 0.10 + 0.74 * _smoothstep(p ** 0.80)
            return cdt1, gem, 0.0

        if phase == 2:  # G2
            if arrested:
                return 0.015, 0.96, 0.0
            cdt1 = 0.015
            gem = 0.84 + 0.16 * _smoothstep(p)
            return cdt1, gem, 0.0

        # Phase 3: M (Mitosis — NEBD dispersion + late-M APC/Cdh1 degradation
        # + telophase nuclear-envelope reassembly)
        if arrested:
            # Nocodazole mitotic block: arrested in rounded metaphase
            return 0.015, 0.96, 1.0
        cdt1 = 0.015
        if p < 0.22:
            mit_blend = _smoothstep(p / 0.22)
        elif p < 0.80:
            mit_blend = 1.0
        else:
            mit_blend = 1.0 - _smoothstep((p - 0.80) / 0.20)
        if p < 0.68:
            gem = 1.00
        else:
            gem = 1.00 - 0.985 * _smoothstep((p - 0.68) / 0.32)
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

        divisions = []

        if hasattr(self, "_fucci_post_mitotic_timer"):
            self._fucci_post_mitotic_timer = np.maximum(
                0.0, self._fucci_post_mitotic_timer - dt
            )

        for i in range(self.n_cells):
            if not self.alive[i]:
                continue
            if self.apoptosis_stage[i] > 0:
                continue

            self._fucci_timer[i] += dt
            phase = int(self._fucci_phase[i])
            duration = float(self._fucci_durations[phase])

            if self._fucci_timer[i] >= duration:
                if drug_active and phase == arrest_phase:
                    self._fucci_timer[i] = duration
                    continue

                excess = self._fucci_timer[i] - duration
                if phase == 3:  # M → G1 (completed mitosis)
                    self._fucci_phase[i] = 0
                    next_dur = float(self._fucci_durations[0])
                    self._fucci_timer[i] = min(excess, max(0.0, next_dur - 1e-3))
                    if self._fucci_division_on_m:
                        divisions.append(i)
                else:
                    next_phase = phase + 1
                    self._fucci_phase[i] = next_phase
                    next_dur = float(self._fucci_durations[next_phase])
                    self._fucci_timer[i] = min(excess, max(0.0, next_dur - 1e-3))

        # Handle divisions from M-phase completion: split symmetrically along
        # the mitotic spindle axis (perpendicular to the metaphase plate) so
        # the exterior Voronoi boundary with neighbors stays continuous and
        # newborn daughters start cleanly separated without bisector whipping.
        gap_steps = float(getattr(self, "_fucci_post_mitotic_gap_steps", 1.0))
        for parent in divisions:
            if parent < len(self._nuc_orient):
                angle = float(self._nuc_orient[parent]) + 0.5 * np.pi
            else:
                angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
            cell_area = float(self.cell_areas[parent]) if parent < len(self.cell_areas) else 1600.0
            cell_r = float(np.sqrt(max(cell_area, 100.0) / np.pi))
            half_sep = float(np.clip(0.22 * cell_r, 4.5, 6.5))
            dvec = np.array([np.cos(angle), np.sin(angle)]) * half_sep

            # Anchor symmetrically on the parent's area-weighted centroid (blended
            # softly with seed center) so each daughter receives ~50% of the mother
            # territory and surrounding neighbors' Voronoi boundaries stay smooth.
            if parent < len(self.cell_centroids):
                base_c = 0.75 * self.cell_centroids[parent] + 0.25 * self.centers[parent]
            else:
                base_c = self.centers[parent].copy()
            parent_c = np.array([
                np.clip(base_c[0] - dvec[0], 12.0, self.width - 12.0),
                np.clip(base_c[1] - dvec[1], 12.0, self.height - 12.0),
            ])
            new_center = np.array([
                np.clip(base_c[0] + dvec[0], 12.0, self.width - 12.0),
                np.clip(base_c[1] + dvec[1], 12.0, self.height - 12.0),
            ])
            self.centers[parent] = parent_c
            if parent < len(self._nuc_offset_frac):
                self._nuc_offset_frac[parent] = min(float(self._nuc_offset_frac[parent]), 0.12)

            if (hasattr(self, "_fucci_post_mitotic_timer")
                    and parent < len(self._fucci_post_mitotic_timer)):
                self._fucci_post_mitotic_timer[parent] = gap_steps

            ghost_indices = np.where(~self.alive & ~self._renderable)[0]
            if len(ghost_indices) > 0:
                gi = int(ghost_indices[0])
                self.centers[gi] = new_center
                self.alive[gi] = True
                self._renderable[gi] = True
                self.has_nucleus_marker[gi] = self.has_nucleus_marker[parent]
                self.has_membrane_marker[gi] = self.has_membrane_marker[parent]
                self.apoptosis_stage[gi] = 0
                self._fucci_phase[gi] = 0
                self._fucci_timer[gi] = 0.0
                if gi < len(self._nuc_offset_frac):
                    self._nuc_offset_frac[gi] = min(float(self._nuc_offset_frac[gi]), 0.12)
                if (hasattr(self, "_fucci_post_mitotic_timer")
                        and gi < len(self._fucci_post_mitotic_timer)):
                    self._fucci_post_mitotic_timer[gi] = gap_steps
                if hasattr(self, "_fucci_expr_noise") and gi < len(self._fucci_expr_noise):
                    self._fucci_expr_noise[gi] = self._fucci_expr_noise[parent]
                if hasattr(self, "_fucci_mitotic_blend") and gi < len(self._fucci_mitotic_blend):
                    self._fucci_mitotic_blend[gi] = 0.0
            else:
                self._divide_append_one(parent, new_center)
                child_idx = self.n_cells - 1
                if child_idx < len(self._nuc_offset_frac):
                    self._nuc_offset_frac[child_idx] = min(float(self._nuc_offset_frac[child_idx]), 0.12)

        # Update continuous intensities and mark channels dirty for lazy render
        self._apply_fucci_intensities()
        self._fucci_cdt1_dirty = True
        self._fucci_geminin_dirty = True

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
        """Propagate FUCCI state to newly appended daughter cell."""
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
