"""Lipid droplet imaging — backend-specific tissue simulation.

Realism v5 (2026-04-25):
  - Macrovesicular size scaled down (1.4-1.9x rather than 1.6-2.4x of
    upper micro) so that even small (40 µm radius) hepatocytes can fit
    their target droplet count. Large macros are still distinctly
    larger than micros and remain visible at 20x.
  - Placement budget bumped from 30x to 80x per droplet, and falls back
    to a relaxed-overlap second pass when the strict pass exhausts
    without hitting the target. Real macrovesicular steatosis often
    shows partial-overlap droplets right before fusion (Walther & Farese
    2012 Annu Rev Biochem).
  - ``_finalize_output`` override applies viewport-scale FPN, shot
    noise, and DC pedestal to the BODIPY channel after downsample
    (DV-wrapper extra-channel pipeline-skip pattern, see fucci v1 +
    stress_granule v3 audits in skills/realism-audit.md).
"""

import numpy as np
import cv2
from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim


class LipidDropletSim(DynamicVoronoiSim):
    """DynamicVoronoiSim with BODIPY-stained lipid droplets."""

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling: fluo gets the same min(0.02*exp, 2.0)
        cap as BF instead of the base class's unclamped 0.01*exp that silently
        capped fluo at grey 127 at default exposure=50. Confirmed lift across
        multiple backends (RD v3, yeast v6, calcium v5)."""
        import numpy as np
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def enable_lipid_droplets(
        self,
        core=None,
        normal_n_range: tuple = (1, 5),
        steatotic_n_range: tuple = (15, 40),
        steatotic_fraction: float = 0.0,
        radius_range: tuple = (3.0, 7.0),
        intensity_mean: float = 210.0,
        intensity_std: float = 25.0,
        macrovesicular_fraction: float = 0.5,
    ):
        """Add lipid droplet puncta to each cell (BODIPY 493/503-like stain).

        Lipid droplets are cytoplasmic lipid-rich organelles, 1–5 µm diameter in
        hepatocytes.  Steatotic cells accumulate many large droplets.

        Realism notes (v2 — 2026-04-24):
        - Steatotic cells get a *bimodal* size distribution: a fraction
          (``macrovesicular_fraction``) are large macrovesicular droplets
          (radius 1.6×–2.4× upper of ``radius_range``), the rest are
          smaller microvesicular droplets in ``radius_range``. This
          matches the histopathology distinction between macrovesicular
          and microvesicular steatosis and prevents the rendered image
          from collapsing into a single blob at high count.
        - Each droplet is drawn as a filled bright disc with a slightly
          brighter peripheral rim (light refraction at the lipid/water
          interface — Plateau-Rayleigh-like artefact in BODIPY images).

        Args:
            core: Optional UniMMCore — registers 'bodipy-channel' if provided.
            normal_n_range: (min, max) LD count for normal cells.
            steatotic_n_range: (min, max) LD count for steatotic cells.
            steatotic_fraction: Fraction of cells that are steatotic (lipid-laden).
            radius_range: Microvesicular LD radius in world px.
            intensity_mean/std: BODIPY brightness per LD (0–255).
            macrovesicular_fraction: For steatotic cells, fraction of LDs
                drawn at 1.6–2.4× the upper radius (large fused droplets).

        Returns:
            mode_id for the bodipy channel.
        """
        from scipy.ndimage import gaussian_filter
        rng = self.rng
        s = self.internal_scale

        self._ld_cells = []  # List[List[dict]] per cell
        self._ld_steatotic = []  # bool: is this cell steatotic?

        r_micro_lo, r_micro_hi = radius_range
        # v5: macros are 1.4-1.9x of upper micro (was 1.6-2.4x). At
        # default radius_range=(3.0, 8.0), micros 3-8 px and macros
        # 11-15 px — distinctly larger but still small enough to pack
        # 30+ into a 50-px-radius cell. Pre-v5 macros went up to 19 px,
        # which left no room for siblings inside small (cell_r<50) cells.
        r_macro_lo, r_macro_hi = r_micro_hi * 1.4, r_micro_hi * 1.9

        for i, center in enumerate(self.centers[:self.n_cells]):
            cx, cy = float(center[0]), float(center[1])
            if hasattr(self, 'cell_areas'):
                cell_r = float(np.sqrt(self.cell_areas[i] / np.pi))
            else:
                cell_r = 30.0
            nuc_r = float(self.nucleus_radii[i]) if hasattr(self, 'nucleus_radii') else cell_r * 0.3

            is_steatotic = float(rng.random()) < steatotic_fraction
            self._ld_steatotic.append(is_steatotic)

            n_range = steatotic_n_range if is_steatotic else normal_n_range
            n_ld = int(rng.integers(n_range[0], n_range[1] + 1))

            # Steatotic cells get a bimodal size mix — a few large
            # macrovesicular droplets + many small microvesicular ones.
            # Place macrovesicular FIRST so they get the easier slots.
            droplets = []
            n_macro = int(round(n_ld * macrovesicular_fraction)) if is_steatotic else 0

            # v5: 80x attempts (was 30x) so the rejection sampler
            # actually hits target_total inside small cells.
            attempts = 0
            target_macro = n_macro
            target_total = n_ld
            max_attempts = max(800, target_total * 80)
            while len(droplets) < target_total and attempts < max_attempts:
                attempts += 1
                draw_macro = len(droplets) < target_macro
                angle = float(rng.uniform(0, 2 * np.pi))
                # Macros tend to sit further from nucleus (more space);
                # micros cluster near it.
                if draw_macro:
                    r_place = float(rng.uniform(nuc_r * 1.10, cell_r * 0.90))
                    ld_radius = float(rng.uniform(r_macro_lo, r_macro_hi))
                else:
                    r_place = float(rng.uniform(nuc_r * 1.05, cell_r * 0.80))
                    ld_radius = float(rng.uniform(r_micro_lo, r_micro_hi))
                lx = cx + r_place * np.cos(angle)
                ly = cy + r_place * np.sin(angle)
                lx = float(np.clip(lx, 2, self.width - 2))
                ly = float(np.clip(ly, 2, self.height - 2))
                # v5c: per-droplet intensity heterogeneity. Real BODIPY
                # brightness scales with TG content (Spangenburg 2011
                # PMC3180081 fig 2; Listenberger 2007 fig 4) — within
                # one cell some LDs are dim (50-130) while nascent /
                # TG-rich LDs saturate. Use a log-normal so the long
                # tail produces the bright-bead-on-dimmer-cluster look.
                lognorm_log_mean = float(np.log(max(1.0, intensity_mean)))
                lognorm_log_sigma = max(0.30,
                    float(intensity_std) / max(1.0, float(intensity_mean)))
                intensity = float(np.clip(
                    rng.lognormal(mean=lognorm_log_mean, sigma=lognorm_log_sigma),
                    50.0, 255.0,
                ))

                # Non-overlapping constraint (LDs don't fuse in healthy cells)
                overlap = False
                for existing in droplets:
                    dist = np.sqrt((lx - existing["x"])**2 + (ly - existing["y"])**2)
                    if dist < ld_radius + existing["r"] + 1.0:
                        overlap = True
                        break
                if not overlap:
                    droplets.append({
                        "x": lx, "y": ly, "r": ld_radius,
                        "intensity": intensity,
                        "is_macro": bool(draw_macro),
                    })

            # v5: relaxed-overlap top-up for steatotic cells that
            # underfilled. Real macrovesicular steatosis routinely shows
            # partial-overlap droplets just before fusion (Walther &
            # Farese 2012 Annu Rev Biochem fig 5; Listenberger 2007
            # Methods Cell Biol fig 3). Allow up to 60% radius overlap
            # in this second pass.
            if is_steatotic and len(droplets) < target_total:
                relaxed_attempts = 0
                while len(droplets) < target_total and relaxed_attempts < target_total * 40:
                    relaxed_attempts += 1
                    angle = float(rng.uniform(0, 2 * np.pi))
                    r_place = float(rng.uniform(nuc_r * 1.05, cell_r * 0.85))
                    # Microvesicular only in the relaxed pass — keeps
                    # the visual character "many small dots" rather than
                    # piling more giant blobs on top of each other.
                    ld_radius = float(rng.uniform(r_micro_lo, r_micro_hi * 0.85))
                    lx = float(np.clip(cx + r_place * np.cos(angle), 2, self.width - 2))
                    ly = float(np.clip(cy + r_place * np.sin(angle), 2, self.height - 2))
                    intensity = float(np.clip(
                        rng.lognormal(
                            mean=float(np.log(max(1.0, intensity_mean))),
                            sigma=max(0.30,
                                float(intensity_std) / max(1.0, float(intensity_mean))),
                        ),
                        50.0, 255.0,
                    ))
                    # Allow partial overlap (centres at >= 0.4 sum-of-radii).
                    too_close = False
                    for existing in droplets:
                        dist = np.sqrt((lx - existing["x"])**2 + (ly - existing["y"])**2)
                        if dist < (ld_radius + existing["r"]) * 0.40:
                            too_close = True
                            break
                    if not too_close:
                        droplets.append({
                            "x": lx, "y": ly, "r": ld_radius,
                            "intensity": intensity,
                            "is_macro": False,
                        })
            self._ld_cells.append(droplets)

        # PSF edge-smoothing sigma: mild blur to simulate focus-plane PSF
        self._ld_sigma_internal = max(1.0, 0.4 * s)

        # Render full BODIPY image using filled circles + PSF blur
        ld_img = self._render_lipid_droplets_full()

        mode_id = self.add_channel(
            "bodipy", ld_img,
            filter_label="TagGFP2(483/506)", led_label="GREEN",
        )
        self._ld_mode_id = mode_id

        if core is not None:
            core.defineConfig("Channel", "bodipy-channel",
                              "LED", "Label", "GREEN")
            core.defineConfig("Channel", "bodipy-channel",
                              "Filter Wheel", "Label", "TagGFP2(483/506)")

        # Register render hook (lipid droplets are static — no step hook needed)
        self._render_hooks[self._ld_mode_id] = self._render_lipid_droplets_full

        return mode_id

    def get_lipid_droplet_stats(self) -> dict:
        """Return ground truth lipid droplet statistics per cell."""
        if not hasattr(self, '_ld_cells'):
            return {"enabled": False}
        per_cell = []
        all_counts = []
        for i, droplets in enumerate(self._ld_cells):
            n = len(droplets)
            all_counts.append(n)
            per_cell.append({
                "cell_id": i,
                "n_droplets": n,
                "is_steatotic": bool(getattr(self, '_ld_steatotic', [False] * (i + 1))[i]),
                "mean_radius_px": round(float(np.mean([d["r"] for d in droplets])) if droplets else 0.0, 1),
                "positions_world": [[round(d["x"], 1), round(d["y"], 1)] for d in droplets],
            })
        n_steatotic = sum(1 for x in getattr(self, '_ld_steatotic', []) if x)
        return {
            "enabled": True,
            "n_cells": len(per_cell),
            "n_steatotic": n_steatotic,
            "n_normal": len(per_cell) - n_steatotic,
            "steatotic_fraction": round(n_steatotic / max(1, len(per_cell)), 3),
            "total_droplets": sum(all_counts),
            "mean_per_cell": round(float(np.mean(all_counts)), 1),
            "per_cell": per_cell,
        }

    def _render_lipid_droplets_full(self) -> np.ndarray:
        """Render BODIPY lipid droplet channel at internal resolution.

        Each LD is drawn as a filled bright disc with a slightly brighter
        annular rim (mimics the lipid/water-interface refraction halo
        visible in BODIPY images of macrovesicular droplets), then the
        whole image gets a mild PSF Gaussian.
        """
        from scipy.ndimage import gaussian_filter
        s = self.internal_scale
        buf = np.zeros((self._ih, self._iw), dtype=np.float32)
        if not hasattr(self, '_ld_cells'):
            return np.zeros((self._ih, self._iw, 3), dtype=np.uint8)

        all_intensities = []
        for cell_droplets in self._ld_cells:
            for ld in cell_droplets:
                lx_i = int(round(ld["x"] * s))
                ly_i = int(round(ld["y"] * s))
                r_i = max(2, int(round(ld["r"] * s)))
                if not (0 <= lx_i < self._iw and 0 <= ly_i < self._ih):
                    continue
                core_intensity = float(ld["intensity"])
                # Filled disc at base intensity
                cv2.circle(buf, (lx_i, ly_i), r_i, core_intensity, -1)
                # Brighter rim for larger droplets — interface refraction halo.
                # 1-2 px wider, ~12 % brighter than the body. Skip on very
                # small droplets where the rim would alias.
                if r_i >= 4:
                    rim_intensity = min(255.0, core_intensity * 1.12)
                    rim_thickness = max(1, r_i // 6)
                    cv2.circle(buf, (lx_i, ly_i), r_i, rim_intensity, rim_thickness)
                all_intensities.append(core_intensity)

        sigma = float(getattr(self, '_ld_sigma_internal', max(1.0, 0.4 * s)))
        if buf.max() > 0:
            buf = gaussian_filter(buf, sigma=sigma)
            # Re-scale to preserve LD peak brightness
            target = max(all_intensities) if all_intensities else 210.0
            buf = buf / max(buf.max(), 1e-6) * target

        img_g = np.clip(buf, 0, 255).astype(np.uint8)
        return cv2.merge([img_g, img_g, img_g])

    # ------------------------------------------------------------------
    # v5: viewport-scale camera grain on the BODIPY extra channel.
    #
    # The bodipy extra channel reads its image straight from
    # ``_extra_channels[mode_id]["image"]`` and skips the parent
    # OpticalPipeline. Without this override the BODIPY background is
    # dead-flat (std ≈ 0.9 cnt at FOV corners) — internal-scale read
    # noise gets damped 4x by the bilinear downsample, per fucci v1 +
    # stress_granule v3 + spt v2 audits. This applies the same
    # viewport-scale FPN + per-frame shot noise + DC pedestal pattern
    # used by stress_granule, gated on ``self.mode == _ld_mode_id`` so
    # phase-contrast / DAPI / membrane stay handled by the parent
    # pipeline.
    # ------------------------------------------------------------------

    def _make_ld_fpn(self, shape) -> np.ndarray:
        """Cached fixed-pattern dark-frame texture at viewport scale."""
        cache = getattr(self, "_ld_fpn_cache", None)
        if cache is not None and cache[0] == shape:
            return cache[1]
        rng = np.random.default_rng(int(self.seed) + 81317)
        # Per-pixel FPN: sCMOS dark frame ~1.2-1.8 cnt RMS on uint8 scale.
        fpn = rng.normal(0.0, 1.5, shape).astype(np.float32)
        # Column stripe: Hamamatsu Orca / Andor Zyla line-readout pattern.
        col = rng.normal(0.0, 0.40, (1, shape[1])).astype(np.float32)
        composite = fpn + col
        self._ld_fpn_cache = (shape, composite)
        return composite

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Add viewport-scale camera grain on the BODIPY channel only."""
        # Convert BGR → grayscale first (parent default behaviour).
        if viewport.ndim == 3:
            viewport = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        ld_id = getattr(self, "_ld_mode_id", None)
        if ld_id is not None and self.mode == ld_id:
            shape = viewport.shape
            fpn = self._make_ld_fpn(shape)
            shot_rng = np.random.default_rng(
                int(self.seed) + int(getattr(self, "_snap_count", 0)) + 16447
            )
            v = viewport.astype(np.float32)
            # sqrt-style scaling: dim cytoplasm ~1.4 cnt RMS, bright LDs
            # ~3.5 cnt RMS — keeps droplets crisp against a textured
            # background. Real GFP/BODIPY epifluorescence at 60-80 ms
            # exposure on an 8-bit-displayed sCMOS frame matches this.
            shot_sigma = 0.7 + 0.18 * np.sqrt(np.clip(v, 0.0, 255.0))
            shot = shot_rng.normal(0.0, 1.0, shape).astype(np.float32) * shot_sigma
            # DC pedestal so dark areas show grain instead of clipping
            # to 0 — matches the typical 100-200 cnt sCMOS bias offset
            # rescaled to uint8 display range.
            out = v + fpn + shot + 5.0
            return np.clip(out, 0, 255).astype(np.uint8)
        return viewport
