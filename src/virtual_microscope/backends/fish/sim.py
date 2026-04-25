"""FISH probe imaging — backend-specific tissue simulation."""

import numpy as np
import cv2
from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim


class FishSim(DynamicVoronoiSim):
    """DynamicVoronoiSim with FISH probes for gene copy number analysis."""

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling: fluo gets the same min(0.02*exp, 2.0)
        cap as BF instead of the base class's unclamped 0.01*exp that silently
        capped fluo at grey 127 at default exposure=50. Confirmed lift across
        multiple backends (RD v3, yeast v6, calcium v5)."""
        import numpy as np
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    # --- v4 (2026-04-25): viewport-scale camera grain on the fish-channel.
    #
    # DV-wrapper extra channels read straight from
    # ``_extra_channels[mode_id]["image"]`` and skip the OpticalPipeline,
    # so without this override the Cy3 background reads dead-flat
    # (σ ≈ 1 cnt) while the BF/DAPI panels of the same backend look
    # photographic. We mirror the pattern used by FUCCI / lipid_droplet /
    # stress_granule: cached per-pixel FPN + per-snap sqrt-shot-noise
    # + small DC pedestal, all at viewport scale (so the 4× downsample
    # damping documented in the realism-audit notes doesn't apply).
    #
    # References: Femino 1998 (Cy3 single-mRNA FISH), Levsky & Singer 2003
    # (FISH review — granular tissue autofluorescence baseline);
    # Hamamatsu Orca-Flash 4.0 / Andor Zyla sCMOS dark-frame characterisation.

    def _make_fish_fpn(self, shape) -> np.ndarray:
        """Cached fixed-pattern dark-frame texture at viewport resolution."""
        cache = getattr(self, "_fish_fpn_cache", None)
        if cache is not None and cache[0] == shape:
            return cache[1]
        rng = np.random.default_rng(int(self.seed) + 73019)
        # Per-pixel FPN: sCMOS dark frame ~1-2 counts RMS on uint8 scale.
        fpn = rng.normal(0.0, 1.6, shape).astype(np.float32)
        # Column stripe: line-by-line readout asymmetry (Hamamatsu / Andor).
        col = rng.normal(0.0, 0.42, (1, shape[1])).astype(np.float32)
        composite = fpn + col
        self._fish_fpn_cache = (shape, composite)
        return composite

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Add viewport-scale camera grain on the fish-channel only.

        BF (mode 0), DAPI (mode 1), membrane (mode 2) are noised by the
        parent OpticalPipeline; the fish extra channel is not, so without
        this override its background sits dead-flat at σ ≈ 1 cnt and the
        spots float on uniform black (a giveaway cheap-fake).
        """
        # Convert BGR → grayscale first (parent default).
        if viewport.ndim == 3:
            viewport = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        fish_id = getattr(self, "_fish_mode_id", None)
        if fish_id is not None and self.mode == fish_id:
            shape = viewport.shape
            fpn = self._make_fish_fpn(shape)
            shot_rng = np.random.default_rng(
                int(self.seed) + int(getattr(self, "_snap_count", 0)) + 41131
            )
            v = viewport.astype(np.float32)
            # sqrt-style scaling: dim cytoplasm noise ~1.4 cnt, bright spots
            # ~3.5 cnt — keeps sub-resolution puncta crisp against a
            # textured background. Matches Cy3 epifluorescence at typical
            # 60-100 ms exposures on an 8-bit-displayed sCMOS frame.
            shot_sigma = 0.8 + 0.18 * np.sqrt(np.clip(v, 0.0, 255.0))
            shot = shot_rng.normal(0.0, 1.0, shape).astype(np.float32) * shot_sigma
            # DC pedestal: real sCMOS frames have a 100-200 cnt bias the
            # acquisition software subtracts; on uint8 a ~5-cnt floor lets
            # inter-cell gaps show grain instead of clipping to 0.
            out = v + fpn + shot + 5.0
            return np.clip(out, 0, 255).astype(np.uint8)
        return viewport

    def enable_fish_probes(
        self,
        core=None,
        locus_copies: int = 2,
        amplified_fraction: float = 0.15,
        deleted_fraction: float = 0.10,
        amplified_copies_range: tuple = (3, 6),
        probe_intensity: float = 215.0,
        probe_intensity_std: float = 20.0,
        fwhm_world_px: float = 1.8,
    ):
        """Add FISH probes for gene copy number analysis (Cy3-labeled, 'fish-channel').

        Simulates FISH (Fluorescence In Situ Hybridization) with a gene-of-interest
        locus probe.  Bright, sub-resolution Gaussian spots appear inside each
        nucleus — one spot per gene copy:

          Normal diploid cells:  2 spots (locus_copies=2)
          Amplified cells:       3–6 spots (oncogene amplification)
          Deleted / LOH cells:   0–1 spots

        Args:
            core: Optional UniMMCore — registers 'fish-channel' config.
            locus_copies: Normal diploid copy number (typically 2).
            amplified_fraction: Fraction of cells with copy number amplification.
            deleted_fraction: Fraction of cells with deletion (0–1 copies).
            amplified_copies_range: (min, max) copy numbers for amplified cells.
            probe_intensity: Mean spot brightness (0–255).
            probe_intensity_std: Cell-to-cell brightness heterogeneity.
            fwhm_world_px: Full-width at half-maximum per spot in world px.

        Returns:
            mode_id for the fish channel.
        """
        rng = self.rng
        s = self.internal_scale

        # Convert FWHM to Gaussian σ in internal pixels
        sigma_internal = (fwhm_world_px * s) / 2.355

        self._fish_spots = []        # List[List[dict]]: per cell, per spot
        self._fish_copy_numbers = [] # GT copy number per cell
        self._fish_locus_copies = locus_copies

        renderable = getattr(self, '_renderable', None)

        for i in range(self.n_cells):
            cx, cy = float(self.centers[i][0]), float(self.centers[i][1])
            nuc_r = (float(self.nucleus_radii[i])
                     if hasattr(self, 'nucleus_radii') else 20.0)

            # Determine copy number for this cell
            rv = float(rng.random())
            if rv < amplified_fraction:
                n_copies = int(rng.integers(amplified_copies_range[0],
                                            amplified_copies_range[1] + 1))
            elif rv < amplified_fraction + deleted_fraction:
                n_copies = int(rng.integers(0, 2))   # 0 or 1 (deletion/LOH)
            else:
                n_copies = locus_copies

            self._fish_copy_numbers.append(n_copies)

            # Ghost / non-renderable cells: record count, skip rendering
            if renderable is not None and not renderable[i]:
                self._fish_spots.append([])
                continue

            # Place n_copies spots randomly within the nucleus (uniform disc)
            spots = []
            for _ in range(n_copies):
                angle = float(rng.uniform(0, 2 * np.pi))
                r_place = float(rng.uniform(0, nuc_r * 0.80))
                sx = cx + r_place * np.cos(angle)
                sy = cy + r_place * np.sin(angle)
                intensity = float(np.clip(
                    rng.normal(probe_intensity, probe_intensity_std), 100, 255))
                spots.append({"x": sx, "y": sy, "intensity": intensity})
            self._fish_spots.append(spots)

        self._fish_sigma_internal = sigma_internal

        # Render initial FISH image and register channel
        fish_img = self._render_fish_full()

        # Cy3-like emission (550/570 nm) → orange/red filter wheel slot
        mode_id = self.add_channel(
            "fish", fish_img,
            filter_label="mRFP1-Q667(549/570)", led_label="ORANGE",
        )
        self._fish_mode_id = mode_id

        if core is not None:
            core.defineConfig("Channel", "fish-channel",
                              "LED", "Label", "ORANGE")
            core.defineConfig("Channel", "fish-channel",
                              "Filter Wheel", "Label", "mRFP1-Q667(549/570)")

        # Register render hook (FISH is static — no step hook needed)
        self._render_hooks[self._fish_mode_id] = self._render_fish_full

        return mode_id

    def get_fish_copy_numbers(self) -> dict:
        """Return FISH ground truth: copy number per cell.

        Returns dict with:
          n_cells, locus_copies_normal, copy_number_histogram,
          n_normal / n_amplified / n_deleted, per_cell list.
        """
        if not hasattr(self, '_fish_copy_numbers'):
            return {"enabled": False}

        counts = self._fish_copy_numbers
        locus = getattr(self, '_fish_locus_copies', 2)

        from collections import Counter
        cn_hist = Counter(counts)

        per_cell = []
        for i, n in enumerate(counts):
            cx, cy = 0.0, 0.0
            if i < len(self.centers):
                cx, cy = float(self.centers[i][0]), float(self.centers[i][1])
            spots = self._fish_spots[i] if i < len(self._fish_spots) else []
            per_cell.append({
                "cell_id": int(i),
                "copy_number": int(n),
                "n_spots": int(len(spots)),
                "x": round(cx, 1), "y": round(cy, 1),
                "is_amplified": bool(n > locus),
                "is_deleted": bool(n < locus),
            })

        n_amp = sum(1 for p in per_cell if p["is_amplified"])
        n_del = sum(1 for p in per_cell if p["is_deleted"])

        return {
            "enabled": True,
            "n_cells": int(len(per_cell)),
            "locus_copies_normal": int(locus),
            "copy_number_histogram": {int(k): int(v)
                                       for k, v in sorted(cn_hist.items())},
            "n_normal": int(len(per_cell) - n_amp - n_del),
            "n_amplified": int(n_amp),
            "n_deleted": int(n_del),
            "amplified_fraction": round(n_amp / max(1, len(per_cell)), 3),
            "deleted_fraction": round(n_del / max(1, len(per_cell)), 3),
            "per_cell": per_cell,
        }

    def _render_fish_full(self) -> np.ndarray:
        """Render FISH channel: tight sub-resolution Gaussians inside nuclei."""
        s = self.internal_scale
        sigma = float(getattr(self, '_fish_sigma_internal', 2.5))
        r_px = max(4, int(sigma * 4.0))

        buf = np.zeros((self._ih, self._iw), dtype=np.float32)

        for cell_spots in self._fish_spots:
            for spot in cell_spots:
                xi = spot["x"] * s
                yi = spot["y"] * s
                intensity = float(spot["intensity"])
                xi_i, yi_i = int(round(xi)), int(round(yi))
                x_lo = max(0, xi_i - r_px)
                x_hi = min(self._iw, xi_i + r_px + 1)
                y_lo = max(0, yi_i - r_px)
                y_hi = min(self._ih, yi_i + r_px + 1)
                if x_lo >= x_hi or y_lo >= y_hi:
                    continue
                px_arr = np.arange(x_lo, x_hi, dtype=np.float32)
                py_arr = np.arange(y_lo, y_hi, dtype=np.float32)
                Xp, Yp = np.meshgrid(px_arr, py_arr)
                r2 = (Xp - xi) ** 2 + (Yp - yi) ** 2
                buf[y_lo:y_hi, x_lo:x_hi] += intensity * np.exp(
                    -r2 / (2 * sigma ** 2))

        img_g = np.clip(buf, 0, 255).astype(np.uint8)
        return cv2.merge([img_g, img_g, img_g])
