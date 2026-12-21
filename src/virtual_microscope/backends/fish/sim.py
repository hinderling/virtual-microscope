"""FISH probe imaging — backend-specific tissue simulation.

Simulates clinical interphase Fluorescence In Situ Hybridisation (FISH), e.g.,
HER2 SpectrumOrange/Cy3 probes counterstained with DAPI on fixed epithelial
tissue sections.

Key optical & biological features:
- Exact pixel-locked alignment with VoronoiSim's organic DAPI nuclei
  (`_nuc_center`, `_nuc_aspect`, `_nuc_orient`, `_cell_nuc_harmonics`,
  `_cell_nucleoli`).
- Realistic interphase gene copy number distributions:
  - Normal diploid cells: 2 crisp, well-separated diffraction-limited puncta.
  - Amplified cells: 1-2 normal alleles + 1-2 tight HSR/double-minute
    micro-clusters of partially overlapping pinpoint signals.
  - Deleted / LOH cells: 0 or 1 punctum.
- Per-spot 3D nuclear Z depth: realistic focal-plane variation across probes
  inside the ~4-6 um interphase nucleus, with energy-conserving 3D axial PSF
  defocus when scanning Z.
- Subtle non-specific Cy3 chromatin/tissue autofluorescence (~20x dimmer than
  probe puncta, no artificial nuclear rim rings) + realistic sCMOS sensor noise
  (Poisson shot noise, read noise, mild FPN, sparse warm pixels).
- Linear `(exposure / 50.0) * intensity` response (`intensity=0` dark).
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim
from virtual_microscope.sims.voronoi.voronoi import (
    _fast_blur,
    _get_texture_tiles,
    _paint_quantized,
    _tile_full,
)


class FishSim(DynamicVoronoiSim):
    """DynamicVoronoiSim with photorealistic 3D-Z-aware interphase FISH probes."""

    def __init__(
        self,
        migration_speed: float = 0.0,
        random_motility: float = 0.0,
        division_rate: float = 0.0,
        apoptosis_rate: float = 0.0,
        **kwargs,
    ):
        super().__init__(
            migration_speed=migration_speed,
            random_motility=random_motility,
            division_rate=division_rate,
            apoptosis_rate=apoptosis_rate,
            **kwargs,
        )
        self._last_exposure_scale: float = 1.0
        self._fish_bg_full: np.ndarray | None = None
        self._fish_cyto_cache: dict | None = None
        self._fish_fwhm_world_px: float = 0.50
        self._fish_green_mode_id: int | None = None
        self._fish_green_spots: list[list[dict]] = []
        self._fish_mrna_red: list[list[dict]] = []
        self._fish_mrna_green: list[list[dict]] = []
        self._fixed_specimen: bool = self._is_static_tissue()

    def _is_static_tissue(self) -> bool:
        """True when specimen is a static fixed FISH tissue section."""
        return (
            self.migration_speed == 0.0
            and self.random_motility == 0.0
            and self.division_rate == 0.0
            and self.apoptosis_rate == 0.0
            and self.wound_region is None
        )

    def step(self, dt: float = 1.0):
        """Advance simulation clock on fixed FISH tissue without migrating cells.

        Fixed FISH sections are static specimens; skipping unnecessary Voronoi
        re-tessellation keeps DAPI nuclei and FISH probes locked together and
        keeps RealtimeEngine snaps fast.
        """
        if self._is_static_tissue():
            self._time += dt
            self.frame_count += 1
            if self.z_drift_rate != 0 or self.z_drift_noise > 0:
                self._accumulate_z_drift(dt)
            return
        super().step(dt=dt)

    def step_autonomous(self, dt: float = 1.0):
        """Background RealtimeEngine tick — no-op migration on fixed FISH tissue."""
        if self._is_static_tissue():
            self._time += dt
            self.frame_count += 1
            if self.z_drift_rate != 0 or self.z_drift_noise > 0:
                self._accumulate_z_drift(dt)
            return
        super().step_autonomous(dt=dt)

    # ── Exposure & sCMOS sensor readout ──────────────────────────────────

    def _apply_exposure(self, viewport, exposure, intensity):
        """Linear exposure & illumination scaling: `(exposure / 50.0) * intensity`."""
        scale = max(0.0, float(intensity) * (float(exposure) / 50.0))
        self._last_exposure_scale = scale
        if scale <= 0.0:
            return np.zeros_like(viewport)
        return np.clip(viewport.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)

    def _make_fish_sensor_maps(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Cached sCMOS fixed-pattern dark texture + sparse warm/hot pixels."""
        cache = getattr(self, "_fish_sensor_cache", None)
        if cache is not None and cache[0] == shape:
            return cache[1], cache[2]

        h, w = shape
        rng = np.random.default_rng(int(self.seed) + 73019)
        # Subtle per-pixel FPN + weak column readout asymmetry (sCMOS)
        fpn = rng.normal(0.0, 0.55, (h, w)).astype(np.float32)
        col = rng.normal(0.0, 0.22, (1, w)).astype(np.float32)
        fpn_map = fpn + col

        # Sparse sCMOS warm/hot pixels (~18 single-pixel sensor defects)
        hot_map = np.zeros((h, w), dtype=np.float32)
        n_hot = max(8, int((h * w) / 16384))
        hy = rng.integers(0, h, size=n_hot)
        hx = rng.integers(0, w, size=n_hot)
        hot_vals = rng.uniform(10.0, 32.0, size=n_hot).astype(np.float32)
        hot_map[hy, hx] = hot_vals

        self._fish_sensor_cache = (shape, fpn_map, hot_map)
        return fpn_map, hot_map

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Convert to grayscale and add realistic sCMOS sensor noise on FISH & DAPI modes."""
        if viewport.ndim == 3:
            viewport = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)

        fish_id = getattr(self, "_fish_mode_id", None)
        green_id = getattr(self, "_fish_green_mode_id", None)
        if self.mode in (fish_id, green_id) and self.mode is not None:
            scale = float(getattr(self, "_last_exposure_scale", 1.0))
            if scale <= 0.0:
                # Excitation off (intensity=0 or exposure=0): dark frame
                return np.zeros_like(viewport)

            shape = viewport.shape
            fpn_map, hot_map = self._make_fish_sensor_maps(shape)
            ch_salt = 41131 if self.mode == fish_id else 59273
            shot_rng = np.random.default_rng(
                int(self.seed) + int(getattr(self, "_snap_count", 0)) * 997 + ch_salt
            )
            v = viewport.astype(np.float32)

            # Temperature mildly modulates dark/read noise (static fixed specimen)
            temp_c = self._get_temperature()
            temp_mult = 1.0 + 0.012 * max(0.0, temp_c - 20.0)

            # Poisson photon shot noise + sCMOS read noise
            read_sigma = 1.15 * temp_mult
            shot_sigma = np.sqrt(read_sigma * read_sigma + 0.070 * np.maximum(v, 0.0))
            noise = shot_rng.standard_normal(shape, dtype=np.float32) * shot_sigma

            # Hot pixels scale gently with exposure time (dark current)
            exp_ratio = max(0.1, float(getattr(self, "_current_exposure", 50.0)) / 50.0)
            hot = hot_map * (min(exp_ratio, 3.0) * temp_mult)

            # Subtle dark-frame pedestal (~1.8 ADU) keeps sCMOS background natural (never flat 0)
            pedestal = 1.8 * min(1.0, scale)
            out = v + fpn_map * temp_mult + noise + hot + pedestal
            return np.clip(out, 0.0, 255.0).astype(np.uint8)

        return super()._finalize_output(viewport)

    # ── Exact organic nuclear geometry helpers (matching VoronoiSim) ─────

    def _nuc_local_radius(self, i: int, theta: float) -> float:
        """Organic contour modulation factor at local polar angle theta (including kidney indent)."""
        h = self._cell_nuc_harmonics[i]
        wob = float(
            1.0
            + h[0] * np.cos(2.0 * theta + h[1])
            + h[2] * np.cos(3.0 * theta + h[3])
        )
        if hasattr(self, "_cell_nuc_kidney") and i < len(self._cell_nuc_kidney):
            kd = self._cell_nuc_kidney[i]
            if kd[0] > 0.0:
                d_th = float(np.arctan2(np.sin(theta - kd[1]), np.cos(theta - kd[1])))
                wob -= float(kd[0] * np.exp(-((d_th / max(float(kd[2]), 0.25)) ** 2)))
        return float(np.clip(wob, 0.62, 1.25))

    def _nuc_polar_to_world(self, i: int, rho: float, theta: float) -> tuple[float, float]:
        """Map normalized nuclear polar coords (rho in [0, 1], theta) to world (x, y)."""
        ncx, ncy = self._nuc_center(i)
        r_w = max(3.0, float(self.nucleus_radii[i]))
        asp = float(self._nuc_aspect[i])
        ori = float(self._nuc_orient[i])
        wobble = self._nuc_local_radius(i, theta)
        lx = rho * (r_w * asp) * wobble * np.cos(theta)
        ly = rho * r_w * wobble * np.sin(theta)
        co, so = np.cos(ori), np.sin(ori)
        return float(ncx + lx * co - ly * so), float(ncy + lx * so + ly * co)

    def _is_inside_nucleus(self, i: int, wx: float, wy: float, margin: float = 0.78) -> bool:
        """Return True iff world point (wx, wy) lies strictly inside nucleus i."""
        ncx, ncy = self._nuc_center(i)
        r_w = max(3.0, float(self.nucleus_radii[i]))
        asp = float(self._nuc_aspect[i])
        ori = float(self._nuc_orient[i])
        dx = wx - ncx
        dy = wy - ncy
        co, so = np.cos(ori), np.sin(ori)
        lx = dx * co + dy * so
        ly = -dx * so + dy * co
        ux = lx / (r_w * asp)
        uy = ly / r_w
        theta = float(np.arctan2(uy, ux))
        wobble = self._nuc_local_radius(i, theta)
        return float(np.hypot(ux, uy)) <= margin * wobble

    def _hits_nucleolus(self, i: int, wx: float, wy: float) -> bool:
        """Return True if world point (wx, wy) falls inside a dark nucleolus core."""
        if i >= len(self._cell_nucleoli):
            return False
        ncx, ncy = self._nuc_center(i)
        r_w = max(3.0, float(self.nucleus_radii[i]))
        asp = float(self._nuc_aspect[i])
        ori = float(self._nuc_orient[i])
        co, so = np.cos(ori), np.sin(ori)
        for ang, dist_f, rad_f in self._cell_nucleoli[i]:
            lx = dist_f * r_w * asp * np.cos(ang)
            ly = dist_f * r_w * np.sin(ang)
            px = ncx + lx * co - ly * so
            py = ncy + lx * so + ly * co
            if np.hypot(wx - px, wy - py) < 0.85 * rad_f * r_w:
                return True
        return False

    def _sample_spot_in_nucleus(
        self,
        rng: np.random.Generator,
        i: int,
        existing: list[tuple[float, float]],
        min_sep: float = 0.0,
        rho_min: float = 0.10,
        rho_max: float = 0.72,
    ) -> tuple[float, float]:
        """Sample a spot strictly inside organic nucleus i, avoiding nucleoli & collisions."""
        best_pt = None
        best_score = -1.0
        for _ in range(28):
            theta = float(rng.uniform(0.0, 2.0 * np.pi))
            # Uniform area sampling in annulus [rho_min, rho_max]
            u = float(rng.uniform(rho_min * rho_min, rho_max * rho_max))
            rho = float(np.sqrt(u))
            sx, sy = self._nuc_polar_to_world(i, rho, theta)
            if not (1.0 <= sx < self.width - 1.0 and 1.0 <= sy < self.height - 1.0):
                continue
            in_nuc_core = self._hits_nucleolus(i, sx, sy)
            if existing:
                d_min = min(float(np.hypot(sx - ex, sy - ey)) for ex, ey in existing)
            else:
                d_min = 1e6
            if not in_nuc_core and d_min >= min_sep:
                return sx, sy
            score = d_min - (100.0 if in_nuc_core else 0.0)
            if score > best_score:
                best_score = score
                best_pt = (sx, sy)
        if best_pt is not None:
            return best_pt
        return self._nuc_polar_to_world(i, 0.25, float(rng.uniform(0.0, 2.0 * np.pi)))

    # ── FISH probe generation ────────────────────────────────────────────

    def enable_fish_probes(
        self,
        core=None,
        locus_copies: int = 2,
        amplified_fraction: float = 0.15,
        deleted_fraction: float = 0.10,
        amplified_copies_range: tuple = (5, 10),
        probe_intensity: float = 242.0,
        probe_intensity_std: float = 16.0,
        fwhm_world_px: float = 0.50,
        cluster_amplified: bool = True,
        cytoplasmic_mrna: bool = True,
    ):
        """Add clinical HER2/SpectrumOrange FISH probes ('fish-channel').

        Simulates interphase FISH with sub-resolution diffraction-limited
        Cy3/SpectrumOrange probe puncta aligned pixel-for-pixel inside the
        organic DAPI nuclei:

          Normal diploid cells:  2 crisp well-separated dots (`locus_copies=2`)
          Amplified cells:       1-2 normal dots + 1-2 tight HSR micro-clusters
                                 of partially overlapping pinpoint copies
          Deleted / LOH cells:   0 or 1 dot

        Args:
            core: Optional UniMMCore — registers 'fish-channel' config.
            locus_copies: Normal diploid copy number (typically 2).
            amplified_fraction: Fraction of cells with gene amplification.
            deleted_fraction: Fraction of cells with deletion (0–1 copies).
            amplified_copies_range: (min, max) copy numbers for amplified cells.
            probe_intensity: Mean peak spot brightness (0–255).
            probe_intensity_std: Spot-to-spot brightness heterogeneity.
            fwhm_world_px: Full-width at half-maximum per in-focus spot in world px.
            cluster_amplified: Cluster extra amplified copies into HSR micro-foci.

        Returns:
            mode_id for the fish channel.
        """
        self._ensure_cell_looks()
        rng = self.rng
        s = self.internal_scale

        self._fish_fwhm_world_px = float(fwhm_world_px)
        sigma_internal = (fwhm_world_px * s) / 2.355
        self._fish_sigma_internal = sigma_internal

        self._fish_spots = []         # List[List[dict]]: per cell, per spot
        self._fish_copy_numbers = []  # GT copy number per cell
        self._fish_locus_copies = int(locus_copies)
        self._fish_n_amplified_clusters = 0

        renderable = getattr(self, "_renderable", None)
        alive = getattr(self, "alive", None)

        for i in range(self.n_cells):
            # Determine copy number for this cell
            rv = float(rng.random())
            if rv < amplified_fraction:
                lo_c, hi_c = int(amplified_copies_range[0]), int(amplified_copies_range[1])
                n_copies = int(rng.integers(lo_c, max(lo_c, hi_c) + 1))
            elif rv < amplified_fraction + deleted_fraction:
                # Clinical LOH: mostly hemizygous (1 copy), occasional homozygous (0)
                n_copies = 0 if float(rng.random()) < 0.25 else 1
            else:
                n_copies = int(locus_copies)

            self._fish_copy_numbers.append(n_copies)

            # Skip non-renderable / dead cells
            if (renderable is not None and not renderable[i]) or (
                alive is not None and not alive[i]
            ):
                self._fish_spots.append([])
                continue

            ncx, ncy = self._nuc_center(i)
            if not (0.0 <= ncx < self.width and 0.0 <= ncy < self.height):
                self._fish_spots.append([])
                continue

            r_w = max(3.0, float(self.nucleus_radii[i]))
            spots: list[dict] = []
            placed_xy: list[tuple[float, float]] = []

            def _sample_z(base_z: float = 0.0, tight: bool = False) -> float:
                if tight:
                    return float(np.clip(base_z + rng.normal(0.0, 0.28), -1.6, 1.6))
                # ~64% razor sharp near focal midplane, ~36% slightly out of plane for rich 3D Z depth
                if float(rng.random()) < 0.64:
                    return float(np.clip(rng.normal(0.0, 0.26), -0.65, 0.65))
                sign = -1.0 if float(rng.random()) < 0.5 else 1.0
                return float(sign * rng.uniform(0.75, 1.65))

            is_amp = cluster_amplified and (n_copies > locus_copies)

            if not is_amp:
                min_sep = max(2.0 * fwhm_world_px, 0.42 * r_w) if n_copies == 2 else 1.5 * fwhm_world_px
                for _ in range(n_copies):
                    sx, sy = self._sample_spot_in_nucleus(
                        rng, i, placed_xy, min_sep=min_sep, rho_min=0.12, rho_max=0.70,
                    )
                    placed_xy.append((sx, sy))
                    intensity = float(
                        np.clip(rng.normal(probe_intensity, probe_intensity_std), 145.0, 255.0)
                    )
                    spots.append({
                        "x": sx,
                        "y": sy,
                        "z": _sample_z(),
                        "intensity": intensity,
                        "cluster": False,
                    })
            else:
                # Amplified nucleus: 1-2 scattered normal alleles + 1-2 tight HSR micro-clusters
                n_scattered = min(max(1, int(locus_copies)), n_copies - 2) if n_copies >= 4 else 1
                n_extra = n_copies - n_scattered
                n_clusters = 2 if (n_extra >= 7 and float(rng.random()) < 0.42) else 1

                # Place normal/scattered copies first
                min_sep = max(1.8 * fwhm_world_px, 0.35 * r_w)
                for _ in range(n_scattered):
                    sx, sy = self._sample_spot_in_nucleus(
                        rng, i, placed_xy, min_sep=min_sep, rho_min=0.22, rho_max=0.72,
                    )
                    placed_xy.append((sx, sy))
                    intensity = float(
                        np.clip(rng.normal(probe_intensity * 0.96, probe_intensity_std), 145.0, 255.0)
                    )
                    spots.append({
                        "x": sx,
                        "y": sy,
                        "z": _sample_z(),
                        "intensity": intensity,
                        "cluster": False,
                    })

                # Split extra copies across 1 or 2 tight micro-clusters
                cluster_sizes = (
                    [n_extra]
                    if n_clusters == 1
                    else [n_extra // 2, n_extra - n_extra // 2]
                )
                cluster_anchors: list[tuple[float, float]] = []
                # Cluster spatial spread scales smoothly with nucleus size so
                # sub-foci form tight grape-like HER2 micro-clusters without fusing
                # into a single flat-topped blob.
                jitter_w = max(1.35, min(2.8, 0.175 * r_w))
                min_sub_sep = max(1.15 * fwhm_world_px, 0.135 * r_w)

                for c_size in cluster_sizes:
                    ax, ay = self._sample_spot_in_nucleus(
                        rng, i, cluster_anchors,
                        min_sep=max(3.5 * fwhm_world_px, 0.45 * r_w),
                        rho_min=0.10, rho_max=0.48,
                    )
                    cluster_anchors.append((ax, ay))
                    z_cluster = float(np.clip(rng.normal(0.0, 0.25), -0.65, 0.65))
                    sub_pts: list[tuple[float, float]] = []

                    for _ in range(c_size):
                        chosen = (ax, ay)
                        for attempt in range(25):
                            spread = jitter_w * (1.0 + 0.05 * attempt)
                            cand_x = ax + float(rng.normal(0.0, spread))
                            cand_y = ay + float(rng.normal(0.0, spread))
                            if not self._is_inside_nucleus(i, cand_x, cand_y, margin=0.78):
                                continue
                            if sub_pts:
                                d_sub = min(
                                    float(np.hypot(cand_x - px, cand_y - py))
                                    for px, py in sub_pts
                                )
                                if d_sub < min_sub_sep and attempt < 18:
                                    continue
                            chosen = (cand_x, cand_y)
                            break
                        sub_pts.append(chosen)
                        placed_xy.append(chosen)
                        # Slight brightness heterogeneity across cluster sub-foci
                        intensity = float(
                            np.clip(
                                rng.normal(probe_intensity * 1.03, probe_intensity_std * 1.15),
                                155.0,
                                255.0,
                            )
                        )
                        spots.append({
                            "x": chosen[0],
                            "y": chosen[1],
                            "z": _sample_z(base_z=z_cluster, tight=True),
                            "intensity": intensity,
                            "cluster": True,
                        })

                self._fish_n_amplified_clusters += 1

            self._fish_spots.append(spots)

        # Generate paired diploid SpectrumGreen / FITC centromeric reference probes (CEP17)
        # Uses an independent RNG stream so primary red HER2 spot coordinates stay identical.
        grng = np.random.default_rng(int(self.seed) + 88421)
        self._fish_green_spots = []
        for i in range(self.n_cells):
            if (renderable is not None and not renderable[i]) or (
                alive is not None and not alive[i]
            ):
                self._fish_green_spots.append([])
                continue
            ncx, ncy = self._nuc_center(i)
            if not (0.0 <= ncx < self.width and 0.0 <= ncy < self.height):
                self._fish_green_spots.append([])
                continue
            r_w = max(3.0, float(self.nucleus_radii[i]))
            red_spots = self._fish_spots[i]
            g_spots: list[dict] = []
            g_placed: list[tuple[float, float]] = []
            n_ref = int(locus_copies)  # normal diploid 2 CEP17 control signals
            for k_ref in range(n_ref):
                # ~45% loosely paired near a red allele (classic dual-color FISH proximity),
                # ~55% independent chromatin position inside the nucleus
                chosen_xy = None
                if red_spots and k_ref < len(red_spots) and float(grng.random()) < 0.45:
                    rs = red_spots[k_ref]
                    for _ in range(16):
                        ang = float(grng.uniform(0.0, 2.0 * np.pi))
                        dist = float(grng.uniform(max(1.5, 1.3 * fwhm_world_px), max(3.2, 0.34 * r_w)))
                        cx_g = float(rs["x"]) + dist * np.cos(ang)
                        cy_g = float(rs["y"]) + dist * np.sin(ang)
                        if self._is_inside_nucleus(i, cx_g, cy_g, margin=0.76) and not self._hits_nucleolus(i, cx_g, cy_g):
                            chosen_xy = (cx_g, cy_g)
                            break
                if chosen_xy is None:
                    chosen_xy = self._sample_spot_in_nucleus(
                        grng, i, g_placed,
                        min_sep=max(2.0 * fwhm_world_px, 0.38 * r_w),
                        rho_min=0.10, rho_max=0.72,
                    )
                g_placed.append(chosen_xy)
                # Independent 3D nuclear Z depth for each FITC control spot
                if float(grng.random()) < 0.65:
                    gz = float(np.clip(grng.normal(0.0, 0.25), -0.65, 0.65))
                else:
                    gsign = -1.0 if float(grng.random()) < 0.5 else 1.0
                    gz = float(gsign * grng.uniform(0.70, 1.55))
                g_int = float(np.clip(grng.normal(probe_intensity * 0.96, probe_intensity_std), 140.0, 255.0))
                g_spots.append({
                    "x": chosen_xy[0],
                    "y": chosen_xy[1],
                    "z": gz,
                    "intensity": g_int,
                    "cluster": False,
                })
            self._fish_green_spots.append(g_spots)

        # Build adherent cytoplasmic silhouette & sample crisp cytoplasmic smFISH mRNA puncta
        self._fish_cyto_cache = None
        self._fish_mrna_red = []
        self._fish_mrna_green = []
        if cytoplasmic_mrna:
            cyto_world = self._get_adherent_cyto_world_mask()
            mrng = np.random.default_rng(int(self.seed) + 149231)
            for i in range(self.n_cells):
                if (renderable is not None and not renderable[i]) or (
                    alive is not None and not alive[i]
                ):
                    self._fish_mrna_red.append([])
                    self._fish_mrna_green.append([])
                    continue
                poly = self.render_polygons[i] if i < len(self.render_polygons) else None
                if poly is None or len(poly) < 3:
                    self._fish_mrna_red.append([])
                    self._fish_mrna_green.append([])
                    continue
                n_cn = self._fish_copy_numbers[i]
                if n_cn > locus_copies:
                    # Transcriptionally bursting / amplified cell: dense crisp mRNA spray
                    n_red_m = int(mrng.integers(145, 235))
                    n_grn_m = int(mrng.integers(145, 235))
                elif n_cn < locus_copies:
                    # Low-expressing / deleted cell
                    n_red_m = int(mrng.integers(8, 22))
                    n_grn_m = int(mrng.integers(10, 26))
                else:
                    # Basal expressing cell with natural cell-to-cell heterogeneity
                    tier = float(mrng.random())
                    if tier < 0.35:
                        n_red_m = int(mrng.integers(14, 34))
                        n_grn_m = int(mrng.integers(16, 38))
                    else:
                        n_red_m = int(mrng.integers(32, 72))
                        n_grn_m = int(mrng.integers(34, 76))

                # Build tight bounding box of cell i's retracted cytoplasmic mask
                x0_b = max(0, int(np.floor(poly[:, 0].min())))
                x1_b = min(self.width, int(np.ceil(poly[:, 0].max())) + 1)
                y0_b = max(0, int(np.floor(poly[:, 1].min())))
                y1_b = min(self.height, int(np.ceil(poly[:, 1].max())) + 1)
                bw, bh = x1_b - x0_b, y1_b - y0_b
                if bw < 4 or bh < 4:
                    self._fish_mrna_red.append([])
                    self._fish_mrna_green.append([])
                    continue
                cell_u8 = np.zeros((bh, bw), dtype=np.uint8)
                p_rel = np.rint(poly - np.array([x0_b, y0_b], dtype=np.float32)).astype(np.int32)
                cv2.fillPoly(cell_u8, [p_rel], 255)
                valid_px = (cell_u8 > 0) & (cyto_world[y0_b:y1_b, x0_b:x1_b] > 0.24)
                vy, vx = np.nonzero(valid_px)
                if len(vx) == 0:
                    self._fish_mrna_red.append([])
                    self._fish_mrna_green.append([])
                    continue
                ncx, ncy = self._nuc_center(i)
                r_w = max(3.0, float(self.nucleus_radii[i]))
                wx_all = vx.astype(np.float32) + float(x0_b)
                wy_all = vy.astype(np.float32) + float(y0_b)
                # Exclude nuclear interior so mRNA puncta stay predominantly cytoplasmic
                # (with ~8% allowed over/under nuclear focal plane as in widefield 3D cells)
                d_nuc = np.hypot(wx_all - ncx, wy_all - ncy)
                cyto_only = d_nuc > (0.98 * r_w)
                if int(cyto_only.sum()) >= 12:
                    wx_c = wx_all[cyto_only]
                    wy_c = wy_all[cyto_only]
                else:
                    wx_c, wy_c = wx_all, wy_all
                # Slight perinuclear-to-mid-cytoplasmic enrichment (matches real smFISH)
                d_c = np.hypot(wx_c - ncx, wy_c - ncy)
                w_prob = np.exp(-0.5 * (d_c / max(2.6 * r_w, 12.0)) ** 2) + 0.35
                w_prob /= float(w_prob.sum())

                def _draw_mrna(count: int, base_int: float) -> list[dict]:
                    if count <= 0:
                        return []
                    picks = mrng.choice(len(wx_c), size=count, replace=True, p=w_prob)
                    out_sp: list[dict] = []
                    for pk in picks:
                        sx = float(wx_c[pk] + mrng.uniform(-0.45, 0.45))
                        sy = float(wy_c[pk] + mrng.uniform(-0.45, 0.45))
                        if float(mrng.random()) < 0.74:
                            sz = float(np.clip(mrng.normal(0.0, 0.22), -0.55, 0.55))
                        else:
                            sz = float(mrng.choice([-1.0, 1.0]) * mrng.uniform(0.60, 1.25))
                        sint = float(np.clip(mrng.normal(base_int, 34.0), 110.0, 255.0))
                        out_sp.append({
                            "x": sx,
                            "y": sy,
                            "z": sz,
                            "intensity": sint,
                            "cluster": False,
                            "mrna": True,
                        })
                    return out_sp

                self._fish_mrna_red.append(_draw_mrna(n_red_m, probe_intensity * 0.94))
                self._fish_mrna_green.append(_draw_mrna(n_grn_m, probe_intensity * 0.96))
        else:
            self._fish_mrna_red = [[] for _ in range(self.n_cells)]
            self._fish_mrna_green = [[] for _ in range(self.n_cells)]

        # Build subtle, anatomically aligned Cy3/FITC autofluorescence background once
        self._fish_bg_full = self._build_fish_bg_full()

        # Render full-res FISH images and register extra channels
        fish_img = self._render_fish_full()
        fish_green_img = self._render_fish_green_full()

        # Cy3 / SpectrumOrange emission (549/570 nm) -> green-excited orange/red filter slot
        if getattr(self, "_fish_mode_id", None) in self._extra_channels:
            mode_id = self._fish_mode_id
            self._extra_channels[mode_id]["image"] = fish_img
        else:
            mode_id = self.add_channel(
                "fish",
                fish_img,
                filter_label="mRFP1-Q66T(549/570)",
                led_label="GREEN",
            )
            self._fish_mode_id = mode_id

        # FITC / SpectrumGreen emission (483/506 nm) -> blue-excited green reference slot (CEP17)
        if getattr(self, "_fish_green_mode_id", None) in self._extra_channels:
            green_mode_id = self._fish_green_mode_id
            self._extra_channels[green_mode_id]["image"] = fish_green_img
        else:
            green_mode_id = self.add_channel(
                "fish-green",
                fish_green_img,
                filter_label="TagGFP2(483/506)",
                led_label="BLUE",
            )
            self._fish_green_mode_id = green_mode_id

        if core is not None:
            core.defineConfig("Channel", "fish-channel", "LED", "Label", "GREEN")
            core.defineConfig(
                "Channel", "fish-channel", "Filter Wheel", "Label", "mRFP1-Q66T(549/570)"
            )
            core.defineConfig("Channel", "fish-green-channel", "LED", "Label", "BLUE")
            core.defineConfig(
                "Channel", "fish-green-channel", "Filter Wheel", "Label", "TagGFP2(483/506)"
            )

        self._render_hooks[self._fish_mode_id] = self._render_fish_full
        self._render_hooks[self._fish_green_mode_id] = self._render_fish_green_full

        # Declare FPbase fluorophores for modular MicroscopeRig spectral mixing
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=1.45),
            SampleFluorophore("her2", self._fish_mode_id, "mRFP1-Q66T", relative_brightness=1.25),
            SampleFluorophore("cep17", self._fish_green_mode_id, "TagGFP2", relative_brightness=1.10),
        ]
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None
        return mode_id

    def on_mount(self, rig) -> None:
        """Auto-enable HER2/CEP17 FISH probes when mounted directly onto a MicroscopeRig."""
        if getattr(self, "_fish_mode_id", None) is None:
            kw = getattr(self, "_fish_init_kwargs", None) or {}
            self.enable_fish_probes(
                core=None,
                locus_copies=kw.get("locus_copies", 2),
                amplified_fraction=kw.get("amplified_fraction", 0.15),
                deleted_fraction=kw.get("deleted_fraction", 0.10),
                amplified_copies_range=kw.get("amplified_copies_range", (5, 10)),
                probe_intensity=242.0,
                probe_intensity_std=16.0,
                fwhm_world_px=0.50,
                cluster_amplified=True,
            )

    def _augment_transmitted_fields_full(
        self,
        opd: np.ndarray,
        absorb: np.ndarray,
        scatter: np.ndarray,
        tx_scale: int,
    ) -> None:
        """Subtle flat alcohol-fixed tissue profile for interphase FISH sections."""
        if self._is_static_tissue():
            opd *= np.float32(0.92)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean un-noised float32 viewport photon field for FISH/DAPI modes."""
        fish_id = getattr(self, "_fish_mode_id", None)
        green_id = getattr(self, "_fish_green_mode_id", None)
        if mode_id is not None and mode_id in (fish_id, green_id):
            saved_mode = self.mode
            try:
                self.mode = mode_id
                vp = self._crop_fov(None)
            finally:
                self.mode = saved_mode
            if vp.ndim == 3:
                vp = vp[:, :, 0]
            return vp.astype(np.float32, copy=False)
        return super()._render_raw_fluo_channel(mode_id)

    def get_fish_copy_numbers(self) -> dict:
        """Return FISH ground truth: copy number per cell.

        Returns dict with:
          n_cells, locus_copies_normal, copy_number_histogram,
          n_normal / n_amplified / n_deleted, per_cell list.
        """
        if not hasattr(self, "_fish_copy_numbers"):
            return {"enabled": False}

        counts = self._fish_copy_numbers
        locus = getattr(self, "_fish_locus_copies", 2)

        from collections import Counter

        cn_hist = Counter(counts)

        per_cell = []
        for i, n in enumerate(counts):
            cx, cy = 0.0, 0.0
            if i < len(self.cell_centroids):
                cx, cy = self._nuc_center(i)
            elif i < len(self.centers):
                cx, cy = float(self.centers[i][0]), float(self.centers[i][1])
            spots = self._fish_spots[i] if i < len(self._fish_spots) else []
            per_cell.append({
                "cell_id": int(i),
                "copy_number": int(n),
                "n_spots": int(len(spots)),
                "x": round(float(cx), 1),
                "y": round(float(cy), 1),
                "is_amplified": bool(n > locus),
                "is_deleted": bool(n < locus),
            })

        n_amp = sum(1 for p in per_cell if p["is_amplified"])
        n_del = sum(1 for p in per_cell if p["is_deleted"])

        return {
            "enabled": True,
            "n_cells": int(len(per_cell)),
            "locus_copies_normal": int(locus),
            "copy_number_histogram": {
                int(k): int(v) for k, v in sorted(cn_hist.items())
            },
            "n_normal": int(len(per_cell) - n_amp - n_del),
            "n_amplified": int(n_amp),
            "n_deleted": int(n_del),
            "amplified_fraction": round(n_amp / max(1, len(per_cell)), 3),
            "deleted_fraction": round(n_del / max(1, len(per_cell)), 3),
            "per_cell": per_cell,
        }

    # ── High-NA adherent spread-cell cytoplasm & crisp 60x DAPI ──────────

    def _build_adherent_cyto_field(self, h: int, w: int, s: float) -> tuple[np.ndarray, np.ndarray]:
        """Build retracted adherent spread-cell cytoplasm silhouette & fine texture.

        Produces organic concave intercellular clefts (pitch-black extracellular
        space between spread cells), delicate wispy ruffled plasma membranes, and
        fine granular cytoplasmic autofluorescence matching 60x epifluorescence.
        Returns ``(cyto_mask_01, cyto_textured_01)`` at shape ``(h, w)``.
        """
        cache = getattr(self, "_fish_cyto_cache", None)
        if cache is not None and cache.get("shape") == (h, w):
            return cache["mask"], cache["tex"]

        renderable = getattr(self, "_renderable", None)
        alive = getattr(self, "alive", None)
        self._ensure_cell_looks()
        ws_int = max(1, int(round(s)))
        tiles = _get_texture_tiles(ws_int)
        tile_n = tiles["n"]

        cell_polys = [
            np.rint(poly * s).astype(np.int32)
            for i, poly in enumerate(self.render_polygons[: self.n_cells])
            if len(poly) >= 3
            and (renderable is None or renderable[i])
            and (alive is None or alive[i])
        ]
        if not cell_polys:
            z = np.zeros((h, w), dtype=np.float32)
            return z, z

        cm = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(cm, cell_polys, 255, lineType=cv2.LINE_AA)

        # Carve delicate organic intercellular clefts (narrow touching borders +
        # dark extracellular pockets at cell corners, matching 60x adherent cells)
        seam_u8 = np.zeros((h, w), dtype=np.uint8)
        seam_t = max(1, int(round(1.35 * s)))
        cv2.polylines(seam_u8, cell_polys, True, 255, thickness=seam_t, lineType=cv2.LINE_AA)
        b = max(2, int(round(1.5 * s)))
        seam_u8[:b, :] = 0
        seam_u8[-b:, :] = 0
        seam_u8[:, :b] = 0
        seam_u8[:, -b:] = 0

        inner_u8 = cm.copy()
        inner_u8[seam_u8 > 0] = 0
        dt_pad = max(12, int(round(16.0 * s)))
        inner_pad = cv2.copyMakeBorder(inner_u8, dt_pad, dt_pad, dt_pad, dt_pad, cv2.BORDER_REPLICATE)
        dist_wall = cv2.distanceTransform(inner_pad, cv2.DIST_L2, 5)[dt_pad:dt_pad + h, dt_pad:dt_pad + w]

        cyto_med = _tile_full(tiles["cyto_med"], tile_n, h, w, ox=self.seed * 19, oy=self.seed * 23)
        cyto_fine = _tile_full(tiles["cyto_fine"], tile_n, h, w, ox=self.seed * 11, oy=self.seed * 37)

        # Gentle feathered retraction along cell margins with dark corner pockets
        edge_shift = (0.85 * s) * np.clip(cyto_med, -1.2, 1.2)
        retract_dist = dist_wall + edge_shift - (0.65 * s)
        cyto_mask = np.clip(retract_dist / max(2.2 * s, 1.4), 0.0, 1.0)
        cyto_mask = cyto_mask * cyto_mask * (3.0 - 2.0 * cyto_mask)
        cyto_mask *= (cm.astype(np.float32) * np.float32(1.0 / 255.0))

        # Delicate bright wispy actin cortex rim + fine silky frosted-glass cytoplasmic grain
        cyto_mask_s = _fast_blur(cyto_mask, 0.40 * s)
        edge_rim = np.maximum(
            cyto_mask_s - _fast_blur(cyto_mask_s, 1.45 * s),
            0.0,
        ) * 2.4
        tex = cyto_mask_s * np.clip(
            0.84 + 0.11 * cyto_med + 0.22 * cyto_fine + 0.42 * edge_rim,
            0.48, 1.48,
        )
        tex = np.clip(tex, 0.0, 1.5).astype(np.float32)
        self._fish_cyto_cache = {"shape": (h, w), "mask": cyto_mask_s, "tex": tex}
        return cyto_mask_s, tex

    def _get_adherent_cyto_world_mask(self) -> np.ndarray:
        """World-scale adherent cytoplasmic silhouette for placing cytoplasmic mRNA."""
        mask, _ = self._build_adherent_cyto_field(self.height, self.width, 1.0)
        return mask

    def _render_nuc_full(self) -> np.ndarray:
        """Crisp 60x high-NA DAPI nuclear renderer with sharp chromatin, dark nucleoli,
        and faint textured cytoplasmic cell silhouettes.
        """
        ws = self._voronoi_work_scale()
        self._voronoi_last_ws = ws
        s = float(ws)
        h, w = self.height * ws, self.width * ws
        renderable = getattr(self, "_renderable", None)
        alive = getattr(self, "alive", None)
        self._ensure_cell_looks()
        tiles = _get_texture_tiles(ws)
        tile_n = tiles["n"]

        # Pitch-dark extracellular floor + realistic textured cytoplasmic silhouette
        img = np.full((h, w), 1.5, dtype=np.float32)
        _, cyto_tex = self._build_adherent_cyto_field(h, w, s)
        img += cyto_tex * np.float32(22.0)

        pos_mask = self.has_nucleus_marker.copy()
        if alive is not None:
            pos_mask &= alive[: self.n_cells]
        nuc_idxs, nuc_centers_i, nuc_radii_i, nuc_polys_i = self._build_nucleus_geometry(
            renderable=renderable, positive_mask=pos_mask,
        )
        if len(nuc_idxs) > 0:
            ratio = s / float(self.internal_scale)
            if ratio != 1.0:
                nuc_centers = nuc_centers_i * np.float32(ratio)
                nuc_radii = nuc_radii_i * np.float32(ratio)
                nuc_polys_f = nuc_polys_i * np.float32(ratio)
            else:
                nuc_centers = nuc_centers_i
                nuc_radii = nuc_radii_i
                nuc_polys_f = nuc_polys_i

            vals = np.clip(self.nucleus_intensity[nuc_idxs], 0.0, 1.25).astype(np.float32)
            vmax = max(1.0, float(vals.max()))
            v_norm = vals / np.float32(vmax)

            nuc_polys_int = [np.rint(p).astype(np.int32) for p in nuc_polys_f]
            mid_polys_int = [
                np.rint(c[None, :] + np.float32(0.84) * (p - c[None, :])).astype(np.int32)
                for p, c in zip(nuc_polys_f, nuc_centers)
            ]
            inner_polys_int = [
                np.rint(c[None, :] + np.float32(0.56) * (p - c[None, :])).astype(np.int32)
                for p, c in zip(nuc_polys_f, nuc_centers)
            ]

            dome_u8 = np.zeros((h, w), dtype=np.uint8)
            _paint_quantized(dome_u8, nuc_polys_int, 0.72 * v_norm, bins=32)
            _paint_quantized(dome_u8, mid_polys_int, 0.90 * v_norm, bins=32)
            _paint_quantized(dome_u8, inner_polys_int, v_norm, bins=32)
            # High-NA sharp nuclear edge (much crisper than generic 20x widefield)
            dome = _fast_blur(dome_u8.astype(np.float32) * np.float32(vmax / 255.0), 0.28 * s)

            # Crisp nuclear-lamina heterochromatin rim
            rim_u8 = np.zeros((h, w), dtype=np.uint8)
            rim_t = max(1, int(round(0.45 * s)))
            q_rim = np.clip(np.rint(v_norm * 16), 0, 16).astype(np.int32)
            for k in np.unique(q_rim):
                if k <= 0:
                    continue
                grp = [nuc_polys_int[j] for j in np.flatnonzero(q_rim == k)]
                cv2.polylines(rim_u8, grp, True, int(round(k * 255.0 / 16.0)),
                              thickness=rim_t, lineType=cv2.LINE_AA)
            rim = _fast_blur(rim_u8.astype(np.float32) * np.float32(vmax / 255.0), 0.30 * s)

            sig = np.float32(178.0) * dome + np.float32(28.0) * rim

            if self.textured_nuclei:
                chrom_tex = self._sample_cell_texture(
                    tiles["chromatin"], tile_n, nuc_idxs, nuc_polys_int, nuc_centers,
                    target_shape=(h, w),
                )
                fine_tex = self._sample_cell_texture(
                    tiles["cyto_fine"], tile_n, nuc_idxs, nuc_polys_int, nuc_centers,
                    target_shape=(h, w),
                )
                # Ultra-crisp dark circular nucleoli cutouts + bright perinucleolar rim
                nucleoli = self._render_nucleoli_field(
                    nuc_idxs, nuc_centers, nuc_radii, target_shape=(h, w), scale=s,
                )
                # Sharpen nucleoli contrast for high-NA 60x look
                nucleoli = np.clip((nucleoli - 0.12) / 0.72, 0.0, 1.0)
                perinuc_het = np.maximum(_fast_blur(nucleoli, 0.55 * s) - nucleoli, np.float32(0.0))
                chromo = self._render_chromocenters_field(
                    nuc_idxs, nuc_centers, nuc_radii, target_shape=(h, w), scale=s,
                )

                # Fine high-NA mottled chromatin (rich sapphire variation without chunky black holes)
                chrom_mod = np.clip(
                    np.float32(0.98) + np.float32(0.22) * chrom_tex + np.float32(0.24) * fine_tex
                    + np.float32(0.16) * np.maximum(chrom_tex - np.float32(0.45), np.float32(0.0)),
                    np.float32(0.58), np.float32(1.48),
                )
                sig *= chrom_mod
                nuc_gate = np.clip(dome * np.float32(1.5), np.float32(0.0), np.float32(1.0))
                sig += (np.float32(62.0) * chromo + np.float32(48.0) * perinuc_het) * nuc_gate * (np.float32(1.0) - np.float32(0.84) * nucleoli)
                # Crisp dark sapphire-indigo circular nucleoli cutouts (never dropping below nuclear floor)
                void_depth = np.clip(np.float32(0.66) + np.float32(0.06) * chrom_tex, np.float32(0.58), np.float32(0.74))
                sig *= (np.float32(1.0) - void_depth * nucleoli)

            # Minimal tight high-NA optical glow (preserves crisp chromatin)
            sig += np.float32(0.06) * _fast_blur(sig, 1.8 * s)
            # Additive-max blend avoids any dark boundary seam between cytoplasm & nucleus
            img = np.maximum(img, sig) + np.float32(0.12) * np.minimum(img, sig)

        img_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
        if img_u8.shape[:2] != (self._ih, self._iw):
            img_u8 = cv2.resize(img_u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)

    # ── Subtle Cy3/FITC cytoplasmic autofluorescence silhouette ──────────

    def _build_fish_bg_full(self) -> np.ndarray:
        """Pre-bake subtle textured adherent cytoplasmic autofluorescence at internal res.

        Combines with DAPI in 3-channel RGB merges to render the authentic faint
        textured dark-grey cytoplasmic cell silhouettes and pitch-black
        extracellular gaps characteristic of 60x epifluorescence FISH.
        """
        s = float(self.internal_scale)
        h, w = self._ih, self._iw
        renderable = getattr(self, "_renderable", None)
        alive = getattr(self, "alive", None)

        self._ensure_cell_looks()

        bg = np.zeros((h, w), dtype=np.float32)

        # 1. Faint textured adherent cytoplasmic cell silhouette (~10-16 ADU inside
        #    retracted cell bodies, 0 in extracellular black gaps)
        _, cyto_tex = self._build_adherent_cyto_field(h, w, s)
        bg += cyto_tex * np.float32(13.0)

        # 2. Attenuate cytoplasmic autofluorescence gently inside DAPI nuclear footprint
        #    so royal-blue DAPI nuclei stay pure and clean (no muddy grey wash)
        pos_mask = self.has_nucleus_marker.copy()
        if alive is not None:
            pos_mask &= alive[: self.n_cells]
        nuc_idxs, nuc_centers, nuc_radii, nuc_polys_f = self._build_nucleus_geometry(
            renderable=renderable, positive_mask=pos_mask,
        )
        if len(nuc_idxs) > 0:
            nuc_polys_i = [np.rint(p).astype(np.int32) for p in nuc_polys_f]
            nuc_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(nuc_u8, nuc_polys_i, 255, lineType=cv2.LINE_AA)
            nuc_soft = _fast_blur(nuc_u8.astype(np.float32) * (1.0 / 255.0), 0.55 * s)
            bg *= (np.float32(1.0) - np.float32(0.86) * nuc_soft)

        return np.clip(bg, 0.0, 32.0)

    # ── Fast Airy/Gaussian 3D-PSF spot rendering ─────────────────────────

    def _splat_fish_spots(
        self,
        buf: np.ndarray,
        x0_world: float,
        y0_world: float,
        px_per_world: float,
        half_px_bias: float,
        focal_plane: float,
        dof: float,
        blur_scale: float,
        spots_list: list | None = None,
    ) -> None:
        """Splat all visible FISH spots onto float32 `buf` with exact 3D Z-defocus.

        Each spot uses a physically motivated 2-component Airy/Gaussian PSF:
        - Crisp diffraction core (88% weight)
        - Delicate widefield Airy wing (12% weight, 2.3x radius)
        Axial defocus `dz = |focal_plane - (tissue_z + spot.z)|` smoothly
        broadens the PSF and reduces peak amplitude (energy conservation).
        """
        h, w = buf.shape
        fwhm_w = float(getattr(self, "_fish_fwhm_world_px", 0.42))
        sigma_world = fwhm_w / 2.355
        # Ultra-crisp high-NA diffraction-limited pinpoint width (~0.55..0.95 px)
        sigma0 = float(np.clip(np.hypot(sigma_world * px_per_world, 0.36), 0.48, 0.98))

        # Smooth Rayleigh axial range (~half DOF, capped so 3D intra-nuclear Z shows cleanly)
        z_rayleigh = max(0.45, min(1.35, dof * 0.42))
        defocus_gain = max(0.65, blur_scale)

        far_buf: np.ndarray | None = None
        far_sigmas: list[float] = []
        ds = 4  # 1/4-res fast path for heavily defocused frames (sigma > 10 px)

        tissue_z = float(self.tissue_z)
        x_lo_w = x0_world - 20.0 / max(px_per_world, 0.25)
        x_hi_w = x0_world + (w + 20.0) / max(px_per_world, 0.25)
        y_lo_w = y0_world - 20.0 / max(px_per_world, 0.25)
        y_hi_w = y0_world + (h + 20.0) / max(px_per_world, 0.25)

        source_spots = spots_list if spots_list is not None else getattr(self, "_fish_spots", [])
        for cell_spots in source_spots:
            for spot in cell_spots:
                wx = float(spot["x"])
                wy = float(spot["y"])
                if wx < x_lo_w or wx > x_hi_w or wy < y_lo_w or wy > y_hi_w:
                    continue

                vx = (wx - x0_world) * px_per_world + half_px_bias
                vy = (wy - y0_world) * px_per_world + half_px_bias

                dz = abs(focal_plane - (tissue_z + float(spot.get("z", 0.0))))
                # Smooth axial PSF broadening: negligible near dz=0, smooth ramp for
                # intra-nuclear 3D Z (~0.6-1.3 um), strong linear defocus for large dz.
                if dz < 0.15:
                    defocus_px = 0.0
                else:
                    # Smooth transition through Rayleigh range
                    axial_fac = dz * (0.28 + 0.72 * dz / (dz + z_rayleigh))
                    defocus_px = min(28.0, axial_fac * defocus_gain)

                sigma_eff = float(np.hypot(sigma0, defocus_px))
                # Energy-conserving axial peak attenuation (mild for tiny Z, strong for large Z)
                spread_ratio = sigma_eff / sigma0
                amp_atten = 1.0 / (1.0 + 0.52 * (spread_ratio * spread_ratio - 1.0))
                amp = float(spot["intensity"]) * amp_atten

                if amp < 1.5:
                    continue

                if sigma_eff > 10.0:
                    # Fast pyramid path for heavily defocused spots
                    if far_buf is None:
                        far_buf = np.zeros((h // ds, w // ds), dtype=np.float32)
                    fx = int(round(vx / ds))
                    fy = int(round(vy / ds))
                    if 0 <= fx < w // ds and 0 <= fy < h // ds:
                        # Preserve integrated flux when splatting onto downsampled grid
                        far_buf[fy, fx] += amp * (2.0 * np.pi * sigma_eff * sigma_eff) / (ds * ds)
                        far_sigmas.append(sigma_eff)
                    continue

                # Direct exact sub-pixel high-NA 2-component Airy/Gaussian splat
                sigma_wing = sigma_eff * 1.72
                r_px = max(2, int(np.ceil(sigma_wing * 2.2)))
                xi_i = int(round(vx))
                yi_i = int(round(vy))
                x_lo = max(0, xi_i - r_px)
                x_hi = min(w, xi_i + r_px + 1)
                y_lo = max(0, yi_i - r_px)
                y_hi = min(h, yi_i + r_px + 1)
                if x_lo >= x_hi or y_lo >= y_hi:
                    continue

                dx2 = (np.arange(x_lo, x_hi, dtype=np.float32) - vx) ** 2
                dy2 = (np.arange(y_lo, y_hi, dtype=np.float32) - vy) ** 2

                inv_c = -0.5 / (sigma_eff * sigma_eff)
                inv_w = -0.5 / (sigma_wing * sigma_wing)
                # Separable outer product is ~4x faster than 2D meshgrid exp
                core = np.outer(np.exp(dy2 * inv_c), np.exp(dx2 * inv_c))
                wing = np.outer(np.exp(dy2 * inv_w), np.exp(dx2 * inv_w))
                buf[y_lo:y_hi, x_lo:x_hi] += amp * (0.91 * core + 0.09 * wing)

        if far_buf is not None and far_sigmas:
            mean_s = float(np.mean(far_sigmas))
            s_small = max(0.8, mean_s / ds)
            blurred_small = cv2.GaussianBlur(far_buf, (0, 0), s_small)
            # Normalize Gaussian kernel integral back to peak amplitude
            blurred_full = cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)
            buf += blurred_full

    def _render_fish_full(self) -> np.ndarray:
        """Render full-tissue SpectrumOrange FISH image at internal resolution (for _extra_channels)."""
        s = float(self.internal_scale)
        if self._fish_bg_full is None or self._fish_bg_full.shape != (self._ih, self._iw):
            self._fish_bg_full = self._build_fish_bg_full()

        buf = self._fish_bg_full.copy()
        self._splat_fish_spots(
            buf=buf,
            x0_world=0.0,
            y0_world=0.0,
            px_per_world=s,
            half_px_bias=0.0,
            focal_plane=float(self.tissue_z),
            dof=float(self._dof),
            blur_scale=float(self._blur_scale_table.get(self.current_objectiv, 0.5)),
            spots_list=getattr(self, "_fish_spots", []) + getattr(self, "_fish_mrna_red", []),
        )
        img_g = np.clip(buf, 0.0, 255.0).astype(np.uint8)
        return cv2.merge([img_g, img_g, img_g])

    def _render_fish_green_full(self) -> np.ndarray:
        """Render full-tissue SpectrumGreen (CEP17/FITC + mRNA) FISH image at internal resolution."""
        s = float(self.internal_scale)
        if self._fish_bg_full is None or self._fish_bg_full.shape != (self._ih, self._iw):
            self._fish_bg_full = self._build_fish_bg_full()

        buf = self._fish_bg_full * 0.92
        self._splat_fish_spots(
            buf=buf,
            x0_world=0.0,
            y0_world=0.0,
            px_per_world=s,
            half_px_bias=0.0,
            focal_plane=float(self.tissue_z),
            dof=float(self._dof),
            blur_scale=float(self._blur_scale_table.get(self.current_objectiv, 0.5)),
            spots_list=getattr(self, "_fish_green_spots", []) + getattr(self, "_fish_mrna_green", []),
        )
        img_g = np.clip(buf, 0.0, 255.0).astype(np.uint8)
        return cv2.merge([img_g, img_g, img_g])

    # ── Viewport-native FISH cropping & 3D Z-focus ───────────────────────

    def _crop_fov(self, full):
        """Crop FOV for standard modes; render pixel-locked 3D-Z FISH at viewport res."""
        fish_id = getattr(self, "_fish_mode_id", None)
        green_id = getattr(self, "_fish_green_mode_id", None)
        if self.mode not in (fish_id, green_id) or self.mode is None:
            return super()._crop_fov(full)
        is_green = (self.mode == green_id)

        # Apply the exact same stage drift + crop window math as SimBase._crop_fov
        if self.stage_drift_rate > 0 or self.stage_drift_noise > 0:
            self._apply_stage_drift()

        s = self.internal_scale
        ih, iw = self._ih, self._iw
        out_w, out_h = self.viewport_width, self.viewport_height
        obj = self.current_objectiv

        fov_world = self._FOV_MAP.get(obj, min(512, self.width))
        fov_int = fov_world * s

        cx_world = int(self.camera_offset[0] + self._drift_accumulator[0]) + out_w // 2
        cy_world = int(self.camera_offset[1] + self._drift_accumulator[1]) + out_h // 2
        cx_int = int(cx_world * s)
        cy_int = int(cy_world * s)

        half = fov_int // 2
        x0 = max(0, min(cx_int - half, iw - fov_int))
        y0 = max(0, min(cy_int - half, ih - fov_int))

        # 1. Crop & resize subtle Cy3 autofluorescence background identically to DAPI
        if self._fish_bg_full is None or self._fish_bg_full.shape != (ih, iw):
            self._fish_bg_full = self._build_fish_bg_full()

        bg_crop = self._fish_bg_full[y0 : y0 + fov_int, x0 : x0 + fov_int]
        if bg_crop.shape[0] < fov_int or bg_crop.shape[1] < fov_int:
            padded = np.zeros((fov_int, fov_int), dtype=np.float32)
            padded[: bg_crop.shape[0], : bg_crop.shape[1]] = bg_crop
            bg_crop = padded

        if bg_crop.shape[0] > out_h:
            vp = cv2.resize(bg_crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        elif bg_crop.shape[0] < out_h:
            vp = cv2.resize(bg_crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        else:
            vp = bg_crop.copy()

        # Apply tissue-plane defocus to the faint background layer
        dz_bg = abs(float(self.focal_plane) - float(self.tissue_z))
        half_dof = self._dof / 2.0
        blur_scale = float(self._blur_scale_table.get(obj, 0.5))
        if dz_bg > half_dof:
            defocus_um = dz_bg - half_dof
            bg_sigma = min(30.0, defocus_um * blur_scale)
            if bg_sigma >= 0.4:
                vp = _fast_blur(vp, bg_sigma)
            bg_op = max(0.25, 1.0 / (1.0 + 0.3 * (defocus_um / max(0.5, self._dof))))
            vp *= bg_op

        # 2. Splat FISH spots directly in viewport coords — exact match to cv2.resize centers:
        #    vx = (wx * s - x0 + 0.5) * (out_w / fov_int) - 0.5
        #       = (wx - x0/s) * (out_w / fov_world) + (0.5 * out_w / fov_int - 0.5)
        px_per_world = float(out_w) / float(fov_world)
        half_px_bias = 0.5 * (float(out_w) / float(fov_int)) - 0.5

        if is_green:
            vp *= 0.94

        spots_combined = (
            getattr(self, "_fish_green_spots", []) + getattr(self, "_fish_mrna_green", [])
            if is_green
            else getattr(self, "_fish_spots", []) + getattr(self, "_fish_mrna_red", [])
        )
        self._splat_fish_spots(
            buf=vp,
            x0_world=float(x0) / float(s),
            y0_world=float(y0) / float(s),
            px_per_world=px_per_world,
            half_px_bias=half_px_bias,
            focal_plane=float(self.focal_plane),
            dof=float(self._dof),
            blur_scale=blur_scale,
            spots_list=spots_combined,
        )

        # Crisp high-NA highlight compression preserves pinpoint diffraction peaks
        over = np.maximum(vp - 218.0, 0.0)
        vp = np.minimum(vp, 218.0) + 37.0 * np.tanh(over / 65.0)

        vp_u8 = np.clip(vp, 0.0, 255.0).astype(np.uint8)
        return cv2.merge([vp_u8, vp_u8, vp_u8])

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Skip uniform 2D defocus on FISH modes (3D per-spot Z defocus applied in _crop_fov)."""
        fish_id = getattr(self, "_fish_mode_id", None)
        green_id = getattr(self, "_fish_green_mode_id", None)
        if self.mode in (fish_id, green_id) and self.mode is not None:
            return img
        return super()._apply_defocus(img)
