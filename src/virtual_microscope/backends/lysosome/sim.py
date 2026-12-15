"""Lysosome imaging — photorealistic live-cell LysoTracker simulation."""

from __future__ import annotations

import numpy as np
import cv2
from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim
from virtual_microscope.sims.voronoi.voronoi import _fast_blur, _get_texture_tiles, _tile_full


def _splat_bilinear(
    buf: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
) -> None:
    """Vectorized subpixel bilinear splatting onto a 2D float32 canvas."""
    if len(x) == 0:
        return
    h, w = buf.shape
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    valid = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
    if not np.any(valid):
        return
    x0 = x0[valid]
    y0 = y0[valid]
    fx = (x[valid] - x0).astype(np.float32)
    fy = (y[valid] - y0).astype(np.float32)
    wt = weights[valid].astype(np.float32)
    omx = 1.0 - fx
    omy = 1.0 - fy
    np.add.at(buf, (y0, x0), wt * omx * omy)
    np.add.at(buf, (y0, x0 + 1), wt * fx * omy)
    np.add.at(buf, (y0 + 1, x0), wt * omx * fy)
    np.add.at(buf, (y0 + 1, x0 + 1), wt * fx * fy)


class LysosomeSim(DynamicVoronoiSim):
    """DynamicVoronoiSim with photorealistic LysoTracker-stained lysosomes.

    Features:
      - Exact containment inside warped organic ``render_polygons[i]`` and
        strict exclusion from each cell's exact elliptical/wobbled nucleus
        (``_nuc_center(i)`` / ``_build_nucleus_geometry()``).
      - Biological spatial organization: dense juxtanuclear/MTOC crescent
        aligned with ``_cell_golgi_angle[i]``, perinuclear halo, and scattered
        peripheral endolysosomes, plus a dim sub-resolution acidic endosomal
        micro-vesicle cloud.
      - Heterogeneous puncta morphology (crisp diffraction-limited spots to
        mature/vacuolated endolysosomes), wide lognormal pH-dependent
        intensity spread, two-scale widefield PSF + out-of-focus haze, smooth
        organic cytoplasmic autofluorescence (zero Voronoi tile edges), and
        sCMOS shot + read + fixed-pattern noise.
      - Smooth ``sqrt(dt)`` Brownian + gentle Ornstein-Uhlenbeck trafficking
        dynamics coupled to Temperature and Perfusion/Fluidics (chloroquine
        osmotic vacuolation/swelling; bafilomycin V-ATPase alkalinization).
      - True lazy per-channel rendering for high-FPS live imaging.
    """

    def _apply_exposure(self, viewport, exposure, intensity):
        """Linear exposure/intensity scaling: ``(exposure / 50) * intensity``.

        At default ``exposure=50, intensity=1`` scale is 1.0; ``intensity=0``
        yields a completely dark (zero) frame.
        """
        scale = (float(exposure) / 50.0) * float(intensity)
        if scale <= 0.0:
            return np.zeros_like(viewport)
        return (viewport.astype(np.float32) * scale).clip(0.0, 255.0).astype(np.uint8)

    # ── Lazy per-channel caching & cell-motion coupling ───────────────────

    def _invalidate_lyso_cache(self, bg_dirty: bool = True) -> None:
        self._lyso_dirty = True
        if bg_dirty:
            self._lyso_bg_dirty = True

    def _invalidate_render_cache(self) -> None:
        super()._invalidate_render_cache()
        self._invalidate_lyso_cache(bg_dirty=True)

    def _recompute_tissue(self):
        """Recompute Voronoi geometry, advect lysosomes with parent cells,
        enforce exact organic polygon/nucleus containment, and mark caches dirty.
        """
        has_lyso = hasattr(self, "_lyso_cells") and len(self._lyso_cells) > 0
        old_centroids = None
        if has_lyso:
            n_prev = min(len(self._lyso_cells), len(self.cell_centroids))
            old_centroids = self.cell_centroids[:n_prev].copy()

        super()._recompute_tissue()

        if has_lyso:
            self._ensure_cell_looks()
            self._sync_lyso_cell_count()
            self._rebuild_poly_cache()
            if old_centroids is not None:
                n_adv = min(len(old_centroids), len(self.cell_centroids), len(self._lyso_cells))
                deltas = self.cell_centroids[:n_adv] - old_centroids[:n_adv]
                for i in range(n_adv):
                    dx = float(deltas[i, 0])
                    dy = float(deltas[i, 1])
                    if abs(dx) > 1e-7 or abs(dy) > 1e-7:
                        for lyso in self._lyso_cells[i]:
                            lyso["x"] += dx
                            lyso["y"] += dy
                if getattr(self, "_micro_cell", None) is not None and len(self._micro_cell) > 0:
                    valid_m = self._micro_cell < n_adv
                    if np.any(valid_m):
                        ci = self._micro_cell[valid_m]
                        self._micro_x[valid_m] += deltas[ci, 0].astype(np.float32)
                        self._micro_y[valid_m] += deltas[ci, 1].astype(np.float32)
            self._enforce_all_containment()
            self._invalidate_lyso_cache(bg_dirty=True)

    def _render_for_mode(self, mode):
        """True lazy per-channel rendering: only renders the requested mode."""
        bleed_on = getattr(self, "_spectral_bleed_enabled", False)
        if not self.live_pipeline and not self.crosstalk and not bleed_on:
            lyso_id = getattr(self, "_lyso_mode_id", None)
            if mode == 0:
                if self._bf_full is None:
                    self._bf_full = self._render_bf_full()
                return self._bf_full
            if mode == 1:
                if self._nuc_z_layers is not None:
                    return self._composite_z_nuc()
                if self._nuc_full is None:
                    self._nuc_full = self._render_nuc_full()
                return self._nuc_full
            if mode == 2:
                if self._mem_full is None:
                    self._mem_full = self._render_mem_full()
                return self._mem_full
            if lyso_id is not None and mode == lyso_id:
                ch = self._extra_channels.get(lyso_id)
                if ch is not None:
                    if getattr(self, "_lyso_dirty", True) or ch["image"] is None:
                        ch["image"] = self._render_lysosomes_full()
                        self._lyso_dirty = False
                    return ch["image"]
            if mode in self._extra_channels:
                ch = self._extra_channels[mode]
                if ch["image"] is None and mode in self._render_hooks:
                    ch["image"] = self._render_hooks[mode]()
                return ch["image"]
        return super()._render_for_mode(mode)

    # ── Geometry & containment helpers ────────────────────────────────────

    def _rebuild_poly_cache(self) -> None:
        """Cache float32 warped ``render_polygons`` and AABBs in world coords."""
        n = self.n_cells
        polys_f32 = []
        bboxes = np.zeros((n, 4), dtype=np.float32)
        src_polys = getattr(self, "render_polygons", self.cell_polygons)
        for i in range(n):
            poly = src_polys[i] if i < len(src_polys) else None
            if poly is None or len(poly) < 3:
                polys_f32.append(None)
                continue
            arr = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
            polys_f32.append(arr)
            p2 = arr[:, 0, :]
            bboxes[i, 0] = float(p2[:, 0].min())
            bboxes[i, 1] = float(p2[:, 1].min())
            bboxes[i, 2] = float(p2[:, 0].max())
            bboxes[i, 3] = float(p2[:, 1].max())
        self._lyso_polys_f32 = polys_f32
        self._lyso_poly_bboxes = bboxes

    def _nuc_exclusion_params(self, i: int) -> tuple[float, float, float, float, float, float, float]:
        """Exact nuclear ellipse parameters matching ``voronoi.py``."""
        ncx, ncy = self._nuc_center(i)
        nr = max(3.0, float(self.nucleus_radii[i]))
        asp = float(self._nuc_aspect[i])
        ori = float(self._nuc_orient[i])
        co = float(np.cos(ori))
        so = float(np.sin(ori))
        if len(self._cell_nuc_harmonics) > i:
            h = self._cell_nuc_harmonics[i]
            wobble_max = abs(float(h[0])) + abs(float(h[2]))
        else:
            wobble_max = 0.08
        nuc_pad = 1.07 + wobble_max
        return float(ncx), float(ncy), nr, asp, co, so, nuc_pad

    def _elliptical_nuc_dist(
        self,
        x: float,
        y: float,
        ncx: float,
        ncy: float,
        nr: float,
        asp: float,
        co: float,
        so: float,
    ) -> tuple[float, float, float]:
        """Return ``(ell_r, lx, ly)`` in nuclear local ellipse coordinates."""
        dx = x - ncx
        dy = y - ncy
        lx = dx * co + dy * so
        ly = -dx * so + dy * co
        ell_r = float(np.hypot(lx / (nr * asp), ly / nr))
        return ell_r, lx, ly

    def _is_in_cytoplasm(
        self,
        i: int,
        x: float,
        y: float,
        margin: float = 1.6,
        min_ell_mult: float = 1.0,
    ) -> bool:
        """True iff ``(x, y)`` is strictly inside cell ``i``'s warped polygon
        and strictly outside its organic nucleus."""
        if not (1.5 <= x <= self.width - 1.5 and 1.5 <= y <= self.height - 1.5):
            return False
        poly = self._lyso_polys_f32[i] if i < len(self._lyso_polys_f32) else None
        if poly is None:
            return False
        ncx, ncy, nr, asp, co, so, nuc_pad = self._nuc_exclusion_params(i)
        ell_r, _, _ = self._elliptical_nuc_dist(x, y, ncx, ncy, nr, asp, co, so)
        if ell_r < nuc_pad * min_ell_mult:
            return False
        return cv2.pointPolygonTest(poly, (float(x), float(y)), True) >= margin

    def _project_into_cytoplasm(self, i: int, x: float, y: float, margin: float = 1.6) -> tuple[float, float]:
        """Smoothly project a point back inside cell ``i``'s cytoplasm and outside its nucleus."""
        poly = self._lyso_polys_f32[i] if i < len(self._lyso_polys_f32) else None
        ncx, ncy, nr, asp, co, so, nuc_pad = self._nuc_exclusion_params(i)

        # 1. Push strictly outside nuclear ellipse if inside
        ell_r, lx, ly = self._elliptical_nuc_dist(x, y, ncx, ncy, nr, asp, co, so)
        if ell_r < nuc_pad:
            if ell_r < 1e-4:
                ang = float(self._cell_golgi_angle[i]) if len(self._cell_golgi_angle) > i else 0.0
                lx = nr * asp * (nuc_pad + 0.06) * np.cos(ang)
                ly = nr * (nuc_pad + 0.06) * np.sin(ang)
            else:
                sc = (nuc_pad + 0.05) / ell_r
                lx *= sc
                ly *= sc
            x = ncx + lx * co - ly * so
            y = ncy + lx * so + ly * co

        x = float(np.clip(x, 1.5, self.width - 1.5))
        y = float(np.clip(y, 1.5, self.height - 1.5))

        if poly is None:
            return x, y

        # 2. If outside warped cell polygon, pull gently toward nucleus rim along ray
        if cv2.pointPolygonTest(poly, (x, y), True) < margin:
            dx = x - ncx
            dy = y - ncy
            dist = float(np.hypot(dx, dy))
            if dist > 1e-3:
                for frac in (0.85, 0.70, 0.55, 0.42, 0.30):
                    tx = ncx + dx * frac
                    ty = ncy + dy * frac
                    er, _, _ = self._elliptical_nuc_dist(tx, ty, ncx, ncy, nr, asp, co, so)
                    if er >= nuc_pad and cv2.pointPolygonTest(poly, (tx, ty), True) >= margin:
                        return float(tx), float(ty)
            ga = float(self._cell_golgi_angle[i]) if len(self._cell_golgi_angle) > i else 0.0
            for d_ang in (0.0, 0.5, -0.5, 1.1, -1.1, 2.0, -2.0, np.pi):
                ang = ga + d_ang
                for r_m in (nuc_pad + 0.14, nuc_pad + 0.35, nuc_pad + 0.06):
                    lx = nr * asp * r_m * np.cos(ang)
                    ly = nr * r_m * np.sin(ang)
                    tx = float(np.clip(ncx + lx * co - ly * so, 1.5, self.width - 1.5))
                    ty = float(np.clip(ncy + lx * so + ly * co, 1.5, self.height - 1.5))
                    if cv2.pointPolygonTest(poly, (tx, ty), True) >= 0.8:
                        return tx, ty
        return x, y

    def _sample_cytoplasm_point(
        self,
        i: int,
        pool: str,
        rng: np.random.Generator,
        margin: float = 2.0,
    ) -> tuple[float, float] | None:
        """Sample a biologically distributed point inside cell ``i``'s cytoplasm."""
        poly = self._lyso_polys_f32[i] if i < len(self._lyso_polys_f32) else None
        if poly is None:
            return None
        ncx, ncy, nr, asp, co, so, nuc_pad = self._nuc_exclusion_params(i)
        ga = float(self._cell_golgi_angle[i]) if len(self._cell_golgi_angle) > i else 0.0
        x0, y0, x1, y1 = self._lyso_poly_bboxes[i]

        if pool == "mtoc":
            # Rich juxtanuclear crescent on the MTOC/Golgi side of the nucleus
            for attempt in range(48):
                spread = 0.78 if attempt < 30 else 1.35
                ang = ga + float(rng.normal(0.0, spread))
                ell_r = nuc_pad + float(np.clip(rng.exponential(0.38), 0.02, 1.25))
                local_ang = ang - float(self._nuc_orient[i])
                lx = nr * asp * ell_r * np.cos(local_ang)
                ly = nr * ell_r * np.sin(local_ang)
                x = ncx + lx * co - ly * so
                y = ncy + lx * so + ly * co
                if self._is_in_cytoplasm(i, x, y, margin=margin):
                    return float(x), float(y)

        if pool in ("peri", "mtoc"):
            # Perinuclear halo around full nuclear perimeter
            for _ in range(40):
                local_ang = float(rng.uniform(0.0, 2.0 * np.pi))
                ell_r = nuc_pad + float(rng.uniform(0.04, 1.05))
                lx = nr * asp * ell_r * np.cos(local_ang)
                ly = nr * ell_r * np.sin(local_ang)
                x = ncx + lx * co - ly * so
                y = ncy + lx * so + ly * co
                if self._is_in_cytoplasm(i, x, y, margin=margin):
                    return float(x), float(y)

        # Peripheral cytoplasmic scatter strictly inside warped render_polygon
        # Keep comfortable clearance from cell edges so vesicles look organically
        # distributed inside the cell dome rather than outlining a polygon.
        periph_margin = max(margin, 3.2)
        for attempt in range(80):
            m_use = periph_margin if attempt < 55 else margin
            x = float(rng.uniform(x0 + m_use, max(x0 + m_use + 0.1, x1 - m_use)))
            y = float(rng.uniform(y0 + m_use, max(y0 + m_use + 0.1, y1 - m_use)))
            if self._is_in_cytoplasm(i, x, y, margin=m_use):
                return x, y

        px, py = self._project_into_cytoplasm(
            i,
            ncx + nr * asp * 1.25 * np.cos(ga),
            ncy + nr * 1.25 * np.sin(ga),
            margin=1.0,
        )
        return px, py

    def _enforce_all_containment(self) -> None:
        """Keep all tracked lysosomes and micro-endosomes strictly inside
        their parent cells' warped polygons and outside their nuclei."""
        renderable = getattr(self, "_renderable", None)
        for i, cell_lysos in enumerate(self._lyso_cells):
            if not cell_lysos or i >= self.n_cells:
                continue
            if renderable is not None and not renderable[i]:
                continue
            for lyso in cell_lysos:
                if not self._is_in_cytoplasm(i, lyso["x"], lyso["y"], margin=1.4):
                    nx, ny = self._project_into_cytoplasm(i, lyso["x"], lyso["y"], margin=1.6)
                    lyso["x"] = nx
                    lyso["y"] = ny
                    lyso["vx"] = lyso.get("vx", 0.0) * -0.4
                    lyso["vy"] = lyso.get("vy", 0.0) * -0.4

        # Fast vectorized nuclear exclusion + boundary check for micro-endosomes
        if getattr(self, "_micro_cell", None) is None or len(self._micro_cell) == 0:
            return
        m_cell = self._micro_cell
        mx = self._micro_x
        my = self._micro_y
        for i in range(min(self.n_cells, len(self._lyso_polys_f32))):
            if renderable is not None and not renderable[i]:
                continue
            idx = np.flatnonzero(m_cell == i)
            if len(idx) == 0:
                continue
            poly = self._lyso_polys_f32[i]
            if poly is None:
                continue
            ncx, ncy, nr, asp, co, so, nuc_pad = self._nuc_exclusion_params(i)
            dx = mx[idx] - ncx
            dy = my[idx] - ncy
            lx = dx * co + dy * so
            ly = -dx * so + dy * co
            ell_r = np.hypot(lx / (nr * asp), ly / nr)
            in_nuc = ell_r < nuc_pad
            if np.any(in_nuc):
                bad = idx[in_nuc]
                sc = (nuc_pad + 0.05) / np.maximum(ell_r[in_nuc], 1e-3)
                nlx = lx[in_nuc] * sc
                nly = ly[in_nuc] * sc
                mx[bad] = np.clip(ncx + nlx * co - nly * so, 1.5, self.width - 1.5)
                my[bad] = np.clip(ncy + nlx * so + nly * co, 1.5, self.height - 1.5)
            x0, y0, x1, y1 = self._lyso_poly_bboxes[i]
            # Only run pointPolygonTest on particles near or outside the inner AABB
            near_edge = (
                (mx[idx] <= x0 + 6.0) | (mx[idx] >= x1 - 6.0)
                | (my[idx] <= y0 + 6.0) | (my[idx] >= y1 - 6.0)
            )
            for j in idx[near_edge]:
                px, py = float(mx[j]), float(my[j])
                if cv2.pointPolygonTest(poly, (px, py), True) < 1.4:
                    nx, ny = self._project_into_cytoplasm(i, px, py, margin=1.6)
                    mx[j] = nx
                    my[j] = ny

    # ── Lysosome population initialization ────────────────────────────────

    def _populate_cell_lysosomes(self, i: int, rng: np.random.Generator) -> list[dict]:
        """Generate biologically distributed lysosomes for cell ``i``."""
        renderable = getattr(self, "_renderable", None)
        if renderable is not None and not renderable[i]:
            return []

        n_min = self._lyso_n_min
        n_max = self._lyso_n_max
        r_min = self._lyso_radius_min
        r_max = self._lyso_radius_max
        int_mean = self._lyso_intensity_mean
        int_std = self._lyso_intensity_std

        n_lyso = int(rng.integers(n_min, n_max + 1)) if n_max >= n_min else 0
        if n_lyso <= 0:
            return []

        cell_load = float(self._lyso_cell_load[i])
        r_lo = max(0.70, r_min * 0.58)
        r_hi = min(4.2, max(r_lo + 0.9, r_max * 1.15))
        r_med = float(np.clip(0.5 * (r_min + r_max) * 0.68, r_lo + 0.1, r_hi - 0.3))
        size_mu = float(np.log(r_med))

        # Wide lognormal pH-dependent LysoTracker brightness spread
        cv = float(np.clip(int_std / max(int_mean, 40.0), 0.12, 0.45))
        int_sigma_ln = float(np.clip(cv * 2.0, 0.36, 0.58))
        int_med = max(85.0, int_mean * 0.88 * cell_load)
        int_mu_ln = float(np.log(int_med))

        lysosomes = []
        for _ in range(n_lyso):
            u = float(rng.random())
            if u < 0.48:
                pool = "mtoc"
            elif u < 0.70:
                pool = "peri"
            else:
                pool = "peripheral"

            pt = self._sample_cytoplasm_point(i, pool, rng, margin=2.0)
            if pt is None:
                continue
            lx, ly = pt

            rad = float(np.clip(rng.lognormal(size_mu, 0.38), r_lo, r_hi))
            if pool == "peripheral":
                rad = float(np.clip(rad * 0.88, r_lo, r_hi))

            pool_boost = 1.15 if pool == "mtoc" else (0.96 if pool == "peri" else 0.84)
            base_int = float(np.clip(
                rng.lognormal(int_mu_ln, int_sigma_ln) * pool_boost,
                55.0, 290.0,
            ))

            lysosomes.append({
                "x": lx,
                "y": ly,
                "r": rad,
                "base_r": rad,
                "intensity": min(base_int, 255.0),
                "base_intensity": base_int,
                "pool": pool,
                "vx": 0.0,
                "vy": 0.0,
                "cell_idx": i,
            })
        return lysosomes

    def _populate_micro_endosomes(self, cell_indices: list[int], rng: np.random.Generator) -> None:
        """Generate dim sub-resolution acidic endosomal micro-puncta cloud."""
        renderable = getattr(self, "_renderable", None)
        xs, ys, ints, cells, pools = [], [], [], [], []
        for i in cell_indices:
            if renderable is not None and not renderable[i]:
                continue
            cell_load = float(self._lyso_cell_load[i])
            n_micro = int(rng.integers(68, 98))
            for _ in range(n_micro):
                u = float(rng.random())
                if u < 0.54:
                    pool = 0  # mtoc cloud
                    pool_name = "mtoc"
                elif u < 0.74:
                    pool = 1  # perinuclear
                    pool_name = "peri"
                else:
                    pool = 2  # scattered cytoplasmic endosomes
                    pool_name = "peripheral"
                pt = self._sample_cytoplasm_point(i, pool_name, rng, margin=2.0)
                if pt is None:
                    continue
                # Dim sub-resolution acidic micro-vesicles (~12-74 ADU, below tracked puncta)
                m_int = float(np.clip(rng.lognormal(np.log(28.0 * cell_load), 0.52), 11.0, 74.0))
                if pool == 0:
                    m_int *= 1.24
                elif pool == 2:
                    m_int *= 0.72
                xs.append(pt[0])
                ys.append(pt[1])
                ints.append(m_int)
                cells.append(i)
                pools.append(pool)

        new_x = np.array(xs, dtype=np.float32)
        new_y = np.array(ys, dtype=np.float32)
        new_i = np.array(ints, dtype=np.float32)
        new_c = np.array(cells, dtype=np.int32)
        new_p = np.array(pools, dtype=np.uint8)

        if getattr(self, "_micro_x", None) is None or len(self._micro_x) == 0:
            self._micro_x = new_x
            self._micro_y = new_y
            self._micro_int = new_i
            self._micro_cell = new_c
            self._micro_pool = new_p
        elif len(new_x) > 0:
            self._micro_x = np.concatenate([self._micro_x, new_x])
            self._micro_y = np.concatenate([self._micro_y, new_y])
            self._micro_int = np.concatenate([self._micro_int, new_i])
            self._micro_cell = np.concatenate([self._micro_cell, new_c])
            self._micro_pool = np.concatenate([self._micro_pool, new_p])

    def _sync_lyso_cell_count(self) -> None:
        """Keep per-cell lysosome structures extended if cell division adds cells."""
        cur = len(self._lyso_cells)
        if cur >= self.n_cells:
            return
        rng = self._lyso_rng
        extra = self.n_cells - cur
        new_loads = np.clip(rng.normal(1.0, 0.22, extra), 0.65, 1.45).astype(np.float32)
        self._lyso_cell_load = np.concatenate([self._lyso_cell_load, new_loads])
        self._rebuild_poly_cache()
        new_ids = list(range(cur, self.n_cells))
        for idx in new_ids:
            self._lyso_cells.append(self._populate_cell_lysosomes(idx, rng))
        self._populate_micro_endosomes(new_ids, rng)

    def _on_cell_divide_lyso(self, _parent_idx: int) -> None:
        if hasattr(self, "_lyso_cells"):
            self._ensure_cell_looks()
            self._sync_lyso_cell_count()

    def enable_lysosomes(
        self,
        core=None,
        n_min: int = 5,
        n_max: int = 20,
        radius_min: float = 1.2,
        radius_max: float = 2.5,
        intensity_mean: float = 200.0,
        intensity_std: float = 30.0,
        diffusion_rate: float = 0.5,
    ):
        """Add photorealistic LysoTracker-stained lysosomal puncta to each cell.

        Optionally registers a ``'lysotracker-channel'`` hardware config on ``core``.

        Args:
            core: Optional UniMMCore — if given, registers ``'lysotracker-channel'``.
            n_min/n_max: Per-cell lysosome count range (uniform random).
            radius_min/max: Lysosome radius range in world px.
            intensity_mean/std: Brightness distribution scale (0–255).
            diffusion_rate: Brownian diffusion coefficient (world px / sqrt(s)).
                0 = static.

        Returns:
            mode_id for the lysotracker channel.
        """
        self._ensure_cell_looks()
        self._lyso_rng = np.random.default_rng(int(self.seed) ^ 0x51A7F3)
        self._lyso_noise_rng = np.random.default_rng(int(self.seed) ^ 0x9E3779B9)

        self._lyso_n_min = int(n_min)
        self._lyso_n_max = int(n_max)
        self._lyso_radius_min = float(radius_min)
        self._lyso_radius_max = float(radius_max)
        self._lyso_intensity_mean = float(intensity_mean)
        self._lyso_intensity_std = float(intensity_std)
        self._lyso_diffusion_rate = float(diffusion_rate)

        # Perfusion pharmacology state (first-order relaxation in [0, 1])
        self._chloroquine_level = 0.0
        self._bafilomycin_level = 0.0

        # Working render scale: 2x world (e.g. 1024x1024) preserves Nyquist PSF + subpixel smoothness
        self._lyso_render_scale = min(int(self.internal_scale), 2)
        self._lyso_rw = int(self.width * self._lyso_render_scale)
        self._lyso_rh = int(self.height * self._lyso_render_scale)

        # Deterministic static dark-frame sCMOS fixed-pattern noise (pixel + faint column bias)
        fpn_rng = np.random.default_rng(int(self.seed) ^ 0xA5A5F00D)
        col_bias = fpn_rng.normal(0.0, 0.28, (1, self._lyso_rw)).astype(np.float32)
        pix_bias = fpn_rng.normal(0.0, 0.55, (self._lyso_rh, self._lyso_rw)).astype(np.float32)
        self._lyso_fpn = pix_bias + col_bias

        # Pre-generated Gaussian noise pool for O(1) per-frame sCMOS shot+read noise (~0.4 ms/frame)
        self._lyso_noise_pad = 64
        self._lyso_noise_pool = self._lyso_noise_rng.standard_normal(
            (self._lyso_rh + self._lyso_noise_pad, self._lyso_rw + self._lyso_noise_pad),
            dtype=np.float32,
        )

        # Biological cell-to-cell lysosomal load variation
        self._lyso_cell_load = np.clip(
            self._lyso_rng.normal(1.0, 0.22, self.n_cells), 0.65, 1.45,
        ).astype(np.float32)

        self._rebuild_poly_cache()

        # Generate tracked lysosomes & dim sub-resolution endosomal cloud
        self._lyso_cells = [
            self._populate_cell_lysosomes(i, self._lyso_rng)
            for i in range(self.n_cells)
        ]
        self._micro_x = np.empty(0, dtype=np.float32)
        self._micro_y = np.empty(0, dtype=np.float32)
        self._micro_int = np.empty(0, dtype=np.float32)
        self._micro_cell = np.empty(0, dtype=np.int32)
        self._micro_pool = np.empty(0, dtype=np.uint8)
        self._populate_micro_endosomes(list(range(self.n_cells)), self._lyso_rng)

        self._lyso_bg_cache = None
        self._lyso_nuc_mask_cache = None
        self._lyso_bg_dirty = True
        self._lyso_dirty = True

        # Render initial LysoTracker channel
        lyso_img = self._render_lysosomes_full()
        self._lyso_dirty = False

        if getattr(self, "_lyso_mode_id", None) is None:
            mode_id = self.add_channel(
                "lysotracker", lyso_img,
                filter_label="mRFP1-Q667(549/570)", led_label="ORANGE",
            )
            self._lyso_mode_id = mode_id
        else:
            mode_id = self._lyso_mode_id
            self._extra_channels[mode_id]["image"] = lyso_img

        if core is not None:
            core.defineConfig("Channel", "lysotracker-channel",
                              "LED", "Label", "ORANGE")
            core.defineConfig("Channel", "lysotracker-channel",
                              "Filter Wheel", "Label", "mRFP1-Q667(549/570)")

        # Register hooks (avoid duplicates on repeated enable calls)
        if self._drift_lysosomes not in self._step_hooks:
            self._step_hooks.append(self._drift_lysosomes)
        if self._on_cell_divide_lyso not in self._divide_hooks:
            self._divide_hooks.append(self._on_cell_divide_lyso)
        self._render_hooks[self._lyso_mode_id] = self._render_lysosomes_full

        return mode_id

    # ── Organic cytoplasmic autofluorescence & nuclear void background ────

    def _build_lyso_background(self) -> tuple[np.ndarray, np.ndarray]:
        """Build smooth organic cytoplasmic autofluorescence + soft nuclear void mask.

        Computed at coarse resolution (0.5x world for heavily blurred smooth
        cytoplasmic domes; 1x world for organic nuclear voids) and upsampled
        smoothly to render resolution -> ~1.5 ms total with ZERO Voronoi edges.
        """
        rh, rw = self._lyso_rh, self._lyso_rw
        n = self.n_cells
        renderable = getattr(self, "_renderable", None)

        # Coarse canvas (0.5x world, e.g. 256x256) for silky low-frequency cytoplasmic glow
        cs = 0.5
        ch = max(32, int(round(self.height * cs)))
        cw = max(32, int(round(self.width * cs)))

        # 1. Soft domed cell bodies: shrink warped render_polygons gently toward each
        #    centroid & heavily blur so thin cell edges taper smoothly to dark without
        #    ANY sharp Voronoi tile seams or polygonal corners!
        dome = np.zeros((ch, cw), dtype=np.float32)
        src_polys = getattr(self, "render_polygons", self.cell_polygons)
        for i in range(n):
            if renderable is not None and not renderable[i]:
                continue
            poly = src_polys[i] if i < len(src_polys) else None
            if poly is None or len(poly) < 3:
                continue
            load = float(self._lyso_cell_load[i]) if i < len(self._lyso_cell_load) else 1.0
            c = self.cell_centroids[i]
            p = np.asarray(poly, dtype=np.float32)
            # Soft dome: pull interior junctions gently inward while keeping frame-edge vertices flush
            on_x = (p[:, 0] <= 2.0) | (p[:, 0] >= self.width - 3.0)
            on_y = (p[:, 1] <= 2.0) | (p[:, 1] >= self.height - 3.0)
            outer_p = c[None, :] + 0.85 * (p - c[None, :])
            outer_p[on_x, 0] = p[on_x, 0]
            outer_p[on_y, 1] = p[on_y, 1]
            outer_pts = np.rint(outer_p * cs).astype(np.int32)
            inner_pts = np.rint((c[None, :] + 0.56 * (p - c[None, :])) * cs).astype(np.int32)
            cv2.fillPoly(dome, [outer_pts], float(8.5 * load), lineType=cv2.LINE_AA)
            cv2.fillPoly(dome, [inner_pts], float(14.5 * load), lineType=cv2.LINE_AA)

        # 2. Exact organic nuclear geometry (1:1 match with voronoi.py DAPI!)
        nuc_idxs, nuc_centers_int, nuc_radii_int, nuc_polys_int = self._build_nucleus_geometry(
            renderable=renderable,
        )
        inv_s = 1.0 / float(self.internal_scale)

        # Polarized MTOC/Golgi autofluorescence cloud on coarse canvas
        mtoc_cloud = np.zeros((ch, cw), dtype=np.float32)
        for idx, (ncx_i, ncy_i), r_i in zip(nuc_idxs, nuc_centers_int, nuc_radii_int):
            ncx = float(ncx_i) * inv_s * cs
            ncy = float(ncy_i) * inv_s * cs
            nr = float(r_i) * inv_s * cs
            load = float(self._lyso_cell_load[idx]) if idx < len(self._lyso_cell_load) else 1.0
            ga = float(self._cell_golgi_angle[idx]) if idx < len(self._cell_golgi_angle) else 0.0
            gx = ncx + np.cos(ga) * nr * 1.25
            gy = ncy + np.sin(ga) * nr * 1.25
            cv2.circle(
                mtoc_cloud,
                (int(round(gx)), int(round(gy))),
                max(2, int(round(nr * 1.45))),
                float(13.5 * load),
                -1,
                lineType=cv2.LINE_AA,
            )

        # Heavy Gaussian blur on coarse canvas erases all polygon geometry -> organic clouds
        dome_smooth = cv2.GaussianBlur(dome, (0, 0), sigmaX=7.2 * cs)
        mtoc_smooth = cv2.GaussianBlur(mtoc_cloud, (0, 0), sigmaX=5.5 * cs)
        cyto_coarse = dome_smooth + mtoc_smooth

        # Subtle organic mottled organelle haze from periodic Fourier tile at 1x/coarse scale
        tiles = _get_texture_tiles(1)
        tile_n = tiles["n"]
        tex_w = _tile_full(tiles["cyto_med"], tile_n, self.height, self.width, ox=self.seed * 11, oy=self.seed * 17)
        tex_f = _tile_full(tiles["cyto_fine"], tile_n, self.height, self.width, ox=self.seed * 29, oy=self.seed * 5)
        cyto_1x = cv2.resize(cyto_coarse, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        cyto_1x *= np.clip(1.0 + 0.28 * tex_w + 0.14 * tex_f, 0.55, 1.50)

        # 3. Soft organic nuclear exclusion mask at 1x world resolution (512x512)
        nuc_u8 = np.zeros((self.height, self.width), dtype=np.uint8)
        if len(nuc_idxs) > 0:
            nuc_polys_1x = [np.rint(p * inv_s).astype(np.int32) for p in nuc_polys_int]
            cv2.fillPoly(nuc_u8, nuc_polys_1x, 255, lineType=cv2.LINE_AA)
        nuc_soft_1x = cv2.GaussianBlur(nuc_u8.astype(np.float32) * (1.0 / 255.0), (0, 0), sigmaX=1.35)
        np.clip(nuc_soft_1x, 0.0, 1.0, out=nuc_soft_1x)

        # Soft dark nuclear void matching exact DAPI ovals
        cyto_1x *= (1.0 - 0.88 * nuc_soft_1x)

        if rw != self.width or rh != self.height:
            cyto_bg = cv2.resize(cyto_1x, (rw, rh), interpolation=cv2.INTER_LINEAR)
            nuc_soft = cv2.resize(nuc_soft_1x, (rw, rh), interpolation=cv2.INTER_LINEAR)
        else:
            cyto_bg = cyto_1x
            nuc_soft = nuc_soft_1x

        self._lyso_bg_cache = cyto_bg.astype(np.float32)
        self._lyso_nuc_mask_cache = nuc_soft.astype(np.float32)
        self._lyso_bg_dirty = False
        return self._lyso_bg_cache, self._lyso_nuc_mask_cache

    # ── Fast photorealistic LysoTracker epifluorescence renderer ──────────

    def _render_lysosomes_full(self) -> np.ndarray:
        """Render LysoTracker epifluorescence channel at internal resolution.

        Pipeline (vectorized numpy/cv2, subpixel splatting, pyramid blur):
          1. Subpixel bilinear splatting of dim sub-resolution endosomal cloud
             + small diffraction-limited lysosomes (Tier 0) and medium mature
             lysosomes (Tier 1), plus smooth subpixel radial/vacuolar patches
             for large / chloroquine-swollen endolysosomes (Tier 2).
          2. Optical PSF convolution (respecting active Modality/STED/DM).
          3. Shared-pyramid two-scale widefield out-of-focus bloom.
          4. Smooth organic cytoplasmic autofluorescence + soft nuclear void.
          5. Fast O(1) sCMOS shot noise + read noise + static dark-frame FPN.
        """
        if not hasattr(self, "_lyso_cells"):
            return np.zeros((self._ih, self._iw), dtype=np.uint8)

        modality = self._active_modality_profile()
        if modality.get("channels_allowed") is not None:
            fw = self.state_devices.get("Filter Wheel") if hasattr(self, "state_devices") else None
            label = (fw.get("label") or fw.get("Label") or "") if fw else ""
            if label not in modality["channels_allowed"]:
                return np.zeros((self._ih, self._iw), dtype=np.uint8)

        psf_mult = float(modality.get("psf_sigma_mult", 1.0))
        sted_sat = self._active_sted_saturation()
        if sted_sat > 0.0:
            from virtual_microscope.pipeline.optical_pipeline import sted_psf_sigma_mult
            psf_mult *= float(sted_psf_sigma_mult(sted_sat))

        zernike = self._active_zernike_coeffs()
        aberr_extra = 0.0
        if any(abs(c) > 1e-9 for c in zernike):
            aberr_extra = float(np.sqrt(sum(c * c for c in zernike))) * 0.55

        rs = float(self._lyso_render_scale)
        rh, rw = self._lyso_rh, self._lyso_rw

        if self._lyso_bg_dirty or self._lyso_bg_cache is None:
            cyto_bg, nuc_soft = self._build_lyso_background()
        else:
            cyto_bg, nuc_soft = self._lyso_bg_cache, self._lyso_nuc_mask_cache

        cq = float(getattr(self, "_chloroquine_level", 0.0))
        baf = float(getattr(self, "_bafilomycin_level", 0.0))
        acid_mult = max(0.18, 1.0 - 0.78 * baf) * (1.0 - 0.12 * cq)
        renderable = getattr(self, "_renderable", None)

        # 1. Gather tracked lysosomes into 3 physical morphology tiers
        t0_x, t0_y, t0_w = [], [], []
        t1_x, t1_y, t1_w = [], [], []
        t2_items = []

        sigma0 = max(0.55, (0.78 * psf_mult + aberr_extra) * rs)
        sigma1 = max(0.85, (1.22 * psf_mult + aberr_extra) * rs)
        gain0 = float(2.0 * np.pi * sigma0 * sigma0)
        gain1 = float(2.0 * np.pi * sigma1 * sigma1)

        for i, cell_lysos in enumerate(self._lyso_cells):
            if not cell_lysos:
                continue
            if renderable is not None and i < len(renderable) and not renderable[i]:
                continue
            for lyso in cell_lysos:
                px = lyso["x"] * rs
                py = lyso["y"] * rs
                rad_w = float(lyso["r"])
                inten = float(lyso.get("base_intensity", lyso["intensity"])) * acid_mult
                if rad_w < 1.25:
                    t0_x.append(px)
                    t0_y.append(py)
                    t0_w.append(inten * gain0)
                elif rad_w < 2.00:
                    t1_x.append(px)
                    t1_y.append(py)
                    t1_w.append(inten * gain1)
                else:
                    vac = min(0.60, 0.16 * max(0.0, rad_w - 2.2) + 0.46 * cq)
                    t2_items.append((px, py, rad_w * rs, inten, vac))

        # Tier 0: sub-resolution acidic micro-endosomes + crisp diffraction-limited lysosomes
        buf_fine = np.zeros((rh, rw), dtype=np.float32)
        if getattr(self, "_micro_x", None) is not None and len(self._micro_x) > 0:
            if renderable is not None:
                m_vis = renderable[np.minimum(self._micro_cell, len(renderable) - 1)]
                mx = self._micro_x[m_vis] * rs
                my = self._micro_y[m_vis] * rs
                mw = self._micro_int[m_vis] * (acid_mult * gain0)
            else:
                mx = self._micro_x * rs
                my = self._micro_y * rs
                mw = self._micro_int * (acid_mult * gain0)
            _splat_bilinear(buf_fine, mx, my, mw)

        if t0_x:
            _splat_bilinear(
                buf_fine,
                np.asarray(t0_x, dtype=np.float32),
                np.asarray(t0_y, dtype=np.float32),
                np.asarray(t0_w, dtype=np.float32),
            )
        puncta = _fast_blur(buf_fine, sigma0)

        # Tier 1: medium mature lysosomes
        if t1_x:
            buf_med = np.zeros((rh, rw), dtype=np.float32)
            _splat_bilinear(
                buf_med,
                np.asarray(t1_x, dtype=np.float32),
                np.asarray(t1_y, dtype=np.float32),
                np.asarray(t1_w, dtype=np.float32),
            )
            puncta += _fast_blur(buf_med, sigma1)

        # Tier 2: large / swollen / vacuolated endolysosomes (subpixel radial/ring patch)
        if t2_items:
            buf_large = np.zeros((rh, rw), dtype=np.float32)
            for px, py, rad_rs, inten, vac in t2_items:
                r_patch = int(np.ceil(rad_rs * 1.9)) + 1
                ix0 = max(0, int(np.floor(px)) - r_patch)
                ix1 = min(rw, int(np.floor(px)) + r_patch + 2)
                iy0 = max(0, int(np.floor(py)) - r_patch)
                iy1 = min(rh, int(np.floor(py)) + r_patch + 2)
                if ix1 <= ix0 or iy1 <= iy0:
                    continue
                yy, xx = np.ogrid[iy0:iy1, ix0:ix1]
                r2 = (xx - px) ** 2 + (yy - py) ** 2
                outer_sig = max(1.0, 0.56 * rad_rs)
                dome = np.exp(-0.5 * (r2 / (outer_sig * outer_sig)))
                if vac > 0.02:
                    inner_sig = max(0.7, 0.34 * rad_rs)
                    lumen = 1.0 - vac * np.exp(-0.5 * (r2 / (inner_sig * inner_sig)))
                    dome = dome * lumen
                    peak = float(dome.max())
                    if peak > 1e-4:
                        dome = dome * (1.0 / peak)
                buf_large[iy0:iy1, ix0:ix1] += (dome * inten).astype(np.float32)
            puncta += _fast_blur(buf_large, max(0.45, 0.55 * psf_mult * rs))

        # 2. Shared-pyramid two-scale widefield PSF wings & out-of-focus bloom
        #    Downsample once to 1/4 for fast ~1 ms dual-scale widefield glow
        hw_2, hh_2 = max(16, rw // 2), max(16, rh // 2)
        hw_4, hh_4 = max(8, rw // 4), max(8, rh // 4)
        p_half = cv2.resize(puncta, (hw_2, hh_2), interpolation=cv2.INTER_AREA)
        p_qtr = cv2.resize(p_half, (hw_4, hh_4), interpolation=cv2.INTER_AREA)
        h_med_s = cv2.GaussianBlur(p_half, (0, 0), sigmaX=max(0.8, 1.25 * rs))
        h_wide_s = cv2.GaussianBlur(p_qtr, (0, 0), sigmaX=max(0.8, 1.85 * rs))
        halo_med = cv2.resize(h_med_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
        halo_wide = cv2.resize(h_wide_s, (rw, rh), interpolation=cv2.INTER_LINEAR)

        # Compose optical signal: crisp puncta + luminous widefield cluster halos +
        # smooth organic cytoplasmic autofluorescence (suppressed inside nuclear voids)
        signal = (
            puncta
            + 0.42 * halo_med * (1.0 - 0.32 * nuc_soft)
            + 0.32 * halo_wide * (1.0 - 0.52 * nuc_soft)
            + cyto_bg * (0.40 + 0.60 * acid_mult)
        )

        # 3. Camera baseline + static dark-frame FPN + fast O(1) sCMOS shot & read noise
        signal += 2.0 + self._lyso_fpn
        np.maximum(signal, 0.0, out=signal)

        pad = self._lyso_noise_pad
        oy = int(self._lyso_noise_rng.integers(0, pad))
        ox = int(self._lyso_noise_rng.integers(0, pad))
        noise = self._lyso_noise_pool[oy:oy + rh, ox:ox + rw]
        if int(self._lyso_noise_rng.integers(0, 2)):
            noise = noise[::-1, :]
        if int(self._lyso_noise_rng.integers(0, 2)):
            noise = noise[:, ::-1]

        photon_scale = 6.5
        read_std = 1.30
        noise_std = np.sqrt(signal * (1.0 / photon_scale) + (read_std * read_std))
        img_u8 = np.clip(signal + noise * noise_std, 0.0, 255.0).astype(np.uint8)

        if rw != self._iw or rh != self._ih:
            img_u8 = cv2.resize(img_u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
        return img_u8

    # ── Perfusion pharmacology & smooth Brownian/trafficking dynamics ─────

    def _active_lyso_drug(self) -> tuple[float, float]:
        """Resolve Perfusion / Fluidics state into (cq_target, baf_target)."""
        cq_target = 0.0
        baf_target = 0.0

        fl = self.state_devices.get("Fluidics") if hasattr(self, "state_devices") else None
        if isinstance(fl, dict):
            fl_label = str(fl.get("label") or fl.get("Label") or "").lower()
            if fl_label in ("drug_a", "chloroquine"):
                return 1.0, 0.0
            if fl_label in ("drug_b", "bafilomycin"):
                return 0.0, 1.0

        perf = self.state_devices.get("Perfusion") if hasattr(self, "state_devices") else None
        if isinstance(perf, dict):
            state_str = str(perf.get("state", "0"))
            label = str(perf.get("label") or perf.get("Label") or "").lower()
            if state_str == "4" or label in ("drug", "chloroquine"):
                cq_target = 1.0
            elif state_str == "5" or label in ("drug_b", "bafilomycin"):
                baf_target = 1.0

        return cq_target, baf_target

    def _drift_lysosomes(self, dt: float):
        """Advance lysosomal Brownian + trafficking motion and perfusion response.

        Note: ``DynamicVoronoiSim.step(dt)`` passes ``effective_dt = dt * temp_factor``,
        so Brownian displacement ``~ sqrt(effective_dt)`` scales naturally with both
        ``dt`` (smooth at ``dt=0.2`` and ``dt=1.0``) and Temperature.
        """
        if not hasattr(self, "_lyso_cells"):
            return
        dt = float(max(dt, 0.0))
        if dt <= 0.0:
            return

        # 1. Smooth first-order chloroquine / bafilomycin drug kinetics
        cq_target, baf_target = self._active_lyso_drug()
        alpha = float(1.0 - np.exp(-dt / 4.0))
        self._chloroquine_level += (cq_target - self._chloroquine_level) * alpha
        self._bafilomycin_level += (baf_target - self._bafilomycin_level) * alpha
        cq = float(self._chloroquine_level)
        baf = float(self._bafilomycin_level)
        acid_mult = max(0.18, 1.0 - 0.78 * baf) * (1.0 - 0.12 * cq)
        swell_mult = 1.0 + 0.95 * cq

        # 2. Brownian + smooth Ornstein-Uhlenbeck trafficking step
        eff_diff = self._lyso_diffusion_rate * (1.0 - 0.45 * cq)
        sigma_b = eff_diff * float(np.sqrt(dt))
        ou_decay = float(np.exp(-dt / 2.5))
        ou_noise = eff_diff * 0.22 * float(np.sqrt(max(0.0, 1.0 - ou_decay * ou_decay)))
        tether_k = 0.040 * dt * (1.0 - 0.65 * baf)

        rng = self._lyso_rng
        renderable = getattr(self, "_renderable", None)

        for i, cell_lysos in enumerate(self._lyso_cells):
            if not cell_lysos or i >= self.n_cells:
                continue
            if renderable is not None and not renderable[i]:
                continue

            ncx, ncy, nr, asp, co, so, nuc_pad = self._nuc_exclusion_params(i)
            ga = float(self._cell_golgi_angle[i]) if len(self._cell_golgi_angle) > i else 0.0
            local_ga = ga - float(self._nuc_orient[i])
            mtoc_lx = nr * asp * (nuc_pad + 0.42) * np.cos(local_ga)
            mtoc_ly = nr * (nuc_pad + 0.42) * np.sin(local_ga)
            mtoc_x = ncx + mtoc_lx * co - mtoc_ly * so
            mtoc_y = ncy + mtoc_lx * so + mtoc_ly * co

            for lyso in cell_lysos:
                lyso["r"] = float(lyso.get("base_r", lyso["r"]) * swell_mult)
                lyso["intensity"] = float(np.clip(
                    lyso.get("base_intensity", lyso["intensity"]) * acid_mult, 10.0, 255.0
                ))

                if eff_diff <= 0.0:
                    continue

                vx = lyso.get("vx", 0.0) * ou_decay + float(rng.normal(0.0, ou_noise))
                vy = lyso.get("vy", 0.0) * ou_decay + float(rng.normal(0.0, ou_noise))
                dx = float(rng.normal(0.0, sigma_b)) + vx * dt
                dy = float(rng.normal(0.0, sigma_b)) + vy * dt

                pool = lyso.get("pool", "peri")
                if pool == "mtoc" and tether_k > 0.0:
                    dx += (mtoc_x - lyso["x"]) * tether_k
                    dy += (mtoc_y - lyso["y"]) * tether_k
                elif pool == "peri" and tether_k > 0.0:
                    ell_r, _, _ = self._elliptical_nuc_dist(
                        lyso["x"], lyso["y"], ncx, ncy, nr, asp, co, so
                    )
                    if ell_r > nuc_pad + 1.15:
                        dx += (ncx - lyso["x"]) * (tether_k * 0.65)
                        dy += (ncy - lyso["y"]) * (tether_k * 0.65)

                nx = lyso["x"] + dx
                ny = lyso["y"] + dy
                if not self._is_in_cytoplasm(i, nx, ny, margin=1.4):
                    nx, ny = self._project_into_cytoplasm(i, nx, ny, margin=1.6)
                    vx *= -0.45
                    vy *= -0.45

                lyso["x"] = nx
                lyso["y"] = ny
                lyso["vx"] = vx
                lyso["vy"] = vy

        # 3. Vectorized smooth Brownian drift for dim sub-resolution micro-endosomes
        if eff_diff > 0.0 and getattr(self, "_micro_x", None) is not None and len(self._micro_x) > 0:
            n_m = len(self._micro_x)
            msig = np.float32(sigma_b * 0.85)
            self._micro_x += rng.normal(0.0, msig, n_m).astype(np.float32)
            self._micro_y += rng.normal(0.0, msig, n_m).astype(np.float32)

        self._lyso_dirty = True

    # ── Ground-truth statistics API ───────────────────────────────────────

    def get_lysosome_stats(self) -> dict:
        """Return ground truth lysosome statistics per cell."""
        if not hasattr(self, "_lyso_cells"):
            return {"enabled": False}
        per_cell = []
        for i, lysosomes in enumerate(self._lyso_cells):
            per_cell.append({
                "cell_id": i,
                "n_lysosomes": len(lysosomes),
                "mean_intensity": round(
                    float(np.mean([l["intensity"] for l in lysosomes]))
                    if lysosomes else 0.0, 1,
                ),
                "mean_radius": round(
                    float(np.mean([l["r"] for l in lysosomes]))
                    if lysosomes else 0.0, 2,
                ),
                "positions_world": [
                    [round(l["x"], 1), round(l["y"], 1)] for l in lysosomes
                ],
            })
        n_cells = len([c for c in self._lyso_cells if c])
        all_counts = [len(c) for c in self._lyso_cells]
        return {
            "enabled": True,
            "n_cells": n_cells,
            "total_lysosomes": sum(all_counts),
            "mean_per_cell": round(float(np.mean(all_counts)), 1) if all_counts else 0.0,
            "std_per_cell": round(float(np.std(all_counts)), 1) if all_counts else 0.0,
            "chloroquine_level": round(float(getattr(self, "_chloroquine_level", 0.0)), 3),
            "bafilomycin_level": round(float(getattr(self, "_bafilomycin_level", 0.0)), 3),
            "per_cell": per_cell,
        }
