"""Stress granule dynamics — backend-specific tissue simulation."""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim
from virtual_microscope.sims.voronoi.voronoi import (
    _fast_blur,
    _get_texture_tiles,
    _paint_quantized,
    _sample_morphing_tile,
    _tile_full,
)


_SG_ELLIPSE_STAMP_CACHE: dict[tuple[int, int, int], np.ndarray] = {}
_SG_CIRCLE_STAMP_CACHE: dict[int, np.ndarray] = {}


def _get_sg_ellipse_stamp(rx_q: int, ry_q: int, ang_q: int) -> np.ndarray:
    """Cached crisp phase-separated super-Gaussian condensate droplet stamp."""
    key = (rx_q, ry_q, ang_q)
    cached = _SG_ELLIPSE_STAMP_CACHE.get(key)
    if cached is not None:
        return cached
    rx = max(0.7, 0.5 * float(rx_q))
    ry = max(0.7, 0.5 * float(ry_q))
    ang = float(ang_q) * (np.pi / 18.0)
    ca, sa = float(np.cos(ang)), float(np.sin(ang))
    pad = int(np.ceil(max(rx, ry) * 1.45)) + 1
    coords = np.arange(-pad, pad + 1, dtype=np.float32)
    dx_r = coords[None, :] * np.float32(ca) + coords[:, None] * np.float32(sa)
    dy_r = -coords[None, :] * np.float32(sa) + coords[:, None] * np.float32(ca)
    u2 = (dx_r / np.float32(rx)) ** 2 + (dy_r / np.float32(ry)) ** 2
    # Sharp liquid-liquid phase-separated droplet profile (crisp boundary, flat bright core)
    stamp = np.exp(-np.float32(2.45) * np.power(u2, np.float32(1.42))).astype(np.float32)
    stamp[u2 > 2.4] = 0.0
    if len(_SG_ELLIPSE_STAMP_CACHE) < 2048:
        _SG_ELLIPSE_STAMP_CACHE[key] = stamp
    return stamp


def _get_sg_circle_stamp(r_q: int) -> np.ndarray:
    """Cached crisp circular condensate stamp for lobes & satellite micro-granules."""
    cached = _SG_CIRCLE_STAMP_CACHE.get(r_q)
    if cached is not None:
        return cached
    r = max(0.50, 0.5 * float(r_q))
    pad = int(np.ceil(r * 1.50)) + 1
    coords = np.arange(-pad, pad + 1, dtype=np.float32)
    u2 = (coords[None, :] ** 2 + coords[:, None] ** 2) * np.float32(1.0 / (r * r))
    stamp = np.exp(-np.float32(2.50) * np.power(u2, np.float32(1.38))).astype(np.float32)
    stamp[u2 > 2.4] = 0.0
    if len(_SG_CIRCLE_STAMP_CACHE) < 512:
        _SG_CIRCLE_STAMP_CACHE[r_q] = stamp
    return stamp


def _splat_sg_add(canvas: np.ndarray, stamp: np.ndarray, cx: int, cy: int, weight: float) -> None:
    if weight <= 1e-4:
        return
    h, w = canvas.shape
    sh, sw = stamp.shape
    hy, hx = sh >> 1, sw >> 1
    y0, x0 = cy - hy, cx - hx
    y1, x1 = y0 + sh, x0 + sw
    if y1 <= 0 or x1 <= 0 or y0 >= h or x0 >= w:
        return
    sy0, sx0 = max(0, -y0), max(0, -x0)
    sy1, sx1 = sh - max(0, y1 - h), sw - max(0, x1 - w)
    cy0, cx0 = max(0, y0), max(0, x0)
    cy1, cx1 = min(h, y1), min(w, x1)
    canvas[cy0:cy1, cx0:cx1] += stamp[sy0:sy1, sx0:sx1] * np.float32(weight)


def _splat_sg_max(canvas: np.ndarray, stamp: np.ndarray, cx: int, cy: int, weight: float) -> None:
    if weight <= 1e-4:
        return
    h, w = canvas.shape
    sh, sw = stamp.shape
    hy, hx = sh >> 1, sw >> 1
    y0, x0 = cy - hy, cx - hx
    y1, x1 = y0 + sh, x0 + sw
    if y1 <= 0 or x1 <= 0 or y0 >= h or x0 >= w:
        return
    sy0, sx0 = max(0, -y0), max(0, -x0)
    sy1, sx1 = sh - max(0, y1 - h), sw - max(0, x1 - w)
    cy0, cx0 = max(0, y0), max(0, x0)
    cy1, cx1 = min(h, y1), min(w, x1)
    np.maximum(canvas[cy0:cy1, cx0:cx1], stamp[sy0:sy1, sx0:sx1] * np.float32(weight), out=canvas[cy0:cy1, cx0:cx1])


class StressGranuleSim(DynamicVoronoiSim):
    """DynamicVoronoiSim with realistic G3BP1-GFP stress granule dynamics.

    Stress granules (SGs) are cytoplasmic biomolecular condensates that
    assemble in response to cellular stress:
      - Chemical stress via ``Perfusion`` (``Drug`` / ``Drug_B``) or
        ``Fluidics`` (``drug_A`` / ``drug_B``)
      - Heat shock via ``Temperature`` (≥ 42 °C, including 42 °C preset and ≥ 43 °C)
      - Localised optogenetic stress via ``SLM`` illumination mask
      - Programmatic toggle via ``set_stress_granule_active(True/False)``
    """

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling matching brightfield and epifluorescence range."""
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    # ──────────────────────────────────────────────────────────────────
    # Stress granule setup & ground truth
    # ──────────────────────────────────────────────────────────────────

    def enable_stress_granules(
        self,
        core=None,
        foci_radius_range: tuple = (2.0, 4.0),
        max_foci_per_cell: int = 25,
        formation_rate: float = 0.35,
        dissolution_rate: float = 0.08,
        intensity_mean: float = 205.0,
        intensity_std: float = 35.0,
        heterogeneity: float = 0.35,
        baseline_foci: int = 0,
    ):
        """Enable GFP-tagged stress granule dynamics (G3BP1-GFP model).

        Dynamics:
          - Baseline: diffuse cytoplasmic GFP with nuclear exclusion, 0 foci.
          - Under stress (Perfusion Drug, Fluidics drug_A/drug_B, Temperature
            ≥ 42 °C heat shock, SLM mask, or ``set_stress_granule_active(True)``):
            heterogeneous perinuclear condensates nucleate stochastically.
          - Washout: foci dissolve exponentially at ``dissolution_rate``.

        Args:
            core: Optional UniMMCore — registers 'granule-channel' (GFP).
            foci_radius_range: (min, max) nominal granule radius in world px.
            max_foci_per_cell: Maximum foci count per cell.
            formation_rate: Per-stressed-cell expected new foci per step.
            dissolution_rate: Per-focus dissolution rate per step (washout).
            intensity_mean/std: Peak GFP brightness per focus (0–255).
            heterogeneity: Cell-to-cell variation in stress sensitivity (σ rel.).
            baseline_foci: Initial foci per cell (0 = fully pre-stress).

        Returns:
            mode_id for the granule channel.
        """
        rng = self.rng

        self._sg_stress_active = False
        self._sg_manual_stress = False
        self._sg_formation_rate = float(formation_rate)
        self._sg_dissolution_rate = float(dissolution_rate)
        self._sg_max_foci = int(max_foci_per_cell)
        self._sg_radius_range = tuple(foci_radius_range)
        self._sg_intensity_mean = float(intensity_mean)
        self._sg_intensity_std = float(intensity_std)
        self._sg_heterogeneity = float(heterogeneity)
        self._sg_step_dt = None

        # Per-cell stress sensitivity (heterogeneity in SG assembly kinetics)
        raw_sens = 1.0 + rng.normal(0.0, heterogeneity, self.n_cells)
        self._sg_sensitivity = np.clip(raw_sens, 0.25, 1.85).astype(np.float32)

        # Per-cell baseline G3BP1-GFP expression heterogeneity (~2.5-3x lognormal spread)
        expr_rng = np.random.default_rng(int(self.seed) + 51827)
        self._sg_cell_brightness = np.clip(
            expr_rng.lognormal(mean=0.0, sigma=0.35, size=self.n_cells),
            0.38, 2.05,
        ).astype(np.float32)

        # Per-cell preferred perinuclear clustering hotspot angles (1-2 crescents per cell)
        self._sg_cluster_angles = expr_rng.uniform(
            0.0, 2.0 * np.pi, (self.n_cells, 2)
        ).astype(np.float32)

        # Track last nucleus centers so foci advect cleanly with moving cells
        self._sg_last_nuc_centers = np.array(
            [self._nuc_center(i) for i in range(self.n_cells)], dtype=np.float64
        )

        # Initialise foci (list-of-lists)
        self._sg_cells: list[list[dict]] = []
        for i in range(self.n_cells):
            cell_foci = []
            if baseline_foci > 0:
                for _ in range(baseline_foci):
                    foc = self._sg_new_focus(i)
                    if foc is not None:
                        cell_foci.append(foc)
            self._sg_cells.append(cell_foci)

        prev_mode_id = getattr(self, "_sg_mode_id", None)
        self._sg_bg_cache = None
        self._sg_dirty = True

        # Render initial GFP image and register (or reuse) channel
        sg_img = self._render_stress_granules_full()
        self._sg_dirty = False
        if prev_mode_id is not None and prev_mode_id in self._extra_channels:
            mode_id = prev_mode_id
            self._extra_channels[mode_id]["image"] = sg_img
        else:
            mode_id = self.add_channel(
                "granule", sg_img,
                filter_label="TagGFP2(483/506)", led_label="BLUE",
            )
            self._sg_mode_id = mode_id

        if core is not None:
            core.defineConfig("Channel", "granule-channel",
                              "LED", "Label", "BLUE")
            core.defineConfig("Channel", "granule-channel",
                              "Filter Wheel", "Label", "TagGFP2(483/506)")

        # Register hooks (avoid duplicate registration on repeated calls)
        if self._apply_stress_granules not in self._step_hooks:
            self._step_hooks.append(self._apply_stress_granules)
        if self._sg_on_divide not in self._divide_hooks:
            self._divide_hooks.append(self._sg_on_divide)
        self._render_hooks[self._sg_mode_id] = self._render_stress_granules_full

        # Declare FPbase fluorophores for modular MicroscopeRig spectral mixing
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=1.45),
            SampleFluorophore("g3bp1", self._sg_mode_id, "EGFP", relative_brightness=1.15),
        ]
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None

        return mode_id

    def on_mount(self, rig) -> None:
        """Auto-enable G3BP1-GFP stress granule reporter when mounted on a MicroscopeRig."""
        if getattr(self, "_sg_mode_id", None) is None:
            kw = getattr(self, "_sg_init_kwargs", None) or {}
            self.enable_stress_granules(
                core=None,
                foci_radius_range=kw.get("foci_radius_range", (2.0, 4.0)),
                max_foci_per_cell=kw.get("max_foci_per_cell", 25),
                formation_rate=kw.get("formation_rate", 0.35),
                dissolution_rate=kw.get("dissolution_rate", 0.08),
                heterogeneity=kw.get("heterogeneity", 0.35),
                baseline_foci=0,
            )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean un-noised float32 viewport photon field for G3BP1-GFP/DAPI modes."""
        sg_id = getattr(self, "_sg_mode_id", None)
        if sg_id is not None and mode_id == sg_id:
            full = self._render_for_mode(sg_id)
            saved_mode = self.mode
            try:
                self.mode = sg_id
                vp = self._crop_fov(full)
            finally:
                self.mode = saved_mode
            if vp.ndim == 3:
                vp = vp[:, :, 0]
            return np.maximum(vp.astype(np.float32) - np.float32(2.8), np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    def _augment_transmitted_fields_full(
        self,
        opd: np.ndarray,
        absorb: np.ndarray,
        scatter: np.ndarray,
        tx_scale: int,
    ) -> None:
        """Add subtle phase-dense perinuclear RNP condensate bumps & scatter for stress granules."""
        sg_cells = getattr(self, "_sg_cells", None)
        if not sg_cells:
            return

        h, w = opd.shape
        s = float(tx_scale)
        sg_buf = np.zeros((h, w), dtype=np.float32)
        has_foci = False
        renderable = getattr(self, "_renderable", None)

        for i, cell_foci in enumerate(sg_cells[: self.n_cells]):
            if not cell_foci or not self.alive[i]:
                continue
            if renderable is not None and not renderable[i]:
                continue
            for f in cell_foci:
                fx = float(f["x"]) * s
                fy = float(f["y"]) * s
                if not (0.0 <= fx < w and 0.0 <= fy < h):
                    continue
                has_foci = True
                mat = float(f.get("maturity", 1.0))
                w_foc = (0.35 + 0.65 * mat) * float(np.clip(float(f["intensity"]) / 205.0, 0.45, 1.25))
                fr_eff = float(f["r"]) * s * (0.55 + 0.45 * mat)
                aspect = float(f.get("aspect", 1.0))
                angle = float(f.get("angle", 0.0))

                ax_maj = max(2, int(round(fr_eff * aspect * 4.0)))
                ax_min = max(2, int(round((fr_eff / max(aspect ** 0.5, 1.0)) * 4.0)))
                ctr = (int(round(fx * 4.0)), int(round(fy * 4.0)))
                cv2.ellipse(
                    sg_buf, ctr, (ax_maj, ax_min), angle, 0.0, 360.0,
                    w_foc * 0.65, -1, lineType=cv2.LINE_AA, shift=2,
                )
                cv2.ellipse(
                    sg_buf, ctr,
                    (max(1, int(round(ax_maj * 0.55))), max(1, int(round(ax_min * 0.55)))),
                    angle, 0.0, 360.0,
                    w_foc, -1, lineType=cv2.LINE_AA, shift=2,
                )

                lobes = f.get("lobes")
                if lobes:
                    for ldx, ldy, lrad, lrel in lobes:
                        lx = fx + float(ldx) * s * (0.55 + 0.45 * mat)
                        ly = fy + float(ldy) * s * (0.55 + 0.45 * mat)
                        lr = max(1, int(round(float(lrad) * s * (0.55 + 0.45 * mat) * 4.0)))
                        if 0.0 <= lx < w and 0.0 <= ly < h:
                            cv2.circle(
                                sg_buf,
                                (int(round(lx * 4.0)), int(round(ly * 4.0))),
                                lr,
                                w_foc * float(lrel) * 0.85, -1,
                                lineType=cv2.LINE_AA, shift=2,
                            )

        if has_foci:
            sg_f = _fast_blur(sg_buf, max(0.45 * s, 0.65))
            np.clip(sg_f, 0.0, 1.35, out=sg_f)
            opd += np.float32(0.36) * sg_f
            absorb += np.float32(0.075) * sg_f
            scatter += np.float32(0.50) * sg_f

    def _sg_on_divide(self, parent_idx: int) -> None:
        """Extend stress granule per-cell arrays when a cell divides."""
        if not hasattr(self, "_sg_cells"):
            return
        rng = self.rng
        new_sens = float(np.clip(1.0 + rng.normal(0.0, self._sg_heterogeneity), 0.25, 1.85))
        self._sg_sensitivity = np.concatenate(
            [self._sg_sensitivity, np.array([new_sens], dtype=np.float32)]
        )
        parent_b = float(self._sg_cell_brightness[parent_idx])
        new_b = float(np.clip(parent_b * rng.lognormal(0.0, 0.12), 0.38, 2.05))
        self._sg_cell_brightness = np.concatenate(
            [self._sg_cell_brightness, np.array([new_b], dtype=np.float32)]
        )
        new_ang = rng.uniform(0.0, 2.0 * np.pi, (1, 2)).astype(np.float32)
        self._sg_cluster_angles = np.vstack([self._sg_cluster_angles, new_ang])
        self._sg_cells.append([])
        idx = self.n_cells - 1
        nc = np.array([self._nuc_center(idx)], dtype=np.float64)
        self._sg_last_nuc_centers = np.vstack([self._sg_last_nuc_centers, nc])
        self._sg_bg_cache = None
        self._sg_dirty = True

    def _ensure_sg_cell_arrays(self) -> None:
        """Ensure per-cell SG arrays cover ``self.n_cells`` (handles _divide path)."""
        if not hasattr(self, "_sg_cells"):
            return
        cur = len(self._sg_cells)
        if cur >= self.n_cells:
            return
        n_add = self.n_cells - cur
        rng = self.rng
        self._sg_sensitivity = np.concatenate([
            self._sg_sensitivity,
            np.clip(
                1.0 + rng.normal(0.0, self._sg_heterogeneity, n_add), 0.25, 1.85
            ).astype(np.float32),
        ])
        self._sg_cell_brightness = np.concatenate([
            self._sg_cell_brightness,
            np.clip(rng.lognormal(0.0, 0.35, n_add), 0.38, 2.05).astype(np.float32),
        ])
        self._sg_cluster_angles = np.vstack([
            self._sg_cluster_angles,
            rng.uniform(0.0, 2.0 * np.pi, (n_add, 2)).astype(np.float32),
        ])
        for _ in range(n_add):
            self._sg_cells.append([])
        new_nc = np.array(
            [self._nuc_center(i) for i in range(cur, self.n_cells)], dtype=np.float64
        )
        self._sg_last_nuc_centers = np.vstack([self._sg_last_nuc_centers, new_nc])

    # ──────────────────────────────────────────────────────────────────
    # Stress-source synchronization (Perfusion, Fluidics, Temperature, SLM, Manual)
    # ──────────────────────────────────────────────────────────────────

    def _is_perfusion_drug_active(self) -> bool:
        """True when Perfusion device is delivering a chemical stressor."""
        perf = self.state_devices.get("Perfusion")
        if not isinstance(perf, dict):
            return False
        state = str(perf.get("state", "0"))
        label = str(perf.get("label", perf.get("Label", "")))
        return state in ("4", "5") or label in ("Drug", "Drug_B")

    def _is_fluidics_drug_active(self) -> bool:
        """True when Fluidics device has an arrived drug reagent."""
        fl = self.state_devices.get("Fluidics")
        if not isinstance(fl, dict):
            return False
        label = str(fl.get("label", fl.get("Label", "buffer")))
        if label not in ("drug_A", "drug_B"):
            return False
        arrived_at = getattr(self, "_fluidics_arrived_at", 0.0)
        return self._time >= arrived_at

    def _is_heat_shock_active(self) -> bool:
        """True when stage-top incubator temperature is in heat-shock range (≥ 42 °C)."""
        return self._get_temperature() >= 42.0

    def _sync_sg_stress_state(self) -> None:
        """Combine all global stress triggers without letting idle Fluidics clobber Perfusion."""
        if not hasattr(self, "_sg_stress_active"):
            return
        self._sg_stress_active = bool(
            getattr(self, "_sg_manual_stress", False)
            or self._is_perfusion_drug_active()
            or self._is_fluidics_drug_active()
            or self._is_heat_shock_active()
        )

    def _sync_perfusion_drug_state(self, dt: float = 1.0):
        super()._sync_perfusion_drug_state(dt)
        self._sync_sg_stress_state()

    def _sync_fluidics_state(self, dt: float = 1.0):
        super()._sync_fluidics_state(dt)
        # Re-resolve combined SG stress so default Fluidics="buffer" never
        # clobbers Perfusion="Drug", Temperature heat-shock, or manual override.
        self._sync_sg_stress_state()

    def step(self, dt: float = 1.0):
        self._sg_step_dt = float(dt)
        try:
            super().step(dt=dt)
        finally:
            self._sg_step_dt = None

    def step_autonomous(self, dt: float = 1.0):
        self._sg_step_dt = float(dt)
        try:
            super().step_autonomous(dt=dt)
        finally:
            self._sg_step_dt = None

    def _recompute_tissue(self):
        """Recompute Voronoi geometry, advect existing foci with cells, mark SG dirty."""
        super()._recompute_tissue()
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None
        if hasattr(self, "_sg_cells"):
            self._ensure_sg_cell_arrays()
            self._advect_sg_foci()
            self._sg_bg_cache = None
            self._sg_dirty = True

    def _advect_sg_foci(self) -> None:
        """Keep stress granules locked to their host cell's perinuclear cytoplasm."""
        n = min(self.n_cells, len(self._sg_cells), len(self._sg_last_nuc_centers))
        for i in range(n):
            ncx, ncy = self._nuc_center(i)
            old_x, old_y = self._sg_last_nuc_centers[i]
            dx = ncx - old_x
            dy = ncy - old_y
            self._sg_last_nuc_centers[i, 0] = ncx
            self._sg_last_nuc_centers[i, 1] = ncy
            foci = self._sg_cells[i]
            if not foci or (abs(dx) < 1e-6 and abs(dy) < 1e-6):
                continue
            for f in foci:
                f["x"] = float(np.clip(f["x"] + dx, 1.5, self.width - 1.5))
                f["y"] = float(np.clip(f["y"] + dy, 1.5, self.height - 1.5))

    def set_stress_granule_active(self, active: bool):
        """Programmatically toggle global arsenite/heat stress."""
        if hasattr(self, "_sg_stress_active"):
            self._sg_manual_stress = bool(active)
            self._sync_sg_stress_state()

    def get_stress_granule_state(self) -> dict:
        """Return ground truth stress granule statistics."""
        if not hasattr(self, "_sg_cells"):
            return {"enabled": False}
        self._ensure_sg_cell_arrays()
        counts = [
            len(self._sg_cells[i])
            for i in range(self.n_cells)
            if self.alive[i]
        ]
        n_stressed = sum(1 for c in counts if c >= 3)
        return {
            "enabled": True,
            "stress_active": bool(self._sg_stress_active),
            "n_alive": len(counts),
            "n_stressed_cells": n_stressed,
            "stress_fraction": round(n_stressed / max(1, len(counts)), 3),
            "mean_foci_per_cell": round(float(np.mean(counts)), 2) if counts else 0.0,
            "total_foci": int(sum(counts)),
            "per_cell_counts": counts,
        }

    # ──────────────────────────────────────────────────────────────────
    # Condensate nucleation & kinetics
    # ──────────────────────────────────────────────────────────────────

    def _sg_new_focus(self, cell_idx: int) -> dict | None:
        """Nucleate a heterogeneous, organically shaped stress granule in cell_idx.

        Strictly confined inside the cell's warped organic polygon and outside
        its elliptical nucleus. Preferentially enriched in perinuclear clusters,
        with lognormal size distribution spanning sub-resolution micro-puncta
        to irregular/lobed coalesced macro-granules.
        """
        rng = self.rng
        i = cell_idx
        if i >= len(self.render_polygons):
            return None
        poly = self.render_polygons[i]
        if len(poly) < 3:
            return None
        poly_f32 = np.asarray(poly, dtype=np.float32)

        ncx, ncy = self._nuc_center(i)
        cell_r = (
            float(np.sqrt(self.cell_areas[i] / np.pi))
            if hasattr(self, "cell_areas") else 30.0
        )
        nuc_r = (
            max(3.0, float(self.nucleus_radii[i]))
            if hasattr(self, "nucleus_radii") else cell_r * 0.3
        )
        asp = float(self._nuc_aspect[i])
        ori = float(self._nuc_orient[i])
        co, so = float(np.cos(ori)), float(np.sin(ori))

        # Scale visual radius smoothly with cell size so granule-to-nucleus
        # proportions remain realistic across cell densities (n_cells=30..120).
        size_scale = float(np.clip(cell_r / 42.0, 0.55, 1.12))
        rmin, rmax = self._sg_radius_range
        r_lo = max(0.50, rmin * 0.28 * size_scale)
        r_hi = max(r_lo + 0.8, rmax * 0.78 * size_scale)
        log_mu = float(np.log(max(rmin * 0.50 * size_scale, 0.50)))
        log_sigma = 0.56

        existing = self._sg_cells[i]
        hot_angles = self._sg_cluster_angles[i]
        cell_expr = float(self._sg_cell_brightness[i])

        for _ in range(45):
            # Lognormal radius: rich constellation of crisp tiny puncta,
            # medium oval granules, and occasional irregular macro-granules.
            fr = float(np.clip(np.exp(rng.normal(log_mu, log_sigma)), r_lo, r_hi))

            # Angular placement: 62% biased toward perinuclear crescent hotspots
            if float(rng.random()) < 0.62:
                base_ang = float(hot_angles[0 if rng.random() < 0.65 else 1])
                theta = base_ang + float(rng.normal(0.0, 0.78))
            else:
                theta = float(rng.uniform(0.0, 2.0 * np.pi))

            # Radial placement in nuclear-ellipse normalized coordinates:
            # 76% perinuclear ring (just outside nuclear envelope), 24% mid-cytoplasm
            min_norm = 1.12 + (fr * 0.55) / max(nuc_r, 3.0)
            if float(rng.random()) < 0.76:
                r_norm = float(rng.uniform(min_norm, max(min_norm + 0.20, 1.78)))
            else:
                max_norm = max(min_norm + 0.35, min(2.85, (cell_r * 0.90) / max(nuc_r, 3.0)))
                r_norm = float(rng.uniform(min(1.68, max_norm - 0.1), max_norm))

            lx = r_norm * (nuc_r * asp) * float(np.cos(theta))
            ly = r_norm * nuc_r * float(np.sin(theta))
            fx = ncx + lx * co - ly * so
            fy = ncy + lx * so + ly * co

            if not (2.0 <= fx <= self.width - 2.0 and 2.0 <= fy <= self.height - 2.0):
                continue

            # Strictly inside this cell's warped organic polygon (with cortical margin)
            edge_dist = cv2.pointPolygonTest(poly_f32, (float(fx), float(fy)), True)
            if edge_dist < max(1.6, fr * 0.90):
                continue

            # Soft overlap check (allow slight proximity for realistic condensate clusters)
            overlap = False
            for ef in existing:
                d = float(np.hypot(fx - ef["x"], fy - ef["y"]))
                if d < (fr + ef["r"]) * 0.68:
                    overlap = True
                    break
            if overlap:
                continue

            # Size-coupled brightness spanning ~3-4x dynamic range (unclipped 3D cores)
            size_norm = (fr - r_lo) / max(r_hi - r_lo, 1e-6)
            bright_mean = (
                self._sg_intensity_mean
                * (0.58 + 0.62 * size_norm)
                * (0.80 + 0.26 * min(cell_expr, 1.6))
            )
            intensity = float(np.clip(
                rng.normal(bright_mean, self._sg_intensity_std * 1.1),
                75.0, 250.0,
            ))

            # Organic shape: elongated oval + fused lobes + optional tiny satellite micro-speckles
            f_aspect = float(np.clip(1.0 + rng.exponential(0.30), 1.0, 1.85))
            f_angle = float(rng.uniform(0.0, 180.0))
            lobes = []
            if fr >= r_lo + 0.26 * (r_hi - r_lo) and float(rng.random()) < 0.78:
                n_lobes = int(rng.choice([1, 1, 2, 2, 3]))
                for _ in range(n_lobes):
                    l_ang = float(rng.uniform(0.0, 2.0 * np.pi))
                    l_dist = fr * float(rng.uniform(0.38, 0.84))
                    l_rad = fr * float(rng.uniform(0.42, 0.78))
                    l_rel = float(rng.uniform(0.68, 0.96))
                    lobes.append((
                        l_dist * float(np.cos(l_ang)),
                        l_dist * float(np.sin(l_ang)),
                        l_rad,
                        l_rel,
                    ))

            # 2-4 crisp tiny nearby satellite micro-condensates (sparkling perinuclear spray like ref_stress_granule_fl)
            satellites = []
            if float(rng.random()) < 0.85:
                n_sat = int(rng.integers(2, 5))
                for _ in range(n_sat):
                    s_ang = float(rng.uniform(0.0, 2.0 * np.pi))
                    s_dist = fr * float(rng.uniform(1.15, 2.9)) + float(rng.uniform(0.6, 2.4))
                    s_rad = float(rng.uniform(0.28, 0.68)) * size_scale
                    s_rel = float(rng.uniform(0.45, 0.92))
                    satellites.append((
                        s_dist * float(np.cos(s_ang)),
                        s_dist * float(np.sin(s_ang)),
                        s_rad,
                        s_rel,
                    ))

            return {
                "x": float(fx),
                "y": float(fy),
                "r": fr,
                "intensity": intensity,
                "aspect": f_aspect,
                "angle": f_angle,
                "lobes": lobes,
                "satellites": satellites,
                "vx": 0.0,
                "vy": 0.0,
                "maturity": 0.28,
                "dissolve_speed": float(rng.uniform(0.75, 1.38)),
            }

        return None

    def _apply_stress_granules(self, dt: float = 1.0):
        """Update stress granule state: nucleation, smooth Brownian jiggling,
        maturation, occasional docking/coalescence, dissolution, and live cytoplasmic breathing.
        """
        if not hasattr(self, "_sg_cells") or self._sg_mode_id is None:
            return

        self._ensure_sg_cell_arrays()
        self._sync_sg_stress_state()

        raw_dt = float(self._sg_step_dt) if self._sg_step_dt is not None else float(dt)
        if raw_dt <= 0.0:
            return

        temp = self._get_temperature()
        heat_shock = temp >= 42.0
        if heat_shock:
            sg_dt = raw_dt * (1.25 + 0.15 * min(temp - 42.0, 5.0))
        elif temp >= 18.0:
            sg_dt = max(float(dt), raw_dt * 0.75)
        else:
            sg_dt = float(dt)

        stim_mask = getattr(self, "_stim_mask", None)
        rng = self.rng
        changed = False
        global_stress = bool(self._sg_stress_active)
        r_hi_cap = max(2.2, float(self._sg_radius_range[1]) * 1.12)

        # OU damping for smooth continuous local granule jiggling (no frame-to-frame popping)
        step_dt_clamped = min(raw_dt, 2.5)
        ou_decay = float(np.exp(-step_dt_clamped / 1.8))
        ou_innov = float(np.sqrt(max(0.0, 1.0 - ou_decay * ou_decay)))

        for i in range(self.n_cells):
            if not self.alive[i]:
                continue

            slm_hit = False
            if stim_mask is not None:
                cx, cy = self.cell_centroids[i]
                px = int(np.clip(round(float(cx)), 0, self.width - 1))
                py = int(np.clip(round(float(cy)), 0, self.height - 1))
                slm_hit = bool(stim_mask[py, px])

            foci = self._sg_cells[i]

            # 1. Continuous local Brownian jiggling, maturation & gentle docking/coalescence
            if foci:
                ncx, ncy = self._nuc_center(i)
                nuc_r = max(3.0, float(self.nucleus_radii[i]))
                asp = float(self._nuc_aspect[i])
                ori = float(self._nuc_orient[i])
                co, so = float(np.cos(ori)), float(np.sin(ori))
                poly_f32 = (
                    np.asarray(self.render_polygons[i], dtype=np.float32)
                    if i < len(self.render_polygons) and len(self.render_polygons[i]) >= 3
                    else None
                )

                for f in foci:
                    # Smooth maturation fade-in ONLY while cell is actively stressed
                    # (never fight dissolution during washout/recovery!).
                    mat = float(f.get("maturity", 1.0))
                    if (global_stress or slm_hit) and mat < 1.0:
                        f["maturity"] = min(1.0, mat + 0.34 * step_dt_clamped)
                    # Smooth caged OU Brownian jiggling (smaller granules jiggle faster)
                    fr = float(f["r"])
                    mob = float(np.clip(0.85 / (fr + 0.55), 0.14, 0.72))
                    vx = float(f.get("vx", 0.0)) * ou_decay + float(rng.normal(0.0, mob * ou_innov))
                    vy = float(f.get("vy", 0.0)) * ou_decay + float(rng.normal(0.0, mob * ou_innov))
                    nx = float(f["x"]) + vx * step_dt_clamped
                    ny = float(f["y"]) + vy * step_dt_clamped

                    # Keep strictly outside nucleus and inside cell polygon
                    dx_n = nx - ncx
                    dy_n = ny - ncy
                    lx = dx_n * co + dy_n * so
                    ly = -dx_n * so + dy_n * co
                    r_norm = float(np.hypot(lx / (nuc_r * asp), ly / nuc_r))
                    min_rn = 1.10 + (fr * 0.50) / nuc_r
                    if r_norm < min_rn and r_norm > 1e-4:
                        push = (min_rn / r_norm)
                        lx *= push
                        ly *= push
                        nx = ncx + lx * co - ly * so
                        ny = ncy + lx * so + ly * co
                        vx *= -0.35
                        vy *= -0.35

                    if poly_f32 is not None:
                        ed = cv2.pointPolygonTest(poly_f32, (float(nx), float(ny)), True)
                        if ed < max(1.4, fr * 0.75):
                            # Gently nudge back toward cell centroid
                            ccx, ccy = float(self.cell_centroids[i][0]), float(self.cell_centroids[i][1])
                            nx = float(f["x"]) + 0.18 * (ccx - float(f["x"])) * min(1.0, step_dt_clamped * 0.25)
                            ny = float(f["y"]) + 0.18 * (ccy - float(f["y"])) * min(1.0, step_dt_clamped * 0.25)
                            vx *= -0.4
                            vy *= -0.4

                    f["x"] = float(np.clip(nx, 1.5, self.width - 1.5))
                    f["y"] = float(np.clip(ny, 1.5, self.height - 1.5))
                    f["vx"] = vx
                    f["vy"] = vy
                    # Subtle slow orientation drift for organic condensate tumbling
                    f["angle"] = float((float(f.get("angle", 0.0)) + rng.normal(0.0, 2.2) * step_dt_clamped) % 180.0)
                changed = True

                # Occasional gentle docking & coalescence of touching granules when dense
                if (global_stress or slm_hit) and len(foci) >= 7:
                    p_coal = 1.0 - float(np.exp(-0.055 * step_dt_clamped))
                    merged_away: set[int] = set()
                    n_f = len(foci)
                    for a in range(n_f):
                        if a in merged_away:
                            continue
                        fa = foci[a]
                        if float(fa.get("maturity", 1.0)) < 0.75:
                            continue
                        for b in range(a + 1, n_f):
                            if b in merged_away:
                                continue
                            fb = foci[b]
                            if float(fb.get("maturity", 1.0)) < 0.75:
                                continue
                            d_ab = float(np.hypot(fb["x"] - fa["x"], fb["y"] - fa["y"]))
                            r_sum = float(fa["r"]) + float(fb["r"])
                            if d_ab < 1.35 * r_sum:
                                # Gentle capillary attraction when close
                                if d_ab > 0.75 * r_sum and d_ab > 1e-4:
                                    ux = (fb["x"] - fa["x"]) / d_ab
                                    uy = (fb["y"] - fa["y"]) / d_ab
                                    pull = 0.22 * step_dt_clamped
                                    fa["x"] += ux * pull
                                    fa["y"] += uy * pull
                                    fb["x"] -= ux * pull
                                    fb["y"] -= uy * pull
                                elif rng.random() < p_coal:
                                    r_new = min(r_hi_cap, float(np.hypot(fa["r"], fb["r"]) * 0.92))
                                    wa = fa["r"] ** 2
                                    wb = fb["r"] ** 2
                                    wtot = wa + wb + 1e-6
                                    dx_l = (fb["x"] - fa["x"]) * 0.48
                                    dy_l = (fb["y"] - fa["y"]) * 0.48
                                    fa["x"] = float((fa["x"] * wa + fb["x"] * wb) / wtot)
                                    fa["y"] = float((fa["y"] * wa + fb["y"] * wb) / wtot)
                                    fa["r"] = r_new
                                    fa["intensity"] = min(252.0, max(fa["intensity"], fb["intensity"]) * 1.04)
                                    lobes_a = list(fa.get("lobes") or [])
                                    if len(lobes_a) < 3:
                                        lobes_a.append((dx_l, dy_l, min(r_new * 0.72, fb["r"] * 0.85), 0.88))
                                        fa["lobes"] = lobes_a
                                    merged_away.add(b)
                                    break
                    if merged_away:
                        self._sg_cells[i] = [f for idx_f, f in enumerate(foci) if idx_f not in merged_away]
                        foci = self._sg_cells[i]

            # 2. Nucleation under stress or guaranteed smooth reversible dissolution on recovery
            if global_stress or slm_hit:
                # If stress re-activates during washout, resume maturation smoothly
                for f in foci:
                    if f.get("dissolving", False):
                        f["dissolving"] = False
                if len(foci) < self._sg_max_foci:
                    eff_dt = max(sg_dt, raw_dt) if slm_hit else sg_dt
                    sens = float(self._sg_sensitivity[i])
                    lam = self._sg_formation_rate * sens * eff_dt
                    n_new = int(rng.poisson(max(0.0, lam)))
                    n_new = min(n_new, self._sg_max_foci - len(foci))
                    for _ in range(n_new):
                        foc = self._sg_new_focus(i)
                        if foc is not None:
                            foci.append(foc)
                            changed = True
            else:
                if foci:
                    # Smooth, organically staggered, guaranteed complete dissolution
                    # back to 0 foci (pure diffuse G3BP1 baseline) on stress removal.
                    base_decay = max(0.068, self._sg_dissolution_rate * 1.15) * max(sg_dt, raw_dt * 0.85)
                    survive = []
                    for f in foci:
                        f["dissolving"] = True
                        d_spd = float(f.get("dissolve_speed", 1.0))
                        # Smaller granules dissolve slightly faster than large coalesced clusters
                        size_fac = float(np.clip(2.0 / max(float(f["r"]), 0.7), 0.72, 1.45))
                        step_dec = base_decay * d_spd * size_fac
                        f["maturity"] = max(0.0, float(f.get("maturity", 1.0)) - step_dec)
                        f["r"] = max(0.30, float(f["r"]) * max(0.68, 1.0 - 0.34 * step_dec))
                        changed = True
                        if f["maturity"] > 0.03:
                            survive.append(f)
                    if len(survive) != len(foci):
                        self._sg_cells[i] = survive
                        changed = True

        # Always refresh cytoplasmic breathing & depletion cleanly on step
        self._sg_bg_cache = None
        if changed or raw_dt > 0.0:
            self._sg_dirty = True
        if changed:
            self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
            self._tx_fields_cache = None

    # ──────────────────────────────────────────────────────────────────
    # Crisp 60x high-NA DAPI nuclear renderer (clear dark circular nucleoli)
    # ──────────────────────────────────────────────────────────────────

    def _render_nuc_full(self) -> np.ndarray:
        """Render crisp 60x high-NA DAPI nuclei with sharp chromatin and clear dark nucleoli."""
        ws = self._voronoi_work_scale()
        self._voronoi_last_ws = ws
        s = float(ws)
        h, w = self.height * ws, self.width * ws
        renderable = getattr(self, "_renderable", None)
        alive = getattr(self, "alive", None)
        self._ensure_cell_looks()
        tiles = _get_texture_tiles(ws)
        tile_n = tiles["n"]

        img = np.full((h, w), 1.5, dtype=np.float32)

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
            _paint_quantized(dome_u8, nuc_polys_int, 0.74 * v_norm, bins=32)
            _paint_quantized(dome_u8, mid_polys_int, 0.90 * v_norm, bins=32)
            _paint_quantized(dome_u8, inner_polys_int, v_norm, bins=32)
            dome = _fast_blur(dome_u8.astype(np.float32) * np.float32(vmax / 255.0), 0.28 * s)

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

            sig = np.float32(176.0) * dome + np.float32(28.0) * rim

            if self.textured_nuclei:
                chrom_tex = self._sample_cell_texture(
                    tiles["chromatin"], tile_n, nuc_idxs, nuc_polys_int, nuc_centers,
                    target_shape=(h, w),
                )
                fine_tex = self._sample_cell_texture(
                    tiles["cyto_fine"], tile_n, nuc_idxs, nuc_polys_int, nuc_centers,
                    target_shape=(h, w),
                )
                # Razor-clear dark circular nucleoli cutouts + bright perinucleolar rim
                nucleoli = self._render_nucleoli_field(
                    nuc_idxs, nuc_centers, nuc_radii, target_shape=(h, w), scale=s,
                )
                nucleoli = np.clip((nucleoli - 0.14) / 0.68, 0.0, 1.0)
                perinuc_het = np.maximum(_fast_blur(nucleoli, 0.55 * s) - nucleoli, np.float32(0.0))
                chromo = self._render_chromocenters_field(
                    nuc_idxs, nuc_centers, nuc_radii, target_shape=(h, w), scale=s,
                )

                chrom_mod = np.clip(
                    np.float32(0.98) + np.float32(0.24) * chrom_tex + np.float32(0.22) * fine_tex
                    + np.float32(0.16) * np.maximum(chrom_tex - np.float32(0.46), np.float32(0.0)),
                    np.float32(0.56), np.float32(1.48),
                )
                sig *= chrom_mod
                nuc_gate = np.clip(dome * np.float32(1.5), np.float32(0.0), np.float32(1.0))
                sig += (np.float32(58.0) * chromo + np.float32(54.0) * perinuc_het) * nuc_gate * (np.float32(1.0) - np.float32(0.88) * nucleoli)
                # Clear crisp dark circular nucleolar cutouts matching 60x DAPI
                void_depth = np.clip(np.float32(0.76) + np.float32(0.06) * chrom_tex, np.float32(0.68), np.float32(0.84))
                sig *= (np.float32(1.0) - void_depth * nucleoli)

            sig += np.float32(0.05) * _fast_blur(sig, 1.8 * s)
            img += sig

        img_u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
        if img_u8.shape[:2] != (self._ih, self._iw):
            img_u8 = cv2.resize(img_u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)

    # ──────────────────────────────────────────────────────────────────
    # Fast organic 60x G3BP1-GFP epifluorescence renderer
    # ──────────────────────────────────────────────────────────────────

    def _build_sg_cyto_background(self) -> np.ndarray:
        """Render crisp diffuse cytoplasmic G3BP1-GFP confined to well-defined
        polygonal adherent cell silhouettes with clear dark extracellular gaps,
        fine reticular cytoplasmic grain, and sharp oval nuclear exclusion.
        """
        s_full = float(self.internal_scale)
        ws = max(1, int(self._voronoi_work_scale()))
        # Diffuse cytoplasm is band-limited by the widefield PSF; computing at <= 2 px/world
        # cuts per-step background cost 4x while foci & DAPI stay full native 4x sharpness!
        bg_scale = min(2, ws)
        s = float(bg_scale)
        h = self.height * bg_scale
        w = self.width * bg_scale

        renderable = getattr(self, "_renderable", None)
        self._ensure_cell_looks()
        self._ensure_sg_cell_arrays()
        tiles = _get_texture_tiles(ws)
        tile_n = tiles["n"]

        polys = []
        anchors = []
        expr_vals = []
        cell_idxs = []

        sg_cells = getattr(self, "_sg_cells", None)
        for i, poly in enumerate(self.render_polygons[: self.n_cells]):
            if len(poly) < 3 or not self.alive[i]:
                continue
            if renderable is not None and not renderable[i]:
                continue
            polys.append(np.rint(poly * s).astype(np.int32))
            anchors.append(self.cell_centroids[i] * s)
            cell_idxs.append(i)
            # Diffuse cytosolic G3BP1-GFP depletes smoothly as stress granules condense
            # and recovers cleanly back to 1.0 when granules dissolve to 0.
            n_foci_i = len(sg_cells[i]) if (sg_cells is not None and i < len(sg_cells)) else 0
            depletion = 1.0 / (1.0 + 0.022 * n_foci_i)
            expr_vals.append(float(self._sg_cell_brightness[i]) * (0.50 + 0.50 * depletion))

        cyto = np.full((h, w), 2.2, dtype=np.float32)
        if not polys:
            return cyto

        expr_arr = np.array(expr_vals, dtype=np.float32)

        # 1. Per-cell expression intensity strictly inside each organic warped polygon
        expr_max = max(2.2, float(expr_arr.max()))
        expr_u8 = np.zeros((h, w), dtype=np.uint8)
        _paint_quantized(expr_u8, polys, expr_arr / expr_max, bins=32)
        cell_expr_field = (expr_u8.astype(np.float32) * (1.0 / 255.0)) * expr_max

        # 2. Well-defined spread polygonal cytoplasmic silhouette with crisp dark
        #    extracellular gaps (distance transform computed at world scale 1x for speed)
        dt_scale = 1
        dh, dw = self.height * dt_scale, self.width * dt_scale
        dt_ratio = float(dt_scale) / s
        dt_polys = [np.rint(p * dt_ratio).astype(np.int32) for p in polys] if dt_scale != ws else polys
        dt_cm = np.zeros((dh, dw), dtype=np.uint8)
        cv2.fillPoly(dt_cm, dt_polys, 255, lineType=cv2.LINE_AA)
        dt_seam = np.zeros((dh, dw), dtype=np.uint8)
        seam_t_dt = max(2, int(round(1.75 * dt_scale)))
        cv2.polylines(dt_seam, dt_polys, True, 255, thickness=seam_t_dt, lineType=cv2.LINE_AA)
        b_dt = max(2, int(round(1.2 * dt_scale)))
        dt_seam[:b_dt, :] = 0
        dt_seam[-b_dt:, :] = 0
        dt_seam[:, :b_dt] = 0
        dt_seam[:, -b_dt:] = 0

        inner_dt = dt_cm.copy()
        inner_dt[dt_seam > 0] = 0
        dt_pad = 12
        inner_pad = cv2.copyMakeBorder(inner_dt, dt_pad, dt_pad, dt_pad, dt_pad, cv2.BORDER_REPLICATE)
        dist_wall_dt = cv2.distanceTransform(inner_pad, cv2.DIST_L2, 3)[dt_pad:dt_pad + dh, dt_pad:dt_pad + dw]
        if (dh, dw) != (h, w):
            dist_wall = cv2.resize(dist_wall_dt, (w, h), interpolation=cv2.INTER_LINEAR) * np.float32(s / dt_scale)
            seam = cv2.resize(_fast_blur(dt_seam.astype(np.float32) * (1.0 / 255.0), 0.55 * dt_scale), (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            dist_wall = dist_wall_dt
            seam = _fast_blur(dt_seam.astype(np.float32) * (1.0 / 255.0), 0.55 * s)

        # Smooth 3D thickness dome peaking around perinuclear body
        mean_r = max(10.0, float(np.sqrt(np.mean(self.cell_areas[:self.n_cells]) / np.pi))) * s
        dome_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(dome_u8, polys, 130, lineType=cv2.LINE_AA)
        inner_polys = [
            np.rint(anc[None, :] + 0.70 * (p.astype(np.float32) - anc[None, :])).astype(np.int32)
            for p, anc in zip(polys, anchors)
        ]
        cv2.fillPoly(dome_u8, inner_polys, 255, lineType=cv2.LINE_AA)
        dome = _fast_blur(dome_u8.astype(np.float32) * (1.0 / 255.0), 2.0 * s)

        # 3. Crisp fine reticular/granular cytoplasmic G3BP1 texture
        sim_t = float(getattr(self, "_time", 0.0))
        ph_u8 = np.zeros((h, w), dtype=np.uint8)
        _paint_quantized(ph_u8, polys, self._cell_tex_off[np.asarray(cell_idxs, dtype=np.int32), 0], bins=32)
        cell_ph = ph_u8.astype(np.float32) * (2.0 * np.pi / 255.0)

        ox_s = s / float(min(2, max(1, int(self.internal_scale))))
        cyto_fine = _sample_morphing_tile(
            tiles["cyto_fine"], tiles["cyto_fine_b"], tiles["phase"],
            tile_n, h, w, sim_t,
            vel_a=(-0.34 * s, 0.22 * s), vel_b=(0.28 * s, -0.30 * s),
            omega=0.45, phase_amp=1.5,
            ox=int(round(self.seed * 11 * ox_s)),
            oy=int(round(self.seed * 17 * ox_s)),
            extra_phase=cell_ph * np.float32(1.4),
        )
        cyto_med = _sample_morphing_tile(
            tiles["cyto_med"], tiles["cyto_med_b"], tiles["phase"],
            tile_n, h, w, sim_t,
            vel_a=(0.22 * s, 0.16 * s), vel_b=(-0.18 * s, 0.24 * s),
            omega=0.30, phase_amp=1.3,
            ox=int(round(self.seed * 29 * ox_s)),
            oy=int(round(self.seed * 31 * ox_s)),
            extra_phase=cell_ph,
        )
        # Clean continuous polygonal silhouette with gentle concave edge retraction
        edge_u = np.clip((dist_wall + 0.85 * s * np.clip(cyto_med, -1.2, 1.2) - 0.55 * s) / max(0.18 * mean_r, 2.2 * s), 0.0, 1.0)
        spread_skirt = edge_u * edge_u * (3.0 - 2.0 * edge_u)

        # Fine silky high-NA cytoplasmic G3BP1 grain (NOT coarse muddy blotches!)
        retic = np.clip(1.0 + 0.10 * cyto_med + 0.20 * cyto_fine + 0.10 * np.maximum(cyto_fine - 0.65, 0.0), 0.58, 1.48)

        cell_mask = (expr_u8 > 0).astype(np.float32)
        diffuse = cell_expr_field * (40.0 * (0.26 + 0.74 * dome) * spread_skirt) * retic
        diffuse *= np.clip(1.0 - 0.90 * seam, 0.02, 1.0)
        diffuse *= cell_mask

        # 5. Sharp elliptical nuclear exclusion cutout (exact match to crisp DAPI nuclei!)
        alive_render = self.alive[: self.n_cells].copy()
        if renderable is not None:
            alive_render &= np.asarray(renderable[: self.n_cells], dtype=bool)
        nuc_idxs, _, _, nuc_polys_f = self._build_nucleus_geometry(renderable=alive_render)
        if len(nuc_idxs) > 0:
            scale_ratio = s / s_full
            nuc_polys_i = [np.rint(p * scale_ratio).astype(np.int32) for p in nuc_polys_f]
            nuc_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(nuc_u8, nuc_polys_i, 255, lineType=cv2.LINE_AA)
            nuc_mask = _fast_blur(nuc_u8.astype(np.float32) * (1.0 / 255.0), 0.36 * s)
            np.minimum(nuc_mask, 1.0, out=nuc_mask)
            # Crisp 90% nuclear exclusion so royal-blue DAPI nuclei pop cleanly
            diffuse *= (1.0 - 0.90 * nuc_mask)

        # 6. Crisp high-NA optical PSF (minimal haze)
        diffuse = _fast_blur(diffuse, 0.28 * s)
        cyto += diffuse
        np.clip(cyto, 0.0, 105.0, out=cyto)
        return cyto

    def _render_stress_granules_full(self) -> np.ndarray:
        """Render full-tissue crisp 60x G3BP1-GFP epifluorescence image."""
        h_full, w_full = self._ih, self._iw
        ws = max(1, int(self._voronoi_work_scale()))
        bg_scale = min(2, ws)
        h, w = self.height * ws, self.width * ws
        s = float(ws)

        if getattr(self, "_sg_bg_cache", None) is None or self._sg_bg_cache.shape != (
            self.height * bg_scale, self.width * bg_scale
        ):
            self._sg_bg_cache = self._build_sg_cyto_background()

        bg = self._sg_bg_cache
        if bg.shape != (h, w):
            out = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            out = bg.copy()

        # Render heterogeneous 3D-domed amorphous stress granule condensates (foci)
        # using cached smooth Gaussian stamps with soft-max lobe fusion + additive
        # inter-granule splatting (ZERO ring/hole overwrite artifacts, ~8x faster).
        foci_buf = np.zeros((h, w), dtype=np.float32)
        has_foci = False
        renderable = getattr(self, "_renderable", None)
        n_rend = len(renderable) if renderable is not None else 0

        if hasattr(self, "_sg_cells"):
            for i, cell_foci in enumerate(self._sg_cells[: self.n_cells]):
                if not cell_foci or not self.alive[i]:
                    continue
                if renderable is not None and i < n_rend and not renderable[i]:
                    continue
                for f in cell_foci:
                    fx = float(f["x"]) * s
                    fy = float(f["y"]) * s
                    fr = float(f["r"]) * s
                    if not (0.0 <= fx < w and 0.0 <= fy < h):
                        continue
                    mat = float(f.get("maturity", 1.0))
                    if mat <= 0.03:
                        continue
                    has_foci = True
                    intensity = float(f["intensity"]) * (0.22 + 0.78 * mat)
                    scale_m = 0.52 + 0.48 * mat
                    fr_eff = max(0.65, fr * scale_m)
                    aspect = float(f.get("aspect", 1.0))
                    rx = max(0.85, fr_eff * aspect)
                    ry = max(0.85, fr_eff / max(aspect ** 0.5, 1.0))
                    rx_q = max(2, int(round(rx * 2.0)))
                    ry_q = max(2, int(round(ry * 2.0)))
                    ang_q = int(round(float(f.get("angle", 0.0)) / 10.0)) % 18
                    stamp_main = _get_sg_ellipse_stamp(rx_q, ry_q, ang_q)
                    icx, icy = int(round(fx)), int(round(fy))

                    lobes = f.get("lobes")
                    if not lobes:
                        _splat_sg_add(foci_buf, stamp_main, icx, icy, intensity)
                    else:
                        # Blend main body + fused secondary lobes seamlessly via max in a tiny patch
                        pad = (max(stamp_main.shape) >> 1) + int(np.ceil(
                            max(float(np.hypot(ldx, ldy)) + float(lrad) * 1.7 for ldx, ldy, lrad, _ in lobes) * s * scale_m
                        )) + 2
                        x0 = max(0, icx - pad)
                        y0 = max(0, icy - pad)
                        x1 = min(w, icx + pad + 1)
                        y1 = min(h, icy + pad + 1)
                        if x1 > x0 and y1 > y0:
                            patch = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
                            _splat_sg_max(patch, stamp_main, icx - x0, icy - y0, intensity)
                            for ldx, ldy, lrad, lrel in lobes:
                                lx_i = int(round(fx + float(ldx) * s * scale_m)) - x0
                                ly_i = int(round(fy + float(ldy) * s * scale_m)) - y0
                                lr_q = max(2, int(round(float(lrad) * s * scale_m * 2.0)))
                                _splat_sg_max(patch, _get_sg_circle_stamp(lr_q), lx_i, ly_i, intensity * float(lrel))
                            foci_buf[y0:y1, x0:x1] += patch

                    # Tiny twinkling perinuclear satellite micro-condensates
                    sats = f.get("satellites")
                    if sats and mat > 0.40:
                        sat_fade = min(1.0, (mat - 0.40) / 0.40)
                        for sdx, sdy, srad, srel in sats:
                            sx_i = int(round(fx + float(sdx) * s))
                            sy_i = int(round(fy + float(sdy) * s))
                            sr_q = max(1, int(round(float(srad) * s * 2.0)))
                            _splat_sg_add(foci_buf, _get_sg_circle_stamp(sr_q), sx_i, sy_i, intensity * float(srel) * 0.85 * sat_fade)

        if has_foci:
            # Soft highlight roll-off preserves bright irregular droplet contours
            over_f = foci_buf > 205.0
            if np.any(over_f):
                foci_buf[over_f] = 205.0 + 48.0 * np.tanh((foci_buf[over_f] - 205.0) / 68.0)
            # Ultra-crisp 60x high-NA PSF + fast half-res delicate tight glow halo
            psf_sigma = max(0.15 * s, 0.38)
            foci_psf = cv2.GaussianBlur(foci_buf, (0, 0), psf_sigma)
            if ws >= 4:
                f_half = cv2.resize(foci_psf, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                f_halo = cv2.resize(
                    cv2.GaussianBlur(f_half, (0, 0), 0.575 * s),
                    (w, h),
                    interpolation=cv2.INTER_LINEAR,
                )
            else:
                f_halo = _fast_blur(foci_psf, 1.15 * s)
            out += foci_psf + np.float32(0.09) * f_halo

        img_g = np.clip(out, 0.0, 255.0).astype(np.uint8)
        if img_g.shape != (h_full, w_full):
            img_g = cv2.resize(img_g, (w_full, h_full), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_g, cv2.COLOR_GRAY2BGR)

    def _on_objective_changed(self, mag: int, dof: float):
        """Rebuild SG foci at full resolution when switching across 20x <-> 40x+."""
        prev_ws = getattr(self, "_voronoi_last_ws", None)
        super()._on_objective_changed(mag, dof)
        if prev_ws is not None and self._voronoi_work_scale() != prev_ws:
            self._sg_dirty = True

    def _render_for_mode(self, mode):
        """Lazy per-channel rendering: snapping any channel never rebuilds siblings."""
        sg_id = getattr(self, "_sg_mode_id", None)
        if sg_id is not None and mode == sg_id:
            if getattr(self, "_sg_dirty", True) or self._extra_channels[sg_id]["image"] is None:
                self._extra_channels[sg_id]["image"] = self._render_stress_granules_full()
                self._sg_dirty = False
            return self._extra_channels[sg_id]["image"]

        # Delegate to DynamicVoronoiSim's lazy per-channel renderer (avoids
        # rebuilding BF + DAPI + Membrane simultaneously on every snap).
        return super()._render_for_mode(mode)

    # ──────────────────────────────────────────────────────────────────
    # Sensor-level sCMOS camera optics & noise for the granule channel
    # ──────────────────────────────────────────────────────────────────

    def _make_sg_fpn(self, shape) -> tuple[np.ndarray, np.ndarray]:
        """Cached fixed-pattern dark-frame texture & epi-illumination vignette."""
        cache = getattr(self, "_sg_fpn_cache", None)
        if cache is not None and cache[0] == shape:
            return cache[1], cache[2]
        h, w = shape
        rng = np.random.default_rng(int(self.seed) + 91913)
        fpn = rng.standard_normal(shape, dtype=np.float32) * 1.35
        col = rng.standard_normal((1, w), dtype=np.float32) * 0.38
        composite = fpn + col

        # Gentle uneven widefield epi-illumination vignette (~6.5% corner falloff)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - w * 0.5) / (w * 0.5)) ** 2 + ((yy - h * 0.5) / (h * 0.5)) ** 2
        vignette = (1.0 - 0.065 * r2).astype(np.float32)

        self._sg_fpn_cache = (shape, composite, vignette)
        return composite, vignette

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Add viewport-scale sCMOS noise and illumination shading on granule channel."""
        if viewport.ndim == 3:
            viewport = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        sg_id = getattr(self, "_sg_mode_id", None)
        if sg_id is not None and self.mode == sg_id:
            shape = viewport.shape
            fpn, vignette = self._make_sg_fpn(shape)
            shot_rng = np.random.default_rng(
                int(self.seed) + int(getattr(self, "_snap_count", 0)) + 26173
            )
            v = viewport.astype(np.float32) * vignette
            shot_sigma = 0.75 + 0.16 * np.sqrt(np.clip(v, 0.0, 255.0))
            shot = shot_rng.standard_normal(shape, dtype=np.float32) * shot_sigma
            out = v + fpn + shot + 3.0
            return np.clip(out, 0.0, 255.0).astype(np.uint8)
        return super()._finalize_output(viewport)
