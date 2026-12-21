"""Viability staining — photorealistic Live/Dead tissue simulation.

Simulates mammalian epithelial monolayer viability staining under widefield
epifluorescence + phase-contrast microscopy:
  - Phase-contrast (mode 0): VoronoiSim organic epithelial morphology.
  - Calcein-AM (live, green): esterase-cleaved cytoplasmic fluorophore rendered
    strictly on VoronoiSim's organic curved `render_polygons` with a 3D optical
    thickness dome (luminous perinuclear cushion tapering toward soft dark
    intercellular junction clefts), per-cell anchored cytoplasmic/vesicular
    granularity, lognormal esterase activity heterogeneity, subtle nuclear
    modulation, two-scale widefield bloom, and sCMOS shot+read noise.
  - Ethidium homodimer-1 / PI (dead, red): membrane-impermeant nuclear DNA
    stain aligned pixel-for-pixel with VoronoiSim's `_build_nucleus_geometry()`
    and `_render_nucleoli_field()`, featuring pyknotic chromatin condensation,
    clumpy heterochromatin mottling, brighter peripheral chromatin rim,
    occasional apoptotic karyorrhexis / nuclear blebs, faint dead-cell RNA
    haze, widefield red PSF glow, and sCMOS noise.
  - Smooth dt-scaled cytotoxicity dynamics: extreme heat (Temperature >= 45 C)
    or cytotoxic perfusion (Perfusion Drug / Drug_B, Fluidics drug_A / drug_B)
    drives stochastic cell death initiation followed by smooth membrane
    permeabilization as Calcein-AM leaks out while EthD-1/PI enters, producing
    authentic brief dual-stained yellow/orange transitional dying cells.
"""

from __future__ import annotations

import math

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


def _smoothstep_arr(x: np.ndarray) -> np.ndarray:
    """Vectorized C1-smooth Hermite ramp on [0, 1]."""
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class ViabilitySim(DynamicVoronoiSim):
    """DynamicVoronoiSim with photorealistic Calcein-AM / EthD-1 (PI) staining."""

    # ── Exposure & sCMOS sensor readout ───────────────────────────────────

    def _apply_exposure(self, viewport: np.ndarray, exposure: float,
                        intensity: float) -> np.ndarray:
        """Linear photon-collection scaling: ``(exposure / 50.0) * intensity``.

        - ``intensity=0`` or ``exposure=0`` returns a strictly dark frame.
        - ``exposure=50, intensity=1`` is unity gain (full 8-bit dynamic range).
        - Scales linearly across ``exposure=10 / 50 / 150`` and
          ``intensity=0 / 1 / 2`` with natural sensor saturation at 255.
        """
        scale = max(0.0, float(exposure) / 50.0) * max(0.0, float(intensity))
        self._last_exposure_scale = scale
        if scale <= 1e-6:
            return np.zeros_like(viewport)
        return np.clip(viewport.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)

    def _make_viab_fpn(self, shape: tuple[int, int]) -> np.ndarray:
        """Cached sCMOS fixed-pattern dark-offset + faint column FPN."""
        cache = getattr(self, "_viab_fpn_cache", None)
        if cache is not None and cache[0] == shape:
            return cache[1]
        rng = np.random.default_rng(int(self.seed) + 6197)
        fpn = rng.normal(0.0, 0.65, shape).astype(np.float32)
        col = rng.normal(0.0, 0.22, (1, shape[1])).astype(np.float32)
        composite = fpn + col
        self._viab_fpn_cache = (shape, composite)
        return composite

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Convert to grayscale sensor output and add viewport-scale sCMOS noise.

        BF / DAPI / membrane channels already pass through VoronoiSim's
        OpticalPipeline. Calcein-AM and EthD-1/PI extra channels receive
        realistic signal-dependent shot noise, read noise, and subtle column
        FPN here at viewport scale so noise stays crisp after downsampling
        and vanishes cleanly when ``intensity=0``.
        """
        if viewport.ndim == 3:
            viewport = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)

        cal_id = getattr(self, "_calcein_mode_id", None)
        pi_id = getattr(self, "_pi_mode_id", None)
        if self.mode in (cal_id, pi_id) and self.mode is not None:
            scale = float(getattr(self, "_last_exposure_scale", 1.0))
            if scale <= 1e-6:
                return np.zeros(viewport.shape, dtype=np.uint8)
            shape = viewport.shape
            sig = viewport.astype(np.float32)
            fpn = self._make_viab_fpn(shape)
            shot_rng = np.random.default_rng(
                int(self.seed)
                + int(getattr(self, "_snap_count", 0)) * 131
                + (7001 if self.mode == cal_id else 8009)
            )
            # Signal-dependent sCMOS shot noise + low read noise floor
            sigma_map = np.sqrt(np.maximum(sig, 0.0) * 0.14 + 0.85)
            shot = shot_rng.normal(0.0, 1.0, shape).astype(np.float32) * sigma_map
            gain_lim = min(scale, 1.0)
            pedestal = 1.6 * gain_lim
            out = sig + fpn * gain_lim + shot + pedestal
            return np.clip(out, 0.0, 255.0).astype(np.uint8)
        return super()._finalize_output(viewport)

    # ── Lazy per-channel caching & invalidation ───────────────────────────

    def _invalidate_viability_cache(self) -> None:
        """Mark Calcein-AM and EthD-1/PI channel renders dirty."""
        self._viab_calcein_dirty = True
        self._viab_pi_dirty = True

    def _recompute_tissue(self):
        """Recompute Voronoi geometry and mark viability renders dirty."""
        super()._recompute_tissue()
        self._invalidate_viability_cache()
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None

    def _invalidate_render_cache(self) -> None:
        """Invalidate all cached renders (e.g. on modality switch)."""
        super()._invalidate_render_cache()
        self._invalidate_viability_cache()
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None

    def _render_for_mode(self, mode):
        """True lazy per-channel rendering: only render the snapped channel.

        Avoids re-rendering all 5 channels (BF, DAPI, membrane, Calcein, PI)
        on every step when only 1 or 2 channels are acquired.
        """
        want_ws = self._voronoi_work_scale()
        last_ws = getattr(self, "_voronoi_last_ws", None)
        if last_ws is not None and last_ws != want_ws:
            self._invalidate_render_cache()

        use_lazy = (
            hasattr(self, "_viab_dead_set")
            and not self.live_pipeline
            and not self.crosstalk
            and not getattr(self, "_spectral_bleed_enabled", False)
        )
        if use_lazy:
            cal_id = getattr(self, "_calcein_mode_id", None)
            pi_id = getattr(self, "_pi_mode_id", None)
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
            if mode == cal_id and cal_id is not None:
                if (getattr(self, "_viab_calcein_dirty", True)
                        or self._extra_channels[cal_id]["image"] is None):
                    self._extra_channels[cal_id]["image"] = self._render_calcein_full()
                    self._viab_calcein_dirty = False
                return self._extra_channels[cal_id]["image"]
            if mode == pi_id and pi_id is not None:
                if (getattr(self, "_viab_pi_dirty", True)
                        or self._extra_channels[pi_id]["image"] is None):
                    self._extra_channels[pi_id]["image"] = self._render_pi_full()
                    self._viab_pi_dirty = False
                return self._extra_channels[pi_id]["image"]
        return super()._render_for_mode(mode)

    # ── Per-cell viability parameters & division hook ─────────────────────

    def _ensure_viability_arrays(self) -> None:
        """Ensure per-cell viability state & appearance arrays match n_cells."""
        n = self.n_cells
        if not hasattr(self, "_viab_death_progress"):
            return
        cur = len(self._viab_death_progress)
        if cur >= n:
            return
        add = n - cur
        self._viab_death_progress = np.concatenate([
            self._viab_death_progress, np.zeros(add, dtype=np.float32)
        ])
        self._viab_dying = np.concatenate([
            self._viab_dying, np.zeros(add, dtype=bool)
        ])

        new_cal_act = np.empty(add, dtype=np.float32)
        new_pi_act = np.empty(add, dtype=np.float32)
        new_shrink = np.empty(add, dtype=np.float32)
        new_frag = np.empty(add, dtype=bool)
        new_blebs = []
        new_susc = np.empty(add, dtype=np.float32)
        new_trans_rate = np.empty(add, dtype=np.float32)

        for k in range(add):
            idx = cur + k
            crng = np.random.default_rng(int(self.seed) * 1009 + idx * 7919 + 37)
            new_cal_act[k] = float(np.clip(crng.lognormal(0.0, 0.24), 0.48, 1.48))
            new_pi_act[k] = float(np.clip(crng.lognormal(0.0, 0.15), 0.72, 1.38))
            # Compact pyknotic condensation matching 20x EthD-1/PI micrographs
            new_shrink[k] = float(crng.uniform(0.58, 0.74))
            is_frag = bool(crng.random() < 0.08)
            new_frag[k] = is_frag
            # Precompute deterministic apoptotic body / micronuclear bleb layout
            blebs = []
            if is_frag:
                # Karyorrhexis: 2-3 tightly clustered condensed chromatin bodies
                n_bodies = int(crng.integers(2, 4))
                base_ang = float(crng.uniform(0.0, 2.0 * np.pi))
                for b_i in range(n_bodies):
                    ang = base_ang + b_i * (2.0 * np.pi / n_bodies) + float(crng.uniform(-0.45, 0.45))
                    dist_f = float(crng.uniform(0.24, 0.54))
                    rad_f = float(crng.uniform(0.46, 0.64))
                    blebs.append((ang, dist_f, rad_f, float(crng.uniform(0.95, 1.18))))
                # Occasional tiny peripheral chromatin speck
                if crng.random() < 0.55:
                    blebs.append((
                        float(crng.uniform(0.0, 2.0 * np.pi)),
                        float(crng.uniform(0.75, 1.15)),
                        float(crng.uniform(0.16, 0.25)),
                        float(crng.uniform(0.75, 1.05)),
                    ))
            elif crng.random() < 0.35:
                # Single pyknotic nucleus + 1-2 tiny eccentric micronuclear bleb dots
                n_specks = int(crng.integers(1, 3))
                for _ in range(n_specks):
                    blebs.append((
                        float(crng.uniform(0.0, 2.0 * np.pi)),
                        float(crng.uniform(0.95, 1.38)),
                        float(crng.uniform(0.14, 0.24)),
                        float(crng.uniform(0.70, 1.00)),
                    ))
            new_blebs.append(blebs)
            new_susc[k] = float(np.clip(crng.lognormal(0.0, 0.32), 0.45, 2.2))
            new_trans_rate[k] = float(crng.uniform(0.19, 0.33))

        self._viab_calcein_activity = np.concatenate([self._viab_calcein_activity, new_cal_act])
        self._viab_pi_activity = np.concatenate([self._viab_pi_activity, new_pi_act])
        self._viab_pyknosis_shrink = np.concatenate([self._viab_pyknosis_shrink, new_shrink])
        self._viab_is_fragmented = np.concatenate([self._viab_is_fragmented, new_frag])
        self._viab_blebs.extend(new_blebs)
        self._viab_susceptibility = np.concatenate([self._viab_susceptibility, new_susc])
        self._viab_trans_rate = np.concatenate([self._viab_trans_rate, new_trans_rate])

    def _viability_on_divide(self, parent_idx: int) -> None:
        """Extend viability arrays when DynamicVoronoiSim appends a daughter cell."""
        self._ensure_viability_arrays()

    # ── Viability staining setup ──────────────────────────────────────────

    def enable_viability_staining(
        self,
        core=None,
        live_fraction: float = 0.85,
        calcein_intensity: float = 130.0,
        pi_intensity: float = 160.0,
        calcein_dead_fraction: float = 0.05,
        rng_seed: int = None,
    ):
        """Add live/dead viability staining (Calcein-AM / EthD-1 / PI).

        Dead cells (fraction = 1 - live_fraction) are randomly selected.
        - Calcein-AM (green, 'calcein-channel'): bright 3D-domed cytoplasmic
          fluorescence in live cells; leaks out smoothly during cell death to
          a faint residual haze in dead cells.
        - EthD-1 / PI (red, 'pi-channel'): excluded from live cells; enters
          compromised membranes to stain pyknotic/fragmented dead nuclei.

        Args:
            core: Optional UniMMCore — registers 'calcein-channel' and 'pi-channel'.
            live_fraction: Fraction of cells that are alive (0-1).
            calcein_intensity: Calcein brightness reference (default 130.0).
            pi_intensity: PI brightness reference (default 160.0).
            calcein_dead_fraction: Residual calcein in dead cells (0-0.2).
            rng_seed: Optional RNG seed for dead cell selection.

        Returns:
            dict with calcein_mode_id, pi_mode_id, dead_cell_indices, n_dead,
            n_alive, actual_live_fraction.
        """
        rng = np.random.default_rng(rng_seed) if rng_seed is not None else self.rng

        n_cells = self.n_cells
        renderable_cells = [
            i for i in range(n_cells)
            if (self._renderable[i] if hasattr(self, "_renderable") else True)
        ]
        n_renderable = len(renderable_cells)
        n_dead = max(0, min(n_renderable, round(n_renderable * (1.0 - live_fraction))))

        # Naturally disperse initial baseline dead cells (blue-noise preference when
        # mostly live) so dead cells scatter organically instead of clumping into puddles.
        if n_dead > 0 and live_fraction >= 0.65 and n_renderable > n_dead * 2:
            chosen: list[int] = []
            order = rng.permutation(n_renderable)
            min_sep = 1.65 * math.sqrt((self.width * self.height) / max(1, n_renderable))
            for rel_i in order:
                if len(chosen) >= n_dead:
                    break
                ci = int(renderable_cells[int(rel_i)])
                cx, cy = float(self.centers[ci, 0]), float(self.centers[ci, 1])
                if all(math.hypot(cx - float(self.centers[cj, 0]), cy - float(self.centers[cj, 1])) >= min_sep for cj in chosen):
                    chosen.append(ci)
            if len(chosen) < n_dead:
                chosen_set = set(chosen)
                for rel_i in order:
                    if len(chosen) >= n_dead:
                        break
                    ci = int(renderable_cells[int(rel_i)])
                    if ci not in chosen_set:
                        chosen.append(ci)
                        chosen_set.add(ci)
            dead_set = set(chosen)
        else:
            dead_indices_rel = rng.choice(n_renderable, size=n_dead, replace=False) if n_dead > 0 else []
            dead_set = set(int(renderable_cells[i]) for i in dead_indices_rel)

        self._viab_dead_set = dead_set
        self._viab_live_fraction = float(live_fraction)
        self._calcein_intensity = float(calcein_intensity)
        self._pi_intensity = float(pi_intensity)
        self._calcein_dead_fraction = float(calcein_dead_fraction)
        self._viab_manual_cytotoxic = False
        self._viab_manual_hazard = 0.0
        self._viab_cytotox_rng = np.random.default_rng(
            (int(rng_seed) if rng_seed is not None else int(self.seed)) + 90210
        )

        # Initialize continuous per-cell death progress & stable visual attributes
        self._viab_death_progress = np.zeros(0, dtype=np.float32)
        self._viab_dying = np.zeros(0, dtype=bool)
        self._viab_calcein_activity = np.zeros(0, dtype=np.float32)
        self._viab_pi_activity = np.zeros(0, dtype=np.float32)
        self._viab_pyknosis_shrink = np.zeros(0, dtype=np.float32)
        self._viab_is_fragmented = np.zeros(0, dtype=bool)
        self._viab_blebs = []
        self._viab_susceptibility = np.zeros(0, dtype=np.float32)
        self._viab_trans_rate = np.zeros(0, dtype=np.float32)
        self._ensure_viability_arrays()

        for idx in dead_set:
            if idx < len(self._viab_death_progress):
                self._viab_death_progress[idx] = 1.0
                self._viab_dying[idx] = True

        # Render initial channel buffers
        calcein_img = self._render_calcein_full()
        pi_img = self._render_pi_full()
        self._viab_calcein_dirty = False
        self._viab_pi_dirty = False

        # Register (or update in-place on reset_sample) both extra channels
        if (hasattr(self, "_calcein_mode_id")
                and self._calcein_mode_id in self._extra_channels):
            calcein_mode_id = self._calcein_mode_id
            self._extra_channels[calcein_mode_id]["image"] = calcein_img
        else:
            calcein_mode_id = self.add_channel(
                "calcein", calcein_img,
                filter_label="TagGFP2(483/506)", led_label="BLUE",
            )
            self._calcein_mode_id = calcein_mode_id

        if (hasattr(self, "_pi_mode_id")
                and self._pi_mode_id in self._extra_channels):
            pi_mode_id = self._pi_mode_id
            self._extra_channels[pi_mode_id]["image"] = pi_img
        else:
            pi_mode_id = self.add_channel(
                "pi", pi_img,
                filter_label="mCherry(587/610)", led_label="GREEN",
            )
            self._pi_mode_id = pi_mode_id

        if core is not None:
            core.defineConfig("Channel", "calcein-channel",
                              "LED", "Label", "BLUE")
            core.defineConfig("Channel", "calcein-channel",
                              "Filter Wheel", "Label", "TagGFP2(483/506)")
            core.defineConfig("Channel", "pi-channel",
                              "LED", "Label", "GREEN")
            core.defineConfig("Channel", "pi-channel",
                              "Filter Wheel", "Label", "mCherry(587/610)")

        self._render_hooks[self._calcein_mode_id] = self._render_calcein_full
        self._render_hooks[self._pi_mode_id] = self._render_pi_full

        if self._viability_on_divide not in self._divide_hooks:
            self._divide_hooks.append(self._viability_on_divide)

        # Declare FPbase fluorophores for modular MicroscopeRig spectral mixing
        self._sample_fluorophores = [
            SampleFluorophore("calcein", self._calcein_mode_id, "Calcein", relative_brightness=1.35),
            SampleFluorophore("pi", self._pi_mode_id, "PI", relative_brightness=1.50),
        ]
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None

        return {
            "calcein_mode_id": calcein_mode_id,
            "pi_mode_id": pi_mode_id,
            "dead_cell_indices": sorted(dead_set),
            "n_dead": n_dead,
            "n_alive": n_renderable - n_dead,
            "actual_live_fraction": (n_renderable - n_dead) / max(1, n_renderable),
        }

    def on_mount(self, rig) -> None:
        """Auto-enable Calcein-AM / PI viability staining when mounted on a MicroscopeRig."""
        if getattr(self, "_calcein_mode_id", None) is None:
            kw = getattr(self, "_viab_init_kwargs", None) or {}
            self.enable_viability_staining(
                core=None,
                live_fraction=kw.get("live_fraction", 0.85),
                calcein_intensity=130.0,
                pi_intensity=160.0,
                calcein_dead_fraction=0.05,
                rng_seed=kw.get("rng_seed", int(self.seed) + 1000),
            )

    def reset_sample(self, seed_override=None):
        """Re-roll dead-cell selection to restore a fresh baseline well."""
        kw = getattr(self, "_viab_init_kwargs", None) or {}
        rng_seed = (
            int(seed_override) + 1000
            if seed_override is not None
            else kw.get("rng_seed", int(self.seed) + 1000)
        )
        self.enable_viability_staining(
            core=None,
            live_fraction=getattr(self, "_viab_live_fraction", kw.get("live_fraction", 0.85)),
            calcein_intensity=getattr(self, "_calcein_intensity", 130.0),
            pi_intensity=getattr(self, "_pi_intensity", 160.0),
            calcein_dead_fraction=getattr(self, "_calcein_dead_fraction", 0.05),
            rng_seed=rng_seed,
        )
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean un-noised float32 viewport photon field for Calcein-AM / PI modes."""
        cal_id = getattr(self, "_calcein_mode_id", None)
        pi_id = getattr(self, "_pi_mode_id", None)
        if mode_id is not None and mode_id in (cal_id, pi_id):
            full = self._render_for_mode(mode_id)
            saved_mode = self.mode
            try:
                self.mode = mode_id
                vp = self._crop_fov(full)
            finally:
                self.mode = saved_mode
            if vp.ndim == 3:
                vp = vp[:, :, 0]
            if mode_id == cal_id:
                gain = float(getattr(self, "_calcein_intensity", 130.0)) / 130.0
                floor = 2.5 * min(gain, 1.5)
            else:
                gain = float(getattr(self, "_pi_intensity", 160.0)) / 160.0
                floor = 2.0 * min(gain, 1.5)
            return np.maximum(vp.astype(np.float32) - np.float32(floor), np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    def _augment_transmitted_fields_full(
        self,
        opd: np.ndarray,
        absorb: np.ndarray,
        scatter: np.ndarray,
        tx_scale: int,
    ) -> None:
        """Physically differentiate dead/lysed cells from plump live cells in transmitted optics:
        - Flattened lysed cytoplasm with lower OPD & coarse granular debris
        - Condensed pyknotic / karyorrhectic dark high-absorb, high-scatter nuclei
        """
        if not hasattr(self, "_viab_death_progress"):
            return
        self._ensure_viability_arrays()
        n = self.n_cells
        progress = self._viab_death_progress[:n]
        dead_mask = progress > 0.05
        if not np.any(dead_mask):
            return

        h, w = opd.shape
        s = float(tx_scale)
        renderable = getattr(self, "_renderable", None)
        polys = getattr(self, "render_polygons", None)
        if polys is None or len(polys) < n:
            polys = self.cell_polygons

        # 1. Flattened lysed cytoplasm + granular lysis debris inside dead cells
        dead_polys = []
        dead_vals = []
        for i in np.flatnonzero(dead_mask):
            if renderable is not None and not renderable[i]:
                continue
            poly = polys[i]
            if len(poly) < 3:
                continue
            dead_polys.append(np.rint(poly * s).astype(np.int32))
            dead_vals.append(float(np.clip(progress[i], 0.0, 1.0)))

        if dead_polys:
            dc_u8 = np.zeros((h, w), dtype=np.uint8)
            _paint_quantized(dc_u8, dead_polys, np.asarray(dead_vals, dtype=np.float32), bins=24)
            dead_cyto = _fast_blur(dc_u8.astype(np.float32) * (1.0 / 255.0), 0.90 * s)

            # Collapse plump 3D cytoplasmic OPD dome on lysed dead cells
            opd *= (np.float32(1.0) - np.float32(0.56) * dead_cyto)

            # Granular intracellular lysis debris (visible in Phase, DIC, and Darkfield)
            tiles = _get_texture_tiles(tx_scale)
            tile_n = tiles["n"]
            cyto_fine = _tile_full(tiles["cyto_fine"], tile_n, h, w, ox=int(self.seed * 37), oy=int(self.seed * 19))
            debris = np.clip(cyto_fine - np.float32(0.48), np.float32(0.0), np.float32(2.0)) * dead_cyto
            opd += np.float32(0.12) * debris
            absorb += np.float32(0.11) * debris
            scatter += np.float32(0.52) * debris

        # 2. Condensed pyknotic & karyorrhectic dark nuclei
        nuc_idxs, nuc_centers_int, nuc_radii_int, nuc_polys_int = (
            self._build_nucleus_geometry(renderable=renderable, positive_mask=dead_mask)
        )
        if len(nuc_idxs) == 0:
            return

        ratio = s / float(self.internal_scale)
        nc_w = nuc_centers_int * ratio
        nr_w = nuc_radii_int * ratio
        np_w = nuc_polys_int * ratio

        pyk_polys = []
        pyk_vals = []
        for j, idx in enumerate(nuc_idxs):
            p = float(np.clip(progress[idx], 0.0, 1.0))
            if p <= 0.05:
                continue
            c = nc_w[j]
            r = float(nr_w[j])
            poly_f = np_w[j]
            shrink_target = float(self._viab_pyknosis_shrink[idx])
            shrink = 1.0 - p * (1.0 - shrink_target)

            is_frag = bool(self._viab_is_fragmented[idx]) and p >= 0.65
            blebs = self._viab_blebs[idx]
            if is_frag and blebs:
                frag_blend = min(1.0, (p - 0.65) / 0.25)
                asp = float(self._nuc_aspect[idx])
                ori = float(self._nuc_orient[idx])
                co, so = np.cos(ori), np.sin(ori)
                for ang, dist_f, rad_f, _ in blebs:
                    lx = dist_f * r * asp * np.cos(ang) * (0.4 + 0.6 * frag_blend)
                    ly = dist_f * r * np.sin(ang) * (0.4 + 0.6 * frag_blend)
                    bc = np.array([c[0] + lx * co - ly * so, c[1] + lx * so + ly * co], dtype=np.float32)
                    b_poly = bc[None, :] + rad_f * (poly_f - c[None, :])
                    pyk_polys.append(np.rint(b_poly).astype(np.int32))
                    pyk_vals.append(p)
            else:
                shrunk = c[None, :] + shrink * (poly_f - c[None, :])
                pyk_polys.append(np.rint(shrunk).astype(np.int32))
                pyk_vals.append(p)

        if pyk_polys:
            pv = np.asarray(pyk_vals, dtype=np.float32)
            pyk_u8 = np.zeros((h, w), dtype=np.uint8)
            _paint_quantized(pyk_u8, pyk_polys, pv, bins=24)
            pyk_f = _fast_blur(pyk_u8.astype(np.float32) * (1.0 / 255.0), 0.55 * s)

            rim_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.polylines(
                rim_u8, pyk_polys, True, 255,
                thickness=max(1, int(round(0.85 * s))), lineType=cv2.LINE_AA,
            )
            pyk_rim = _fast_blur(rim_u8.astype(np.float32) * (1.0 / 255.0), 0.50 * s)

            opd += np.float32(0.54) * pyk_f
            absorb += np.float32(0.38) * pyk_f
            scatter += np.float32(0.68) * pyk_f + np.float32(0.52) * pyk_rim

    def _render_bf_full(self) -> np.ndarray:
        """Render phase-contrast monolayer with authentic dead-cell morphology.

        Dead/dying cells show flattened/pale lysed cytoplasm, coarse lysis
        granularity, condensed phase-dark pyknotic/karyorrhectic nuclei, and
        a subtle refractile phase-bright rim — making viability visually
        readable in phase-contrast just as in real mammalian cell culture.
        """
        bf = super()._render_bf_full()
        if not hasattr(self, "_viab_death_progress"):
            return bf
        self._ensure_viability_arrays()
        n = self.n_cells
        progress = self._viab_death_progress[:n]
        dead_mask = progress > 0.08
        if not np.any(dead_mask):
            return bf

        is_bgr = bf.ndim == 3
        gray_u8 = bf[:, :, 0] if is_bgr else bf
        h_full, w_full = gray_u8.shape
        ws_int, ws, wh, ww = self._work_resolution()
        s = float(ws)

        renderable = getattr(self, "_renderable", None)
        polys = getattr(self, "render_polygons", None)
        if polys is None or len(polys) < n:
            polys = self.cell_polygons

        dead_polys = []
        dead_vals = []
        for i in np.flatnonzero(dead_mask):
            if renderable is not None and not renderable[i]:
                continue
            poly = polys[i]
            if len(poly) < 3:
                continue
            dead_polys.append(np.rint(poly * s).astype(np.int32))
            dead_vals.append(float(np.clip(progress[i], 0.0, 1.0)))

        if not dead_polys:
            return bf

        dc_u8 = np.zeros((wh, ww), dtype=np.uint8)
        _paint_quantized(dc_u8, dead_polys, np.asarray(dead_vals, dtype=np.float32), bins=24)
        dead_cyto = _fast_blur(dc_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.90 * s)

        tiles = _get_texture_tiles(ws_int)
        tile_n = tiles["n"]
        cyto_fine = _tile_full(tiles["cyto_fine"], tile_n, wh, ww, ox=int(self.seed * 37), oy=int(self.seed * 19))

        # Subtle cytoplasmic flattening (slightly paler/lower contrast) + coarse dark lysis debris
        delta = np.float32(2.5) * dead_cyto
        debris_dark = np.clip(cyto_fine - np.float32(0.45), np.float32(0.0), np.float32(2.0)) * dead_cyto
        debris_bright = np.clip(-cyto_fine - np.float32(1.25), np.float32(0.0), np.float32(2.0)) * dead_cyto
        delta -= np.float32(15.0) * debris_dark
        delta += np.float32(8.0) * debris_bright

        # Condensed phase-dark pyknotic nuclei with delicate bright halo
        nuc_idxs, nuc_centers_int, nuc_radii_int, nuc_polys_int = (
            self._build_nucleus_geometry(renderable=renderable, positive_mask=dead_mask)
        )
        if len(nuc_idxs) > 0:
            ratio = s / float(self.internal_scale)
            nc_w = nuc_centers_int * ratio
            np_w = nuc_polys_int * ratio
            pyk_polys = []
            pyk_vals = []
            for j, idx in enumerate(nuc_idxs):
                p = float(np.clip(progress[idx], 0.0, 1.0))
                if p <= 0.08:
                    continue
                c = nc_w[j]
                shrink_target = float(self._viab_pyknosis_shrink[idx])
                shrink = 1.0 - p * (1.0 - shrink_target)
                shrunk = c[None, :] + shrink * (np_w[j] - c[None, :])
                pyk_polys.append(np.rint(shrunk).astype(np.int32))
                pyk_vals.append(p)
            if pyk_polys:
                pyk_u8 = np.zeros((wh, ww), dtype=np.uint8)
                _paint_quantized(pyk_u8, pyk_polys, np.asarray(pyk_vals, dtype=np.float32), bins=24)
                pyk_f = _fast_blur(pyk_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.55 * s)
                pyk_halo = np.maximum(_fast_blur(pyk_f, 1.35 * s) - pyk_f, np.float32(0.0))
                delta -= np.float32(34.0) * pyk_f
                delta += np.float32(26.0) * pyk_halo

        if (wh, ww) != (h_full, w_full):
            delta_full = cv2.resize(delta, (w_full, h_full), interpolation=cv2.INTER_LINEAR)
        else:
            delta_full = delta

        out_u8 = np.clip(gray_u8.astype(np.float32) + delta_full, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(out_u8, cv2.COLOR_GRAY2BGR) if is_bgr else out_u8

    # ── Smooth cytotoxicity dynamics (Temperature >= 45 C, Perfusion) ─────

    def set_cytotoxic_drug(self, active: bool, hazard_rate: float = 0.08) -> None:
        """Programmatically toggle cytotoxic drug exposure."""
        self._viab_manual_cytotoxic = bool(active)
        self._viab_manual_hazard = float(hazard_rate) if active else 0.0

    def _compute_cytotoxic_hazard(self) -> float:
        """Compute instantaneous per-cell death initiation hazard (1 / sim-s).

        Combines:
          - Thermal cytotoxicity when Temperature >= 45 C
          - Cytotoxic perfusion when Perfusion is Drug / Drug_B (states 4/5)
            or Fluidics is drug_A / drug_B
          - Optional programmatic cytotoxic trigger via `set_cytotoxic_drug`
        """
        hazard = 0.0

        # 1. Thermal shock (Temperature >= 45 C)
        temp = self._get_temperature()
        if temp >= 45.0:
            # Smoothly escalates with heat excess: 0.045/s at 45 C, ~0.27/s at 50 C
            hazard += 0.045 * (temp - 44.0)

        # 2. Cytotoxic perfusion drug
        perf = self.state_devices.get("Perfusion", {})
        if isinstance(perf, dict):
            p_label = str(perf.get("label") or perf.get("Label") or "")
            p_state = str(perf.get("state", "0"))
            if p_state in ("4", "5") or p_label.lower() in ("drug", "drug_b", "cytotoxic"):
                hazard += 0.085

        # 3. Fluidics cytotoxic reagent (after dead-volume arrival)
        fl = self.state_devices.get("Fluidics", {})
        if isinstance(fl, dict):
            f_label = str(fl.get("label") or fl.get("Label") or "buffer")
            if f_label in ("drug_A", "drug_B"):
                arrived = float(getattr(self, "_fluidics_arrived_at", 0.0))
                if self._time >= arrived:
                    hazard += 0.085

        # 4. Programmatic override
        if getattr(self, "_viab_manual_cytotoxic", False):
            hazard += float(getattr(self, "_viab_manual_hazard", 0.08))

        return hazard

    def _step_viability(self, raw_dt: float) -> None:
        """Advance smooth dt-scaled cytotoxicity and membrane permeabilization."""
        if not hasattr(self, "_viab_death_progress") or raw_dt <= 0.0:
            return
        self._ensure_viability_arrays()

        n = self.n_cells
        renderable = getattr(self, "_renderable", None)
        hazard = self._compute_cytotoxic_hazard()
        changed = False

        # 1. Stochastic death initiation under cytotoxic insult (dt-invariant Poisson hazard)
        if hazard > 0.0:
            rng = getattr(self, "_viab_cytotox_rng", self.rng)
            eligible = ~self._viab_dying[:n]
            if renderable is not None:
                eligible &= np.asarray(renderable[:n], dtype=bool)
            cand = np.flatnonzero(eligible)
            if len(cand) > 0:
                p_init = 1.0 - np.exp(-hazard * self._viab_susceptibility[cand] * raw_dt)
                hits = rng.random(len(cand)) < p_init
                if np.any(hits):
                    newly_dying = cand[hits]
                    self._viab_dying[newly_dying] = True
                    # Start just above 0 so the very first step begins smooth leakage
                    self._viab_death_progress[newly_dying] = np.maximum(
                        self._viab_death_progress[newly_dying], 0.02
                    )
                    changed = True

        # 2. Smooth membrane permeabilization progress for all committed dying cells
        in_transition = self._viab_dying[:n] & (self._viab_death_progress[:n] < 1.0)
        if np.any(in_transition):
            t_idx = np.flatnonzero(in_transition)
            self._viab_death_progress[t_idx] = np.minimum(
                1.0,
                self._viab_death_progress[t_idx] + self._viab_trans_rate[t_idx] * raw_dt,
            )
            changed = True

        if changed:
            # Synchronize _viab_dead_set once cells cross the 50% permeabilization mark
            dead_mask = self._viab_death_progress[:n] >= 0.5
            if renderable is not None:
                dead_mask &= np.asarray(renderable[:n], dtype=bool)
            self._viab_dead_set = set(int(i) for i in np.flatnonzero(dead_mask))
            self._invalidate_viability_cache()
            self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
            self._tx_fields_cache = None

    def step(self, dt: float = 1.0):
        """Advance tissue dynamics and smooth dt-scaled viability transitions."""
        if getattr(self, "_fluidics_fixed", False):
            self._time += dt
            return
        super().step(dt=dt)
        self._step_viability(float(dt))

    def step_autonomous(self, dt: float = 1.0):
        """Advance background dynamics and smooth dt-scaled viability transitions."""
        if getattr(self, "_fluidics_fixed", False):
            self._time += dt
            return
        super().step_autonomous(dt=dt)
        self._step_viability(float(dt))

    # ── Shared fast periodic texture sampler at working resolution ────────

    def _sample_tile_scaled(
        self,
        tile2x: np.ndarray,
        tile_n: int,
        wh: int,
        ww: int,
        idxs: np.ndarray,
        polys_list: list,
        anchors: np.ndarray,
    ) -> np.ndarray:
        """Anchor a periodic noise tile per cell/nucleus on a (wh, ww) canvas."""
        tex = np.zeros((wh, ww), dtype=np.float32)
        for idx, pts, anc in zip(idxs, polys_list, anchors):
            if len(pts) < 3:
                continue
            x0 = max(0, int(pts[:, 0].min()) - 1)
            y0 = max(0, int(pts[:, 1].min()) - 1)
            x1 = min(ww, int(pts[:, 0].max()) + 2)
            y1 = min(wh, int(pts[:, 1].max()) + 2)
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

    def _work_resolution(self) -> tuple[int, float, int, int]:
        """Choose crisp working scale matched to active objective (1x at 10x, 2x at 20x+)."""
        ws_int = max(1, min(int(self._voronoi_work_scale()), 2))
        ws = float(ws_int)
        wh = self.height * ws_int
        ww = self.width * ws_int
        return ws_int, ws, wh, ww

    def _finish_channel_bgr(self, img_f: np.ndarray) -> np.ndarray:
        """Clamp float32 working canvas, upsample to internal scale, return BGR."""
        img_u8 = np.clip(img_f, 0.0, 255.0).astype(np.uint8)
        H, W = self._ih, self._iw
        if img_u8.shape[0] != H or img_u8.shape[1] != W:
            img_u8 = cv2.resize(img_u8, (W, H), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)

    # ── Photorealistic Calcein-AM (live green cytoplasm) renderer ─────────

    def _render_calcein_full(self) -> np.ndarray:
        """Render Calcein-AM channel: organic 3D-domed live epithelial cytoplasm.

        Visual hallmarks matched to real mammalian Live/Dead micrographs:
          - Uses VoronoiSim's organically warped `render_polygons` (flush with
            phase-contrast cell walls, zero straight Voronoi edges).
          - True 3D cytoplasmic thickness dome via Euclidean distance transform
            from curved intercellular boundaries + eccentric perinuclear cushion
            centered on each cell's actual nucleus (`_build_nucleus_geometry`).
          - Soft, narrow dark intercellular junction clefts separating adjacent
            live cobblestone cells.
          - Subtle nuclear modulation (translucent oval slightly softer than the
            bright surrounding perinuclear collar, never a hard black cutout).
          - Per-cell anchored cytoplasmic + vesicular micro-granularity via
            cached periodic Fourier tiles.
          - Natural lognormal cell-to-cell esterase heterogeneity.
          - Smooth Calcein leakage during cytotoxic dying transition.
          - Two-scale widefield optical bloom (fast pyramid blur).
        """
        H, W = self._ih, self._iw
        if not hasattr(self, "_viab_dead_set"):
            return np.zeros((H, W, 3), dtype=np.uint8)

        self._ensure_cell_looks()
        self._ensure_viability_arrays()

        ws_int, ws, wh, ww = self._work_resolution()
        tiles = _get_texture_tiles(ws_int)
        tile_n = tiles["n"]

        renderable = getattr(self, "_renderable", None)
        polys = getattr(self, "render_polygons", None)
        if polys is None or len(polys) < self.n_cells:
            polys = self.cell_polygons

        n = self.n_cells
        progress = self._viab_death_progress[:n]
        dead_frac = float(self._calcein_dead_fraction)
        # Smooth cytoplasmic Calcein retention curve as membrane permeabilizes
        calcein_ret = dead_frac + (1.0 - dead_frac) * np.power(
            np.clip(1.0 - progress, 0.0, 1.0), 1.35
        )
        # Scale proportionally to configured calcein_intensity (calibrated at 130)
        gain = float(self._calcein_intensity) / 130.0

        all_polys = []
        all_idxs = []
        all_anchors = []
        live_polys = []
        live_vals = []
        dead_polys = []
        dead_vals = []

        for i in range(n):
            if renderable is not None and not renderable[i]:
                continue
            poly = polys[i]
            if len(poly) < 3:
                continue
            pts_i = np.rint(poly * ws).astype(np.int32)
            all_polys.append(pts_i)
            all_idxs.append(i)
            all_anchors.append(self.cell_centroids[i] * ws)

            ret = float(calcein_ret[i])
            act = float(self._viab_calcein_activity[i])
            if progress[i] >= 0.99:
                # Fully dead cell: very faint residual esterase / autofluorescence haze
                dead_polys.append(pts_i)
                dead_vals.append(min(1.0, ret * act))
            else:
                # Live or actively dying cell
                live_polys.append(pts_i)
                live_vals.append(ret * act)

        # Near-black epifluorescence media baseline (scales linearly with exposure)
        img = np.full((wh, ww), 2.5 * min(gain, 1.5), dtype=np.float32)

        if not all_polys:
            return self._finish_channel_bgr(img)

        # 1. Curved cell mask + Euclidean distance transform for smooth 3D edge dome
        mask_u8 = np.zeros((wh, ww), dtype=np.uint8)
        cv2.fillPoly(mask_u8, all_polys, 255, lineType=cv2.LINE_AA)

        # Carve delicate thin intercellular junction seams before distance transform so
        # every individual cobblestone cell gets its own organic pillowed margin
        cleft_u8 = np.zeros((wh, ww), dtype=np.uint8)
        seam_t = max(1, int(round(0.45 * ws)))
        cv2.polylines(cleft_u8, all_polys, True, 255, thickness=seam_t, lineType=cv2.LINE_AA)

        # Keep outer frame borders flush (avoid artificial dark border vignette)
        b = max(3, int(round(2.4 * ws)))
        cleft_u8[:b, :] = 0
        cleft_u8[-b:, :] = 0
        cleft_u8[:, :b] = 0
        cleft_u8[:, -b:] = 0

        inner_u8 = mask_u8.copy()
        inner_u8[cleft_u8 > 0] = 0
        # Replicate-pad before distanceTransform so cells touching frame edges
        # do not artificially darken along the 4 image borders
        dt_pad = max(16, int(round(18.0 * ws)))
        inner_pad = cv2.copyMakeBorder(
            inner_u8, dt_pad, dt_pad, dt_pad, dt_pad, cv2.BORDER_REPLICATE
        )
        dist_px = cv2.distanceTransform(inner_pad, cv2.DIST_L2, 3)[
            dt_pad:dt_pad + wh, dt_pad:dt_pad + ww
        ]

        # Characteristic cell radius at working scale
        mean_area = float(np.mean(self.cell_areas[:n])) if len(self.cell_areas) >= n else 4000.0
        avg_r_w = max(8.0, math.sqrt(mean_area / math.pi)) * ws

        # Smooth pillowed 3D optical thickness profile from cell margin to interior:
        # 0 at junction cleft, rises cleanly into tight polygonal cytoplasm
        u_dist = dist_px * np.float32(1.0 / (0.28 * avg_r_w))
        np.tanh(u_dist, out=u_dist)
        edge_dome = np.power(u_dist, np.float32(0.58))
        edge_dome = _fast_blur(edge_dome, 0.45 * ws)

        # Organically morphing narrow intercellular cleft attenuation
        sim_t = float(getattr(self, "_time", 0.0))
        ox_s = ws / float(max(1, min(int(self.internal_scale), 2)))
        mem_tex = _sample_morphing_tile(
            tiles["membrane"],
            tiles["membrane_b"],
            tiles["phase"],
            tile_n, wh, ww, sim_t,
            vel_a=(0.30 * ws, -0.22 * ws),
            vel_b=(-0.25 * ws, 0.28 * ws),
            omega=0.42,
            phase_amp=1.25,
            ox=int(round(self.seed * 19 * ox_s)),
            oy=int(round(self.seed * 23 * ox_s)),
        )
        cleft_mod = np.clip(0.80 + 0.28 * mem_tex, 0.48, 1.22)
        cleft_soft = _fast_blur(cleft_u8.astype(np.float32) * (1.0 / 255.0), 0.38 * ws)

        # 2. Per-cell esterase intensity, death-progress, and independent morphing phase maps
        cell_int = np.zeros((wh, ww), dtype=np.float32)
        if live_polys:
            lv = np.asarray(live_vals, dtype=np.float32)
            vmax = max(1.0, float(lv.max()))
            q_u8 = np.zeros((wh, ww), dtype=np.uint8)
            _paint_quantized(q_u8, live_polys, lv / vmax, bins=48)
            cell_int = q_u8.astype(np.float32) * (vmax / 255.0)
            # In a dense epithelial monolayer, dying/dead cells shrink and extrude
            # apically while neighboring live cells spread underneath/around them,
            # leaving only a compact dark pocket right around the pyknotic PI nucleus
            # instead of giant polygonal black cutouts.
            if dead_polys:
                dead_mask_u8 = np.zeros((wh, ww), dtype=np.uint8)
                cv2.fillPoly(dead_mask_u8, dead_polys, 255, lineType=cv2.LINE_AA)
                # Propagate nearest live-cell cytoplasm softly into outer dead-cell skirt
                live_mask_u8 = (cell_int > 0.02).astype(np.uint8) * 255
                if np.any(live_mask_u8):
                    # Iterative morphological dilation fills dead skirt with neighbor intensity
                    encroach = cell_int.copy()
                    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(4.5 * ws)) | 1),) * 2)
                    for _ in range(3):
                        dil = cv2.dilate(encroach, ker)
                        empty = encroach <= 0.02
                        encroach[empty] = dil[empty]
                    encroach = _fast_blur(encroach, 1.1 * ws)
                    # Carve a compact dark pocket (~1.55x nuclear radius) strictly around
                    # each dead cell's pyknotic nucleus so dead nuclei stay dark in Calcein
                    # while eliminating oversized black polygon holes.
                    pocket_u8 = np.zeros((wh, ww), dtype=np.uint8)
                    for i_d in range(n):
                        if progress[i_d] >= 0.99 and (renderable is None or renderable[i_d]):
                            ncx, ncy = self._nuc_center(i_d)
                            pr = max(2.0, float(self.nucleus_radii[i_d]) * 1.48) * ws
                            cv2.circle(
                                pocket_u8,
                                (int(round(ncx * ws)), int(round(ncy * ws))),
                                max(2, int(round(pr))),
                                255, -1, lineType=cv2.LINE_AA,
                            )
                    pocket_f = _fast_blur(pocket_u8.astype(np.float32) * np.float32(1.0 / 255.0), 1.3 * ws)
                    keep_encroach = np.clip(np.float32(1.0) - np.float32(1.08) * pocket_f, np.float32(0.0), np.float32(1.0))
                    in_dead = dead_mask_u8 > 0
                    # Neighbor skirt has slightly dimmer edge shading (~0.82) for organic depth
                    cell_int[in_dead] = np.maximum(
                        cell_int[in_dead],
                        encroach[in_dead] * keep_encroach[in_dead] * np.float32(0.84),
                    )

        # Faint dead-cell residual haze (so dead territories aren't flat digital zero)
        dead_haze = np.zeros((wh, ww), dtype=np.float32)
        if dead_polys:
            dv = np.asarray(dead_vals, dtype=np.float32)
            dv_max = max(0.05, float(dv.max()))
            dq_u8 = np.zeros((wh, ww), dtype=np.uint8)
            _paint_quantized(dq_u8, dead_polys, dv / dv_max, bins=16)
            dead_haze = dq_u8.astype(np.float32) * (dv_max / 255.0)

        # Per-cell independent phase map (ensures adjacent cells morph out of phase
        # with zero rigid integer-pixel sliding) + smooth death-progress map
        idx_arr = np.asarray(all_idxs, dtype=np.int32)
        phase_u8 = np.zeros((wh, ww), dtype=np.uint8)
        _paint_quantized(phase_u8, all_polys, self._cell_tex_off[idx_arr, 0], bins=32)
        cell_phase = phase_u8.astype(np.float32) * (2.0 * np.pi / 255.0)

        prog_vals = np.clip(progress[idx_arr], 0.0, 1.0).astype(np.float32)
        has_dying = float(prog_vals.max()) > 0.01
        if has_dying:
            prog_u8 = np.zeros((wh, ww), dtype=np.uint8)
            _paint_quantized(prog_u8, all_polys, prog_vals, bins=32)
            prog_map = _fast_blur(prog_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.75 * ws)
        else:
            prog_map = None

        # 3. Exact eccentric nucleus geometry (shared with phase-contrast & DAPI!)
        nuc_idxs, nuc_centers_int, nuc_radii_int, nuc_polys_int = (
            self._build_nucleus_geometry(renderable=renderable)
        )
        scale_ratio = ws / float(self.internal_scale)
        peri_dome = np.zeros((wh, ww), dtype=np.float32)
        peri_ring = np.zeros((wh, ww), dtype=np.float32)
        nuc_field = np.zeros((wh, ww), dtype=np.float32)
        nucleoli_w = np.zeros((wh, ww), dtype=np.float32)

        if len(nuc_idxs) > 0:
            nc_w = nuc_centers_int * scale_ratio
            np_w = nuc_polys_int * scale_ratio
            nr_w = nuc_radii_int * scale_ratio

            # Only build bright perinuclear cushions for live/dying cells
            live_n_mask = progress[nuc_idxs] < 0.99
            if np.any(live_n_mask):
                l_polys = np_w[live_n_mask]
                l_centers = nc_w[live_n_mask]
                l_idxs = nuc_idxs[live_n_mask]
                l_radii = nr_w[live_n_mask]

                # Perinuclear apical dome (1.75x nuclear footprint, soft wide Gaussian)
                peri_outer_i = [
                    np.rint(c[None, :] + 1.78 * (p - c[None, :])).astype(np.int32)
                    for p, c in zip(l_polys, l_centers)
                ]
                peri_mid_i = [
                    np.rint(c[None, :] + 1.28 * (p - c[None, :])).astype(np.int32)
                    for p, c in zip(l_polys, l_centers)
                ]
                pd_u8 = np.zeros((wh, ww), dtype=np.uint8)
                cv2.fillPoly(pd_u8, peri_outer_i, 150, lineType=cv2.LINE_AA)
                cv2.fillPoly(pd_u8, peri_mid_i, 255, lineType=cv2.LINE_AA)
                peri_dome = _fast_blur(pd_u8.astype(np.float32) * (1.0 / 255.0), 3.6 * ws)

                # Nuclear interior footprint
                nuc_i = [np.rint(p).astype(np.int32) for p in l_polys]
                nuc_inner_i = [
                    np.rint(c[None, :] + 0.65 * (p - c[None, :])).astype(np.int32)
                    for p, c in zip(l_polys, l_centers)
                ]
                nm_u8 = np.zeros((wh, ww), dtype=np.uint8)
                cv2.fillPoly(nm_u8, nuc_i, 195, lineType=cv2.LINE_AA)
                cv2.fillPoly(nm_u8, nuc_inner_i, 255, lineType=cv2.LINE_AA)
                nuc_field = _fast_blur(nm_u8.astype(np.float32) * (1.0 / 255.0), 0.95 * ws)
                np.minimum(nuc_field, 1.0, out=nuc_field)

                # Luminous perinuclear organelle collar (delicate ring around nuclear envelope)
                collar_u8 = np.zeros((wh, ww), dtype=np.uint8)
                collar_t = max(1, int(round(1.55 * ws)))
                collar_polys = [
                    np.rint(c[None, :] + 1.12 * (p - c[None, :])).astype(np.int32)
                    for p, c in zip(l_polys, l_centers)
                ]
                cv2.polylines(collar_u8, collar_polys, True, 255,
                              thickness=collar_t, lineType=cv2.LINE_AA)
                peri_ring = _fast_blur(collar_u8.astype(np.float32) * (1.0 / 255.0), 1.05 * ws)

                # Subtle irregular dark nucleolar hints inside live nuclei (matches BF/DAPI!)
                nuc_dot_u8 = np.zeros((wh, ww), dtype=np.uint8)
                meta_all = getattr(self, "_cell_nucleoli_meta", [])
                n_meta = len(meta_all)
                cos_f, sin_f, sqrt_f = math.cos, math.sin, math.sqrt
                for idx, (ncx, ncy), r_i in zip(l_idxs, l_centers, l_radii):
                    idx_i = int(idx)
                    asp = float(self._nuc_aspect[idx_i])
                    ori = float(self._nuc_orient[idx_i])
                    co, so = cos_f(ori), sin_f(ori)
                    r_f = float(r_i)
                    cx_f, cy_f = float(ncx), float(ncy)
                    meta_i = meta_all[idx_i] if idx_i < n_meta else None
                    for ni, (ang, dist_f, rad_f) in enumerate(self._cell_nucleoli[idx_i]):
                        nr_dot = rad_f * r_f
                        if nr_dot < 0.6:
                            continue
                        lx = dist_f * r_f * asp * cos_f(ang)
                        ly = dist_f * r_f * sin_f(ang)
                        px = cx_f + lx * co - ly * so
                        py = cy_f + lx * so + ly * co
                        if meta_i is not None and ni < len(meta_i):
                            e_asp, e_deg, dens = meta_i[ni]
                        else:
                            e_asp, e_deg, dens = 1.22, 25.0 * ni, 0.85
                        sq_a = sqrt_f(e_asp)
                        ax_maj = max(1, int(round(nr_dot * sq_a * 4.0)))
                        ax_min = max(1, int(round((nr_dot / sq_a) * 4.0)))
                        val = int(round(dens * 255.0))
                        if val < 60:
                            val = 60
                        elif val > 255:
                            val = 255
                        cv2.ellipse(
                            nuc_dot_u8,
                            (int(round(px * 4.0)), int(round(py * 4.0))),
                            (ax_maj, ax_min),
                            float(e_deg), 0.0, 360.0,
                            val, -1, lineType=cv2.LINE_AA, shift=2,
                        )
                nucleoli_w = _fast_blur(nuc_dot_u8.astype(np.float32) * np.float32(1.0 / 255.0), 0.55 * ws)

        # 4. Locally morphing intracellular cytoplasmic & vesicular granularity
        #    Sub-pixel smooth opposing-flow phase mixing gives organic local
        #    remodeling inside every cell with zero rigid whole-cell jitter.
        cyto_med = _sample_morphing_tile(
            tiles["cyto_med"],
            tiles["cyto_med_b"],
            tiles["phase"],
            tile_n, wh, ww, sim_t,
            vel_a=(0.55 * ws, 0.32 * ws),
            vel_b=(-0.42 * ws, 0.48 * ws),
            omega=0.55,
            phase_amp=1.55,
            ox=int(round(self.seed * 11 * ox_s)),
            oy=int(round(self.seed * 17 * ox_s)),
            extra_phase=cell_phase,
        )
        cyto_fine = _sample_morphing_tile(
            tiles["cyto_fine"],
            tiles["cyto_fine_b"],
            tiles["phase"],
            tile_n, wh, ww, sim_t,
            vel_a=(-0.85 * ws, 0.52 * ws),
            vel_b=(0.68 * ws, -0.74 * ws),
            omega=0.95,
            phase_amp=1.85,
            ox=int(round(self.seed * 29 * ox_s)),
            oy=int(round(self.seed * 7 * ox_s)),
            extra_phase=cell_phase * np.float32(1.7),
        )

        # 5. Compose physical 3D optical thickness + dynamic death retraction + morphing organelles
        # Actively dying cells retract smoothly from polygonal corners and form
        # patchy cytoplasmic vacuoles / membrane blebbing as Calcein leaks out.
        eff_dome = np.clip(edge_dome, np.float32(1e-4), np.float32(1.0))
        if prog_map is not None:
            trans_act = np.float32(4.0) * prog_map * (np.float32(1.0) - prog_map)
            eff_dome = np.power(eff_dome, np.float32(1.0) + np.float32(1.35) * prog_map)
        else:
            trans_act = None

        # Subtle local cortical undulation on the 3D dome & smooth perinuclear cushion
        undul_med = np.clip(np.float32(1.0) + np.float32(0.08) * cyto_med, np.float32(0.86), np.float32(1.16))
        thickness = (np.float32(0.46) + np.float32(0.44) * eff_dome) * (np.float32(0.82) + np.float32(0.28) * peri_dome * undul_med)
        # Signature 20x Calcein-AM perinuclear ring heterogeneity: delicate luminous
        # perinuclear ER/cytoplasmic collar encircling a slightly softer translucent nucleus
        nuc_rim_s = np.maximum(_fast_blur(nuc_field, 0.90 * ws) - nuc_field, np.float32(0.0))
        nuc_mod = (
            np.float32(1.0)
            + np.float32(0.24) * peri_ring
            - np.float32(0.14) * nuc_field
            - np.float32(0.14) * nuc_field * nucleoli_w
            + np.float32(0.10) * nuc_rim_s
        )

        # Silky fine cytoplasmic granularity (avoids coarse blotchy clouds)
        if trans_act is not None:
            granularity = np.clip(
                np.float32(1.0) + (np.float32(0.07) + np.float32(0.08) * trans_act) * cyto_med
                + (np.float32(0.10) + np.float32(0.09) * trans_act) * cyto_fine * (np.float32(1.0) - np.float32(0.45) * nuc_field),
                np.float32(0.68), np.float32(1.38),
            )
            vesicles = (
                (np.float32(0.14) + np.float32(0.14) * trans_act)
                * np.clip(cyto_fine - np.float32(0.85), np.float32(0.0), np.float32(2.0))
                * (np.float32(0.35) + np.float32(0.65) * peri_dome)
                * (np.float32(1.0) - np.float32(0.75) * nuc_field)
            )
            vac_atten = np.clip(
                np.float32(1.0) - np.float32(0.52) * prog_map * np.clip(cyto_med + np.float32(0.35), np.float32(0.0), np.float32(1.5)),
                np.float32(0.28), np.float32(1.0),
            )
        else:
            granularity = np.clip(
                np.float32(1.0) + np.float32(0.07) * cyto_med
                + np.float32(0.10) * cyto_fine * (np.float32(1.0) - np.float32(0.45) * nuc_field),
                np.float32(0.68), np.float32(1.36),
            )
            vesicles = (
                np.float32(0.14)
                * np.clip(cyto_fine - np.float32(0.85), np.float32(0.0), np.float32(2.0))
                * (np.float32(0.35) + np.float32(0.65) * peri_dome)
                * (np.float32(1.0) - np.float32(0.75) * nuc_field)
            )
            vac_atten = None

        # Apply crisp thin organically modulated intercellular junction clefts
        cleft_atten = np.clip(np.float32(1.0) - np.float32(0.80) * cleft_soft * cleft_mod, np.float32(0.14), np.float32(1.0))

        # Live + dying cytoplasmic signal (calibrated so peaks stay rich without flat clipping)
        granularity += vesicles
        sig = cell_int * np.float32(138.0 * gain)
        sig *= thickness
        sig *= nuc_mod
        sig *= granularity
        if vac_atten is not None:
            sig *= vac_atten
        sig *= cleft_atten

        # Faint dead-cell residual haze (softly domed, heavily attenuated)
        if dead_polys:
            sig += (
                dead_haze
                * np.float32(95.0 * gain)
                * (np.float32(0.45) + np.float32(0.55) * eff_dome)
                * np.clip(np.float32(1.0) + np.float32(0.15) * cyto_med, np.float32(0.7), np.float32(1.3))
                * cleft_atten
            )

        # 6. Crisp 20x epifluorescence PSF + subtle optical bloom (preserves fine cell borders)
        core = _fast_blur(sig, 0.34 * ws)
        bloom = _fast_blur(sig, 2.2 * ws)
        img += np.float32(0.90) * core + np.float32(0.12) * bloom

        return self._finish_channel_bgr(img)

    # ── Photorealistic EthD-1 / PI (dead red nuclei) renderer ─────────────

    def _render_pi_full(self) -> np.ndarray:
        """Render EthD-1 / PI channel: condensed dead/dying nuclei.

        Visual hallmarks matched to real mammalian Live/Dead micrographs:
          - Exact spatial alignment with VoronoiSim's `_build_nucleus_geometry()`
            (same eccentric center, aspect ratio, orientation, harmonic wobble).
          - Smooth EthD-1 nuclear uptake as cells transition through death.
          - Pyknotic nuclear condensation (slight shrinkage), clumpy
            heterochromatin mottling, dark nucleolar exclusion dimples, and a
            brighter condensed chromatin rim along the nuclear envelope.
          - ~26% apoptotic karyorrhexis (2-3 tight condensed nuclear bodies)
            and occasional peripheral micronuclear chromatin blebs.
          - Ultra-faint cytoplasmic RNA staining in permeabilized dead cells.
          - Two-scale widefield red PSF glow (fast pyramid blur).
        """
        H, W = self._ih, self._iw
        if not hasattr(self, "_viab_dead_set"):
            return np.zeros((H, W, 3), dtype=np.uint8)

        self._ensure_cell_looks()
        self._ensure_viability_arrays()

        ws_int, ws, wh, ww = self._work_resolution()
        tiles = _get_texture_tiles(ws_int)
        tile_n = tiles["n"]

        renderable = getattr(self, "_renderable", None)
        polys = getattr(self, "render_polygons", None)
        if polys is None or len(polys) < self.n_cells:
            polys = self.cell_polygons

        n = self.n_cells
        progress = self._viab_death_progress[:n]
        # Smooth EthD-1/PI uptake curve (begins entering around p=0.10, saturates by p=0.90)
        pi_uptake = _smoothstep_arr((progress - 0.10) / 0.80)
        gain = float(self._pi_intensity) / 160.0

        # Near-black epifluorescence background floor
        img = np.full((wh, ww), 2.0 * min(gain, 1.5), dtype=np.float32)

        pos_mask = pi_uptake > 0.01
        if not np.any(pos_mask):
            return self._finish_channel_bgr(img)

        # 1. Ultra-faint cytoplasmic RNA staining in permeabilized dead/dying cells
        rna_polys = []
        rna_vals = []
        for i in np.flatnonzero(pos_mask):
            if renderable is not None and not renderable[i]:
                continue
            poly = polys[i]
            if len(poly) < 3:
                continue
            rna_polys.append(np.rint(poly * ws).astype(np.int32))
            rna_vals.append(float(pi_uptake[i] * self._viab_pi_activity[i]))

        if rna_polys:
            rv = np.asarray(rna_vals, dtype=np.float32)
            rmax = max(1.0, float(rv.max()))
            rna_u8 = np.zeros((wh, ww), dtype=np.uint8)
            _paint_quantized(rna_u8, rna_polys, rv / rmax, bins=16)
            rna_f = _fast_blur(rna_u8.astype(np.float32) * (rmax / 255.0), 1.4 * ws)
            # ~5-7 ADU faint dark maroon silhouette around dead nuclei
            img += rna_f * (6.2 * gain)

        # 2. Exact organic nuclear geometry from VoronoiSim for PI-positive cells
        nuc_idxs, nuc_centers_int, nuc_radii_int, nuc_polys_int = (
            self._build_nucleus_geometry(renderable=renderable, positive_mask=pos_mask)
        )
        if len(nuc_idxs) == 0:
            return self._finish_channel_bgr(img)

        scale_ratio = ws / float(self.internal_scale)
        nc_w = nuc_centers_int * scale_ratio
        nr_w = nuc_radii_int * scale_ratio
        np_w = nuc_polys_int * scale_ratio

        # Build main pyknotic nuclei vs karyorrhectic fragmented bodies
        main_idxs = []
        main_centers = []
        main_radii = []
        main_polys_f = []
        main_vals = []

        frag_polys_i = []
        frag_inner_i = []
        frag_vals = []
        frag_idxs = []
        frag_centers = []

        for j, idx in enumerate(nuc_idxs):
            p = float(progress[idx])
            uptake = float(pi_uptake[idx])
            val = uptake * float(self._viab_pi_activity[idx])
            if val <= 0.01:
                continue

            c = nc_w[j]
            r = float(nr_w[j])
            poly_f = np_w[j]
            shrink_target = float(self._viab_pyknosis_shrink[idx])
            shrink = 1.0 - p * (1.0 - shrink_target)

            is_frag = bool(self._viab_is_fragmented[idx]) and p >= 0.65
            blebs = self._viab_blebs[idx]

            if is_frag and blebs:
                # Apoptotic karyorrhexis: cluster of condensed chromatin bodies
                frag_blend = min(1.0, (p - 0.65) / 0.25)
                asp = float(self._nuc_aspect[idx])
                ori = float(self._nuc_orient[idx])
                co, so = np.cos(ori), np.sin(ori)
                # Blend smoothly from intact shrinking nucleus to fragmented bodies
                if frag_blend < 0.85:
                    shrunk = c[None, :] + (shrink * (1.0 - 0.35 * frag_blend)) * (poly_f - c[None, :])
                    main_idxs.append(idx)
                    main_centers.append(c)
                    main_radii.append(r * shrink)
                    main_polys_f.append(shrunk)
                    main_vals.append(val * (1.0 - frag_blend))

                for ang, dist_f, rad_f, b_gain in blebs:
                    lx = dist_f * r * asp * np.cos(ang) * (0.4 + 0.6 * frag_blend)
                    ly = dist_f * r * np.sin(ang) * (0.4 + 0.6 * frag_blend)
                    bx = c[0] + lx * co - ly * so
                    by = c[1] + lx * so + ly * co
                    bc = np.array([bx, by], dtype=np.float32)
                    # Deform original organic contour into a smaller condensed bleb
                    b_poly = bc[None, :] + rad_f * (poly_f - c[None, :])
                    b_in = bc[None, :] + (rad_f * 0.58) * (poly_f - c[None, :])
                    frag_polys_i.append(np.rint(b_poly).astype(np.int32))
                    frag_inner_i.append(np.rint(b_in).astype(np.int32))
                    frag_vals.append(val * b_gain * frag_blend)
                    frag_idxs.append(idx)
                    frag_centers.append(bc)
            else:
                # Intact pyknotic / necrotic nucleus with organic oval contour
                shrunk = c[None, :] + shrink * (poly_f - c[None, :])
                main_idxs.append(idx)
                main_centers.append(c)
                main_radii.append(r * shrink)
                main_polys_f.append(shrunk)
                main_vals.append(val)

                # Optional tiny micronuclear bleb specks beside dead nucleus
                if blebs and p >= 0.70:
                    speck_blend = min(1.0, (p - 0.70) / 0.25)
                    asp = float(self._nuc_aspect[idx])
                    ori = float(self._nuc_orient[idx])
                    co, so = np.cos(ori), np.sin(ori)
                    for ang, dist_f, rad_f, b_gain in blebs:
                        lx = dist_f * r * asp * np.cos(ang)
                        ly = dist_f * r * np.sin(ang)
                        bx = c[0] + lx * co - ly * so
                        by = c[1] + lx * so + ly * co
                        bc = np.array([bx, by], dtype=np.float32)
                        b_poly = bc[None, :] + rad_f * (poly_f - c[None, :])
                        b_in = bc[None, :] + (rad_f * 0.55) * (poly_f - c[None, :])
                        frag_polys_i.append(np.rint(b_poly).astype(np.int32))
                        frag_inner_i.append(np.rint(b_in).astype(np.int32))
                        frag_vals.append(val * b_gain * speck_blend)
                        frag_idxs.append(idx)
                        frag_centers.append(bc)

        sig = np.zeros((wh, ww), dtype=np.float32)

        # 3. Render intact pyknotic nuclei (domed body + condensed peripheral rim + chromatin mottling)
        if main_polys_f:
            mv = np.asarray(main_vals, dtype=np.float32)
            mv_max = max(1.0, float(mv.max()))
            mv_norm = mv / mv_max

            main_polys_i = [np.rint(p).astype(np.int32) for p in main_polys_f]
            main_inner_i = [
                np.rint(c[None, :] + 0.62 * (p - c[None, :])).astype(np.int32)
                for p, c in zip(main_polys_f, main_centers)
            ]

            dome_u8 = np.zeros((wh, ww), dtype=np.uint8)
            _paint_quantized(dome_u8, main_polys_i, 0.72 * mv_norm, bins=32)
            _paint_quantized(dome_u8, main_inner_i, mv_norm, bins=32)
            dome = _fast_blur(dome_u8.astype(np.float32) * (1.0 / 255.0), 0.70 * ws) * mv_max

            # Condensed peripheral chromatin rim (margination at nuclear envelope)
            rim_u8 = np.zeros((wh, ww), dtype=np.uint8)
            rim_t = max(1, int(round(0.85 * ws)))
            q_rim = np.clip(np.rint(mv_norm * 20), 0, 20).astype(np.int32)
            for k in np.unique(q_rim):
                if k <= 0:
                    continue
                grp = [main_polys_i[m_i] for m_i in np.flatnonzero(q_rim == k)]
                cv2.polylines(
                    rim_u8, grp, True, int(round(k * 255.0 / 20.0)),
                    thickness=rim_t, lineType=cv2.LINE_AA,
                )
            rim = _fast_blur(rim_u8.astype(np.float32) * (1.0 / 255.0), 0.58 * ws) * mv_max

            main_sig = (182.0 * dome + 34.0 * rim) * gain

            # Sub-pixel smooth gently morphing heterochromatin mottling (no integer-px snapping)
            sim_t = float(getattr(self, "_time", 0.0))
            chrom_tex = _sample_morphing_tile(
                tiles["chromatin"],
                tiles["cyto_med_b"],
                tiles["phase"],
                tile_n, wh, ww, sim_t,
                vel_a=(0.14 * ws, 0.09 * ws),
                vel_b=(-0.11 * ws, 0.13 * ws),
                omega=0.22,
                phase_amp=1.1,
                ox=int(self.seed * 31),
                oy=int(self.seed * 13),
            )
            # Pronounced condensed chromatin clumps (brighter heterochromatin foci)
            chrom_mod = np.clip(0.88 + 0.44 * chrom_tex + 0.16 * np.clip(chrom_tex - 0.50, 0.0, 2.0), 0.30, 1.52)
            main_sig *= chrom_mod

            # Shared irregular nucleolar dimples (scaled with pyknotic shrinkage)
            nuc_dot_u8 = np.zeros((wh, ww), dtype=np.uint8)
            meta_all = getattr(self, "_cell_nucleoli_meta", [])
            for idx, c, r_s in zip(main_idxs, main_centers, main_radii):
                asp = float(self._nuc_aspect[idx])
                ori = float(self._nuc_orient[idx])
                co, so = np.cos(ori), np.sin(ori)
                meta_i = meta_all[idx] if idx < len(meta_all) else None
                for ni, (ang, dist_f, rad_f) in enumerate(self._cell_nucleoli[idx]):
                    nr_dot = rad_f * r_s
                    if nr_dot < 0.6:
                        continue
                    lx = dist_f * r_s * asp * np.cos(ang)
                    ly = dist_f * r_s * np.sin(ang)
                    px = c[0] + lx * co - ly * so
                    py = c[1] + lx * so + ly * co
                    if meta_i is not None and ni < len(meta_i):
                        e_asp, e_deg, dens = meta_i[ni]
                    else:
                        e_asp, e_deg, dens = 1.22, 25.0 * ni, 0.85
                    ax_maj = max(1, int(round(nr_dot * np.sqrt(e_asp) * 4.0)))
                    ax_min = max(1, int(round((nr_dot / np.sqrt(e_asp)) * 4.0)))
                    val = int(np.clip(round(dens * 255.0), 60, 255))
                    cv2.ellipse(
                        nuc_dot_u8,
                        (int(round(px * 4.0)), int(round(py * 4.0))),
                        (ax_maj, ax_min),
                        float(e_deg), 0.0, 360.0,
                        val, -1, lineType=cv2.LINE_AA, shift=2,
                    )
            nucleoli_f = _fast_blur(nuc_dot_u8.astype(np.float32) * (1.0 / 255.0), 0.44 * ws)
            main_sig *= (1.0 - 0.52 * nucleoli_f)

            sig += main_sig

        # 4. Render apoptotic karyorrhexis bodies & micronuclear blebs
        if frag_polys_i:
            fv = np.asarray(frag_vals, dtype=np.float32)
            fv_max = max(1.0, float(fv.max()))
            fv_norm = fv / fv_max

            fd_u8 = np.zeros((wh, ww), dtype=np.uint8)
            _paint_quantized(fd_u8, frag_polys_i, 0.74 * fv_norm, bins=24)
            _paint_quantized(fd_u8, frag_inner_i, fv_norm, bins=24)
            fd = _fast_blur(fd_u8.astype(np.float32) * (1.0 / 255.0), 0.55 * ws) * fv_max

            sim_t = float(getattr(self, "_time", 0.0))
            f_chrom = _sample_morphing_tile(
                tiles["chromatin"],
                tiles["cyto_med_b"],
                tiles["phase"],
                tile_n, wh, ww, sim_t,
                vel_a=(0.14 * ws, 0.09 * ws),
                vel_b=(-0.11 * ws, 0.13 * ws),
                omega=0.22,
                phase_amp=1.1,
                ox=int(self.seed * 37),
                oy=int(self.seed * 19),
            )
            frag_sig = (176.0 * fd) * gain * np.clip(0.90 + 0.36 * f_chrom, 0.42, 1.44)
            sig = np.maximum(sig, frag_sig)

        # 5. Crisp compact PI nuclear glow + smooth highlight compression
        core = _fast_blur(sig, 0.34 * ws)
        glow = _fast_blur(sig, 1.85 * ws)
        img += 0.94 * core + 0.20 * glow
        over_pi = img > 195.0
        if np.any(over_pi):
            img[over_pi] = 195.0 + 52.0 * np.tanh((img[over_pi] - 195.0) / 68.0)

        return self._finish_channel_bgr(img)

    # ── Ground truth API ──────────────────────────────────────────────────

    def get_viability_state(self) -> dict:
        """Get ground truth viability information.

        Returns:
            dict with n_alive, n_dead, n_dying, live_fraction,
            dead_cell_positions.
        """
        if not hasattr(self, "_viab_dead_set"):
            return {"error": "viability staining not enabled"}

        self._ensure_viability_arrays()
        n = self.n_cells
        renderable = getattr(self, "_renderable", None)
        dead_set = self._viab_dead_set
        n_dead = len(dead_set)
        n_total = (
            int(np.asarray(renderable[:n], dtype=bool).sum())
            if renderable is not None else n
        )
        n_alive = max(0, n_total - n_dead)

        if hasattr(self, "_viab_death_progress"):
            prog = self._viab_death_progress[:n]
            dying_mask = (prog > 0.01) & (prog < 0.99)
            if renderable is not None:
                dying_mask &= np.asarray(renderable[:n], dtype=bool)
            n_dying = int(dying_mask.sum())
        else:
            n_dying = 0

        dead_positions = []
        for i in sorted(dead_set):
            if i < len(self.centers):
                cx, cy = float(self.centers[i][0]), float(self.centers[i][1])
                dead_positions.append({
                    "cell_id": int(i),
                    "x": round(cx, 1),
                    "y": round(cy, 1),
                })

        return {
            "n_dead": n_dead,
            "n_alive": n_alive,
            "n_dying": n_dying,
            "live_fraction": round(n_alive / max(1, n_alive + n_dead), 3),
            "dead_cell_positions": dead_positions,
        }
