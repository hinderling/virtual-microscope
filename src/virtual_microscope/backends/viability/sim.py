"""Viability staining — backend-specific tissue simulation."""

import numpy as np
import cv2
from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim


class ViabilitySim(DynamicVoronoiSim):
    """DynamicVoronoiSim with Calcein-AM / PI viability staining."""

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling: fluo gets the same min(0.02*exp, 2.0)
        cap as BF instead of the base class's unclamped 0.01*exp that silently
        capped fluo at grey 127 at default exposure=50. Confirmed lift across
        multiple backends (RD v3, yeast v6, calcium v5)."""
        import numpy as np
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def _finalize_output(self, viewport):
        """Override: extra channels (calcein/PI mode_ids) skip OpticalPipeline.
        Stamp viewport-scale read noise + small DC pedestal so the dead-cell
        and live-cell panels don't show dead-flat black backgrounds with
        nuclei floating on perfectly uniform fields. Pattern from
        skills/realism-audit.md (fucci v1, stress_granule, fish v* notes).

        For BF/DAPI/membrane (modes 0/1/2) the base SimBase pipeline (when
        present) already adds noise — but ViabilitySim's _pipeline dict is
        empty (DV wrappers don't register channel pipelines), so we apply
        a uniform low-amplitude grain to every channel here at viewport
        scale (post-downsample) — that survives the 4x downsample."""
        import numpy as np
        viewport = super()._finalize_output(viewport)
        if viewport.ndim == 2:
            H, W = viewport.shape
            mode_id = getattr(self, "mode", 0)
            # Calcein & PI extra channels: faint pedestal + read noise.
            # BF stays untouched (already textured).
            if mode_id in getattr(self, "_extra_channels", {}):
                # 8-bit camera read noise: sigma ~1.5 cnt is realistic for
                # a cooled CCD/sCMOS at 16-bit binned to 8-bit.
                read_noise = self.rng.normal(0.0, 1.5, (H, W)).astype(np.float32)
                # Small DC pedestal (~3 cnt) — every CCD has a bias offset.
                pedestal = 3.0
                out = viewport.astype(np.float32) + pedestal + read_noise
                viewport = np.clip(out, 0, 255).astype(np.uint8)
        return viewport

    def enable_viability_staining(
        self,
        core=None,
        live_fraction: float = 0.85,
        calcein_intensity: float = 130.0,
        pi_intensity: float = 160.0,
        calcein_dead_fraction: float = 0.05,
        rng_seed: int = None,
    ):
        """Add live/dead viability staining (Calcein-AM / Propidium Iodide).

        Dead cells (fraction = 1 - live_fraction) are randomly selected.
        - Calcein-AM (green, 'calcein-channel'): bright in LIVE cells,
            very dim in dead cells (calcein is excluded from dead cell cytoplasm).
        - PI (red, 'pi-channel'): absent in live cells, bright in DEAD cells
            (PI intercalates into DNA of cells with compromised membranes).

        Typical appearance:
          - Live cell: bright uniform green fill (calcein throughout cytoplasm)
          - Dead cell: bright red nuclear blob (PI), very dim green background

        Args:
            core: Optional UniMMCore — registers 'calcein-channel' and 'pi-channel'.
            live_fraction: Fraction of cells that are alive (0-1).
            calcein_intensity: Calcein brightness in live cells (0-255).
            pi_intensity: PI brightness in dead cells (0-255).
            calcein_dead_fraction: Residual calcein in dead cells (0-0.2).
            rng_seed: Optional RNG seed for dead cell selection.

        Returns:
            dict with calcein_mode_id, pi_mode_id, dead_cell_indices.
        """
        rng = np.random.default_rng(rng_seed) if rng_seed is not None else self.rng

        # Randomly assign dead/live status
        n_cells = self.n_cells
        renderable_cells = [i for i in range(n_cells) if
                            (self._renderable[i] if hasattr(self, '_renderable') else True)]
        n_renderable = len(renderable_cells)
        n_dead = max(0, round(n_renderable * (1.0 - live_fraction)))

        dead_indices_rel = rng.choice(n_renderable, size=n_dead, replace=False)
        dead_set = set(renderable_cells[i] for i in dead_indices_rel)

        self._viab_dead_set = dead_set
        self._viab_live_fraction = live_fraction
        self._calcein_intensity = calcein_intensity
        self._pi_intensity = pi_intensity
        self._calcein_dead_fraction = calcein_dead_fraction

        # Render both channels
        calcein_img = self._render_calcein_full()
        pi_img = self._render_pi_full()

        # Register channels
        calcein_mode_id = self.add_channel(
            "calcein", calcein_img,
            filter_label="obeYFP(514/528)", led_label="GREEN",
        )
        self._calcein_mode_id = calcein_mode_id

        pi_mode_id = self.add_channel(
            "pi", pi_img,
            filter_label="mRFP1-Q667(549/570)", led_label="ORANGE",
        )
        self._pi_mode_id = pi_mode_id

        if core is not None:
            core.defineConfig("Channel", "calcein-channel",
                              "LED", "Label", "GREEN")
            core.defineConfig("Channel", "calcein-channel",
                              "Filter Wheel", "Label", "obeYFP(514/528)")
            core.defineConfig("Channel", "pi-channel",
                              "LED", "Label", "ORANGE")
            core.defineConfig("Channel", "pi-channel",
                              "Filter Wheel", "Label", "mRFP1-Q667(549/570)")

        # Register render hooks (viability is static — no step hook needed)
        self._render_hooks[self._calcein_mode_id] = self._render_calcein_full
        self._render_hooks[self._pi_mode_id] = self._render_pi_full

        return {
            "calcein_mode_id": calcein_mode_id,
            "pi_mode_id": pi_mode_id,
            "dead_cell_indices": sorted(dead_set),
            "n_dead": n_dead,
            "n_alive": n_renderable - n_dead,
            "actual_live_fraction": (n_renderable - n_dead) / max(1, n_renderable),
        }

    def _render_calcein_full(self) -> np.ndarray:
        """Render Calcein-AM channel: bright cytoplasmic fill in live cells.

        Realism (v2 — 2026-04-25):
        - Cell territories rendered as Voronoi polygons (cell_polygons),
          not perfect circles. Confluent epithelia tessellate; the old
          per-cell disks looked like pearl necklaces with overlap halos.
        - Per-cell esterase-activity heterogeneity (lognormal, sigma 0.25)
          drives ~2x dynamic range across the live population. Real
          Calcein-AM cytoplasmic intensity varies cell-to-cell with
          esterase load and AM-ester loading time. Seeded per-cell
          via np.random.default_rng(int(idx)) — NOT hash(idx) because
          PEP 456 makes hash(small_int) collide.
        - Multi-scale cytoplasmic granularity (organelle exclusion +
          mitochondrial autofluorescence) breaks the flat-disk look.
        - Softer nuclear exclusion (esterase-loaded calcein partially
          fills nucleoplasm — not a sharp dark hole).

        Live cells: bright textured polygonal cytoplasm with per-cell
        intensity heterogeneity. Dead cells: very dim residual signal.
        Returns 3-channel BGR uint8 image (same format as other channels).
        """
        s = self.internal_scale
        H, W = self._ih, self._iw
        img = np.zeros((H, W), dtype=np.float32)

        if not hasattr(self, '_viab_dead_set'):
            out = np.zeros((H, W, 3), dtype=np.uint8)
            return out

        # Render using membrane channel as territory reference
        if self._mem_full is None:
            self._render_full_tissue()

        dead_set = self._viab_dead_set
        calcein_bright = self._calcein_intensity
        calcein_dim = calcein_bright * self._calcein_dead_fraction

        renderable = getattr(self, '_renderable', None)
        polys = getattr(self, 'render_polygons', None)

        # Pass 1: fill polygonal cytoplasm with per-cell heterogeneous intensity
        for i in range(self.n_cells):
            if renderable is not None and not renderable[i]:
                continue
            is_dead = i in dead_set
            base = calcein_dim if is_dead else calcein_bright
            # Per-cell esterase activity (lognormal). Seeded per-cell
            # with default_rng to avoid hash(small_int) collision.
            cell_rng = np.random.default_rng(int(i) * 7 + 11)
            if is_dead:
                # Dead cells: tighter spread around the residual baseline.
                activity = float(np.clip(cell_rng.lognormal(0.0, 0.15), 0.5, 1.5))
            else:
                # Live cells: ~2x range across the population.
                activity = float(np.clip(cell_rng.lognormal(0.0, 0.25), 0.5, 1.8))
            intensity = base * activity
            if intensity < 2:
                continue

            if polys is not None and i < len(polys) and len(polys[i]) >= 3:
                pts = (np.asarray(polys[i]) * s).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(img, [pts], float(intensity))
            else:
                cx = int(round(float(self.centers[i][0]) * s))
                cy = int(round(float(self.centers[i][1]) * s))
                if hasattr(self, 'cell_areas'):
                    cell_r = int(round(float(np.sqrt(self.cell_areas[i] / np.pi)) * s * 0.88))
                else:
                    cell_r = int(30 * s)
                cv2.circle(img, (cx, cy), max(1, cell_r), float(intensity), -1)

        # Pass 2: cytoplasmic texture (organelle exclusion + granularity).
        # Multi-scale low-frequency texture modulates the cytoplasm by
        # +/-15% — mimics the heterogeneous appearance of esterase-cleaved
        # calcein in living cytoplasm (not flat fill).
        if img.max() > 5:
            mask = (img > 2).astype(np.float32)
            # Low-frequency: slow gradients within cells (~10 px world scale)
            tex_lf = self.rng.normal(0.0, 1.0, (H, W)).astype(np.float32)
            tex_lf = cv2.GaussianBlur(tex_lf, (0, 0), sigmaX=3.0 * s)
            # High-frequency: fine granularity (~2 px world scale)
            tex_hf = self.rng.normal(0.0, 1.0, (H, W)).astype(np.float32)
            tex_hf = cv2.GaussianBlur(tex_hf, (0, 0), sigmaX=0.7 * s)
            # Normalize to roughly +/-1 amplitude
            if tex_lf.std() > 0:
                tex_lf /= tex_lf.std()
            if tex_hf.std() > 0:
                tex_hf /= tex_hf.std()
            # 12% LF + 6% HF modulation, only inside cells
            modulation = 1.0 + (0.12 * tex_lf + 0.06 * tex_hf) * mask
            img = img * modulation

        # Soft nuclear exclusion: dimmer in nucleus but not absent
        # (calcein partially fills nucleoplasm; the dark hole was an artefact).
        if self._nuc_full is not None:
            nuc_gray = self._nuc_full[:, :, 0] if self._nuc_full.ndim == 3 else self._nuc_full
            nuc_mask = (nuc_gray.astype(np.float32) / 255.0)
            # Smooth the mask edges so the exclusion isn't a hard ring
            nuc_soft = cv2.GaussianBlur(nuc_mask, (0, 0), sigmaX=0.6 * s)
            # Reduce by up to 30% in nucleus (was 45% — too strong/dark)
            img = img * (1.0 - 0.30 * nuc_soft)

        # Apply blur for realism (slightly tighter — preserves polygon shape hints)
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=1.2 * s)

        # Shot noise (Poisson on signal)
        noise = self.rng.poisson(np.maximum(0, img * 0.08)).astype(np.float32)
        img = np.clip(img + noise * 0.25, 0, 255).astype(np.uint8)

        # Return 3-channel BGR (required by snap_frame → cvtColor)
        return cv2.merge([img, img, img])

    def _render_pi_full(self) -> np.ndarray:
        """Render PI channel: nuclear staining in dead cells only.

        Realism (v3 — 2026-04-25):
        - Chromatin-condensation texture: instead of a flat-bright disk,
          each PI-positive nucleus has a multi-scale random texture with
          peripheral chromatin condensation (brighter at the nuclear
          envelope, dimmer at nucleolar exclusion regions). Real PI
          staining shows DNA distribution, not a uniform fill.
        - Removed the hard concentric outer ring — replaced with a smooth
          Gaussian glow that decays radially without a banded boundary.
        - Per-cell intensity heterogeneity (lognormal sigma=0.20):
          chromatin amount and PI-binding vary with cell state.
          Seeded per-cell via np.random.default_rng(int(idx)) — NOT
          hash(idx) which collides for small ints.

        Realism (v2 — 2026-04-24):
        - ~30% of dead cells show apoptotic-body fragmentation
          (karyorrhexis): 2-3 small condensed bodies near the original
          nuclear centre.
        - Remaining ~70% render as one slightly-shrunken nucleus
          (necrotic / early apoptotic).

        Returns 3-channel BGR uint8 image.
        """
        s = self.internal_scale
        H, W = self._ih, self._iw
        img = np.zeros((H, W), dtype=np.float32)

        if not hasattr(self, '_viab_dead_set'):
            return np.zeros((H, W, 3), dtype=np.uint8)

        dead_set = self._viab_dead_set
        pi_intensity_base = float(self._pi_intensity)
        # Stable per-render decisions for fragmentation / shrinkage —
        # seeded from a fixed parameter so rendering is reproducible.
        rng = np.random.default_rng(int(self._calcein_intensity * 7919))

        # Chromatin-texture buffer (filled per-nucleus and pasted in).
        # We accumulate all nuclei into img directly.
        for i in sorted(dead_set):
            if i >= self.n_cells:
                continue
            # Per-cell intensity heterogeneity. Use default_rng(int(idx))
            # — hash(small_int) collides on small ints (PEP 456).
            cell_rng = np.random.default_rng(int(i) * 13 + 5)
            pi_intensity = pi_intensity_base * float(
                np.clip(cell_rng.lognormal(0.0, 0.20), 0.55, 1.6)
            )

            cx = int(round(float(self.centers[i][0]) * s))
            cy = int(round(float(self.centers[i][1]) * s))
            if hasattr(self, 'nucleus_radii'):
                nuc_r = max(2, int(round(float(self.nucleus_radii[i]) * s)))
            elif hasattr(self, 'cell_areas'):
                nuc_r = max(2, int(round(float(np.sqrt(self.cell_areas[i] / np.pi)) * s * 0.3)))
            else:
                nuc_r = max(2, int(12 * s))

            is_apoptotic = float(rng.random()) < 0.30

            if is_apoptotic:
                # Karyorrhexis: 2-3 small condensed bodies.
                n_bodies = int(rng.integers(2, 4))
                body_r = max(2, int(round(nuc_r * 0.55)))
                cluster_r = max(1, int(round(nuc_r * 0.45)))
                for k in range(n_bodies):
                    angle = float(rng.uniform(0, 2 * np.pi))
                    offset = float(rng.uniform(0, cluster_r))
                    bx = cx + int(round(offset * np.cos(angle)))
                    by = cy + int(round(offset * np.sin(angle)))
                    self._paint_pi_body(img, bx, by, body_r,
                                        pi_intensity * 1.10, cell_rng,
                                        peripheral=False)
            else:
                # Necrotic / early apoptotic: one slightly-shrunken nucleus
                # with chromatin-condensation texture.
                shrink = float(rng.uniform(0.85, 1.0))
                r_use = max(2, int(round(nuc_r * shrink)))
                self._paint_pi_body(img, cx, cy, r_use, pi_intensity,
                                    cell_rng, peripheral=True)

        # Smooth halo (replaces the old hard concentric ring) — cheap glow
        # via a soft second blur of the bright signal.
        glow = cv2.GaussianBlur(img, (0, 0), sigmaX=2.5 * s) * 0.18
        img = np.maximum(img, glow)

        # Tight overall blur (PSF-like)
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=0.9 * s)

        # Minimal autofluorescence floor (Poisson) so empty space isn't
        # dead-flat black. Kept low so dead nuclei still pop against it.
        noise_floor = self.rng.poisson(3.0, size=(H, W)).astype(np.float32)
        img = np.clip(img + noise_floor, 0, 255).astype(np.uint8)

        # Return 3-channel BGR
        return cv2.merge([img, img, img])

    def _paint_pi_body(self, img, cx, cy, r, intensity, rng, peripheral=True):
        """Paint a single PI-stained nucleus with chromatin texture.

        Texture model:
        - Base disk fill at `intensity * 0.6` so the texture peaks ride
          on top up to ~`intensity * 1.1`.
        - Multi-scale Perlin-like noise (Gaussian-blurred uniform) inside
          the disk creates chromatin granularity.
        - If peripheral=True (necrotic), bias intensity toward the
          nuclear envelope: real apoptotic chromatin condenses against
          the membrane.
        """
        s = self.internal_scale
        H, W = img.shape
        if r < 1:
            return
        # Crop window
        pad = max(2, int(round(r * 1.6)))
        x0, x1 = max(0, cx - pad), min(W, cx + pad + 1)
        y0, y1 = max(0, cy - pad), min(H, cy + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        win_h, win_w = y1 - y0, x1 - x0
        # Distance from centre, normalised to r
        yy, xx = np.mgrid[0:win_h, 0:win_w].astype(np.float32)
        dy = yy - (cy - y0)
        dx = xx - (cx - x0)
        dist = np.sqrt(dx * dx + dy * dy)
        # Soft-edged disk mask (cosine falloff in last 15% of radius)
        edge = max(1.0, r * 0.15)
        mask = np.clip(1.0 - (dist - r + edge) / edge, 0.0, 1.0)
        mask = mask * (dist <= r + edge)

        # Chromatin texture: two scales, normalised, summed.
        tex_a = rng.normal(0.0, 1.0, (win_h, win_w)).astype(np.float32)
        sigma_a = max(0.4, 0.18 * r)
        tex_a = cv2.GaussianBlur(tex_a, (0, 0), sigmaX=sigma_a)
        tex_b = rng.normal(0.0, 1.0, (win_h, win_w)).astype(np.float32)
        sigma_b = max(0.3, 0.07 * r)
        tex_b = cv2.GaussianBlur(tex_b, (0, 0), sigmaX=sigma_b)
        if tex_a.std() > 0:
            tex_a /= tex_a.std()
        if tex_b.std() > 0:
            tex_b /= tex_b.std()
        # +/- 0.35 amplitude texture on top of base (broad + fine)
        texture = 0.22 * tex_a + 0.13 * tex_b

        # Peripheral chromatin condensation: brighter near rim, dimmer
        # near centre (nucleoli excluded). Centre radial falloff.
        if peripheral:
            radial = 0.55 + 0.45 * np.clip(dist / max(1e-6, r), 0.0, 1.0)
        else:
            radial = np.ones_like(dist)

        body = mask * radial * (0.85 + texture)
        body = np.clip(body, 0.0, 1.4)
        # Composite (additive — multiple bodies in apoptosis can overlap)
        img[y0:y1, x0:x1] = np.maximum(img[y0:y1, x0:x1],
                                       (body * intensity).astype(np.float32))

    def get_viability_state(self) -> dict:
        """Get ground truth viability information.

        Returns:
            dict with n_alive, n_dead, live_fraction, dead_cell_positions.
        """
        if not hasattr(self, '_viab_dead_set'):
            return {"error": "viability staining not enabled"}

        dead_set = self._viab_dead_set
        n_dead = len(dead_set)
        n_alive = self.n_cells - n_dead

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
            "live_fraction": round(n_alive / max(1, n_alive + n_dead), 3),
            "dead_cell_positions": dead_positions,
        }
