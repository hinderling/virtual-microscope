"""FUCCI cell-cycle reporter — backend-specific tissue simulation."""

import numpy as np
import cv2
from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim


class FucciSim(DynamicVoronoiSim):
    """DynamicVoronoiSim with FUCCI cell-cycle reporter."""

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling: fluo gets the same min(0.02*exp, 2.0)
        cap as BF instead of the base class's unclamped 0.01*exp that silently
        capped fluo at grey 127 at default exposure=50. Confirmed lift across
        multiple backends (RD v3, yeast v6, calcium v5)."""
        import numpy as np
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def enable_fucci_reporter(self, g1_duration: int = 8, s_duration: int = 5,
                               g2_duration: int = 4, m_duration: int = 2,
                               division_on_m: bool = True, core=None):
        """Enable FUCCI (Fluorescent Ubiquitination Cell Cycle Indicator) reporter.

        Assigns each cell a cell cycle phase (G1/S/G2/M) and tracks progression.
        Both Cdt1 and Geminin are NUCLEAR fusion proteins (FUCCI2):
          - mCherry-Cdt1 (extra mode, ORANGE LED + mScarlet3 filter): bright nuclei in G1
          - mVenus-Geminin (extra mode, GREEN LED + TagGFP2 filter): bright nuclei in S/G2/M
          - Early S phase: both moderate (overlap → yellow in merged view)

        Real FUCCI: Cdt1 (G1 marker) degrades at S-phase onset,
        Geminin (S/G2/M marker) degrades at M-phase exit. Both proteins
        carry NLS via their fusion partners — fluorescence is strictly
        nuclear, never membrane- or cytoplasm-localized.

        Args:
            g1_duration: Steps in G1 phase (default 8).
            s_duration: Steps in S phase (default 5).
            g2_duration: Steps in G2 phase (default 4).
            m_duration: Steps in M phase (default 2).
            division_on_m: If True, cells divide at end of M phase.
        """
        self._fucci_enabled = True
        self._fucci_division_on_m = division_on_m

        # Channel routing — both FUCCI channels are NUCLEAR (real FUCCI
        # biology: mCherry-Cdt1 and mVenus-Geminin are NLS-fusion proteins).
        # Both register as extra channels with their own custom render so
        # neither rides on the generic nucleus (mode 1) or membrane (mode 2)
        # renderers — both get matching elliptical nuclei, chromatin texture,
        # and nucleolar exclusion spots so the two channels look like they
        # came from the same scope.
        self._mode_map = {}

        # Phase durations (in simulation steps)
        self._fucci_durations = {
            0: g1_duration,   # G1
            1: s_duration,    # S
            2: g2_duration,   # G2
            3: m_duration,    # M
        }
        total_cycle = g1_duration + s_duration + g2_duration + m_duration

        # Phase names for ground truth
        self._fucci_phase_names = {0: "G1", 1: "S", 2: "G2", 3: "M"}

        # Per-cell phase state
        self._fucci_phase = np.zeros(self.n_cells, dtype=int)  # 0=G1,1=S,2=G2,3=M
        self._fucci_timer = np.zeros(self.n_cells, dtype=float)  # time in current phase

        # Randomize starting phase so cells aren't synchronized
        for i in range(self.n_cells):
            if not self.alive[i]:
                continue
            t = self.rng.integers(0, total_cycle)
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

        # FUCCI intensity maps (phase → channel intensity on 0-1 scale)
        # Real FUCCI shows STRONG contrast between phases — Cdt1 is degraded
        # within ~30 min of S-phase onset by SCF^Skp2, so the G1→S transition
        # is sharp. S-phase Cdt1 raised to 0.70 so the merge with Geminin
        # gives a clearly yellow nucleus (the FUCCI signature) — at the
        # previous 0.55/0.45 split the overlap rendered as a muddy
        # olive-green rather than the published bright yellow seen in
        # Sakaue-Sawano et al. 2008 Cell and Fucci2-CA imaging.
        self._fucci_nuc_intensity = {
            0: 0.95,   # G1: mCherry-Cdt1 bright (nuclear-localized)
            1: 0.70,   # S: Cdt1 still abundant during overlap → yellow merge
            2: 0.06,   # G2: Cdt1 fully degraded
            3: 0.04,   # M: Cdt1 gone
        }
        # mem intensity kept for backward-compat with photoconversion etc.,
        # but membrane channel is no longer driven by FUCCI biology.
        self._fucci_mem_intensity = {
            0: 0.05, 1: 0.05, 2: 0.05, 3: 0.05,
        }

        # mVenus-Geminin extra channel — NUCLEAR (not membrane!). Registered
        # at the cfg-declared filter/LED so the routing in _update_mode picks
        # it up from _extra_channels rather than the membrane renderer.
        self._geminin_mode_id = None
        self._cdt1_mode_id = None
        if core is not None:
            geminin_img = self._render_fucci_geminin_full()
            self._geminin_mode_id = self.add_channel(
                "mVenus-Geminin", geminin_img,
                filter_label="TagGFP2(483/506)", led_label="GREEN",
            )
            core.defineConfig("Channel", "mVenus-Geminin",
                              "LED", "Label", "GREEN")
            core.defineConfig("Channel", "mVenus-Geminin",
                              "Filter Wheel", "Label", "TagGFP2(483/506)")

            # mCherry-Cdt1 extra channel — also NUCLEAR. Use its own render
            # so it picks up the same chromatin texture / nucleolar
            # exclusion / heterogeneity treatment as Geminin (visual
            # consistency between the two FUCCI fluorophores).
            cdt1_img = self._render_fucci_cdt1_full()
            self._cdt1_mode_id = self.add_channel(
                "mCherry-Cdt1", cdt1_img,
                filter_label="mScarlet3(569/582)", led_label="ORANGE",
            )
            # Existing cfg already maps mCherry-Cdt1 -> mScarlet3+ORANGE,
            # so _update_mode falls through to _extra_channels and picks
            # up our custom render.

        # Dedicated geminin intensity array (step function, no smooth interp)
        # Avoids S/G2 boundary confusion. S bumped 0.30 → 0.60 so the
        # overlap with Cdt1 in S-phase reads as a clean yellow rather than
        # a muddy olive (the FUCCI yellow window is the canonical
        # signature of the reporter — Sakaue-Sawano et al. 2008).
        # M-phase value (1.00) is the *total* Geminin protein still present —
        # the renderer redistributes it diffusely after NEBD (see
        # `_render_fucci_nuclear_full` M-phase branch).
        self._fucci_geminin_intensity_values = {0: 0.04, 1: 0.60, 2: 0.90, 3: 1.00}
        self._geminin_intensity = np.full(self.n_cells, 0.04, dtype=float)

        # Post-mitotic dark gap. After cytokinesis there is a brief window
        # (~30 min, ≈ 10-20 % of G1) where both Cdt1 and Geminin are absent
        # — daughters appear unstained until SCF^Cdh1 has cleared residual
        # Geminin and Cdt1 begins to accumulate (Sakaue-Sawano et al. 2008
        # Cell, Fig. 3 timecourse). Without this, every freshly-divided
        # nucleus jumps straight to Cdt1=0.95 and the gallery never shows
        # the canonical "dark daughter pair → red doublet" sequence.
        # Per-cell timer counts down from `_post_mitotic_gap_steps`.
        self._fucci_post_mitotic_gap_steps = max(
            1.0, 0.20 * float(self._fucci_durations[0])
        )
        self._fucci_post_mitotic_timer = np.zeros(self.n_cells, dtype=float)

        # Per-cell intercellular expression heterogeneity — real FUCCI cells
        # vary 2-3x in expression level due to integration site / lentiviral
        # copy number. Lognormal noise around 1.0, applied as a multiplier
        # on top of phase-determined intensity. Kept stable across divisions
        # (daughter copies parent's level) so lineages stay coherent.
        self._fucci_expr_noise = self.rng.lognormal(
            mean=0.0, sigma=0.35, size=self.n_cells
        ).clip(0.4, 2.5)

        # Apply initial intensities
        self._apply_fucci_intensities()

        # Register hooks
        self._step_hooks.append(self._advance_fucci)
        if self._geminin_mode_id is not None:
            self._render_hooks[self._geminin_mode_id] = self._render_fucci_geminin_full
        if self._cdt1_mode_id is not None:
            self._render_hooks[self._cdt1_mode_id] = self._render_fucci_cdt1_full
        self._divide_hooks.append(self._fucci_on_divide)

    def _render_fucci_nuclear_full(self, intensity_arr,
                                    rng_offset: int = 0,
                                    brightness_scale: float = 235.0,
                                    apply_expr_noise: bool = True,
                                    mitotic_redistribute: bool = False) -> np.ndarray:
        """Generic FUCCI nuclear render — used by both Cdt1 and Geminin.

        Both channels are NLS-fusion proteins (nuclear-only) during
        interphase. Render style: elliptical nuclei (not perfect circles),
        per-cell deterministic chromatin texture, nucleolar exclusion spots,
        faint shot-noise floor. Texture seed differs per channel via
        `rng_offset` so the two channels don't have identical speckle.

        Set apply_expr_noise=False if `intensity_arr` already incorporates
        per-cell heterogeneity (e.g. `nucleus_intensity`, which is
        multiplied by expr_noise inside _apply_fucci_intensities).

        `mitotic_redistribute=True` (Geminin only) switches the rendering
        for cells in M-phase to a DIFFUSE cell-wide signal — the canonical
        post-NEBD appearance: real Geminin escapes the dissolved nuclear
        envelope and floods the cytoplasm before APC^Cdh1 clears it
        (Sakaue-Sawano et al. 2008 Cell, Fig. 1; Frontiers Cardiovasc Med
        2022 cardiomyocyte FUCCI). This is the most diagnostic visual
        difference between G2 and M in 2-color FUCCI imaging — without
        it, G2 and M nuclei are indistinguishable.
        """
        from scipy.ndimage import gaussian_filter
        s = self.internal_scale
        buf = np.zeros((self._ih, self._iw), dtype=np.float32)

        n_cells = len(self.alive)
        nuc_radii = getattr(self, 'nucleus_radii', None)
        expr_noise = getattr(self, '_fucci_expr_noise', None)
        phases = getattr(self, '_fucci_phase', None)
        nuc_fraction = float(getattr(self, 'nucleus_fraction', 0.30) or 0.30)

        for i in range(n_cells):
            if not self.alive[i]:
                continue
            cx_i = int(round(float(self.centers[i][0]) * s))
            cy_i = int(round(float(self.centers[i][1]) * s))
            nuc_r = float(nuc_radii[i]) if (nuc_radii is not None and i < len(nuc_radii)) else 15.0
            nr_i = max(2, int(round(nuc_r * s)))
            base_int = float(intensity_arr[i]) \
                if (intensity_arr is not None and i < len(intensity_arr)) else 0.04
            if apply_expr_noise and expr_noise is not None and i < len(expr_noise):
                base_int = base_int * float(expr_noise[i])
            brightness = base_int * brightness_scale

            if not (0 <= cx_i < self._iw and 0 <= cy_i < self._ih and nr_i > 0):
                continue

            # M-phase NEBD redistribution (Geminin channel only). Geminin
            # escapes the nucleus when the envelope dissolves; total signal
            # spreads over the whole cell footprint, so per-pixel peak drops
            # ~3× while the affected area grows ~5-10×. Render a soft
            # diffuse disk (no chromocenters, no nucleolar holes) at the
            # cell footprint scale and continue to the next cell.
            in_mitosis = (mitotic_redistribute and phases is not None
                          and i < len(phases) and int(phases[i]) == 3)
            if in_mitosis:
                # Diffuse cytoplasmic Geminin pool. Real M-phase cells
                # round up; the dispersed signal occupies ~2× the nucleus
                # footprint, not the full Voronoi cell — at 20× confluent
                # density the Voronoi-sized halo merges every cell into a
                # featureless green field. Keep the diffuse disk to ~1.7×
                # nucleus radius so neighbouring nuclei stay distinguishable.
                cr_i = max(nr_i + 2, int(round(nr_i * 1.7)))
                # Diffuse signal: peak ~0.55× the original nucleus brightness
                # (same protein pool spread over ~2.9× area). The result is
                # a soft round-up glow — visibly different from the oblate
                # nuclear ellipse of G2 (which is tight + textured).
                diffuse_b = brightness * 0.55
                shape_rng = np.random.default_rng(int(self.seed) + i * 17 + 991)
                ax_a_m = max(nr_i + 2, int(round(cr_i * shape_rng.uniform(0.92, 1.06))))
                ax_b_m = max(nr_i + 2, int(round(cr_i * shape_rng.uniform(0.80, 0.92))))
                angle_m = float(shape_rng.uniform(0, 180))
                cv2.ellipse(buf, (cx_i, cy_i), (ax_a_m, ax_b_m),
                            angle_m, 0, 360, float(diffuse_b), -1)
                # Bright residual at the metaphase plate / spindle midline —
                # condensed chromosomes still bind a residue of Geminin in
                # real cells (visible as a compact bar against the diffuse
                # cytoplasmic glow). One short bar per cell, oriented at
                # the metaphase plate angle.
                if diffuse_b > 8:
                    plate_rng = np.random.default_rng(
                        int(self.seed) + i * 23 + 4242 + rng_offset)
                    bar_len = max(2, int(s * plate_rng.uniform(0.8, 1.4)))
                    bar_ang = float(plate_rng.uniform(0, 180))
                    bar_b = min(255.0, brightness * plate_rng.uniform(0.85, 1.0))
                    cv2.ellipse(buf, (cx_i, cy_i),
                                (bar_len, max(1, bar_len // 3)),
                                bar_ang, 0, 360, float(bar_b), -1)
                continue  # skip the interphase nucleus draw + texture

            # Elliptical nucleus — same shape RNG for both channels (same
            # nucleus across fluorophores) so Cdt1 and Geminin overlap
            # geometrically when merged. Real interphase nuclei are
            # visibly oblate (axes ratio ~0.6-0.8) — previous (0.92/0.78)
            # split rendered nuclei as near-perfect circles. Widened to
            # (0.95-1.20) major and (0.55-0.80) minor for a clear
            # short/long-axis distinction.
            # Per-cell RNG via np.random.default_rng(int(seed+...)) — never
            # hash(small_int) which collapses to constant for low ints.
            shape_rng = np.random.default_rng(int(self.seed) + i * 17 + 991)
            ax_a = max(2, int(round(nr_i * shape_rng.uniform(0.95, 1.20))))
            ax_b = max(2, int(round(nr_i * shape_rng.uniform(0.55, 0.80))))
            angle = float(shape_rng.uniform(0, 180))
            cv2.ellipse(buf, (cx_i, cy_i), (ax_a, ax_b),
                        angle, 0, 360, brightness, -1)

            # Faint nucleoplasm texture — every nucleus shows a low-amplitude
            # speckle pattern from chromatin packing density. Add per-pixel
            # multiplicative noise inside the bounding box of the ellipse.
            # Real DAPI / FUCCI nuclei have CV ~0.15-0.25 from chromocenter
            # density variation; here we add ~12% modulation so the body
            # doesn't read as a dead-flat fill. Per-cell RNG so the texture
            # is stable across calls but different cell-to-cell.
            if brightness > 25:
                tex_seed = int(self.seed) + i * 17 + 991 + rng_offset
                tex_rng = np.random.default_rng(tex_seed)
                bbx = max(0, cx_i - ax_a)
                bby = max(0, cy_i - ax_a)
                bex = min(self._iw, cx_i + ax_a + 1)
                bey = min(self._ih, cy_i + ax_a + 1)
                if bex > bbx and bey > bby:
                    h_box = bey - bby
                    w_box = bex - bbx
                    # Generate low-frequency speckle by upsampling small noise
                    coarse = tex_rng.normal(
                        0.0, 1.0, size=(max(2, h_box // 3), max(2, w_box // 3))
                    ).astype(np.float32)
                    speckle = cv2.resize(coarse, (w_box, h_box),
                                         interpolation=cv2.INTER_LINEAR)
                    # Mask to the existing nucleus body (only modulate filled px)
                    sub = buf[bby:bey, bbx:bex]
                    nuc_mask = sub > (brightness * 0.5)
                    sub_mod = sub.copy()
                    sub_mod[nuc_mask] *= (1.0 + 0.12 * speckle[nuc_mask])
                    buf[bby:bey, bbx:bex] = sub_mod

                # Bright chromocenters — denser than before (5-12 instead of
                # 3-8) and slightly brighter so they read as chromatin foci
                # rather than dust. Real FUCCI cells show 8-15 chromocenters
                # per H&E nucleus (heterochromatin clumps at NL).
                n_foci = int(tex_rng.integers(5, 12))
                for _ in range(n_foci):
                    r = tex_rng.uniform(0.0, 0.7) * ax_b
                    th = tex_rng.uniform(0, 2 * np.pi)
                    fx = int(cx_i + r * np.cos(th))
                    fy = int(cy_i + r * np.sin(th))
                    fr = max(1, int(s * tex_rng.uniform(0.35, 0.85)))
                    if 0 <= fx < self._iw and 0 <= fy < self._ih:
                        bright_focus = min(255.0, brightness * tex_rng.uniform(1.20, 1.45))
                        cv2.circle(buf, (fx, fy), fr,
                                   float(bright_focus), -1, cv2.LINE_AA)
                # Nucleolar exclusion — same RNG seed across channels so
                # the dark nucleolus shows up at the same spot in both
                # fluorophores (real biology: nucleoli are real holes).
                # Slightly larger holes (×1.0-1.6) so they read at viewport
                # scale, and 1-3 instead of 1-2 (real cells have 2-4).
                n_nuclei = int(shape_rng.integers(1, 4))
                for _ in range(n_nuclei):
                    r = shape_rng.uniform(0.0, 0.45) * ax_b
                    th = shape_rng.uniform(0, 2 * np.pi)
                    nx = int(cx_i + r * np.cos(th))
                    ny = int(cy_i + r * np.sin(th))
                    nr_holer = max(1, int(s * shape_rng.uniform(1.0, 1.6)))
                    if 0 <= nx < self._iw and 0 <= ny < self._ih:
                        # Deeper hole (×0.30 instead of ×0.45) so the
                        # nucleolar shadow reads against bright nucleoplasm.
                        dark = brightness * 0.30
                        cv2.circle(buf, (nx, ny), nr_holer,
                                   float(dark), -1, cv2.LINE_AA)

        sigma = max(0.7 * s, 1.4)
        if buf.max() > 0:
            buf = gaussian_filter(buf, sigma=sigma)

        if buf.max() > 0:
            noise_rng = np.random.default_rng(
                self.seed + self._snap_count + 7777 + rng_offset)
            noise = noise_rng.normal(2.5, 1.2, size=buf.shape).astype(np.float32)
            buf = buf + noise

        img_g = np.clip(buf, 0, 255).astype(np.uint8)
        return cv2.merge([img_g, img_g, img_g])

    def _render_fucci_geminin_full(self) -> np.ndarray:
        """Render mVenus-Geminin channel.

        Nuclear in S/G2 (NLS-fusion); diffuses into the cytoplasm during
        M-phase after nuclear-envelope breakdown (mitotic_redistribute=True).
        """
        return self._render_fucci_nuclear_full(
            getattr(self, '_geminin_intensity', None),
            rng_offset=0, brightness_scale=235.0,
            mitotic_redistribute=True,
        )

    # ──────────────────────────────────────────────────────────
    # Sensor-level camera grain for FUCCI fluorescence channels
    # ──────────────────────────────────────────────────────────
    #
    # FUCCI extra channels are not in self._pipeline so they bypass the
    # standard read-noise / shot-noise stage. Without this, dark areas
    # render as dead-flat 0 — visibly fake against any real epi-fluorescence
    # frame (e.g. Sakaue-Sawano FUCCI2 panels show ~1-2% dark-frame grain
    # over a 0-65k counts range; on uint8 that's ~1.5 counts RMS).
    #
    # Apply at *viewport* scale (after the internal_scale=4 downsample)
    # because per-pixel noise added at internal scale is averaged into
    # invisibility by the resize. See realism-audit notes:
    # "Pixel-scale noise applied at internal resolution gets damped ~4×".

    def _make_fucci_fpn(self, shape) -> np.ndarray:
        """Cached fixed-pattern dark-frame texture at viewport resolution.

        Real sCMOS cameras (Hamamatsu Orca-Flash 4.0, Andor Zyla) have a
        stable per-pixel offset texture: each pixel has a fixed dark
        offset that survives flat-field correction. We model this with
        a fixed Gaussian texture (~1.4 counts RMS) plus a faint column
        stripe pattern characteristic of line-by-line readout.
        """
        cache = getattr(self, "_fucci_fpn_cache", None)
        if cache is not None and cache[0] == shape:
            return cache[1]
        rng = np.random.default_rng(int(self.seed) + 5151)
        fpn = rng.normal(0.0, 1.4, shape).astype(np.float32)
        col = rng.normal(0.0, 0.35, (1, shape[1])).astype(np.float32)
        composite = fpn + col
        self._fucci_fpn_cache = (shape, composite)
        return composite

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Add viewport-scale camera grain on FUCCI extra channels only.

        BF / phase-contrast (mode 0) and other voronoi channels are
        handled by the parent pipeline (already noised). Modes 3 (Geminin)
        and 4 (Cdt1) come straight from the extra-channel cache without
        going through self._pipeline, so they would render dead-flat
        without this override.
        """
        # Convert BGR→GRAY first if 3-channel
        if viewport.ndim == 3:
            viewport = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        # Only the FUCCI extra channels need the synthetic grain — all
        # other modes already have OpticalPipeline noise applied upstream.
        gem_id = getattr(self, "_geminin_mode_id", None)
        cdt1_id = getattr(self, "_cdt1_mode_id", None)
        if self.mode in (gem_id, cdt1_id) and self.mode is not None:
            shape = viewport.shape
            fpn = self._make_fucci_fpn(shape)
            # Per-frame shot-noise texture (independent each snap, scales
            # weakly with signal level; here we just use a small additive
            # term ~1.0 counts so the dark area never sits at exact 0).
            shot_rng = np.random.default_rng(
                int(self.seed) + int(getattr(self, "_snap_count", 0)) + 8888
            )
            shot = shot_rng.normal(0.0, 1.0, shape).astype(np.float32)
            # Small pedestal so the darkest pixel isn't 0 — real cameras
            # have a 100-200 count bias subtracted in software, but on
            # uint8 a ~3-count floor produces visible dark-zone grain.
            out = viewport.astype(np.float32) + fpn + shot + 3.0
            return np.clip(out, 0, 255).astype(np.uint8)
        return viewport

    def _render_fucci_cdt1_full(self) -> np.ndarray:
        """Render mCherry-Cdt1 channel (nuclear, G1-bright).

        Reads from `nucleus_intensity` because `_apply_fucci_intensities`
        already wrote phase-correct Cdt1 levels there (with heterogeneity
        baked in — so apply_expr_noise=False here to avoid double-scaling).
        brightness_scale 215 gives slightly less peak than Geminin since
        mCherry has lower QY than mVenus IRL.
        """
        return self._render_fucci_nuclear_full(
            self.nucleus_intensity, rng_offset=4242,
            brightness_scale=215.0,
            apply_expr_noise=False,
        )

    def _apply_fucci_intensities(self):
        """Update nucleus/membrane intensities based on current FUCCI phase.

        Per-cell expression heterogeneity (`_fucci_expr_noise`) is applied
        as a multiplier on top of the phase-determined intensity, so the
        FOV shows realistic intercellular variability at every timepoint.
        """
        if not getattr(self, '_fucci_enabled', False):
            return

        arrest_phase = getattr(self, '_fucci_arrest_phase', None)
        expr_noise = getattr(self, '_fucci_expr_noise', None)

        for i in range(self.n_cells):
            if not self.alive[i]:
                continue
            phase = self._fucci_phase[i]
            timer = self._fucci_timer[i]
            duration = self._fucci_durations[phase]

            # Smooth transitions: interpolate toward next phase intensity
            next_phase = (phase + 1) % 4
            progress = timer / max(1, duration)  # 0→1 within phase

            # Arrested cells: show pure arrest-phase intensity
            # (don't interpolate toward next phase).
            if (arrest_phase is not None and phase == arrest_phase
                    and timer >= duration):
                progress = 0.0

            # Interpolate from current to next phase (smooth ramp)
            nuc_curr = self._fucci_nuc_intensity[phase]
            nuc_next = self._fucci_nuc_intensity[next_phase]
            nuc_val = nuc_curr + (nuc_next - nuc_curr) * progress
            # Apply per-cell expression heterogeneity (Cdt1 channel)
            if expr_noise is not None and i < len(expr_noise):
                nuc_val = nuc_val * float(expr_noise[i])

            # Post-mitotic dark gap — cells fresh out of cytokinesis are
            # transiently dark in BOTH channels. Smooth fade-in over the
            # gap window so the ramp doesn't pop discontinuously.
            gap_remaining = float(getattr(self, '_fucci_post_mitotic_timer',
                                           np.zeros(self.n_cells))[i]) \
                if hasattr(self, '_fucci_post_mitotic_timer') \
                and i < len(self._fucci_post_mitotic_timer) else 0.0
            gap_full = float(getattr(self, '_fucci_post_mitotic_gap_steps', 1.0))
            if gap_remaining > 0:
                gap_scale = max(0.0, 1.0 - gap_remaining / max(1e-3, gap_full))
                nuc_val *= gap_scale
            self.nucleus_intensity[i] = float(np.clip(nuc_val, 0.0, 1.0))

            mem_curr = self._fucci_mem_intensity[phase]
            mem_next = self._fucci_mem_intensity[next_phase]
            self.membrane_intensity[i] = mem_curr + (mem_next - mem_curr) * progress

            # Geminin channel: step function (no interpolation) for clear S/G2 separation
            if hasattr(self, '_geminin_intensity') and i < len(self._geminin_intensity):
                gem_vals = getattr(self, '_fucci_geminin_intensity_values',
                                   {0: 0.04, 1: 0.30, 2: 0.90, 3: 1.00})
                gem_v = gem_vals.get(phase, 0.04)
                # Geminin also dark during the post-mitotic gap (real Geminin
                # is degraded by APC^Cdh1 at anaphase before Cdt1 reappears).
                if gap_remaining > 0:
                    gem_v *= max(0.0, 1.0 - gap_remaining / max(1e-3, gap_full))
                self._geminin_intensity[i] = gem_v

    def _advance_fucci(self, dt: float):
        """Advance cell cycle phases by dt time units."""
        if not getattr(self, '_fucci_enabled', False):
            return

        # Track drug arrest delay (accumulated time, not step count)
        arrest_phase = getattr(self, '_fucci_arrest_phase', None)
        if arrest_phase is not None:
            delay = getattr(self, '_fucci_arrest_delay', 0)
            elapsed = getattr(self, '_fucci_arrest_step', 0)
            self._fucci_arrest_step = elapsed + dt
            drug_active = (elapsed >= delay)
        else:
            drug_active = False

        divisions = []  # (parent_idx,) for cells that complete M phase

        # Decrement post-mitotic dark-gap timer for every alive cell (clamped
        # at 0). Cells that just divided will have this set to gap_steps in
        # the division block below.
        if hasattr(self, '_fucci_post_mitotic_timer'):
            self._fucci_post_mitotic_timer = np.maximum(
                0.0, self._fucci_post_mitotic_timer - dt
            )

        for i in range(self.n_cells):
            if not self.alive[i]:
                continue
            if self.apoptosis_stage[i] > 0:
                continue  # dying cells don't progress

            self._fucci_timer[i] += dt
            phase = self._fucci_phase[i]
            duration = self._fucci_durations[phase]

            if self._fucci_timer[i] >= duration:
                # Check drug arrest: block transition FROM arrested phase
                if drug_active and phase == arrest_phase:
                    # Cell is stuck — timer stays at max (arrested)
                    self._fucci_timer[i] = duration
                    continue

                # Phase transition
                self._fucci_timer[i] = 0

                if phase == 3:  # M → G1 (completed mitosis)
                    self._fucci_phase[i] = 0
                    if self._fucci_division_on_m:
                        divisions.append(i)
                else:
                    self._fucci_phase[i] = phase + 1

        # Handle divisions from M-phase completion
        gap_steps = float(getattr(self, '_fucci_post_mitotic_gap_steps', 1.0))
        for parent in divisions:
            angle = self.rng.uniform(0, 2 * np.pi)
            offset = 5.0
            new_center = self.centers[parent] + np.array([
                np.cos(angle), np.sin(angle)
            ]) * offset
            new_center[0] = np.clip(new_center[0], 10, self.width - 10)
            new_center[1] = np.clip(new_center[1], 10, self.height - 10)

            # Parent enters post-mitotic dark gap too (it's now a daughter).
            if hasattr(self, '_fucci_post_mitotic_timer') \
                    and parent < len(self._fucci_post_mitotic_timer):
                self._fucci_post_mitotic_timer[parent] = gap_steps

            # Try to recycle a ghost cell slot
            ghost_indices = np.where(~self.alive & ~self._renderable)[0]
            if len(ghost_indices) > 0:
                gi = ghost_indices[0]
                self.centers[gi] = new_center
                self.alive[gi] = True
                self._renderable[gi] = True
                self.has_nucleus_marker[gi] = self.has_nucleus_marker[parent]
                self.has_membrane_marker[gi] = self.has_membrane_marker[parent]
                self.apoptosis_stage[gi] = 0
                # Daughter starts in G1
                self._fucci_phase[gi] = 0
                self._fucci_timer[gi] = 0
                if hasattr(self, '_fucci_post_mitotic_timer') \
                        and gi < len(self._fucci_post_mitotic_timer):
                    self._fucci_post_mitotic_timer[gi] = gap_steps
            else:
                # Array extension handled by _fucci_on_divide hook
                # (registered in enable_fucci_reporter), which fires from
                # inside _divide_append_one.
                self._divide_append_one(parent, new_center)

        # Update intensities after phase changes
        self._apply_fucci_intensities()
        # Update FUCCI extra-channel images so per-snap state is fresh
        # (the lazy render-hook path is also wired, but updating the
        # cached image here keeps static snaps synced too).
        if hasattr(self, '_geminin_mode_id') and self._geminin_mode_id is not None:
            gem_img = self._render_fucci_geminin_full()
            if hasattr(self, '_extra_channels') and self._geminin_mode_id in self._extra_channels:
                self._extra_channels[self._geminin_mode_id]['image'] = gem_img
        if hasattr(self, '_cdt1_mode_id') and self._cdt1_mode_id is not None:
            cdt1_img = self._render_fucci_cdt1_full()
            if hasattr(self, '_extra_channels') and self._cdt1_mode_id in self._extra_channels:
                self._extra_channels[self._cdt1_mode_id]['image'] = cdt1_img

    def get_fucci_state(self):
        """Return per-cell FUCCI reporter state for ground truth.

        Returns:
            dict with:
                phases: array of phase indices (0=G1, 1=S, 2=G2, 3=M)
                phase_names: array of phase name strings
                phase_counts: dict mapping phase name → count of alive cells
                timers: array of steps spent in current phase
                mean_nuc_intensity: mean nucleus intensity of alive cells
                mean_mem_intensity: mean membrane intensity of alive cells
        """
        if not getattr(self, '_fucci_enabled', False):
            return {"error": "FUCCI not enabled"}

        alive_mask = self.alive[:self.n_cells]
        phases = self._fucci_phase[:self.n_cells]
        timers = self._fucci_timer[:self.n_cells]

        phase_counts = {}
        for phase_idx, name in self._fucci_phase_names.items():
            phase_counts[name] = int(((phases == phase_idx) & alive_mask).sum())

        phase_names = np.array([self._fucci_phase_names[p] for p in phases])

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
        """Block cell cycle progression at a specific phase.

        Simulates a drug that arrests cells at a checkpoint:
          - arrest_phase=0: G1 arrest (e.g. CDK4/6 inhibitor like palbociclib)
          - arrest_phase=1: S-phase arrest (e.g. hydroxyurea, aphidicolin)
          - arrest_phase=2: G2 arrest (e.g. CDK1 inhibitor)
          - arrest_phase=3: M arrest (e.g. nocodazole, taxol)

        Cells already past the arrest point continue normally until they
        cycle back to the arrested phase.

        Args:
            arrest_phase: Phase index (0=G1, 1=S, 2=G2, 3=M) to block at.
            arrest_delay: Number of steps before drug takes effect (default 0).
        """
        if not getattr(self, '_fucci_enabled', False):
            raise RuntimeError("Must enable FUCCI reporter before setting drug arrest")
        self._fucci_arrest_phase = arrest_phase
        self._fucci_arrest_delay = arrest_delay
        self._fucci_arrest_step = 0.0  # accumulated time since drug applied

    def clear_drug_arrest(self):
        """Remove drug arrest, allowing cells to resume cycling."""
        self._fucci_arrest_phase = None
        self._fucci_arrest_delay = 0

    def _fucci_on_divide(self, parent_idx: int):
        """Propagate FUCCI state to newly appended daughter cell.

        Daughter inherits parent's expression-level noise (lineage coherence),
        starts in G1, and enters the post-mitotic dark gap so both probes
        are transiently absent (the canonical "dark daughter pair" interval
        between cytokinesis and Cdt1 reaccumulation — Sakaue-Sawano 2008).
        """
        if hasattr(self, '_geminin_intensity'):
            gem_vals = getattr(self, '_fucci_geminin_intensity_values',
                               {0: 0.04, 1: 0.30, 2: 0.90, 3: 1.00})
            self._geminin_intensity = np.concatenate([
                self._geminin_intensity, [gem_vals.get(0, 0.04)]])
        if hasattr(self, '_fucci_expr_noise'):
            parent_noise = float(self._fucci_expr_noise[parent_idx]) \
                if parent_idx < len(self._fucci_expr_noise) else 1.0
            # Slight perturbation around parent (lineage drift)
            child_rng = np.random.default_rng(self.seed + parent_idx * 311)
            child_noise = float(np.clip(parent_noise * child_rng.lognormal(0.0, 0.10),
                                         0.4, 2.5))
            self._fucci_expr_noise = np.concatenate([
                self._fucci_expr_noise, [child_noise]])
        # Extend the post-mitotic dark-gap timer for the daughter and reset
        # the parent's so both freshly-divided cells are transiently dark.
        # This handles the case where _divide_append_one is invoked from a
        # path other than the FucciSim M-phase block (e.g. voronoi's own
        # division loop in tissue_dynamics) — the hook fires once per
        # newly-added cell.
        if hasattr(self, '_fucci_post_mitotic_timer'):
            gap_steps = float(getattr(self, '_fucci_post_mitotic_gap_steps', 1.0))
            if parent_idx < len(self._fucci_post_mitotic_timer):
                self._fucci_post_mitotic_timer[parent_idx] = gap_steps
            self._fucci_post_mitotic_timer = np.concatenate([
                self._fucci_post_mitotic_timer, [gap_steps]])
        # Phase / timer arrays must also extend to cover the new cell when
        # division happens through the voronoi path (FucciSim's internal
        # divisions handle their own extension, but the voronoi-path
        # divisions in tissue_dynamics call _divide_append_one without
        # touching the FUCCI arrays).
        if hasattr(self, '_fucci_phase') \
                and len(self._fucci_phase) < self.n_cells:
            n_missing = self.n_cells - len(self._fucci_phase)
            self._fucci_phase = np.concatenate([
                self._fucci_phase, np.zeros(n_missing, dtype=int)])
            self._fucci_timer = np.concatenate([
                self._fucci_timer, np.zeros(n_missing, dtype=float)])
