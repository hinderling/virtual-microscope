"""FUCCI cell-cycle reporter — backend-specific tissue simulation."""

import numpy as np
import cv2
from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim


class FucciSim(DynamicVoronoiSim):
    """DynamicVoronoiSim with FUCCI cell-cycle reporter."""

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
        # is sharp. Boosted G1 intensity slightly so dim agents see it cleanly
        # without saturating brighter cells.
        self._fucci_nuc_intensity = {
            0: 0.95,   # G1: mCherry-Cdt1 bright (nuclear-localized)
            1: 0.45,   # S: Cdt1 being degraded (overlap period — yellow merge)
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
        # Avoids S/G2 boundary confusion. G1=0.04, S=0.30, G2=0.90, M=1.00.
        # Sharper gap at threshold ~0.6 separates G1 from S/G2/M.
        self._fucci_geminin_intensity_values = {0: 0.04, 1: 0.30, 2: 0.90, 3: 1.00}
        self._geminin_intensity = np.full(self.n_cells, 0.04, dtype=float)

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
                                    apply_expr_noise: bool = True) -> np.ndarray:
        """Generic FUCCI nuclear render — used by both Cdt1 and Geminin.

        Both channels are NLS-fusion proteins (nuclear-only). Render style:
        elliptical nuclei (not perfect circles), per-cell deterministic
        chromatin texture, nucleolar exclusion spots, faint shot-noise
        floor. Texture seed differs per channel via `rng_offset` so the
        two channels don't have identical speckle (they correspond to
        different fluorophores, so noise is independent).

        Set apply_expr_noise=False if `intensity_arr` already incorporates
        per-cell heterogeneity (e.g. `nucleus_intensity`, which is
        multiplied by expr_noise inside _apply_fucci_intensities).
        """
        from scipy.ndimage import gaussian_filter
        s = self.internal_scale
        buf = np.zeros((self._ih, self._iw), dtype=np.float32)

        n_cells = len(self.alive)
        nuc_radii = getattr(self, 'nucleus_radii', None)
        expr_noise = getattr(self, '_fucci_expr_noise', None)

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

            # Elliptical nucleus — same shape RNG for both channels (same
            # nucleus across fluorophores) so Cdt1 and Geminin overlap
            # geometrically when merged.
            shape_rng = np.random.default_rng(self.seed + i * 17 + 991)
            ax_a = max(2, int(round(nr_i * shape_rng.uniform(0.92, 1.10))))
            ax_b = max(2, int(round(nr_i * shape_rng.uniform(0.78, 0.95))))
            angle = float(shape_rng.uniform(0, 180))
            cv2.ellipse(buf, (cx_i, cy_i), (ax_a, ax_b),
                        angle, 0, 360, brightness, -1)

            # Texture — per-fluorophore RNG (foci are not at identical
            # positions across channels because the speckle is photon noise,
            # not real chromatin co-localization at this resolution).
            tex_rng = np.random.default_rng(self.seed + i * 17 + 991 + rng_offset)
            if brightness > 30:
                n_foci = int(tex_rng.integers(3, 8))
                for _ in range(n_foci):
                    r = tex_rng.uniform(0.0, 0.7) * ax_b
                    th = tex_rng.uniform(0, 2 * np.pi)
                    fx = int(cx_i + r * np.cos(th))
                    fy = int(cy_i + r * np.sin(th))
                    fr = max(1, int(s * tex_rng.uniform(0.4, 0.9)))
                    if 0 <= fx < self._iw and 0 <= fy < self._ih:
                        bright_focus = min(255.0, brightness * tex_rng.uniform(1.15, 1.35))
                        cv2.circle(buf, (fx, fy), fr,
                                   float(bright_focus), -1, cv2.LINE_AA)
                # Nucleolar exclusion — same RNG seed across channels so
                # the dark nucleolus shows up at the same spot in both
                # fluorophores (real biology: nucleoli are real holes).
                n_nuclei = int(shape_rng.integers(1, 3))
                for _ in range(n_nuclei):
                    r = shape_rng.uniform(0.0, 0.4) * ax_b
                    th = shape_rng.uniform(0, 2 * np.pi)
                    nx = int(cx_i + r * np.cos(th))
                    ny = int(cy_i + r * np.sin(th))
                    nr_holer = max(1, int(s * shape_rng.uniform(0.6, 1.2)))
                    if 0 <= nx < self._iw and 0 <= ny < self._ih:
                        dark = brightness * 0.45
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
        """Render mVenus-Geminin channel (nuclear, S/G2/M-bright)."""
        return self._render_fucci_nuclear_full(
            getattr(self, '_geminin_intensity', None),
            rng_offset=0, brightness_scale=235.0,
        )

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
            self.nucleus_intensity[i] = float(np.clip(nuc_val, 0.0, 1.0))

            mem_curr = self._fucci_mem_intensity[phase]
            mem_next = self._fucci_mem_intensity[next_phase]
            self.membrane_intensity[i] = mem_curr + (mem_next - mem_curr) * progress

            # Geminin channel: step function (no interpolation) for clear S/G2 separation
            if hasattr(self, '_geminin_intensity') and i < len(self._geminin_intensity):
                gem_vals = getattr(self, '_fucci_geminin_intensity_values',
                                   {0: 0.04, 1: 0.30, 2: 0.90, 3: 1.00})
                self._geminin_intensity[i] = gem_vals.get(phase, 0.04)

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
        for parent in divisions:
            angle = self.rng.uniform(0, 2 * np.pi)
            offset = 5.0
            new_center = self.centers[parent] + np.array([
                np.cos(angle), np.sin(angle)
            ]) * offset
            new_center[0] = np.clip(new_center[0], 10, self.width - 10)
            new_center[1] = np.clip(new_center[1], 10, self.height - 10)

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
            else:
                self._divide_append_one(parent, new_center)
                # Extend FUCCI arrays for new cell
                self._fucci_phase = np.concatenate([self._fucci_phase, [0]])
                self._fucci_timer = np.concatenate([self._fucci_timer, [0]])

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

        Daughter inherits parent's expression-level noise (lineage coherence)
        and starts in G1 with corresponding geminin intensity.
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
