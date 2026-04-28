"""
GelDocSim — Gel electrophoresis / Western blot imaging simulator.

Simulates gel images as they would appear on a gel documentation system.
Supports:
  - SDS-PAGE (Coomassie blue staining) — blue bands on pale background
  - Western blot (chemiluminescent) — bright bands on dark background
  - Agarose (EtBr/UV transillumination) — bright bands on dark background

This is fundamentally different from microscopy: instead of cells in a
spatial field, the agent sees protein/DNA bands in gel lanes and must perform
band detection, molecular weight calibration, and densitometry.

Single channel: always returns the gel image.
Objective zoom: 10x=full gel, 20x=4 lanes, 40x=2 lanes.
No stage panning — always centered.

Usage via SimulationBridge:
    sim = GelDocSim(n_lanes=8, gel_type='western', seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2


# Molecular weight ladder (kDa) — standard protein ladder
MW_LADDER_BROAD = [250, 150, 100, 75, 50, 37, 25, 20, 15, 10]
MW_LADDER_PRECISION = [260, 160, 110, 80, 60, 50, 40, 30, 20, 15, 10]

# DNA size ladder (bp)
DNA_LADDER_1KB = [10000, 8000, 6000, 5000, 4000, 3000, 2000, 1500, 1000, 750, 500, 250]
DNA_LADDER_100BP = [1000, 900, 800, 700, 600, 500, 400, 300, 200, 100]

# Migration distance follows log-linear relationship:
# distance = a - b * log10(MW)   (higher MW → less migration)

# Gel color schemes
COOMASSIE_BG = np.array([220, 225, 235], dtype=np.float32)     # pale blue-gray
COOMASSIE_BAND = np.array([40, 50, 130], dtype=np.float32)     # Coomassie blue
COOMASSIE_LANE_BG = np.array([230, 232, 240], dtype=np.float32)  # lane background

WESTERN_BG = np.array([15, 15, 20], dtype=np.float32)          # dark background
WESTERN_BAND = np.array([240, 240, 220], dtype=np.float32)     # chemiluminescence
WESTERN_LANE_BG = np.array([18, 18, 22], dtype=np.float32)     # lane background

AGAROSE_BG = np.array([10, 10, 12], dtype=np.float32)          # UV transilluminator dark
AGAROSE_BAND = np.array([255, 180, 60], dtype=np.float32)      # EtBr orange fluorescence
AGAROSE_LANE_BG = np.array([14, 12, 14], dtype=np.float32)     # lane background


# ── Protein experiment presets ──────────────────────────────────────────

DEFAULT_EXPERIMENT = {
    "name": "Drug dose-response",
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Control", "bands": {50: 1.0, 37: 0.8, 25: 0.3}},
        {"label": "Drug 1x", "bands": {50: 0.7, 37: 0.8, 25: 0.3}},
        {"label": "Drug 2x", "bands": {50: 0.4, 37: 0.7, 25: 0.3}},
        {"label": "Drug 4x", "bands": {50: 0.15, 37: 0.6, 25: 0.3}},
        {"label": "Drug 8x", "bands": {50: 0.05, 37: 0.4, 25: 0.3}},
        {"label": "Recovery", "bands": {50: 0.6, 37: 0.75, 25: 0.3}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

APOPTOSIS_EXPERIMENT = {
    "name": "Apoptosis markers (UV-induced)",
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Ctrl 2h", "bands": {116: 0.9, 89: 0.05, 42: 0.85, 26: 0.7, 19: 0.05, 17: 0.05, 12: 0.1}},
        {"label": "UV 2h", "bands": {116: 0.5, 89: 0.4, 42: 0.80, 26: 0.4, 19: 0.3, 17: 0.25, 12: 0.5}},
        {"label": "UV 4h", "bands": {116: 0.2, 89: 0.7, 42: 0.75, 26: 0.2, 19: 0.6, 17: 0.5, 12: 0.8}},
        {"label": "UV 6h", "bands": {116: 0.08, 89: 0.85, 42: 0.70, 26: 0.08, 19: 0.8, 17: 0.7, 12: 0.9}},
        {"label": "UV+zVAD", "bands": {116: 0.8, 89: 0.1, 42: 0.82, 26: 0.6, 19: 0.08, 17: 0.06, 12: 0.2}},
        {"label": "Ctrl 6h", "bands": {116: 0.85, 89: 0.06, 42: 0.83, 26: 0.65, 19: 0.06, 17: 0.05, 12: 0.12}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

SIGNALING_EXPERIMENT = {
    "name": "EGF signaling time course",
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Serum-", "bands": {60: 0.05, 56: 0.8, 54: 0.05, 46: 0.05, 44: 0.08, 42: 0.85}},
        {"label": "EGF 5m", "bands": {60: 0.9, 56: 0.8, 54: 0.1, 46: 0.15, 44: 0.95, 42: 0.85}},
        {"label": "EGF 15m", "bands": {60: 0.7, 56: 0.8, 54: 0.08, 46: 0.1, 44: 0.75, 42: 0.85}},
        {"label": "EGF 30m", "bands": {60: 0.35, 56: 0.8, 54: 0.05, 46: 0.06, 44: 0.4, 42: 0.85}},
        {"label": "EGF 60m", "bands": {60: 0.15, 56: 0.8, 54: 0.04, 46: 0.05, 44: 0.15, 42: 0.85}},
        {"label": "EGF+U0", "bands": {60: 0.85, 56: 0.8, 54: 0.04, 46: 0.05, 44: 0.05, 42: 0.85}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

EXPRESSION_EXPERIMENT = {
    "name": "Recombinant protein expression",
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Uninduced", "bands": {75: 0.3, 50: 0.5, 37: 0.15, 25: 0.6, 20: 0.4, 15: 0.3}},
        {"label": "IPTG 1h", "bands": {75: 0.3, 50: 0.5, 37: 0.4, 25: 0.6, 20: 0.4, 15: 0.3}},
        {"label": "IPTG 2h", "bands": {75: 0.28, 50: 0.45, 37: 0.7, 25: 0.55, 20: 0.38, 15: 0.28}},
        {"label": "IPTG 4h", "bands": {75: 0.25, 50: 0.4, 37: 0.95, 25: 0.5, 20: 0.35, 15: 0.25}},
        {"label": "Soluble", "bands": {75: 0.1, 50: 0.3, 37: 0.6, 25: 0.4, 20: 0.2, 15: 0.15}},
        {"label": "Pellet", "bands": {75: 0.15, 50: 0.1, 37: 0.35, 25: 0.1, 20: 0.15, 15: 0.1}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

# ── DNA experiment presets ──────────────────────────────────────────────

# Restriction digest: plasmid cut with different enzymes
# Vector = 4500 bp, insert = 1200 bp. Different enzymes yield different fragments.
RESTRICTION_DIGEST_EXPERIMENT = {
    "name": "Restriction digest verification",
    "is_dna": True,
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Uncut", "bands": {5700: 0.9}},
        {"label": "EcoRI", "bands": {4500: 0.85, 1200: 0.6}},
        {"label": "BamHI", "bands": {3200: 0.8, 2500: 0.75}},
        {"label": "EcoRI+BamHI", "bands": {3200: 0.8, 1300: 0.65, 1200: 0.6}},
        {"label": "HindIII", "bands": {5700: 0.85}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

# PCR product analysis: different primer pairs, expected sizes
PCR_EXPERIMENT = {
    "name": "PCR product analysis",
    "is_dna": True,
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Gene A", "bands": {850: 0.9}},
        {"label": "Gene B", "bands": {1200: 0.85}},
        {"label": "Gene C", "bands": {420: 0.95}},
        {"label": "Multiplex", "bands": {1200: 0.6, 850: 0.7, 420: 0.8}},
        {"label": "No template", "bands": {}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

# Cloning verification: colony PCR screening for insert
CLONING_EXPERIMENT = {
    "name": "Colony PCR insert screening",
    "is_dna": True,
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Clone 1", "bands": {1500: 0.8}},
        {"label": "Clone 2", "bands": {300: 0.7}},
        {"label": "Clone 3", "bands": {1500: 0.75}},
        {"label": "Clone 4", "bands": {1500: 0.85}},
        {"label": "Clone 5", "bands": {300: 0.65}},
        {"label": "+ctrl", "bands": {1500: 0.9}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

# RT-PCR: gene expression across tissues
RT_PCR_EXPERIMENT = {
    "name": "RT-PCR tissue expression",
    "is_dna": True,
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "Brain", "bands": {600: 0.9, 300: 0.85}},
        {"label": "Liver", "bands": {600: 0.3, 300: 0.9}},
        {"label": "Heart", "bands": {600: 0.7, 300: 0.4}},
        {"label": "Kidney", "bands": {600: 0.5, 300: 0.6}},
        {"label": "Lung", "bands": {600: 0.15, 300: 0.75}},
        {"label": "Ladder", "is_ladder": True},
    ],
}

# Lookup by name
EXPERIMENT_PRESETS = {
    "dose_response": DEFAULT_EXPERIMENT,
    "apoptosis": APOPTOSIS_EXPERIMENT,
    "signaling": SIGNALING_EXPERIMENT,
    "expression": EXPRESSION_EXPERIMENT,
    "restriction_digest": RESTRICTION_DIGEST_EXPERIMENT,
    "pcr": PCR_EXPERIMENT,
    "cloning": CLONING_EXPERIMENT,
    "rt_pcr": RT_PCR_EXPERIMENT,
}


class GelDocSim:
    """Gel electrophoresis / western blot simulator.

    Parameters
    ----------
    n_lanes : int
        Number of lanes (including ladder lanes).
    gel_type : str
        'coomassie' for SDS-PAGE or 'western' for chemiluminescent blot.
    experiment : dict, optional
        Experiment definition with conditions and band patterns.
    ladder : list of float
        Molecular weight markers (kDa) for the ladder lane.
    seed : int
        Random seed for reproducible noise and artifacts.
    viewport_width, viewport_height : int
        Output image dimensions.
    """

    def __init__(
        self,
        n_lanes: int = 8,
        gel_type: str = "western",
        experiment=None,
        ladder: list = None,
        seed: int = 42,
        viewport_width: int = 512,
        viewport_height: int = 512,
    ):
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self.n_lanes = n_lanes
        self.gel_type = gel_type
        self.rgb_mode = True
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height

        # SimulationBridge interface
        self.mode = 0
        self.camera_offset = [0, 0]
        self.state_devices = {}
        self.current_objectiv = 10
        self._objectif_dict = {"10x": 10, "20x": 20, "40x": 40}

        # Gel geometry (internal coordinates)
        self.internal_scale = 4
        self._gel_width = 512  # world units
        self._gel_height = 512
        self._iw = self._gel_width * self.internal_scale
        self._ih = self._gel_height * self.internal_scale

        # Experiment (accept dict or preset name string)
        if isinstance(experiment, str):
            self._experiment = EXPERIMENT_PRESETS.get(experiment, DEFAULT_EXPERIMENT)
        else:
            self._experiment = experiment or DEFAULT_EXPERIMENT
        self._is_dna = self._experiment.get("is_dna", False)
        self._conditions = self._experiment["conditions"][:n_lanes]
        while len(self._conditions) < n_lanes:
            self._conditions.append({"label": "Empty", "bands": {}})

        # Auto-select gel type for DNA experiments if not explicitly set
        if self._is_dna and gel_type not in ("agarose",):
            self.gel_type = "agarose"

        # Ladder — auto-select DNA or protein ladder
        if ladder:
            self._ladder = ladder
        elif self._is_dna:
            self._ladder = DNA_LADDER_1KB
        else:
            self._ladder = MW_LADDER_BROAD

        # Color scheme
        if self.gel_type == "western":
            self._bg = WESTERN_BG.copy()
            self._band_color = WESTERN_BAND.copy()
            self._lane_bg = WESTERN_LANE_BG.copy()
        elif self.gel_type == "agarose":
            self._bg = AGAROSE_BG.copy()
            self._band_color = AGAROSE_BAND.copy()
            self._lane_bg = AGAROSE_LANE_BG.copy()
        else:
            self._bg = COOMASSIE_BG.copy()
            self._band_color = COOMASSIE_BAND.copy()
            self._lane_bg = COOMASSIE_LANE_BG.copy()

        # Migration parameters (log-linear: dist = a - b * log10(size))
        if self._is_dna:
            # DNA: log10(100 bp)=2 → near bottom, log10(10000 bp)=4 → near top
            self._mig_a = 1.6
            self._mig_b = 0.38
        else:
            # Protein: MW=10 kDa near bottom, MW=250 near top
            self._mig_a = 1.4
            self._mig_b = 0.58

        # Lane geometry
        self._lane_margin = 0.06  # fraction of gel width for outer margins
        self._lane_gap = 0.015    # fraction between lanes
        self._compute_lane_geometry()

        # Gel "smile" — edge lanes migrate slightly faster (thermal gradient)
        # Migration offset per lane: edge lanes get +offset, center lanes 0
        center = (n_lanes - 1) / 2.0
        # v4: widen smile-strength range so different runs look meaningfully
        # different. Real WB images at the same lab look noticeably different
        # day-to-day; smile_strength clusters tightly when sampled from
        # uniform(0.02, 0.035). Use uniform(0.015, 0.06) — some gels run
        # almost flat, others have pronounced parabolic curvature.
        smile_strength = self._rng.uniform(0.015, 0.06)
        # Smile sign can flip (occasionally a "frown" — rare but real, e.g.
        # uneven cooling in the apparatus)
        smile_sign = 1.0 if self._rng.random() > 0.15 else -0.4
        self._lane_mig_offset = np.array([
            smile_sign * smile_strength * ((i - center) / max(1, center)) ** 2
            for i in range(n_lanes)
        ])
        # Per-lane random migration jitter (loading/buffer variation).
        # v4: bump 0.005 → 0.012 so neighbouring lanes visibly disagree on
        # band Y by a few pixels (real loading variation).
        self._lane_mig_offset += self._rng.normal(0, 0.012, n_lanes)
        # Per-seed gel-running variation: gel concentration / run-time /
        # voltage change the global migration calibration. Small but visible
        # offset on the log-linear coefficients.
        self._mig_a_jitter = self._rng.uniform(-0.04, 0.04)
        self._mig_b_jitter = self._rng.uniform(-0.025, 0.025)
        # Per-lane loading multiplier (sample concentration variation),
        # cached so it stays consistent if rendered multiple times.
        self._lane_loading = np.exp(self._rng.normal(0, 0.18, n_lanes))

        # Pre-render
        self._gel_full = None    # (ih, iw, 3) RGB gel image
        self._render_full()

    def _compute_lane_geometry(self):
        """Compute lane positions and widths.

        v5: per-lane width jitter (~6% σ). Real combs have tooth-width
        variation from manufacturing tolerance + casting imperfections,
        so adjacent lanes are visibly NOT pixel-identical in width.
        Total width is preserved so end-margins stay correct; centres
        shift slightly accordingly.
        """
        n = self.n_lanes
        total_margin = 2 * self._lane_margin
        total_gap = (n - 1) * self._lane_gap
        available = 1.0 - total_margin - total_gap
        nominal_w = available / n
        self._lane_width = nominal_w  # kept for back-compat callers

        # Sample per-lane scale factors with mean 1, σ~6%, then renormalise
        # so the total available width is exactly preserved (no end-margin
        # drift).
        scales = self._rng.normal(1.0, 0.06, n)
        scales = np.clip(scales, 0.85, 1.15)
        scales = scales / scales.mean()  # preserve total
        self._lane_widths = nominal_w * scales

        self._lane_centers = []
        x = self._lane_margin
        for i in range(n):
            cx = x + self._lane_widths[i] / 2
            self._lane_centers.append(cx)
            x += self._lane_widths[i] + self._lane_gap

    def _mw_to_distance(self, mw_kda):
        """Convert molecular weight (kDa) to migration distance (0-1 fraction)."""
        if mw_kda <= 0:
            return 1.0
        # v4: per-seed jitter on log-linear calibration (±gel concentration /
        # voltage variation between runs). Falls through to no-op if the
        # legacy attribute doesn't exist (back-compat).
        a = self._mig_a + getattr(self, "_mig_a_jitter", 0.0)
        b = self._mig_b + getattr(self, "_mig_b_jitter", 0.0)
        d = a - b * np.log10(mw_kda)
        return float(np.clip(d, 0.02, 0.95))

    def _render_full(self):
        """Pre-render the complete gel image at internal resolution."""
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        rng = self._rng

        # === Gel image ===
        img = np.empty((ih, iw, 3), dtype=np.float32)
        img[:, :] = self._bg

        # Gel region (slight gradient top to bottom for realism)
        gel_top = int(0.08 * ih)   # wells at ~8% from top
        gel_bot = int(0.92 * ih)   # dye front at ~92%
        gel_h = gel_bot - gel_top

        # Background gradient (slightly brighter near bottom for Coomassie)
        gradient = np.linspace(0, 1, gel_h).reshape(-1, 1, 1)
        if self.gel_type == "coomassie":
            img[gel_top:gel_bot, :] = self._lane_bg * (1.0 + 0.05 * gradient)
        else:
            img[gel_top:gel_bot, :] = self._lane_bg

        # Background noise (fine grain)
        noise = rng.normal(0, 2.0, (ih, iw, 3)).astype(np.float32)
        img += noise

        # Uneven background (large-scale blotchiness from uneven destain
        # / antibody settling). v3 sampled at small grids (8×8, 32×32) then
        # bilinear-upsampled, leaving a faint lattice harmonic visible in
        # the FFT (`max-non-DC ≈ 9500` in blank panels). v4: sample at
        # higher resolution AND blur after upsample to wipe the lattice.
        blotch_sigma_lo = 12.0 if self.gel_type == "coomassie" else 7.0
        blotch_lo = rng.normal(
            0, blotch_sigma_lo, (ih // (8 * s), iw // (8 * s))
        ).astype(np.float32)
        blotch_lo = cv2.GaussianBlur(blotch_lo, (0, 0), 1.5)
        blotch_lo = cv2.resize(blotch_lo, (iw, ih), interpolation=cv2.INTER_CUBIC)
        # Wipe the upsample-lattice with a post-upsample blur (camera-res
        # smoothing). Without this the 8-px-period harmonic stays visible.
        blotch_lo = cv2.GaussianBlur(blotch_lo, (0, 0), s * 1.5)
        # Mid-frequency mottle on top — denser sampling + post-blur
        blotch_mid = rng.normal(
            0, 4.0, (ih // (2 * s), iw // (2 * s))
        ).astype(np.float32)
        blotch_mid = cv2.GaussianBlur(blotch_mid, (0, 0), 1.2)
        blotch_mid = cv2.resize(blotch_mid, (iw, ih), interpolation=cv2.INTER_CUBIC)
        blotch_mid = cv2.GaussianBlur(blotch_mid, (0, 0), s * 0.8)
        img += (blotch_lo + blotch_mid)[:, :, np.newaxis]

        # Antibody-distribution gradient on western blots: real ECL membranes
        # show a soft top-to-bottom darkening because non-specific antibody
        # settles at the bottom edge during incubation. Subtle but visible
        # (~8 counts at bottom on the dark background).
        if self.gel_type == "western":
            ab_grad = np.linspace(-3, 6, ih, dtype=np.float32)
            img += ab_grad[:, np.newaxis, np.newaxis]

        # Render bands first into an "extra-light" layer (for halo/bloom),
        # then composite — this lets bright bands glow without bleaching
        # the surrounding background through additive layering.
        # We do this by drawing into the main img directly; halo is added
        # in a separate pass below by detecting bright pixels.

        # === Draw each lane ===
        for lane_idx, (cx_frac, condition) in enumerate(
            zip(self._lane_centers, self._conditions)
        ):
            # v5: use per-lane width (variable). Falls back to the
            # uniform width if the new attribute is missing (back-compat).
            lw = (self._lane_widths[lane_idx]
                  if hasattr(self, "_lane_widths") else self._lane_width)
            lane_left = int((cx_frac - lw / 2) * iw)
            lane_right = int((cx_frac + lw / 2) * iw)
            lane_w = lane_right - lane_left

            # Well (loading slot at top) — sharp dark rectangular slot
            # cut by comb teeth. Real wells are notably darker than the
            # surrounding gel because the comb-tooth indentation traps
            # less light, with a thin bright residue rim at the bottom
            # from sample/loading-dye that didn't migrate fully.
            well_top = gel_top - int(0.018 * ih)
            well_bot = gel_top + int(0.005 * ih)
            # Pure dark slot (much darker than background)
            if self.gel_type == "coomassie":
                well_color = np.array([90, 95, 110], dtype=np.float32)
            else:
                well_color = np.array([2, 2, 3], dtype=np.float32)
            # Slight inner padding so wells don't touch lane edges
            inner_pad = max(1, int(0.1 * (lane_right - lane_left)))
            wl = lane_left + inner_pad
            wr = lane_right - inner_pad
            img[well_top:well_bot, wl:wr] = well_color
            # Bright residue rim along the well bottom (loading-dye stuck
            # at the well floor)
            rim_h = max(1, s // 2)
            if self.gel_type == "agarose":
                rim_col = np.array([130, 90, 30], dtype=np.float32)
            elif self.gel_type == "western":
                rim_col = np.array([110, 110, 100], dtype=np.float32)
            else:
                rim_col = np.array([60, 60, 140], dtype=np.float32)
            img[well_bot - rim_h:well_bot, wl:wr] = rim_col
            # Thin dark border around the well (slot edge)
            border_t = max(1, s // 2)
            img[well_top:well_bot, wl:wl + border_t] = well_color * 0.5
            img[well_top:well_bot, wr - border_t:wr] = well_color * 0.5
            img[well_top:well_top + border_t, wl:wr] = well_color * 0.5

            mig_offset = self._lane_mig_offset[lane_idx]
            if condition.get("is_ladder"):
                self._draw_ladder_lane(img, lane_left, lane_right, gel_top,
                                       gel_h, rng, mig_offset=mig_offset)
            elif condition.get("bands"):
                self._draw_sample_lane(img, lane_left, lane_right, gel_top,
                                       gel_h, condition, lane_idx, rng,
                                       mig_offset=mig_offset)
            # else: empty lane (no bands)

        # === Bright-band halo / bloom ===
        # Real ECL westerns and EtBr UV photos exhibit a luminous halo
        # around saturated bands due to scattering in the camera lens
        # and (for film) light spread within the emulsion.
        #
        # v3 bug: bands above intensity ~1.0 produced pixel values >255
        # which np.clip-ed to 255 BEFORE bloom convolved, so a "1×" and
        # "50×" band looked identical. Measured peak luminance lane 1
        # (1×) = 248.3, lane 5 (50×) = 250.3 — a 50× sample gain produced
        # 0.8% more brightness. Bloom FWHM grew 30→36 px (20%) instead
        # of the expected 2-3× growth.
        #
        # v4: defer the 0-255 clip until after the bloom; let the band
        # signal stay un-clipped through the convolution so genuinely
        # over-loaded bands generate proportionally larger bloom. Also
        # add a third super-wide veil (15σ) at low strength for true
        # "blown-out" bands — this is the diagnostic look of an
        # overexposed Western.
        if self.gel_type in ("western", "agarose"):
            # Excess intensity above the lane background (per-channel)
            # — DO NOT clip to 255 yet; bloom should see the full energy
            excess = img.astype(np.float32) - self._lane_bg.reshape(1, 1, 3)
            excess = np.clip(excess, 0, None)
            # Three-scale glow: tight bright halo + wider soft bloom +
            # super-wide veil for overloaded bands. The veil is intentionally
            # weak (0.025) so a dim band only contributes a faint background
            # but a hugely over-loaded band (excess > 1000) lights up several
            # lane-widths around it.
            tight = cv2.GaussianBlur(excess, (0, 0), 1.5 * s)
            wide = cv2.GaussianBlur(excess, (0, 0), 5.0 * s)
            veil = cv2.GaussianBlur(excess, (0, 0), 15.0 * s)
            img += 0.18 * tight + 0.10 * wide + 0.025 * veil

            # Saturation white-out with overshoot allowance: the
            # *physical* saturated-pixel signal is whatever the bloom
            # delivered (can exceed 255). Track the would-be over-bright
            # pixels and force them to clip-white in a soft blob; the
            # blob radius scales with the overshoot magnitude so a
            # massively over-loaded band shows a wider "blown" core
            # than a moderately bright one.
            lum = img.mean(axis=2)
            # Soft saturation knee starting at 220 (CCD knee), full
            # white at 255+
            sat_thresh = 220.0
            sat_strength = np.clip((lum - sat_thresh) / 35.0, 0, 1)
            white = np.array([255, 255, 250], dtype=np.float32)
            for c in range(3):
                img[:, :, c] = (
                    img[:, :, c] * (1 - sat_strength)
                    + white[c] * sat_strength
                )

            # Overshoot bloom: any pixel that would have exceeded 255
            # *in the un-clipped composite* spreads a small puddle of
            # saturated-white into adjacent pixels (charge bleed on a
            # CCD; emulsion saturation halo on film). Detect overshoot
            # via the lum image > 255 (rare unless overloaded), blur to
            # spread the puddle, then push toward white.
            if lum.max() > 255:
                overshoot = np.clip(lum - 255.0, 0, None).astype(np.float32)
                # Wider spread for larger overshoot (charge bleed grows
                # super-linearly with over-saturation)
                puddle = cv2.GaussianBlur(overshoot, (0, 0), 3.0 * s)
                # Scale puddle to a 0-1 mask, push the affected pixels
                # toward 250-255 white
                puddle_norm = np.clip(puddle / 30.0, 0, 1)
                for c in range(3):
                    img[:, :, c] = (
                        img[:, :, c] * (1 - 0.85 * puddle_norm)
                        + white[c] * 0.85 * puddle_norm
                    )

        # === Transilluminator vignette ===
        # UV transilluminators / blot imagers have non-uniform illumination
        # and lens vignetting — corners are noticeably dimmer than centre.
        # Real gel-doc photos show this consistently.
        ys, xs = np.meshgrid(
            np.linspace(-1, 1, ih, dtype=np.float32),
            np.linspace(-1, 1, iw, dtype=np.float32),
            indexing="ij",
        )
        radial = np.sqrt(xs * xs + ys * ys)
        vignette = np.clip(1.0 - 0.22 * radial * radial, 0.6, 1.0)
        img *= vignette[:, :, np.newaxis]

        # Add a few sparse dust speckles (camera filter dust) — bright
        # for UV/ECL imagers, dark for Coomassie (white light reflection).
        n_dust = 12
        for _ in range(n_dust):
            dy = int(rng.integers(0, ih))
            dx = int(rng.integers(0, iw))
            r = int(rng.integers(1, max(2, 2 * s)))
            if self.gel_type == "coomassie":
                spot = np.array([60, 60, 80], dtype=np.float32)
            else:
                spot = np.array([180, 180, 170], dtype=np.float32)
            y0d = max(0, dy - r); y1d = min(ih, dy + r + 1)
            x0d = max(0, dx - r); x1d = min(iw, dx + r + 1)
            yy, xx = np.meshgrid(
                np.arange(y0d, y1d) - dy,
                np.arange(x0d, x1d) - dx,
                indexing="ij",
            )
            mask = np.exp(-(yy * yy + xx * xx) / max(1, r * r)).astype(np.float32)
            for c in range(3):
                img[y0d:y1d, x0d:x1d, c] = (
                    img[y0d:y1d, x0d:x1d, c] * (1 - 0.35 * mask)
                    + spot[c] * 0.35 * mask
                )

        # === Dye front ===
        # Bromophenol blue migrates ahead of all sample bands. Real dye
        # fronts curve with the gel smile (centre lanes lag, edge lanes
        # lead) — same parabolic offset we apply to the bands.
        dye_y = gel_bot - int(0.02 * gel_h)
        dye_h = max(2, int(1.5 * s))
        if self.gel_type == "coomassie":
            # Bromophenol blue dye front — visible dark blue line
            dye_color = np.array([60, 60, 160], dtype=np.float32)
            dye_alpha = 0.3
        elif self.gel_type == "agarose":
            # Bromophenol blue faint under UV
            dye_color = np.array([30, 30, 60], dtype=np.float32)
            dye_alpha = 0.15
        else:
            dye_color = self._bg
            dye_alpha = 0.0
        if dye_alpha > 0:
            # Parabolic smile across the width: centre dips, edges rise.
            xs = np.linspace(-1, 1, iw, dtype=np.float32)
            smile_amp = int(0.018 * gel_h)  # peak vertical excursion
            dy_offset = (smile_amp * (1.0 - xs * xs)).astype(np.int32)
            for x_col in range(iw):
                y_top = dye_y - dy_offset[x_col]
                y_bot = y_top + dye_h
                if y_top < 0 or y_bot > ih:
                    continue
                for c in range(3):
                    img[y_top:y_bot, x_col, c] = (
                        img[y_top:y_bot, x_col, c] * (1 - dye_alpha)
                        + dye_color[c] * dye_alpha
                    )

        # === Gel border ===
        border_t = max(1, s)
        border_color = self._bg * 0.7
        img[gel_top - border_t:gel_top, :] = border_color
        img[gel_bot:gel_bot + border_t, :] = border_color
        # Left/right gel edges
        gel_left = int(self._lane_margin * 0.3 * iw)
        gel_right = iw - gel_left
        img[gel_top:gel_bot, gel_left:gel_left + border_t] = border_color
        img[gel_top:gel_bot, gel_right - border_t:gel_right] = border_color

        self._gel_full = np.clip(img, 0, 255).astype(np.uint8)

    def _draw_band(self, img, cx, cy, band_width, band_height, intensity,
                   rng, smear=0.0):
        """Draw a single protein/DNA band as a Gaussian profile.

        Parameters
        ----------
        cx, cy : int
            Band center in internal pixels.
        band_width : int
            Band width (horizontal extent) in internal pixels.
        band_height : int
            Band height (vertical extent / sigma) in internal pixels.
        intensity : float
            Band intensity (0-1).
        smear : float
            Downward smearing (0-1), simulates overloading or degradation.
        """
        s = self.internal_scale
        ih, iw = self._ih, self._iw

        # Band curvature within each band: real bands show a u-shape with
        # the centre running ahead of the edges — this is dominantly a
        # *forward* (downward) curvature due to the centre-of-band ionic
        # strength accelerating the middle. Bias the random curvature so
        # bright/overloaded bands reliably u-shape forward (positive
        # curvature = centre dips lower in the gel = leading edge in the
        # middle). For dim bands keep a small random ± wobble.
        if intensity > 0.6:
            # Strong "u-shape": centre runs ahead, magnitude scales with intensity
            curvature = (1.0 + 1.8 * (intensity - 0.6)) * s + rng.uniform(-0.3, 0.3) * s
        else:
            curvature = rng.uniform(-0.5, 1.0) * s  # pixels of y-shift at edges

        # Horizontal extent (flat with rounded edges)
        x0 = max(0, cx - band_width // 2)
        x1 = min(iw, cx + band_width // 2)
        if x0 >= x1:
            return

        xs = np.arange(x0, x1).astype(np.float32)
        h_profile = np.ones_like(xs)
        # Smooth edge falloff
        edge_w = max(1, band_width * 0.08)
        left_edge = np.clip((xs - x0) / edge_w, 0, 1)
        right_edge = np.clip((x1 - 1 - xs) / edge_w, 0, 1)
        h_profile *= left_edge * right_edge

        # Per-column y-offset for curvature (parabolic)
        x_norm = (xs - cx) / max(1, band_width / 2)  # -1..1
        y_offsets = (curvature * x_norm ** 2).astype(np.float32)

        # Vertical range (accommodate curvature)
        max_curve = int(abs(curvature) + 1)
        y0 = max(0, cy - band_height * 3 - max_curve)
        y1 = min(ih, cy + band_height * 3 + int(smear * band_height * 4) + max_curve)
        if y0 >= y1:
            return

        ys = np.arange(y0, y1).astype(np.float32)

        # Asymmetric Gaussian: leading edge (downstream, larger ys) is
        # sharper than trailing edge (upstream, smaller ys). This mimics
        # the physical pile-up at the leading front during DNA / protein
        # migration — leading-edge sharpness is a hallmark of well-run
        # gels (overloaded ones smear backward). Coomassie protein bands
        # also show this asymmetry because of the migration direction.
        # Lower σ on the leading side (below cy), higher σ on trailing.
        sigma_lead = max(1.0, band_height * 0.75)   # below cy → sharper
        sigma_trail = max(1.0, band_height * 1.15)  # above cy → softer

        # 2D band with per-column center shift
        band_2d = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
        for xi in range(x1 - x0):
            cy_shifted = cy + y_offsets[xi]
            dy = ys - cy_shifted
            # Asymmetric: select sigma per-pixel based on side of the centre
            sigma_per = np.where(dy >= 0, sigma_lead, sigma_trail)
            col_profile = np.exp(-0.5 * (dy / sigma_per) ** 2)
            # Smear tail (forward smearing for overloaded bands)
            if smear > 0.01:
                tail_mask = ys > cy_shifted
                tail = np.exp(-(ys - cy_shifted) / max(1, smear * band_height * 3))
                col_profile[tail_mask] = np.maximum(col_profile[tail_mask],
                                                    tail[tail_mask] * 0.4 * smear)
            band_2d[:, xi] = col_profile * h_profile[xi]

        band_2d *= intensity

        # Per-pixel noise on the band — light multiplicative grain.
        # Real ECL film exposures and EtBr UV photos show fine speckle
        # within bright bands; CCD imagers smooth this somewhat.
        band_noise = rng.normal(1.0, 0.045, band_2d.shape).astype(np.float32)
        # Subtle low-frequency intra-band intensity wobble so the core
        # isn't a uniform plateau (mimics gel-loading inhomogeneity).
        if band_2d.shape[0] >= 4 and band_2d.shape[1] >= 4:
            lump_h = max(2, band_2d.shape[0] // 4)
            lump_w = max(2, band_2d.shape[1] // 16)
            lumps = rng.normal(1.0, 0.06, (lump_h, lump_w)).astype(np.float32)
            lumps = cv2.resize(
                lumps, (band_2d.shape[1], band_2d.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            band_noise *= lumps
        band_2d *= band_noise

        # Horizontal intensity profile: real bands have visible
        # bright/dim spots along their width from uneven well loading
        # and incomplete dye penetration. v2's intra-band lumps are
        # spatially small (~16 wide cells); add a longer-wavelength
        # column-wise modulation (~6 columns) so the eye sees clear
        # along-band variation, not just speckle. Amplitude ~12% so it
        # crosses the 10% visibility threshold.
        if band_2d.shape[1] >= 6:
            n_lobes = max(2, band_2d.shape[1] // (6 * s))
            col_wobble = rng.normal(1.0, 0.12, n_lobes).astype(np.float32)
            col_wobble = cv2.resize(
                col_wobble.reshape(1, -1), (band_2d.shape[1], 1),
                interpolation=cv2.INTER_LINEAR,
            ).ravel()
            band_2d *= col_wobble[np.newaxis, :]

        # v4: Coomassie granularity. Real Bradford-stained protein bands
        # show a punctate "speckle" within them from BSA/protein-dye
        # precipitate, often a darker rim and lighter centre (donut-style
        # bull's-eye). Add high-frequency multiplicative noise restricted
        # to the dark-stain (Coomassie) pathway. Western/Agarose bands
        # already use band_noise+lumps+col_wobble for fine texture.
        if self.gel_type == "coomassie":
            # Per-pixel speckle (small dye particles) — only inside the
            # band footprint (band_2d > 0.05). Multiplicative on band_2d
            # so it shifts subtraction depth, not background.
            speckle = rng.normal(1.0, 0.18, band_2d.shape).astype(np.float32)
            speckle = cv2.GaussianBlur(speckle, (0, 0), 0.6)
            band_2d *= np.clip(speckle, 0.6, 1.4)
            # Subtle dark rim: edges of the band slightly heavier stain
            # than the centre (donut artefact from dye accumulation at
            # the protein boundary). 1D vertical profile boost at edges.
            if band_2d.shape[0] > 6:
                rim = np.linspace(-1, 1, band_2d.shape[0], dtype=np.float32) ** 2
                rim_boost = 1.0 + 0.18 * rim
                band_2d *= rim_boost[:, None]

        # Apply band color
        for c in range(3):
            channel = img[y0:y1, x0:x1, c]
            if self.gel_type in ("western", "agarose"):
                # Additive (bright on dark)
                channel += band_2d * self._band_color[c]
            else:
                # Subtractive (dark on light) — Coomassie stains darker
                channel -= band_2d * (self._lane_bg[c] - self._band_color[c])

    def _draw_ladder_lane(self, img, left, right, gel_top, gel_h, rng,
                          mig_offset=0.0):
        """Draw molecular weight ladder bands."""
        s = self.internal_scale
        band_w = right - left - 4 * s
        cx = (left + right) // 2

        max_size = max(self._ladder)
        min_size = min(self._ladder)
        # v5: commercial ladders (NEB 1kb Plus, Thermo PageRuler) have
        # designed brightness variation — small fragments accumulate
        # more dye-per-fragment (more ends per unit mass) and reference
        # bands are intentionally darker. Apparent intensity peaks at
        # the SMALL end (DNA/EtBr) or at the MID-sized "reference" band
        # (protein ladders). We use a smooth function biased to small
        # fragments for DNA, mid-band for protein.
        log_mw = np.log10([mw for mw in self._ladder])
        for mw in self._ladder:
            dist = self._mw_to_distance(mw) + mig_offset
            dist = np.clip(dist, 0.02, 0.95)
            cy = gel_top + int(dist * gel_h)

            # Size-dependent band height: larger fragments diffuse less
            # (bigger MW = less migration distance = sharper band). v5
            # also adds a migration-distance term — bands that ran far
            # diffuse more (longer time in gel = more lateral diffusion).
            size_factor = np.log10(mw) / np.log10(max_size)  # 0..1
            bh = max(2, int((2.0 + 1.5 * size_factor + 1.2 * dist) * s))

            # v5: per-band intensity profile. Range 0.45-0.95 instead
            # of flat 0.6-0.7. For agarose: small bands brightest (more
            # EtBr per fragment for the same loaded mass). For protein:
            # slight bias toward mid-MW reference bands.
            lf = float(np.log10(mw))
            log_min = float(np.log10(min_size))
            log_max = float(np.log10(max_size))
            log_norm = (lf - log_min) / max(1e-3, log_max - log_min)
            if self.gel_type == "agarose":
                # Brightest at small (log_norm=0), dimmest at large (log_norm=1)
                base_int = 0.85 - 0.35 * log_norm
            elif self.gel_type == "western":
                # PageRuler-style: peak at mid-MW reference band
                base_int = 0.80 - 0.35 * abs(log_norm - 0.5) * 2
            else:  # coomassie / generic
                base_int = 0.75 - 0.20 * abs(log_norm - 0.5) * 2
            intensity = base_int + rng.uniform(-0.08, 0.08)
            self._draw_band(img, cx, cy, band_w, bh, intensity, rng)

    def _draw_sample_lane(self, img, left, right, gel_top, gel_h,
                          condition, lane_idx, rng, mig_offset=0.0):
        """Draw sample bands for a given condition."""
        s = self.internal_scale
        band_w = right - left - 4 * s
        cx = (left + right) // 2

        # v4: per-lane loading multiplier comes from cached log-normal
        # sample-prep variation so the same lane always loads consistently
        # (and across-lane spread is visibly larger than v3's σ=0.08).
        loading = float(self._lane_loading[lane_idx]) if lane_idx < len(self._lane_loading) else (
            1.0 + rng.normal(0, 0.18)
        )

        # Reference size for band width scaling
        all_sizes = [float(k) for k in condition.get("bands", {}).keys()]
        max_size = max(all_sizes) if all_sizes else 100

        bands = condition.get("bands", {})
        # === v4: lane-spanning non-specific signal ("lane streak") ===
        # Real ECL Westerns and EtBr DNA gels show a faint vertical streak
        # down each loaded lane between the labelled bands — secondary
        # antibody non-specific binding for ECL, ladder smearing / sample
        # carry-over for EtBr. Coomassie skips this (subtractive — no glow
        # below background).
        if self.gel_type in ("western", "agarose") and bands:
            total_signal = float(sum(bands.values())) * loading
            if total_signal > 0.1:
                # Streak runs from just below the well rim to just above the
                # dye front. Soft Gaussian profile across the lane width.
                streak_top = gel_top + int(0.04 * gel_h)
                streak_bot = gel_top + int(0.93 * gel_h)
                streak_h = streak_bot - streak_top
                # Per-column Gaussian (centre-bright, edges dim) so streak
                # stays inside the lane geometry
                xs = np.arange(left, right).astype(np.float32) - cx
                lane_half = max(1.0, (right - left) * 0.35)
                lane_profile = np.exp(-0.5 * (xs / lane_half) ** 2)
                # Vertical taper: brighter near the well, fades toward the
                # dye front (matches direction of antibody/ladder migration)
                ys = np.linspace(0, 1, streak_h, dtype=np.float32)
                vert_profile = (1.0 - 0.6 * ys)
                # Add some low-frequency wobble down the streak so it isn't
                # a smooth gradient
                wobble_n = max(4, streak_h // (8 * s))
                wobble = rng.normal(1.0, 0.18, wobble_n).astype(np.float32)
                wobble = cv2.GaussianBlur(wobble.reshape(-1, 1), (1, 5), 0).ravel()
                wobble = cv2.resize(
                    wobble.reshape(-1, 1), (1, streak_h),
                    interpolation=cv2.INTER_LINEAR,
                ).ravel()
                vert_profile *= wobble
                # Streak amplitude scales with loading (overloaded lanes
                # streak more); cap so a heavily-loaded lane doesn't
                # outshine a real band.
                streak_amp = float(np.clip(total_signal * 0.035, 0.015, 0.10))
                streak_2d = (vert_profile[:, None] * lane_profile[None, :]
                             * streak_amp).astype(np.float32)
                for c in range(3):
                    img[streak_top:streak_bot, left:right, c] += (
                        streak_2d * self._band_color[c] * 0.55
                    )

        for mw_kda, rel_intensity in bands.items():
            mw_kda = float(mw_kda)
            dist = self._mw_to_distance(mw_kda) + mig_offset
            dist = np.clip(dist, 0.02, 0.95)
            cy = gel_top + int(dist * gel_h)

            # Size-dependent band height: larger fragments = broader bands.
            # v5 adds migration-distance broadening: bands that ran far
            # spend more time in the gel and diffuse laterally more, so
            # bands near the dye-front are visibly thicker than bands
            # near the wells.
            size_factor = np.log10(max(mw_kda, 1)) / np.log10(max(max_size, 10))
            bh = max(2, int((2.5 + 2.0 * size_factor + 1.5 * dist) * s))

            # Scale intensity by loading and add per-band noise
            intensity = rel_intensity * loading * (0.85 + rng.uniform(0, 0.3))

            # Higher loading = more smearing
            smear = max(0, (intensity - 0.7) * 0.3) + rng.uniform(0, 0.05)

            self._draw_band(img, cx, cy, band_w, bh, intensity, rng,
                            smear=smear)

    # -- SimulationBridge interface --

    def _update_objectif(self):
        """Update objective magnification from state_devices."""
        if "Objective" not in self.state_devices:
            return
        obj = self.state_devices["Objective"]
        lbl = obj.get("label", obj.get("Label", ""))
        if lbl in self._objectif_dict:
            self.current_objectiv = self._objectif_dict[lbl]

    def set_focal_plane(self, z):
        pass

    def snap_frame(self, mask=None, exposure=50, intensity=100, **kwargs):
        """Return a viewport-cropped gel image.

        Always returns (H, W, 3) uint8 in RGB mode.
        """
        self._update_objectif()
        return self._crop_fov(self._gel_full)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Crop FOV from high-res buffer, always centered, downsample to viewport."""
        s = self.internal_scale
        ih, iw = full.shape[:2]
        out_w, out_h = self.viewport_width, self.viewport_height
        obj = self.current_objectiv

        if obj == 40:
            fov_world = 128
        elif obj == 20:
            fov_world = 256
        else:
            fov_world = 512

        fov_internal = fov_world * s

        # Always centered — no stage panning
        cx_i = iw // 2
        cy_i = ih // 2
        half = fov_internal // 2

        x0 = cx_i - half
        y0 = cy_i - half
        x1 = x0 + fov_internal
        y1 = y0 + fov_internal

        # Clamp
        pad_l = max(0, -x0)
        pad_t = max(0, -y0)
        pad_r = max(0, x1 - iw)
        pad_b = max(0, y1 - ih)

        x0c = max(0, x0)
        y0c = max(0, y0)
        x1c = min(iw, x1)
        y1c = min(ih, y1)

        region = full[y0c:y1c, x0c:x1c]

        if pad_l or pad_t or pad_r or pad_b:
            if full.ndim == 3:
                padded = np.full((fov_internal, fov_internal, 3),
                                 self._bg.astype(np.uint8), dtype=np.uint8)
            else:
                padded = np.full((fov_internal, fov_internal),
                                 int(self._bg[0]), dtype=np.uint8)
            padded[pad_t:pad_t + (y1c - y0c),
                   pad_l:pad_l + (x1c - x0c)] = region
            region = padded

        if region.shape[0] != out_h or region.shape[1] != out_w:
            region = cv2.resize(region, (out_w, out_h),
                                interpolation=cv2.INTER_AREA)

        return region

    def get_ground_truth(self):
        """Return ground truth for grading.

        Returns dict with:
        - conditions: list of {label, bands: {mw: intensity}}
        - ladder_mw: list of ladder molecular weights
        - n_lanes: number of lanes
        - gel_type: 'western' or 'coomassie'
        - experiment_name: name of the experiment
        - band_positions: {mw_kda: migration_fraction} for all MWs
        """
        # Collect all unique MWs and their positions
        all_mws = set(self._ladder)
        for cond in self._conditions:
            if cond.get("bands"):
                all_mws.update(float(mw) for mw in cond["bands"].keys())

        band_positions = {}
        for mw in sorted(all_mws, reverse=True):
            band_positions[float(mw)] = round(self._mw_to_distance(mw), 4)

        result = {
            "experiment_name": self._experiment.get("name", "Unknown"),
            "gel_type": self.gel_type,
            "is_dna": self._is_dna,
            "n_lanes": self.n_lanes,
            "ladder_sizes": sorted(self._ladder, reverse=True),
            "size_unit": "bp" if self._is_dna else "kDa",
            "conditions": [
                {
                    "label": c.get("label", f"Lane {i+1}"),
                    "is_ladder": c.get("is_ladder", False),
                    "bands": {float(k): round(float(v), 3)
                              for k, v in c.get("bands", {}).items()},
                }
                for i, c in enumerate(self._conditions)
            ],
            "band_positions": band_positions,
        }
        # Keep backward compat
        result["ladder_mw"] = result["ladder_sizes"]
        return result
