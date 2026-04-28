"""
PlateReaderSim — 96-well plate reader simulator.

Simulates ELISA / colorimetric / luminescence plate reader output as an
8-row x 12-column uint16 camera.  Each pixel is one well.

Encoding:
  - Absorbance assays: OD x 10000  (e.g. OD 1.234 → 12340)
  - Luminescence:      raw RLU clamped to uint16 range

Channels (LED/filter):
  - mode 0 (primary):   primary-wavelength plate
  - mode 1 (reference): reference-wavelength plate (low background)

For luminescence the reference channel returns the same as primary
(single-channel instrument).

No stage, no Z, no objective, no SLM — just Camera + LED + Filter Wheel.

Usage via SimulationBridge:
    sim = PlateReaderSim(assay_type='elisa', seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np


# Well plate geometry
N_ROWS = 8      # A-H
N_COLS = 12     # 1-12
ROW_LABELS = [chr(65 + i) for i in range(N_ROWS)]  # A-H

# Assay presets
ASSAY_PRESETS = {
    "elisa": {
        "name": "TNF-alpha ELISA",
        "readout": "absorbance",
        "wavelength_primary": 450,
        "wavelength_reference": 620,
        "units": "OD",
        "blank_value": 0.05,
        "max_value": 2.5,
        "noise_cv": 0.06,
        "layout": "dose_response",
    },
    "viability": {
        "name": "MTT Viability Assay",
        "readout": "absorbance",
        "wavelength_primary": 570,
        "wavelength_reference": 690,
        "units": "OD",
        "blank_value": 0.08,
        "max_value": 1.8,
        "noise_cv": 0.08,
        "layout": "dose_response",
    },
    "fluorescence": {
        "name": "CellTiter-Glo Luminescence",
        "readout": "luminescence",
        "wavelength_primary": None,
        "wavelength_reference": None,
        "units": "RLU",
        "blank_value": 50,
        # v4b: max bumped from 50000 → 95000 RLU so well-prepped pos
        # controls actually clip the PMT after edge-effect attenuation
        # (Promega CellTiter-Glo TM287 routinely reports >1e5 RLU on pos
        # controls; analyst response is "lower the gain, re-read".)
        # Saturation flat-tops at the 62000-cnt PMT ceiling are now
        # visible in the heatmap on interior pos-ctrl wells.
        "max_value": 95000,
        "noise_cv": 0.04,  # ~4% multiplicative reader CV (BMG spec)
        "layout": "dose_response",
    },
}

# Dose-response layout (standard 96-well drug screen):
# Col 1-2: Positive control (no drug, max signal)
# Col 3-10: Drug concentrations (8-point dilution, 3-fold)
# Col 11-12: Negative control (blank, media only)
#
# Rows A-D: Compound 1 (4 replicates)
# Rows E-H: Compound 2 (4 replicates)

DEFAULT_EXPERIMENT = {
    "name": "Dual compound screen",
    "compounds": [
        {
            "name": "Staurosporine",
            "rows": [0, 1, 2, 3],  # A-D
            "ic50": 0.5,      # uM
            "hill": 1.2,
            # max_effect=1.0 so the constructor `ic50` matches what a free-
            # bottom 4-PL fit on the rendered plate returns. Lower values
            # (e.g. 0.85) make the curve bottom at non-zero, which silently
            # shifts the apparent IC50 by (max_effect/(1-bottom))^(1/hill).
            # See REALISM_LESSONS.md "Constructor params vs rendered IC50".
            "max_effect": 1.0,
        },
        {
            "name": "Doxorubicin",
            "rows": [4, 5, 6, 7],  # E-H
            "ic50": 2.0,
            "hill": 0.8,
            "max_effect": 1.0,  # was 0.85 — drove apparent IC50 to ~6.4 µM
        },
    ],
    "concentrations": [100, 33.3, 11.1, 3.7, 1.23, 0.41, 0.14, 0.046],  # uM
    "pos_ctrl_cols": [0, 1],     # columns 1-2 (0-indexed)
    "neg_ctrl_cols": [10, 11],   # columns 11-12 (0-indexed)
    "drug_cols": list(range(2, 10)),  # columns 3-10 (0-indexed)
}


class PlateReaderSim:
    """96-well plate reader simulator.

    Output: 8x12 uint16 array.  Each pixel = one well.

    Parameters
    ----------
    assay_type : str
        'elisa', 'viability', or 'fluorescence'.
    experiment : dict, optional
        Experiment definition. Defaults to dual compound screen.
    seed : int
        Random seed.
    """

    def __init__(
        self,
        assay_type: str = "viability",
        experiment: dict = None,
        seed: int = 42,
    ):
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self.assay_type = assay_type

        # Camera geometry — 8 rows x 12 columns, grayscale uint16
        self.viewport_width = N_COLS   # 12
        self.viewport_height = N_ROWS  # 8
        self.rgb_mode = False
        self.pixel_dtype = np.uint16

        # SimulationBridge interface
        self.mode = 0
        self.camera_offset = [0, 0]
        self.state_devices = {}

        # Assay parameters
        preset = ASSAY_PRESETS.get(assay_type, ASSAY_PRESETS["viability"])
        self._assay_name = preset["name"]
        self._readout = preset["readout"]
        self._wavelength_primary = preset["wavelength_primary"]
        self._wavelength_reference = preset["wavelength_reference"]
        self._units = preset["units"]
        self._blank = preset["blank_value"]
        self._max_val = preset["max_value"]
        self._noise_cv = preset["noise_cv"]

        # Experiment
        self._experiment = experiment or DEFAULT_EXPERIMENT
        self._concentrations = self._experiment["concentrations"]
        self._compounds = self._experiment["compounds"]
        self._pos_cols = self._experiment["pos_ctrl_cols"]
        self._neg_cols = self._experiment["neg_ctrl_cols"]
        self._drug_cols = self._experiment["drug_cols"]

        # Pre-compute reader-physics fields shared by both wavelengths.
        #  - edge_factor: evaporation/thermal edge effect.  Outer ring lower
        #    by ~25-35%, second ring ~10-20%, interior unaffected.  See
        #    Lundholt et al. 2003 "A simple technique for reducing edge effect"
        #    and Walzl et al. 2014 (typical loss 25-35% in row A/H, col 1/12).
        #  - reader_gradient: slow monotone optical bias across the carriage
        #    (LED + detector path-length variation).  ~3-6% peak-to-peak.
        #    These multiply the "true" well signal in both primary AND
        #    reference channels, which is why the path-length correction
        #    works in real instruments — both wavelengths see the same
        #    geometric bias.
        self._edge_factor = self._make_edge_factor()
        self._reader_gradient = self._make_reader_gradient()

        # Generate plate data (float64 OD / RLU values)
        self._plate = np.zeros((N_ROWS, N_COLS), dtype=np.float64)
        self._generate_plate()

        # Introduce outlier wells (pipetting errors, bubbles, missed wells).
        self._outliers = []
        self._add_outliers()

        # v3: Well-to-well cross-talk for luminescence (Promega 2019, BMG /
        # Berthold guides). Bright wells bleed photons into neighbours
        # through the plate plastic. Negligible for absorbance/fluorescence
        # — the well is excited by a directional LED and emission decays
        # within ns; only luminescence has long-lived omnidirectional photon
        # emission that travels through the well wall.
        if self._readout == "luminescence":
            self._plate = self._apply_crosstalk(self._plate)

        # v4: Substrate-decay along read order (luminescence only).
        # CellTiter-Glo / BrightGlo / NanoGlo signals decay ~5-10% over a
        # 60-second whole-plate read because the substrate is consumed
        # (Promega CellTiter-Glo TM287; BMG application note). The
        # carriage scans in a serpentine row-by-row pattern, so the LAST
        # well read has lower signal than the FIRST even though both had
        # the same true ATP/luciferase concentration. This is the canonical
        # "Z' degraded over a long read" complaint and is independent of
        # edge-effect or reader-gradient (which are spatial, not temporal).
        if self._readout == "luminescence":
            self._plate = self._apply_substrate_decay(self._plate)

        # v3: Detector saturation / PMT non-linearity. Real PMTs flatten
        # near the top of the dynamic range — saturating wells clip to a
        # ceiling with a tiny amount of jitter from electronics. We push
        # the brightest wells past the ceiling on purpose by inflating the
        # max so a few saturating flat-tops show up in the heatmap (the
        # canonical "your positive controls maxed out" complaint). Applied
        # in the float domain before _encode_plate so OD-encoded absorbance
        # also clips at a realistic ceiling, not just at uint16 max.
        self._plate = self._apply_detector_saturation(self._plate)

        # Pre-compute encoded plates
        self._plate_primary = self._encode_plate(self._plate)
        self._plate_reference = self._make_reference_plate()

    def _make_edge_factor(self) -> np.ndarray:
        """Per-well multiplier capturing evaporation / edge-temperature loss.

        ASSAY-TYPE AWARE direction:
          * Absorbance assays (MTT, ELISA): evaporation CONCENTRATES the
            chromogen → edge wells read HIGHER absorbance.  Chen 2005
            (PMID 16086264) reports +52% in MTS edge wells; we use 1.20-1.40.
          * Fluorescence / luminescence with adherent cells: evaporation
            stresses cells → fewer viable cells → edge wells read LOWER.
            Lundholt 2003 / Walzl 2014 report 25-35% loss; we use 0.65-0.78.

        Outer ring (row A/H, col 1/12): full magnitude.
        Second ring (rows B/G, cols 2/11): partial magnitude.
        Interior 4x8 block: ~1.0.
        Random per-well jitter so the pattern isn't perfectly symmetric.

        v4b: CORNER COMPOUNDING. Lundholt 2003 and Walzl 2014 both report
        that corner wells (A1, A12, H1, H12) show the WORST evaporation
        because they have two exposed sides instead of one — typically
        an extra 10% loss vs the rest of the outer ring. Without
        amplification, corners read identically to mid-edge wells, which
        an agent could (incorrectly) use to deduce the edge effect is
        purely 1D.

        v4b: LONG-AXIS BIAS. Real plate readers in incubators show
        slightly worse evaporation along the long axis (cols 1+12) than
        the short axis (rows A+H) because incubator airflow is typically
        aligned with the long axis (Walzl 2014). Adds ~5% extra loss
        on col-edges relative to row-edges.
        """
        rng = np.random.default_rng(self._seed + 200)
        factor = np.ones((N_ROWS, N_COLS), dtype=np.float64)
        absorbance = (self._readout != "luminescence")
        for r in range(N_ROWS):
            for c in range(N_COLS):
                d_row = min(r, N_ROWS - 1 - r)
                d_col = min(c, N_COLS - 1 - c)
                d = min(d_row, d_col)
                # v4b: corner amplification (two exposed sides → ~10% worse)
                is_corner = (d_row == 0 and d_col == 0)
                # v4b: long-axis bias (col-edge worse than row-edge)
                col_edge_amp = 1.0 + (0.05 if d_col < d_row else 0.0)
                if absorbance:
                    if d == 0:    # outermost — concentrated chromogen
                        base = rng.uniform(1.20, 1.40) * col_edge_amp
                        if is_corner:
                            base = base * 1.10
                    elif d == 1:  # second ring
                        base = rng.uniform(1.06, 1.14)
                    else:
                        base = rng.uniform(0.98, 1.02)
                else:  # luminescence/fluorescence — viability loss
                    if d == 0:
                        base = rng.uniform(0.65, 0.78) / col_edge_amp
                        if is_corner:
                            base = base * 0.90
                    elif d == 1:
                        base = rng.uniform(0.84, 0.92)
                    else:
                        base = rng.uniform(0.98, 1.02)
                factor[r, c] = base
        return factor

    def _make_reader_gradient(self) -> np.ndarray:
        """Slow monotone optical bias from reader carriage / LED path.

        Real plate readers show ~3-6% peak-to-peak striping — usually a
        gentle slope across columns (LED warm-up / lamp position) plus a
        small per-row offset (detector channel matching).  Multiplicative.
        """
        rng = np.random.default_rng(self._seed + 300)
        # Random low-amplitude column slope (LED warm-up direction varies)
        col_amp = rng.uniform(0.02, 0.05)
        col_dir = rng.choice([-1.0, 1.0])
        col_slope = col_dir * col_amp * (np.arange(N_COLS) - (N_COLS - 1) / 2.0) / ((N_COLS - 1) / 2.0)
        # Per-row offsets (detector channel matching) ~1% std
        row_offsets = rng.normal(0.0, 0.01, N_ROWS)
        gradient = 1.0 + col_slope[None, :] + row_offsets[:, None]
        return gradient

    def _hill_equation(self, conc, ic50, hill, max_effect):
        """4-parameter Hill equation for dose-response.

        Returns fraction of signal remaining (1.0 = no effect, 0 = complete inhibition).
        """
        if conc <= 0:
            return 1.0
        response = 1.0 - max_effect * (conc ** hill) / (ic50 ** hill + conc ** hill)
        return float(max(0, response))

    def _noisy_well(self, row, col, true_val, extra_cv=0.0):
        """Apply heteroscedastic Poisson + multiplicative noise + biases.

        v4: PMT detection follows Poisson statistics (Sittampalam 2004
        NCBI assay-guidance ch.5; Iversen et al. 2006 Assay Drug Dev
        Technol 4:411-22). Real plate-reader noise has TWO independent
        components, both heteroscedastic:

          1. PMT shot noise: variance proportional to detected photons,
             so sigma_shot = sqrt(N_photons) in counts. The relative CV
             therefore SHRINKS as signal grows: 1/sqrt(N). For a 50000-RLU
             well CV_shot ~0.45%; for a 100-RLU well CV_shot ~10%.
          2. Multiplicative reader noise: pipetting volume, well-to-well
             chromogen variation, lamp flicker. Constant CV regardless of
             signal level (~3-5% per BMG / Molecular Devices specs).

        Plus a small additive read-noise / dark-current floor (PMT dark
        count rate; typical 10-50 cnt for luminescence, well below the
        v3-era 1%-of-max value that destroyed neg-control SNR).

        Model:
            measured = (true * edge * gradient) * (1 + N(0, cv_mult))
                       + N(0, sqrt(true * edge * gradient * shot_gain))
                       + N(0, dark_floor)

        shot_gain converts "signal counts" into "photons that produced
        them": for absorbance (intensity-ratio measurement) the effective
        shot scaling is small — the relevant statistic is really the
        photon count at the detector, which is large even for OD~2.
        For luminescence the encoded counts ARE photons, so shot_gain=1.
        """
        rng = self._rng
        cv = self._noise_cv + extra_cv
        edge = self._edge_factor[row, col]
        gradient = self._reader_gradient[row, col]
        biased = true_val * edge * gradient

        # 1. multiplicative reader noise (pipette, lamp, well variation)
        val = biased * (1.0 + rng.normal(0, cv))

        # 2. shot noise sigma proportional to sqrt(signal). Encoded-domain
        # so we work in units of the assay output (OD or RLU) and convert
        # via shot_gain.
        if self._readout == "luminescence":
            # 1 cnt = 1 photon to first order; sigma = sqrt(N) in counts.
            shot_sigma = np.sqrt(max(biased, 0.0))
        else:
            # OD = -log10(I/I0); for I0 ~10^6 photons typical and OD ~1
            # we have I~10^5 photons → sigma_I/I ~0.3% → sigma_OD ~0.0014.
            # Approximated as: sigma_OD = 0.0015 * sqrt(biased / 0.5)
            # so a 0.5-OD well has 0.15% relative shot noise, 2.0-OD has
            # 0.3%. Negligible vs cv_mult for normal absorbance, but
            # present for completeness.
            shot_sigma = 0.0015 * np.sqrt(max(biased, 0.0) / 0.5)
        val += rng.normal(0, shot_sigma)

        # 3. dark-current / read-noise floor
        if self._readout == "luminescence":
            dark_floor = 30.0  # ~30 RLU PMT dark count (BMG / Berthold spec)
        else:
            dark_floor = 0.002  # ~0.002 OD photometric noise floor
        val += rng.normal(0, dark_floor)
        return val

    def _generate_plate(self):
        """Generate plate data from experiment definition.

        Applies: dose-response (Hill) + edge effect (evaporation) +
        reader optics gradient + heteroscedastic Gaussian noise.
        """
        for compound in self._compounds:
            rows = compound["rows"]
            ic50 = compound["ic50"]
            hill = compound["hill"]
            max_effect = compound["max_effect"]

            for row in rows:
                # Positive control: max signal (no drug)
                for col in self._pos_cols:
                    val = self._noisy_well(row, col, self._max_val)
                    self._plate[row, col] = max(self._blank, val)

                # Negative control: blank (media only) — extra CV near floor
                for col in self._neg_cols:
                    val = self._noisy_well(row, col, self._blank, extra_cv=self._noise_cv)
                    self._plate[row, col] = max(0, val)

                # Drug concentrations
                for ci, col in enumerate(self._drug_cols):
                    conc = self._concentrations[ci]
                    response = self._hill_equation(conc, ic50, hill, max_effect)
                    true_signal = self._max_val * response
                    val = self._noisy_well(row, col, true_signal)
                    self._plate[row, col] = max(self._blank * 0.5, val)

    def _add_outliers(self):
        """Add outlier wells (pipetting errors, bubbles, missed wells).

        Real outlier patterns:
          - Bubble in well: single very-high fluorescence spike.
          - Missed pipette: single near-zero well.
          - Wet/contaminated tip: 2-3 ADJACENT wells in the same row all
            biased the same direction (operator carries error along a row).

        v5: Outliers DO NOT land in control columns. Real plates with
        contaminants in pos/neg controls are flagged at QC and either
        re-run or excluded — so the corpus of analyzable plate data is
        biased away from control-well outliers. Without this, ~30% of
        seeds produced Z' < 0.2 from a single bright contaminant in
        pos_ctrl/neg_ctrl bleeding via crosstalk, which is realistic
        as raw data but unrealistic for plates that have passed QC.
        Bright outliers in drug wells are kept — those are what an
        analyst actually looks for.
        """
        rng = self._rng
        # Drug columns + non-control wells only: outliers visible to the
        # analyst as data, not as a failed-QC pos_ctrl/neg_ctrl.
        drug_cols = self._drug_cols
        # 1-2 isolated outliers (single-well events)
        n_isolated = int(rng.integers(1, 3))
        for _ in range(n_isolated):
            row = int(rng.integers(0, N_ROWS))
            col = int(rng.choice(drug_cols))
            if rng.random() < 0.5:
                # bubble / fluorescent contaminant — bright spike
                # v5: range tightened from 1.3-1.8 to 1.1-1.4. Above
                # 1.4× the brightest legitimate well is physically
                # implausible for a bubble (refractive lensing effect)
                # or a fluorescent contaminant (extra ATP would have
                # to come from somewhere).
                self._plate[row, col] = self._max_val * rng.uniform(1.1, 1.4)
            else:
                # missed well — near-zero
                self._plate[row, col] = self._blank * rng.uniform(0.2, 0.8)
            self._outliers.append((row, col))

        # ~50% chance: a 2-3 well adjacent cluster from a wet/bad tip in one row
        if rng.random() < 0.5:
            row = int(rng.integers(0, N_ROWS))
            # v5: cluster confined to drug columns so it represents a
            # bad-tip carryover within the dose-response part of the plate.
            start_col_options = [c for c in drug_cols if c <= drug_cols[-1] - 1]
            if start_col_options:
                start_col = int(rng.choice(start_col_options))
                cluster_len = int(rng.integers(2, 4))
                direction = rng.uniform(0.55, 0.85)  # biased low together
                for k in range(cluster_len):
                    col = start_col + k
                    if col not in drug_cols:
                        break
                    self._plate[row, col] *= direction
                    self._outliers.append((row, col))

    def _apply_crosstalk(self, plate: np.ndarray) -> np.ndarray:
        """v3 + v4: Well-to-well cross-talk for luminescence assays.

        Promega application note (2019), Berthold "Minimizing Crosstalk",
        BMG LABTECH "What is cross-talk?": white microplates leak 1-5% of
        each well's signal into each rook-adjacent neighbour, plus ~0.5-1%
        diagonally, through plate plastic. Black plates lower this by ~10x
        but our default is the standard white luminescence plate.

        v4: Crosstalk is ANISOTROPIC, not symmetric. Real plates have
        manufacturing variation: well-wall thickness, polymer scattering
        properties, and even the carriage-incident angle differ between
        the four rook neighbours. BMG measurements (TM287 fig 3) show
        20-40% variation between the four rook-leak ratios for a single
        bright well. Per-direction (above/below/left/right) leak is
        sampled independently; the result is a stable plate-wide kernel
        that is roughly the right magnitude but breaks the symmetry that
        would let a smart agent cancel leak with a single subtract-the-
        mean step.

        v4: The kernel is sampled ONCE per plate (not per neighbour),
        so the asymmetry is a fixed pattern of the instrument — agents
        could in principle calibrate it with a single bright-well plate.
        That matches real instruments where the leak pattern IS reproducible
        across runs.
        """
        rng = np.random.default_rng(self._seed + 400)
        # v4: 4 independent rook-leak fractions (anisotropic).
        # Range tightened to literature 1.5-3.5% (BMG / Berthold typical
        # white-plate spec for adjacent wells).
        leak_above = float(rng.uniform(0.015, 0.035))
        leak_below = float(rng.uniform(0.015, 0.035))
        leak_left  = float(rng.uniform(0.015, 0.035))
        leak_right = float(rng.uniform(0.015, 0.035))
        # 4 independent diag-leak fractions (smaller, 0.4-1.2% per BMG)
        diag_NE = float(rng.uniform(0.004, 0.012))
        diag_NW = float(rng.uniform(0.004, 0.012))
        diag_SE = float(rng.uniform(0.004, 0.012))
        diag_SW = float(rng.uniform(0.004, 0.012))
        kernel = np.array([
            [diag_NW, leak_above, diag_NE],
            [leak_left, 1.0, leak_right],
            [diag_SW, leak_below, diag_SE],
        ], dtype=np.float64)
        out = np.zeros_like(plate)
        H, W = plate.shape
        for r in range(H):
            for c in range(W):
                acc = 0.0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < H and 0 <= cc < W:
                            acc += kernel[dr + 1, dc + 1] * plate[rr, cc]
                out[r, c] = acc
        return out

    def _apply_substrate_decay(self, plate: np.ndarray) -> np.ndarray:
        """v4: Time-of-read substrate decay for luminescence assays.

        Real plate readers (BMG, Tecan, Promega GloMax) scan rows in a
        serpentine pattern, taking ~30-60 seconds for a full 96-well read.
        Glow-type luminescence substrates (CellTiter-Glo, BrightGlo,
        NanoGlo) lose 5-10% of signal per minute due to substrate
        consumption. So the LAST well read is dimmer than the FIRST even
        when their true ATP / luciferase amounts are identical.

        Serpentine order: row 0 left→right, row 1 right→left, row 2
        left→right, ... The decay is monotone in *read* order, NOT in
        plate (r, c) order — visible as a tilted gradient that flips
        direction each row.
        """
        rng = np.random.default_rng(self._seed + 600)
        # Total signal lost over the whole read (8-15% typical for a
        # 60-sec full-plate read of CellTiter-Glo; Promega TM287 fig 5
        # shows ~10% over 60s after substrate addition. v4: widened upper
        # range so the read-order tilt is visibly distinguishable from
        # the spatial edge effect.
        total_decay = float(rng.uniform(0.08, 0.15))
        H, W = plate.shape
        n_wells = H * W
        decay = np.ones((H, W), dtype=np.float64)
        for r in range(H):
            cols = range(W) if (r % 2 == 0) else range(W - 1, -1, -1)
            for read_idx, c in enumerate(cols):
                # Linear decay across read order (substrate near-zero-order kinetics
                # over the read window; exp would be more correct over hours)
                t = (r * W + read_idx) / (n_wells - 1)
                decay[r, c] = 1.0 - total_decay * t
        return plate * decay

    def _apply_detector_saturation(self, plate: np.ndarray) -> np.ndarray:
        """v3: PMT / photodiode saturation near the top of the dynamic range.

        Real plate readers (BMG "Enhanced Dynamic Range" page; Promega
        GloMax docs) show flat-top clipping when bright wells exceed the
        detector linear range — analyst response is "lower the gain and
        re-read." We model this with a soft-knee ceiling at ~92-95% of
        the assay max, with small per-well electronics jitter so saturated
        wells aren't all mathematically identical (they cluster within a
        narrow band ~0.5% wide, which is what the histogram of a saturated
        plate actually looks like).
        """
        rng = np.random.default_rng(self._seed + 500)
        if self._readout == "luminescence":
            # raw RLU domain, ceiling near uint16 top
            ceiling = 62000.0
            knee = 0.85 * ceiling
        else:
            # OD domain; max_val ~1.8-2.5; reader linear up to ~OD 3 then
            # saturates. We saturate ABOVE the assay max (for outliers /
            # cross-talk-amplified wells) so normal wells are unaffected.
            ceiling = max(self._max_val * 1.25, 3.0)
            knee = 0.85 * ceiling

        out = plate.copy()
        # Soft-knee compression: values above knee get compressed
        # asymptotically toward ceiling. Adds ~0.5% jitter at saturation.
        mask = out > knee
        if mask.any():
            excess = out[mask] - knee
            head = ceiling - knee
            # 1 - exp(-x/head) saturates smoothly to head
            compressed = head * (1.0 - np.exp(-excess / head))
            jitter = 1.0 + rng.normal(0.0, 0.005, mask.sum())
            out[mask] = (knee + compressed) * jitter
        return out

    def _encode_plate(self, plate: np.ndarray) -> np.ndarray:
        """Encode float plate values to uint16.

        Absorbance: OD * 10000 (e.g. 1.234 OD → 12340)
        Luminescence: raw RLU clamped to 0-65535
        """
        if self._readout == "luminescence":
            return np.clip(plate, 0, 65535).astype(np.uint16)
        else:
            return np.clip(plate * 10000, 0, 65535).astype(np.uint16)

    def _make_reference_plate(self) -> np.ndarray:
        """Generate reference wavelength plate.

        Reference wavelength has low uniform background (no dose-response
        pattern) — used for path-length correction.  For luminescence
        instruments there is no reference, so return the primary plate.

        Critically, reference wavelength sees the SAME geometric biases
        (edge evaporation, path-length, meniscus) as the primary — that's
        why the dual-wavelength path-length correction works.  So we apply
        the same edge_factor + reader_gradient as the primary plate.
        """
        if self._readout == "luminescence":
            return self._plate_primary.copy()

        rng = np.random.default_rng(self._seed + 100)
        # Low OD background with slight noise
        base_od = rng.uniform(0.04, 0.12, (N_ROWS, N_COLS))
        # Apply the same reader gradient as the primary plate (both
        # wavelengths share LED/detector path).  For evaporation: edge
        # wells have higher OD at all wavelengths because the concentrated
        # medium has a higher path-length absorbance.  Independent of
        # whether the primary edge_factor is >1 (absorbance) or <1
        # (fluorescence), evaporation always boosts reference OD.
        if (self._edge_factor > 1.0).any():
            # Absorbance edge_factor: use it directly (already >1 at edges).
            evap_boost = 1.0 + (self._edge_factor - 1.0) * 0.5
        else:
            evap_boost = 1.0 + (1.0 - self._edge_factor) * 0.5
        ref_od = base_od * evap_boost * self._reader_gradient
        # v3: spectral leak from primary chromogen. Real chromogens absorb
        # weakly at the reference wavelength too — e.g. yellow MTT formazan
        # has ~5-10% of its peak absorbance at 690 nm. So reference OD
        # rises with TRUE primary signal in dose-response columns. Without
        # this the reference channel of a real ELISA / MTT plate would be
        # flat noise; instead it shows a faint shadow of the primary
        # pattern. The path-length correction step (primary − k*reference)
        # works because k is small and roughly known per chromogen.
        # v4b: per-well leak variance — chromogen concentration drift across
        # the plate means the spectral overlap fraction wobbles ~10-15%
        # well-to-well. A perfectly uniform leak would let an agent
        # subtract `0.07 * primary` and recover an artifact-free reference;
        # the per-well variance breaks that shortcut.
        # v5: leak_mean tightened from 0.05-0.10 to 0.02-0.04. Real
        # ELISA HRP/TMB peaks at 450 nm with ~1-3% spectral overlap at
        # 620 nm reference; MTT formazan ~5% at 690 nm. The 5-10% range
        # made the reference channel a near-mirror of the primary plate
        # rather than a faint shadow, which would let an agent extract
        # the dose-response purely from the reference channel — the
        # opposite of what dual-wavelength path-length correction is for.
        leak_mean = float(rng.uniform(0.02, 0.04))
        leak_per_well = leak_mean * (1.0 + rng.normal(0, 0.12, (N_ROWS, N_COLS)))
        ref_od = ref_od + leak_per_well * self._plate
        # Per-well reader noise (small)
        ref_od *= 1.0 + rng.normal(0.0, 0.04, (N_ROWS, N_COLS))
        ref_od = np.clip(ref_od, 0.01, None)
        return self._encode_plate(ref_od)

    # -- SimulationBridge interface --

    def _update_mode(self):
        if "Channel" not in self.state_devices:
            return  # keep current mode when no devices are registered
        ch = self.state_devices["Channel"]
        ch_label = ch.get("label", ch.get("Label", ""))

        # "ref" in label → reference wavelength (mode 1)
        if "ref" in ch_label.lower():
            self.mode = 1
        else:
            self.mode = 0

    def set_focal_plane(self, z):
        pass

    def snap_frame(self, mask=None, exposure=50, intensity=100, **kwargs):
        """Return an 8x12 uint16 plate reading.

        mode 0: primary wavelength
        mode 1: reference wavelength
        """
        self._update_mode()

        if self.mode == 1:
            return self._plate_reference.copy()
        return self._plate_primary.copy()

    def get_ground_truth(self):
        """Return ground truth for grading."""
        pos_vals = [self._plate[r, c] for c in self._pos_cols for r in range(N_ROWS)]
        neg_vals = [self._plate[r, c] for c in self._neg_cols for r in range(N_ROWS)]

        encoding = "OD_x_10000" if self._readout != "luminescence" else "raw_RLU"

        return {
            "assay_name": self._assay_name,
            "assay_type": self.assay_type,
            "units": self._units,
            "encoding": encoding,
            "pixel_dtype": "uint16",
            "plate_shape": [N_ROWS, N_COLS],
            "wavelength_primary": self._wavelength_primary,
            "wavelength_reference": self._wavelength_reference,
            "plate_values": self._plate.round(4).tolist(),
            "concentrations": self._concentrations,
            "compounds": [
                {
                    "name": c["name"],
                    "rows": c["rows"],
                    "ic50": c["ic50"],
                    "hill": c["hill"],
                    "max_effect": c["max_effect"],
                }
                for c in self._compounds
            ],
            "pos_ctrl_mean": round(float(np.mean(pos_vals)), 4),
            "neg_ctrl_mean": round(float(np.mean(neg_vals)), 4),
            "outlier_wells": [(int(r), int(c)) for r, c in self._outliers],
            "layout": {
                "pos_ctrl_cols": self._pos_cols,
                "neg_ctrl_cols": self._neg_cols,
                "drug_cols": self._drug_cols,
            },
        }
