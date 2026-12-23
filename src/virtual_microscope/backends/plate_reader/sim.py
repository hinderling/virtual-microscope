"""
PlateReaderSim — 96-well plate reader simulator.

Two views of the same plate:
  - the reading: an 8-row x 12-column uint16 image, one pixel per well;
  - the photo: what the camera above the plate sees (RGB), see photo.py.

Encoding:
  - Absorbance assays: OD x 10000  (e.g. OD 1.234 → 12340)
  - Luminescence:      raw RLU clamped to uint16 range

Channels (LED/filter):
  - mode 0 (primary):   primary-wavelength plate
  - mode 1 (reference): reference-wavelength plate (low background)
  - mode 2 (photo):     photograph of the plate on the light pad (or glowing in the dark)

For luminescence the reference channel returns the same as primary
(single-channel instrument).

No stage, no Z, no objective, no SLM — just Camera + LED + Filter Wheel.

Usage via SimulationBridge:
    sim = PlateReaderSim(assay_type='elisa', seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np

from virtual_microscope.backends.plate_reader.assay import FINISHED, PROTOCOLS, TimeCourse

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
    "bradford": {
        "name": "Coomassie Bradford Protein Assay",
        "readout": "absorbance",
        "wavelength_primary": 595,
        "wavelength_reference": 690,
        "units": "OD",
        "blank_value": 0.12,
        "max_value": 1.6,
        "noise_cv": 0.05,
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
    "kinase": {
        "name": "Fluorogenic Kinase Assay",
        "readout": "fluorescence",
        "wavelength_primary": 535,
        "wavelength_reference": 620,
        "units": "RFU",
        "blank_value": 180,
        "max_value": 58000,
        "noise_cv": 0.045,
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

MODE_PRIMARY, MODE_REFERENCE, MODE_PHOTO = 0, 1, 2

# ``kinetic_rate`` at which the assay plays at its normal speed (under a minute for everything)
NORMAL_RATE = 0.08
FAST_FORWARD = 8.0
DETECTOR_CEILING = 62000.0   # counts at which the photomultiplier is saturated
PHOTO_SIZE = (1024, 768)     # width, height of the camera above the plate


class PlateReaderSim:
    """96-well plate reader simulator.

    Output: 8x12 uint16 array, each pixel = one well, or an RGB photograph on the photo channel.

    Parameters
    ----------
    assay_type : str
        'elisa', 'viability', or 'fluorescence'.
    experiment : dict, optional
        Experiment definition. Defaults to dual compound screen.
    seed : int
        Random seed.
    kinetic : bool
        False: the plate is finished, readings are the endpoint.  True: the assay starts when the
        simulation starts; reagent is dispensed and the signal develops to the same endpoint.
    kinetic_rate : float
        Speed of the assay (0.08 = normal, about 45 s from the first drop to the endpoint).
    kinetic_initial : float
        Fraction of the final signal that is there before the reagent is added.
    """

    instrument_class: str = "plate_reader"
    supports_transmitted: bool = False
    continuous: bool = True
    wellplate_supported: bool = False
    sample_capabilities: dict = {
        "instrument_class": "plate_reader",
        "supports_transmitted": False,
        "supports_epi": False,
    }

    def __init__(
        self,
        assay_type: str = "viability",
        experiment: dict = None,
        seed: int = 42,
        kinetic: bool = False,
        kinetic_rate: float = 0.08,
        kinetic_initial: float = 0.02,
    ):
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self.assay_type = assay_type
        self._kinetic = bool(kinetic)
        self._kinetic_rate = float(kinetic_rate)
        self._kinetic_initial = float(np.clip(kinetic_initial, 0.0, 1.0))
        self._time = 0.0
        self._kinetic_progress = 0.0 if self._kinetic else 1.0

        # SimulationBridge interface
        self.mode = MODE_PRIMARY
        self.camera_offset = [0, 0]
        self.state_devices = {}

        # Assay parameters
        preset = ASSAY_PRESETS.get(assay_type, ASSAY_PRESETS["viability"])
        self._assay_name = preset["name"]
        self._readout = preset["readout"]
        self._is_absorbance = (self._readout == "absorbance")
        self._is_luminescence = (self._readout == "luminescence")
        self._wavelength_primary = preset["wavelength_primary"]
        self._wavelength_reference = preset["wavelength_reference"]
        self._units = preset["units"]
        self._blank = preset["blank_value"]
        self._max_val = preset["max_value"]
        self._noise_cv = preset["noise_cv"]

        # Live detector read RNG (for per-snap shot & read noise)
        self._read_rng = np.random.default_rng(self._seed + 900)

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

        # Generate plate data (float64 OD / RLU / RFU values)
        self._plate = np.zeros((N_ROWS, N_COLS), dtype=np.float64)
        self._generate_plate()

        # Introduce outlier wells (pipetting errors, bubbles, missed wells).
        self._outliers = []
        self._outlier_cause = {}   # (row, col) -> what the photo shows there
        self._add_outliers()

        # Well-to-well optical cross-talk through plate plastic / optical bottom.
        # Strongest on white luminescence plates (1.5-3.5% rook), subtle on
        # black-walled fluorescence plates (0.3-0.8%) and clear absorbance
        # plates (0.4-0.9% refractive scatter between adjacent wells).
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
        if self._is_luminescence:
            self._plate = self._apply_substrate_decay(self._plate)

        # Instrument stray light: Beer-Lambert monochromator stray-light
        # ceiling for absorbance; faint excitation/ambient pedestal for
        # fluorescence and luminescence.
        self._plate = self._apply_stray_light(self._plate)

        # Store pre-saturation linear plate for live exposure/intensity scaling
        self._plate_linear_primary = self._plate.copy()
        self._plate_endpoint_primary = self._plate_linear_primary.copy()

        # Course of the assay: when each column gets its reagent and how fast its wells react
        style = assay_type if assay_type in PROTOCOLS else "viability"
        self._style = style
        self._course = TimeCourse(PROTOCOLS[style], self._seed)
        self._square_cameras = {}  # for render_plate_image()
        self._camera = None        # made for the first photo
        self._stirring = None
        self._last_command = ""

        if self._kinetic:
            self._update_kinetic_plate()

        # v3: Detector saturation / PMT non-linearity at nominal gain.
        self._plate = self._apply_detector_saturation(self._plate_linear_primary)

        # Reference wavelength of the finished plate; the dye's small share of it follows the assay
        self._plate_endpoint_reference = self._make_reference_plate_linear()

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
        absorbance = self._is_absorbance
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
        # so we work in units of the assay output (OD, RLU, or RFU).
        if not self._is_absorbance:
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
        if not self._is_absorbance:
            dark_floor = 30.0 if self._is_luminescence else 25.0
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
                self._outlier_cause[row, col] = "contaminated"
                # bubble / fluorescent contaminant — bright spike
                # v5: range tightened from 1.3-1.8 to 1.1-1.4. Above
                # 1.4× the brightest legitimate well is physically
                # implausible for a bubble (refractive lensing effect)
                # or a fluorescent contaminant (extra ATP would have
                # to come from somewhere).
                self._plate[row, col] = self._max_val * rng.uniform(1.1, 1.4)
            else:
                self._outlier_cause[row, col] = "missed"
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
                    self._outlier_cause.setdefault((row, col), "short")
                    self._outliers.append((row, col))

    def _apply_crosstalk(self, plate: np.ndarray) -> np.ndarray:
        """Anisotropic well-to-well optical cross-talk through plate plastic.

        Promega application note (2019), Berthold "Minimizing Crosstalk",
        BMG LABTECH "What is cross-talk?":
          - White luminescence plates leak 1.5-3.5% into rook-adjacent wells
            and 0.4-1.2% diagonally through omnidirectional photon scatter.
          - Black-walled fluorescence plates leak ~0.3-0.8% rook / 0.1-0.3%
            diagonally through the clear optical bottom window.
          - Clear absorbance plates show subtle ~0.4-0.8% rook / 0.1-0.25%
            diagonal refractive scatter between adjacent wells.

        Per-direction leak is sampled independently once per plate to capture
        real well-wall thickness and carriage-angle anisotropy.
        """
        rng = np.random.default_rng(self._seed + 400)
        if self._is_luminescence:
            rook_lo, rook_hi = 0.015, 0.035
            diag_lo, diag_hi = 0.004, 0.012
        elif self._readout == "fluorescence":
            rook_lo, rook_hi = 0.003, 0.008
            diag_lo, diag_hi = 0.001, 0.003
        else:
            rook_lo, rook_hi = 0.004, 0.008
            diag_lo, diag_hi = 0.001, 0.0025

        leak_above = float(rng.uniform(rook_lo, rook_hi))
        leak_below = float(rng.uniform(rook_lo, rook_hi))
        leak_left = float(rng.uniform(rook_lo, rook_hi))
        leak_right = float(rng.uniform(rook_lo, rook_hi))
        diag_NE = float(rng.uniform(diag_lo, diag_hi))
        diag_NW = float(rng.uniform(diag_lo, diag_hi))
        diag_SE = float(rng.uniform(diag_lo, diag_hi))
        diag_SW = float(rng.uniform(diag_lo, diag_hi))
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

    def _apply_stray_light(self, plate: np.ndarray) -> np.ndarray:
        """Model instrument stray light in the optical path.

        - Absorbance: finite monochromator/filter stray-light fraction
          ``S_stray ~ 0.06-0.14%`` of incident beam compresses very high OD:
              T_meas = (10^(-OD) + S_stray) / (1 + S_stray)
              OD_meas = -log10(T_meas)
        - Luminescence / fluorescence: faint uniform ambient / excitation
          bleed-through pedestal across the well array.
        """
        rng = np.random.default_rng(self._seed + 450)
        if self._is_absorbance:
            s_stray = float(rng.uniform(0.0006, 0.0014))
            trans = (np.power(10.0, -np.clip(plate, 0.0, 6.0)) + s_stray) / (1.0 + s_stray)
            return -np.log10(np.clip(trans, 1e-6, 1.0))
        elif self._is_luminescence:
            pedestal = float(rng.uniform(12.0, 28.0))
            return plate + pedestal
        else:
            pedestal = float(rng.uniform(35.0, 70.0))
            return plate + pedestal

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

    def _apply_detector_saturation(
        self, plate: np.ndarray, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        """v3: PMT / photodiode saturation near the top of the dynamic range.

        Real plate readers (BMG "Enhanced Dynamic Range" page; Promega
        GloMax docs) show flat-top clipping when bright wells exceed the
        detector linear range — analyst response is "lower the gain and
        re-read." We model this with a soft-knee ceiling with small
        per-well electronics jitter so saturated wells cluster within a
        narrow ~0.5% band.
        """
        if rng is None:
            rng = np.random.default_rng(self._seed + 500)
        if not self._is_absorbance:
            # raw RLU / RFU domain, ceiling near uint16 top
            ceiling = DETECTOR_CEILING
            knee = 0.85 * ceiling
        else:
            # OD domain; linear up to ~OD 3.0-3.5 then smoothly rolls off
            # toward ADC / photometric stray-light ceiling (~4.5 OD at
            # elevated exposure/gain so exposure scaling remains monotonic
            # while saturating wells compress smoothly below 65535).
            ceiling = max(self._max_val * 1.6, 4.2)
            knee = 0.78 * ceiling

        out = plate.copy()
        mask = out > knee
        if mask.any():
            excess = out[mask] - knee
            head = ceiling - knee
            compressed = head * (1.0 - np.exp(-excess / head))
            jitter = 1.0 + rng.normal(0.0, 0.005, mask.sum())
            out[mask] = (knee + compressed) * jitter
        return out

    def _encode_plate(self, plate: np.ndarray) -> np.ndarray:
        """Encode float plate values to uint16.

        Absorbance: OD * 10000 (e.g. 1.234 OD → 12340)
        Luminescence / fluorescence: raw RLU / RFU clamped to 0-65535
        """
        if not self._is_absorbance:
            return np.clip(plate, 0, 65535).astype(np.uint16)
        else:
            return np.clip(plate * 10000.0, 0, 65535).astype(np.uint16)

    def _make_reference_plate_linear(self) -> np.ndarray:
        """Generate linear float reference-wavelength plate.

        Reference wavelength has low uniform background (no strong
        dose-response) — used for path-length correction. For luminescence
        instruments there is no reference wavelength, so return primary.
        """
        if self._is_luminescence:
            self._reference_leak = np.ones((N_ROWS, N_COLS))
            return self._plate_endpoint_primary.copy()

        rng = np.random.default_rng(self._seed + 100)
        if not self._is_absorbance:
            # Fluorescence reference channel (e.g. 620 nm background / bleed)
            base_ref = rng.uniform(120.0, 260.0, (N_ROWS, N_COLS))
            evap_boost = 1.0 + (1.0 - self._edge_factor) * 0.35
            ref_val = base_ref * evap_boost * self._reader_gradient
            leak_mean = float(rng.uniform(0.015, 0.03))
            leak_per_well = leak_mean * (1.0 + rng.normal(0, 0.12, (N_ROWS, N_COLS)))
            ref_val = ref_val + leak_per_well * self._plate_endpoint_primary
            gain = 1.0 + rng.normal(0.0, 0.03, (N_ROWS, N_COLS))
            ref_val *= gain
            self._reference_leak = leak_per_well * gain
            return np.clip(ref_val, 10.0, None)

        # Low OD background with slight noise
        base_od = rng.uniform(0.04, 0.12, (N_ROWS, N_COLS))
        if (self._edge_factor > 1.0).any():
            evap_boost = 1.0 + (self._edge_factor - 1.0) * 0.5
        else:
            evap_boost = 1.0 + (1.0 - self._edge_factor) * 0.5
        ref_od = base_od * evap_boost * self._reader_gradient
        leak_mean = float(rng.uniform(0.02, 0.04))
        leak_per_well = leak_mean * (1.0 + rng.normal(0, 0.12, (N_ROWS, N_COLS)))
        ref_od = ref_od + leak_per_well * self._plate_endpoint_primary
        gain = 1.0 + rng.normal(0.0, 0.04, (N_ROWS, N_COLS))
        ref_od *= gain
        self._reference_leak = leak_per_well * gain
        return np.clip(ref_od, 0.01, None)

    # -- SimulationBridge interface --

    def _channel_mode(self) -> int:
        """Channel chosen on the device (or the last ``mode`` when no device is registered)."""
        ch = self.state_devices.get("Channel")
        if ch is None:
            return self.mode
        label = str(ch.get("label", ch.get("Label", "")) or "").lower()
        if "photo" in label:
            return MODE_PHOTO
        return MODE_REFERENCE if "ref" in label else MODE_PRIMARY

    def _update_mode(self):
        self.mode = self._channel_mode()

    # The two instruments have different sensors: one value per well, or a colour camera.
    @property
    def viewport_width(self) -> int:
        return PHOTO_SIZE[0] if self._channel_mode() == MODE_PHOTO else N_COLS

    @property
    def viewport_height(self) -> int:
        return PHOTO_SIZE[1] if self._channel_mode() == MODE_PHOTO else N_ROWS

    @property
    def rgb_mode(self) -> bool:
        return self._channel_mode() == MODE_PHOTO

    @property
    def pixel_dtype(self):
        return np.uint8 if self._channel_mode() == MODE_PHOTO else np.uint16

    def set_focal_plane(self, z):
        pass

    # -- Course of the assay --

    @property
    def assay_time(self) -> float:
        """Seconds of the protocol (dispensing starts at 3 s); a finished plate is far beyond."""
        if not self._kinetic:
            return FINISHED + self._time
        return self._time * self._kinetic_rate / NORMAL_RATE

    def start_kinetic(self, initial_fraction: float = 0.02, rate: float = NORMAL_RATE):
        """Start the assay from the beginning: the signal grows from ``initial_fraction`` to 1."""
        self._kinetic = True
        self._kinetic_initial = float(np.clip(initial_fraction, 0.0, 1.0))
        self._kinetic_rate = float(max(1e-4, rate))
        self._time = 0.0
        self._stirring = None
        self._update_kinetic_plate()

    def finish_assay(self):
        """Skip to the finished plate (endpoint reading)."""
        self._kinetic = False
        self._time = 0.0
        self._kinetic_progress = 1.0
        self._stirring = None
        self._plate_linear_primary = self._plate_endpoint_primary.copy()

    def _update_kinetic_plate(self):
        """Signal of every well at the current time.  A closed formula: any time step gives the same."""
        p = self._kinetic_initial + (1.0 - self._kinetic_initial) * self._course.signal(self.assay_time)
        baseline = float(self._blank)
        plate = baseline + (self._plate_endpoint_primary - baseline) * p
        if self._is_luminescence:
            plate = plate * float(np.exp(-0.0015 * self._time))
        self._plate_linear_primary = plate
        self._kinetic_progress = float(np.mean(p))

    def _obey_assay_device(self) -> float:
        """Carry out a new command of the Assay device; returns the speed of time."""
        dev = self.state_devices.get("Assay")
        command = str((dev or {}).get("label", "") or "")
        if command != self._last_command:
            self._last_command = command
            if command == "Restart":
                self.start_kinetic(self._kinetic_initial, self._kinetic_rate)
            elif command == "Endpoint":
                self.finish_assay()
        return FAST_FORWARD if command == "Fast-forward" else 1.0

    def step(self, dt: float = 1.0):
        """Advance the assay by dt seconds (reaction, glow decay, thermal drift, streaks)."""
        speed = self._obey_assay_device()
        dt = float(dt) * speed
        if dt <= 0.0:
            return
        self._time += dt
        if self._kinetic:
            self._update_kinetic_plate()
        elif self._is_luminescence:
            # Gentle continuous glow-luminescence substrate consumption (~0.15%/step)
            decay = float(np.exp(-0.0015 * self._time))
            self._plate_linear_primary = self._plate_endpoint_primary * decay
        else:
            # Subtle thermal/evaporative optical equilibration drift (<0.15% over long runs)
            drift = 1.0 + 0.0012 * (1.0 - float(np.exp(-0.04 * self._time)))
            self._plate_linear_primary = self._plate_endpoint_primary * drift
        if self._stirring is not None:
            self._stirring.advance_to(self.assay_time)

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — same as step."""
        self.step(dt)

    @property
    def _plate_linear_reference(self) -> np.ndarray:
        """Reference wavelength now: constant background plus the dye's small leak."""
        missing = self._plate_endpoint_primary - self._plate_linear_primary
        return self._plate_endpoint_reference - self._reference_leak * missing

    # -- Photograph --

    def _make_camera(self, style: str, size=None):
        from virtual_microscope.backends.plate_reader import photo

        cause = self._outlier_cause
        volume = np.ones((N_ROWS, N_COLS))
        volume[[0, -1], :] *= 0.95      # evaporation from the outer wells
        volume[:, [0, -1]] *= 0.95
        for (r, c), why in cause.items():
            if why == "short":
                volume[r, c] = 0.68     # the leaky tip delivered too little
        # people draw a line where one compound ends and the next begins
        edges = {max(c["rows"]) + 1 for c in self._compounds if c["rows"]} - {N_ROWS}
        view = photo.default_view(self._seed) if size is None else photo.default_view(
            self._seed, width=size[0], height=size[1], px_per_mm=size[2])
        return photo.PlateCamera(
            style, self._seed, view, row_groups=[(e - 4) * 9.0 for e in sorted(edges)],
            volume_factor=volume.ravel(),
            unfilled=[r * N_COLS + c for (r, c), why in cause.items() if why == "missed"],
            contaminated=[r * N_COLS + c for (r, c), why in cause.items() if why == "contaminated"],
            course=TimeCourse(PROTOCOLS[style], self._seed) if style != self._style else self._course,
        )

    def _well_state(self, camera, course, endpoint, t):
        """What the camera sees at protocol time ``t`` on a plate that ends at ``endpoint``."""
        from virtual_microscope.backends.plate_reader import photo
        from virtual_microscope.backends.plate_reader.assay import Stirring

        # only the plate in the reader keeps its streaks; pictures of other plates start afresh
        ours = course is self._course and t == self.assay_time
        stirring = self._stirring if ours else None
        if stirring is None:
            stirring = Stirring(course, self._seed, camera.dissolving_from())
            stirring.advance_to(t)
            if ours:
                self._stirring = stirring
        reaction = course.reaction(t)
        glow = None
        if camera.protocol.plate != "clear":
            glow = np.clip(endpoint / DETECTOR_CEILING, 0.0, 1.6) * reaction
            if self._is_luminescence:
                glow = glow * float(np.exp(-0.0015 * self._time))
        return photo.WellState(
            od=np.maximum(endpoint - 0.6 * self._blank, 0.0) if glow is None else endpoint,
            reaction=reaction, stopped=course.stopped(t), level=course.level(t),
            pattern=stirring.pattern, glow=glow, time=t, dispenser_x=course.dispenser_x(t),
        )

    def render_plate_image(
        self,
        frame: np.ndarray | None = None,
        assay_style: str | None = None,
        noise_seed: int | None = None,
    ) -> np.ndarray:
        """Photograph of the plate as a 512x512 RGB image.

        Shows the plate as it is now, or a finished plate with the given reading ``frame``
        (8x12, encoded like a snap or in OD).  ``assay_style`` picks other dyes.
        """
        style = str(assay_style or self._style).lower()
        if style not in PROTOCOLS:
            style = "viability"
        if style not in self._square_cameras:
            self._square_cameras[style] = self._make_camera(style, (512, 512, 3.72))
        camera = self._square_cameras[style]
        if frame is None:
            endpoint, t = self._plate_endpoint_primary, self.assay_time
        else:
            endpoint, t = np.asarray(frame, dtype=np.float64), FINISHED
            if camera.protocol.plate == "clear" and endpoint.max() > 50.0:
                endpoint = endpoint / 10000.0
        state = self._well_state(camera, camera.course, endpoint, t)
        return camera.photograph(state, noise_seed=noise_seed)

    def _snap_photo(self, exposure: float, intensity: float) -> np.ndarray:
        if self._camera is None:
            self._camera = self._make_camera(self._style)
        state = self._well_state(self._camera, self._course, self._plate_endpoint_primary,
                                 self.assay_time)
        return self._camera.photograph(state, exposure=max(0.0, exposure / 50.0 * intensity))

    def snap_frame(self, mask=None, exposure=50.0, intensity=1.0, **kwargs):
        """Return an 8x12 uint16 plate reading, or the photograph (768x1024x3 uint8).

        mode 0: primary wavelength
        mode 1: reference wavelength
        mode 2: photo

        Honors ``exposure`` (nominal 50.0 ms) and ``intensity`` (nominal 1.0):
          - ``intensity <= 0`` or ``exposure <= 0`` returns a dark reading
            (electronic dark current + read noise floor only).
          - Positive exposure / intensity scales the integrated detector signal
            through soft-knee saturation and heteroscedastic shot + read noise.
        """
        self._update_mode()
        self._obey_assay_device()
        if self.mode == MODE_PHOTO:
            return self._snap_photo(float(exposure), float(intensity))

        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        rng = self._read_rng

        # Dark frame when shutter closed / lamp off / zero integration
        if scale <= 0.0:
            dark = rng.normal(6.0, 2.5, (N_ROWS, N_COLS))
            return np.clip(dark, 0.0, 65535.0).astype(np.uint16)

        base = self._plate_linear_reference if self.mode == MODE_REFERENCE else self._plate_linear_primary
        scaled = base * scale
        saturated = self._apply_detector_saturation(scaled, rng=rng)

        # Live per-read heteroscedastic shot noise + electronic read noise.
        # At lower exposure/intensity, relative shot/read noise naturally rises.
        if not self._is_absorbance:
            shot_sigma = np.sqrt(np.maximum(saturated, 0.0)) * 0.5
            read_sigma = 8.0
            measured = saturated + rng.normal(0.0, shot_sigma) + rng.normal(0.0, read_sigma, (N_ROWS, N_COLS))
        else:
            # Photometric repeatability (~0.0012 OD shot + 0.0005 OD dark floor)
            shot_sigma = 0.0012 * np.sqrt(np.maximum(saturated, 0.0) / 0.5)
            read_sigma = 0.0005
            measured = saturated + rng.normal(0.0, shot_sigma) + rng.normal(0.0, read_sigma, (N_ROWS, N_COLS))

        return self._encode_plate(measured)

    def get_ground_truth(self):
        """Return ground truth for grading.

        ``plate_values`` is what a noise-free reading gives now; while an assay is still running,
        ``endpoint_values`` is what it will reach.
        """
        endpoint = self._apply_detector_saturation(self._plate_endpoint_primary)
        self._plate = self._apply_detector_saturation(self._plate_linear_primary)
        pos_vals = [self._plate[r, c] for c in self._pos_cols for r in range(N_ROWS)]
        neg_vals = [self._plate[r, c] for c in self._neg_cols for r in range(N_ROWS)]

        if self._is_absorbance:
            encoding = "OD_x_10000"
        elif self._is_luminescence:
            encoding = "raw_RLU"
        else:
            encoding = "raw_RFU"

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
            "endpoint_values": endpoint.round(4).tolist(),
            "assay_running": bool(self._kinetic and self._kinetic_progress < 0.995),
            "reaction_progress": round(self._kinetic_progress, 4),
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
            "outlier_causes": {
                f"{ROW_LABELS[r]}{c + 1}": why for (r, c), why in self._outlier_cause.items()
            },
            "layout": {
                "pos_ctrl_cols": self._pos_cols,
                "neg_ctrl_cols": self._neg_cols,
                "drug_cols": self._drug_cols,
            },
        }
