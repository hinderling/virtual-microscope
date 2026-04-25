"""
FlowCytometrySim — Flow cytometry simulation backend.

Simulates cells flowing through a laser beam in a flow cytometer.
Each cell produces scatter (FSC, SSC) and fluorescence signals.
The agent collects events by snapping stream images, detects cells,
measures their properties, and builds its own scatter plots.

All three channels show the same cells in the same positions for each
snap — the agent measures cell size (FSC), contrast (SSC), and
fluorescence (FL1, FL2) from the images, then accumulates events.

Channels:
  - mode 0 (brightfield): Stream view — cells sized by FSC, darkened by SSC
  - mode 1 (nucleus):     FL1-FITC stream — cells bright by CD3-FITC signal
  - mode 2 (membrane):    FL2-PE stream — cells bright by CD14-PE signal

Stage position has no effect (no spatial scanning).
Objective changes collection rate: 10x=100, 20x=200, 40x=500 events/snap.

Cell populations (blood sample):
  - Lymphocytes:  low FSC, low SSC,  CD3+ (some), CD14-
  - Monocytes:    med FSC, med SSC,  CD3-,         CD14+
  - Granulocytes: high FSC, high SSC, CD3-,        CD14-
  - Debris:       very low FSC/SSC

Usage via SimulationBridge:
    sim = FlowCytometrySim(seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2


# Population definitions.
#
# Distributions are intentionally NOT pure Gaussian. Real flow cytometry
# scatter and fluorescence are log-normal with right-skewed tails (cell-size
# variation, autofluorescence smear). Each population entry below is used as
# an approximate central tendency, but `_generate_sample()` adds:
#   - log-normal spread on FSC/SSC (skew toward larger sizes)
#   - log-normal autofluorescence floor (long right tail toward dim-positive)
#   - log-normal positive fluorescence (broader bright-end distribution)
#   - doublets (~3% of singlets) with ~2x FSC-A but ~1x FSC-H
#   - debris smear from origin instead of a compact oval
#   - FL1->FL2 spillover (~3%) and FL2->FL1 spillover (~12%, classic FITC/PE)
# Per-population (mean, std) for FSC/SSC are linear-space; _lognormal()
# converts to skewed log-normal and the resulting CV ≈ std/mean for
# small CV, slightly larger for large CV (the lognormal tail amplifies).
#
# Literature CV ordering (Picot 2012, ICCS QC modules, Bio-Rad gating
# guides): lymphocytes are the TIGHTEST scatter cluster (intra-subset
# CV ~0.10–0.15), monocytes wider (~0.15–0.20), granulocytes the
# WIDEST (~0.20–0.30) because the gate spans neutro+eosino+baso
# sub-types with different sizes and granularity. Pre-v4 the std
# values inverted this ordering — lymph std was set to 40 which after
# the lognormal tail amplification gave CV~0.33 (twice the literature
# value), while gran std was 60→CV~0.20 (artificially tight).
#
# Each population also carries an intra-population FSC↔SSC correlation
# coefficient `fsc_ssc_r`: bigger cells in the same subset tend to
# have slightly more granularity (positive r ~0.3–0.5). This adds the
# tilted/elongated cluster shape real flow plots show; without it
# every cluster is a perfect round Gaussian in log-log space.
DEFAULT_POPULATIONS = [
    {
        "name": "lymphocyte",
        "fraction": 0.35,
        # Lymphocytes are the tightest scatter population (CV ~0.10).
        "fsc": (200, 22),
        "ssc": (120, 18),
        "fsc_ssc_r": 0.35,
        "fl1": (400, 80),   # CD3-FITC (T cells: ~70% of lymphocytes)
        "fl2": (50, 20),    # CD14-PE (negative)
        "fl1_positive_frac": 0.70,
        "fl2_positive_frac": 0.0,
        # CD3+ lymphocytes split into CD4+ helper and CD8+ cytotoxic
        # (encoded in fl2 channel for the CD3+ subset: CD4 dim, CD8 brighter)
        "cd4_cd8_split": True,
    },
    {
        "name": "monocyte",
        "fraction": 0.10,
        # Monocytes intermediate scatter CV (~0.15–0.18).
        "fsc": (350, 55),
        "ssc": (250, 45),
        "fsc_ssc_r": 0.45,
        "fl1": (50, 20),    # CD3 negative
        "fl2": (500, 100),  # CD14-PE positive
        "fl1_positive_frac": 0.0,
        "fl2_positive_frac": 0.95,
    },
    {
        "name": "granulocyte",
        "fraction": 0.45,
        # Granulocytes the widest scatter (CV ~0.22–0.28) because the
        # gate spans neutrophil/eosinophil/basophil sub-types of
        # different size and granularity. We also carve out a 5%
        # eosinophil sub-population at slightly larger FSC and
        # markedly higher SSC + FL1 autofluorescence (eosinophils are
        # famous for autofluorescing in the FITC channel due to
        # crystalline granule contents — the source of "FITC-positive"
        # false events on uncompensated panels).
        "fsc": (400, 100),
        "ssc": (500, 130),
        "fsc_ssc_r": 0.55,
        "fl1": (40, 15),    # CD3 negative
        "fl2": (40, 15),    # CD14 negative
        "fl1_positive_frac": 0.0,
        "fl2_positive_frac": 0.0,
        "eosinophil_fraction": 0.05,
        "eosinophil_fsc": (450, 60),
        "eosinophil_ssc": (700, 90),
        "eosinophil_fl1_autofluo": (180, 60),  # FITC autofluorescence
    },
    {
        "name": "debris",
        "fraction": 0.10,
        "fsc": (50, 30),
        "ssc": (40, 25),
        "fl1": (20, 10),
        "fl2": (20, 10),
        "fl1_positive_frac": 0.0,
        "fl2_positive_frac": 0.0,
        "is_debris": True,  # rendered as power-law smear, not an oval
    },
]


def _lognormal(rng, mean, std, n):
    """Sample n events from a log-normal with given linear-space mean/std.

    Real FSC/SSC/fluorescence distributions are right-skewed; pure normals
    produce too-tidy elliptical clusters. This converts (mean, std) into
    log-space parameters so the marginal mean and std approximately match
    while the distribution gains a realistic upper tail.
    """
    mean = max(mean, 1e-3)
    std = max(std, 1e-3)
    var = std * std
    sigma2 = np.log1p(var / (mean * mean))
    sigma = np.sqrt(sigma2)
    mu = np.log(mean) - 0.5 * sigma2
    return rng.lognormal(mu, sigma, n)


class FlowCytometrySim:
    """Flow cytometry simulation.

    Parameters
    ----------
    n_total : int
        Total number of cells in the sample tube.
    populations : list of dict, optional
        Population definitions. Defaults to a standard blood sample.
    events_per_snap : int
        Base events collected per snap (at 10x).
    seed : int
        Random seed.
    """

    def __init__(
        self,
        n_total: int = 10000,
        populations: list = None,
        events_per_snap: int = 100,
        seed: int = 42,
        viewport_width: int = 512,
        viewport_height: int = 512,
    ):
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self.n_total = n_total
        self.events_per_snap = events_per_snap
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height

        # SimulationBridge interface
        self.mode = 0
        self.camera_offset = [0, 0]
        self.state_devices = {}
        self.current_objectiv = 10
        self._objectif_dict = {"10x": 10, "20x": 20, "40x": 40}

        # Generate the full cell sample
        self._populations = populations or DEFAULT_POPULATIONS
        self._generate_sample()

        # Collected events (accumulate over snaps)
        self._collected_fsc = []
        self._collected_fsc_h = []  # pulse height for doublet discrimination
        self._collected_ssc = []
        self._collected_fl1 = []
        self._collected_fl2 = []
        self._collected_pop = []  # population index per event
        self._n_collected = 0
        self._snap_count = 0

        # Current batch: positions + indices for co-registered channels
        self._batch_start = 0
        self._batch_end = 0
        self._batch_positions = []  # list of (x, y) per cell in batch

    def _generate_sample(self):
        """Generate the full cell sample with all scatter/fluorescence values.

        Realism passes layered on top of the original Gaussian model:
          1. Log-normal FSC/SSC/fluorescence (right-skewed tails).
          2. Per-cell autofluorescence smear, log-normal with long upper tail.
          3. CD3+ lymphocytes split into CD4-bright and CD8-dim subsets on FL2.
          4. Doublets (~3% of singlet pool) appended as 2x-FSC-A but ~1x-FSC-H
             events so a FSC-A/FSC-H plot can resolve them.
          5. Debris rendered as a power-law smear from the origin instead of
             a compact oval.
          6. FITC<->PE spillover (~12% PE->FITC, ~3% FITC->PE), the classic
             uncompensated-flow-data diagonal.
        """
        rng = self._rng
        all_fsc, all_ssc, all_fl1, all_fl2, all_pop = [], [], [], [], []

        for pop_idx, pop in enumerate(self._populations):
            n = int(self.n_total * pop["fraction"])
            if n == 0:
                continue
            fsc_mean, fsc_std = pop["fsc"]
            ssc_mean, ssc_std = pop["ssc"]
            fl1_mean, fl1_std = pop["fl1"]
            fl2_mean, fl2_std = pop["fl2"]
            # Reset per-iteration so the previous pop's eosinophil mask
            # doesn't leak into the next pop's FL1 indexing.
            eos_mask_local = np.zeros(n, dtype=bool)

            if pop.get("is_debris"):
                # Debris: power-law smear from origin along both axes,
                # with a fat low-FSC tail and a few high-SSC fragments.
                # Pareto gives the heavy tail; clip into the low-scatter region.
                fsc = rng.pareto(2.0, n) * 30 + rng.uniform(0, 20, n)
                ssc = rng.pareto(2.0, n) * 25 + rng.uniform(0, 20, n)
                # A small fraction picks up high SSC (membrane fragments)
                bright_frag = rng.random(n) < 0.05
                ssc[bright_frag] *= rng.uniform(2.0, 4.0, bright_frag.sum())
            else:
                # Cells: correlated log-normal scatter. Generate FSC and an
                # independent SSC ratio, then mix per the population's
                # `fsc_ssc_r` so larger cells in the same subset have
                # slightly higher SSC. Real flow plots show this as a
                # tilted/elongated cluster rather than a perfectly round
                # one (Picot 2012 Cytometry A; FlowJo gating tutorials).
                fsc = _lognormal(rng, fsc_mean, fsc_std, n)
                ssc_ind = _lognormal(rng, ssc_mean, ssc_std, n)
                r = float(pop.get("fsc_ssc_r", 0.0))
                if r > 0 and n > 5:
                    # Cholesky-style log-log mixing so that
                    # corr(log fsc, log ssc) ≈ r while the marginal
                    # mean and std of SSC are preserved. Construct
                    # log_ssc = mu_ssc + r·(sigma_ssc/sigma_fsc)·(log_fsc-mu_fsc)
                    #         + sqrt(1-r²)·(log_ssc_ind - mu_ssc_ind)
                    # This is the standard correlated-Gaussian mixer
                    # applied in log-space; the geometric-mean of SSC
                    # is unchanged and the cluster gains a tilt.
                    log_fsc = np.log(np.maximum(fsc, 1e-3))
                    log_ssc_ind = np.log(np.maximum(ssc_ind, 1e-3))
                    mu_fsc = log_fsc.mean()
                    mu_ssc = log_ssc_ind.mean()
                    sigma_fsc = log_fsc.std() or 1.0
                    sigma_ssc = log_ssc_ind.std() or 1.0
                    log_ssc = (
                        mu_ssc
                        + r * (sigma_ssc / sigma_fsc) * (log_fsc - mu_fsc)
                        + np.sqrt(max(1.0 - r * r, 0.0))
                          * (log_ssc_ind - mu_ssc)
                    )
                    ssc = np.exp(log_ssc)
                else:
                    ssc = ssc_ind

                # Granulocyte sub-population: eosinophils carved out of
                # the granulocyte pool. Higher SSC (more granules) and
                # markedly elevated FL1 autofluorescence — eosinophils
                # are notorious for FITC false-positives in clinical
                # panels (Mayeno 1992; Bio-Rad eosinophil tech-note).
                eos_frac = pop.get("eosinophil_fraction", 0.0)
                if eos_frac > 0 and n > 0:
                    n_eos = int(eos_frac * n)
                    if n_eos > 0:
                        eos_idx = rng.choice(n, n_eos, replace=False)
                        e_fsc_m, e_fsc_s = pop["eosinophil_fsc"]
                        e_ssc_m, e_ssc_s = pop["eosinophil_ssc"]
                        fsc[eos_idx] = _lognormal(rng, e_fsc_m, e_fsc_s, n_eos)
                        ssc[eos_idx] = _lognormal(rng, e_ssc_m, e_ssc_s, n_eos)
                        # Stash for later FL1 autofluo override after
                        # the standard fl1 generation block runs.
                        eos_mask_local = np.zeros(n, dtype=bool)
                        eos_mask_local[eos_idx] = True
                    else:
                        eos_mask_local = np.zeros(n, dtype=bool)
                else:
                    eos_mask_local = np.zeros(n, dtype=bool)

            # Autofluorescence baseline: log-normal with mean ~30, std ~12
            # produces the long dim-positive tail that smears into the
            # threshold zone (the source of "ambiguous gate" events in real data).
            # Dim-intermediate fraction: ~10% of "positive" cells are
            # dim/intermediate expressors that sit between the neg and bright
            # peaks (low antigen density, partial activation, weak labeling).
            # This is the population that requires FMO controls to gate
            # correctly in real flow data.
            dim_frac = 0.10
            fl1 = _lognormal(rng, 30, 12, n)
            fl1_pos = rng.random(n) < pop["fl1_positive_frac"]
            if fl1_pos.any():
                pos_n = int(fl1_pos.sum())
                pos_idx = np.flatnonzero(fl1_pos)
                is_dim = rng.random(pos_n) < dim_frac
                dim_idx = pos_idx[is_dim]
                bright_idx = pos_idx[~is_dim]
                if len(bright_idx) > 0:
                    fl1[bright_idx] = _lognormal(
                        rng, fl1_mean, fl1_std, len(bright_idx)
                    )
                if len(dim_idx) > 0:
                    # Dim positives sit at ~25% of bright-mean, with the
                    # broader CV of low-count fluorescence (~50%).
                    dim_mean = max(fl1_mean * 0.25, 60.0)
                    fl1[dim_idx] = _lognormal(
                        rng, dim_mean, dim_mean * 0.5, len(dim_idx)
                    )

            fl2 = _lognormal(rng, 30, 12, n)
            fl2_pos = rng.random(n) < pop["fl2_positive_frac"]
            if fl2_pos.any():
                pos_n = int(fl2_pos.sum())
                pos_idx = np.flatnonzero(fl2_pos)
                is_dim = rng.random(pos_n) < dim_frac
                dim_idx = pos_idx[is_dim]
                bright_idx = pos_idx[~is_dim]
                if len(bright_idx) > 0:
                    fl2[bright_idx] = _lognormal(
                        rng, fl2_mean, fl2_std, len(bright_idx)
                    )
                if len(dim_idx) > 0:
                    dim_mean = max(fl2_mean * 0.25, 60.0)
                    fl2[dim_idx] = _lognormal(
                        rng, dim_mean, dim_mean * 0.5, len(dim_idx)
                    )

            # Eosinophil FL1 autofluorescence override: replace whatever
            # the autofluorescence draw produced for the eosinophil
            # sub-population with a much brighter dim-positive draw.
            # This produces a small "FITC-positive granulocyte" cluster
            # in CD3-/CD14- gates — a classic uncompensated artifact
            # any flow agent should learn to recognise.
            if eos_mask_local.any():
                e_m, e_s = pop.get("eosinophil_fl1_autofluo", (180.0, 60.0))
                fl1[eos_mask_local] = _lognormal(rng, e_m, e_s, int(eos_mask_local.sum()))

            # CD4/CD8 substructure within CD3+ lymphocytes.
            # Real T-cell panels show ~60% CD4+ helper (dim PE-equivalent) and
            # ~40% CD8+ cytotoxic (brighter PE-equivalent). We encode CD4/CD8
            # in fl2 only for the CD3+ subset (so CD3-/CD14+ monocytes still
            # dominate the upper-FL2 region as before).
            if pop.get("cd4_cd8_split") and fl1_pos.any():
                cd3_pos_idx = np.flatnonzero(fl1_pos)
                # 60% CD4+: low FL2 (~80, dim, near autofluorescence)
                # 40% CD8+: medium FL2 (~250, distinct from monocyte ~500)
                is_cd4 = rng.random(len(cd3_pos_idx)) < 0.60
                cd4_idx = cd3_pos_idx[is_cd4]
                cd8_idx = cd3_pos_idx[~is_cd4]
                if len(cd4_idx) > 0:
                    fl2[cd4_idx] = _lognormal(rng, 80, 25, len(cd4_idx))
                if len(cd8_idx) > 0:
                    fl2[cd8_idx] = _lognormal(rng, 250, 60, len(cd8_idx))

            all_fsc.append(fsc)
            all_ssc.append(ssc)
            all_fl1.append(fl1)
            all_fl2.append(fl2)
            all_pop.append(np.full(n, pop_idx, dtype=int))

        sample_fsc = np.concatenate(all_fsc)
        sample_ssc = np.concatenate(all_ssc)
        sample_fl1 = np.concatenate(all_fl1)
        sample_fl2 = np.concatenate(all_fl2)
        sample_pop = np.concatenate(all_pop)

        # ── Spillover + Spillover Spread Error (SSE) ──
        # Real FITC/PE pairs leak ~10-15% PE signal into the FITC detector
        # if uncompensated, producing the diagonal smear visible in raw data.
        # Beyond the linear translation, photon-counting on the spilled signal
        # adds noise: a CD14+ monocyte at FL2=500 spilling 12% into FL1 adds
        # 60 mean counts AND ~sqrt(60)*k extra sigma. This is the "trumpet
        # effect" / spillover spread error — the diagnostic widening of the
        # negative population that grows with the spilling channel's signal.
        # Refs: Nguyen 2013 (Cytometry A) on spillover spreading; Nature Sci
        # Rep 2021 gain-independent index of spillover spread.
        spill_21 = 0.12  # PE -> FITC fraction
        spill_12 = 0.03  # FITC -> PE fraction
        sse_k_21 = 1.4   # photon-shot-noise scale for PE leak into FITC
        sse_k_12 = 0.7   # tighter for FITC into PE
        # Use ORIGINAL (pre-spill) FL columns so spread is uncoupled.
        fl1_orig = sample_fl1.copy()
        fl2_orig = sample_fl2.copy()
        sse_noise_in_fl1 = rng.normal(
            0.0, sse_k_21 * np.sqrt(np.maximum(fl2_orig, 1.0))
        )
        sse_noise_in_fl2 = rng.normal(
            0.0, sse_k_12 * np.sqrt(np.maximum(fl1_orig, 1.0))
        )
        sample_fl1 = fl1_orig + spill_21 * fl2_orig + sse_noise_in_fl1
        sample_fl2 = fl2_orig + spill_12 * fl1_orig + sse_noise_in_fl2
        # Floor at a small positive — biexponential displays handle <0 but our
        # downstream renderers don't, and physical PMT counts are non-negative.
        sample_fl1 = np.maximum(sample_fl1, 1.0)
        sample_fl2 = np.maximum(sample_fl2, 1.0)

        # ── FSC-H column (pulse height) ──
        # For singlets, FSC-H ~ FSC-A * k where k is the pulse-shape constant
        # (we use 1.0 with a small electronic-noise jitter). Doublets break
        # this proportionality — they have ~2x FSC-A but only ~1.1x FSC-H
        # because the two pulses overlap at the laser intercept.
        n_singlets = len(sample_fsc)
        sample_fsc_h = sample_fsc * rng.normal(1.0, 0.03, n_singlets)
        sample_fsc_h = np.clip(sample_fsc_h, 1.0, None)

        # ── Doublets ──
        # Pick ~6% of non-debris singlets, pair them randomly, and create a
        # composite event: FSC-A ~ sum of pair, FSC-H ~ max of pair (laser
        # intercept doesn't double), SSC ~ sum, fluorescence ~ sum.
        # Doublet FSC-H heterogeneity: perfectly stacked pairs have ~1.0x
        # height, axially-separated pairs (more common) have 1.3-1.8x. Use a
        # broad lognormal centred at 1.30x to match real flow doublet clouds
        # rather than a tight 1.10x ± 0.05 line.
        # 6% is the upper end of "good" sample doublet rate (Bio-Rad
        # doublet-discrimination guide notes <10% Poisson coincidence is
        # the operating target; PBMC samples typically run 3–7%). At 3% the
        # off-diagonal cloud was too sparse to read as a clear doublet
        # population in FSC-A vs FSC-H.
        non_debris = np.flatnonzero(sample_pop != 3)  # debris is index 3
        n_doublets = int(0.06 * len(non_debris))
        if n_doublets > 1:
            pair_a = rng.choice(non_debris, n_doublets, replace=False)
            pair_b = rng.choice(non_debris, n_doublets, replace=True)
            d_fsc = sample_fsc[pair_a] + sample_fsc[pair_b]
            # Broader spread on the doublet FSC-H multiplier so the
            # doublet cloud reads as a smear from 1.0x→1.8x of the
            # singlet height, not a sparse halo at a fixed offset.
            d_fsc_h = np.maximum(sample_fsc_h[pair_a], sample_fsc_h[pair_b]) \
                      * _lognormal(rng, 1.30, 0.30, n_doublets)
            d_ssc = sample_ssc[pair_a] + sample_ssc[pair_b]
            d_fl1 = sample_fl1[pair_a] + sample_fl1[pair_b]
            d_fl2 = sample_fl2[pair_a] + sample_fl2[pair_b]
            # Doublet population: tag as parent's population (mostly the
            # dominant one in each pair); use pair_a's pop as identifier.
            d_pop = sample_pop[pair_a]

            sample_fsc = np.concatenate([sample_fsc, d_fsc])
            sample_fsc_h = np.concatenate([sample_fsc_h, d_fsc_h])
            sample_ssc = np.concatenate([sample_ssc, d_ssc])
            sample_fl1 = np.concatenate([sample_fl1, d_fl1])
            sample_fl2 = np.concatenate([sample_fl2, d_fl2])
            sample_pop = np.concatenate([sample_pop, d_pop])
            self._n_doublets = n_doublets
        else:
            self._n_doublets = 0

        # ── Electronic noise floor ──
        # Real flow data has a low-FSC/low-SSC noise cloud just above the
        # acquisition threshold: stray light, fluidic micro-particles, dark
        # current. These trigger as events but cluster near the origin with
        # near-zero fluorescence and a roughly uniform spread. Add ~2% of the
        # sample as noise events tagged with the debris population index.
        # Refs: Bio-Rad Accuri threshold guide; Giesecke 2017 instrument
        # noise floor characterization.
        n_noise = int(0.02 * len(sample_fsc))
        if n_noise > 0:
            noise_fsc = rng.uniform(2, 35, n_noise)
            noise_fsc_h = noise_fsc * rng.normal(1.0, 0.15, n_noise)
            noise_fsc_h = np.clip(noise_fsc_h, 1.0, None)
            noise_ssc = rng.uniform(2, 30, n_noise)
            # Per-channel detector dark current — small lognormal floor
            noise_fl1 = _lognormal(rng, 8, 4, n_noise)
            noise_fl2 = _lognormal(rng, 8, 4, n_noise)
            noise_pop = np.full(n_noise, 3, dtype=int)  # debris index
            sample_fsc = np.concatenate([sample_fsc, noise_fsc])
            sample_fsc_h = np.concatenate([sample_fsc_h, noise_fsc_h])
            sample_ssc = np.concatenate([sample_ssc, noise_ssc])
            sample_fl1 = np.concatenate([sample_fl1, noise_fl1])
            sample_fl2 = np.concatenate([sample_fl2, noise_fl2])
            sample_pop = np.concatenate([sample_pop, noise_pop])
            self._n_noise_events = n_noise
        else:
            self._n_noise_events = 0

        self._sample_fsc = sample_fsc
        self._sample_fsc_h = sample_fsc_h
        self._sample_ssc = sample_ssc
        self._sample_fl1 = sample_fl1
        self._sample_fl2 = sample_fl2
        self._sample_pop = sample_pop

        # Shuffle
        perm = rng.permutation(len(self._sample_fsc))
        self._sample_fsc = self._sample_fsc[perm]
        self._sample_fsc_h = self._sample_fsc_h[perm]
        self._sample_ssc = self._sample_ssc[perm]
        self._sample_fl1 = self._sample_fl1[perm]
        self._sample_fl2 = self._sample_fl2[perm]
        self._sample_pop = self._sample_pop[perm]

    # ── SimulationBridge interface ──

    def _update_mode(self):
        """Update rendering mode from state_devices.

        Supports both:
          - New Detector device: FSC-SSC / FL1-FITC / FL2-PE
          - Legacy LED/Filter Wheel: CYAN / ORANGE / RED
        """
        # New-style: Detector device
        det = self.state_devices.get("Detector", {})
        det_label = det.get("label", det.get("Label", ""))
        if det_label:
            if "FL2" in det_label or "PE" in det_label:
                self.mode = 2
            elif "FL1" in det_label or "FITC" in det_label:
                self.mode = 1
            else:
                self.mode = 0
            return

        # Legacy: LED + Filter Wheel
        led = self.state_devices.get("LED", {})
        led_label = led.get("label", led.get("Label", ""))
        fw = self.state_devices.get("Filter Wheel", {})
        fw_label = fw.get("label", fw.get("Label", ""))
        combined = led_label + " " + fw_label

        if "ORANGE" in combined or "mScarlet3" in combined:
            self.mode = 1
        elif "RED" in combined or "miRFP670" in combined:
            self.mode = 2
        else:
            self.mode = 0

    def _update_objectif(self):
        """Update objective from state_devices."""
        if "Objective" not in self.state_devices:
            return
        obj = self.state_devices["Objective"]
        lbl = obj.get("label", obj.get("Label", ""))
        if lbl in self._objectif_dict:
            self.current_objectiv = self._objectif_dict[lbl]

    def set_focal_plane(self, z):
        """No Z for flow cytometry."""
        pass

    def snap_frame(self, mask=None, exposure=50, intensity=100, **kwargs):
        """Collect events and return stream visualization.

        Each snap collects a batch of events from the sample tube.
        All three modes show the same cells at the same positions,
        allowing the agent to co-register measurements across channels.

        Returns a 512x512 image:
          - mode 0: brightfield stream (size=FSC, darkness=SSC)
          - mode 1: FL1-FITC fluorescence stream (CD3 marker)
          - mode 2: FL2-PE fluorescence stream (CD14 marker)
        """
        self._update_mode()
        self._update_objectif()

        # Determine events per snap based on objective
        obj_multiplier = {10: 1, 20: 2, 40: 5}
        n_events = self.events_per_snap * obj_multiplier.get(self.current_objectiv, 1)

        # Collect new events from the sample
        start = self._n_collected
        end = min(start + n_events, len(self._sample_fsc))
        if end > start:
            self._collected_fsc.extend(self._sample_fsc[start:end])
            self._collected_fsc_h.extend(self._sample_fsc_h[start:end])
            self._collected_ssc.extend(self._sample_ssc[start:end])
            self._collected_fl1.extend(self._sample_fl1[start:end])
            self._collected_fl2.extend(self._sample_fl2[start:end])
            self._collected_pop.extend(self._sample_pop[start:end])
            self._n_collected = end

        # Generate deterministic cell positions for this batch
        self._batch_start = start
        self._batch_end = end
        self._batch_positions = self._generate_batch_positions(start, end)

        self._snap_count += 1

        if self.mode == 0:
            return self._render_stream_bf()
        elif self.mode == 1:
            return self._render_stream_fl1()
        elif self.mode == 2:
            return self._render_stream_fl2()
        return self._render_stream_bf()

    def _generate_batch_positions(self, start, end):
        """Generate deterministic cell positions for the current batch.

        Positions are seeded from event indices so the same cells
        appear at the same positions regardless of which channel
        is being rendered.
        """
        w, h = self.viewport_width, self.viewport_height
        ch_y0 = h // 4
        ch_y1 = 3 * h // 4
        y_center = (ch_y0 + ch_y1) / 2
        ch_h = ch_y1 - ch_y0

        positions = []
        for idx in range(start, end):
            # Deterministic RNG per cell (seeded from event index)
            cell_rng = np.random.default_rng(self._seed + 5000 + idx)
            x = cell_rng.uniform(20, w - 20)
            y = y_center + cell_rng.normal(0, ch_h * 0.15)
            y = np.clip(y, ch_y0 + 10, ch_y1 - 10)
            positions.append((float(x), float(y)))

        return positions

    def _draw_channel_background(self, img):
        """Draw the flow channel walls and laminar flow gradient."""
        w, h = self.viewport_width, self.viewport_height
        ch_y0 = h // 4
        ch_y1 = 3 * h // 4
        ch_h = ch_y1 - ch_y0

        for y in range(ch_y0, ch_y1):
            dist = abs(y - (ch_y0 + ch_h // 2)) / (ch_h // 2)
            shade = int(180 - 40 * (1 - dist ** 2))
            img[y, :] = shade

        cv2.line(img, (0, ch_y0), (w, ch_y0), 100, 2)
        cv2.line(img, (0, ch_y1), (w, ch_y1), 100, 2)

        # Laser line
        laser_x = w // 2
        cv2.line(img, (laser_x, ch_y0 + 5), (laser_x, ch_y1 - 5), 240, 1)

    def _render_stream_bf(self):
        """Render brightfield stream: cells sized by FSC, darkened by SSC."""
        w, h = self.viewport_width, self.viewport_height
        img = np.full((h, w), 200, dtype=np.uint8)

        self._draw_channel_background(img)
        img_f = img.astype(np.float32)

        for i, (x, y) in enumerate(self._batch_positions):
            idx = self._batch_start + i
            if idx >= len(self._sample_fsc):
                break

            fsc = self._sample_fsc[idx]
            ssc = self._sample_ssc[idx]

            # Size proportional to FSC (forward scatter = cell size)
            r = max(2, int(fsc / 60))
            # Darkness proportional to SSC (side scatter = granularity)
            gray = max(30, min(160, int(170 - ssc / 4)))

            # Phase-contrast halo
            cv2.circle(img_f, (int(x), int(y)), r + 2, 250, 2, cv2.LINE_AA)
            # Cell body
            cv2.circle(img_f, (int(x), int(y)), r, float(gray), -1, cv2.LINE_AA)

        img = np.clip(img_f, 0, 255).astype(np.uint8)
        return img

    def _render_stream_fl1(self):
        """Render FL1-FITC fluorescence stream.

        Dark background. Cells glow proportional to FL1 signal.
        FL1+ cells (CD3-FITC, T lymphocytes) are bright.
        FL1- cells are dim.
        """
        w, h = self.viewport_width, self.viewport_height
        img = np.zeros((h, w), dtype=np.float32)

        # Faint channel walls for orientation
        ch_y0, ch_y1 = h // 4, 3 * h // 4
        cv2.line(img, (0, ch_y0), (w, ch_y0), 30, 1)
        cv2.line(img, (0, ch_y1), (w, ch_y1), 30, 1)

        # Autofluorescence background in channel
        noise_rng = np.random.default_rng(self._seed + 3000 + self._snap_count)
        noise = noise_rng.normal(3, 1.5, (h, w)).astype(np.float32)
        mask = np.zeros((h, w), dtype=bool)
        mask[ch_y0:ch_y1, :] = True
        img[mask] = np.clip(noise[mask], 0, 10)

        for i, (x, y) in enumerate(self._batch_positions):
            idx = self._batch_start + i
            if idx >= len(self._sample_fl1):
                break

            fsc = self._sample_fsc[idx]
            fl1 = self._sample_fl1[idx]

            r = max(2, int(fsc / 60))
            # FL1 brightness: scale 0-700 → 0-255
            brightness = min(255, fl1 * 255 / 500)

            cv2.circle(img, (int(x), int(y)), r, float(brightness), -1, cv2.LINE_AA)
            # Slight halo for bright cells
            if brightness > 100:
                cv2.circle(img, (int(x), int(y)), r + 1,
                           float(brightness * 0.3), 1, cv2.LINE_AA)

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_stream_fl2(self):
        """Render FL2-PE fluorescence stream.

        Dark background. Cells glow proportional to FL2 signal.
        FL2+ cells (CD14-PE, monocytes) are bright.
        FL2- cells are dim.
        """
        w, h = self.viewport_width, self.viewport_height
        img = np.zeros((h, w), dtype=np.float32)

        # Faint channel walls
        ch_y0, ch_y1 = h // 4, 3 * h // 4
        cv2.line(img, (0, ch_y0), (w, ch_y0), 30, 1)
        cv2.line(img, (0, ch_y1), (w, ch_y1), 30, 1)

        # Autofluorescence
        noise_rng = np.random.default_rng(self._seed + 4000 + self._snap_count)
        noise = noise_rng.normal(3, 1.5, (h, w)).astype(np.float32)
        mask = np.zeros((h, w), dtype=bool)
        mask[ch_y0:ch_y1, :] = True
        img[mask] = np.clip(noise[mask], 0, 10)

        for i, (x, y) in enumerate(self._batch_positions):
            idx = self._batch_start + i
            if idx >= len(self._sample_fl2):
                break

            fsc = self._sample_fsc[idx]
            fl2 = self._sample_fl2[idx]

            r = max(2, int(fsc / 60))
            # FL2 brightness: scale 0-700 → 0-255
            brightness = min(255, fl2 * 255 / 500)

            cv2.circle(img, (int(x), int(y)), r, float(brightness), -1, cv2.LINE_AA)
            if brightness > 100:
                cv2.circle(img, (int(x), int(y)), r + 1,
                           float(brightness * 0.3), 1, cv2.LINE_AA)

        return np.clip(img, 0, 255).astype(np.uint8)

    def reset_collection(self):
        """Reset collected events (start fresh acquisition)."""
        self._collected_fsc = []
        self._collected_fsc_h = []
        self._collected_ssc = []
        self._collected_fl1 = []
        self._collected_fl2 = []
        self._collected_pop = []
        self._n_collected = 0
        self._snap_count = 0
        self._batch_start = 0
        self._batch_end = 0
        self._batch_positions = []
        # Re-shuffle sample for fresh order
        rng = np.random.default_rng(self._seed + 200)
        perm = rng.permutation(len(self._sample_fsc))
        self._sample_fsc = self._sample_fsc[perm]
        self._sample_fsc_h = self._sample_fsc_h[perm]
        self._sample_ssc = self._sample_ssc[perm]
        self._sample_fl1 = self._sample_fl1[perm]
        self._sample_fl2 = self._sample_fl2[perm]
        self._sample_pop = self._sample_pop[perm]

    # ── Ground truth ──

    def get_ground_truth(self):
        """Return ground truth for grading."""
        pop_counts = {}
        pop_fracs = {}
        for i, pop in enumerate(self._populations):
            name = pop["name"]
            count = int((self._sample_pop == i).sum())
            pop_counts[name] = count
            pop_fracs[name] = round(count / len(self._sample_pop), 3)

        # T-cell fraction: lymphocytes that are FL1+ (CD3+)
        lymph_mask = self._sample_pop == 0  # lymphocyte index
        n_lymph = lymph_mask.sum()
        # FL1+ threshold: above background (>100)
        fl1_pos = (self._sample_fl1 > 100) & lymph_mask
        t_cell_frac = float(fl1_pos.sum() / n_lymph) if n_lymph > 0 else 0.0

        return {
            "n_total": len(self._sample_fsc),
            "n_doublets": int(getattr(self, "_n_doublets", 0)),
            "n_noise_events": int(getattr(self, "_n_noise_events", 0)),
            "populations": pop_counts,
            "population_fractions": pop_fracs,
            "t_cell_fraction": round(t_cell_frac, 3),
            "n_populations": len([p for p in self._populations if p["fraction"] > 0.01]),
            "pop_fsc_means": {
                pop["name"]: round(float(self._sample_fsc[self._sample_pop == i].mean()), 1)
                for i, pop in enumerate(self._populations)
            },
            "pop_ssc_means": {
                pop["name"]: round(float(self._sample_ssc[self._sample_pop == i].mean()), 1)
                for i, pop in enumerate(self._populations)
            },
        }

    def get_collected_data(self):
        """Return currently collected event data (for advanced grading)."""
        return {
            "n_collected": self._n_collected,
            "n_snaps": self._snap_count,
            "fsc": list(self._collected_fsc),
            "fsc_h": list(self._collected_fsc_h),
            "ssc": list(self._collected_ssc),
            "fl1": list(self._collected_fl1),
            "fl2": list(self._collected_fl2),
            "pop": list(self._collected_pop),
        }
