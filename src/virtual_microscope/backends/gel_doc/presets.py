"""Ladders and ready-made experiments (what was loaded into which lane)."""

from __future__ import annotations

# Molecular weight ladders (kDa)
MW_LADDER_BROAD = [250, 150, 100, 75, 50, 37, 25, 20, 15, 10]
MW_LADDER_PRECISION = [260, 160, 110, 80, 60, 50, 40, 30, 20, 15, 10]

# DNA size ladders (bp)
DNA_LADDER_1KB = [10000, 8000, 6000, 5000, 4000, 3000, 2500, 2000, 1500, 1200, 1000, 750, 500, 250]
DNA_LADDER_100BP = [1000, 900, 800, 700, 600, 500, 400, 300, 200, 100]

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
        {"label": "IPTG 1h", "bands": {75: 0.3, 50: 0.5, 37: 0.45, 25: 0.6, 20: 0.4, 15: 0.3}},
        {"label": "IPTG 2h", "bands": {75: 0.28, 50: 0.45, 37: 0.75, 25: 0.55, 20: 0.38, 15: 0.28}},
        {"label": "IPTG 4h", "bands": {75: 0.25, 50: 0.4, 37: 1.05, 25: 0.5, 20: 0.35, 15: 0.25}},
        {"label": "Soluble", "bands": {75: 0.1, 50: 0.3, 37: 0.85, 25: 0.4, 20: 0.2, 15: 0.15}},
        {"label": "Pellet", "bands": {75: 0.15, 50: 0.1, 37: 0.45, 25: 0.1, 20: 0.15, 15: 0.1}},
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

# Default 10-lane DNA digest/PCR gel used when gel_type in ("dna", "agarose")
# and no explicit experiment is supplied (single left 1 kb Plus ladder + 9 samples).
DEFAULT_DNA_EXPERIMENT = {
    "name": "Restriction digest & PCR panel",
    "is_dna": True,
    "conditions": [
        {"label": "Ladder", "is_ladder": True},
        {"label": "PCR-1", "bands": {4100: 0.34, 920: 1.02}},
        {"label": "Digest-A", "bands": {8200: 0.22, 6600: 0.26, 4700: 1.18, 3300: 0.48}},
        {"label": "Digest-B", "bands": {2650: 1.24, 1900: 0.56}},
        {"label": "Digest-C", "bands": {6400: 0.40, 2150: 1.06, 650: 0.42}},
        {"label": "PCR-2", "bands": {4400: 0.36, 1520: 1.02, 1080: 0.20}},
        {"label": "Triple", "bands": {5300: 0.46, 3550: 0.86, 2550: 0.40, 840: 0.30}},
        {"label": "EcoRI", "bands": {3950: 0.96, 840: 0.34}},
        {"label": "Plasmid", "bands": {2500: 1.24, 1820: 0.26}},
        {"label": "PCR-3", "bands": {4600: 0.46, 1220: 0.98}},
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
    "dna_default": DEFAULT_DNA_EXPERIMENT,
    "pcr": PCR_EXPERIMENT,
    "cloning": CLONING_EXPERIMENT,
    "rt_pcr": RT_PCR_EXPERIMENT,
}


