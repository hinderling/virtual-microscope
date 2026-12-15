"""Fluorophore registry: emission wavelength + photophysics.

Resolves a Filter Wheel label string (e.g. ``"mScarlet3(569/592)"``) to
either:
  - the emission wavelength via ``wavelength_for_label()``
    (back-compat path, used by ``sim_base._apply_pipeline`` to thread
    ``wavelength_nm`` into chromatic aberration), or
  - a full ``Fluorophore`` record via ``fluorophore_for_label()``
    (peak_ex, peak_em, eps, qy, brightness, bleach_kx) for backends
    that opt into per-fluorophore brightness or bleach kinetics.

Maps to Weigert 2018 (CARE — training data must reflect realistic
SNR per fluorophore) and Durand 2018 (STED — multi-objective bleach
scoring needs per-fluorophore kx). Foundation: registry surface +
brightness composition (eps × qy). Spectral bleed-through is a
separate renderer pass (Jameson 2017 / Lambert 2019) — this module
just provides the lookup.

Canonical labels live on ``FilterWheelDevice.MODES`` in
``devices/state.py``; this module parses ``"name(EX/EM)"`` for any
label, with explicit aliases for the common short names (``DAPI``,
``GFP``, ``RFP``, ``Cy5``) that some legacy scenarios use directly.

The pipeline already short-circuits when ``wavelength_nm <= 0``
(``optical_pipeline.py:248``), so an unparseable label safely degrades
to the chromatic-off default.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Fluorophore:
    """Per-fluorophore photophysics record.

    Fields:
      name:      canonical short name (case-insensitive lookup key)
      peak_ex:   excitation peak (nm)
      peak_em:   emission peak (nm)
      eps:       extinction coefficient at peak_ex (M⁻¹cm⁻¹)
      qy:        fluorescence quantum yield (0..1)
      bleach_kx: photobleach rate constant (relative to EGFP=1.0)

    ``brightness`` (eps × qy / 1000) is a derived multiplier suitable
    for scaling a render's per-fluorophore signal. Real values come
    from FPbase / Lambert 2019 / Bindels 2017; the relative ordering
    matters more than the absolute units.
    """

    name: str
    peak_ex: float
    peak_em: float
    eps: float
    qy: float
    bleach_kx: float

    @property
    def brightness(self) -> float:
        """Composite brightness = ε × Φ / 1000 (rough relative scale)."""
        return self.eps * self.qy / 1000.0


# Per-fluorophore photophysics registry cross-referenced against FPbase
# (https://www.fpbase.org/, Lambert 2019) and primary dye literature;
# bleach_kx is normalized so EGFP = 1.0.
_REGISTRY: dict[str, Fluorophore] = {
    # Blue / UV dyes & FPs
    "Calcofluor-White": Fluorophore("Calcofluor-White", 350, 431, 30000, 0.50, 0.60),
    "DAPI":        Fluorophore("DAPI",        358, 461, 27000, 0.58, 0.30),
    "BFP":         Fluorophore("BFP",         383, 460, 31000, 0.45, 1.30),
    "Electra1":    Fluorophore("Electra1",    402, 454, 69750, 0.74, 1.10),
    # Cyan FPs
    "CFP":         Fluorophore("CFP",         434, 474, 32500, 0.40, 1.00),
    "SCFP2":       Fluorophore("SCFP2",       434, 474, 29000, 0.41, 0.90),
    # Green FPs & dyes
    "TagGFP2":     Fluorophore("TagGFP2",     483, 506, 56500, 0.60, 0.95),
    "GFP":         Fluorophore("GFP",         488, 507, 55900, 0.60, 1.00),
    "EGFP":        Fluorophore("EGFP",        488, 507, 55900, 0.60, 1.00),
    "MitoTracker": Fluorophore("MitoTracker", 490, 516, 70000, 0.70, 1.10),
    "BODIPY":      Fluorophore("BODIPY",      493, 503, 80000, 0.90, 0.60),
    "Calcein":     Fluorophore("Calcein",     495, 515, 75000, 0.92, 1.20),
    "FITC":        Fluorophore("FITC",        495, 519, 73000, 0.92, 1.50),
    "GCaMP6f":     Fluorophore("GCaMP6f",     497, 512, 60000, 0.59, 1.00),
    # Yellow FPs & dyes
    "YFP":         Fluorophore("YFP",         514, 527, 83400, 0.61, 1.05),
    "mVenus":      Fluorophore("mVenus",      515, 527, 105000, 0.64, 1.05),
    "obeYFP":      Fluorophore("obeYFP",      514, 528, 67000, 0.55, 1.05),
    "Eosin":       Fluorophore("Eosin",       524, 544, 95000, 0.67, 0.90),
    # Orange / Red FPs & dyes
    "mRFP1-Q66T":  Fluorophore("mRFP1-Q66T",  549, 570, 38100, 0.43, 1.50),
    "mRFP1-Q667":  Fluorophore("mRFP1-Q66T",  549, 570, 38100, 0.43, 1.50),  # legacy alias
    "mRFP1":       Fluorophore("mRFP1",       584, 607, 50000, 0.25, 2.00),
    "Cy3":         Fluorophore("Cy3",         550, 570, 150000, 0.15, 0.80),
    "RFP":         Fluorophore("RFP",         555, 584, 71000, 0.25, 1.50),
    "mScarlet3":   Fluorophore("mScarlet3",   569, 592, 104000, 0.75, 0.50),
    "LysoTracker": Fluorophore("LysoTracker", 577, 590, 90000, 0.70, 0.90),
    "mCherry":     Fluorophore("mCherry",     587, 610, 72000, 0.22, 1.40),
    "PI":          Fluorophore("PI",          535, 617, 5400,  0.13, 0.50),
    # Far-red / NIR FPs & pigments
    "miRFP670":    Fluorophore("miRFP670",    642, 670, 87400, 0.14, 0.40),
    "Cy5":         Fluorophore("Cy5",         649, 670, 250000, 0.27, 0.60),
    "Chlorophyll": Fluorophore("Chlorophyll", 662, 670, 85000, 0.30, 0.80),
}


# Back-compat alias map: name → emission wavelength (derived from
# the registry so a single source of truth defines both surfaces).
_ALIASES: dict[str, float] = {n: f.peak_em for n, f in _REGISTRY.items()}


# Matches "name(ex/em)" — captures the EM number after the slash.
_FILTER_RE = re.compile(r"\(\s*\d+\s*/\s*(\d+)\s*\)")


def wavelength_for_label(label: Optional[str]) -> Optional[float]:
    """Return the emission wavelength (nm) for a Filter Wheel label.

    Returns ``None`` if the label is empty, ``"BF"`` / brightfield-style,
    or doesn't match a known alias or the ``name(ex/em)`` filter pattern.
    The optical pipeline treats ``None`` / 0 as "no chromatic effects".

    Examples:
        >>> wavelength_for_label("SCFP2(434/474)")
        474.0
        >>> wavelength_for_label("mScarlet3(569/592)")
        592.0
        >>> wavelength_for_label("DAPI")
        461.0
        >>> wavelength_for_label("Open") is None
        True
    """
    if not label:
        return None
    s = label.strip()
    if not s or s.lower() in {"bf", "brightfield", "phase-contrast", "dic", "open"}:
        return None

    # Try the "name(ex/em)" filter pattern first.
    m = _FILTER_RE.search(s)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    # Then exact-match aliases.
    if s in _ALIASES:
        return _ALIASES[s]

    # Case-insensitive alias fallback.
    upper = s.upper()
    for alias, wl in _ALIASES.items():
        if alias.upper() == upper:
            return wl

    return None


_FILTER_RE_FULL = re.compile(r"\(\s*(\d+)\s*/\s*(\d+)\s*\)")


def _parse_filter_em_band(label: Optional[str]) -> tuple[float, float]:
    """Return (em_center_nm, em_bandwidth_nm) for a Filter Wheel label.

    For ``"name(EX/EM)"``, em_center = EM and bandwidth ≈ |EM-EX|/2 + 10
    (rough estimate matching typical bandpass filter widths). For aliases
    without ex/em, falls back to (peak_em, 20.0).
    """
    if not label:
        return (0.0, 20.0)
    m = _FILTER_RE_FULL.search(label)
    if m:
        ex = float(m.group(1))
        em = float(m.group(2))
        bw = max(20.0, min(50.0, abs(em - ex) / 2.0 + 10.0))
        return (em, bw)
    fluor = fluorophore_for_label(label)
    if fluor is not None:
        return (fluor.peak_em, 20.0)
    return (0.0, 20.0)


def emission_in_band(fluor: "Fluorophore", em_center: float,
                     em_bandwidth_nm: float = 20.0) -> float:
    """Fraction of ``fluor``'s emission spectrum that passes through a
    Gaussian bandpass filter centred on ``em_center`` with FWHM
    ``em_bandwidth_nm``.

    Approximates fluorophore emission as a Gaussian centred on
    ``fluor.peak_em`` with σ ≈ 35 nm (typical fluorescent-protein
    spectral width FWHM ≈ 80 nm → σ ≈ 34 nm). Filter as Gaussian of
    σ = bandwidth / 2.355. The product of two Gaussians is itself
    Gaussian; the analytic overlap-area is computed in closed form
    so this is fast, branchless, and differentiable. Returns a
    fraction in [0, 1].

    Maps to Lambert 2019 / Jameson 2017 spectral-overlap model. The
    Gaussian approximation diverges from real FPbase emission spectra
    in the long tail (~10-30% at >50 nm offset) but the *ordering* of
    leak coefficients is preserved, which is what an agent's
    unmixing protocol actually depends on.
    """
    import math
    sigma_em = 20.0  # FP emission spectral σ (FWHM ≈ 47 nm, typical for FPs)
    sigma_filter = max(1.0, em_bandwidth_nm / 2.355)
    sigma_combined = math.sqrt(sigma_em ** 2 + sigma_filter ** 2)
    delta = float(fluor.peak_em) - float(em_center)
    return math.exp(-0.5 * (delta / sigma_combined) ** 2)


def bleed_coefficient(donor_label: Optional[str],
                      observer_label: Optional[str]) -> float:
    """Fraction of donor's emission that leaks into observer's filter.

    Computes ``emission_in_band(donor, observer_em, observer_bw) /
    emission_in_band(donor, donor_em, donor_bw)``. Returns 1.0 when
    donor == observer (the observer sees ALL of donor's photons that
    its own filter would pass on a same-name snap), tiny number when
    donor and observer filters are spectrally far apart.

    Returns 0.0 for unparseable labels (BF / phase-contrast / DIC).
    Used by ``optical_pipeline.apply_spectral_bleed`` to compose a
    leak-mixed observed channel from clean donor channels.
    """
    donor = fluorophore_for_label(donor_label)
    observer = fluorophore_for_label(observer_label)
    if donor is None or observer is None:
        return 0.0
    obs_em, obs_bw = _parse_filter_em_band(observer_label)
    don_em, don_bw = _parse_filter_em_band(donor_label)
    if obs_em <= 0 or don_em <= 0:
        return 0.0
    in_observer = emission_in_band(donor, obs_em, obs_bw)
    in_self = emission_in_band(donor, don_em, don_bw)
    if in_self <= 1e-9:
        return 0.0
    return float(in_observer / in_self)


def fluorophore_for_label(label: Optional[str]) -> Optional[Fluorophore]:
    """Return the full ``Fluorophore`` record for a Filter Wheel label.

    Looks up by short-name prefix (the part before ``(``), or the
    raw alias if no parenthesised filter pattern is present. Returns
    ``None`` for empty / brightfield labels or unknown fluorophores
    so callers can short-circuit on the (eps, qy, kx) path the same
    way ``wavelength_for_label`` short-circuits on (None / 0).

    Examples:
        >>> f = fluorophore_for_label("mScarlet3(569/592)")
        >>> f.peak_em
        592
        >>> round(f.brightness, 1)
        78.0
        >>> fluorophore_for_label("DAPI").bleach_kx
        0.3
        >>> fluorophore_for_label("Open") is None
        True
    """
    if not label:
        return None
    s = label.strip()
    if not s or s.lower() in {"bf", "brightfield", "phase-contrast", "dic", "open"}:
        return None
    # Strip the "(ex/em)" suffix if present so 'mScarlet3(569/592)'
    # matches the 'mScarlet3' registry key.
    name_part = s.split("(")[0].strip()
    if name_part in _REGISTRY:
        return _REGISTRY[name_part]
    # Case-insensitive fallback.
    upper = name_part.upper()
    for key, fluor in _REGISTRY.items():
        if key.upper() == upper:
            return fluor
    return None
