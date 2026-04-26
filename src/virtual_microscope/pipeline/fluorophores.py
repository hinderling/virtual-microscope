"""Fluorophore wavelength registry.

Resolves a Filter Wheel label string (e.g. ``"mScarlet3(569/582)"``) to
the emission wavelength in nanometres. Used by ``base/sim_base.py`` to
thread ``wavelength_nm`` into ``OpticalPipeline.apply()`` so chromatic
aberration (LCA + axial-chromatic defocus) renders correctly per
channel.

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
from typing import Optional


# Common short names → emission wavelength (nm). Most scenarios use the
# parenthesised filter labels directly; these aliases catch the few
# pre-restart scenarios that still pass plain "DAPI" / "GFP" / etc.
_ALIASES: dict[str, float] = {
    "DAPI":   460.0,
    "BFP":    460.0,
    "CFP":    474.0,
    "GFP":    510.0,
    "FITC":   520.0,
    "YFP":    528.0,
    "RFP":    580.0,
    "mCherry": 610.0,
    "Cy5":    670.0,
    "Cy3":    570.0,
    "TagGFP2": 506.0,
    "Electra1": 454.0,
    "SCFP2":  474.0,
    "obeYFP": 528.0,
    "mScarlet3": 582.0,
    "miRFP670": 670.0,
}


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
        >>> wavelength_for_label("mScarlet3(569/582)")
        582.0
        >>> wavelength_for_label("DAPI")
        460.0
        >>> wavelength_for_label("BF") is None
        True
    """
    if not label:
        return None
    s = label.strip()
    if not s or s.lower() in {"bf", "brightfield", "phase-contrast", "dic"}:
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
