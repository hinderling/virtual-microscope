"""FPbase-grounded spectral transfer matrix engine for epifluorescence imaging.

Models real fluorescence excitation/emission physics on a 300–800 nm grid
(2 nm step, 251 samples) using vectorized NumPy:

  - ``FluorophoreSpectrum``: asymmetric vibronic Fraser-Suzuki excitation
    (steep red edge, broader blue shoulder) and emission (steep blue edge,
    gentle red tail) curves consistent with all 30 FPbase entries in
    ``virtual_microscope.pipeline.fluorophores``.
  - ``LightLineSpectrum``: narrowband LED/laser lines matching
    ``LEDDevice`` / ``EpiLEDDevice`` (``UV``, ``BLUE``, ``CYAN``, ``GREEN``,
    ``YELLOW``, ``ORANGE``, ``RED``, ``WHITE``, ``Off``).
  - ``FilterSetSpectrum``: steep Semrock/Chroma-style super-Gaussian
    (order=6) emission bandpasses + dichroic beamsplitters matching every
    slot of ``FilterWheelDevice``.
  - ``CameraQE``: realistic back-illuminated sCMOS quantum efficiency curve.
  - ``SpectralTransferEngine``: computes physical normalized excitation ×
    emission transfer weights ``T(led, filter, fluorophore)`` with < 5 µs
    cached lookup.
  - ``SpectralChannelMixer``: caches per-fluorophore raw float32 photon
    fields within a timestamp/stage state key, accumulates weighted
    bleed-through blends, and returns realistic dark sCMOS frames with zero
    sample renders when an optical channel does not excite/pass any sample
    fluorophore.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Hashable, Mapping, Sequence

import numpy as np

from virtual_microscope.pipeline.fluorophores import (
    _REGISTRY as _FLUOROPHORE_REGISTRY,
    Fluorophore,
)

# ── Spectral Grid (300–800 nm, 2 nm step = 251 samples) ──────────────────────

WAVELENGTHS_NM: np.ndarray = np.linspace(300.0, 800.0, 251, dtype=np.float64)
DW_NM: float = 2.0


def _trapz(y: np.ndarray, dx: float = DW_NM) -> float:
    """Fast trapezoidal integral on a uniform wavelength grid."""
    return float(np.trapezoid(y, dx=dx))


def _fraser_suzuki(
    wl: np.ndarray,
    peak_nm: float,
    fwhm_nm: float,
    skew: float,
) -> np.ndarray:
    """Skewed log-normal (Fraser-Suzuki) band peaking at 1.0 at ``peak_nm``.

    ``skew > 0`` yields a steep blue edge and gentle red tail (emission).
    ``skew < 0`` yields a gentle blue tail and steep red edge (excitation).
    """
    if abs(skew) < 1e-6:
        sigma = fwhm_nm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        return np.exp(-0.5 * ((wl - peak_nm) / max(sigma, 1e-6)) ** 2)
    w_param = fwhm_nm * skew / np.sinh(skew)
    arg = 1.0 + 2.0 * skew * (wl - peak_nm) / max(w_param, 1e-6)
    out = np.zeros_like(wl, dtype=np.float64)
    mask = arg > 0.0
    out[mask] = np.exp(-(np.log(2.0) / (skew * skew)) * (np.log(arg[mask]) ** 2))
    return out


def _asymmetric_excitation(
    wl: np.ndarray,
    peak_nm: float,
    fwhm_nm: float,
) -> np.ndarray:
    """Realistic FPbase excitation curve: steep red edge + blue vibronic shoulder."""
    main = _fraser_suzuki(wl, peak_nm, fwhm_nm * 0.85, skew=-0.32)
    sh_center = peak_nm - 0.50 * fwhm_nm
    sh_sigma = max(4.0, 0.34 * fwhm_nm)
    shoulder = 0.42 * np.exp(-0.5 * ((wl - sh_center) / sh_sigma) ** 2)
    spec = main + shoulder
    peak = float(np.max(spec))
    return spec / peak if peak > 0.0 else spec


def _asymmetric_emission(
    wl: np.ndarray,
    peak_nm: float,
    fwhm_nm: float,
) -> np.ndarray:
    """Realistic FPbase emission curve: steep blue edge + gentle red vibronic tail."""
    main = _fraser_suzuki(wl, peak_nm, fwhm_nm * 0.88, skew=0.35)
    sh_center = peak_nm + 0.65 * fwhm_nm
    sh_sigma = max(5.0, 0.42 * fwhm_nm)
    shoulder = 0.28 * np.exp(-0.5 * ((wl - sh_center) / sh_sigma) ** 2)
    spec = main + shoulder
    peak = float(np.max(spec))
    return spec / peak if peak > 0.0 else spec


def _super_gaussian_bandpass(
    wl: np.ndarray,
    lo_nm: float,
    hi_nm: float,
    order: int = 6,
    peak_tx: float = 1.0,
) -> np.ndarray:
    """Semrock/Chroma-style steep super-Gaussian bandpass (0.5 at ``lo_nm``/``hi_nm``)."""
    center = 0.5 * (lo_nm + hi_nm)
    half_w = max(1.0, 0.5 * (hi_nm - lo_nm))
    x = np.abs(wl - center) / half_w
    # Clamp exponent argument to avoid overflow for very large x^12
    exponent = np.minimum(np.log(2.0) * np.power(x, 2 * order), 60.0)
    return peak_tx * np.exp(-exponent)


def _dichroic_highpass(
    wl: np.ndarray,
    edge_nm: float,
    edge_width_nm: float = 2.0,
) -> np.ndarray:
    """Smooth dichroic long-pass transmission (0 below edge, 1 above edge)."""
    z = np.clip(-(wl - edge_nm) / max(edge_width_nm, 0.25), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(z))


# ── Spectral Primitives ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class FluorophoreSpectrum:
    """Photophysical + spectral record for a single fluorophore."""

    name: str
    ex_peak_nm: float
    em_peak_nm: float
    ex_fwhm_nm: float
    em_fwhm_nm: float
    extinction_coeff: float
    quantum_yield: float
    bleach_kx: float

    @property
    def brightness(self) -> float:
        """Composite brightness = ε × Φ / 1000 (consistent with ``Fluorophore``)."""
        return self.extinction_coeff * self.quantum_yield / 1000.0

    def excitation_curve(self, wavelengths: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
        """Peak-normalized excitation spectrum in ``[0, 1]``."""
        return _asymmetric_excitation(wavelengths, self.ex_peak_nm, self.ex_fwhm_nm)

    def emission_curve(self, wavelengths: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
        """Peak-normalized emission spectrum in ``[0, 1]``."""
        return _asymmetric_emission(wavelengths, self.em_peak_nm, self.em_fwhm_nm)

    def emission_pdf(self, wavelengths: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
        """Area-normalized emission probability density (∫ S_em dλ = 1)."""
        em = self.emission_curve(wavelengths)
        dx = float(wavelengths[1] - wavelengths[0]) if len(wavelengths) > 1 else DW_NM
        area = _trapz(em, dx=dx)
        return em / area if area > 0.0 else em


@dataclass(frozen=True)
class LightLineSpectrum:
    """Spectral power distribution of an illumination LED or laser line."""

    name: str
    peak_nm: float | None = None
    fwhm_nm: float = 20.0
    is_broadband: bool = False
    is_off: bool = False
    band_nm: tuple[float, float] | None = None

    def spectrum(self, wavelengths: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
        """Area-normalized illumination spectrum (∫ L(λ) dλ = 1), or zeros if Off."""
        if self.is_off:
            return np.zeros_like(wavelengths, dtype=np.float64)

        if self.is_broadband:
            lo, hi = self.band_nm if self.band_nm is not None else (430.0, 680.0)
            # Realistic phosphor-converted white LED:
            # 450 nm GaN pump peak + broad YAG:Ce yellow-red phosphor hump,
            # cleanly bounded to [lo, hi].
            blue_pump = 0.75 * np.exp(-0.5 * ((wavelengths - 452.0) / 11.0) ** 2)
            phosphor = 0.95 * np.exp(-0.5 * ((wavelengths - 565.0) / 62.0) ** 2)
            envelope = _super_gaussian_bandpass(wavelengths, lo, hi, order=4, peak_tx=1.0)
            raw = (blue_pump + phosphor) * envelope
        else:
            if self.peak_nm is None or self.fwhm_nm <= 0.0:
                return np.zeros_like(wavelengths, dtype=np.float64)
            sigma = self.fwhm_nm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
            raw = np.exp(-0.5 * ((wavelengths - self.peak_nm) / max(sigma, 1e-6)) ** 2)

        dx = float(wavelengths[1] - wavelengths[0]) if len(wavelengths) > 1 else DW_NM
        area = _trapz(raw, dx=dx)
        return raw / area if area > 0.0 else np.zeros_like(wavelengths, dtype=np.float64)


@dataclass(frozen=True)
class FilterSetSpectrum:
    """Epifluorescence emission filter + dichroic mirror transmission curves."""

    name: str
    em_lo_nm: float
    em_hi_nm: float
    dichroic_nm: float | None = None
    order: int = 6
    peak_transmission: float = 0.98
    dichroic_edge_width_nm: float = 2.0

    def emission_transmission(
        self,
        wavelengths: np.ndarray = WAVELENGTHS_NM,
    ) -> np.ndarray:
        """Super-Gaussian emission bandpass transmission in ``[0, peak_transmission]``."""
        return _super_gaussian_bandpass(
            wavelengths,
            self.em_lo_nm,
            self.em_hi_nm,
            order=self.order,
            peak_tx=self.peak_transmission,
        )

    def dichroic_transmission(
        self,
        wavelengths: np.ndarray = WAVELENGTHS_NM,
    ) -> np.ndarray:
        """Long-pass dichroic transmission for emitted fluorescence."""
        if self.dichroic_nm is None:
            return np.ones_like(wavelengths, dtype=np.float64)
        return _dichroic_highpass(
            wavelengths,
            self.dichroic_nm,
            edge_width_nm=self.dichroic_edge_width_nm,
        )

    def dichroic_reflection(
        self,
        wavelengths: np.ndarray = WAVELENGTHS_NM,
    ) -> np.ndarray:
        """Short-pass dichroic reflection guiding excitation light to the sample."""
        if self.dichroic_nm is None:
            return np.ones_like(wavelengths, dtype=np.float64)
        return 1.0 - self.dichroic_transmission(wavelengths)


@dataclass(frozen=True)
class CameraQE:
    """Back-illuminated sCMOS quantum efficiency curve.

    Key points: ~0.62 at 400 nm, peak ~0.95 at 560 nm, ~0.78 at 670 nm,
    rolling off smoothly above 720 nm.
    """

    knots_nm: tuple[float, ...] = (
        300.0, 340.0, 370.0, 400.0, 440.0, 480.0, 520.0,
        560.0, 600.0, 640.0, 670.0, 700.0, 720.0, 750.0, 780.0, 800.0,
    )
    knots_qe: tuple[float, ...] = (
        0.18, 0.36, 0.50, 0.62, 0.78, 0.88, 0.93,
        0.95, 0.92, 0.85, 0.78, 0.69, 0.61, 0.45, 0.28, 0.18,
    )

    def qe(self, wavelengths: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
        """Evaluate camera QE in ``[0, 1]`` on ``wavelengths``."""
        return np.interp(
            wavelengths,
            np.asarray(self.knots_nm, dtype=np.float64),
            np.asarray(self.knots_qe, dtype=np.float64),
        )

    def __call__(self, wavelengths: np.ndarray = WAVELENGTHS_NM) -> np.ndarray:
        return self.qe(wavelengths)


# ── Registries (100% consistent with fluorophores.py & devices/state.py) ─────

# Per-fluorophore FPbase spectral bandwidths (ex_fwhm_nm, em_fwhm_nm).
# Falls back to (48.0, 50.0) if a new entry is ever added to fluorophores._REGISTRY.
_FPBASE_FWHM: dict[str, tuple[float, float]] = {
    "Calcofluor-White": (60.0, 82.0),
    "DAPI":             (66.0, 88.0),
    "BFP":              (52.0, 64.0),
    "Electra1":         (48.0, 52.0),
    "CFP":              (54.0, 58.0),
    "SCFP2":            (54.0, 56.0),
    "TagGFP2":          (44.0, 42.0),
    "GFP":              (46.0, 44.0),
    "EGFP":             (46.0, 44.0),
    "MitoTracker":      (42.0, 40.0),
    "BODIPY":           (34.0, 30.0),
    "Calcein":          (40.0, 42.0),
    "FITC":             (44.0, 46.0),
    "GCaMP6f":          (44.0, 44.0),
    "YFP":              (42.0, 42.0),
    "mVenus":           (42.0, 42.0),
    "obeYFP":           (42.0, 42.0),
    "Eosin":            (46.0, 48.0),
    "mRFP1-Q66T":       (52.0, 52.0),
    "mRFP1-Q667":       (52.0, 52.0),
    "mRFP1":            (54.0, 58.0),
    "Cy3":              (46.0, 44.0),
    "RFP":              (52.0, 56.0),
    "mScarlet3":        (52.0, 54.0),
    "LysoTracker":      (48.0, 46.0),
    "mCherry":          (56.0, 58.0),
    "PI":               (86.0, 82.0),
    "miRFP670":         (54.0, 54.0),
    "Cy5":              (46.0, 44.0),
    "Chlorophyll":      (62.0, 32.0),
}


def _build_fluorophore_spectra() -> dict[str, FluorophoreSpectrum]:
    out: dict[str, FluorophoreSpectrum] = {}
    for key, rec in _FLUOROPHORE_REGISTRY.items():
        ex_w, em_w = _FPBASE_FWHM.get(key, _FPBASE_FWHM.get(rec.name, (48.0, 50.0)))
        out[key] = FluorophoreSpectrum(
            name=rec.name,
            ex_peak_nm=float(rec.peak_ex),
            em_peak_nm=float(rec.peak_em),
            ex_fwhm_nm=float(ex_w),
            em_fwhm_nm=float(em_w),
            extinction_coeff=float(rec.eps),
            quantum_yield=float(rec.qy),
            bleach_kx=float(rec.bleach_kx),
        )
    return out


FLUOROPHORE_SPECTRA: dict[str, FluorophoreSpectrum] = _build_fluorophore_spectra()
_FLUOROPHORE_LOWER: dict[str, FluorophoreSpectrum] = {
    k.lower(): v for k, v in FLUOROPHORE_SPECTRA.items()
}


LIGHT_LINE_SPECTRA: dict[str, LightLineSpectrum] = {
    "UV":     LightLineSpectrum("UV",     peak_nm=385.0, fwhm_nm=14.0),
    "BLUE":   LightLineSpectrum("BLUE",   peak_nm=470.0, fwhm_nm=22.0),
    "CYAN":   LightLineSpectrum("CYAN",   peak_nm=505.0, fwhm_nm=24.0),
    "GREEN":  LightLineSpectrum("GREEN",  peak_nm=555.0, fwhm_nm=25.0),
    "YELLOW": LightLineSpectrum("YELLOW", peak_nm=575.0, fwhm_nm=20.0),
    "ORANGE": LightLineSpectrum("ORANGE", peak_nm=590.0, fwhm_nm=18.0),
    "RED":    LightLineSpectrum("RED",    peak_nm=635.0, fwhm_nm=18.0),
    "WHITE":  LightLineSpectrum("WHITE",  is_broadband=True, band_nm=(430.0, 680.0)),
    "Off":    LightLineSpectrum("Off",    is_off=True),
}
_LIGHT_LINE_LOWER: dict[str, LightLineSpectrum] = {
    k.lower(): v for k, v in LIGHT_LINE_SPECTRA.items()
}


FILTER_SET_SPECTRA: dict[str, FilterSetSpectrum] = {
    "Electra1(402/454)":   FilterSetSpectrum("Electra1(402/454)",   440.0, 470.0, dichroic_nm=425.0, order=6),
    "SCFP2(434/474)":      FilterSetSpectrum("SCFP2(434/474)",      452.0, 492.0, dichroic_nm=450.0, order=6),
    "TagGFP2(483/506)":    FilterSetSpectrum("TagGFP2(483/506)",    500.0, 540.0, dichroic_nm=495.0, order=6),
    "mVenus(515/527)":     FilterSetSpectrum("mVenus(515/527)",     524.0, 556.0, dichroic_nm=518.0, order=6),
    "mRFP1-Q66T(549/570)": FilterSetSpectrum("mRFP1-Q66T(549/570)", 565.0, 605.0, dichroic_nm=562.0, order=6),
    "mScarlet3(569/592)":  FilterSetSpectrum("mScarlet3(569/592)",  585.0, 625.0, dichroic_nm=580.0, order=6),
    "mCherry(587/610)":    FilterSetSpectrum("mCherry(587/610)",    605.0, 655.0, dichroic_nm=598.0, order=6),
    "miRFP670(642/670)":   FilterSetSpectrum("miRFP670(642/670)",   660.0, 720.0, dichroic_nm=655.0, order=6),
    "Open":                FilterSetSpectrum("Open",                380.0, 780.0, dichroic_nm=None,  order=6),
}
_FILTER_SET_LOWER: dict[str, FilterSetSpectrum] = {}
for _fname, _fspec in FILTER_SET_SPECTRA.items():
    _FILTER_SET_LOWER[_fname.lower()] = _fspec
    _short = _fname.split("(")[0].strip().lower()
    _FILTER_SET_LOWER.setdefault(_short, _fspec)
_FILTER_SET_LOWER["mrfp1-q667"] = FILTER_SET_SPECTRA["mRFP1-Q66T(549/570)"]
_FILTER_SET_LOWER["mrfp1-q667(549/570)"] = FILTER_SET_SPECTRA["mRFP1-Q66T(549/570)"]


def get_fluorophore_spectrum(name: str | None) -> FluorophoreSpectrum | None:
    """Resolve a fluorophore name or ``name(ex/em)`` label to ``FluorophoreSpectrum``."""
    if not name:
        return None
    s = name.strip()
    if s in FLUOROPHORE_SPECTRA:
        return FLUOROPHORE_SPECTRA[s]
    low = s.lower()
    if low in _FLUOROPHORE_LOWER:
        return _FLUOROPHORE_LOWER[low]
    short = s.split("(")[0].strip().lower()
    return _FLUOROPHORE_LOWER.get(short)


def get_light_line_spectrum(label: str | None) -> LightLineSpectrum | None:
    """Resolve an LED/laser label (case-insensitive) to ``LightLineSpectrum``."""
    if not label:
        return LIGHT_LINE_SPECTRA["Off"]
    s = label.strip()
    if s in LIGHT_LINE_SPECTRA:
        return LIGHT_LINE_SPECTRA[s]
    low = s.lower()
    if low in {"none", "off", "0", ""}:
        return LIGHT_LINE_SPECTRA["Off"]
    return _LIGHT_LINE_LOWER.get(low)


def get_filter_set_spectrum(label: str | None) -> FilterSetSpectrum | None:
    """Resolve a Filter Wheel label (full or short name) to ``FilterSetSpectrum``."""
    if not label:
        return None
    s = label.strip()
    if s in FILTER_SET_SPECTRA:
        return FILTER_SET_SPECTRA[s]
    low = s.lower()
    if low in _FILTER_SET_LOWER:
        return _FILTER_SET_LOWER[low]
    short = s.split("(")[0].strip().lower()
    return _FILTER_SET_LOWER.get(short)


# ── Sample Channel Declaration & Transfer Engine ─────────────────────────────


@dataclass(frozen=True)
class SampleFluorophore:
    """Declares one fluorescent channel present in a biological sample."""

    key: str
    mode_id: int
    fluorophore: str
    relative_brightness: float = 1.0


def _iter_sample_fluorophores(
    sample_fluorophores: Sequence[SampleFluorophore] | Mapping[str, SampleFluorophore],
) -> Sequence[SampleFluorophore]:
    if isinstance(sample_fluorophores, Mapping):
        return tuple(sample_fluorophores.values())
    return sample_fluorophores


class SpectralTransferEngine:
    """Computes physical excitation × emission transfer coefficients with caching.

    For a channel ``c = (led, filter)`` and fluorophore ``f``:
      - ``E_ex(c, f)``: fraction of LED photons reflected by the filter's
        dichroic mirror and absorbed by ``f``'s excitation spectrum (relative
        to monochromatic excitation at ``f``'s peak).
      - ``E_em(c, f)``: fraction of ``f``'s emitted photons transmitted by
        the emission filter × dichroic × sCMOS QE, normalized against a
        nominal optimal 40 nm bandpass centered on ``f``'s emission peak
        (capped to ``[0, 1]``).
      - ``T(c, f) = E_ex(c, f) * E_em(c, f)``.

    Pair lookups ``(led_label, filter_label, fluorophore_name)`` are cached
    so repeated snaps take < 5 µs.
    """

    def __init__(
        self,
        camera_qe: CameraQE | None = None,
        *,
        wavelengths: np.ndarray = WAVELENGTHS_NM,
        fluorophores: Mapping[str, FluorophoreSpectrum] | None = None,
        light_lines: Mapping[str, LightLineSpectrum] | None = None,
        filter_sets: Mapping[str, FilterSetSpectrum] | None = None,
    ) -> None:
        self.wavelengths = np.asarray(wavelengths, dtype=np.float64)
        self._dx = float(self.wavelengths[1] - self.wavelengths[0]) if len(self.wavelengths) > 1 else DW_NM
        self.camera_qe = camera_qe if camera_qe is not None else CameraQE()
        self._qe_curve = self.camera_qe.qe(self.wavelengths)

        self._custom_fluors = {k.lower(): v for k, v in (fluorophores or {}).items()}
        self._custom_leds = {k.lower(): v for k, v in (light_lines or {}).items()}
        self._custom_filters = {k.lower(): v for k, v in (filter_sets or {}).items()}

        # Pre-evaluated curve caches & pair transfer cache
        self._led_curve_cache: dict[str, np.ndarray] = {}
        self._filter_curve_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._fluor_curve_cache: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self._pair_cache: dict[tuple[str, str, str], float] = {}
        self._components_cache: dict[tuple[str, str, str], tuple[float, float, float]] = {}

    def _resolve_led(self, label: str) -> LightLineSpectrum | None:
        if self._custom_leds:
            hit = self._custom_leds.get(label.strip().lower())
            if hit is not None:
                return hit
        return get_light_line_spectrum(label)

    def _resolve_filter(self, label: str) -> FilterSetSpectrum | None:
        if self._custom_filters:
            s = label.strip().lower()
            hit = self._custom_filters.get(s) or self._custom_filters.get(s.split("(")[0].strip())
            if hit is not None:
                return hit
        return get_filter_set_spectrum(label)

    def _resolve_fluor(self, name: str) -> FluorophoreSpectrum | None:
        if self._custom_fluors:
            s = name.strip().lower()
            hit = self._custom_fluors.get(s) or self._custom_fluors.get(s.split("(")[0].strip())
            if hit is not None:
                return hit
        return get_fluorophore_spectrum(name)

    def _get_led_curve(self, led_label: str) -> np.ndarray | None:
        curve = self._led_curve_cache.get(led_label)
        if curve is not None:
            return curve
        spec = self._resolve_led(led_label)
        if spec is None or spec.is_off:
            return None
        curve = spec.spectrum(self.wavelengths)
        self._led_curve_cache[led_label] = curve
        return curve

    def _get_filter_curves(
        self,
        filter_label: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        cached = self._filter_curve_cache.get(filter_label)
        if cached is not None:
            return cached
        spec = self._resolve_filter(filter_label)
        if spec is None:
            return None
        t_em = spec.emission_transmission(self.wavelengths)
        t_dich = spec.dichroic_transmission(self.wavelengths)
        r_dich = spec.dichroic_reflection(self.wavelengths)
        cached = (t_em, t_dich, r_dich)
        self._filter_curve_cache[filter_label] = cached
        return cached

    def _get_fluor_curves(
        self,
        fluorophore_name: str,
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        cached = self._fluor_curve_cache.get(fluorophore_name)
        if cached is not None:
            return cached
        spec = self._resolve_fluor(fluorophore_name)
        if spec is None:
            return None
        ex = spec.excitation_curve(self.wavelengths)
        em_pdf = spec.emission_pdf(self.wavelengths)
        # Optimal 40 nm bandpass centered at emission peak (with camera QE)
        t_opt40 = _super_gaussian_bandpass(
            self.wavelengths,
            spec.em_peak_nm - 20.0,
            spec.em_peak_nm + 20.0,
            order=6,
            peak_tx=1.0,
        )
        opt_denom = _trapz(em_pdf * t_opt40 * self._qe_curve, dx=self._dx)
        cached = (ex, em_pdf, max(opt_denom, 1e-12))
        self._fluor_curve_cache[fluorophore_name] = cached
        return cached

    def compute_pair_components(
        self,
        led_label: str,
        filter_label: str,
        fluorophore_name: str,
    ) -> tuple[float, float, float]:
        """Return ``(E_ex, E_em, T)`` in ``[0, 1]`` for one optical pair + fluorophore."""
        cache_key = (led_label, filter_label, fluorophore_name)
        hit = self._components_cache.get(cache_key)
        if hit is not None:
            return hit

        led_curve = self._get_led_curve(led_label)
        filt_curves = self._get_filter_curves(filter_label)
        fluor_curves = self._get_fluor_curves(fluorophore_name)
        if led_curve is None or filt_curves is None or fluor_curves is None:
            res = (0.0, 0.0, 0.0)
            self._components_cache[cache_key] = res
            self._pair_cache[cache_key] = 0.0
            return res

        t_em, t_dich, r_dich = filt_curves
        ex, em_pdf, opt_denom = fluor_curves

        # Normalized excitation efficiency E_ex in [0, 1]
        e_ex = float(np.clip(_trapz(led_curve * r_dich * ex, dx=self._dx), 0.0, 1.0))

        # Normalized emission collection efficiency E_em in [0, 1]
        em_collected = _trapz(em_pdf * t_em * t_dich * self._qe_curve, dx=self._dx)
        e_em = float(np.clip(em_collected / opt_denom, 0.0, 1.0))

        t_total = e_ex * e_em
        res = (e_ex, e_em, t_total)
        self._components_cache[cache_key] = res
        self._pair_cache[cache_key] = t_total
        return res

    def compute_pair_transfer(
        self,
        led_label: str,
        filter_label: str,
        fluorophore_name: str,
    ) -> float:
        """Fast cached transfer coefficient ``T(led, filter, fluorophore)`` in ``[0, 1]``."""
        cache_key = (led_label, filter_label, fluorophore_name)
        t = self._pair_cache.get(cache_key)
        if t is not None:
            return t
        return self.compute_pair_components(led_label, filter_label, fluorophore_name)[2]

    def compute_transfer_weights(
        self,
        led_label: str,
        filter_label: str,
        sample_fluorophores: Sequence[SampleFluorophore] | Mapping[str, SampleFluorophore],
        *,
        power: float = 1.0,
        min_coeff: float = 0.005,
        bleedthrough: bool = True,
    ) -> dict[str, float]:
        """Compute active ``{sample_key: transfer_weight}`` for an optical config.

        Applies ``power``, ``sf.relative_brightness``, and sparse threshold
        ``weight >= min_coeff``. When ``bleedthrough=False``, keeps only the
        single strongest active channel.
        """
        if power <= 0.0 or not sample_fluorophores:
            return {}

        items = _iter_sample_fluorophores(sample_fluorophores)
        pair_cache = self._pair_cache
        weights: dict[str, float] = {}

        for sf in items:
            ck = (led_label, filter_label, sf.fluorophore)
            t = pair_cache.get(ck)
            if t is None:
                t = self.compute_pair_components(led_label, filter_label, sf.fluorophore)[2]
            w = t * sf.relative_brightness * power
            if w >= min_coeff:
                weights[sf.key] = w

        if not bleedthrough and len(weights) > 1:
            best_key = max(weights, key=weights.__getitem__)
            return {best_key: weights[best_key]}

        return weights

    def transfer_matrix(
        self,
        channels: Sequence[tuple[str, str]] | Mapping[str, tuple[str, str]],
        sample_fluorophores: Sequence[SampleFluorophore] | Mapping[str, SampleFluorophore],
        *,
        power: float = 1.0,
        min_coeff: float = 0.0,
        bleedthrough: bool = True,
    ) -> dict[str, dict[str, float]]:
        """Build a full ``{channel_id: {sample_key: weight}}`` compatibility matrix."""
        items = _iter_sample_fluorophores(sample_fluorophores)
        if isinstance(channels, Mapping):
            chan_iter = channels.items()
        else:
            chan_iter = ((f"{led}/{filt}", (led, filt)) for led, filt in channels)

        matrix: dict[str, dict[str, float]] = {}
        for chan_name, (led_label, filter_label) in chan_iter:
            if min_coeff <= 0.0 and bleedthrough:
                row: dict[str, float] = {}
                for sf in items:
                    t = self.compute_pair_transfer(led_label, filter_label, sf.fluorophore)
                    row[sf.key] = t * sf.relative_brightness * power
                matrix[chan_name] = row
            else:
                matrix[chan_name] = self.compute_transfer_weights(
                    led_label,
                    filter_label,
                    items,
                    power=power,
                    min_coeff=min_coeff,
                    bleedthrough=bleedthrough,
                )
        return matrix


# ── Same-Timestamp Spectral Channel Mixer ────────────────────────────────────


class SpectralChannelMixer:
    """Mixes per-fluorophore raw photon fields with same-timestamp caching.

    - Caches raw float32 photon fields per ``SampleFluorophore.key`` for the
      current ``state_key`` (e.g. ``(sim_time, focal_plane, camera_offset, obj)``).
    - If ``compute_transfer_weights`` returns ``{}`` (orthogonal / unmatched
      optical config, or LED Off), **invokes zero sample renders** and returns
      a realistic dark sCMOS noise floor frame (~0.3 ms at 512×512).
    - Otherwise accumulates ``out += w * raw_field`` across active fluorophores.
    """

    def __init__(
        self,
        engine: SpectralTransferEngine | None = None,
        *,
        pedestal: float = 4.2,
        read_sigma: float = 1.5,
        seed: int = 0,
    ) -> None:
        self.engine = engine if engine is not None else SpectralTransferEngine()
        self.pedestal = float(pedestal)
        self.read_sigma = float(read_sigma)
        self._rng = np.random.default_rng(seed)

        self._current_state_key: Hashable | None = None
        self._raw_cache: dict[str, np.ndarray] = {}
        self.last_weights: dict[str, float] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def invalidate(self) -> None:
        """Clear cached raw photon fields."""
        self._current_state_key = None
        self._raw_cache.clear()

    def render_dark_frame(
        self,
        shape: tuple[int, int] = (512, 512),
        *,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Return a realistic dark sCMOS camera frame (float32 in ``[0, 255]``)."""
        gen = rng if rng is not None else self._rng
        noise = gen.standard_normal(shape, dtype=np.float32)
        frame = np.float32(self.pedestal) + noise * np.float32(self.read_sigma)
        return np.clip(frame, np.float32(0.0), np.float32(255.0))

    def snap(
        self,
        led_label: str,
        filter_label: str,
        sample_fluorophores: Sequence[SampleFluorophore] | Mapping[str, SampleFluorophore],
        *,
        state_key: Hashable,
        render_fn: Callable[[int], np.ndarray],
        shape: tuple[int, int] = (512, 512),
        power: float = 1.0,
        min_coeff: float = 0.005,
        bleedthrough: bool = True,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Snap a spectrally mixed photon frame for ``(led_label, filter_label)``."""
        items = _iter_sample_fluorophores(sample_fluorophores)
        weights = self.engine.compute_transfer_weights(
            led_label,
            filter_label,
            items,
            power=power,
            min_coeff=min_coeff,
            bleedthrough=bleedthrough,
        )
        self.last_weights = weights

        if not weights:
            return self.render_dark_frame(shape, rng=rng)

        if state_key != self._current_state_key:
            self._raw_cache.clear()
            self._current_state_key = state_key

        by_key = {sf.key: sf for sf in items}
        out: np.ndarray | None = None

        for key, w in weights.items():
            raw = self._raw_cache.get(key)
            if raw is None:
                self.cache_misses += 1
                sf = by_key[key]
                raw = np.asarray(render_fn(sf.mode_id), dtype=np.float32)
                self._raw_cache[key] = raw
            else:
                self.cache_hits += 1

            w32 = np.float32(w)
            if out is None:
                out = raw * w32
            else:
                out += raw * w32

        assert out is not None
        return out

    # Convenience alias
    mix = snap

    def transfer_matrix(
        self,
        channels: Sequence[tuple[str, str]] | Mapping[str, tuple[str, str]],
        sample_fluorophores: Sequence[SampleFluorophore] | Mapping[str, SampleFluorophore],
        *,
        power: float = 1.0,
        min_coeff: float = 0.0,
        bleedthrough: bool = True,
    ) -> dict[str, dict[str, float]]:
        """Delegate compatibility matrix computation to ``self.engine``."""
        return self.engine.transfer_matrix(
            channels,
            sample_fluorophores,
            power=power,
            min_coeff=min_coeff,
            bleedthrough=bleedthrough,
        )


__all__ = [
    "WAVELENGTHS_NM",
    "DW_NM",
    "FluorophoreSpectrum",
    "LightLineSpectrum",
    "FilterSetSpectrum",
    "CameraQE",
    "FLUOROPHORE_SPECTRA",
    "LIGHT_LINE_SPECTRA",
    "FILTER_SET_SPECTRA",
    "get_fluorophore_spectrum",
    "get_light_line_spectrum",
    "get_filter_set_spectrum",
    "SampleFluorophore",
    "SpectralTransferEngine",
    "SpectralChannelMixer",
]
