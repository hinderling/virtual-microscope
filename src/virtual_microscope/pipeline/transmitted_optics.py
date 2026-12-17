"""Unified rig-level transmitted-light condenser optics engine.

Synthesizes physically motivated microscope transmitted contrast modalities —
Köhler Brightfield (with Transport-of-Intensity Equation defocus fringes and
optional RGB colorimetric staining), Zernike Positive Phase Contrast,
Nomarski DIC, and Oblique Annular Darkfield — from a single sample-owned
``OpticalPathField(opd, absorb, scatter, rgb_absorb)``.

Optimized for real-time interactive simulation (<= 12 ms/frame at 512×512 on
CPU via separable OpenCV filters, cached vignette maps, float32 noise
generation, and optional sparse ``roi_bbox`` processing).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# ── Modality Normalization ───────────────────────────────────────────────────

_MODALITY_ALIASES: dict[str, str] = {
    "brightfield": "brightfield",
    "bf": "brightfield",
    "bright-field": "brightfield",
    "bright_field": "brightfield",
    "bright field": "brightfield",
    "transmitted": "brightfield",
    "phase": "phase",
    "phase-contrast": "phase",
    "phase_contrast": "phase",
    "phase contrast": "phase",
    "pc": "phase",
    "zernike": "phase",
    "dic": "dic",
    "nomarski": "dic",
    "differential-interference-contrast": "dic",
    "differential_interference_contrast": "dic",
    "darkfield": "darkfield",
    "df": "darkfield",
    "dark-field": "darkfield",
    "dark_field": "darkfield",
    "dark field": "darkfield",
}


def normalize_modality(modality: str) -> str:
    """Resolve modality name / alias to canonical ``brightfield|phase|dic|darkfield``."""
    key = modality.strip().lower()
    canon = _MODALITY_ALIASES.get(key)
    if canon is None:
        raise ValueError(
            f"Unknown transmitted modality: {modality!r}. "
            "Expected one of 'brightfield', 'phase', 'dic', 'darkfield'."
        )
    return canon


# ── Fast Optical Filter Helpers ──────────────────────────────────────────────


def _fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur using OpenCV separable kernels + pyramid for large sigma."""
    if sigma <= 0.25:
        return img
    if sigma < 4.5:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(np.log2(sigma / 2.0))
    while k > 1 and (w // k < 8 or h // k < 8):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# ── Sample Physical Field Contract ───────────────────────────────────────────


@dataclass
class OpticalPathField:
    """Sample-owned physical optical fields in viewport pixel space.

    Fields:
      opd:        ``float32 (H, W)`` optical path difference φ(x, y)
                  (0 in medium, typically ~0.2–1.6 in cells/organisms).
      absorb:     ``float32 (H, W)`` optical density A(x, y) >= 0
                  (Beer-Lambert attenuation).
      scatter:    optional ``float32 (H, W)`` high-angle scatter density
                  S(x, y) >= 0 (granules, lipid droplets, debris).
      rgb_absorb: optional ``float32 (H, W, 3)`` per-channel colorimetric
                  absorption optical density for stained brightfield samples
                  (e.g., H&E histology, Wright-Giemsa blood smears).
      scale:      viewport pixels per world unit (e.g. 1.0 at 10x, 2.0 at 20x,
                  4.0 at 40x).
      roi_bbox:   optional tight bounding box ``(x0, y0, x1, y1)`` for sparse
                  specimens where pixels outside the box are uniform medium.
    """

    opd: np.ndarray
    absorb: np.ndarray
    scatter: np.ndarray | None = None
    rgb_absorb: np.ndarray | None = None
    scale: float = 1.0
    roi_bbox: tuple[int, int, int, int] | None = None


# ── Unified Rig-Level Transmitted Condenser Optics Engine ────────────────────


class TransmittedOpticsEngine:
    """Physically motivated transmitted-light condenser optics synthesizer.

    Consumes an ``OpticalPathField`` and synthesizes ``brightfield``,
    ``phase``, ``dic``, or ``darkfield`` images in ``float32 [0, 255]``
    using rig optical parameters (defocus, DIC shear angle, illumination
    power, exposure scale, sCMOS noise).
    """

    def __init__(
        self,
        seed: int = 0,
        *,
        dark_pedestal: float = 4.2,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._dark_pedestal = float(dark_pedestal)
        self._vignette_cache: dict[tuple[int, int, float], np.ndarray] = {}

    def _vignette(self, h: int, w: int, strength: float) -> np.ndarray:
        """Return cached radial Köhler illumination vignette map ``(h, w)``."""
        key = (h, w, round(float(strength), 4))
        vig = self._vignette_cache.get(key)
        if vig is None:
            yy, xx = np.ogrid[:h, :w]
            ny = (yy - h * 0.5) / max(h * 0.5, 1.0)
            nx = (xx - w * 0.5) / max(w * 0.5, 1.0)
            vig = (1.0 - float(strength) * (nx * nx + ny * ny)).astype(np.float32)
            self._vignette_cache[key] = vig
        return vig

    def _render_dark_frame(
        self,
        shape: tuple[int, ...],
        *,
        noise_std: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Realistic dark sCMOS noise floor when transmitted illumination is Off."""
        sigma = max(float(noise_std), 1.5) if noise_std >= 0.0 else 0.0
        if sigma > 0.0:
            noise = rng.standard_normal(shape, dtype=np.float32) * np.float32(sigma)
            frame = np.float32(self._dark_pedestal) + noise
        else:
            frame = np.full(shape, np.float32(self._dark_pedestal), dtype=np.float32)
        return np.clip(frame, np.float32(0.0), np.float32(255.0))

    @staticmethod
    def _compute_roi_slice(
        h: int,
        w: int,
        roi_bbox: tuple[int, int, int, int] | None,
        pad_px: int,
    ) -> tuple[int, int, int, int] | None:
        """Return padded ROI ``(x0, y0, x1, y1)`` if worthwhile, else ``None``."""
        if roi_bbox is None:
            return None
        bx0, by0, bx1, by1 = roi_bbox
        if bx1 <= bx0 or by1 <= by0:
            return (0, 0, 0, 0)
        rx0 = max(0, (int(bx0) - pad_px) & ~7)
        ry0 = max(0, (int(by0) - pad_px) & ~7)
        rx1 = min(w, ((int(bx1) + pad_px + 7) & ~7))
        ry1 = min(h, ((int(by1) + pad_px + 7) & ~7))
        if (rx1 - rx0) * (ry1 - ry0) >= 0.65 * h * w:
            return None
        return (rx0, ry0, rx1, ry1)

    def _render_core(
        self,
        opd_f: np.ndarray,
        abs_f: np.ndarray,
        scat_f: np.ndarray | None,
        rgb_abs_f: np.ndarray | None,
        *,
        modality: str,
        scale: float,
        defocus_um: float,
        dic_angle_deg: float,
        bg_level: float,
    ) -> np.ndarray:
        """Core optical contrast kernel operating on a full frame or padded ROI."""
        sqrt_scale = float(np.sqrt(max(scale, 0.25)))

        # Objective diffraction PSF + defocus blur
        psf_sigma = max(0.50, 0.45 * sqrt_scale)
        if abs(defocus_um) > 0.1:
            psf_sigma = float(np.hypot(psf_sigma, 0.28 * abs(defocus_um) * sqrt_scale))

        opd_s = _fast_blur(opd_f, psf_sigma)
        abs_s = _fast_blur(abs_f, max(0.55, psf_sigma))

        if modality == "dic":
            # Nomarski Differential Interference Contrast:
            # Dual-scale directional shear derivative d(OPD)/d(shear) + absorption
            opd_broad = _fast_blur(opd_f, max(1.2, 1.45 * sqrt_scale))
            th = np.deg2rad(dic_angle_deg)
            cs = np.float32(np.cos(th))
            sn = np.float32(np.sin(th))

            gx_f = cv2.Sobel(opd_s, cv2.CV_32F, 1, 0, ksize=3)
            gy_f = cv2.Sobel(opd_s, cv2.CV_32F, 0, 1, ksize=3)
            gx_b = cv2.Sobel(opd_broad, cv2.CV_32F, 1, 0, ksize=3)
            gy_b = cv2.Sobel(opd_broad, cv2.CV_32F, 0, 1, ksize=3)

            gain_f = np.float32(0.125 * 4.7 * sqrt_scale)
            gain_b = np.float32(0.125 * 4.7 * 0.65 * sqrt_scale)
            shear = (gx_f * cs + gy_f * sn) * gain_f + (gx_b * cs + gy_b * sn) * gain_b
            relief = np.tanh(shear) * np.float32(86.0)
            return np.float32(bg_level) + relief - abs_s * np.float32(24.0)

        if modality == "phase":
            # Zernike Positive Phase Contrast:
            # Finite-width annular phase ring produces low-pass surround wave
            # phi_halo = G_ring(opd). Interference creates phase-dark dense
            # interiors (opd > phi_halo) and luminous bright outer halos
            # (phi_halo > opd).
            ring_sigma = max(4.5, 6.2 * sqrt_scale)
            ring_fine = max(1.8, 2.2 * sqrt_scale)
            phi_halo = _fast_blur(opd_s, ring_sigma)
            phi_mid = _fast_blur(opd_s, ring_fine)

            zernike_hp = (opd_s - phi_halo) * np.float32(0.72) + (opd_s - phi_mid) * np.float32(0.45)
            phase_dark = np.tanh(zernike_hp * np.float32(2.1)) * np.float32(78.0)

            gx = cv2.Sobel(opd_s, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(opd_s, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.hypot(gx, gy) * np.float32(0.125)
            edge_dark = np.tanh(gmag * np.float32(3.0 * sqrt_scale)) * np.float32(22.0)

            halo_out = np.maximum(phi_halo - opd_s, np.float32(0.0))
            halo_bright = np.tanh(halo_out * np.float32(3.4)) * np.float32(92.0)

            img = np.float32(bg_level - 12.0) - phase_dark + halo_bright - edge_dark - abs_s * np.float32(32.0)
            if scat_f is not None:
                img -= np.tanh(scat_f * np.float32(1.5)) * np.float32(18.0)
            return img

        if modality == "brightfield":
            # Köhler Brightfield + strictly odd Transport-of-Intensity (TIE)
            # defocus phase contrast:
            #   I(z) = I_0 * exp(-A) * (1 - c_edge * |grad phi| - c_tie * z * Lap(phi))
            # Scale-normalized DoG Laplacian keeps Becke fringes crisp across
            # defocus magnitudes and flips polarity cleanly between z > 0 and z < 0.
            gx = cv2.Sobel(opd_s, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(opd_s, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.hypot(gx, gy) * np.float32(0.125)

            refract_loss = np.tanh(gmag * np.float32(2.6 * sqrt_scale)) * np.float32(0.24)
            trans = np.exp(-abs_s * np.float32(0.55)) * (np.float32(1.0) - refract_loss)
            if scat_f is not None:
                trans *= np.exp(-scat_f * np.float32(0.22))

            bf_bg = np.float32(bg_level + 42.0)

            if abs(defocus_um) > 1e-4:
                # Difference-of-Gaussians approximates sigma^2 * Laplacian(opd):
                # negative inside positive OPD domes, positive just outside rim.
                sigma_outer = max(psf_sigma * 1.85, psf_sigma + 0.90 * sqrt_scale)
                opd_wide = _fast_blur(opd_s, sigma_outer)
                dog_lap = opd_wide - opd_s
                tie_term = np.tanh(dog_lap * np.float32(1.85 * defocus_um)) * np.float32(0.36)
            else:
                tie_term = np.float32(0.0)

            if rgb_abs_f is not None:
                rgb_abs_s = _fast_blur(rgb_abs_f, max(0.55, psf_sigma))
                trans_rgb = np.exp(-rgb_abs_s * np.float32(0.85)) * trans[..., None]
                if isinstance(tie_term, np.ndarray):
                    return bf_bg * (trans_rgb - tie_term[..., None])
                return bf_bg * trans_rgb

            return bf_bg * (trans - tie_term)

        # modality == "darkfield"
        # Oblique Annular Darkfield: direct beam blocked, only diffracted
        # edges (|grad phi|), fine high-pass features, and high-angle scatterers
        # enter the objective NA.
        gx = cv2.Sobel(opd_s, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(opd_s, cv2.CV_32F, 0, 1, ksize=3)
        gmag = np.hypot(gx, gy) * np.float32(0.125)

        fine_hp = np.abs(opd_s - _fast_blur(opd_s, max(1.8, 2.0 * sqrt_scale)))
        scaled_g = np.clip(gmag * np.float32(4.2 * sqrt_scale), np.float32(0.0), np.float32(4.0))
        df_sig = np.power(scaled_g, np.float32(1.05)) * np.float32(145.0)
        df_sig += np.tanh(fine_hp * np.float32(4.5)) * np.float32(95.0)
        if scat_f is not None:
            df_sig += np.tanh(scat_f * np.float32(2.2)) * np.float32(140.0)

        df_bloom = _fast_blur(df_sig, max(2.2, 2.6 * sqrt_scale))
        df_total = df_sig + np.float32(0.30) * df_bloom
        df_total = np.float32(248.0) * (np.float32(1.0) - np.exp(-df_total * np.float32(1.0 / 155.0)))
        return np.float32(8.5) + df_total

    def render(
        self,
        field: OpticalPathField,
        *,
        modality: str = "phase",
        defocus_um: float = 0.0,
        dic_angle_deg: float = 45.0,
        bg_level: float = 148.0,
        exposure_scale: float = 1.0,
        illumination_power: float = 1.0,
        noise_std: float = 1.6,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Render a transmitted-light image in ``float32 [0, 255]``.

        Returns shape ``(H, W)``, or ``(H, W, 3)`` when ``modality`` is
        ``brightfield`` and ``field.rgb_absorb`` is provided.
        """
        canon = normalize_modality(modality)
        gen = rng if rng is not None else self._rng

        opd_f = np.asarray(field.opd, dtype=np.float32)
        h, w = opd_f.shape[:2]
        use_rgb = canon == "brightfield" and field.rgb_absorb is not None
        out_shape: tuple[int, ...] = (h, w, 3) if use_rgb else (h, w)

        eff_gain = float(illumination_power) * float(exposure_scale)
        if eff_gain <= 0.0:
            return self._render_dark_frame(out_shape, noise_std=noise_std, rng=gen)

        abs_f = np.maximum(np.asarray(field.absorb, dtype=np.float32), np.float32(0.0))
        scat_f = (
            np.maximum(np.asarray(field.scatter, dtype=np.float32), np.float32(0.0))
            if field.scatter is not None
            else None
        )
        rgb_abs_f = (
            np.maximum(np.asarray(field.rgb_absorb, dtype=np.float32), np.float32(0.0))
            if use_rgb
            else None
        )

        scale = float(field.scale)
        sqrt_scale = float(np.sqrt(max(scale, 0.25)))

        # Compute max blur radius for safe ROI padding
        max_sigma = max(0.50, 0.45 * sqrt_scale)
        if abs(defocus_um) > 0.1:
            max_sigma = float(np.hypot(max_sigma, 0.28 * abs(defocus_um) * sqrt_scale))
        if canon == "phase":
            max_sigma = max(max_sigma, 6.2 * sqrt_scale)
        elif canon == "darkfield":
            max_sigma = max(max_sigma, 2.6 * sqrt_scale)
        elif canon == "brightfield" and abs(defocus_um) > 1e-4:
            max_sigma = max(max_sigma * 1.85, max_sigma + 0.90 * sqrt_scale)
        elif canon == "dic":
            max_sigma = max(max_sigma, 1.45 * sqrt_scale)

        pad_px = int(np.ceil(3.5 * max_sigma)) + 4
        roi = self._compute_roi_slice(h, w, field.roi_bbox, pad_px)

        if roi is not None:
            rx0, ry0, rx1, ry1 = roi
            if canon == "dic":
                base_val = np.float32(bg_level)
            elif canon == "phase":
                base_val = np.float32(bg_level - 12.0)
            elif canon == "brightfield":
                base_val = np.float32(bg_level + 42.0)
            else:
                base_val = np.float32(8.5)
            img = np.full(out_shape, base_val, dtype=np.float32)
            if rx1 > rx0 and ry1 > ry0:
                sub = self._render_core(
                    opd_f[ry0:ry1, rx0:rx1],
                    abs_f[ry0:ry1, rx0:rx1],
                    scat_f[ry0:ry1, rx0:rx1] if scat_f is not None else None,
                    rgb_abs_f[ry0:ry1, rx0:rx1, :] if rgb_abs_f is not None else None,
                    modality=canon,
                    scale=scale,
                    defocus_um=defocus_um,
                    dic_angle_deg=dic_angle_deg,
                    bg_level=bg_level,
                )
                img[ry0:ry1, rx0:rx1] = sub
        else:
            img = self._render_core(
                opd_f,
                abs_f,
                scat_f,
                rgb_abs_f,
                modality=canon,
                scale=scale,
                defocus_um=defocus_um,
                dic_angle_deg=dic_angle_deg,
                bg_level=bg_level,
            )

        # Vignette + illumination/exposure scaling
        vig_strength = {
            "dic": 0.07,
            "phase": 0.09,
            "brightfield": 0.10,
            "darkfield": 0.14,
        }[canon]
        vig = self._vignette(h, w, vig_strength)
        if use_rgb:
            img *= vig[..., None] * np.float32(eff_gain)
        else:
            img *= vig * np.float32(eff_gain)

        # Live sCMOS shot + read noise
        if noise_std > 0.0:
            shot = np.sqrt(np.maximum(img, np.float32(1.0))) * np.float32(0.14)
            noise = gen.standard_normal(out_shape, dtype=np.float32)
            img = img + noise * (np.float32(noise_std) + shot)

        return np.clip(img, np.float32(0.0), np.float32(255.0))


__all__ = [
    "OpticalPathField",
    "TransmittedOpticsEngine",
    "normalize_modality",
]
