"""Camera and objective: the parts of the optical pipeline this backend needs to be fast.

Same model as :class:`~virtual_microscope.pipeline.optical_pipeline.OpticalPipeline`, with the
lateral chromatic shift cached as a remap table and shot/read noise generated in float32, so a
live four-channel acquisition keeps up with the simulation on a laptop.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class FastPipeline(OpticalPipeline):
    """Optical pipeline with a cached chromatic remap and fast sCMOS noise."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._remap: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def _apply_chromatic_lateral(self, img: np.ndarray, wavelength_nm: float) -> np.ndarray:
        if not self.chromatic_cfg or wavelength_nm <= 0:
            return img
        ref = self.chromatic_cfg.get("reference_wavelength", 550)
        coeff = self._LATERAL_COEFF.get(self.chromatic_cfg.get("objective_type", "fluorite"), 0.008)
        diff = (wavelength_nm - ref) / 100.0
        h, w = img.shape[:2]
        cx, cy = w * 0.5, h * 0.5
        if math.hypot(cx, cy) * coeff * abs(diff) < 0.2:
            return img
        key = (h, w, round(coeff * diff, 6))
        maps = self._remap.get(key)
        if maps is None:
            y, x = np.mgrid[:h, :w].astype(np.float32)
            maps = ((x - coeff * diff * (x - cx)).astype(np.float32),
                    (y - coeff * diff * (y - cy)).astype(np.float32))
            self._remap[key] = maps
        return cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _apply_noise(self, img: np.ndarray, exposure_ms: float = 50.0) -> np.ndarray:
        photon = float(self.noise_cfg.get("photon_scale", 0.0))
        read = float(self.noise_cfg.get("read_std", 0.0))
        banding = float(self.noise_cfg.get("banding_std", 0.0))
        if photon <= 0 and read <= 0 and banding <= 0:
            return img
        f = img.astype(np.float32)
        if photon > 0 or read > 0:
            if photon > 0:
                std = np.sqrt(np.maximum(f, 0.0) / float(photon * max(exposure_ms / 50.0, 0.1)) + read * read)
            else:
                std = np.float32(read)
            f += self.rng.standard_normal(f.shape, dtype=np.float32) * std
        if banding > 0:
            f += self.rng.standard_normal((f.shape[0], 1), dtype=np.float32) * np.float32(banding)
        return np.clip(f, 0.0, 255.0).astype(np.uint8)
