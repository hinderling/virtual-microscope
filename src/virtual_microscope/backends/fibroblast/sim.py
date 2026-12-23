"""Live adherent fibroblasts crawling on glass: devices, optics and ground truth.

The cells themselves live in :mod:`.culture` (adhesions, fibres, outline, organelles) and
are drawn by :mod:`.render`.  This module connects them to the microscope:

  - brightfield (mode 0): 40x Nomarski DIC of the optical path of the cells
  - DAPI (mode 1): nuclei with chromatin texture, chromocentres and dark nucleoli
  - phalloidin (mode 2): widefield image of stress fibres, adhesions, cortex, lamellipodia

Drugs, temperature and cyclic stretch act only by changing rates in the mechanical model
(:data:`.culture.ENV_REST`), so every response unfolds gradually and is reversible.

World scale: 1 world pixel = 1 um.  Time is compressed: one step (one second at the default speed)
is :data:`PACE` minutes in the life of a cell, and mitosis is far more frequent than in reality.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

from . import culture as K
from . import render
from .surroundings import ACTIN, DAPI, DIC, Surroundings

FIBRE_TYPES = {K.VENTRAL: "ventral", K.DORSAL: "dorsal", K.CAP: "perinuclear_cap", K.ARC: "transverse_arc"}
PACE = 2.2                # minutes of cell life per step
VISIBLE = 0.05            # fibres and adhesions below this level are not counted
CATCHUP_STEPS = 90        # most steps simulated when a well is revisited ...
CATCHUP_SUBSTEP = 1.0     # ... at this internal resolution, since nobody watches
STRAIN_ONSET = 3.0        # steps over which cells register a change of cyclic strain


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for float32 2D images at any sigma.

    Uses power-of-two INTER_AREA downsampling for large sigmas so runtime
    stays nearly constant instead of scaling with kernel radius.
    """
    if sigma <= 0.3:
        return img
    if sigma < 3.5:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(math.log2(sigma / 1.8))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# Fast OpticalPipeline subclass (100% API-compatible with SimBase)
# ---------------------------------------------------------------------------

class _FastOpticalPipeline(OpticalPipeline):
    """OpticalPipeline with cached cv2.remap chromatic shift and fast shot/read noise."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._remap_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def _apply_chromatic_lateral(self, img: np.ndarray, wavelength_nm: float) -> np.ndarray:
        if not self.chromatic_cfg or wavelength_nm <= 0:
            return img

        ref_wl = self.chromatic_cfg.get("reference_wavelength", 550)
        obj_type = self.chromatic_cfg.get("objective_type", "fluorite")
        lateral_coeff = self._LATERAL_COEFF.get(obj_type, 0.008)
        wl_diff = (wavelength_nm - ref_wl) / 100.0

        h, w = img.shape[:2]
        cx, cy = w * 0.5, h * 0.5
        corner_r = math.hypot(cx, cy)
        if corner_r * lateral_coeff * abs(wl_diff) < 0.2:
            return img

        key = (h, w, obj_type, round(wl_diff, 5))
        maps = self._remap_cache.get(key)
        if maps is None:
            y_grid, x_grid = np.mgrid[:h, :w].astype(np.float32)
            dx = x_grid - cx
            dy = y_grid - cy
            factor = float(lateral_coeff * wl_diff)
            map_x = (x_grid - factor * dx).astype(np.float32)
            map_y = (y_grid - factor * dy).astype(np.float32)
            maps = (map_x, map_y)
            self._remap_cache[key] = maps

        map_x, map_y = maps
        return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def _apply_noise(self, img: np.ndarray, exposure_ms: float = 50.0) -> np.ndarray:
        photon_scale = self.noise_cfg.get("photon_scale", 0)
        read_std = self.noise_cfg.get("read_std", 0)
        dark_current = self.noise_cfg.get("dark_current", 0)
        banding_std = self.noise_cfg.get("banding_std", 0)

        if photon_scale <= 0 and read_std <= 0 and dark_current <= 0 and banding_std <= 0:
            return img

        f = img.astype(np.float32)
        if dark_current > 0:
            f += float(dark_current * (exposure_ms / 100.0))

        if photon_scale > 0 or read_std > 0:
            if photon_scale > 0:
                eff_scale = float(photon_scale * max(exposure_ms / 50.0, 0.1))
                var = np.maximum(f, 0.0) * (1.0 / eff_scale) + float(read_std * read_std)
                std = np.sqrt(var)
            else:
                std = float(read_std)
            if f.ndim == 3:
                z = self.rng.standard_normal(f.shape[:2], dtype=np.float32)
                f += z[:, :, None] * std
            else:
                z = self.rng.standard_normal(f.shape, dtype=np.float32)
                f += z * std

        if banding_std > 0:
            row_offsets = self.rng.normal(0, banding_std, f.shape[0]).astype(np.float32)
            if f.ndim == 3:
                f += row_offsets[:, None, None]
            else:
                f += row_offsets[:, None]

        return np.clip(f, 0.0, 255.0).astype(np.uint8)


class FibroblastSim(SimBase):
    """Virtual culture of migrating fibroblasts with substrate-anchored cytoskeleton."""

    continuous = True
    wellplate_expand_world: int = 1024

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling: 1.0x at nominal exposure=50, intensity=1."""
        scale = min(intensity * 0.02 * exposure, 2.0)
        if abs(scale - 1.0) < 1e-6:
            return viewport
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_cells: int = 8,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,           # DAPI
                ("TagGFP2(483/506)", "BLUE"): 2,      # phalloidin
            },
        )

        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }

        self._pipeline = {
            0: _FastOpticalPipeline(
                psf_sigma=0.36, noise={"photon_scale": 30.0, "read_std": 1.10},
                vignette=0.025, rng_seed=seed + 300),
            1: _FastOpticalPipeline(
                psf_sigma=0.85, noise={"photon_scale": 5.0, "read_std": 2.0},
                vignette=0.09, chromatic=chromatic_fl, rng_seed=seed + 301),
            2: _FastOpticalPipeline(
                psf_sigma=0.68, noise={"photon_scale": 5.0, "read_std": 2.0},
                vignette=0.09, chromatic=chromatic_fl, rng_seed=seed + 302),
        }

        # Drugs.  "dimming" values are the loss of F-actin (negative: gain) at full effect;
        # the remaining entries describe how the mechanics of the cell changes; "ring" and
        # "spindle" are the loss of the contractile ring and of the mitotic spindle.
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_washing_out = False
        self._drug_onset_rate = 0.08
        self._drug_washout_rate = 0.04
        self._drug_profiles = {
            # Barbed-end capping: fibres dissolve into foci, the cell retracts between its last anchors
            "cytochalasin_d": {
                "target_effect": 1.0, "onset_rate": 0.08, "washout_rate": 0.04,
                "fiber_dimming": 0.9, "fa_dimming": 0.85, "lamellipodium_loss": True,
                "contract": 0.9, "shrink": 0.50, "branch": 0.0, "cling": 1.0, "foci": 1.0, "ring": 1.0,
            },
            # Monomer sequestration
            "latrunculin_a": {
                "target_effect": 1.0, "onset_rate": 0.10, "washout_rate": 0.03,
                "fiber_dimming": 0.95, "fa_dimming": 0.9, "lamellipodium_loss": True,
                "contract": 0.8, "shrink": 0.55, "branch": 0.0, "cling": 0.8, "foci": 0.7, "ring": 1.0,
            },
            # ROCK and myosin-II inhibitors: no tension, hence no fibres; branches keep growing
            "y27632": {
                "target_effect": 0.8, "onset_rate": 0.06, "washout_rate": 0.05,
                "fiber_dimming": 0.6, "fa_dimming": 0.5, "lamellipodium_loss": False,
                "contract": 0.35, "shrink": 0.15, "branch": 0.7, "cling": 0.6, "foci": 0.0,
            },
            "blebbistatin": {
                "target_effect": 1.0, "onset_rate": 0.08, "washout_rate": 0.05,
                "fiber_dimming": 0.92, "fa_dimming": 0.8, "lamellipodium_loss": False,
                "contract": 0.15, "shrink": 0.35, "branch": 1.0, "cling": 1.0, "foci": 0.0, "ring": 1.0,
            },
            # Microtubule loss frees GEF-H1: RhoA up, contraction and thicker fibres.
            # Without a spindle dividing cells stay round
            "nocodazole": {
                "target_effect": 1.0, "onset_rate": 0.07, "washout_rate": 0.04,
                "fiber_dimming": -0.4, "fa_dimming": -0.3, "lamellipodium_loss": True,
                "contract": 1.7, "shrink": 0.15, "branch": 0.0, "cling": 0.0, "foci": 0.0, "spindle": 1.0,
            },
        }
        self._step_count = 0
        self._substep = K.SUBSTEP         # longest internal step of the mechanics
        self._state_version = 0
        self._cold_actin_loss = 0.0
        self._stretch_strain = 0.0        # as set on the device
        self._strain_felt = 0.0           # as felt by the cells, eased in and out
        self._stretch_direction = 0.0
        self._fixed = False
        self._perfusion_prev_label: str | None = None

        self._vp_cache: dict[tuple, np.ndarray] = {}
        self._tx_field_cache: dict[tuple, OpticalPathField] = {}
        self._view_cache: tuple | None = None
        self._last_was_direct_vp = False

        self._default_transmitted_modality = "dic"
        self._transmitted_bg_level = 143.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI"),
            SampleFluorophore("actin", 2, "TagGFP2"),
        ]

        self.culture = K.Culture(n_cells, self.width, self.height, seed)
        self._cell_dicts: list[dict] = []
        self._people: dict[int, dict] = {}        # cell id -> persistent description
        self._records: dict[int, dict] = {}       # fibre / adhesion uid -> persistent description
        self._dicts_version = -1

        self.surroundings = Surroundings(self.width, self.height, seed)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _viewport_params(self) -> tuple[float, float, float, int, int]:
        """``(origin_x, origin_y, scale, out_h, out_w)`` matching ``SimBase._crop_fov``."""
        vb = self._viewport_bounds(clamp=True, snap_int=True)
        return vb.x0, vb.y0, vb.scale, vb.out_h, vb.out_w

    def _focus(self) -> float:
        """Fine focus relative to the glass (um); blurs vesicles and nucleoli individually."""
        return float(np.clip(self.focal_plane - self.tissue_z, -4.0, 4.0))

    def _view_key(self) -> tuple:
        x0, y0, scale, h, w = self._viewport_params()
        return round(x0, 2), round(y0, 2), round(scale, 4), h, w, round(self._focus(), 2), self._state_version

    def _cell_views(self) -> list[render.CellView]:
        """Cells in the field of view; outline and thickness are shared by the channels."""
        key = self._view_key()
        if self._view_cache is None or self._view_cache[0] != key:
            x0, y0, scale, h, w = self._viewport_params()
            self._view_cache = key, render.views(self.culture, x0, y0, scale, (h, w), self._focus())
        return self._view_cache[1]

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Optical path, absorption and scatter of the field of view."""
        key = self._view_key()
        cached = self._tx_field_cache.get(key)
        if cached is not None:
            return cached
        x0, y0, scale, h, w = self._viewport_params()
        opd, absorb, scatter = render.optical_path(self.culture, self._cell_views(), (h, w), self._focus(), _blur)
        loose = np.zeros((h, w), np.float32)
        self.surroundings.draw(loose, DIC, x0, y0, scale, self._focus())
        for field, gain in ((opd, 1.0), (absorb, 0.2), (scatter, 0.8)):
            field += np.float32(gain) * loose
        for field in (opd, absorb, scatter):
            np.maximum(field, 0.0, out=field)
        if len(self._tx_field_cache) >= 8:
            self._tx_field_cache.clear()
        out = self._tx_field_cache[key] = OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=scale)
        return out

    def _render_dic(self) -> np.ndarray:
        """Nomarski DIC: directional derivative of the optical path at two resolutions."""
        field = self._render_transmitted_fields()
        h, w = field.opd.shape
        root = math.sqrt(max(field.scale, 0.25))
        fine = cv2.GaussianBlur(field.opd, (0, 0), max(0.30, 0.32 * root))
        broad = _blur(field.opd, max(1.15, 1.55 * root))
        mix = np.float32(5.8) * fine + np.float32(4.2) * broad
        # Shear along 45 deg: slopes facing the upper left are bright
        k = np.float32(0.125 * root * 0.70710678)
        shear = (cv2.Sobel(mix, cv2.CV_32F, 1, 0, ksize=3) + cv2.Sobel(mix, cv2.CV_32F, 0, 1, ksize=3)) * k
        img = np.tanh(shear) * np.float32(98.0) - cv2.GaussianBlur(field.absorb, (0, 0), max(0.45, 0.42 * root)) * np.float32(22.0)
        img += np.float32(143.0) + self.surroundings.on_camera((h, w))
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def _render_fluorescence(self, mode: int) -> np.ndarray:
        """Clean photon field of DAPI (1) or phalloidin (2) on a dark pedestal of 4."""
        x0, y0, scale, h, w = self._viewport_params()
        views = self._cell_views()
        if mode == 1:
            sig = render.dapi(self.culture, views, (h, w), self._focus(), _blur)
            self.surroundings.draw(sig, DAPI, x0, y0, scale, self._focus())
        else:
            foci = self._profile().get("foci", 0.0) * self._drug_effect
            sig = render.phalloidin(self.culture, views, (h, w), _blur, foci)
            self.surroundings.draw(sig, ACTIN, x0, y0, scale, self._focus())
            # Soft shoulder of the camera curve: heavy cables do not burn out
            sig = np.float32(330.0) * sig / (sig + np.float32(230.0))
        return np.clip(np.float32(4.0) + sig, 0.0, 255.0).astype(np.uint8)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render the active channel directly into viewport pixels (cached)."""
        if mode in self._extra_channels:
            self._last_was_direct_vp = False
            return self._extra_channels[mode]["image"]
        self._last_was_direct_vp = True
        key = (mode, *self._view_key())
        img = self._vp_cache.get(key)
        if img is None:
            img = self._render_fluorescence(mode) if mode in (1, 2) else self._render_dic()
            if len(self._vp_cache) >= 16:
                self._vp_cache.clear()
            self._vp_cache[key] = img
        return img

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Nothing to crop when ``_render_for_mode`` has drawn the exact viewport."""
        return full if self._last_was_direct_vp else super()._crop_fov(full)

    def _spectral_state_key(self) -> tuple:
        return super()._spectral_state_key() + (int(self._state_version),)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Float photon field without dark pedestal or noise, for spectral mixing."""
        if mode_id in (1, 2):
            return np.maximum(self._render_for_mode(mode_id).astype(np.float32) - np.float32(4.0), np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    # ------------------------------------------------------------------
    # Drugs, temperature, stretch, perfusion
    # ------------------------------------------------------------------

    def _profile(self) -> dict:
        return self._drug_profiles[self._drug_name] if self._drug_name else {}

    def apply_drug(self, drug_name: str, onset_rate: float = None):
        """Apply a drug acting on actin, myosin or microtubules."""
        drug_name = drug_name.lower().replace("-", "_").replace(" ", "_")
        if drug_name not in self._drug_profiles:
            raise ValueError(f"Unknown drug: {drug_name}")
        profile = self._drug_profiles[drug_name]
        self._drug_active = True
        self._drug_name = drug_name
        self._drug_washing_out = False
        self._drug_onset_rate = onset_rate if onset_rate is not None else profile["onset_rate"]

    def remove_drug(self, washout_rate: float = None):
        """Remove the current drug (begin washout)."""
        if not self._drug_active:
            return
        self._drug_washing_out = True
        self._drug_active = False
        self._drug_washout_rate = washout_rate or self._profile().get("washout_rate", 0.04)

    def _update_drug_effect(self, dt: float):
        if self._drug_active:
            target = self._profile()["target_effect"]
            self._drug_effect += (target - self._drug_effect) * (1.0 - math.exp(-self._drug_onset_rate * dt))
        elif self._drug_washing_out:
            self._drug_effect *= math.exp(-self._drug_washout_rate * dt)
            if self._drug_effect < 0.002:
                self._drug_effect = 0.0
                self._drug_washing_out = False
                self._drug_name = None

    def _temperature_factor(self) -> float:
        """Kinetics multiplier: Q10 = 2.0 relative to 37 C, arrest in the cold."""
        temp = self._get_temperature()
        if temp < 8:
            return 0.05
        factor = 2.0 ** ((temp - 37.0) / 10.0)
        if temp > 42:
            factor *= max(0.1, 1.0 - (temp - 42.0) * 0.3)
        return max(0.01, min(factor, 4.0))

    def _update_cold_actin(self, dt: float):
        """Depolymerisation below 15 C.  Runs in real time: loss is not slowed by the cold."""
        temp = self._get_temperature()
        if temp < 15:
            severity = (15.0 - temp) / 15.0
            loss = self._cold_actin_loss + 0.03 * severity * dt
            self._cold_actin_loss = max(min(0.95, severity, loss), min(self._cold_actin_loss, loss) - 0.015 * dt)
        else:
            self._cold_actin_loss = max(0.0, self._cold_actin_loss - 0.015 * dt)

    def _read_stretch(self):
        state = self.state_devices.get("Stretch", {})
        label = state.get("label", state.get("Label", "Off"))
        try:
            self._stretch_strain = 0.0 if label == "Off" else float(label.replace("%", "")) / 100.0
        except (ValueError, AttributeError):
            self._stretch_strain = 0.0

    def _read_perfusion(self) -> None:
        """Perfusion: drug delivery, washout and fixation."""
        perf = self.state_devices.get("Perfusion")
        if not isinstance(perf, dict):
            return
        label = str(perf.get("label") or perf.get("Label") or "Off")
        low, before = label.lower(), (self._perfusion_prev_label or "").lower()
        self._perfusion_prev_label = label
        self._fixed = low == "fix"
        if self._fixed:
            return
        drug = {"drug": "cytochalasin_d", "drug_b": "latrunculin_a"}.get(low)
        if drug is not None:
            if not (self._drug_active and self._drug_name == drug):
                self.apply_drug(drug)
        elif low == "wash":
            self.remove_drug(washout_rate=0.075)
        elif before in ("drug", "drug_b"):
            self.remove_drug()

    def _update_environment(self) -> None:
        """Translate drug, cold and strain into rates of the mechanical model."""
        e, q, cold = self._drug_effect, self._profile(), self._cold_actin_loss
        loss = q.get("fiber_dimming", 0.0) * e
        env = self.culture.env
        env[:] = K.ENV_REST
        env[K.E_POLY] = max((1.0 - (0.97 if q.get("lamellipodium_loss") else 0.0) * e) * (1.0 - cold), 0.0)
        env[K.E_CONTRACT] = 1.0 + (q.get("contract", 1.0) - 1.0) * e
        env[K.E_TURN] = 0.15 * max(loss, 0.0) + 0.16 * cold
        env[K.E_ASM] = max(1.0 - loss, 0.03) * (1.0 - 0.9 * cold)
        env[K.E_SHRINK] = 1.0 - q.get("shrink", 0.0) * e
        env[K.E_BRANCH] = q.get("branch", 0.0) * e
        env[K.E_CLING] = q.get("cling", 0.0) * min(4.0 * e, 1.0)
        env[K.E_POLAR] = 1.0 - 0.40 * env[K.E_BRANCH]
        env[K.E_COLD] = cold
        env[K.E_CLOCK] = 1.0 - (1.0 - min(self._temperature_factor(), 1.0)) * min(5.0 * cold, 1.0)
        env[K.E_RING] = 1.0 - q.get("ring", 0.0) * e
        env[K.E_SPINDLE] = 1.0 - q.get("spindle", 0.0) * e
        env[K.E_STRAIN] = self._strain_felt
        env[K.E_SDIR] = self._stretch_direction
        # Under strain cells spread both ways along the quiet direction and crawl less
        env[K.E_BIP] = min(4.0 * self._strain_felt, 0.5)

    # ------------------------------------------------------------------
    # Time
    # ------------------------------------------------------------------

    def step(self, dt=None):
        """Advance the culture; the result does not depend on how time is divided into steps."""
        dt = float(dt or (self.fixed_dt if self.fixed_dt else 1.0))
        self._read_perfusion()
        self._read_stretch()
        self._accumulate_z_drift(dt)
        if self._fixed:
            return
        self._time += dt
        self._step_count += 1
        effective = dt * self._temperature_factor()
        self._update_cold_actin(dt)
        self._update_drug_effect(effective)
        self._strain_felt += (self._stretch_strain - self._strain_felt) * (1.0 - math.exp(-dt / STRAIN_ONSET))
        self._update_environment()
        self.culture.run(effective * PACE, self._substep)
        self.surroundings.step(dt)
        self._state_version += 1

    def step_autonomous(self, dt: float = 1.0):
        self.step(dt)

    def fast_forward(self, lag: float) -> None:
        """Bounded-cost catch-up when a well is revisited after a long time."""
        lag = float(lag)
        if lag <= 0.0:
            return
        shown = min(lag, float(CATCHUP_STEPS))
        n = max(1, math.ceil(shown))
        self._substep = CATCHUP_SUBSTEP
        try:
            for _ in range(n):
                self.step(shown / n)
        finally:
            self._substep = K.SUBSTEP
        self._time += lag - shown

    # ------------------------------------------------------------------
    # Ground truth
    # ------------------------------------------------------------------

    @property
    def _cells(self) -> list[dict]:
        """Description of every cell in the field, its fibres and adhesions at the present time.

        Cells divide, die, leave and arrive: identify them by ``id``, not by their place in the list.

        Fibre and adhesion records persist for as long as the object exists.  ``p0_world``
        and ``p1_world`` are the anchoring points on the glass and never change.
        """
        if self._dicts_version == self._state_version:
            return self._cell_dicts
        s, alive, people = self.culture.s, {}, {}
        for m in self.culture.rows():
            c = s.c[m]
            if not (0.0 <= c[K.NX] <= self.width and 0.0 <= c[K.NY] <= self.height) or c[K.LIFT] > 0.6 * K.GONE:
                continue
            cid = int(c[K.CID])
            d = people[cid] = self._people.get(cid) or {"id": cid, "mother": int(c[K.MOTHER])}
            # Ellipse of equal second moments
            side = math.sqrt(c[K.AREA] / math.pi * math.sqrt((1.0 + c[K.ELONG]) / max(1.0 - c[K.ELONG], 1e-3)))
            q0, q1 = 0.0, 0.0
            d["fibers"], d["arcs"], d["focal_adhesions"] = [], [], []
            for k in np.flatnonzero(s.fib[m, :, K.F_KIND] > 0):
                f, node = s.fib[m, k], s.fnode[m, k]
                uid = int(f[K.F_UID])
                rec = self._records.get(uid)
                chord = node[-1] - node[0]
                if rec is None:
                    rec = {"uid": uid, "type": FIBRE_TYPES[int(f[K.F_KIND])], "generation": int(f[K.F_BORN] > 0.0),
                           "born": float(f[K.F_BORN]), "width": 2.355 * float(f[K.F_SIG]), "brightness": 200.0 * float(f[K.F_M])}
                    if f[K.F_KIND] != K.ARC:
                        rec["p0_world"] = float(f[K.F_AX0]), float(f[K.F_AY0])
                        rec["p1_world"] = float(f[K.F_AX1]), float(f[K.F_AY1])
                alive[uid] = rec
                rec["maturity"] = min(float(f[K.F_W] / max(f[K.F_M], 1e-6)), 1.0)
                rec["length_world"] = float(np.hypot(*chord)) * (1.0 - float(f[K.F_E0] + f[K.F_E1]))
                rec["orientation_angle"] = math.atan2(chord[1], chord[0]) % math.pi
                d["arcs" if f[K.F_KIND] == K.ARC else "fibers"].append(rec)
                w = self._fibre_weight(rec)
                q0 += w * math.cos(2.0 * rec["orientation_angle"])
                q1 += w * math.sin(2.0 * rec["orientation_angle"])
            for k in np.flatnonzero(s.fa[m, :, K.A_ON] > 0):
                a = s.fa[m, k]
                uid = int(a[K.A_UID])
                rec = alive[uid] = self._records.get(uid) or {"uid": uid, "born": float(a[K.A_BORN])}
                rec.update(wx=float(a[K.A_X]), wy=float(a[K.A_Y]), world_angle=float(a[K.A_ANG]) % math.pi,
                           maturity=float(a[K.A_S]), size=0.9 + 5.0 * float(min(a[K.A_S], 1.3)), releasing=bool(a[K.A_OFF] > 0.0))
                d["focal_adhesions"].append(rec)
            # A cell without fibres is still oriented by its shape
            q0 += 2000.0 * c[K.ELONG] * math.cos(2.0 * c[K.AXIS])
            q1 += 2000.0 * c[K.ELONG] * math.sin(2.0 * c[K.AXIS])
            d.update(cx=float(c[K.CX]), cy=float(c[K.CY]), nx=float(c[K.NX]), ny=float(c[K.NY]),
                     angle=(0.5 * math.atan2(q1, q0)) % math.pi, polarity=float(c[K.POL]) % (2.0 * math.pi),
                     area=float(c[K.AREA]), length=2.0 * side, width=2.0 * float(c[K.AREA]) / math.pi / side,
                     has_lamellipodium=bool(c[K.LEAD] > 8.0), phase=K.PHASES[int(c[K.PHASE])], nuclei=self._nuclei(c))
        self._records, self._people = alive, people
        self._cell_dicts = list(people.values())
        self._dicts_version = self._state_version
        return self._cell_dicts

    @staticmethod
    def _nuclei(c: np.ndarray) -> list[tuple[float, float]]:
        """Centres of the DNA masses: one, or two in anaphase and in binucleate cells."""
        x, y = float(c[K.NX]), float(c[K.NY])
        if c[K.TWIN] == 0.0:
            return [(x, y)]
        dx, dy = float(c[K.SEP] * math.cos(c[K.SEPA])), float(c[K.SEP] * math.sin(c[K.SEPA]))
        return [(x + dx, y + dy), (x - dx, y - dy)]

    @staticmethod
    def _fibre_weight(f: dict) -> float:
        """Share of a fibre in the phalloidin image: intensity x width x length."""
        return f["maturity"] * f["brightness"] * f["width"] * f["length_world"]

    def get_orientation_order(self) -> dict:
        """Nematic order and mean orientation of the stress fibres, weighted as in the image."""
        cells = self._cells
        if not cells:
            return {"cell_nematic_order": 0.0, "fiber_nematic_order": 0.0, "mean_orientation_deg": 0.0}
        cell_q = sum(np.exp(2j * c["angle"]) for c in cells) / len(cells)
        pairs = [(self._fibre_weight(f), f["orientation_angle"]) for c in cells for f in c["fibers"] if f["maturity"] >= VISIBLE]
        total = sum(w for w, _ in pairs)
        q = sum(w * np.exp(2j * a) for w, a in pairs) / total if total > 1e-6 else cell_q
        return {
            "cell_nematic_order": round(float(abs(cell_q)), 4),
            "fiber_nematic_order": round(float(abs(q)), 4),
            "mean_orientation_deg": round(math.degrees((0.5 * float(np.angle(q))) % math.pi), 1),
        }

    @staticmethod
    def _count(cell: dict, kind: str) -> int:
        return sum(f["type"] == kind and f["maturity"] >= VISIBLE for f in cell["fibers"] + cell["arcs"])

    def get_ground_truth(self) -> dict:
        """Position, shape and cytoskeleton of all cells, and the state of the perturbations."""
        cells = []
        for c in self._cells:
            n = {t: self._count(c, t) for t in FIBRE_TYPES.values()}
            cells.append({
                "id": c["id"],
                "mother": c["mother"],
                "phase": c["phase"],
                "nuclei": [[round(x, 1), round(y, 1)] for x, y in c["nuclei"]],
                "cx": round(c["cx"], 1),
                "cy": round(c["cy"], 1),
                "angle_deg": round(math.degrees(c["angle"]), 1),
                "length": round(c["length"], 1),
                "width": round(c["width"], 1),
                "n_fibers": n["ventral"] + n["dorsal"] + n["perinuclear_cap"],
                "n_ventral": n["ventral"],
                "n_dorsal": n["dorsal"],
                "n_perinuclear_cap": n["perinuclear_cap"],
                "n_transverse_arcs": n["transverse_arc"],
                "n_focal_adhesions": sum(a["maturity"] >= VISIBLE for a in c["focal_adhesions"]),
                "has_lamellipodium": c["has_lamellipodium"],
            })
        gt = {"n_cells": len(cells), "cells": cells}
        if self._drug_name:
            q = self._profile()
            gt["drug"] = {
                "name": self._drug_name,
                "effect": round(self._drug_effect, 3),
                "active": self._drug_active,
                "washing_out": self._drug_washing_out,
                "fiber_brightness_mult": round(1.0 - self._drug_effect * q.get("fiber_dimming", 0), 3),
                "fa_brightness_mult": round(1.0 - self._drug_effect * q.get("fa_dimming", 0), 3),
            }
        gt["temperature"] = {
            "celsius": self._get_temperature(),
            "kinetics_factor": round(self._temperature_factor(), 3),
            "cold_actin_loss": round(self._cold_actin_loss, 3),
        }
        if self._stretch_strain > 0 and cells:
            order = self.get_orientation_order()
            spread = max(order["cell_nematic_order"], 1e-6)
            gt["stretch"] = {
                "strain_pct": round(self._stretch_strain * 100.0, 1),
                "direction_deg": round(math.degrees(self._stretch_direction), 1),
                "mean_cell_angle_deg": order["mean_orientation_deg"],
                "cell_angle_std_deg": round(math.degrees(math.sqrt(-2.0 * math.log(spread))) / 2.0, 1),
                "nematic_order": order["fiber_nematic_order"],
            }
        return gt

    def get_fiber_type_stats(self) -> dict:
        """Number of fibres of each type, in total and per cell."""
        cells = self._cells
        total = {t: sum(self._count(c, t) for c in cells) for t in FIBRE_TYPES.values()}
        n = max(len(cells), 1)
        return {
            "n_cells": len(cells),
            **{f"total_{t}": v for t, v in total.items()},
            **{f"mean_{t}_per_cell": round(v / n, 2) for t, v in total.items()},
            "dominant_type": max(total, key=total.get),
        }

    def get_cell_positions(self) -> list:
        return [[c["cx"], c["cy"]] for c in self._cells]

    def get_cell_orientations(self) -> list:
        return [math.degrees(c["angle"]) for c in self._cells]

    def add_channel(self, name: str, image: np.ndarray, mode_id: int):
        self._extra_channels[mode_id] = {"name": name, "image": image}

    def reset(self, seed: int = None):
        super().reset(seed)
        self._vp_cache.clear()
        self._tx_field_cache.clear()
        self._view_cache = None
        self._state_version += 1
