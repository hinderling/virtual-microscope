"""A living mitochondrial network in spread cells, under a 60x microscope.

Three or four spread cells (COS-7 / U2OS-like) sit on the glass with their neighbours reaching in
from outside the field.  Each carries a few hundred mitochondria that lie along the microtubules,
bend and slide in the stirred cytoplasm, press against each other, pull thin tubules out, fuse tip
to tip or tip to side and divide at a visible neck.  The matrix dye (MitoTracker Green) reports
mass, the Nernstian dye (TMRM) reports the membrane potential of every single mitochondrion.

  mode 0  brightfield   Zernike phase contrast of the same cells: faint dark threads, vesicles,
                        refractile droplets, nucleoli, halos along the cell edges
  mode 1  DAPI          chromatin of the nuclei with dark nucleoli
  mode 2  MitoTracker   matrix dye
  mode 3  TMRM          membrane potential; collapses with an uncoupler and recovers on washout

The cells, the network and the image live in :mod:`.cells`, :mod:`.network` and :mod:`.render`;
this module connects them to the devices, the clock and the optics.

Scale: 6 world px are about 1 um, one step is one second.  The microscope's own bookkeeping keeps
the package-wide convention of one world pixel per stage micrometre.

Devices
  Perfusion     Drug = CCCP, Drug_B = oligomycin, Wash / Off = washout, Fix = fixative
  Temperature   Q10 = 2 on every rate and on the motors
  Modality      widefield_scout / confocal / sted_burst (sectioning, PSF, bleaching)
  DeformableMirror, SIMPattern   handled by the shared pipeline
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

from .cells import Cells
from .optics import FastPipeline
from .network import (C, CELLID, E_BREAK, E_CURL, E_FIS, E_FUS, E_MASS, E_MOVE, E_PSI, E_SHORT, ENV_REST,
                      KIND, MITO, P, R, SUBSTEP, X, Y, Network)
from .render import FOCUS, UM, Painter, View

# Drugs.  "psi" is the membrane potential they leave, "curl" how far pieces coil up, "short" how far
# tubules shorten, "break" how easily necks go through to the end.
DRUGS = {
    "cccp": {"psi": 0.04, "onset": 0.105, "washout": 0.055, "curl": 1.0, "short": 0.40, "break": 1.0},
    "fccp": {"psi": 0.02, "onset": 0.100, "washout": 0.045, "curl": 1.0, "short": 0.38, "break": 1.0},
    "oligomycin": {"psi": 0.58, "onset": 0.050, "washout": 0.050, "curl": 0.35, "short": 0.80, "break": 0.45},
    "rotenone": {"psi": 0.30, "onset": 0.060, "washout": 0.045, "curl": 0.6, "short": 0.62, "break": 0.7},
}
CATCHUP = 120.0           # time that is really simulated when a well is revisited
GAIN_MT, GAIN_TM, GAIN_DAPI = 30.0, 30.0, 118.0
PEDESTAL = 1.8           # camera offset, in grey levels
KNEE = 182.0             # grey level above which the camera's response bends over


def _shoulder(x: np.ndarray) -> np.ndarray:
    """Grey levels with a soft top: bright mitochondria keep their structure instead of clipping."""
    out = np.asarray(x, np.float32)
    hi = out > KNEE
    if hi.any():
        head = np.float32(255.0 - KNEE)
        out[hi] = KNEE + head * (1.0 - np.exp(-(out[hi] - KNEE) / head))
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


class MitoSim(SimBase):
    """Living mitochondrial network in a field of spread cells."""

    continuous = True
    default_step_dt = 1.0
    # Field of view in world pixels per objective (6 px are about 1 um): 85, 43, 32 and 21 um
    _FOV_MAP = {100: 128, 40: 192, 20: 256}

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_tubules: int = 520,
        fragmentation: float = 0.0,
        fission_rate: float = 0.03,
        fusion_rate: float = 0.03,
        n_cells: int = 3,
        seed: int = 42,
        fixed_dt: float = 1.0,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=2,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,          # DAPI
                ("TagGFP2(483/506)", "BLUE"): 2,      # MitoTracker Green FM
                ("mScarlet3(569/592)", "GREEN"): 3,   # TMRM
            },
        )
        self._seed = int(seed)
        self._init_n_tubules = max(24, int(n_tubules))
        self._init_fragmentation = float(np.clip(fragmentation, 0.0, 1.0))
        self._n_cells_req = int(np.clip(n_cells, 1, 16))
        self.fission_rate = self._base_fission_rate = float(fission_rate)
        self.fusion_rate = self._base_fusion_rate = float(fusion_rate)

        chromatic = {"objective_type": "fluorite", "reference_wavelength": 550, "magnification": 60}
        self._pipeline = {
            0: FastPipeline(psf_sigma=0.0, noise={"photon_scale": 42.0, "read_std": 0.9},
                               vignette=0.07, rng_seed=seed + 400),
            1: FastPipeline(psf_sigma=0.0, noise={"photon_scale": 7.5, "read_std": 1.7},
                               vignette=0.08, chromatic=chromatic, rng_seed=seed + 401),
            2: FastPipeline(psf_sigma=0.0, noise={"photon_scale": 6.0, "read_std": 1.9, "banding_std": 0.35},
                               vignette=0.09, chromatic=chromatic, rng_seed=seed + 402),
            3: FastPipeline(psf_sigma=0.0, noise={"photon_scale": 5.4, "read_std": 1.9, "banding_std": 0.35},
                               vignette=0.09, chromatic=chromatic, rng_seed=seed + 403),
        }
        self._register_modality_profiles({
            "widefield_scout": {"psf_sigma_mult": 1.0, "exposure_ceiling_ms": 200.0, "bleach_rate_mult": 0.3},
            "confocal": {"psf_sigma_mult": 1.0, "exposure_ceiling_ms": 500.0, "bleach_rate_mult": 1.0},
            "sted_burst": {"psf_sigma_mult": 1.0, "exposure_ceiling_ms": 50.0, "bleach_rate_mult": 8.0,
                           "channels_allowed": ["TagGFP2(483/506)"]},
        })
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 150.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI"),
            SampleFluorophore("mitotracker", 2, "MitoTracker"),
            SampleFluorophore("tmrm", 3, "mScarlet3"),
        ]

        # Membrane potential and the drug that is acting
        self._psi = 1.0
        self._drug_name: str | None = None
        self._perfusion_label = "Off"
        self._drug_active = False
        self._drug_washing_out = False
        self._drug_rate = 0.0
        self._drug_target = 1.0
        self._drug_strength = 0.0          # how much drug has acted, 0 to 1
        self._hyperfuse = 0.0              # stress-induced hyperfusion while the cell recovers
        self._tmrm_cell = 1.0              # TMRM the cell still holds, 1 at rest, ~0.1 fully uncoupled
        self._tmrm_pulse = 0.0             # dye just released from the matrix, still in the cytosol
        self._fixed_sample = False

        self._build(seed)

        self._step_count = 0
        self._event_log: list[tuple] = []
        self._counts = {"fission": 0, "fusion": 0, "tubulation": 0, "depolarization": 0, "pearling": 0}
        self._bleach = 1.0
        self._version = 0
        self._cache: dict[tuple, np.ndarray] = {}
        self._dust: tuple | None = None
        self._tx_cache: dict[tuple, OpticalPathField] = {}
        self._direct_vp = True

    def _build(self, seed: int) -> None:
        area = (self.width / 512.0) ** 2
        self.cells = Cells(self._n_cells_req, self.width, seed)
        self.net = Network(self.cells, int(round(self._init_n_tubules * area)), self._init_fragmentation, seed)
        self.painter = Painter(self.cells, self.net, seed)

    # ------------------------------------------------------------------------------------------
    # Devices and the state of the sample
    # ------------------------------------------------------------------------------------------

    def apply_drug(self, drug_name: str, onset_rate: float | None = None) -> None:
        """Start an uncoupler or an inhibitor (cccp, fccp, oligomycin, rotenone)."""
        name = drug_name.lower()
        if name not in DRUGS:
            raise ValueError(f"Unknown drug: {drug_name}. Available: {list(DRUGS)}")
        self._drug_name, self._drug_active, self._drug_washing_out = name, True, False
        self._drug_target = DRUGS[name]["psi"]
        self._drug_rate = DRUGS[name]["onset"] if onset_rate is None else float(onset_rate)

    def remove_drug(self, washout_rate: float | None = None) -> None:
        """Wash the drug out: the potential comes back and the network re-fuses."""
        if not self._drug_active:
            return
        self._drug_washing_out = True
        self._drug_target = 1.0
        # Relief from the stress leaves the cell in a fusion-dominant state for a while
        self._hyperfuse = max(self._hyperfuse, self._drug_strength)
        profile = DRUGS.get(self._drug_name, {})
        self._drug_rate = profile.get("washout", 0.06) if washout_rate is None else float(washout_rate)

    def _read_perfusion(self) -> None:
        perf = self.state_devices.get("Perfusion")
        label = (perf.get("label") or perf.get("Label") or "Off") if isinstance(perf, dict) else "Off"
        self._fixed_sample = label == "Fix"
        # Only a turn of the tap changes what is in the bath, so a drug applied from a script
        # is not washed off by a perfusion device that has been sitting at "Off" all along
        if label == self._perfusion_label:
            return
        self._perfusion_label = label
        if label == "Drug":
            if not self._drug_active or self._drug_washing_out or self._drug_name != "cccp":
                self.apply_drug("cccp")
        elif label == "Drug_B":
            if not self._drug_active or self._drug_washing_out or self._drug_name != "oligomycin":
                self.apply_drug("oligomycin")
        elif self._drug_active and not self._drug_washing_out:
            self.remove_drug(washout_rate=0.085 if label == "Wash" else None)

    def _update_drug(self, dt: float) -> None:
        """Potential follows the drug exponentially; the shape of the network follows the potential."""
        was = self._psi
        if self._drug_active:
            self._psi += (self._drug_target - self._psi) * (1.0 - math.exp(-self._drug_rate * dt))
            if self._drug_washing_out and self._psi > 0.995:
                self._psi, self._drug_active = 1.0, False
                self._drug_name, self._drug_washing_out = None, False
        profile = DRUGS.get(self._drug_name or "", DRUGS["cccp"])
        # How far the drug has taken hold: 0 before it arrives, 1 when the potential has settled
        self._drug_strength = float(np.clip((1.0 - self._psi) / max(1.0 - profile["psi"], 0.05), 0.0, 1.0))
        if not self._drug_active:
            self._drug_strength *= 0.0 if self._psi > 0.995 else self._drug_strength
        self._hyperfuse *= math.exp(-dt / 40.0)
        q = self._drug_strength
        psi = float(self._psi)
        knit = self._hyperfuse * psi
        # TMRM is Nernstian: without a potential it equilibrates with the medium and leaves the cell,
        # and the dye the matrix lets go of lights up the cytosol on the way out
        goal = 0.12 + 0.88 * psi
        tau = 13.0 if goal > self._tmrm_cell else 26.0   # re-uptake follows the potential, loss is slower
        self._tmrm_cell += (goal - self._tmrm_cell) * (1.0 - math.exp(-dt / tau))
        self._tmrm_pulse = self._tmrm_pulse * math.exp(-dt / 10.0) + 3.0 * max(was - psi, 0.0)
        env = self.net.env
        env[:] = ENV_REST
        env[E_PSI] = psi
        env[E_MOVE] = (0.25 + 0.75 * psi) * self._temp_q10_factor()
        env[E_FIS] = (self.fission_rate / max(self._base_fission_rate, 1e-6)
                      * (1.0 + 16.0 * q * profile["break"]) * max(1.0 - 0.75 * knit, 0.1))
        env[E_FUS] = (self.fusion_rate / max(self._base_fusion_rate, 1e-6)
                      * max(1.0 - 1.25 * q, 0.0) * (1.0 + 2.5 * knit))
        env[E_SHORT] = 1.0 - (1.0 - profile["short"]) * q
        env[E_CURL] = profile["curl"] * max(q - 0.25, 0.0) / 0.75
        env[E_BREAK] = q * profile["break"]
        env[E_MASS] = 0.40 + 0.60 * env[E_SHORT]   # shorter mitochondria need fewer nodes to draw
        env[E_FIS] *= self._temp_q10_factor()
        env[E_FUS] *= self._temp_q10_factor()

    # ------------------------------------------------------------------------------------------
    # Time
    # ------------------------------------------------------------------------------------------

    def step(self, dt: float | None = None) -> None:
        """Advance by ``dt`` seconds; the outcome per unit time does not depend on the step size."""
        dt = float((self.fixed_dt or self.default_step_dt) if dt is None else dt)
        self._accumulate_z_drift(dt)
        self._read_perfusion()
        if self._fixed_sample or dt <= 0.0:
            return
        self._step_count += 1
        self._time += dt
        self._update_drug(dt)
        for name, x, y, cell in self.net.step(dt, longest=min(SUBSTEP, max(dt, 1e-3))):
            self._counts[name] += 1
            if name in ("fission", "fusion"):
                self._event_log.append((self._time, name, {"position": [x, y], "cell_id": cell}))
        if len(self._event_log) > 4000:
            del self._event_log[:2000]
        self.cells.advance(dt)
        if not getattr(self, "_in_catchup", False):
            rate = 0.0045 * float(self._active_modality_profile().get("bleach_rate_mult", 1.0))
            self._bleach = max(0.62, self._bleach * math.exp(-rate * dt))
        self._version += 1
        self._cache.clear()
        self._tx_cache.clear()

    def step_autonomous(self, dt: float = 1.0) -> None:
        self.step(self.fixed_dt if self.fixed_dt > 0 else dt)

    def fast_forward(self, lag: float) -> None:
        """Catch up a well that nobody watched, at bounded cost and without losing the clock."""
        lag = float(lag)
        if lag <= 0.0:
            return
        was, fixed = getattr(self, "_in_catchup", False), self.fixed_dt
        self._in_catchup, self.fixed_dt = True, 0.0
        start = self._time
        try:
            shown = min(lag, CATCHUP)
            for _ in range(int(math.ceil(shown / 2.0))):
                self.step(shown / math.ceil(shown / 2.0))
        finally:
            self.fixed_dt, self._in_catchup = fixed, was
        self._time = start + lag

    # ------------------------------------------------------------------------------------------
    # Optics
    # ------------------------------------------------------------------------------------------

    def _view(self) -> View:
        # Not snapped to whole world pixels: the stage can creep by a fraction of a pixel
        vb = self._viewport_bounds(snap_int=False)
        return View(vb.x0, vb.y0, vb.scale, vb.out_h, vb.out_w)

    def _focus_um(self) -> float:
        """Focus relative to the glass, in micrometres of the sample."""
        return float(np.clip(self.focal_plane - self.tissue_z, -14.0, 14.0)) * 0.5

    def _optics(self, v: View) -> dict:
        """How the objective and the modality shape the image."""
        mod = self._active_modality_profile()
        name = (self.state_devices.get("Modality") or {}).get("label", "confocal")
        sectioning = {"widefield_scout": 26.0, "confocal": 7.0, "sted_burst": 4.5}.get(name, 9.0)
        haze = {"widefield_scout": 0.30, "confocal": 0.10, "sted_burst": 0.03}.get(name, 0.10)
        psf = float(mod.get("psf_sigma_mult", 1.0)) * self._active_sted_factor()
        # Diffraction limit of a 1.4 NA objective, in camera pixels: 0.19 um FWHM across the
        # field, so a zoomed-in view is as soft as the real one and nothing is super-resolved
        return {"psf": max(0.55, 0.47 * v.s) * psf, "section": sectioning, "haze": haze,
                "spread": 1.0 if name != "widefield_scout" else 1.25}

    def _active_sted_factor(self) -> float:
        sat = self._active_sted_saturation()
        name = (self.state_devices.get("Modality") or {}).get("label", "")
        mult = 1.0 / math.sqrt(1.0 + sat * 80.0) if sat > 0.0 else 1.0
        return mult * (0.40 if name == "sted_burst" else 1.0)

    def _view_key(self) -> tuple:
        return self._view().key + (self._version, round(self._focus_um(), 3),
                                   (self.state_devices.get("Modality") or {}).get("label", ""))

    def _fluorescence(self, mode: int) -> np.ndarray:
        """Photon field of a fluorescence channel, on the camera's dark pedestal."""
        v = self._view()
        if mode == 1:
            sig = self.painter.dapi(v, self._focus_um()) * GAIN_DAPI
        else:
            leak = self._tmrm_cell + 2.0 * self._tmrm_pulse
            mt, tm = self.painter.mitochondria(v, self._focus_um(), leak, self._optics(v))
            # The potential of each single mitochondrion already sets how much TMRM it holds
            sig = (mt * GAIN_MT if mode == 2 else tm * GAIN_TM) * self._bleach
        return _shoulder(PEDESTAL + sig)

    def _render_transmitted_fields(self) -> OpticalPathField:
        key = self._view_key()
        got = self._tx_cache.get(key)
        if got is not None:
            return got
        v = self._view()
        opd, absorb, scatter = self.painter.optical_path(v, self._focus_um())
        if len(self._tx_cache) > 6:
            self._tx_cache.clear()
        out = self._tx_cache[key] = OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=v.s)
        return out

    def _transmitted(self) -> np.ndarray:
        """Phase contrast (or whatever the condenser is set to) through the shared optics engine."""
        cond = self.state_devices.get("Condenser") or {}
        modality = cond.get("label") or cond.get("Label") or self._default_transmitted_modality
        frame = self._get_transmitted_engine().render(
            self._render_transmitted_fields(), modality=modality,
            # the engine turns defocus into the contrast reversal of phase contrast; the painter
            # has already decided which objects are sharp
            defocus_um=self._focus_um(), dic_angle_deg=float(cond.get("dic_angle", 45.0)),
            bg_level=self._transmitted_bg_level, noise_std=0.0)
        return np.clip(frame, 0, 255).astype(np.uint8)

    def _sensor(self, img: np.ndarray) -> np.ndarray:
        """Dirt on the camera window and a few hot pixels: fixed to the sensor, not to the sample."""
        h, w = img.shape[:2]
        got = self._dust
        if got is None or got[0] != (h, w):
            rng = np.random.default_rng(self._seed + 991)
            # The lamp does not light the field evenly, and the gradient belongs to the optics
            yy, xx = (np.mgrid[:h, :w] / max(h, w)).astype(np.float32)
            ax, ay = rng.uniform(-0.16, 0.16, 2)
            dust = (1.0 + ax * (xx - 0.5) + ay * (yy - 0.5)
                    - 0.10 * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2)).astype(np.float32)
            for _ in range(rng.integers(3, 7)):
                x, y = rng.uniform(0, w), rng.uniform(0, h)
                r = rng.uniform(0.012, 0.045) * max(h, w)
                yy, xx = np.ogrid[:h, :w]
                d = ((xx - x) ** 2 + (yy - y) ** 2) / (r * r)
                dust -= rng.uniform(0.05, 0.16) * np.exp(-d * 1.6).astype(np.float32) * (1.0 + 0.5 * np.cos(4.0 * d))
            hot = np.zeros((h, w), np.float32)
            for _ in range(int(h * w / 42000)):
                hot[rng.integers(0, h), rng.integers(0, w)] = rng.uniform(40, 190)
            self._dust = ((h, w), np.clip(dust, 0.7, 1.12), hot)
            got = self._dust
        return np.clip(img.astype(np.float32) * got[1] + got[2], 0, 255).astype(np.uint8)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        if mode in self._extra_channels:
            self._direct_vp = False
            return self._extra_channels[mode]["image"].copy()
        self._direct_vp = True
        key = (mode,) + self._view_key()
        got = self._cache.get(key)
        if got is None:
            got = self._sensor(self._transmitted() if mode == 0 else self._fluorescence(mode))
            if len(self._cache) > 10:
                self._cache.clear()
            self._cache[key] = got
        return got

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Nothing to crop: the renderer draws the viewport itself."""
        if self._direct_vp and full.shape[:2] == (self.viewport_height, self.viewport_width):
            return full
        return super()._crop_fov(full)

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Defocus is part of the image formation, not a blur on top of it."""
        return img

    def _effective_modular_defocus_um(self) -> float:
        return 0.0

    def _apply_exposure(self, viewport, exposure, intensity):
        scale = min(float(intensity) * 0.02 * float(exposure), 2.2)
        if abs(scale - 1.0) < 1e-6:
            return viewport
        return _shoulder(viewport.astype(np.float32) * scale)

    def _spectral_state_key(self) -> tuple:
        return super()._spectral_state_key() + (self._version, round(self._psi, 4))

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        if mode_id in (1, 2, 3):
            saved = self.mode
            try:
                self.mode = mode_id
                out = self._fluorescence(mode_id).astype(np.float32)
            finally:
                self.mode = saved
            return np.maximum(out - np.float32(PEDESTAL), np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    def _get_pad_bg(self) -> int:
        return int(self._transmitted_bg_level) if self.mode == 0 else 0

    # ------------------------------------------------------------------------------------------
    # What the sample really is
    # ------------------------------------------------------------------------------------------

    def _measure(self) -> dict:
        net = self.net
        parts = net.mitochondria()
        f, g = net.f, net.g
        lengths, nodes = [], 0
        for p in parts:
            nodes += len(p)
            if len(p) == 1:
                lengths.append(2.0 * float(f[p[0], R]))
                continue
            seen, total = set(), 0.0
            for a in p:
                for b in net.nb[a]:
                    if b >= 0 and (b, a) not in seen:
                        seen.add((a, b))
                        total += math.hypot(f[b, X] - f[a, X], f[b, Y] - f[a, Y])
            lengths.append(total + 2.0 * float(f[p[0], R]))
        inside = [c for c in range(len(self.cells.bodies)) if self.cells.bodies[c].full]
        return {
            "n": len(parts),
            "nodes": nodes,
            "lengths": np.array(lengths) if lengths else np.zeros(1),
            "sizes": np.array([len(p) for p in parts]) if parts else np.zeros(1),
            "n_cells": len(inside),
            "n_cells_total": len(self.cells.bodies),
        }

    def get_network_state(self) -> dict:
        """Shape of the network as a morphometric summary."""
        m = self._measure()
        return {
            "n_cells": m["n_cells"],
            "n_fragments": m["n"],
            "mean_length": round(float(m["sizes"].mean()), 2),
            "mean_length_um": round(float(m["lengths"].mean()) / UM, 2),
            "total_nodes": m["nodes"],
            "fragmentation_index": round(float((m["sizes"] <= 3).mean()), 3),
            "membrane_potential": round(float(self._psi), 3),
            "drug_active": self._drug_active,
            "drug_name": self._drug_name,
            "washing_out": self._drug_washing_out,
        }

    def get_ground_truth(self) -> dict:
        """Everything a student's algorithm should be able to recover from the image."""
        m = self._measure()
        gt = {
            "n_cells": m["n_cells"],
            "n_cells_total": m["n_cells_total"],
            "n_tubules": m["n"],
            "n_mitochondria": m["n"],
            "total_network_length_px": round(float(m["lengths"].sum()), 1),
            "total_network_length_um": round(float(m["lengths"].sum()) / UM, 1),
            "mean_tubule_length_px": round(float(m["lengths"].mean()), 1),
            "mean_tubule_length_um": round(float(m["lengths"].mean()) / UM, 2),
            "fragmentation_ratio": round(float((m["sizes"] <= 3).mean()), 3),
            "n_fission_events": self._counts["fission"],
            "n_fusion_events": self._counts["fusion"],
            "n_tubulation_events": self._counts["tubulation"],
            "n_flicker_events": self._counts["depolarization"],
            "event_log": self._event_log.copy(),
            "time": self._time,
            "membrane_potential": round(float(self._psi), 3),
            "mean_single_potential": round(float(np.mean(self.net.f[: self.net.n, P][self.net.g[: self.net.n, KIND] == MITO])), 3),
            "cells": self.get_cell_ground_truth(),
            "pixel_size_um": round(1.0 / UM, 4),
        }
        if self._drug_name:
            gt["drug"] = {
                "name": self._drug_name,
                "membrane_potential": round(float(self._psi), 3),
                "strength": round(float(self._drug_strength), 3),
                "fission_rate": round(float(self.fission_rate * self.net.env[E_FIS]), 4),
                "fusion_rate": round(float(self.fusion_rate * self.net.env[E_FUS]), 4),
                "washing_out": self._drug_washing_out,
            }
        return gt

    def get_cell_ground_truth(self) -> list[dict]:
        """Outline, nucleus and mitochondrial load of every cell in the field."""
        net, out = self.net, []
        n = net.n
        is_mito = net.g[:n, KIND] == MITO
        for i, b in enumerate(self.cells.bodies):
            cx, cy, ang = b.nuc_pose
            mine = is_mito & (net.g[:n, CELLID] == i)
            out.append({
                "id": i,
                "complete": bool(b.full),
                "cx": round(float(b.centre[0]), 1),
                "cy": round(float(b.centre[1]), 1),
                "nucleus": {"cx": round(cx, 1), "cy": round(cy, 1),
                            "a": round(float(b.nuc_a), 1), "b": round(float(b.nuc_b), 1),
                            "angle_deg": round(math.degrees(ang) % 180.0, 1)},
                "outline": np.round(b.outline, 1).tolist(),
                "n_mito_nodes": int(mine.sum()),
            })
        return out

    def get_cell_mask(self) -> np.ndarray:
        """Label image of the cells over the current field of view (0 = bare glass)."""
        v = self._view()
        from .cells import fill
        out = np.zeros((v.h, v.w), np.int32)
        for i, b in enumerate(self.cells.bodies):
            m = np.zeros((v.h, v.w), np.uint8)
            fill(m, b.outline, v.x0, v.y0, v.s)
            out[m > 127] = i + 1
        return out

    def get_mito_mask(self) -> np.ndarray:
        """Label image of the mitochondria over the current field of view (0 = none).

        Every connected mitochondrion gets its own label, so a student can compare a
        segmentation of the MitoTracker channel against the truth.
        """
        v = self._view()
        net = self.net
        out = np.zeros((v.h, v.w), np.int32)
        for label, part in enumerate(net.mitochondria(), start=1):
            for a in part:
                x, y, r = (net.f[a, X] - v.x0) * v.s, (net.f[a, Y] - v.y0) * v.s, max(net.f[a, R] * v.s, 0.6)
                for b in net.nb[a]:
                    if b >= 0 and b > a:
                        q = ((net.f[b, X] - v.x0) * v.s, (net.f[b, Y] - v.y0) * v.s)
                        cv2.line(out, (int(round(x * 8)), int(round(y * 8))),
                                 (int(round(q[0] * 8)), int(round(q[1] * 8))), label,
                                 max(1, int(round(2 * r))), shift=3)
                cv2.circle(out, (int(round(x * 8)), int(round(y * 8))), max(1, int(round(r * 8))), label, -1, shift=3)
        return out

    # ------------------------------------------------------------------------------------------

    @property
    def _tubules(self) -> list[dict]:
        """Every mitochondrion as a polyline with its dye load, for readers that want the geometry."""
        net, out = self.net, []
        for part in net.mitochondria():
            pts = [(float(net.f[i, X]), float(net.f[i, Y])) for i in part]
            out.append({"alive": True,
                        "brightness": float(np.mean(net.f[part, C])) * self._bleach,
                        "points": pts,
                        "cell_id": int(net.g[part[0], CELLID])})
        return out

    def add_channel(self, name, image, mode_id):
        self._extra_channels[mode_id] = {"name": name, "image": image}

    def reset(self, seed: int | None = None):
        super().reset(seed)
        if seed is not None:
            self._seed = int(seed)
            self._build(seed)
        self._time = 0.0
        self._step_count = 0
        self._event_log = []
        self._counts = dict.fromkeys(self._counts, 0)
        self._psi, self._bleach = 1.0, 1.0
        self._drug_active = self._drug_washing_out = self._fixed_sample = False
        self._perfusion_label = "Off"
        self._drug_name, self._drug_strength, self._hyperfuse = None, 0.0, 0.0
        self._tmrm_cell, self._tmrm_pulse = 1.0, 0.0
        self.fission_rate, self.fusion_rate = self._base_fission_rate, self._base_fusion_rate
        self._version += 1
        self._cache.clear()
        self._tx_cache.clear()
