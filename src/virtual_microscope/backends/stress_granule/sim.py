"""StressGranuleSim: living G3BP1-GFP cells whose cytosol condenses into stress granules.

Three layers with one direction of dependence:

* :mod:`.cells` moves the cells (outline, nucleus, organelles),
* :mod:`.granules` lets G3BP1 condense, fuse and dissolve inside them,
* :mod:`.render` turns the state of both, plus :mod:`.dirt`, into an image of the current view.

Images are drawn directly at camera resolution for whatever the objective sees, so 100x is as
sharp as 10x and only visible cells cost time.  Drawing never changes the state.

Channels: 0 phase contrast, 1 DAPI, 2 membrane (mScarlet3), 3 G3BP1-GFP ("granule").
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.backends.stress_granule import render as rd
from virtual_microscope.backends.stress_granule.cells import (
    AREA, CX, CY, GRID, NG, NRX, NRY, NX, NY, PERIM, SUBSTEP, WIN, Culture, depth_map,
)
from virtual_microscope.backends.stress_granule.dirt import Dirt
from virtual_microscope.backends.stress_granule.granules import (
    G_AGE, G_ID, G_ON, G_R, G_X, G_Y, Granules,
)
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

PHASE, DAPI, MEMBRANE, GRANULE = 0, 1, 2, 3
HEAT_SHOCK = 42.0          # deg C from which heat alone is a full stress
GFP_GAIN = 21.0            # grey levels per um of cytosol at typical expression, 50 ms
CONDENSED = 50.0           # extra grey levels per um of condensate
MAX_CATCH_UP = 16.0        # longest stretch simulated in full when a dish has been out of view (s)


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def wide_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur; large ones are computed on a reduced image."""
    f = 1
    while sigma / f > 6.0 and f < 16:
        f *= 2
    if f == 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape
    small = cv2.resize(img, (w // f, h // f), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / f, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR if f < 4 else cv2.INTER_CUBIC)


class StressGranuleSim(SimBase):
    """Spread U2OS-like cells with a G3BP1-GFP stress granule reporter.

    Granules assemble on

    * chemical stress: ``Perfusion`` Drug / Drug_B or ``Fluidics`` drug_A / drug_B,
    * heat shock: ``Temperature`` of 42 deg C and more,
    * local optogenetic stress: a pattern on the ``SLM``,
    * ``set_stress_granule_active(True)``,

    and dissolve when the stress ends.  Now and then a cell that expresses a lot of reporter
    assembles a few granules by itself, as such cells do.
    """

    continuous = True
    supports_transmitted = True
    wellplate_supported = True
    wellplate_tiling = "toroidal"

    def __init__(self, n_cells: int = 40, width: int = 512, height: int = 512, seed: int = 42,
                 viewport_width: int = 512, viewport_height: int = 512, internal_scale: int = 4,
                 foci_radius_range=(2.0, 4.0), max_foci_per_cell: int = 36, formation_rate: float = 0.42,
                 dissolution_rate: float = 0.09, heterogeneity: float = 0.32):
        super().__init__(
            width=width, height=height, viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale,
            mode_map={("Open", "WHITE"): PHASE, ("SCFP2(434/474)", "UV"): DAPI,
                      ("mScarlet3(569/592)", "GREEN"): MEMBRANE},
        )
        self.seed = int(seed)
        self.n_cells = n = max(int(n_cells), 1)
        self._extra_channels[GRANULE] = {
            "name": "granule", "image": None, "filter": "TagGFP2(483/506)", "led": "BLUE"}
        self._sample_fluorophores = [
            SampleFluorophore("dapi", DAPI, "DAPI", relative_brightness=1.45),
            SampleFluorophore("membrane", MEMBRANE, "mScarlet3", relative_brightness=1.0),
            SampleFluorophore("g3bp1", GRANULE, "EGFP", relative_brightness=1.15),
        ]

        self.culture = Culture(n, width, height, seed)
        self.granules = Granules(
            n, max_per_cell=max_foci_per_cell, radius_range=foci_radius_range, formation=formation_rate,
            dissolution=dissolution_rate, heterogeneity=heterogeneity, seed=seed)
        self.dirt = Dirt(width, height, seed)
        self.churn = rd.Churn(seed)

        rng = np.random.default_rng(self.seed * 15485863 + 3)
        self.alive = np.ones(n, bool)
        self.expression = np.clip(rng.lognormal(0.0, 0.36, n), 0.36, 2.1)       # of the GFP reporter
        self._dna = np.clip(rng.lognormal(0.0, 0.16, n), 0.7, 1.5)              # DAPI brightness
        self._label = np.clip(rng.lognormal(0.0, 0.24, n), 0.55, 1.7)           # membrane label
        self._lag = np.exp(rng.normal(0.0, 0.30, n))                            # signalling is not synchronous
        self._chromatin = rng.random(n)

        # Stress response: reagent reaching the cell -> signalling -> solubility of G3BP1
        self._manual_stress = False
        self._stress_active = False
        self._dose = np.zeros(n)
        self._stress = np.zeros(n)
        self._rate = 1.0                   # temperature dependence of everything that moves
        self._fixed = 0.0                  # progress of chemical fixation
        self._flow = 0.0
        self._fluidics_fixed = False
        self._fluidics_target_label = "buffer"
        self._fluidics_arrived_at = 0.0

        # Spontaneous granules: one pulse of (start, end, strength) per cell
        self._pulse = np.zeros((n, 3))
        self._pulse[:, :2] = -1.0
        self._next_pulse = 2.5
        self._adapted = 0.0                # cells that have just been stressed do not respond again at once
        self._pulse_rng = np.random.default_rng(self.seed * 97 + 41)

        self._stim_mask = None
        self._light_view: tuple | None = None
        self._light = np.ones((n, WIN, WIN), np.float32)
        self._lit = np.zeros(n)
        self._light_time = -1.0

        self.frame_count = 0
        self._moved = (np.zeros((n, 2)), np.zeros((n, 2)))
        # Reporter kinetics run as hooks after the cells have moved, once per internal time step
        self._step_hooks = [self._advance_granules]
        self._cell_cache: tuple | None = None
        self._acc = np.zeros((0, 0), np.float32)      # scratch image in which droplets merge

        # Everything but resolution, bleaching and modality is done here in floating point
        for m in range(4):
            self._pipeline[m] = OpticalPipeline(psf_sigma=0.55 if m == PHASE else 0.85, rng_seed=seed + m)
        self._register_modality_profiles({
            "widefield_scout": {"psf_sigma_mult": 1.0, "exposure_ceiling_ms": 200, "bleach_rate_mult": 0.3},
            "confocal": {"psf_sigma_mult": 0.7, "exposure_ceiling_ms": 500, "bleach_rate_mult": 1.0, "haze": 0.15},
            "sted_burst": {"psf_sigma_mult": 0.25, "exposure_ceiling_ms": 50, "bleach_rate_mult": 8.0, "haze": 0.1,
                           "channels_allowed": ["mScarlet3(569/592)"]},
        })
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 132.0
        self._spectral_vignette_strength = 0.0        # already part of the fields
        self._fluo_bg_floor = 2.0

        for m in range(4):                             # load the compiled kernels before the first snap
            self._render_view(m, 0.0, 0.0, 1.0, 32, 32)

    # ── environment ──────────────────────────────────────────────────────────

    def _device(self, name: str) -> tuple[str, str]:
        d = self.state_devices.get(name)
        if not isinstance(d, dict):
            return "", ""
        return str(d.get("label", d.get("Label", ""))), str(d.get("state", ""))

    def _sync_devices(self) -> float:
        """Read the devices.  Returns how strongly the whole dish is being stressed (0..1)."""
        label, _ = self._device("Fluidics")
        label = label or "buffer"
        if label == "fix":
            self._fluidics_fixed = True
        elif label != self._fluidics_target_label:
            self._fluidics_target_label = label
            self._fluidics_arrived_at = self._time + 5.0      # dead volume of the tubing
        arrived = self._time >= self._fluidics_arrived_at
        drug = label in ("drug_A", "drug_B") and arrived
        label, state = self._device("Perfusion")
        drug = drug or state in ("4", "5") or label in ("Drug", "Drug_B")
        if state == "8" or label == "Fix":
            self._fluidics_fixed = True
        self._flow_goal = {"1": 0.5, "2": 1.0, "3": 2.0}.get(state, 1.0 if state not in ("", "0") else 0.0)
        heat = float(_smooth((self._get_temperature() - (HEAT_SHOCK - 2.0)) / 2.0))
        everywhere = 1.0 if (drug or self._manual_stress) else heat
        self._stress_active = bool(everywhere >= 0.999)
        return everywhere

    def _rate_at(self, temp: float) -> float:
        """Speed of movement and exchange: nearly arrested in the cold, gently rising up to 42 deg C."""
        return float(np.interp(temp, (0.0, 4.0, 10.0, 20.0, 30.0, 37.0, 42.0, 50.0),
                               (0.02, 0.05, 0.25, 0.85, 0.95, 1.0, 1.1, 0.8)))

    def set_stress_granule_active(self, active: bool) -> None:
        """Switch global stress on or off from code, independent of the devices."""
        self._manual_stress = bool(active)
        self._stress_active = self._sync_devices() >= 0.999

    def _handle_mask(self, mask) -> None:
        """Remember an SLM pattern together with the part of the dish it falls on."""
        bridge = getattr(self, "_rig_bridge", None)
        own = getattr(bridge, "_current_slm_mask", None)
        if own is not None:                       # the pattern as projected, not resampled to the world
            mask = own
        self._stim_mask = mask
        if mask is None or not np.any(mask):
            if self._light_view is not None:
                self._light_time = -1.0
            self._light_view = None
            return
        x0, y0, sc = self._view()
        m = (np.asarray(mask) > 0).astype(np.float32)
        if m.ndim == 3:
            m = m.max(-1)
        view = (cv2.resize(m, (256, 256), interpolation=cv2.INTER_AREA), x0, y0, self.viewport_width / sc)
        old = self._light_view
        if old is None or old[1:] != view[1:] or not np.array_equal(old[0], view[0]):
            self._light_time = -1.0
        self._light_view = view

    def _update_light(self, everywhere: float) -> None:
        """Dose of stress light per cell and where in the cell it falls."""
        if self._light_time >= 0.0 and self._time - self._light_time < 1.0:
            return
        self._light_time = self._time
        if self._light_view is None:
            self._lit[:] = 0.0
            self._light[:] = 1.0
            return
        m, x0, y0, fov = self._light_view
        c = self.culture
        gx = (c.ox[:, None] + GRID * np.arange(WIN) - x0) % self.width
        gy = (c.oy[:, None] + GRID * np.arange(WIN) - y0) % self.height
        ix, iy = (gx / fov * 256).astype(int), (gy / fov * 256).astype(int)
        lit = m[np.minimum(iy, 255)[:, :, None], np.minimum(ix, 255)[:, None, :]]
        lit = lit * ((gy < fov)[:, :, None] & (gx < fov)[:, None, :])
        body = c.inside > 0.05
        self._lit = (lit * body).sum((1, 2)) / np.maximum(body.sum((1, 2)), 1)
        # Local activation stays local, but the signal leaks a little through the cytoplasm
        self._light = np.maximum(lit, max(everywhere, 0.12)).astype(np.float32)

    def _spontaneous(self, h: float, calm: bool) -> np.ndarray:
        """Self-inflicted stress of cells that overexpress the reporter (0..1 per cell)."""
        t = self._time
        self._adapted += (0.0 if calm else 1.0 - self._adapted) * (1.0 - math.exp(-h / 2.0))
        if calm:
            self._adapted *= math.exp(-h / 60.0)
        if t >= self._next_pulse:
            first = self._next_pulse < 3.0
            self._next_pulse += 9.0 + 14.0 * self._pulse_rng.random()
            w = _smooth((self.expression - 0.9) / 0.5) * (self._pulse[:, 1] < t - 10.0)
            if first:                      # the first one happens where a student looks first
                x0, y0, sc = self._view()
                half = 0.5 * self.viewport_width / sc
                d = self.culture.nuc[:, NX:NY + 1] - (x0 + half, y0 + half)
                d -= np.round(d / (self.width, self.height)) * (self.width, self.height)
                w = np.exp(-(d ** 2).sum(1) / (2.0 * 55.0 ** 2)) * np.maximum(w, 0.05)
            if w.sum() > 0.0 and self._adapted < 0.2:
                c = int(self._pulse_rng.choice(self.n_cells, p=w / w.sum()))
                self._pulse[c] = t, t + 16.0 + 12.0 * self._pulse_rng.random(), 0.75 + 0.25 * self._pulse_rng.random()
        on = (self._pulse[:, 0] <= t) & (t < self._pulse[:, 1])
        return on * self._pulse[:, 2] * float(1.0 - _smooth(2.5 * self._adapted))

    # ── dynamics ─────────────────────────────────────────────────────────────

    def _advance_stress(self, h: float) -> None:
        everywhere = self._sync_devices()
        self._update_light(everywhere)
        self._rate += (self._rate_at(self._get_temperature()) - self._rate) * (1.0 - math.exp(-h / 2.0))
        self._flow += (self._flow_goal - self._flow) * (1.0 - math.exp(-h / 1.5))
        calm = everywhere < 0.05
        goal = np.maximum(everywhere, _smooth(self._lit / 0.15))
        goal = np.maximum(goal, self._spontaneous(h, calm))
        alive = 1.0 - self._fixed
        self._dose += (goal - self._dose) * (1.0 - math.exp(-h * alive / 1.6))
        response = _smooth(1.3 * self._dose)
        tau = np.where(response > self._stress, 3.8, 2.6) * self._lag
        self._stress += (response - self._stress) * (1.0 - np.exp(-h * alive / tau))

    def _advance_granules(self, h: float) -> None:
        """Step hook: the reporter follows the movement of its cell and condenses or dissolves."""
        self.granules.advance(h, self.culture, *self._moved, self._stress, self._light)

    def step(self, dt: float = 1.0) -> None:
        dt = float(dt)
        if dt <= 0.0:
            self._sync_devices()
            return
        n = max(1, int(math.ceil(dt / SUBSTEP - 1e-9)))
        h = dt / n
        for _ in range(n):
            self._advance_stress(h)
            if self._fluidics_fixed:
                self._fixed += (1.0 - self._fixed) * (1.0 - math.exp(-h / 1.5))
            go = self._rate * (1.0 - self._fixed)
            if go > 1e-3:
                # Cold and fixation slow down the clock of the cells.  Stress stops their
                # crawling and lets them pull in a little.
                self._moved = self.culture.advance(h * go, 1.0 - 0.55 * self._stress, 1.0 - 0.10 * self._stress)
                for hook in self._step_hooks:
                    hook(h * go)
                self.churn.step(h * go)
                shift = self.culture.wrap()
                if np.any(shift):
                    self.granules.g[..., G_X:G_Y + 1] += shift[:, None]
                if self.culture.time - self.culture.windows_time >= 0.499:
                    self.culture.refresh_windows()
            self.dirt.step(h, 1.0 + 3.0 * self._flow)
            self._accumulate_z_drift(h)
            self._time += h
        self.frame_count += 1
        self._cell_cache = None

    def fast_forward(self, dt: float) -> None:
        """Catch up after the dish was out of view: only the last stretch is simulated in detail."""
        skipped = max(float(dt) - MAX_CATCH_UP, 0.0)
        if skipped > 0.0:
            self._advance_stress(skipped)
            self._time += skipped
            self._next_pulse = max(self._next_pulse, self._time)
        self.step(float(dt) - skipped)

    # ── view ─────────────────────────────────────────────────────────────────

    def _view(self) -> tuple[float, float, float]:
        """Top-left corner of the field of view (world px) and output px per world px."""
        b = self._viewport_bounds(clamp=False)
        return b.x0, b.y0, b.scale

    def _visible(self, x0, y0, sc, w, h, margin: float = 4.0) -> list[tuple[int, float, float]]:
        """Cells with the periodic shift at which they touch the view."""
        P = self.culture.P
        lo, hi = P.min(1) - margin, P.max(1) + margin
        out = []
        for i in range(math.floor((x0 - self.width) / self.width), math.ceil((x0 + w / sc) / self.width) + 1):
            for j in range(math.floor((y0 - self.height) / self.height), math.ceil((y0 + h / sc) / self.height) + 1):
                sx, sy = i * self.width, j * self.height
                hit = ((hi[:, 0] + sx > x0) & (lo[:, 0] + sx < x0 + w / sc)
                       & (hi[:, 1] + sy > y0) & (lo[:, 1] + sy < y0 + h / sc))
                out += [(int(c), float(sx), float(sy)) for c in np.flatnonzero(hit)]
        return sorted(out)

    def _heights(self, ids: tuple[int, ...]):
        """Coarse thickness maps of the given cells (kept until the state changes)."""
        if self._cell_cache is None or self._cell_cache[0] != ids:
            c = self.culture
            q = np.array(ids, np.int64)
            ox, oy, near = c.windows(q)
            far = depth_map(near, 9.0)
            height = np.empty((len(q), WIN, WIN), np.float32)
            slope = np.empty_like(height)
            # A rounded-up cell is thicker
            swell = 1.0 + 0.12 * self._stress[q]
            rd.compose_heights(np.arange(len(q)), near, far, c.nuc[q], ox, oy, c.scale[q], swell, height, slope)
            self._cell_cache = (ids, {k: m for m, k in enumerate(ids)}, ox, oy, height, slope)
        return self._cell_cache[1:]

    def _focus(self) -> float:
        """Focal plane relative to the cells, as far as single organelles can tell (um)."""
        return float(np.clip(self.focal_plane - self.tissue_z, -1.6, 1.6))

    # ── images ───────────────────────────────────────────────────────────────

    def _render_view(self, mode: int, x0: float, y0: float, sc: float, w: int, h: int) -> np.ndarray:
        """Light in the image plane (float32, grey levels at 50 ms)."""
        if mode == PHASE:
            opd, _ = self._optical_path(x0, y0, sc, w, h)
            img = rd.phase_contrast(opd, sc, 0.0, wide_blur)
            img *= np.float32(self._transmitted_bg_level)
            img *= self.dirt.optics((h, w), True)
            return img

        c, seen = self.culture, self._visible(x0, y0, sc, w, h)
        out = np.zeros((h, w), np.float32)
        focus = self._focus()
        haze, wide = 0.0, 1.0
        if mode == DAPI:
            for i, sx, sy in seen:
                rd.draw_nucleus(DAPI, out, c.nuc[i], c.form[i], c.nucl[i], sx, sy, x0, y0, sc, focus,
                                112.0 * self._dna[i], *self.churn._base, self._chromatin[i])
            haze, floor, name = 0.16, 5.0, "dapi"
        else:
            self._draw_bodies(rd.GFP if mode == GRANULE else rd.MEMBRANE, out, seen, x0, y0, sc, focus)
            haze, floor, name = (0.17, 5.0, "gfp") if mode == GRANULE else (0.20, 6.0, "membrane")
        self.dirt.glow(out, x0, y0, sc, name)
        np.maximum(out, 0.0, out=out)
        # Widefield: light from above and below the focal plane spreads over the surroundings
        haze *= self._active_modality_profile().get("haze", 1.0)
        out = cv2.addWeighted(out, 1.0 - 0.6 * haze, wide_blur(out, 13.0 * sc), haze, floor)
        out *= self.dirt.optics((h, w), False)
        # Bright granules approach the top of the display range instead of hitting it
        hot = out > 150.0
        out[hot] = 150.0 + 95.0 * (1.0 - np.exp(-(out[hot] - 150.0) / 95.0))
        return out

    def _draw_bodies(self, kind: int, out, seen, x0, y0, sc, focus) -> None:
        """Cytosol, membranes and optical path of all visible cells, with what is inside them."""
        c, h, w = self.culture, out.shape[0], out.shape[1]
        slot, ox, oy, height, slope = self._heights(tuple(sorted({i for i, _, _ in seen}))) if seen else ({}, 0, 0, 0, 0)
        lump = self.churn.view(1, x0, y0, sc, w, h)
        fine = self.churn.view(0, x0, y0, sc, w, h)
        sd = np.empty((h, w), np.float32)
        act = np.empty((h, w), np.float32)
        box = np.zeros(4, np.int64)
        sub = 2 if sc < 1.5 else (4 if sc < 5 else 8)
        for i, sx, sy in seen:
            k = slot[i]
            edge = np.where(c.fold[i] < 0.0, -1.0, c.act[i] * (1.0 - 0.75 * c.touch[i]))
            q, b = rd.smooth_outline(c.P[i], edge, sub)
            q += (sx, sy)
            rd.raster_outline(q, b, x0, y0, sc, sd, act, box)
            nuc = c.nuc[i].copy()
            nuc[NX] += sx
            nuc[NY] += sy
            if kind == rd.GFP:
                gain = GFP_GAIN * self.expression[i] * self.granules.pool[i]
            else:
                gain = 28.0 * self._label[i] if kind == rd.MEMBRANE else 1.0
            rd.shade_cell(kind, out, sd, act, box, height[k], slope[k], ox[k] + sx, oy[k] + sy, x0, y0, sc,
                          lump, fine, nuc, c.form[i], gain)
            if kind == rd.MEMBRANE:
                rd.draw_endosomes(out, c.org[i], sx, sy, x0, y0, sc, focus, gain)
                rd.draw_fibres(out, c.fib[i], c.P[i], sx, sy, x0, y0, sc, 1.1 * gain)
            else:
                rd.draw_organelles(kind, out, c.org[i], sx, sy, x0, y0, sc, focus, gain)
                rd.draw_fibres(out, c.fib[i], c.P[i], sx, sy, x0, y0, sc, 0.22 * gain if kind == rd.GFP else 0.10)
            if kind == rd.PHASE:
                rd.draw_nucleus(rd.PHASE, out, c.nuc[i], c.form[i], c.nucl[i], sx, sy, x0, y0, sc, focus,
                                1.0, *self.churn._base, 0.0)
            if kind != rd.MEMBRANE:
                self._draw_granules(kind, out, i, sx, sy, x0, y0, sc, focus)

    def _draw_granules(self, kind, out, i, sx, sy, x0, y0, sc, focus) -> None:
        g = self.granules.g[i]
        if not g[:, G_ON].any():
            return
        if self._acc.shape != out.shape:
            self._acc = np.zeros_like(out)
        h, w = out.shape
        box = np.array([w, 0, h, 0], np.int64)
        gain = CONDENSED * (0.45 + 0.55 * self.expression[i]) if kind == rd.GFP else 0.055
        rd.draw_granules(self._acc, g, sx, sy, x0, y0, sc, focus, 1.0, rd.SPHERE, box)
        rd.add_granules(out, self._acc, box, gain)
        if box[1] > box[0] and box[3] > box[2]:
            self._acc[box[2]:box[3], box[0]:box[1]] = 0.0

    def _optical_path(self, x0, y0, sc, w, h) -> tuple[np.ndarray, np.ndarray]:
        """Optical path of the sample and, separately, of what is not a living cell (rad)."""
        opd = np.zeros((h, w), np.float32)
        self._draw_bodies(rd.PHASE, opd, self._visible(x0, y0, sc, w, h), x0, y0, sc, self._focus())
        junk = np.zeros((h, w), np.float32)
        self.dirt.optical_path(junk, x0, y0, sc)
        return opd + junk, junk

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Sample properties for the condenser optics of a modular rig."""
        x0, y0, sc = self._view()
        w, h = self.viewport_width, self.viewport_height
        opd, junk = self._optical_path(x0, y0, sc, w, h)
        detail = np.abs(opd - wide_blur(opd, 1.6 * sc))
        shade = -np.log(self.dirt.optics((h, w), True))
        return OpticalPathField(opd=opd, absorb=0.035 * np.maximum(opd, 0.0) + 0.22 * np.abs(junk) + shade,
                                scatter=1.1 * detail + 0.35 * np.abs(junk), scale=sc)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        x0, y0, sc = self._view()
        return self._render_view(int(mode), x0, y0, sc, self.viewport_width, self.viewport_height)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        return full                        # images are drawn for the view in the first place

    def _apply_exposure(self, viewport, exposure, intensity) -> np.ndarray:
        if self.mode != PHASE:
            ceiling = self._active_modality_profile().get("exposure_ceiling_ms", float("inf"))
            exposure = min(exposure, ceiling)
        self._photons = float(np.clip(exposure / 50.0, 0.05, 4.0))
        return np.asarray(viewport, np.float32) * np.float32(min(0.02 * intensity * exposure, 2.0))

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Photon and read noise, the only thing that is new in every frame, then 8 bit."""
        rng = np.random.default_rng((self.seed * 9176 + self._snap_count * 7919 + 13) % 2 ** 63)
        v = np.asarray(viewport, np.float32)
        noise = rng.standard_normal(v.shape, dtype=np.float32)
        per = 0.055 if self.mode == PHASE else 0.16
        noise *= np.sqrt(np.maximum(v, 0.0) * np.float32(per) + np.float32(1.5))
        noise += v
        noise += np.float32(0.0 if self.mode == PHASE else 1.5)
        return np.clip(noise, 0.0, 255.0, out=noise).astype(np.uint8)

    # ── ground truth ─────────────────────────────────────────────────────────

    @property
    def centers(self) -> np.ndarray:
        """Nuclear positions (world px)."""
        return self.culture.nuc[:, NX:NY + 1]

    @property
    def cell_centroids(self) -> np.ndarray:
        return self.culture.geo[:, CX:CY + 1]

    @property
    def cell_areas(self) -> np.ndarray:
        return self.culture.geo[:, AREA]

    @property
    def cell_polygons(self) -> list[np.ndarray]:
        return list(self.culture.P)

    @property
    def nucleus_radii(self) -> np.ndarray:
        return np.sqrt(self.culture.nuc[:, NRX] * self.culture.nuc[:, NRY])

    def get_stress_granule_state(self) -> dict:
        """Ground truth: numbers of granules and of cells that respond."""
        counts = self.granules.counts()
        responding = int((counts >= 3).sum())
        n = self.n_cells
        return {
            "enabled": True,
            "stress_active": bool(self._stress_active),
            "n_alive": n,
            "n_stressed_cells": responding,
            "stress_fraction": round(responding / n, 3),
            "mean_foci_per_cell": round(float(counts.mean()), 2),
            "total_foci": int(counts.sum()),
            "per_cell_counts": [int(k) for k in counts],
        }

    def get_granules(self) -> list[dict]:
        """Every granule with position, radius (world px), age (s) and identity."""
        g = self.granules.g
        return [{"cell": int(c), "id": int(g[c, m, G_ID]), "x": float(g[c, m, G_X]), "y": float(g[c, m, G_Y]),
                 "radius": float(g[c, m, G_R]), "age": float(g[c, m, G_AGE])}
                for c, m in np.argwhere(g[..., G_ON] > 0.0)]

    def get_label_masks(self) -> dict[str, np.ndarray]:
        """Segmentation of the current view: ``cells``, ``nuclei`` (cell index + 1), ``granules`` (id)."""
        x0, y0, sc = self._view()
        w, h = self.viewport_width, self.viewport_height
        out = {k: np.zeros((h, w), np.int32) for k in ("cells", "nuclei", "granules")}
        c = self.culture
        t = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)

        def to(p, sx, sy):
            return np.rint(((p + (sx - x0, sy - y0)) * sc - 0.5) * 16).astype(np.int32)

        for i, sx, sy in self._visible(x0, y0, sc, w, h):
            cv2.fillPoly(out["cells"], [to(rd.smooth_outline(c.P[i], c.act[i], 4)[0], sx, sy)], i + 1, shift=4)
        for i, sx, sy in self._visible(x0, y0, sc, w, h):
            cv2.fillPoly(out["nuclei"], [to(rd.nuclear_outline(c.nuc[i], c.form[i]), sx, sy)], i + 1, shift=4)
            for g in self.granules.g[i][self.granules.g[i][:, G_ON] > 0.0]:
                r = np.maximum(g[G_R], 0.5 / sc)
                ring = np.column_stack([g[G_X] + r * np.cos(t), g[G_Y] + r * np.sin(t)])
                cv2.fillPoly(out["granules"], [to(ring, sx, sy)], int(g[G_ID]), shift=4)
        return out

    def get_ground_truth(self) -> dict:
        """Cell-level ground truth with shape descriptors."""
        cells = []
        for i in range(self.n_cells):
            area, per = float(self.culture.geo[i, AREA]), float(self.culture.geo[i, PERIM])
            _, (a, b), _ = cv2.fitEllipse(self.culture.P[i].astype(np.float32))
            x, y = self.cell_centroids[i]
            cells.append({
                "idx": i, "centroid_x": round(float(x), 1), "centroid_y": round(float(y), 1),
                "area": round(area, 1), "perimeter": round(per, 1),
                "circularity": round(4.0 * math.pi * area / max(per, 1e-6) ** 2, 3),
                "elongation": round(max(a, b) / max(min(a, b), 1e-6), 2),
                "nucleus_radius": round(float(self.nucleus_radii[i]), 1),
                "has_nucleus_marker": True, "has_membrane_marker": True,
            })
        return {"n_cells": self.n_cells, "cells": cells, "mean_area": round(float(self.cell_areas.mean()), 1),
                "n_nucleus_positive": self.n_cells, "n_membrane_positive": self.n_cells}

    def get_cell_state(self) -> dict:
        """State variables of every cell, for closed-loop control."""
        counts = self.granules.counts()
        out: dict = {i: {
            "alive": True, "centroid_xy": [float(v) for v in self.centers[i]],
            "intracellular_drug_conc": float(self._dose[i]), "stress": float(self._stress[i]),
            "expression": float(self.expression[i]), "g3bp1_dissolved": float(self.granules.pool[i]),
            "n_granules": int(counts[i]),
        } for i in range(self.n_cells)}
        out["_meta"] = {"n_cells": self.n_cells, "n_alive": self.n_cells, "t_sim": float(self._time),
                        "fluidics_label": self._fluidics_target_label}
        return out

    def get_tracking_snapshot(self) -> dict:
        return {
            "frame_count": self.frame_count, "n_alive": self.n_cells, "n_renderable": self.n_cells,
            "cells": [{"id": i, "x": round(float(x), 1), "y": round(float(y), 1), "alive": True,
                       "renderable": True, "apoptosis_stage": 0} for i, (x, y) in enumerate(self.centers)],
        }

    def get_confluency(self, region=None) -> float:
        """Covered fraction of the dish or of ``region`` (x1, y1, x2, y2)."""
        mask = np.zeros((self.height, self.width), np.uint8)
        for p in self.culture.P:
            for sx in (-self.width, 0, self.width):
                for sy in (-self.height, 0, self.height):
                    cv2.fillPoly(mask, [np.rint(p + (sx, sy)).astype(np.int32)], 1)
        x1, y1, x2, y2 = region or (0, 0, self.width, self.height)
        return round(float(mask[y1:y2, x1:x2].mean()), 4)

    def get_fluidics_state(self) -> dict:
        return {"label": self._fluidics_target_label, "is_fixed": self._fluidics_fixed, "probe_active": False,
                "time_since_exchange": max(0.0, self._time - self._fluidics_arrived_at)}

    def reset(self, seed: int | None = None) -> None:
        """Start over with a fresh dish."""
        gr = self.granules
        self.__init__(  # noqa: PLC2801 - same configuration, new culture
            n_cells=self.n_cells, width=self.width, height=self.height, seed=self.seed if seed is None else seed,
            viewport_width=self.viewport_width, viewport_height=self.viewport_height,
            internal_scale=self.internal_scale, **gr.config)
