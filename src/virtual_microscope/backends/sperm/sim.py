"""SpermSim: a drop of semen between slide and coverslip, seen by a CASA microscope.

* default channel: negative phase contrast (dense things bright on a dark-grey field);
* DAPI: Hoechst-stained DNA of sperm heads, leukocytes and germ cells.

The preparation is a 20 um deep film that continues in all directions: the simulated patch is
periodic with a seam that always lies outside the field of view, so cells swim in and out of the
picture and the stage can follow one of them for as long as you like.  In a well plate the same
drop is bounded by the wall of its well, which the cells follow.

Time: ``step(1.0)`` is 0.1 s of sample time, so the live view is a tenfold slow motion in which
the beat of the tail can be followed by eye.

Reference: WHO laboratory manual for the examination and processing of human semen, 6th ed.
"""

from __future__ import annotations

import math

import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.backends.sperm import physics as ph
from virtual_microscope.backends.sperm import specimen as sp
from virtual_microscope.backends.sperm.physics import (
    N_NODES,
    SUBPOP_CIRCULAR,
    SUBPOP_HYPERACTIVATED,
    SUBPOP_IMMOTILE,
    SUBPOP_NAMES,
    SUBPOP_PROGRESSIVE,
)
from virtual_microscope.backends.sperm.render import SpermRenderer
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore


class SpermSim(SimBase):
    """Swimming mammalian sperm with debris, leukocytes and clumps in a thin wet mount."""

    continuous = True
    free_pan = True
    _default_temperature: float = 37.0
    wellplate_world_scaling = (4096, "n_sperm", 96, 900)
    wellplate_step_dt: float = 0.05

    CHAMBER_HALF_Z_UM: float = 10.0
    SEAM_MARGIN_UM: int = 160          # hidden part of the periodic slide

    Q10: float = 2.1
    REF_TEMP_C: float = 37.0
    FLOW_UM_S: float = 1.5             # slow drift of the whole drop

    def __init__(
        self,
        n_sperm: int = 96,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
        head_length_px: float = 8.2,
        head_width_px: float = 4.5,
        tail_length_px: float = 54.0,
        beat_frequency_hz: float = 13.5,
        wave_wavelength_px: float = 42.0,
        wave_amplitude_px: float = 6.4,
        forward_speed_range_px: tuple = (3.2, 6.0),
        head_wobble_rad: float = 0.05,
        subpop_fractions: tuple = (0.60, 0.08, 0.16, 0.16),
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("Open", "WHITE"): 0,                  # negative phase contrast
                ("SCFP2(434/474)", "UV"): 1,           # Hoechst / DAPI
            },
        )
        self.n_sperm = int(n_sperm)
        self._step_count = 0
        self._head_length = float(head_length_px)
        self._head_width = float(head_width_px)
        self._tail_length = float(tail_length_px)
        self._noise_seed = seed + 202
        self._noise_rng = np.random.default_rng(self._noise_seed)
        self._pixel_gain: np.ndarray | None = None      # fixed pattern of the camera chip

        self._well_boundary = None
        self._period = float(world_size + self.SEAM_MARGIN_UM)
        centre = np.array([world_size * 0.5, world_size * 0.5])
        half_z = self.CHAMBER_HALF_Z_UM

        # A wider or faster wished-for beat is expressed through the bend amplitude.
        drive = math.sqrt(max(0.5 * sum(forward_speed_range_px) / 4.6, 0.2)) * (
            float(wave_amplitude_px) / 6.4) ** 0.5
        body_rng = np.random.default_rng(seed + 303)
        self._bodies, self._cloud, self._cloud_start = sp.build_bodies(
            body_rng, self._period, None, half_z, centre, self.n_sperm)
        clumps = [
            (b, *self._bodies[b, [ph.BX, ph.BY, ph.BZ, ph.BR]])
            for b in np.flatnonzero(self._bodies[:, ph.BKIND] == ph.BODY_CLUMP)
        ]
        self._S, self._P, self._M = sp.build_sperm(
            self.n_sperm, self.rng, self._head_length, self._head_width, self._tail_length,
            float(beat_frequency_hz), float(wave_wavelength_px), drive, subpop_fractions,
            self._period, half_z, clumps)
        self._particles = sp.build_particles(
            np.random.default_rng(seed + 404), self._period, None, half_z, 16000)
        self._dent = np.zeros((len(self._bodies), ph.N_DENT))
        self._subpop = self._P[:, ph.PSUB].astype(np.int32)

        n = self.n_sperm
        self._bend = np.zeros((n, N_NODES, 2))
        self._rb = np.zeros((n, N_NODES, 3))
        self._pts = np.zeros((n, ph.N_PTS, 3))
        self._vel = np.zeros((n, ph.N_PTS, 3))
        self._travel = np.zeros((n, 2))
        self._wraps = np.zeros((n, 2), dtype=np.int64)
        self._kernel_rng = np.array([np.uint64(seed) * np.uint64(2654435761) + np.uint64(97)], dtype=np.uint64)
        self._env = np.zeros(ph.N_ENV)
        self._env[ph.EALIVE] = 1.0
        self._env[ph.EVISC] = 1.0
        self._env[ph.EPERIOD] = self._period
        self._env[ph.EHALFZ] = half_z
        self._env[ph.EFLOWX] = self._env[ph.EFLOWY] = self.FLOW_UM_S

        # Named views into the state (writing to them moves the cell).
        self._head_x = self._S[:, ph.SX]
        self._head_y = self._S[:, ph.SY]
        self._head_z = self._S[:, ph.SZ]
        self._heading = self._S[:, ph.STH]
        self._roll_phase = self._S[:, ph.SRO]
        self._inst_bcf_hz = self._S[:, ph.SFR]
        self._tail_x = self._pts[:, ph.N_HEAD_PTS:, 0]
        self._tail_y = self._pts[:, ph.N_HEAD_PTS:, 1]
        self._tail_z = self._pts[:, ph.N_HEAD_PTS:, 2]
        self._speed = np.zeros(n)
        self._inst_alh = np.zeros(n)

        # ── Perfusion ──
        self._perfusion_label: str = "Off"
        self._viscosity_drug: float = 0.0
        self._hyperact_drug: float = 0.0
        self._viscosity_rel: float = 1.0
        self._fixed: bool = False

        # ── Optics ──
        self._renderer = SpermRenderer(seed=seed)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=1.5),
        ]
        # The kernels already contain the point spread function; the pipelines keep the hooks
        # for photobleaching and modality profiles.
        self._pipeline[0] = OpticalPipeline(psf_sigma=0.0, rng_seed=seed)
        self._pipeline[1] = OpticalPipeline(psf_sigma=0.0, rng_seed=seed + 1)

        # Let overlaps relax and the beats settle before anyone looks.
        self._recompute_lab_tails()
        self._advance(10.0 if self.n_sperm <= 200 else 3.0)
        self._env[ph.ETIME] = 0.0
        self._wraps[:] = 0

    # ── Environment ──────────────────────────────────────────────────────

    def _temperature_factor(self) -> float:
        """Beat rate relative to 37 C: Q10 of 2.1, chilled to a standstill at 4 C, stressed above 40 C."""
        temp_c = float(self._get_temperature())
        factor = float(self.Q10 ** ((temp_c - self.REF_TEMP_C) / 10.0))
        if temp_c < 10.0:
            f10 = float(self.Q10 ** ((10.0 - self.REF_TEMP_C) / 10.0))
            t = min(max((temp_c - 6.0) / 4.0, 0.0), 1.0)
            factor = 0.02 + t * (f10 - 0.02)
        if temp_c > 40.0:
            factor *= max(0.35, 1.0 - 0.14 * (temp_c - 40.0))
        return float(factor)

    def _sync_perfusion(self, dt: float) -> None:
        """Drugs arrive and wash out gradually; fixation is final."""
        if "Perfusion" in self.state_devices:
            self._perfusion_label = str(self.state_devices["Perfusion"].get("label", "Off"))
        label = self._perfusion_label
        if label == "Fix":
            self._fixed = True

        def toward(value: float, goal: float) -> float:
            tau = 1.4 if label == "Wash" else (1.8 if goal > value else 2.2)
            return value + (1.0 - math.exp(-dt / tau)) * (goal - value)

        self._viscosity_drug = toward(self._viscosity_drug, 1.0 if label == "Drug" else 0.0)
        self._hyperact_drug = toward(self._hyperact_drug, 1.0 if label == "Drug_B" else 0.0)
        # 1 = medium, 8.5 = methylcellulose.
        self._viscosity_rel = 1.0 + 7.5 * self._viscosity_drug
        self._env[ph.EVISC] = self._viscosity_rel
        self._env[ph.EHYP] = self._hyperact_drug
        self._env[ph.ETEMP] = self._temperature_factor()
        if self._fixed:
            # The aldehyde stiffens a cell within a fraction of a second, in the pose it had.
            alive = self._env[ph.EALIVE] * math.exp(-dt / 0.7)
            self._env[ph.EALIVE] = alive if alive > 1e-3 else 0.0

    # ── Dynamics ─────────────────────────────────────────────────────────

    def _advance(self, dt: float) -> None:
        if self._env[ph.EALIVE] == 0.0:
            self._travel[:] = 0.0          # cross-linked: nothing moves any more
            self._vel[:] = 0.0
            return
        n_sub = max(1, math.ceil(dt / ph.MAX_SUB_DT - 1e-9)) if dt > 0.0 else 0
        wall = np.empty((0, 3))
        if self._well_boundary is not None:
            sdf, nx, ny = self._well_boundary.sdf_and_normal(self._head_x, self._head_y)
            wall = np.column_stack([np.asarray(v, dtype=np.float64) for v in (sdf, nx, ny)])
        ph.step_scene(
            self._S, self._P, self._bend, self._rb, self._pts, self._vel, self._bodies, self._dent,
            self._particles, self._kernel_rng, self._env, wall, n_sub, dt / max(n_sub, 1),
            self._travel, self._wraps)

    def step(self, dt: float = 1.0):
        """Advance the preparation by ``dt`` tenths of a second."""
        dt = max(float(dt), 0.0)
        self._sync_perfusion(dt)
        if self._well_boundary is None:
            self._advance(dt)
        else:
            # The wall is linearised around each head, so take short steps along it.
            left = dt
            while True:
                part = min(left, 0.5)
                self._advance(part)
                left -= part
                if left <= 1e-9:
                    break
        if dt > 0.0:
            self._speed[:] = np.hypot(self._travel[:, 0], self._travel[:, 1]) / min(dt, 0.5 if
                self._well_boundary is not None else dt)
            omega = 2.0 * np.pi * np.maximum(self._inst_bcf_hz, 0.5)
            self._inst_alh[:] = np.where(self._inst_bcf_hz > 0.5, 2.0 * self._S[:, ph.SLAT] / omega, 0.0)
        self._step_count += 1
        self._time += dt

    def fast_forward(self, lag: float) -> None:
        """Catch up an unwatched well: the drop is in steady state, so a short stretch will do."""
        run = min(float(lag), 4.0)
        while run > 1e-9:
            self.step(min(run, 0.5))
            run -= 0.5
        self._time += max(0.0, float(lag) - 4.0)

    def _recompute_lab_tails(self) -> None:
        """Rebuild head and tail points after a cell was placed by hand."""
        m = np.empty((3, 3))
        for i in range(self.n_sperm):
            ph.flagellum_shape(self._S[i], self._P[i], self._bend[i], self._viscosity_rel, self._rb[i])
            ph.place_nodes(self._S[i], self._P[i], self._rb[i], m, self._pts[i], self.CHAMBER_HALF_Z_UM)
        self._vel[:] = 0.0

    def set_well_boundary(self, boundary) -> None:
        """Confine the drop to a well: no seam, no drift, and a wall to swim along."""
        self._well_boundary = boundary
        if boundary is None:
            return
        self._period = 0.0
        self._env[ph.EPERIOD] = 0.0
        self._env[ph.EFLOWX] = self._env[ph.EFLOWY] = 0.0
        # Glued cells move with their clump, so clumps are placed first.
        moved = self._place_inside(boundary, self._bodies, 22.0)
        glued = self._S[:, ph.SATT].astype(np.int64)
        for i in np.flatnonzero(glued >= 0):
            self._S[i, :2] += moved[glued[i]]
        free = glued < 0
        sperm = self._S[free]
        shift = self._place_inside(boundary, sperm, 30.0)
        self._S[free] = sperm
        stuck = np.flatnonzero(glued == int(ph.STUCK_TO_GLASS))
        index = np.cumsum(free) - 1
        for i in stuck:
            self._S[i, [ph.SAX, ph.SAY]] += shift[index[i]]
        self._place_inside(boundary, self._particles, 4.0)
        self._recompute_lab_tails()

    def _place_inside(self, boundary, table: np.ndarray, margin: float) -> np.ndarray:
        """Move rows of ``table`` (x, y first) that lie outside the well; return the shifts."""
        old = table[:, :2].copy()
        sdf = np.asarray(boundary.sdf_and_normal(old[:, 0], old[:, 1])[0])
        out = np.flatnonzero(sdf > -margin)
        if len(out):
            x, y = boundary.sample_inside(self.rng, len(out), margin=margin, width=self.width, height=self.height)
            table[out, 0], table[out, 1] = x, y
        return table[:, :2] - old

    # ── Imaging ──────────────────────────────────────────────────────────

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Depth is part of the point kernels."""
        return img

    def _effective_modular_defocus_um(self) -> float:
        return 0.0

    def _viewport_params(self) -> tuple[tuple[float, float], float, tuple[int, int]]:
        vb = self._viewport_bounds(clamp=self._period == 0.0, snap_int=False)
        return (vb.x0, vb.y0), vb.scale, (vb.out_h, vb.out_w)

    def _shutter_s(self) -> float:
        """Exposure in sample time; the live view runs at a tenth of real speed."""
        return min(float(getattr(self, "_current_exposure", 50.0)) * 1e-4, 0.10)

    def _render_transmitted_fields(self):
        return self._renderer.render_transmitted_fields(self, *self._viewport_params())

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        raw = self._renderer.render_dapi(self, *self._viewport_params(), self._shutter_s())
        return np.maximum(raw - np.float32(self._renderer.DAPI_BG), np.float32(0.0))

    def _render_for_mode(self, mode: int) -> np.ndarray:
        view = self._viewport_params()
        if mode == 0:
            return self._renderer.render_phase_contrast(self, *view, self._shutter_s())
        return self._renderer.render_dapi(self, *view, self._shutter_s())

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Frames are rendered at camera resolution already."""
        return full

    def _get_pad_bg(self) -> int:
        return int(self._renderer.PHASE_BG if self.mode == 0 else self._renderer.DAPI_BG)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """Same light budget as the base class, without rounding before the noise is added."""
        if self.mode == 0:
            gain = min(intensity * 0.02 * exposure, 2.0)
        else:
            gain = intensity * 0.01 * exposure * self._brightness_scale_for_active_fluorophore()
        return viewport.astype(np.float32, copy=False) * np.float32(gain)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Camera: pixel-to-pixel gain, shot and read noise, offset, soft shoulder before saturation."""
        if self._pixel_gain is None or self._pixel_gain.shape != viewport.shape:
            self._pixel_gain = 1.0 + 0.008 * np.random.default_rng(self._noise_seed).standard_normal(
                viewport.shape, dtype=np.float32)
        f = np.maximum(viewport, np.float32(0.0)) * self._pixel_gain
        shot = np.float32(0.055 if self.mode == 0 else 0.16)
        noise = self._noise_rng.standard_normal(f.shape, dtype=np.float32)
        f = f + noise * np.sqrt(shot * f + np.float32(1.7))
        if self.mode != 0:
            f += np.float32(2.4)
        knee = np.float32(222.0)
        over = np.maximum(f - knee, np.float32(0.0))
        f = np.minimum(f, knee) + np.float32(31.0) * (np.float32(1.0) - np.exp(-over / np.float32(40.0)))
        return np.clip(f + np.float32(0.5), 0.0, 255.0).astype(np.uint8)

    # ── Ground truth ─────────────────────────────────────────────────────

    def _copies_in_view(self):
        """World position, pixel position and identity of the copy of each cell nearest to the view."""
        (ox, oy), scale, (h, w) = self._viewport_params()
        xy = np.column_stack([self._head_x, self._head_y])
        ids = np.arange(self.n_sperm)
        if self._period > 0.0:
            centre = np.array([ox + 0.5 * w / scale, oy + 0.5 * h / scale])
            shift = np.round((xy - centre) / self._period).astype(np.int64)
            xy = xy - self._period * shift
            # Which copy this is, folded into one non-negative number.
            k = self._wraps + shift
            k = np.where(k >= 0, 2 * k, -2 * k - 1)
            total = k[:, 0] + k[:, 1]
            ids = ids + self.n_sperm * (total * (total + 1) // 2 + k[:, 1])
        px = (xy - np.array([ox, oy])) * scale - 0.5
        inside = (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] < w) & (px[:, 1] < h)
        return xy, px, inside, ids

    def get_motility_state(self) -> dict:
        """Per-cell truth: position, orientation, class, kinematics and place in the current image.

        ``pixel_positions`` are (x, y) of the head in the current view and ``in_view`` tells which of
        them are inside the picture.  A cell keeps its ``cell_ids`` entry for as long as it stays
        around the view; one that leaves on one side and enters on the other counts as a new cell.
        """
        xy, px, inside, ids = self._copies_in_view()
        return {
            "head_positions": xy.tolist(),
            "head_z_um": self._head_z.tolist(),
            "headings_rad": self._heading.tolist(),
            "roll_phases_rad": self._roll_phase.tolist(),
            "speeds_px_per_step": self._speed.tolist(),
            "alh_um": self._inst_alh.tolist(),
            "bcf_hz": self._inst_bcf_hz.tolist(),
            "subpopulations": [SUBPOP_NAMES[int(s)] for s in self._subpop],
            "cell_ids": ids.tolist(),
            "pixel_positions": px.tolist(),
            "in_view": inside.tolist(),
            "attached": (self._S[:, ph.SATT] != ph.FREE).tolist(),
            "temperature_c": float(self._get_temperature()),
            "perfusion_label": self._perfusion_label,
            "viscosity_rel": float(self._viscosity_rel),
            "hyperactivation_level": float(self._hyperact_drug),
            "focal_plane_um": float(self.focal_plane),
            "n_sperm": self.n_sperm,
            "t_sim": float(self._time),
        }

    def get_ground_truth(self) -> dict:
        """Alias of :meth:`get_motility_state`."""
        return self.get_motility_state()

    def get_casa_summary(self) -> dict:
        """Population summary in CASA units (1 step = 0.1 s, 1 world-px = 1 um)."""
        n = self.n_sperm
        counts = [int(np.sum(self._subpop == c)) for c in (
            SUBPOP_PROGRESSIVE, SUBPOP_HYPERACTIVATED, SUBPOP_CIRCULAR, SUBPOP_IMMOTILE)]
        return {
            "n_sperm": n,
            "mean_vcl_um_s": float(np.mean(self._speed) * 10.0) if n else 0.0,
            "mean_alh_um": float(np.mean(self._inst_alh)) if n else 0.0,
            "mean_bcf_hz": float(np.mean(self._inst_bcf_hz)) if n else 0.0,
            "counts": dict(zip(SUBPOP_NAMES, counts)),
            "temperature_c": float(self._get_temperature()),
            "viscosity_rel": float(self._viscosity_rel),
            "hyperactivation_level": float(self._hyperact_drug),
        }
