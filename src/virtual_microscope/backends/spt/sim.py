"""Single-Particle Tracking (SPT) simulator.

Simulates fluorescent membrane proteins / quantum dots / nanoparticles imaged
by widefield epifluorescence (mode 0) and Total Internal Reflection
Fluorescence (TIRF, mode 1) EMCCD/sCMOS microscopy.

Three tracked basal-membrane population types:
  FREE     — Brownian diffusion, D_free (µm²/s), linear MSD vs time
  CONFINED — Brownian inside circular corrals, D_confined (µm²/s), plateau MSD
  DIRECTED — Active transport + noise, directed_speed (µm/s), parabolic MSD

Plus a 3D diffusing pool of out-of-focus cytosolic/solution fluorophores
above the basal membrane (z ∈ [0.3, 1.8] µm) that appear as soft defocused
halos in widefield epifluorescence (mode 0) and vanish exponentially under
TIRF evanescent-wave optical sectioning (I(z) ~ exp(-z / d_evan), mode 1).

World scale: 1 world px = 0.1 µm.
World size:  128 × 128 px = 12.8 × 12.8 µm (one cell membrane patch)

Stage navigation:
  At 100x: FOV = 64 px = 6.4 µm (half the cell). Use XY to explore.
  At 40x:  FOV = 128 px = 12.8 µm (whole cell at once).
  Stage (0, 0) centers FOV at world center (64, 64).

Channels:
  mode 0 (widefield): Epifluorescence — elevated cytosolic background,
                      visible out-of-focus particles, broader PSF
  mode 1 (TIRF):      Evanescent-wave optical sectioning — dark clean
                      background, razor-sharp surface-proximal spots, high SNR
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


class SPTSim(SimBase):
    """Single-particle tracking simulation with widefield & TIRF optics."""

    continuous = True
    instrument_class: str = "compound_microscope"
    supports_transmitted: bool = False

    PX_SCALE = 0.1  # µm per world pixel

    # Optical & camera constants (calibrated to 100x NA 1.49 EMCCD/sCMOS TIRF SPT)
    _EVAN_DEPTH_UM = 0.145     # TIRF evanescent penetration depth (~145 nm)
    _DARK_OFFSET = 10.5        # Camera baseline bias pedestal (ADU), never flat black
    _BG_WIDEFIELD = 80.0       # Diffuse cytosolic/unbound background at exp=50, int=1
    _BG_TIRF = 37.0            # Evanescent autofluorescence dome (center ~56 ADU, corners ~17 ADU)
    _READ_STD_WF = 4.2         # EMCCD/sCMOS read noise std (ADU)
    _READ_STD_TIRF = 5.4       # Authentic textured EMCCD/sCMOS shot+read noise floor
    _SHOT_GAIN_WF = 1.35       # Photon shot noise gain (EMCCD/sCMOS)
    _SHOT_GAIN_TIRF = 1.65

    def __init__(
        self,
        world_size: int = 128,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_free: int = 105,
        n_confined: int = 60,
        n_directed: int = 30,
        D_free: float = 1.0,              # µm²/s
        D_confined: float = 0.3,          # µm²/s (inside corral)
        D_directed: float = 0.1,          # µm²/s noise on directed
        confinement_radius: float = 0.5,  # µm corral radius
        directed_speed: float = 0.5,      # µm/s transport speed
        blink_rate: float = 0.15,         # per second: dark-state entry
        recovery_rate: float = 0.45,      # per second: dark-state exit
        bleach_rate: float = 0.003,       # per second: irreversible photobleach
        replenish_rate: float | None = None,  # per second: steady-state binding/entry replenishment
        seed: int = 42,
        fixed_dt: float = 0.0,
    ):
        super().__init__(
            width=world_size,
            height=world_size,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            seed=seed,
            internal_scale=4,
            fixed_dt=fixed_dt,
            auto_step=False,
            snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,
            },
        )

        self.world_pixel_size_um = 0.1  # 0.1 µm per world pixel (SPT nanoscale)
        self.supports_transmitted = False
        self.sample_capabilities = {
            "instrument_class": "compound_microscope",
            "supports_transmitted": False,
            "supports_tirf": True,
        }
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 162.0
        self._sample_fluorophores = [
            SampleFluorophore("molecules", 0, "TagGFP2"),
        ]
        self._noise_rng = np.random.default_rng(seed + 9999)
        self._bg_rng = np.random.default_rng(seed + 54321)
        self._step_count = 0
        self._last_dt = 0.1  # seconds; used to scale exposure-integrated motion blur

        # Physics parameters (store in µm units for diffusion calc)
        self.D_free = D_free
        self.D_confined = D_confined
        self.D_directed = D_directed
        self.confinement_radius_px = confinement_radius / self.PX_SCALE
        self.directed_speed_px = directed_speed / self.PX_SCALE  # world px/s
        self.blink_rate = blink_rate
        self.recovery_rate = recovery_rate
        self.bleach_rate = bleach_rate
        if replenish_rate is None:
            # Default steady-state exchange: ~75% emitters stay actively bound forever
            # while bleached slots turnover continuously without decaying to empty black.
            self.replenish_rate = max(3.0 * float(bleach_rate), 0.006) if bleach_rate > 0 else 0.0
        else:
            self.replenish_rate = max(0.0, float(replenish_rate))
        self._n_replenished = 0

        # Ground-truth params
        self.gt_D_free = D_free
        self.gt_D_confined = D_confined
        self.gt_confinement_radius = confinement_radius
        self.gt_directed_speed = directed_speed

        # Particle populations (tracked basal-membrane emitters)
        self.n_free = n_free
        self.n_confined = n_confined
        self.n_directed = n_directed
        self.n_total = n_free + n_confined + n_directed
        self._ptype = np.array(
            [0] * n_free + [1] * n_confined + [2] * n_directed, dtype=np.int8
        )

        # Initialize XY positions across world with margin
        margin = 4.0
        self._px = self.rng.uniform(margin, world_size - margin, self.n_total).astype(np.float64)
        self._py = self.rng.uniform(margin, world_size - margin, self.n_total).astype(np.float64)

        # Confinement corral centers (anchored at initial particle position)
        self._corral_cx = self._px.copy()
        self._corral_cy = self._py.copy()

        # Directed transport track orientation and oscillation phase
        self._directed_angle = self.rng.uniform(0.0, 2.0 * np.pi, self.n_total)
        self._directed_phase = self.rng.uniform(0.0, 2.0 * np.pi, self.n_total)
        self._directed_omega = 0.8  # rad/s: smooth runs before reversal

        # Photophysics state (stochastic blinking & single-step irreversible bleaching)
        self._bright = np.ones(self.n_total, dtype=bool)
        self._bleached = np.zeros(self.n_total, dtype=bool)

        # Broad heavy-tailed lognormal emitter photon budget (bright stars + medium + faint molecules)
        self._intensity = np.clip(
            self._noise_rng.lognormal(mean=-0.18, sigma=0.78, size=self.n_total),
            0.16, 4.2,
        ).astype(np.float64)

        # True physical axial height above coverslip (µm) for membrane particles:
        # Basal plasma membrane sits ~5–145 nm above glass, spanning TIRF evanescent decay.
        self._pz = self._noise_rng.uniform(0.005, 0.145, self.n_total).astype(np.float64)
        self._z_axial = np.exp(-self._pz / self._EVAN_DEPTH_UM)

        # Slight per-emitter PSF width variation (dipole / subtle aberration)
        self._psf_width_mult = np.clip(
            self._noise_rng.normal(1.0, 0.09, self.n_total), 0.84, 1.28
        ).astype(np.float64)

        # Previous positions for physically scaled exposure motion blur
        self._px_prev = self._px.copy()
        self._py_prev = self._py.copy()

        # Out-of-focus cytosolic / solution diffusing fluorophores (continuum from
        # ~0.11 µm juxta-membrane into deep cytosol up to 1.80 µm):
        # Gives subtle faint near-evanescent molecules in TIRF & rich defocused bokeh in WF!
        self._n_solution = max(64, int(self.n_total * 1.45))
        self._sol_x = self._bg_rng.uniform(2.0, world_size - 2.0, self._n_solution).astype(np.float64)
        self._sol_y = self._bg_rng.uniform(2.0, world_size - 2.0, self._n_solution).astype(np.float64)
        # Power-law bias puts a realistic sub-population in the 0.11–0.35 µm TIRF tail
        u_z = self._bg_rng.random(self._n_solution)
        self._sol_z = (0.11 + (1.80 - 0.11) * (u_z ** 1.45)).astype(np.float64)
        self._sol_x_prev = self._sol_x.copy()
        self._sol_y_prev = self._sol_y.copy()
        self._sol_intensity = np.clip(
            self._bg_rng.lognormal(mean=-0.05, sigma=0.62, size=self._n_solution),
            0.22, 3.2,
        ).astype(np.float64)
        self._sol_bright = self._bg_rng.random(self._n_solution) < 0.82

        # ── Immobile coverslip aggregates / fiducial debris (z = 0 µm) ─────
        # Persistent bright puncta stuck directly to the coverslip glass:
        # do not diffuse, do not blink, bleach ~10× slower than mobile dyes.
        n_debris = int(self._noise_rng.integers(6, 11))
        self._debris_x = self._noise_rng.uniform(4.0, self.width - 4.0, n_debris).astype(np.float64)
        self._debris_y = self._noise_rng.uniform(4.0, self.height - 4.0, n_debris).astype(np.float64)
        self._debris_intensity = np.clip(
            self._noise_rng.lognormal(mean=0.22, sigma=0.58, size=n_debris),
            0.35, 3.2,
        ).astype(np.float64)
        self._debris_width = self._noise_rng.uniform(1.02, 1.32, n_debris).astype(np.float64)
        self._debris_bleach = np.ones(n_debris, dtype=np.float32)

        # ── World-anchored smooth autofluorescence background texture ──────
        # Low-frequency cytosolic / membrane unevenness that pans with stage XY.
        tex_raw = self._bg_rng.normal(0.0, 1.0, (16, 16)).astype(np.float32)
        tex_big = cv2.resize(tex_raw, (128, 128), interpolation=cv2.INTER_CUBIC)
        tex_big = cv2.GaussianBlur(tex_big, (0, 0), 6.0)
        std = float(tex_big.std())
        if std > 1e-6:
            tex_big /= std
        self._world_bg_tex = tex_big

        # Illumination geometry offsets (gently off-center Gaussian TIRF dome)
        self._wf_hotspot = (
            float(self._bg_rng.uniform(-0.14, 0.14)),
            float(self._bg_rng.uniform(-0.14, 0.14)),
        )
        self._tirf_hotspot = (
            float(self._bg_rng.uniform(-0.12, 0.12)),
            float(self._bg_rng.uniform(-0.12, 0.12)),
        )
        self._tirf_fringe_angle = float(self._bg_rng.uniform(0.0, np.pi))
        self._tirf_fringe_phase = float(self._bg_rng.uniform(0.0, 2.0 * np.pi))

        # Caches (keyed by viewport shape / mode)
        self._illum_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._fpn_cache: tuple[tuple[int, int], np.ndarray] | None = None
        self._hot_cache: tuple[tuple[int, int], tuple[np.ndarray, np.ndarray]] | None = None

        # Keep lightweight OpticalPipeline dict for SimBase photobleach/AO compatibility
        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.0, noise={}, vignette=0.0, rng_seed=seed + 100
            ),
            1: OpticalPipeline(
                psf_sigma=0.0, noise={}, vignette=0.0, rng_seed=seed + 200
            ),
        }

    # ──────────────────────────────────────────────────────────────────────
    # Dynamics
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _reflect_bounds(pos: np.ndarray, lo: float, hi: float) -> np.ndarray:
        """Reflect coordinates elastically inside [lo, hi]."""
        over = pos > hi
        if np.any(over):
            pos[over] = 2.0 * hi - pos[over]
        under = pos < lo
        if np.any(under):
            pos[under] = 2.0 * lo - pos[under]
        return np.clip(pos, lo, hi)

    def step(self, dt: float = 0.1) -> None:
        """Advance diffusion, transport, blinking, and bleaching by *dt* seconds."""
        if self.fixed_dt > 0:
            dt = self.fixed_dt
        dt = float(dt)
        if dt <= 0.0:
            return

        self._time += dt
        self._step_count += 1
        self._last_dt = dt

        # Snapshot positions BEFORE the step for exposure-integrated motion blur
        self._px_prev = self._px.copy()
        self._py_prev = self._py.copy()
        self._sol_x_prev = self._sol_x.copy()
        self._sol_y_prev = self._sol_y.copy()

        # Axial Ornstein-Uhlenbeck wobble of membrane proteins near coverslip
        tau_z = 4.0
        z_eq = 0.050
        self._pz += (z_eq - self._pz) * (1.0 - np.exp(-dt / tau_z))
        self._pz += self._noise_rng.normal(0.0, 0.026 * np.sqrt(dt), self.n_total)
        self._pz = np.clip(self._pz, 0.0, 0.15)
        self._z_axial = np.exp(-self._pz / self._EVAN_DEPTH_UM)

        s = self.PX_SCALE  # µm / world px
        alive = ~self._bleached

        # Vectorized Brownian increments (exact sqrt(dt) scaling)
        noise_x = self.rng.standard_normal(self.n_total)
        noise_y = self.rng.standard_normal(self.n_total)

        # 1. Free diffusion (ptype == 0)
        free_mask = alive & (self._ptype == 0)
        if np.any(free_mask):
            sig_free = np.sqrt(2.0 * self.D_free * dt) / s
            self._px[free_mask] += sig_free * noise_x[free_mask]
            self._py[free_mask] += sig_free * noise_y[free_mask]
            self._px[free_mask] = self._reflect_bounds(
                self._px[free_mask], 2.0, self.width - 2.0
            )
            self._py[free_mask] = self._reflect_bounds(
                self._py[free_mask], 2.0, self.height - 2.0
            )

        # 2. Confined diffusion inside circular corrals (ptype == 1)
        conf_mask = alive & (self._ptype == 1)
        if np.any(conf_mask):
            sig_conf = np.sqrt(2.0 * self.D_confined * dt) / s
            nx = self._px[conf_mask] + sig_conf * noise_x[conf_mask]
            ny = self._py[conf_mask] + sig_conf * noise_y[conf_mask]
            dcx = nx - self._corral_cx[conf_mask]
            dcy = ny - self._corral_cy[conf_mask]
            dist = np.hypot(dcx, dcy)
            outside = dist > self.confinement_radius_px
            if np.any(outside):
                # Elastic inward reflection at corral wall
                scale_back = (self.confinement_radius_px * 0.98) / np.maximum(dist[outside], 1e-9)
                nx[outside] = self._corral_cx[conf_mask][outside] + dcx[outside] * scale_back
                ny[outside] = self._corral_cy[conf_mask][outside] + dcy[outside] * scale_back
            self._px[conf_mask] = np.clip(nx, 2.0, self.width - 2.0)
            self._py[conf_mask] = np.clip(ny, 2.0, self.height - 2.0)

        # 3. Directed transport along cytoskeletal tracks (ptype == 2)
        dir_mask = alive & (self._ptype == 2)
        if np.any(dir_mask):
            sig_dir = np.sqrt(2.0 * self.D_directed * dt) / s
            # Midpoint phase integration for smooth step-size invariance (dt=0.2 vs 1.0)
            phase_mid = self._directed_phase[dir_mask] + 0.5 * self._directed_omega * dt
            self._directed_phase[dir_mask] += self._directed_omega * dt
            ang = self._directed_angle[dir_mask]
            v_step = self.directed_speed_px * np.sin(phase_mid) * dt
            self._px[dir_mask] += np.cos(ang) * v_step + sig_dir * noise_x[dir_mask]
            self._py[dir_mask] += np.sin(ang) * v_step + sig_dir * noise_y[dir_mask]
            self._px[dir_mask] = self._reflect_bounds(
                self._px[dir_mask], 2.0, self.width - 2.0
            )
            self._py[dir_mask] = self._reflect_bounds(
                self._py[dir_mask], 2.0, self.height - 2.0
            )

        # 4. Stochastic blinking & irreversible single-step photobleaching
        # Exact continuous-time transition probabilities: 1 - exp(-rate * dt)
        # Do NOT irreversibly photobleach unobserved wells in the dark during catch-up.
        in_catchup = bool(getattr(self, "_in_catchup", False))
        p_blink = 1.0 - np.exp(-self.blink_rate * dt)
        p_recov = 1.0 - np.exp(-self.recovery_rate * dt)
        p_bleach = 0.0 if in_catchup else (1.0 - np.exp(-self.bleach_rate * dt))

        r_blink = self.rng.random(self.n_total)
        r_recov = self.rng.random(self.n_total)
        r_bleach = self.rng.random(self.n_total)

        was_bright = alive & self._bright
        was_dark = alive & (~self._bright)

        go_blink = was_bright & (r_blink < p_blink)
        go_bleach = was_bright & (~go_blink) & (r_bleach < p_bleach)
        go_recov = was_dark & (r_recov < p_recov)

        self._bright[go_blink] = False
        self._bleached[go_bleach] = True
        self._bright[go_bleach] = False
        self._bright[go_recov] = True

        # 4b. Steady-state binding / diffusive entry replenishment of bleached slots
        # Fresh unbleached molecules bind from the cytosolic pool or diffuse in from
        # the boundary at replenish_rate so emitter density stays realistic forever.
        if (not in_catchup) and self.replenish_rate > 0.0:
            eligible = self._bleached & (~go_bleach)
            if np.any(eligible):
                p_rep = 1.0 - np.exp(-self.replenish_rate * dt)
                do_rep = eligible & (self.rng.random(self.n_total) < p_rep)
                rep_idx = np.flatnonzero(do_rep)
                if len(rep_idx) > 0:
                    margin = 4.0
                    for idx in rep_idx:
                        pt = int(self._ptype[idx])
                        if pt == 0 and self.rng.random() < 0.5:
                            # Diffuse in from a world edge
                            edge = int(self.rng.integers(0, 4))
                            if edge == 0:
                                nx, ny = margin, float(self.rng.uniform(margin, self.height - margin))
                            elif edge == 1:
                                nx, ny = self.width - margin, float(self.rng.uniform(margin, self.height - margin))
                            elif edge == 2:
                                nx, ny = float(self.rng.uniform(margin, self.width - margin)), margin
                            else:
                                nx, ny = float(self.rng.uniform(margin, self.width - margin)), self.height - margin
                        else:
                            # Bind from cytosolic reservoir onto basal membrane
                            nx = float(self.rng.uniform(margin, self.width - margin))
                            ny = float(self.rng.uniform(margin, self.height - margin))
                        self._px[idx] = nx
                        self._py[idx] = ny
                        self._px_prev[idx] = nx
                        self._py_prev[idx] = ny
                        if pt == 1:
                            self._corral_cx[idx] = nx
                            self._corral_cy[idx] = ny
                        elif pt == 2:
                            self._directed_angle[idx] = float(self.rng.uniform(0.0, 2.0 * np.pi))
                            self._directed_phase[idx] = float(self.rng.uniform(0.0, 2.0 * np.pi))
                        self._pz[idx] = float(self._noise_rng.uniform(0.005, 0.145))
                        self._z_axial[idx] = float(np.exp(-self._pz[idx] / self._EVAN_DEPTH_UM))
                        self._intensity[idx] = float(
                            np.clip(self._noise_rng.lognormal(mean=-0.18, sigma=0.78), 0.16, 4.2)
                        )
                        self._bleached[idx] = False
                        self._bright[idx] = True
                    self._n_replenished += len(rep_idx)

        # 5. Out-of-focus cytosolic / solution particles (3D Brownian motion)
        if self._n_solution > 0:
            d_sol_xy = max(self.D_free * 1.4, 0.15)
            sig_sol_xy = np.sqrt(2.0 * d_sol_xy * dt) / s
            sig_sol_z = np.sqrt(2.0 * 0.04 * dt)
            self._sol_x += sig_sol_xy * self._bg_rng.standard_normal(self._n_solution)
            self._sol_y += sig_sol_xy * self._bg_rng.standard_normal(self._n_solution)
            self._sol_z += sig_sol_z * self._bg_rng.standard_normal(self._n_solution)
            self._sol_x = self._reflect_bounds(self._sol_x, 2.0, self.width - 2.0)
            self._sol_y = self._reflect_bounds(self._sol_y, 2.0, self.height - 2.0)
            self._sol_z = self._reflect_bounds(self._sol_z, 0.11, 1.82)
            # Gentle blinking for solution fluorophores
            r_sb = self._bg_rng.random(self._n_solution)
            sol_off = self._sol_bright & (r_sb < p_blink)
            sol_on = (~self._sol_bright) & (r_sb < p_recov)
            self._sol_bright[sol_off] = False
            self._sol_bright[sol_on] = True

        # 6. Slow coverslip debris bleaching (~10× slower; skipped in dark catch-up)
        if not in_catchup:
            self._debris_bleach *= np.float32(np.exp(-self.bleach_rate * 0.1 * dt))

        # 7. Z-drift
        self._accumulate_z_drift(dt)

    # ──────────────────────────────────────────────────────────────────────
    # Optical maps & camera readout caches (viewport resolution)
    # ──────────────────────────────────────────────────────────────────────

    def _get_illumination_map(self, mode: int, h: int, w: int) -> np.ndarray:
        """Cached 2D illumination profile (Gaussian beam + subtle TIRF fringes)."""
        key = (mode, h, w)
        cached = self._illum_cache.get(key)
        if cached is not None:
            return cached

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xx - w * 0.5) / (w * 0.5)
        yn = (yy - h * 0.5) / (h * 0.5)

        if mode == 0:
            # Widefield epifluorescence: gentle off-center Gaussian beam profile
            cx, cy = self._wf_hotspot
            r2 = (xn - cx) ** 2 + (yn - cy) ** 2
            illum = np.exp(-0.24 * r2).astype(np.float32)
            # Normalize center peak near ~1.08 so average across FOV is ~0.92
            illum *= 1.08
        else:
            # TIRF: realistic uneven Gaussian laser excitation dome (brighter center,
            # smooth radial falloff toward dark corners) + subtle evanescent gradient
            cx, cy = self._tirf_hotspot
            r2 = (xn - cx) ** 2 + (yn - cy) ** 2
            gauss = np.exp(-1.16 * r2).astype(np.float32)
            ca = float(np.cos(self._tirf_fringe_angle))
            sa = float(np.sin(self._tirf_fringe_angle))
            u = xn * ca + yn * sa
            evan_grad = (1.0 - 0.05 * u).astype(np.float32)
            fringes = (
                1.0 + 0.012 * np.sin(2.0 * np.pi * 4.2 * (u + 0.10 * r2) + self._tirf_fringe_phase)
            ).astype(np.float32)
            illum = (0.04 + 1.28 * gauss) * evan_grad * fringes

        self._illum_cache[key] = illum
        return illum

    def _make_viewport_fpn(self) -> np.ndarray:
        """Cached sCMOS/EMCCD fixed-pattern dark-frame offset at viewport scale."""
        shape = (self.viewport_height, self.viewport_width)
        if self._fpn_cache is not None and self._fpn_cache[0] == shape:
            return self._fpn_cache[1]
        fpn_rng = np.random.default_rng(self._seed_offset(7711))
        px_off = fpn_rng.normal(0.0, 1.1, shape).astype(np.float32)
        col_off = fpn_rng.normal(0.0, 0.35, (1, shape[1])).astype(np.float32)
        composite = px_off + col_off
        self._fpn_cache = (shape, composite)
        return composite

    def _get_hot_pixels(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Cached camera hot pixels (flat indices, dark-current amplitude at 50 ms)."""
        if self._hot_cache is not None and self._hot_cache[0] == shape:
            return self._hot_cache[1]
        h, w = shape
        hp_rng = np.random.default_rng(self._seed_offset(8822))
        n_hot = max(12, int(h * w * 1.2e-4))
        idx = hp_rng.choice(h * w, n_hot, replace=False)
        amp = hp_rng.uniform(18.0, 68.0, n_hot).astype(np.float32)
        self._hot_cache = (shape, (idx, amp))
        return idx, amp

    def _seed_offset(self, delta: int) -> int:
        # Derive deterministic sub-seed from pipeline RNG seed
        base = self._pipeline[0]._rng_seed if 0 in self._pipeline else 42
        return int((base or 42) + delta)

    def _sample_world_bg_texture(
        self, x0_w: float, y0_w: float, fov_world: float, out_h: int, out_w: int
    ) -> np.ndarray:
        """Sample world-anchored autofluorescence texture for current XY FOV."""
        th, tw = self._world_bg_tex.shape
        sx = (fov_world / self.width) * (tw / out_w)
        sy = (fov_world / self.height) * (th / out_h)
        tx = (x0_w / self.width) * tw
        ty = (y0_w / self.height) * th
        # Map output (x, y) -> source (tx + sx * x, ty + sy * y) via inverse affine
        M = np.array([[sx, 0.0, tx], [0.0, sy, ty]], dtype=np.float32)
        return cv2.warpAffine(
            self._world_bg_tex,
            M,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    # ──────────────────────────────────────────────────────────────────────
    # Fast vectorized sub-pixel Airy / Gaussian PSF splatting
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _splat_airy_gaussian(
        buf: np.ndarray,
        vx: float,
        vy: float,
        sigma: float,
        peak: float,
        abs_dz: float,
        add_airy_ring: bool,
    ) -> None:
        """Splat a single sub-pixel PSF (Gaussian core + optional 1st Airy / defocus ring)."""
        h, w = buf.shape
        if peak < 0.35 or sigma <= 0.1:
            return

        # Bounding box radius: wider when adding 1st Airy ring (~3.65 sigma)
        r_mult = 5.2 if add_airy_ring else 3.8
        r_px = max(4, int(np.ceil(sigma * r_mult)))
        cx_i = int(round(vx))
        cy_i = int(round(vy))
        x0 = max(0, cx_i - r_px)
        x1 = min(w, cx_i + r_px + 1)
        y0 = max(0, cy_i - r_px)
        y1 = min(h, cy_i + r_px + 1)
        if x0 >= x1 or y0 >= y1:
            return

        xs = np.arange(x0, x1, dtype=np.float32) - np.float32(vx)
        ys = np.arange(y0, y1, dtype=np.float32) - np.float32(vy)
        inv_2s2 = np.float32(0.5 / (sigma * sigma))

        if not add_airy_ring and abs_dz < 0.45:
            # Fast separable 1D Gaussian outer product (~10× faster than 2D exp)
            ex = np.exp(-(xs * xs) * inv_2s2)
            ey = np.exp(-(ys * ys) * inv_2s2)
            buf[y0:y1, x0:x1] += np.float32(peak) * np.outer(ey, ex)
            return

        # 2D radial distance on small patch for Airy diffraction ring or defocused Born-Wolf disk
        r2 = ys[:, None] * ys[:, None] + xs[None, :] * xs[None, :]
        if abs_dz >= 0.45:
            # Defocused PSF: soft Gaussian core blended with gentle outer bokeh ring
            r = np.sqrt(r2)
            inv_s = np.float32(1.0 / sigma)
            u = r * inv_s
            core = np.exp(-np.float32(0.5) * u * u)
            ring = np.exp(-np.float32(0.5) * ((u - np.float32(1.12)) / np.float32(0.62)) ** 2)
            rw = np.float32(min(0.18, 0.06 + 0.09 * (abs_dz - 0.45)))
            psf = (np.float32(1.0) - rw) * core + rw * ring
            buf[y0:y1, x0:x1] += np.float32(peak) * psf
        else:
            # Physically calibrated 1st Airy diffraction ring (I_ring / I_0 ≈ 0.0175 for circular aperture!)
            # Softly capped so bright coverslip fiducials never show cartoon bullseye rings.
            r = np.sqrt(r2)
            u = r * np.float32(1.0 / sigma)
            core = np.exp(-np.float32(0.5) * u * u)
            ring_amp = np.float32(0.016 * min(peak, 260.0) / max(peak, 1e-3))
            ring = ring_amp * np.exp(
                -np.float32(0.5) * ((u - np.float32(2.95)) / np.float32(0.46)) ** 2
            )
            buf[y0:y1, x0:x1] += np.float32(peak) * (core + ring)

    @staticmethod
    def _splat_motion_streak(
        buf: np.ndarray,
        vx0: float,
        vy0: float,
        vx1: float,
        vy1: float,
        sigma: float,
        peak: float,
        abs_dz: float,
        add_airy_ring: bool,
    ) -> None:
        """Splat a smooth exposure-integrated PSF from (vx0, vy0) to (vx1, vy1).

        Uses adaptive sub-sampling with spacing <= 0.42 * sigma evaluated via a
        single BLAS matrix multiply (ey @ ex) so fast-moving particles produce a
        completely smooth, ripple-free continuous streak (never discrete dots).
        """
        dx = vx1 - vx0
        dy = vy1 - vy0
        length = float(np.hypot(dx, dy))

        # Stationary or sub-PSF displacement: single exact Airy/Gaussian splat
        if length < 0.35 * sigma:
            SPTSim._splat_airy_gaussian(
                buf, 0.5 * (vx0 + vx1), 0.5 * (vy0 + vy1),
                sigma, peak, abs_dz, add_airy_ring,
            )
            return

        # Cap extreme displacement so single-step jumps stay physically plausible
        max_len = 14.0
        if length > max_len:
            mid_x = 0.5 * (vx0 + vx1)
            mid_y = 0.5 * (vy0 + vy1)
            half_scale = (0.5 * max_len) / length
            vx0 = mid_x - dx * half_scale
            vy0 = mid_y - dy * half_scale
            vx1 = mid_x + dx * half_scale
            vy1 = mid_y + dy * half_scale
            length = max_len

        h, w = buf.shape
        r_px = max(4, int(np.ceil(sigma * 3.8)))
        x0 = max(0, int(np.floor(min(vx0, vx1))) - r_px)
        x1 = min(w, int(np.ceil(max(vx0, vx1))) + r_px + 1)
        y0 = max(0, int(np.floor(min(vy0, vy1))) - r_px)
        y1 = min(h, int(np.ceil(max(vy0, vy1))) + r_px + 1)
        if x0 >= x1 or y0 >= y1:
            return

        # Adaptive dense sampling guarantees smooth Gaussian convolution of segment
        n_sub = int(np.clip(np.ceil(length / max(0.42 * sigma, 0.45)) + 1, 3, 28))
        fracs = (np.arange(n_sub, dtype=np.float32) + np.float32(0.5)) / np.float32(n_sub)
        sx = np.float32(vx0) + np.float32(vx1 - vx0) * fracs  # (n_sub,)
        sy = np.float32(vy0) + np.float32(vy1 - vy0) * fracs  # (n_sub,)

        xs = np.arange(x0, x1, dtype=np.float32)  # (wx,)
        ys = np.arange(y0, y1, dtype=np.float32)  # (hy,)
        inv_2s2 = np.float32(0.5 / (sigma * sigma))

        # Separable sum of n_sub 2D Gaussians via single (hy, n_sub) @ (n_sub, wx) matmul
        ey = np.exp(-((ys[:, None] - sy[None, :]) ** 2) * inv_2s2)
        ex = np.exp(-((sx[:, None] - xs[None, :]) ** 2) * inv_2s2)
        sub_amp = np.float32(peak / n_sub)
        buf[y0:y1, x0:x1] += sub_amp * (ey @ ex)

    # ──────────────────────────────────────────────────────────────────────
    # Core float32 viewport renderer & snap_frame pipeline
    # ──────────────────────────────────────────────────────────────────────

    def _compute_fov_geometry(self) -> tuple[float, float, float, float, float]:
        """Return (x0_world, y0_world, fov_world, scale_x, scale_y)."""
        out_w, out_h = self.viewport_width, self.viewport_height
        obj = self.current_objectiv
        fov_world = float(self._FOV_MAP.get(obj, min(512, self.width)))
        cx_world = float(self.camera_offset[0] + self._drift_accumulator[0]) + out_w * 0.5
        cy_world = float(self.camera_offset[1] + self._drift_accumulator[1]) + out_h * 0.5
        half = fov_world * 0.5
        x0_w = cx_world - half
        y0_w = cy_world - half
        scale_x = out_w / fov_world
        scale_y = out_h / fov_world
        return x0_w, y0_w, fov_world, scale_x, scale_y

    def _render_optical_field(
        self, mode: int, exposure: float, intensity: float, *, raw_only: bool = False
    ) -> tuple[np.ndarray, dict | None]:
        """Render pre-readout float32 optical field and readout metadata.

        Returns ``(array, None)`` when ``raw_only=True`` (clean photon field)
        or when channel lockout / zero signal produces a final ``uint8`` frame
        directly. Otherwise returns ``(optical_float32, meta)`` ready for
        SimBase spatial/illumination hooks and ``_apply_camera_readout()``.
        """
        out_h, out_w = self.viewport_height, self.viewport_width
        is_tirf = mode != 0
        exposure = float(max(exposure, 0.0))
        intensity = float(max(intensity, 0.0))

        # Check modality channel lockout (SimBase compatibility)
        modality = self._active_modality_profile()
        if modality.get("channels_allowed") is not None:
            fw = self.state_devices.get("Filter Wheel") if hasattr(self, "state_devices") else None
            label = (fw.get("label") or fw.get("Label") or "") if fw else ""
            if label not in modality["channels_allowed"]:
                return np.zeros((out_h, out_w), dtype=np.uint8), None

        exp_eff = min(exposure, modality.get("exposure_ceiling_ms", float("inf")))
        # Linear exposure & illumination scaling: nominal = (50 ms, intensity 1.0)
        signal_scale = (exp_eff / 50.0) * intensity
        if is_tirf:
            signal_scale *= self._brightness_scale_for_active_fluorophore()

        # Pure dark camera frame when illumination or exposure is zero
        if signal_scale <= 0.0:
            dark = np.full((out_h, out_w), self._DARK_OFFSET, dtype=np.float32)
            dark += self._make_viewport_fpn()
            idx, amp = self._get_hot_pixels((out_h, out_w))
            dark.reshape(-1)[idx] += amp * np.float32(exp_eff / 50.0)
            read_std = self._READ_STD_TIRF if is_tirf else self._READ_STD_WF
            dark += self._noise_rng.standard_normal((out_h, out_w), dtype=np.float32) * np.float32(read_std)
            return np.clip(dark, 0.0, 255.0).astype(np.uint8), None

        x0_w, y0_w, fov_world, scale_x, scale_y = self._compute_fov_geometry()
        scale = 0.5 * (scale_x + scale_y)  # 4.0 at 10x/40x, 8.0 at 100x, 2.0 at 20x

        # Modality / STED PSF narrowing multiplier
        psf_mult = float(modality.get("psf_sigma_mult", 1.0))
        sted_sat = self._active_sted_saturation()
        if sted_sat > 0.0:
            from virtual_microscope.pipeline.optical_pipeline import sted_psf_sigma_mult
            psf_mult *= sted_psf_sigma_mult(sted_sat)

        # Base diffraction-limited PSF sigma in viewport pixels (crisp 100x NA 1.49 spot)
        mag_factor = (scale / 4.0) ** 0.35
        base_sigma = (1.06 if is_tirf else 1.48) * mag_factor * psf_mult
        base_sigma = max(base_sigma, 0.80)
        # Defocus slope in viewport pixels per µm of axial offset |z - focal_plane|
        kz = 2.55 * mag_factor

        # Exposure-time fraction of last dynamics step for realistic exposure integration:
        # Brownian random walks broaden the circular PSF isotropically (no rigid dashes!),
        # while directed motor transport produces a subtle short elongation along its track.
        exp_sec = exp_eff * 1e-3
        dt_ref = max(self._last_dt, 1e-3)
        blur_frac_brownian = min(0.35, 0.35 * exp_sec / dt_ref)
        blur_frac_directed = min(0.42, 0.42 * exp_sec / dt_ref)

        # ── 1. Emitter photon buffer (nominal exp=50, int=1 units) ─────────
        emit_buf = np.zeros((out_h, out_w), dtype=np.float32)
        margin_vp = 48.0
        z_tissue = float(self.tissue_z)
        z_focal = float(self.focal_plane)

        # 1a. Tracked basal-membrane particles (n_free + n_confined + n_directed)
        amp_base = 245.0 if is_tirf else 165.0
        evan_inv = 1.0 / self._EVAN_DEPTH_UM

        for i in range(self.n_total):
            if self._bleached[i] or not self._bright[i]:
                continue

            vx1 = (self._px[i] - x0_w) * scale_x
            vy1 = (self._py[i] - y0_w) * scale_y
            if vx1 < -margin_vp or vx1 > out_w + margin_vp or vy1 < -margin_vp or vy1 > out_h + margin_vp:
                continue

            dx_w = self._px[i] - self._px_prev[i]
            dy_w = self._py[i] - self._py_prev[i]
            z_i = float(self._pz[i])
            abs_dz = abs((z_tissue + z_i) - z_focal)
            sig0 = base_sigma * float(self._psf_width_mult[i])
            sig_eff = min(float(np.hypot(sig0, kz * abs_dz)), 26.0)

            # Evanescent wave sectioning in TIRF vs full-volume excitation in widefield
            if is_tirf:
                axial_exc = float(np.exp(-z_i * evan_inv))
            else:
                axial_exc = 1.0

            if self._ptype[i] == 2:
                # Directed transport: subtle exposure streak along track
                vx0 = vx1 - dx_w * blur_frac_directed * scale_x
                vy0 = vy1 - dy_w * blur_frac_directed * scale_y
                flux_factor = (sig0 / sig_eff) ** 1.85
                peak = float(self._intensity[i]) * amp_base * axial_exc * flux_factor
                add_airy = (peak > 155.0) and (abs_dz < 0.35)
                self._splat_motion_streak(
                    emit_buf, vx0, vy0, vx1, vy1, sig_eff, peak, abs_dz, add_airy,
                )
            else:
                # Brownian / confined diffusion: isotropic random-walk PSF broadening
                # (keeps diffraction-limited single molecules authentically circular!)
                dr_vp = float(np.hypot(dx_w * scale_x, dy_w * scale_y)) * blur_frac_brownian
                sig_mot = min(float(np.hypot(sig_eff, 0.28 * dr_vp)), 26.0)
                flux_factor = (sig0 / sig_mot) ** 1.80
                peak = float(self._intensity[i]) * amp_base * axial_exc * flux_factor
                add_airy = (peak > 155.0) and (abs_dz < 0.35)
                self._splat_airy_gaussian(
                    emit_buf, vx1, vy1, sig_mot, peak, abs_dz, add_airy,
                )

        # 1b. Immobile coverslip aggregates / fiducial debris (z = 0 µm)
        debris_amp = 240.0 if is_tirf else 195.0
        abs_dz_glass = abs(z_tissue - z_focal)
        for j in range(len(self._debris_x)):
            vx = (self._debris_x[j] - x0_w) * scale_x
            vy = (self._debris_y[j] - y0_w) * scale_y
            if vx < -margin_vp or vx > out_w + margin_vp or vy < -margin_vp or vy > out_h + margin_vp:
                continue
            sig0 = base_sigma * float(self._debris_width[j])
            sig_eff = min(float(np.hypot(sig0, kz * abs_dz_glass)), 26.0)
            flux_factor = (sig0 / sig_eff) ** 1.85
            peak = float(self._debris_intensity[j]) * debris_amp * float(self._debris_bleach[j]) * flux_factor
            add_airy = (peak > 125.0) and (abs_dz_glass < 0.35)
            self._splat_airy_gaussian(emit_buf, vx, vy, sig_eff, peak, abs_dz_glass, add_airy)

        # 1c. Out-of-focus cytosolic / solution diffusing fluorophores (z ∈ [0.11, 1.82] µm)
        # Prominent as soft defocused halos in widefield; near-evanescent molecules show as
        # faint dim emitters in TIRF while deep solution molecules vanish exponentially!
        sol_amp = 155.0 if not is_tirf else 175.0
        for j in range(self._n_solution):
            if not self._sol_bright[j]:
                continue
            z_j = float(self._sol_z[j])
            if is_tirf:
                axial_exc = float(np.exp(-z_j * evan_inv))
                if axial_exc < 0.04:
                    continue
            else:
                axial_exc = float(np.exp(-z_j * 0.08))

            vx1 = (self._sol_x[j] - x0_w) * scale_x
            vy1 = (self._sol_y[j] - y0_w) * scale_y
            if vx1 < -margin_vp or vx1 > out_w + margin_vp or vy1 < -margin_vp or vy1 > out_h + margin_vp:
                continue

            abs_dz = abs((z_tissue + z_j) - z_focal)
            sig0 = base_sigma * 1.05
            sig_eff = min(float(np.hypot(sig0, kz * abs_dz)), 26.0)
            # Slightly softer flux exponent keeps widefield out-of-focus halos subtly visible
            flux_factor = (sig0 / sig_eff) ** 1.50
            peak = float(self._sol_intensity[j]) * sol_amp * axial_exc * flux_factor
            if peak < 1.2:
                continue

            dx_w = self._sol_x[j] - self._sol_x_prev[j]
            dy_w = self._sol_y[j] - self._sol_y_prev[j]
            dr_vp = float(np.hypot(dx_w * scale_x, dy_w * scale_y)) * blur_frac_brownian
            sig_mot = min(float(np.hypot(sig_eff, 0.25 * dr_vp)), 26.0)
            self._splat_airy_gaussian(
                emit_buf, vx1, vy1, sig_mot, peak, abs_dz, False,
            )

        # ── 2. Widefield out-of-focus glow & diffuse autofluorescence bg ───
        world_tex = self._sample_world_bg_texture(x0_w, y0_w, fov_world, out_h, out_w)
        if not is_tirf:
            # Widefield: broad out-of-focus haze around emitters + elevated cytosolic fog
            glow = fast_blur(emit_buf, 12.0 * mag_factor)
            bg = np.float32(self._BG_WIDEFIELD) * (np.float32(1.0) + np.float32(0.04) * world_tex)
            optical = emit_buf + np.float32(0.10) * glow + bg
        else:
            # TIRF: clean low basal background (only ~130 nm evanescent slice excited)
            bg = np.float32(self._BG_TIRF) * (np.float32(1.0) + np.float32(0.03) * world_tex)
            optical = emit_buf + bg

        # ── 3. Illumination spatial profile (vignette + subtle TIRF fringes) ─
        if raw_only:
            return np.maximum(optical, np.float32(0.0)), None

        illum = self._get_illumination_map(mode, out_h, out_w)
        optical *= illum

        # Optional Zernike AO aberration if DeformableMirror is active
        zernike = self._active_zernike_coeffs()
        if any(abs(c) > 1e-9 for c in zernike):
            from virtual_microscope.pipeline.optical_pipeline import zernike_to_psf_params
            pipe = self._pipeline[mode]
            psf_params = zernike_to_psf_params(zernike, max(base_sigma * 0.5, 0.8))
            optical = pipe._apply_psf(
                np.clip(optical, 0, 255).astype(np.uint8), psf_params=psf_params
            ).astype(np.float32)

        meta = {
            "mode": mode,
            "is_tirf": is_tirf,
            "exp_eff": exp_eff,
            "signal_scale": signal_scale,
            "mag_factor": mag_factor,
            "modality": modality,
        }
        return optical, meta

    def _apply_camera_readout(self, optical: np.ndarray, meta: dict) -> np.ndarray:
        """Apply photobleaching, linear exposure scaling, bloom, and EMCCD/sCMOS readout."""
        mode = meta["mode"]
        is_tirf = meta["is_tirf"]
        exp_eff = meta["exp_eff"]
        signal_scale = meta["signal_scale"]
        mag_factor = meta["mag_factor"]
        modality = meta["modality"]
        out_h, out_w = optical.shape[:2]

        # Optional cumulative pipeline photobleaching (if explicitly enabled)
        pipe = self._pipeline.get(mode)
        if pipe is not None and pipe.photobleach_rate > 0 and mode > 0:
            fluor = self._active_fluorophore()
            bleach_kx = float(fluor.bleach_kx) if fluor is not None else 1.0
            saved = pipe.photobleach_rate
            try:
                pipe.photobleach_rate = saved * modality.get("bleach_rate_mult", 1.0) * bleach_kx
                optical = pipe._apply_photobleach(
                    np.clip(optical, 0, 255).astype(np.uint8), exp_eff
                ).astype(np.float32)
            finally:
                pipe.photobleach_rate = saved

        # ── 4. Linear (exposure / 50) * intensity scaling ──────────────────
        optical = optical * np.float32(signal_scale)

        # Subtle over-saturation bloom halo on very bright saturated emitters
        if float(optical.max()) > 235.0:
            excess = np.clip(optical - np.float32(235.0), 0.0, None)
            halo = cv2.GaussianBlur(excess, (0, 0), max(2.0, 2.4 * mag_factor))
            optical = optical + np.float32(0.28) * halo

        # ── 5. EMCCD / sCMOS camera readout: offset + FPN + hot + noise ────
        frame = optical + np.float32(self._DARK_OFFSET)
        frame += self._make_viewport_fpn()

        idx, amp = self._get_hot_pixels((out_h, out_w))
        frame.reshape(-1)[idx] += amp * np.float32(exp_eff / 50.0)

        read_std = self._READ_STD_TIRF if is_tirf else self._READ_STD_WF
        shot_gain = self._SHOT_GAIN_TIRF if is_tirf else self._SHOT_GAIN_WF
        # Exact Poisson-Gaussian variance: Var = read_std^2 + shot_gain * signal
        noise_std = np.sqrt(
            np.float32(read_std * read_std)
            + np.float32(shot_gain) * np.maximum(optical, np.float32(0.0))
        )
        frame += self._noise_rng.standard_normal((out_h, out_w), dtype=np.float32) * noise_std

        # Soft highlight roll-off above 236 prevents flat clipped top-hat discs on bright fiducials
        over = np.maximum(frame - np.float32(236.0), np.float32(0.0))
        frame = np.minimum(frame, np.float32(236.0)) + np.float32(19.0) * (
            np.float32(1.0) - np.exp(-over / np.float32(36.0))
        )
        return np.clip(frame, 0.0, 255.0).astype(np.uint8)

    def _render_viewport_float(
        self, mode: int, exposure: float, intensity: float, *, raw_only: bool = False
    ) -> np.ndarray:
        """Render full physical viewport signal + optics + EMCCD/sCMOS readout."""
        optical, meta = self._render_optical_field(
            mode, exposure, intensity, raw_only=raw_only
        )
        if raw_only or meta is None:
            return optical
        optical = self._apply_off_axis_lateral_shift(optical)
        optical = self._apply_sample_rotation(optical)
        optical = self._apply_lightsheet_envelope(optical)
        optical = self._apply_sim_pattern(optical)
        return self._apply_camera_readout(optical, meta)

    def _update_mode(self):
        """Select Widefield (0) vs TIRF (1) from the Illumination optical-path device."""
        illum = self.state_devices.get("Illumination")
        if illum is not None:
            label = str(illum.get("label", illum.get("Label", ""))).strip().lower()
            if label == "tirf":
                self.mode = 1
                return
            if label == "widefield":
                self.mode = 0
                return
        super()._update_mode()

    def _is_tirf_illumination(self) -> bool:
        """True when an Illumination device is explicitly set to TIRF."""
        illum = self.state_devices.get("Illumination")
        if illum is None:
            return False
        label = str(illum.get("label", illum.get("Label", ""))).strip().lower()
        return label == "tirf"

    def get_sample_fluorophores(self) -> list:
        """Declare TagGFP2 single-molecule fluorophore (TIRF mode 1 if Illumination=TIRF)."""
        mode_id = 1 if self._is_tirf_illumination() else 0
        return [SampleFluorophore("molecules", mode_id, "TagGFP2")]

    def _spectral_state_key(self) -> tuple:
        """Include TIRF vs Widefield optical path in the spectral field cache key."""
        return super()._spectral_state_key() + (int(self._is_tirf_illumination()),)

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Clean empty glass coverslip (transparent single molecules have ~0 transmitted contrast)."""
        h, w = self.viewport_height, self.viewport_width
        zeros = np.zeros((h, w), dtype=np.float32)
        return OpticalPathField(
            opd=zeros,
            absorb=zeros,
            scatter=zeros,
            scale=float(self.current_objectiv) / 10.0,
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean pre-noise float32 single-molecule photon field for spectral mixing."""
        return self._render_viewport_float(
            mode_id,
            getattr(self, "_current_exposure", 50.0),
            1.0,
            raw_only=True,
        )

    def snap_frame(
        self, mask=None, exposure: float = 50.0, intensity: float = 1.0, **kwargs
    ) -> np.ndarray:
        """Capture a photorealistic widefield or TIRF single-particle camera frame."""
        self._update_mode()
        self._update_objectif()
        if mask is not None:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1
        self._current_exposure = float(exposure)

        modular_out = self._try_modular_snap(exposure, intensity)
        if modular_out is not None:
            return modular_out

        optical, meta = self._render_optical_field(self.mode, exposure, intensity)
        if meta is None:
            return optical
        optical = self._apply_off_axis_lateral_shift(optical)
        optical = self._apply_sample_rotation(optical)
        optical = self._apply_lightsheet_envelope(optical)
        optical = self._apply_sim_pattern(optical)
        return self._apply_camera_readout(optical, meta)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """SimBase abstract hook: render full-FOV clean frame for *mode*."""
        return self._render_viewport_float(mode, getattr(self, "_current_exposure", 50.0), 1.0)

    # ──────────────────────────────────────────────────────────────────────
    # Ground-truth & scoring API (preserved contracts)
    # ──────────────────────────────────────────────────────────────────────

    def get_visible_particles(self, at_objective: int = None) -> list:
        """Return list of currently visible tracked particle dicts for scoring."""
        if at_objective is None:
            at_objective = self.current_objectiv
        fov_px = self._FOV_MAP.get(at_objective, min(512, self.width))
        W, H = self.viewport_width, self.viewport_height
        cx_world = float(self.camera_offset[0] + self._drift_accumulator[0]) + W * 0.5
        cy_world = float(self.camera_offset[1] + self._drift_accumulator[1]) + H * 0.5
        half = fov_px * 0.5

        type_names = {0: "free", 1: "confined", 2: "directed"}
        result = []
        for i in range(self.n_total):
            in_fov = (
                abs(self._px[i] - cx_world) <= half
                and abs(self._py[i] - cy_world) <= half
            )
            p = {
                "idx": int(i),
                "x_world": float(self._px[i]),
                "y_world": float(self._py[i]),
                "z_um": float(self._pz[i]),
                "type": type_names[int(self._ptype[i])],
                "bright": bool(self._bright[i]),
                "bleached": bool(self._bleached[i]),
                "in_fov": in_fov,
            }
            if self._ptype[i] == 1:
                p["corral_cx"] = float(self._corral_cx[i])
                p["corral_cy"] = float(self._corral_cy[i])
            result.append(p)
        return result

    def get_gt_summary(self) -> dict:
        """Ground-truth summary for scoring."""
        n_active = int(np.sum(self._bright & ~self._bleached))
        return {
            "n_free": self.n_free,
            "n_confined": self.n_confined,
            "n_directed": self.n_directed,
            "n_total": self.n_total,
            "n_currently_active": n_active,
            "n_bleached": int(np.sum(self._bleached)),
            "n_replenished": int(self._n_replenished),
            "replenish_rate": float(self.replenish_rate),
            "D_free_um2s": self.gt_D_free,
            "D_confined_um2s": self.gt_D_confined,
            "confinement_radius_um": self.gt_confinement_radius,
            "directed_speed_ums": self.gt_directed_speed,
            "px_scale_um_per_px": self.PX_SCALE,
            "world_size_px": self.width,
            "world_size_um": self.width * self.PX_SCALE,
        }

    def step_autonomous(self, dt: float = 0.1) -> None:
        """Advance without SLM effects (for RealtimeEngine)."""
        self.step(dt)
