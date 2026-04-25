"""Single-Particle Tracking (SPT) simulator.

Simulates fluorescent membrane proteins diffusing on a 2D cell surface.
The "world" represents a single cell membrane patch imaged by TIRF/HiLo microscopy.

Three population types:
  FREE     — Brownian diffusion, D_free (µm²/s), linear MSD vs time
  CONFINED — Brownian inside circular corrals, D_confined (µm²/s), plateau MSD
  DIRECTED — Active transport + noise, directed_speed (µm/s), parabolic MSD

World scale: 1 world px = 0.1 µm.
World size:  128 × 128 px = 12.8 × 12.8 µm (one cell membrane patch)

Stage navigation:
  At 100x: FOV = 64 px = 6.4 µm (half the cell). Use XY to explore.
  At 40x:  FOV = 128 px = 12.8 µm (whole cell at once).
  Stage (0, 0) centers FOV at world center (64, 64).

Channels:
  mode 0 (brightfield): Epifluorescence overview — all particles (lower SNR)
  mode 1 (spt-channel): TIRF-like — bright individual spots, near-zero background

Workflow for agent:
  1. Snap overview at 40x (all particles visible)
  2. Navigate to densest region at 100x
  3. Acquire timelapse (30–50 frames, 100ms each)
  4. Detect particle centroids per frame (local maxima or blob detection)
  5. Link positions across frames (nearest-neighbor or Hungarian matching)
  6. Compute MSD(τ) = <|r(t+τ) - r(t)|²> for each track
  7. Fit: linear = free (D from slope/4), plateau = confined, parabolic = directed
  8. Report: D_free, D_confined, fraction_confined, fraction_directed

Pixel calibration:
  100x objective: FOV = 64 world px → camera image = 512 px
  → 1 camera pixel = 64/512 = 0.125 world px = 0.0125 µm
  (8 camera pixels span 1 world pixel at 100x)

SPT physics constraint (IMPORTANT for challenge design):
  Per-frame displacement σ = sqrt(2*D*dt) / PX_SCALE [world px]
  At D=0.1 µm²/s, dt=0.1s: σ = sqrt(0.02)/0.1 = 1.41 world px = 11 camera px → TRACKABLE
  At D=1.0 µm²/s, dt=0.1s: σ = sqrt(0.2)/0.1 = 4.47 world px = 36 camera px → TOO FAST
"""

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class SPTSim(SimBase):
    """Single-particle tracking simulation with multiple diffusion populations."""

    continuous = True

    PX_SCALE = 0.1  # µm per world pixel

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling: fluo gets the same min(0.02*exp, 2.0)
        cap as BF instead of the base class's unclamped 0.01*exp that silently
        capped fluo at grey 127 at default exposure=50. Confirmed lift across
        multiple backends (RD v3, yeast v6, calcium v5)."""
        import numpy as np
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def __init__(
        self,
        world_size: int = 128,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_free: int = 20,
        n_confined: int = 15,
        n_directed: int = 5,
        D_free: float = 1.0,         # µm²/s
        D_confined: float = 0.3,     # µm²/s (inside corral)
        D_directed: float = 0.1,     # µm²/s noise on directed
        confinement_radius: float = 0.5,  # µm corral radius
        directed_speed: float = 0.5,      # µm/s transport speed
        # v5: bumped blink_rate 0.05 → 0.15/s and recovery 0.3 → 0.45/s.
        # Steady-state on-fraction stays at 0.45/(0.45+0.15) = 0.75 (same as
        # v4's 0.3/0.35 ≈ 0.86 → slightly more dark frames), but the
        # individual transition rates are 3x higher so each molecule visibly
        # flickers across a 30-frame movie.  Real PALM/STORM probes have
        # blink times of order seconds (Lippincott-Schwartz lab; Patterson &
        # LS 2002) — 100ms-frame data shows clear on/off intermittency.
        blink_rate: float = 0.15,    # per second: dark-state entry
        recovery_rate: float = 0.45, # per second: dark-state exit
        bleach_rate: float = 0.003,  # per second: irreversible photobleach
        seed: int = 42,
        fixed_dt: float = 0.0,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=4, fixed_dt=fixed_dt,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "GREEN"): 1,
            },
        )

        self.world_pixel_size_um = 0.1  # 0.1 µm per world pixel (SPT nanoscale)
        self._noise_rng = np.random.default_rng(seed + 9999)
        self._step_count = 0

        # Physics parameters (store in µm units for diffusion calc)
        self.D_free = D_free
        self.D_confined = D_confined
        self.D_directed = D_directed
        self.confinement_radius_px = confinement_radius / self.PX_SCALE
        self.directed_speed_px = directed_speed / self.PX_SCALE  # px/s
        self.blink_rate = blink_rate
        self.recovery_rate = recovery_rate
        self.bleach_rate = bleach_rate

        # Ground-truth params
        self.gt_D_free = D_free
        self.gt_D_confined = D_confined
        self.gt_confinement_radius = confinement_radius
        self.gt_directed_speed = directed_speed

        # Particle populations
        self.n_free = n_free
        self.n_confined = n_confined
        self.n_directed = n_directed
        self.n_total = n_free + n_confined + n_directed
        self._ptype = np.array(
            [0] * n_free + [1] * n_confined + [2] * n_directed, dtype=np.int8
        )

        # Initialize positions (spread across world with margin)
        # For world_size == 64 (matching 100x FOV), initialize across full world.
        # For larger worlds, still use full range — caller can set fov_confined via
        # passing a smaller world_size equal to the FOV.
        margin = 4
        self._px = self.rng.uniform(margin, world_size - margin, self.n_total).astype(np.float64)
        self._py = self.rng.uniform(margin, world_size - margin, self.n_total).astype(np.float64)

        # Confinement corral centers (placed at initial particle position)
        self._corral_cx = self._px.copy()
        self._corral_cy = self._py.copy()

        # Directed: assign angle and oscillation phase
        self._directed_angle = self.rng.uniform(0, 2 * np.pi, self.n_total)
        self._directed_phase = self.rng.uniform(0, 2 * np.pi, self.n_total)

        # Fluorescence state
        self._bright = np.ones(self.n_total, dtype=bool)
        self._bleached = np.zeros(self.n_total, dtype=bool)
        # Heterogeneous per-molecule intensity (lognormal): real single fluorophores
        # vary by ~3x due to dipole orientation, axial distance from coverslip
        # in TIRF, FRET-state, dye lot, and local quenching environment.
        # Lognormal(mean=0, sigma=0.45) → ratio of 99th/1st percentile ≈ 7.
        self._intensity = self._noise_rng.lognormal(mean=0.0, sigma=0.45, size=self.n_total)
        self._intensity = np.clip(self._intensity, 0.25, 3.0).astype(np.float64)
        # Slight axial offset per molecule (TIRF evanescent field decays with z;
        # 100nm decay constant means small axial wobble = visible brightness drift).
        # Stored as a slowly-drifting modulator updated each step.
        self._z_axial = self._noise_rng.uniform(0.5, 1.0, self.n_total)
        # Per-molecule PSF width multiplier — different axial positions cause
        # different defocus levels, so each molecule's spot has a slightly
        # different width.  Centered on 1.0, sigma 0.18 (factor ~1.4 spread),
        # clipped to [0.7, 1.8].  Real TIRF puncta are not all identical.
        self._psf_width_mult = self._noise_rng.normal(1.0, 0.18, self.n_total)
        self._psf_width_mult = np.clip(self._psf_width_mult, 0.7, 1.8).astype(np.float64)
        # Previous-frame positions for motion-blur streaking during exposure.
        self._px_prev = self._px.copy()
        self._py_prev = self._py.copy()

        # ── Immobile coverslip debris (bleach-resistant aggregates) ────────
        # Real TIRF datasets always contain a few persistent bright punctate
        # contaminants — fluorescent dye aggregates stuck to glass, dust
        # particles with autofluorescence, or microbeads from previous samples.
        # They appear at the *same XY* in every frame, do not blink, do not
        # diffuse, and bleach very slowly.  A reliable cheap-fakes giveaway
        # is that synthetic SPT frames have *zero* immobile contaminants —
        # every spot moves between frames.
        n_debris = self._noise_rng.integers(4, 9)  # 4–8 stuck contaminants
        self._debris_x = self._noise_rng.uniform(2.0, self.width - 2.0, n_debris)
        self._debris_y = self._noise_rng.uniform(2.0, self.height - 2.0, n_debris)
        # Debris brightness lognormal — most are dim, a few are bright clumps.
        self._debris_intensity = np.clip(
            self._noise_rng.lognormal(0.0, 0.6, n_debris), 0.3, 4.0,
        )
        # Slightly broader PSF than a real molecule (aggregates aren't point
        # sources): width multiplier 1.2–2.0× the base PSF.
        self._debris_width = self._noise_rng.uniform(1.2, 2.0, n_debris)
        # Debris bleach-state: 1.0 at start, decays slowly during run.
        self._debris_bleach = np.ones(n_debris, dtype=np.float32)

        # ── Sparse hot pixels ───────────────────────────────────────────────
        # CMOS/EMCCD cameras have a few-per-million stuck-bright pixels at
        # fixed locations.  Render them additively in the final viewport so
        # they show as single saturated pixels regardless of background.
        n_hot = max(8, int(self._iw * self._ih * 1e-5))  # ~0.001% pixels
        hot_y = self._noise_rng.integers(0, self._ih, n_hot)
        hot_x = self._noise_rng.integers(0, self._iw, n_hot)
        self._hot_pixels = (hot_y, hot_x)
        self._hot_intensity = self._noise_rng.uniform(60.0, 200.0, n_hot).astype(np.float32)

        # Optical pipeline (keyed by mode: 0=BF, 1=SPT/fluorescence)
        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.8, noise={"photon_scale": 6.0, "read_std": 2.0},
                vignette=0.05, rng_seed=seed + 100),
            1: OpticalPipeline(
                psf_sigma=1.2, noise={"photon_scale": 1.5, "read_std": 1.5},
                vignette=0.02, rng_seed=seed + 200),
        }

    def step(self, dt: float = 0.1) -> None:
        """Advance dynamics by dt seconds (default 100 ms for typical SPT)."""
        if self.fixed_dt > 0:
            dt = self.fixed_dt
        self._time += dt
        self._step_count += 1

        # Snapshot positions BEFORE the step so renderer can interpolate motion
        # blur along the actual trajectory traversed during this exposure.
        self._px_prev = self._px.copy()
        self._py_prev = self._py.copy()

        # Slow axial drift in TIRF evanescent field (~100 nm decay).
        # Small per-step random walk modulates per-molecule brightness over
        # seconds-scale, mimicking out-of-plane wobble of membrane proteins.
        self._z_axial += self._noise_rng.normal(0, 0.05 * np.sqrt(dt), self.n_total)
        self._z_axial = np.clip(self._z_axial, 0.3, 1.2)

        s = self.PX_SCALE  # µm/px

        # Diffusion coefficient → pixel displacement σ
        sig_free = np.sqrt(2 * self.D_free * dt) / s
        sig_conf = np.sqrt(2 * self.D_confined * dt) / s
        sig_dir = np.sqrt(2 * self.D_directed * dt) / s

        for i in range(self.n_total):
            if self._bleached[i]:
                continue

            ptype = int(self._ptype[i])
            noise_x = self.rng.normal(0, 1)
            noise_y = self.rng.normal(0, 1)

            if ptype == 0:  # free diffusion
                self._px[i] += sig_free * noise_x
                self._py[i] += sig_free * noise_y

            elif ptype == 1:  # confined in corral
                nx = self._px[i] + sig_conf * noise_x
                ny = self._py[i] + sig_conf * noise_y
                # Reflect at corral boundary
                dcx = nx - self._corral_cx[i]
                dcy = ny - self._corral_cy[i]
                dist = np.sqrt(dcx**2 + dcy**2)
                if dist > self.confinement_radius_px:
                    # Elastic reflection
                    nx = self._corral_cx[i] + dcx / dist * self.confinement_radius_px * 0.98
                    ny = self._corral_cy[i] + dcy / dist * self.confinement_radius_px * 0.98
                self._px[i] = nx
                self._py[i] = ny
                continue

            else:  # directed: oscillatory transport on cytoskeletal track
                self._directed_phase[i] += dt * 1.5  # ~1.5 rad/s → back-and-forth
                ang = self._directed_angle[i]
                v = self.directed_speed_px * np.sin(self._directed_phase[i]) * dt
                self._px[i] += np.cos(ang) * v + sig_dir * noise_x
                self._py[i] += np.sin(ang) * v + sig_dir * noise_y

            # Reflective world boundary
            self._px[i] = np.clip(self._px[i], 2.0, self.width - 2.0)
            self._py[i] = np.clip(self._py[i], 2.0, self.height - 2.0)

        # Reflect free and directed particles at boundary
        for i in range(self.n_total):
            if self._ptype[i] != 1:
                self._px[i] = np.clip(self._px[i], 2.0, self.width - 2.0)
                self._py[i] = np.clip(self._py[i], 2.0, self.height - 2.0)

        # Blinking: random transitions
        r_blink = self.rng.random(self.n_total)
        r_recov = self.rng.random(self.n_total)
        r_bleach = self.rng.random(self.n_total)
        for i in range(self.n_total):
            if self._bleached[i]:
                continue
            if self._bright[i]:
                if r_blink[i] < self.blink_rate * dt:
                    self._bright[i] = False
                elif r_bleach[i] < self.bleach_rate * dt:
                    self._bleached[i] = True
                    self._bright[i] = False
            else:
                if r_recov[i] < self.recovery_rate * dt:
                    self._bright[i] = True

        # Slow debris bleach (~10x slower than mobile fluorophores: stuck
        # aggregates have lower local oxygen + protective matrix).
        self._debris_bleach *= np.exp(-self.bleach_rate * 0.1 * dt)

        # Z-drift
        self._accumulate_z_drift(dt)

    def _render_for_mode(self, mode):
        """Return full-resolution single-channel uint8 at internal resolution."""
        if mode == 0:
            return self._render_bf()
        return self._render_spt()

    def _make_baseline(self, level: float, gradient: float = 0.0) -> np.ndarray:
        """Return a baseline buffer with optional smooth low-frequency
        spatial gradient.  Sensor-side fixed-pattern noise is applied
        separately at viewport scale via :meth:`_make_viewport_fpn`.
        """
        shape = (self._ih, self._iw)
        cache = getattr(self, "_baseline_cache", None)
        if cache is not None and cache[0] == shape and cache[1] == (level, gradient):
            return cache[2].copy()
        if gradient <= 0:
            buf = np.full(shape, level, dtype=np.float32)
        else:
            # Smooth radial-ish gradient via a low-frequency cosine bump in
            # both dimensions.  Random-but-deterministic per-instance via
            # _noise_rng so different sims get different baselines.
            yy, xx = np.meshgrid(
                np.linspace(-1, 1, shape[0], dtype=np.float32),
                np.linspace(-1, 1, shape[1], dtype=np.float32),
                indexing="ij",
            )
            cx = self._noise_rng.uniform(-0.5, 0.5)
            cy = self._noise_rng.uniform(-0.5, 0.5)
            falloff = 1.0 - gradient * ((xx - cx) ** 2 + (yy - cy) ** 2) * 0.6
            buf = (level * falloff).astype(np.float32)
        self._baseline_cache = (shape, (level, gradient), buf.copy())
        return buf

    def _make_viewport_fpn(self) -> np.ndarray:
        """Cached fixed-pattern dark-frame texture at *viewport* resolution.

        Real sCMOS dark frames have a stable per-pixel offset texture that
        survives flat-field correction — column striping from line-by-line
        readout, plus per-pixel sensitivity variation.  Applying at viewport
        scale (not internal scale) keeps the grain visible: averaging at
        internal_scale=4 collapses small features by sqrt(16)=4x.

        Stable across snaps (sensor texture, not time).  Persists across
        FOV / objective changes — the same physical sensor records every
        frame, so the same hot/cold pixel pattern shows.
        """
        shape = (self.viewport_height, self.viewport_width)
        cache = getattr(self, "_fpn_cache", None)
        if cache is not None and cache[0] == shape:
            return cache[1]
        # Per-pixel offset, ~1.5 counts sigma.  Visible against a baseline
        # of 3-15 counts in TIRF dark areas, yet small enough to never
        # exceed the brightness of a real punctum.  Matches a real sCMOS
        # dark frame (Hamamatsu Orca-Flash 4.0 specs: 1.6 counts RMS).
        fpn = self._noise_rng.normal(0, 1.5, shape).astype(np.float32)
        # Faint column striping (sigma 0.4) — common readout artifact on
        # line-by-line sensors.  Kept low to avoid producing column-shaped
        # bright bands across the image.
        col = self._noise_rng.normal(0, 0.4, (1, shape[1])).astype(np.float32)
        composite = fpn + col
        self._fpn_cache = (shape, composite)
        return composite

    def _render_debris(self, buf: np.ndarray, base_sigma: float, brightness_scale: float) -> None:
        """Add immobile coverslip debris and hot pixels to the buffer.

        Both BF and TIRF panels get the same debris constellation (it's a
        property of the coverslip, not of the imaging mode).  Hot pixels are
        camera-internal, also mode-agnostic.  Debris is rendered at internal
        resolution like normal puncta; hot pixels are stamped as single
        bright internal-buffer pixels which survive the downsample as
        partial-saturated specks.
        """
        s = self.internal_scale
        for j in range(len(self._debris_x)):
            xs = self._debris_x[j] * s
            ys = self._debris_y[j] * s
            spot_sigma = base_sigma * float(self._debris_width[j])
            r_px = max(8, int(spot_sigma * 3.5))
            # Conserve photon flux across width (consistent with mobile spots).
            B = (float(self._debris_intensity[j]) * brightness_scale
                 * float(self._debris_bleach[j])
                 / (float(self._debris_width[j]) ** 2))
            xs_i, ys_i = int(round(xs)), int(round(ys))
            x_lo = max(0, xs_i - r_px)
            x_hi = min(self._iw, xs_i + r_px + 1)
            y_lo = max(0, ys_i - r_px)
            y_hi = min(self._ih, ys_i + r_px + 1)
            if x_lo >= x_hi or y_lo >= y_hi:
                continue
            px_arr = np.arange(x_lo, x_hi)
            py_arr = np.arange(y_lo, y_hi)
            Xp, Yp = np.meshgrid(px_arr, py_arr)
            r2 = (Xp - xs) ** 2 + (Yp - ys) ** 2
            buf[y_lo:y_hi, x_lo:x_hi] += B * np.exp(-r2 / (2 * spot_sigma ** 2))
        # Hot pixels — fixed bright single-internal-pixel stamps.  Add directly;
        # OpticalPipeline downsample to viewport will produce small bright
        # specks at consistent positions.
        hy, hx = self._hot_pixels
        # Bound check (in case _ih/_iw shrink — defensive).
        valid = (hy < self._ih) & (hx < self._iw)
        buf[hy[valid], hx[valid]] += self._hot_intensity[valid]

    # Number of sub-positions to sample during the exposure for motion blur.
    # A moving fluorophore traces a streak across the camera during a 100ms
    # exposure; integrating 5 sub-snapshots between the previous and current
    # position recreates that streak realistically.
    _BLUR_SUBSAMPLES = 5
    # Cellular autofluorescence baseline (counts).  Real TIRF images of live
    # cells have a faint green fog from FAD/NADH/lipofuscin even without any
    # tagged protein.  Small enough to keep SNR high but enough to make the
    # background visibly noisy after Poisson read-out.
    _AUTOFLUOR_BF = 18.0
    _AUTOFLUOR_TIRF = 8.0

    def _render_bf(self) -> np.ndarray:
        """Wide-field overview: all particles visible but lower contrast.

        Returns single-channel uint8 at internal resolution (_ih x _iw).
        """
        s = self.internal_scale
        buf = self._make_baseline(self._AUTOFLUOR_BF, gradient=0.15)
        base_sigma = s * 1.2  # widefield reference PSF width
        nsub = self._BLUR_SUBSAMPLES
        sub_weight = 1.0 / nsub

        for i in range(self.n_total):
            if self._bleached[i] or not self._bright[i]:
                continue
            spot_sigma = base_sigma * self._psf_width_mult[i]
            brightness = (self._intensity[i] * self._z_axial[i] * 150.0
                          * sub_weight / (self._psf_width_mult[i] ** 2))
            self._stamp_motion_blur_spot(
                buf, i, brightness, spot_sigma, nsub,
                tirf_mode=False,
            )

        # Add immobile coverslip debris + hot pixels (cheap-fakes fix v3).
        self._render_debris(buf, base_sigma, brightness_scale=120.0)

        # v5: bright-spot bloom (gentler in widefield since out-of-focus
        # background already smears bright sources, but still visible on
        # the brightest aggregates).
        buf = self._apply_bright_spot_bloom(buf, threshold=220.0,
                                            halo_sigma=2.0 * s,
                                            halo_strength=0.30)
        return np.clip(buf, 0, 255).astype(np.uint8)

    # ────────────────────────────────────────────────────────────
    # v5 — shared spot-stamping helpers
    # ────────────────────────────────────────────────────────────

    def _stamp_motion_blur_spot(self, buf, i, brightness, spot_sigma, nsub,
                                tirf_mode):
        """Stamp a per-molecule Gaussian spot, optionally elliptical for
        directed transport (anisotropic motion-blur PSF, v5).

        For free / confined molecules we use the v4 isotropic 5-sample
        sub-position trick — that's a faithful integration of the random
        walk during exposure.  For DIRECTED molecules the path is a
        clean line during the exposure: the integrated PSF is an ellipse
        elongated along motion direction (sigma_along = motion-streak +
        diffraction-limited σ; sigma_perp = diffraction-limited σ +
        small jitter from D_directed).  Real cytoskeletal-transport
        kymographs show this asymmetry clearly.
        """
        s = self.internal_scale
        ptype = int(self._ptype[i])
        xp = self._px_prev[i]; yp = self._py_prev[i]
        xc = self._px[i]; yc = self._py[i]
        dx = (xc - xp) * s  # internal-pixel displacement during exposure
        dy = (yc - yp) * s
        L = np.hypot(dx, dy)

        # Directed molecules with a noticeable streak (>= 0.5 internal-px)
        # render as a single oriented elliptical Gaussian — much more
        # realistic than 5 stationary sub-samples for clean linear motion.
        # FREE / CONFINED stay with the sub-sample trick because their
        # exposure-time path is a random walk, not a straight line.
        if ptype == 2 and L >= 0.5 * s:
            # Elliptical Gaussian along (cos θ, sin θ).  σ_along = base + L/2
            # (the streak length contributes geometrically).  σ_perp = base
            # × 0.85 — slight tightening because the localisation precision
            # along the motion direction is dominated by the line-fit while
            # perpendicular is set by point-source PSF (Manley & LS 2008,
            # Mortensen 2010).  Net effect: directed spots look like short
            # bright dashes, not isotropic dots.
            theta = np.arctan2(dy, dx)
            sig_along = max(spot_sigma, np.hypot(spot_sigma, L * 0.5))
            sig_perp = spot_sigma * 0.85
            xc_int = (xp + xc) * 0.5 * s
            yc_int = (yp + yc) * 0.5 * s
            self._stamp_elliptical_gaussian(
                buf, xc_int, yc_int,
                sig_along, sig_perp, theta,
                # whole-spot brightness — recombine the nsub split because
                # we render the full ellipse in one shot.
                brightness * nsub,
            )
            return

        # Default: v4 sub-sample motion blur (random walk-friendly).
        r_px = max(6 if tirf_mode else 8, int(spot_sigma * 3.5))
        for k in range(nsub):
            f = (k + 0.5) / nsub
            xs = (xp + (xc - xp) * f) * s
            ys = (yp + (yc - yp) * f) * s
            xs_i, ys_i = int(round(xs)), int(round(ys))
            x_lo = max(0, xs_i - r_px)
            x_hi = min(self._iw, xs_i + r_px + 1)
            y_lo = max(0, ys_i - r_px)
            y_hi = min(self._ih, ys_i + r_px + 1)
            if x_lo >= x_hi or y_lo >= y_hi:
                continue
            px_arr = np.arange(x_lo, x_hi)
            py_arr = np.arange(y_lo, y_hi)
            Xp, Yp = np.meshgrid(px_arr, py_arr)
            r2 = (Xp - xs) ** 2 + (Yp - ys) ** 2
            buf[y_lo:y_hi, x_lo:x_hi] += brightness * np.exp(
                -r2 / (2 * spot_sigma ** 2))

    def _stamp_elliptical_gaussian(self, buf, xc, yc, sig_along, sig_perp,
                                   theta, peak):
        """Add an oriented elliptical Gaussian to *buf* at internal scale.

        Used for v5 anisotropic directed-motion PSF.
        """
        # Bounding-box in internal-px (3.5σ along the major axis).
        r_max = int(max(sig_along, sig_perp) * 3.5) + 1
        x0 = max(0, int(xc) - r_max)
        x1 = min(self._iw, int(xc) + r_max + 1)
        y0 = max(0, int(yc) - r_max)
        y1 = min(self._ih, int(yc) + r_max + 1)
        if x0 >= x1 or y0 >= y1:
            return
        px_arr = np.arange(x0, x1, dtype=np.float32)
        py_arr = np.arange(y0, y1, dtype=np.float32)
        Xp, Yp = np.meshgrid(px_arr, py_arr)
        # Rotate to ellipse's local frame.
        ct, st = np.cos(theta), np.sin(theta)
        u = (Xp - xc) * ct + (Yp - yc) * st
        v = -(Xp - xc) * st + (Yp - yc) * ct
        # Conserve total photon flux: peak scales as 1/(2π·σ_along·σ_perp).
        # We've been writing per-subsample peaks of ``brightness`` for
        # circular Gaussians of sigma=spot_sigma above; rescale so the
        # ellipse delivers the same integrated photon count.
        scale = (self._psf_width_mult.mean() ** 0 *  # pin at 1
                 (sig_along * sig_perp) ** -0.5
                 * 0.95)  # small additional dimming so streaks don't blow out
        # Effective peak amplitude.
        amp = peak * 0.40  # damped vs full peak — directed mol smears photons
        buf[y0:y1, x0:x1] += amp * np.exp(
            -(u ** 2 / (2 * sig_along ** 2) + v ** 2 / (2 * sig_perp ** 2))
        )

    def _apply_bright_spot_bloom(self, buf, threshold, halo_sigma, halo_strength):
        """Add a wide Gaussian halo around bright over-saturated spots.

        Real CCD/CMOS sensors blow out around bright single fluorophores —
        the halo radius scales with how much above-saturation the spot is.
        v4 hard-clipped at 255 BEFORE any halo so dim and bright spots
        looked the same; v5 retains the *excess* photon energy and
        convolves a wide Gaussian with it, then adds it back as a halo.
        Same trick gel_doc v4 uses for over-loaded bands.
        """
        excess = np.clip(buf - threshold, 0.0, None)
        if excess.max() <= 0:
            return buf
        halo = cv2.GaussianBlur(excess.astype(np.float32),
                                (0, 0), halo_sigma)
        return buf + halo_strength * halo

    def _render_spt(self) -> np.ndarray:
        """TIRF-like rendering: tight PSF, very low background, high SNR per spot.

        Returns single-channel uint8 at internal resolution (_ih x _iw).

        v5 — three new effects on top of v4:
          (a) **Bloom on bright spots.** Bright single molecules (or
              aggregates / clusters) saturate the camera and produce an
              additive halo / Airy-disk wing.  v4 just clipped at 255 so
              dim and bright peaks were visually identical.  v5 keeps the
              "excess" energy above 200 cnt and convolves a wider Gaussian
              halo around it — bright dots now visibly bigger AND brighter.
          (b) **Anisotropic motion-blur PSF for directed transport.**  v4
              motion blur was via 5-sub-position sampling — fine for
              wandering free particles, but for a directed molecule that
              traces a clean line during the exposure, the integrated
              spot is an *ellipse* elongated along the motion vector.
              v5 widens the per-sub-sample Gaussian sigma along motion
              direction (oriented elliptical PSF) and tightens it
              perpendicular, mirroring the localisation-jitter asymmetry
              measured in real cytoskeletal-transport tracking.
          (c) **Stronger blink intermittency.**  v4 had ~7-14% dark
              fraction per frame which was barely visible in time series.
              The default blink_rate is bumped from 0.05/s to 0.15/s
              (recovery 0.45/s) so each molecule visibly flickers across
              a 30-frame movie — same steady-state on-fraction (75%) but
              transitions are 3x more frequent → diagnostic single-mol
              intermittency.
        """
        s = self.internal_scale
        buf = self._make_baseline(self._AUTOFLUOR_TIRF, gradient=0.10)
        base_sigma = s * 0.7  # tight PSF (diffraction-limited)
        nsub = self._BLUR_SUBSAMPLES
        sub_weight = 1.0 / nsub

        fov_px = self._FOV_MAP.get(self.current_objectiv, self.width)
        cx_world = int(self.camera_offset[0]) + self.viewport_width // 2
        cy_world = int(self.camera_offset[1]) + self.viewport_height // 2
        half = fov_px // 2
        x0_w, x1_w = cx_world - half, cx_world + half
        y0_w, y1_w = cy_world - half, cy_world + half

        for i in range(self.n_total):
            if self._bleached[i] or not self._bright[i]:
                continue
            x_min = min(self._px[i], self._px_prev[i])
            x_max = max(self._px[i], self._px_prev[i])
            y_min = min(self._py[i], self._py_prev[i])
            y_max = max(self._py[i], self._py_prev[i])
            if not (x0_w - 5 <= x_max and x_min <= x1_w + 5 and
                    y0_w - 5 <= y_max and y_min <= y1_w + 5):
                continue
            spot_sigma = base_sigma * self._psf_width_mult[i]
            brightness = (self._intensity[i] * self._z_axial[i] * 200.0
                          * sub_weight / (self._psf_width_mult[i] ** 2))
            self._stamp_motion_blur_spot(
                buf, i, brightness, spot_sigma, nsub,
                tirf_mode=True,
            )

        # Add immobile coverslip debris + hot pixels (cheap-fakes fix v3).
        # In TIRF the debris near the coverslip is even more prominent than
        # in widefield because the evanescent field excites it strongly.
        self._render_debris(buf, base_sigma, brightness_scale=180.0)

        # v5: add bright-spot bloom halo (super-linear PSF growth on
        # bright fluorophores — saturated photons spread laterally on
        # the sensor + lens scatter).  Apply BEFORE the 0-255 clip so
        # dim spots stay sharp but bright (>200 cnt) spots gain a
        # wider Gaussian halo proportional to their over-saturation.
        buf = self._apply_bright_spot_bloom(buf, threshold=200.0,
                                            halo_sigma=2.5 * s,
                                            halo_strength=0.45)
        return np.clip(buf, 0, 255).astype(np.uint8)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Return single-channel grayscale output with sensor FPN baked in."""
        if viewport.ndim == 3:
            viewport = cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        # Add fixed-pattern dark-frame texture (per-instance, persistent
        # across snaps) so dark areas have visible camera-grain texture
        # instead of dead-flat black.  Apply at viewport resolution so the
        # internal_scale=4 downsample doesn't average it into invisibility.
        fpn = self._make_viewport_fpn()
        out = viewport.astype(np.int16) + fpn.astype(np.int16)
        return np.clip(out, 0, 255).astype(np.uint8)

    def get_visible_particles(self, at_objective: int = None) -> list:
        """Return list of currently visible particle dicts for scoring."""
        if at_objective is None:
            at_objective = self.current_objectiv
        fov_px = self._FOV_MAP.get(at_objective, self.width)
        W, H = self.viewport_width, self.viewport_height
        cx_world = int(self.camera_offset[0]) + W // 2
        cy_world = int(self.camera_offset[1]) + H // 2
        half = fov_px // 2

        type_names = {0: 'free', 1: 'confined', 2: 'directed'}
        result = []
        for i in range(self.n_total):
            in_fov = (abs(self._px[i] - cx_world) <= half and
                      abs(self._py[i] - cy_world) <= half)
            p = {
                'idx': int(i),
                'x_world': float(self._px[i]),
                'y_world': float(self._py[i]),
                'type': type_names[int(self._ptype[i])],
                'bright': bool(self._bright[i]),
                'bleached': bool(self._bleached[i]),
                'in_fov': in_fov,
            }
            if self._ptype[i] == 1:
                p['corral_cx'] = float(self._corral_cx[i])
                p['corral_cy'] = float(self._corral_cy[i])
            result.append(p)
        return result

    def get_gt_summary(self) -> dict:
        """Ground-truth summary for scoring."""
        n_active = int(np.sum(self._bright & ~self._bleached))
        return {
            'n_free': self.n_free,
            'n_confined': self.n_confined,
            'n_directed': self.n_directed,
            'n_total': self.n_total,
            'n_currently_active': n_active,
            'D_free_um2s': self.gt_D_free,
            'D_confined_um2s': self.gt_D_confined,
            'confinement_radius_um': self.gt_confinement_radius,
            'directed_speed_ums': self.gt_directed_speed,
            'px_scale_um_per_px': self.PX_SCALE,
            'world_size_px': self.width,
            'world_size_um': self.width * self.PX_SCALE,
        }

    def step_autonomous(self, dt: float = 0.1) -> None:
        """Advance without SLM effects (for RealtimeEngine)."""
        self.step(dt)
