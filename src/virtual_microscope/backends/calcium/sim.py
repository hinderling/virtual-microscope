"""
CalciumSim — Calcium wave propagation backend.

A FitzHugh-Nagumo excitable medium simulated on a coarse 128x128 grid
with a Voronoi cell monolayer overlay for realistic GCaMP imaging.
Produces fast-propagating fluorescence waves at ~30-50 rendered px/frame.

Key features:
  - Voronoi cellular structure with per-cell dye loading heterogeneity
  - Nonlinear GCaMP Hill-function response (realistic indicator dynamics)
  - Waves propagate, collide, and annihilate (realistic calcium dynamics)
  - SLM stimulation can TRIGGER waves at any location
  - Recovery period: tissue can't be re-excited immediately after a wave
  - Phase contrast BF with visible cell outlines at high magnification

Usage via SimulationBridge:
    sim = CalciumSim(grid_size=512, seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class CalciumSim(SimBase):
    """FitzHugh-Nagumo excitable medium for calcium wave simulation.

    Simulated on a 128x128 internal grid, rendered with a dense Voronoi
    cell monolayer at 512×512 world resolution (×internal_scale for detail).

    Channels:
      - mode 0: Brightfield — phase contrast with cellular structure
      - mode 1: GCaMP (nucleus channel) — calcium signal (bright = active)
      - mode 2: E-cadherin (membrane channel) — cell boundaries
    """

    continuous = True

    # Internal simulation grid (coarse for speed)
    SIM_SIZE = 128

    def __init__(
        self,
        grid_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        fixed_dt: float = 0.0,
        n_sources: int = 0,
        n_cells: int = 200,
        noise_amplitude: float = 0.005,
        internal_scale: int = 4,
        Du: float = 5.0,
    ):
        super().__init__(
            width=grid_size, height=grid_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "GREEN"): 1,      # GCaMP
                ("mScarlet3(569/582)", "ORANGE"): 2,   # E-cadherin
            },
        )

        self._scale = grid_size / self.SIM_SIZE  # 4x for 512
        self.n_cells = n_cells
        self._seed = seed
        self._noise_rng = np.random.default_rng(seed + 7777)

        # FitzHugh-Nagumo parameters (on coarse grid)
        self.Du = float(Du)     # diffusion → wave speed
        self.epsilon = 0.03     # recovery rate
        self.a = 0.5            # excitability threshold
        self.b = 0.8            # recovery coupling
        self.pde_dt = 0.005     # PDE timestep
        self.steps_per_snap = 1000  # PDE steps per evolution

        self.noise_amplitude = noise_amplitude

        # Inexcitable mask: must be set before _evolve() is called.
        # Set via set_inexcitable_mask(mask) after initialization.
        self._inexcitable_mask = None

        # Initialize fields (coarse grid)
        N = self.SIM_SIZE
        self.u = np.full((N, N), -1.0, dtype=np.float64)  # resting
        self.w = np.full((N, N), -0.6, dtype=np.float64)  # resting

        # Seed initial wave sources (on coarse grid)
        # n_sources < 0: use random count (2-4); n_sources == 0: no initial sources
        if n_sources < 0:
            n_sources = self.rng.integers(2, 5)
        for _ in range(n_sources):
            cx = self.rng.integers(20, N - 20)
            cy = self.rng.integers(20, N - 20)
            r = self.rng.integers(3, 7)
            Y, X = np.ogrid[:N, :N]
            mask = (X - cx) ** 2 + (Y - cy) ** 2 < r ** 2
            self.u[mask] = 1.5

        # Evolve briefly to get initial waves propagating
        self._evolve(500)

        # ── Dense cell layout (Voronoi overlay) ──
        self._generate_cells(n_cells, grid_size)
        self._cell_pde_y = np.clip(
            (self.centers[:, 1] / self._scale).astype(int), 0, N - 1)
        self._cell_pde_x = np.clip(
            (self.centers[:, 0] / self._scale).astype(int), 0, N - 1)
        # Dye loading: log-normal for realistic 3-5x cell-to-cell variability
        self._dye_loading = np.clip(
            self.rng.lognormal(mean=-0.2, sigma=0.5, size=n_cells), 0.15, 1.0)
        self._cell_response_amp = 0.7 + 0.3 * self.rng.random(n_cells)
        self._cell_intensities = np.zeros(n_cells)
        # GCaMP indicator state: separate from PDE for rise/decay kinetics
        self._gcamp_state = np.zeros(n_cells)
        # Per-cell response threshold (some cells skip waves)
        self._response_threshold = self.rng.uniform(0.0, 0.25, n_cells)
        self._build_voronoi()

        # Optogenetic stimulation. stim_strength is integrated as
        # ``pde_dt * stim_strength`` per PDE substep. Resting u ≈ -1.0;
        # FHN fires when u crosses ≈ 0 (the unstable middle branch of
        # the cubic nullcline). At a typical scenario steps_per_snap=3
        # (PDE substeps per snap), 0.005 × 50 × 3 = 0.75 u-units of
        # net deposit per snap → fires in ~5 snaps. Previous default of
        # 2.0 gave 0.03/snap and never crossed threshold within a
        # normal acquisition; ch581 lost a graded round to this.
        self._stim_mask = None        # bool array on SIM_SIZE grid
        self._stim_strength = 50.0    # supra-threshold stimulus
        self._inhibit_strength = 2.5  # sub-threshold clamp for wave blocking
        self._slm_mode = 0            # 0 = excite, 1 = inhibit

        # Pacemaker cells: spontaneous wave emission at intervals.
        # Set add_pacemakers() to configure pacemaker regions.
        self._pacemaker_positions = []   # list of (cx, cy, radius) on coarse grid
        self._pacemaker_period = 150.0   # dt-units between firings (default)
        self._pacemaker_strength = 1.5   # stimulus intensity (supra-threshold)
        self._pacemaker_accum = 0.0      # accumulated dt for time-based firing
        self._pacemaker_next = None      # jittered next-fire threshold (set lazily)
        # Per-pacemaker config: list of dicts with 'period', 'accum', 'strength'
        # When populated, overrides global _pacemaker_period/_pacemaker_strength
        self._pacemaker_configs = []

        # Optical pipelines per channel
        # Fluorescence channels (1, 2) get a fluorite-grade chromatic
        # config — DAPI/blue (~470 nm) and red emission (~580 nm) sit on
        # opposite sides of the 550 nm reference, so multi-channel coloc
        # tasks pick up a sub-pixel-to-1px LCA offset at high mag.
        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }

        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.5, noise={"photon_scale": 8.0, "read_std": 2.0},
                vignette=0.08, rng_seed=seed + 300),
            1: OpticalPipeline(
                psf_sigma=0.8, noise={"photon_scale": 5.0, "read_std": 2.5},
                vignette=0.10, chromatic=chromatic_fl, rng_seed=seed + 301),
            2: OpticalPipeline(
                psf_sigma=0.6, noise={"photon_scale": 6.0, "read_std": 2.0},
                vignette=0.08, chromatic=chromatic_fl, rng_seed=seed + 302),
        }

        # Modality-switching profiles. Each label changes per-snap PSF
        # sigma, exposure ceiling, bleach rate, and channel allow-list.
        # Maps to Alvelid 2022 / Shi 2024 / Conrad 2011 adaptive-acq
        # papers: agent scouts in widefield then STED-bursts at events.
        # STED bursts have ~8x higher bleach for ~3x tighter PSF.
        self._register_modality_profiles({
            "widefield_scout": {
                "psf_sigma_mult": 1.0,
                "exposure_ceiling_ms": 200.0,
                "bleach_rate_mult": 0.3,
            },
            "confocal": {
                "psf_sigma_mult": 0.7,
                "exposure_ceiling_ms": 500.0,
                "bleach_rate_mult": 1.0,
            },
            "sted_burst": {
                "psf_sigma_mult": 0.25,
                "exposure_ceiling_ms": 50.0,
                "bleach_rate_mult": 8.0,
                # STED limited to GCaMP — paired excitation+depletion
                # only on the GCaMP optical path.
                "channels_allowed": ["TagGFP2(483/506)"],
            },
            "lattice_lightsheet": {
                "psf_sigma_mult": 0.6,
                "exposure_ceiling_ms": 100.0,
                "bleach_rate_mult": 0.5,
            },
        })

        # Default pacemakers: ensure tissue always has activity
        self.add_pacemakers(n=3, period=150)

    # ── Exposure override ──
    # The base SimBase._apply_exposure halves fluo modes vs BF: fluo uses
    # 0.01 * exposure (no clamp), BF uses min(0.02 * exposure, 2.0). At the
    # default exposure=50 fluo caps at 0.5x → grey 127 max. Real GCaMP6s
    # active-cell signal (Chen 2013 Nature) and mScarlet3 E-cadherin
    # junctions (Bindels 2024) routinely saturate the 8-bit detector —
    # active-wave GCaMP hits 240+, vertex-enriched ZA junctions hit 230+.
    # Override to use BF's clamp on all modes so the published 8-bit
    # dynamic range is actually reachable. Lesson per RD v3 / yeast v6
    # audit; calcium v5 confirmed: BEFORE GCaMP@exp=60 MAX=103, E-cad@60
    # MAX=94 — both <50% saturation despite renderer emitting 240+.
    def _apply_exposure(self, viewport: np.ndarray, exposure: float,
                        intensity: float) -> np.ndarray:
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def _laplacian(self, Z: np.ndarray) -> np.ndarray:
        """Discrete Laplacian with no-flux boundary conditions."""
        padded = np.pad(Z, 1, mode='edge')
        return (
            padded[:-2, 1:-1] + padded[2:, 1:-1] +
            padded[1:-1, :-2] + padded[1:-1, 2:] -
            4 * Z
        )

    def _evolve(self, n_steps: int):
        """Evolve the FitzHugh-Nagumo system on the coarse grid with noise."""
        u, w = self.u, self.w
        Du, eps, a, b = self.Du, self.epsilon, self.a, self.b
        dt = self.pde_dt
        noise_amp = self.noise_amplitude
        sqrt_dt = np.sqrt(dt)
        inex = self._inexcitable_mask

        for _ in range(n_steps):
            lu = self._laplacian(u)
            u += dt * (Du * lu + u - u ** 3 / 3.0 - w)
            w += dt * eps * (u + a - b * w)

            # Stochastic current injection (spontaneous calcium release)
            if noise_amp > 0:
                u += noise_amp * self._noise_rng.normal(0, 1, u.shape) * sqrt_dt

            # Clamp inexcitable regions to rest (absorbing barrier)
            if inex is not None:
                u[inex] = -1.0
                w[inex] = -0.6

            np.clip(u, -2.5, 2.5, out=u)
            np.clip(w, -2.0, 2.0, out=w)

        self.u, self.w = u, w

    def _evolve_with_stim(self, n_steps: int):
        """Evolve with SLM stimulation: inject or suppress current where mask is active."""
        u, w = self.u, self.w
        Du, eps, a, b = self.Du, self.epsilon, self.a, self.b
        dt = self.pde_dt
        mask_bool = self._stim_mask

        if self._slm_mode == 0:
            # EXCITE: inject positive current → nucleate waves. mask is
            # float in [0, 1] (was bool); intensity scaling lets dose-
            # response challenges modulate stim per pixel.
            stim = mask_bool.astype(np.float64) * self._stim_strength
            for _ in range(n_steps):
                lu = self._laplacian(u)
                u += dt * (Du * lu + u - u ** 3 / 3.0 - w + stim)
                w += dt * eps * (u + a - b * w)
                np.clip(u, -2.5, 2.5, out=u)
                np.clip(w, -2.0, 2.0, out=w)
        else:
            # INHIBIT: clamp u to resting state in masked region → block waves
            # This creates a "wall" that absorbs incoming wavefronts
            rest_u = -1.0
            rest_w = -0.6
            inex = self._inexcitable_mask
            for _ in range(n_steps):
                lu = self._laplacian(u)
                u += dt * (Du * lu + u - u ** 3 / 3.0 - w)
                w += dt * eps * (u + a - b * w)
                # Force resting state in inhibited region
                u[mask_bool] = rest_u
                w[mask_bool] = rest_w
                # Clamp inexcitable barriers
                if inex is not None:
                    u[inex] = -1.0
                    w[inex] = -0.6
                np.clip(u, -2.5, 2.5, out=u)
                np.clip(w, -2.0, 2.0, out=w)

        self.u, self.w = u, w

    def set_inexcitable_mask(self, mask: np.ndarray):
        """Set regions that cannot propagate calcium waves (physical barriers).

        These regions are clamped to resting state after each PDE micro-step,
        creating absorbing boundaries between excitable territories.  Useful
        for modelling tissue gaps, scars, or isolated cell islands.

        Args:
            mask: Boolean array of shape (SIM_SIZE, SIM_SIZE) on the coarse
                  grid (128×128 by default).  True = inexcitable.
        """
        self._inexcitable_mask = mask.astype(bool)
        # Initialize inexcitable regions to rest immediately
        self.u[self._inexcitable_mask] = -1.0
        self.w[self._inexcitable_mask] = -0.6

    def add_pacemakers(self, n: int = 3, period: float = 150.0,
                       strength: float = 1.5):
        """Add spontaneous pacemaker cells for homeostatic wave emission.

        Args:
            n: Number of pacemaker regions.
            period: Time between firings in dt-units (default 150 = every
                150 step(dt=1.0) calls, or equivalently 1500 step(dt=0.1) calls).
            strength: Stimulus intensity per firing.
        """
        self._pacemaker_period = float(period)
        self._pacemaker_strength = strength
        self._pacemaker_positions = []
        self._pacemaker_configs = []
        self._pacemaker_next = None  # reseed jittered threshold
        N = self.SIM_SIZE
        for _ in range(n):
            cx = int(self.rng.integers(15, N - 15))
            cy = int(self.rng.integers(15, N - 15))
            r = int(self.rng.integers(3, 6))
            self._pacemaker_positions.append((cx, cy, r))

    def add_pacemaker(self, cx: int, cy: int, radius: int = 5,
                      period: float = 10.0, strength: float = 2.0):
        """Add a single pacemaker with its own period and strength.

        Use this for per-pacemaker frequency control (e.g., competing
        pacemakers at different frequencies for wave blocking challenges).
        """
        self._pacemaker_positions.append((cx, cy, radius))
        self._pacemaker_configs.append({
            "period": float(period),
            "strength": float(strength),
            "accum": 0.0,
        })

    # ── Cell layout and Voronoi tessellation ──

    def _generate_cells(self, n_cells, grid_size):
        """Generate dense packed cell layout using jittered grid."""
        side = int(np.ceil(np.sqrt(n_cells * 1.1)))
        spacing = grid_size / side
        self.cell_radius = spacing * 0.45

        candidates = []
        for row in range(side):
            for col in range(side):
                x = (col + 0.5) * spacing + self.rng.uniform(-spacing * 0.15, spacing * 0.15)
                y = (row + 0.5) * spacing + self.rng.uniform(-spacing * 0.15, spacing * 0.15)
                x = np.clip(x, 2, grid_size - 2)
                y = np.clip(y, 2, grid_size - 2)
                candidates.append([x, y])

        candidates = np.array(candidates)
        if len(candidates) > n_cells:
            idx = self.rng.choice(len(candidates), n_cells, replace=False)
            self.centers = candidates[idx]
        else:
            self.centers = candidates[:n_cells]
            self.n_cells = len(self.centers)

    def _build_voronoi(self):
        """Precompute Voronoi cell labels, boundaries, and nucleus mask."""
        s = self.internal_scale
        h_w, w_w = self.height, self.width
        h_i, w_i = self._ih, self._iw

        # Label map at world resolution (chunked for memory)
        yy, xx = np.mgrid[:h_w, :w_w]
        cx = self.centers[:, 0].astype(np.float32)
        cy = self.centers[:, 1].astype(np.float32)

        labels_world = np.zeros((h_w, w_w), dtype=np.int32)
        chunk = 64
        for y0 in range(0, h_w, chunk):
            y1 = min(y0 + chunk, h_w)
            dy = yy[y0:y1, :, None] - cy[None, None, :]
            dx = xx[y0:y1, :, None] - cx[None, None, :]
            labels_world[y0:y1] = np.argmin(dy ** 2 + dx ** 2, axis=2)

        # Upscale to internal resolution
        if s > 1:
            self._cell_labels = cv2.resize(
                labels_world.astype(np.float32), (w_i, h_i),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.int32)
        else:
            self._cell_labels = labels_world

        # Boundary mask (pixels where neighbors differ).  We then warp the
        # cell labels with a small per-pixel displacement field so the
        # Voronoi edges (real epithelial junctions wobble — they're never
        # mathematically straight) acquire a wavy, biology-like contour.
        # The warp is precomputed once and re-used for boundary detection,
        # halo distance transform, and per-cell label lookups in render.
        warp_rng = np.random.default_rng(self._seed + 9119)
        # Two octaves of low-frequency noise, scaled to internal_scale.
        # Amplitudes chosen so junctions wobble ~1.5 internal-px (~0.4
        # world-px) — visible at 40x/100x without re-tessellating.
        wobble_amp = 1.5 * s
        coarse_h = max(1, h_i // (8 * s))
        coarse_w = max(1, w_i // (8 * s))
        dx_lo = warp_rng.normal(0, 1.0, (coarse_h, coarse_w)).astype(np.float32)
        dy_lo = warp_rng.normal(0, 1.0, (coarse_h, coarse_w)).astype(np.float32)
        dx_field = cv2.resize(dx_lo, (w_i, h_i), interpolation=cv2.INTER_CUBIC) * wobble_amp
        dy_field = cv2.resize(dy_lo, (w_i, h_i), interpolation=cv2.INTER_CUBIC) * wobble_amp
        # Add a higher-frequency micro-jitter so wobble has texture
        fine_h = max(1, h_i // (3 * s))
        fine_w = max(1, w_i // (3 * s))
        dx_hi = warp_rng.normal(0, 0.4, (fine_h, fine_w)).astype(np.float32)
        dy_hi = warp_rng.normal(0, 0.4, (fine_h, fine_w)).astype(np.float32)
        dx_field += cv2.resize(dx_hi, (w_i, h_i), interpolation=cv2.INTER_CUBIC) * wobble_amp
        dy_field += cv2.resize(dy_hi, (w_i, h_i), interpolation=cv2.INTER_CUBIC) * wobble_amp

        map_x = (np.arange(w_i, dtype=np.float32)[None, :] + dx_field)
        map_y = (np.arange(h_i, dtype=np.float32)[:, None] + dy_field)
        warped_labels = cv2.remap(
            self._cell_labels.astype(np.float32), map_x, map_y,
            interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.int32)
        self._cell_labels = warped_labels

        shifted_r = np.roll(self._cell_labels, 1, axis=1)
        shifted_d = np.roll(self._cell_labels, 1, axis=0)
        self._boundary_mask = (
            (self._cell_labels != shifted_r) | (self._cell_labels != shifted_d)
        )

        # Nucleus mask: elliptical per cell, with random orientation and
        # eccentricity. Real epithelial nuclei are ovals (aspect ratio
        # 1.2-1.6) and tilt randomly within the apical plane — rendering
        # them as perfect circles was the most obvious give-away at 40x.
        # We also bake per-nucleus nucleoli (1-2 small dimmer spots inside
        # the nucleus) so the dark void at high-mag has internal
        # structure instead of being a flat disc.
        nuc_mask = np.zeros((h_i, w_i), dtype=np.float32)
        nucleoli_mask = np.zeros((h_i, w_i), dtype=np.float32)
        nuc_radius = 4.0  # world px
        nuc_rng = np.random.default_rng(self._seed + 8181)
        for ci in range(self.n_cells):
            ncx = int(self.centers[ci, 0] * s)
            ncy = int(self.centers[ci, 1] * s)
            r_base = (nuc_radius + nuc_rng.normal(0, 0.5)) * s
            r_base = max(2.0 * s, r_base)
            # Eccentricity: ratio 1.0-1.4 between long and short axis.
            ecc = nuc_rng.uniform(1.0, 1.4)
            ax_long = int(round(r_base * np.sqrt(ecc)))
            ax_short = int(round(r_base / np.sqrt(ecc)))
            angle_deg = float(nuc_rng.uniform(0, 180))
            cv2.ellipse(
                nuc_mask, (ncx, ncy), (ax_long, ax_short),
                angle_deg, 0, 360, 1.0, -1,
            )
            # 1-2 nucleoli per nucleus; small (~0.6-1.2 internal-px),
            # placed inside the ellipse so they read as dim spots within
            # the dark nuclear void on the GCaMP channel.
            n_nucleoli = int(nuc_rng.integers(1, 3))
            for _ in range(n_nucleoli):
                # Sample point inside ellipse via random scaling
                t = nuc_rng.uniform(0, 2 * np.pi)
                rho = nuc_rng.uniform(0, 0.55)
                lx = rho * ax_long * np.cos(t)
                ly = rho * ax_short * np.sin(t)
                cos_a, sin_a = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
                px = int(round(ncx + lx * cos_a - ly * sin_a))
                py = int(round(ncy + lx * sin_a + ly * cos_a))
                rad = max(1, int(round(nuc_rng.uniform(0.6, 1.2) * s)))
                cv2.circle(nucleoli_mask, (px, py), rad, 1.0, -1)
        self._nuc_mask = nuc_mask
        self._nucleoli_mask = nucleoli_mask

        # Phase contrast halo: gradient bright fringe flanking boundaries
        boundary_u8 = self._boundary_mask.astype(np.uint8)
        dist_from_boundary = cv2.distanceTransform(
            1 - boundary_u8, cv2.DIST_L2, 3,
        )
        halo_width = 3.0 * s
        halo_falloff = np.clip(1.0 - dist_from_boundary / halo_width, 0, 1)
        halo_falloff[self._boundary_mask] = 0  # boundary is dark, not halo
        self._halo_gradient = (halo_falloff ** 1.2 * 45.0).astype(np.float32)

        # Subcellular texture: real phase-contrast cells are not flat
        # grey discs — they're filled with mitochondria (dark dots, ~1µm),
        # vesicles, ER tubules, and refractile granules.  We compose a
        # multi-frequency texture from three random fields:
        #   1. fine pixel noise (σ=2.0, shot-like)
        #   2. medium-frequency organelle "blobs" (σ=4.0, ~3-px FWHM)
        #   3. punctate dark spots (mitochondria — dropout pattern)
        # The whole texture is masked by the cyto_gradient later so it
        # only fills cell interiors, not the boundary halos.
        tex_rng = np.random.default_rng(self._seed + 555)
        fine = tex_rng.normal(0, 2.0, (h_i, w_i)).astype(np.float32)
        mid_lo = tex_rng.normal(0, 1.0, (h_i // 4, w_i // 4)).astype(np.float32)
        mid = cv2.resize(mid_lo, (w_i, h_i), interpolation=cv2.INTER_CUBIC)
        mid = cv2.GaussianBlur(mid, (0, 0), 1.5) * 6.0
        # Punctate organelles: sparse dark spots ~2-3 px (mitochondria,
        # lysosomes appearing as refractile bodies in phase contrast).
        punct = np.zeros((h_i, w_i), dtype=np.float32)
        n_organelles = max(20, int(self.n_cells * 8))  # ~8 per cell
        ox = tex_rng.integers(2, w_i - 2, n_organelles)
        oy = tex_rng.integers(2, h_i - 2, n_organelles)
        for x, y in zip(ox, oy):
            r = tex_rng.integers(1, max(2, s))
            v = tex_rng.uniform(-12.0, -5.0)
            cv2.circle(punct, (int(x), int(y)), int(r), float(v), -1)
        # Bright refractile granules (vesicles): a few +
        n_bright = max(5, int(self.n_cells * 1.5))
        bx = tex_rng.integers(2, w_i - 2, n_bright)
        by = tex_rng.integers(2, h_i - 2, n_bright)
        for x, y in zip(bx, by):
            r = max(1, s // 2)
            v = tex_rng.uniform(6.0, 12.0)
            cv2.circle(punct, (int(x), int(y)), int(r), float(v), -1)
        self._bf_texture = (fine + mid + punct).astype(np.float32)

        # GCaMP cytoplasmic texture: real cytosolic GCaMP fluorescence
        # is *excluded* from organelles (mitochondria, ER tubules,
        # secretory vesicles), giving the cytoplasm a granular speckle
        # pattern. The previous render had the active cell as a smooth
        # gradient, which read as artificially clean at 100x. We bake a
        # single multiplicative texture field (range ~0.7-1.05) that is
        # masked by the cyto_gradient at render time so it only
        # modulates the cell interior. Components:
        #   - fine high-frequency speckle (σ=0.02, sub-pixel)
        #   - mid-frequency mottling (organelle-scale ~3-5 internal-px)
        #   - sparse dark spots (mitochondria as exclusion holes)
        gcamp_tex_rng = np.random.default_rng(self._seed + 666)
        gc_fine = gcamp_tex_rng.normal(1.0, 0.03,
                                       (h_i, w_i)).astype(np.float32)
        gc_mid_lo = gcamp_tex_rng.normal(0, 1.0,
                                         (max(1, h_i // 6),
                                          max(1, w_i // 6))).astype(np.float32)
        gc_mid = cv2.resize(gc_mid_lo, (w_i, h_i),
                            interpolation=cv2.INTER_CUBIC)
        gc_mid = cv2.GaussianBlur(gc_mid, (0, 0), 1.2) * 0.06
        # Mitochondrial exclusion holes: ~10 per cell, slightly elongated
        gc_holes = np.ones((h_i, w_i), dtype=np.float32)
        n_mito = max(20, int(self.n_cells * 10))
        mx = gcamp_tex_rng.integers(2, w_i - 2, n_mito)
        my = gcamp_tex_rng.integers(2, h_i - 2, n_mito)
        for x, y in zip(mx, my):
            ax_l = max(1, int(gcamp_tex_rng.uniform(1.0, 2.5) * s * 0.5))
            ax_s = max(1, int(ax_l * 0.4))
            ang = float(gcamp_tex_rng.uniform(0, 180))
            depth = float(gcamp_tex_rng.uniform(0.7, 0.92))
            cv2.ellipse(gc_holes, (int(x), int(y)), (ax_l, ax_s),
                        ang, 0, 360, depth, -1)
        # Compose multiplicative field, clamp to a sensible range.
        self._gcamp_tex = np.clip(
            (gc_fine + gc_mid) * gc_holes, 0.55, 1.10
        ).astype(np.float32)

        # Cytoplasmic gradient: distance from cell center → thicker cytoplasm near center
        # Vectorized: compute distance of each pixel to its cell center
        cy_all = (self.centers[:, 1] * s).astype(np.float32)
        cx_all = (self.centers[:, 0] * s).astype(np.float32)
        yy_i = np.arange(h_i, dtype=np.float32)
        xx_i = np.arange(w_i, dtype=np.float32)
        # Distance of each pixel to its assigned cell center
        dy = yy_i[:, None] - cy_all[self._cell_labels]
        dx = xx_i[None, :] - cx_all[self._cell_labels]
        dist_map = np.sqrt(dy ** 2 + dx ** 2)
        # Approximate max distance per cell using cell spacing
        avg_spacing = self.width * s / np.sqrt(self.n_cells)
        norm_dist = np.clip(dist_map / (avg_spacing * 0.6), 0, 1)
        # Invert with a sharper falloff: 1.0 near center, ~0.45 at the
        # cell boundary.  Real cytoplasmic GCaMP signal is concentrated
        # in the perinuclear region (thick cytoplasm) and falls steeply
        # toward thin epithelial margins — the previous 0.7 floor was
        # too uniform and made every active cell look like a flat disc.
        # Use a quadratic falloff so the perinuclear "hot core" is
        # visible without the cell turning into a single bright dot.
        self._cyto_gradient = (1.0 - 0.55 * norm_dist ** 1.4).astype(np.float32)

    def _advance_gcamp(self, dt: float):
        """Advance GCaMP indicator kinetics by dt seconds.

        GCaMP6s: fast rise (~150ms tau), slow decay (~500ms half-life).
        Called from step() so kinetics run during simulation, not only
        during rendering.
        """
        u_vals = self.u[self._cell_pde_y, self._cell_pde_x]
        ca = np.clip((u_vals + 1.0) / 2.5, 0, 1)
        # Cell-skipping: cells with low calcium don't respond
        ca[ca < self._response_threshold] = 0.0
        # Hill function: GCaMP6s Kd ≈ 0.35, n ≈ 3.0
        kd, n_hill = 0.35, 3.0
        ca_n = ca ** n_hill
        gcamp_target = ca_n / (kd ** n_hill + ca_n)
        gcamp_target *= self._dye_loading * self._cell_response_amp

        # Asymmetric kinetics: fast rise, slow decay
        tau_on = 0.15   # rise time constant (seconds)
        tau_off = 0.75  # decay time constant
        rising = gcamp_target > self._gcamp_state
        rate = np.where(rising, dt / tau_on, dt / tau_off)
        rate = np.clip(rate, 0, 1)
        self._gcamp_state += (gcamp_target - self._gcamp_state) * rate
        self._cell_intensities = np.clip(self._gcamp_state, 0, 1)

    def _update_intensities(self):
        """Update cell intensities from current GCaMP state (for rendering)."""
        # Advance kinetics by one PDE dt worth of time
        self._advance_gcamp(self.pde_dt * self.steps_per_snap)
        self._cell_intensities = np.clip(self._gcamp_state, 0, 1)

    def _fire_pacemakers(self):
        """Inject current at pacemaker locations (all fire simultaneously)."""
        N = self.SIM_SIZE
        Y, X = np.ogrid[:N, :N]
        for cx, cy, r in self._pacemaker_positions:
            mask = (X - cx) ** 2 + (Y - cy) ** 2 < r ** 2
            self.u[mask] = np.maximum(self.u[mask],
                                      self._pacemaker_strength)

    def _fire_pacemaker_individual(self, idx: int):
        """Fire a single pacemaker by index."""
        N = self.SIM_SIZE
        Y, X = np.ogrid[:N, :N]
        cx, cy, r = self._pacemaker_positions[idx]
        cfg = self._pacemaker_configs[idx]
        mask = (X - cx) ** 2 + (Y - cy) ** 2 < r ** 2
        self.u[mask] = np.maximum(self.u[mask], cfg["strength"])

    def _temp_rate_factor(self) -> float:
        """Temperature-dependent rate scaling for calcium dynamics.

        Q10 ~ 2.0 for ion channel kinetics. Optimal at 37°C.
        Cold slows wave propagation, heat accelerates then denatures.
        """
        temp = self._get_temperature()
        if temp < 10:
            return 0.05
        factor = 2.0 ** ((temp - 37) / 10.0)
        if temp > 42:
            factor *= max(0.05, 1.0 - (temp - 42) * 0.3)
        return factor

    def step(self, dt: float = 1.0):
        """Advance simulation, scaling PDE steps proportional to dt."""
        # Z-drift
        self._accumulate_z_drift(dt)

        temp_factor = self._temp_rate_factor()
        n_steps = max(1, round(dt * self.steps_per_snap * temp_factor))

        # Spontaneous pacemaker firing (time-based, not call-count)
        self._advance_pacemakers(dt)

        if self._stim_mask is not None and np.any(self._stim_mask):
            self._evolve_with_stim(n_steps)
        else:
            self._evolve(n_steps)
        self._time += n_steps * self.pde_dt

        # Advance GCaMP indicator kinetics
        self._advance_gcamp(dt)

    def _advance_pacemakers(self, dt: float):
        """Fire pacemakers based on accumulated time.

        Supports both global period (all fire together) and per-pacemaker
        periods (each has its own config with independent accumulator).

        Real epithelial / astrocyte pacemakers show ~20-30% lognormal
        period jitter (Junkin 2017, Crane 2024 wing-disc oscillator
        review): no two consecutive intervals are identical. We add
        per-fire log-normal jitter (σ=0.20) to the next-fire threshold
        so the firing pattern looks biological rather than metronomic.
        """
        if not self._pacemaker_positions:
            return

        if self._pacemaker_configs:
            # Per-pacemaker firing with individual periods
            for i, cfg in enumerate(self._pacemaker_configs):
                cfg["accum"] += dt
                # Set jittered next-fire threshold on first call
                if "next" not in cfg:
                    cfg["next"] = cfg["period"] * float(
                        self._noise_rng.lognormal(0, 0.20))
                while cfg["accum"] >= cfg["next"]:
                    cfg["accum"] -= cfg["next"]
                    self._fire_pacemaker_individual(i)
                    cfg["next"] = cfg["period"] * float(
                        self._noise_rng.lognormal(0, 0.20))
        else:
            # Global period: all fire simultaneously, with per-event jitter.
            self._pacemaker_accum += dt
            if not hasattr(self, "_pacemaker_next") or self._pacemaker_next is None:
                self._pacemaker_next = self._pacemaker_period * float(
                    self._noise_rng.lognormal(0, 0.20))
            while self._pacemaker_accum >= self._pacemaker_next:
                self._pacemaker_accum -= self._pacemaker_next
                self._fire_pacemakers()
                self._pacemaker_next = self._pacemaker_period * float(
                    self._noise_rng.lognormal(0, 0.20))

    def step_autonomous(self, dt: float = 1.0):
        """Advance PDE WITH continuous SLM optogenetic effects.

        Used by RealtimeEngine for background dynamics. SLM stimulation
        (excite/inhibit) is continuous illumination and must be applied
        during background stepping, not just during snap_frame().
        """
        # Read SLM-Mode from state_devices (updated by core.setState)
        if "SLM-Mode" in self.state_devices:
            mode_dev = self.state_devices["SLM-Mode"]
            label = mode_dev.get("Label", mode_dev.get("label", "excite"))
            self._slm_mode = 1 if label == "inhibit" else 0

        temp_factor = self._temp_rate_factor()
        n_steps = max(1, round(dt * self.steps_per_snap * temp_factor))

        self._advance_pacemakers(dt)

        if self._stim_mask is not None and np.any(self._stim_mask):
            self._evolve_with_stim(n_steps)
        else:
            self._evolve(n_steps)
        self._time += n_steps * self.pde_dt

        # Advance GCaMP indicator kinetics
        self._advance_gcamp(dt)

    # ── Rendering (Voronoi cellular overlay on PDE) ──

    def _upscale_pde(self, field: np.ndarray) -> np.ndarray:
        """Upscale a coarse PDE field to internal resolution."""
        return cv2.resize(
            field.astype(np.float32),
            (self._iw, self._ih),
            interpolation=cv2.INTER_LINEAR,
        )

    def _render_bf_full(self) -> np.ndarray:
        """Brightfield: phase contrast with cellular structure.

        Dense confluent monolayer.  Cells darken during calcium transients.
        Phase contrast halos flank the intercalated-disc boundaries.
        """
        h, w = self._ih, self._iw

        # Update per-cell intensities
        self._update_intensities()

        # Per-cell body: darken during calcium transient
        cell_vals = 120.0 - 25.0 * self._cell_intensities
        body = cell_vals[self._cell_labels].astype(np.float32)

        # Nuclear shade-off (lighter ovals)
        body += self._nuc_mask * 12.0

        # Phase contrast halo: gradient bright fringe
        body += self._halo_gradient

        # Contraction-coupled halo brightening
        px_calcium = self._cell_intensities[self._cell_labels]
        body += self._halo_gradient * px_calcium * 0.25

        # Intercalated discs: dark flat lines at cell-cell boundaries
        body[self._boundary_mask] = 85.0

        # Organelle texture
        body += self._bf_texture

        body = np.clip(body, 0, 255).astype(np.uint8)
        return np.stack([body, body, body], axis=2)

    def _render_nuc_full(self) -> np.ndarray:
        """GCaMP channel: calcium wave as cellular fluorescence.

        Smooth PDE wavefront modulated by per-cell dye loading.
        Hill function gives realistic GCaMP6s dynamics (Kd=0.35, n=3).
        Dark resting baseline (~3 counts), bright active (~220 counts).
        Subcellular gradient: brighter near nucleus (thicker cytoplasm).
        OOF haze: faint diffuse glow from out-of-focus planes.
        """
        h, w = self._ih, self._iw

        # Update per-cell intensities (Hill function applied)
        self._update_intensities()

        # Upscale PDE field for smooth wavefront
        u_up = self._upscale_pde(self.u)
        # Map u to calcium [0,1]
        ca_field = np.clip((u_up + 1.0) / 2.5, 0, 1)
        # Hill function on the full field (match _update_intensities params)
        kd, n_hill = 0.35, 3.0
        ca_n = ca_field ** n_hill
        gcamp_field = ca_n / (kd ** n_hill + ca_n)

        # Per-pixel dye loading and response amplitude from cell labels
        dye = self._dye_loading[self._cell_labels]
        resp = self._cell_response_amp[self._cell_labels]

        # Blend per-cell + smooth field for natural wavefront
        # 92% per-cell gives the cell-by-cell staircase propagation seen
        # in real intercellular calcium waves (gap-junction mediated)
        per_cell = self._cell_intensities[self._cell_labels]
        smooth_signal = gcamp_field * dye * resp
        blended = 0.92 * per_cell + 0.08 * smooth_signal

        # Realistic baseline: GCaMP has visible resting fluorescence (~40)
        # dF/F ~4x at peak matches real GCaMP6s calcium transients
        base = 40.0
        img_f = base + blended * 170.0

        # Recovery trail: cells that have just fired (high recovery
        # variable w but low calcium u) are *dimmer* than baseline
        # because the calcium pump is actively clearing Ca²⁺ and the
        # GCaMP indicator hasn't fully recovered to baseline. Real
        # intercellular calcium waves show a propagating bright band
        # followed by a clearly darker recovery zone (Junkin 2017 PNAS,
        # epithelial wing-disc oscillators) — v1's 12-count subtraction
        # was nearly invisible against base 40 + signal 170. Bumped to
        # 28 counts and broadened the "in recovery" detection window
        # so the wake is visibly dim across multiple cells behind the
        # wavefront.
        w_vals = self.w[self._cell_pde_y, self._cell_pde_x]
        u_vals_now = self.u[self._cell_pde_y, self._cell_pde_x]
        # "In recovery" = recovery high AND not currently active.
        # Lowered the w-threshold (0.2 → 0.05) to catch cells just
        # starting to recover, and broadened the u-window so cells
        # transitioning from active back to rest also show dimming.
        recovery_per_cell = np.clip(
            (w_vals - 0.05) * (0.6 - np.clip(u_vals_now, -2, 2)) * 1.6,
            0, 1.0,
        )
        recovery_field = recovery_per_cell[self._cell_labels]
        img_f -= recovery_field * 28.0

        # Subcellular gradient: brighter near cell center (thicker cytoplasm)
        img_f *= self._cyto_gradient

        # Cytoplasmic granularity: organelle exclusion (mitochondria,
        # ER, vesicles) modulates GCaMP brightness on a sub-cellular
        # scale. Multiplying by the precomputed texture field
        # introduces ~10-30% local variation visible at 40x/100x —
        # without this, active cells look like flat painted discs.
        # Scaled by activity (per_cell) so resting cells aren't
        # speckly out of nowhere.
        activity = np.clip(per_cell, 0, 1)
        # Blend: where activity high, full texture; where low, no texture.
        tex_modulation = 1.0 + (self._gcamp_tex - 1.0) * activity
        img_f *= tex_modulation

        # Cell boundary dimming: subtle, only visible at high magnification
        if self.current_objectiv >= 40:
            img_f[self._boundary_mask] -= 1.5

        # Nuclear exclusion: GCaMP is cytoplasmic, nuclei appear as dark
        # voids. Nucleoli (rRNA-rich substructures inside the nucleus)
        # are even more excluding, so they read as darker spots within
        # the already-dark nucleus — a recognisable signature at 40x/100x.
        nuc_dim = self._nuc_mask * 0.7
        img_f *= (1.0 - nuc_dim)
        # Nucleoli: extra dimming on top, so ratio is ~0.85 inside the void.
        img_f *= (1.0 - self._nucleoli_mask * 0.5)
        np.clip(img_f, 0, 255, out=img_f)

        # Calcium microdomains / "puffs": stochastic subcellular bright
        # spots from IP3R or RyR Ca²⁺ release. Real GCaMP imaging
        # (Shigetomi 2010, Srinivasan 2015 — astrocyte microdomain
        # papers) shows abundant random puffs across the field even
        # outside coordinated waves. Previous 2%/frame rate was too
        # sparse to read as background activity. Two populations:
        #   - small dim "blips" (~5%/frame, +20-40 counts, ~1 px) for
        #     subcellular microdomain ER release events
        #   - larger sparks (~2%/frame, +50-90 counts, ~2 px) for
        #     full cluster-coupled release
        s = self.internal_scale
        r_cell = self.cell_radius

        n_blips = self._noise_rng.poisson(max(2, int(0.06 * self.n_cells)))
        for _ in range(n_blips):
            ci = int(self._noise_rng.integers(0, self.n_cells))
            cx_w, cy_w = self.centers[ci]
            angle = self._noise_rng.uniform(0, 2 * np.pi)
            dist = self._noise_rng.uniform(0.2, 0.85) * r_cell
            sx = int(cx_w * s + np.cos(angle) * dist * s)
            sy = int(cy_w * s + np.sin(angle) * dist * s)
            if 0 <= sx < w and 0 <= sy < h:
                blip_r = max(1, int(0.6 * s))
                blip_val = float(self._noise_rng.uniform(20, 40))
                cv2.circle(img_f, (sx, sy), blip_r,
                           float(img_f[sy, sx] + blip_val), -1)

        n_sparks = self._noise_rng.poisson(max(1, int(0.025 * self.n_cells)))
        if n_sparks > 0:
            spark_cells = self._noise_rng.choice(self.n_cells, n_sparks)
            for ci in spark_cells:
                cx_w, cy_w = self.centers[ci]
                angle = self._noise_rng.uniform(0, 2 * np.pi)
                dist = self._noise_rng.uniform(0.3, 0.8) * r_cell
                sx = int(cx_w * s + np.cos(angle) * dist * s)
                sy = int(cy_w * s + np.sin(angle) * dist * s)
                if 0 <= sx < w and 0 <= sy < h:
                    spark_r = max(1, int(1.5 * s))
                    spark_val = self._noise_rng.uniform(50, 90)
                    cv2.circle(img_f, (sx, sy), spark_r,
                               float(img_f[sy, sx] + spark_val), -1)
            np.clip(img_f, 0, 255, out=img_f)

        # OOF haze: diffuse glow from out-of-focus planes + medium dye
        s = self.internal_scale
        haze_sigma = max(15.0 * s, 5.0)
        haze = cv2.GaussianBlur(img_f, (0, 0), haze_sigma)
        img_f = img_f * 0.82 + haze * 0.18

        np.clip(img_f, 0, 255, out=img_f)
        gcamp_img = img_f.astype(np.uint8)
        return np.stack([gcamp_img, gcamp_img, gcamp_img], axis=2)

    def _render_mem_full(self) -> np.ndarray:
        """Membrane channel: cell boundaries (E-cadherin / connexin-43).

        Real junctional E-cadherin staining is bright (mScarlet3 has high
        QY) and shows a thickened, slightly punctate "zonula adherens"
        line with diffuse cytoplasmic background fluorescence from
        biosynthetic pools.  The previous render used a 1-px-thick line
        on a near-black field which read as wireframe at 10x.
        """
        h, w = self._ih, self._iw
        s = self.internal_scale

        # Cytoplasmic background: weak diffuse fluorescence + per-cell
        # variation tracking the same dye-loading map used by GCaMP, so
        # bright/dim cells are consistent across channels. Bumped from
        # 22+8 to 32+12 so the resting field at 10x isn't near-black —
        # mScarlet3-tagged E-cadherin in real epithelial monolayers
        # shows a clearly visible cytoplasmic biosynthetic pool.
        cyto = 32.0 + 12.0 * self._dye_loading[self._cell_labels]
        membrane = cyto.astype(np.float32)

        # Junctional band: thicken the boundary mask by one internal
        # pixel so the line is visible at 10x; intensify by per-cell
        # mean dye loading (junction stability tracks cell health).
        boundary_u8 = self._boundary_mask.astype(np.uint8)
        if s >= 2:
            boundary_thick = cv2.dilate(
                boundary_u8, np.ones((2, 2), dtype=np.uint8), iterations=1,
            ).astype(bool)
        else:
            boundary_thick = self._boundary_mask
        # Per-pixel intensity from the cell on each side (use this side's
        # label) — junctions inherit the cell's expression level.
        junction_amp = 170.0 + 50.0 * self._dye_loading[self._cell_labels]
        membrane[boundary_thick] = junction_amp[boundary_thick]

        # Tricellular vertices: real epithelial AJ networks show
        # E-cadherin *enrichment* at points where 3+ cells meet (Higashi
        # 2022 JCB; "adherens junctions are deepened at the tricellular
        # region"). We approximate this by counting unique cell labels
        # in a small neighbourhood — pixels with 3+ unique neighbours
        # are vertex regions and get a brightness boost. Compute on
        # cached _cell_labels using a small 3x3 max-min trick.
        # Unique neighbours via dilation of distinct labels: count
        # different label IDs in a 3x3 patch.
        if not hasattr(self, "_vertex_mask"):
            from scipy.ndimage import generic_filter
            # Compute once and cache. Use a fast vectorised approach:
            # tricellular vertices are pixels where the four shifted
            # rolls produce 3+ distinct labels.
            lab = self._cell_labels
            l_r = np.roll(lab, 1, axis=1)
            l_l = np.roll(lab, -1, axis=1)
            l_d = np.roll(lab, 1, axis=0)
            l_u = np.roll(lab, -1, axis=0)
            # Stack and count unique per pixel by sorted-diff trick
            stacked = np.stack([lab, l_r, l_l, l_d, l_u], axis=-1)
            stacked.sort(axis=-1)
            # n_unique = count of positions where the sorted value
            # differs from the previous position (plus 1 for the first)
            diffs = np.diff(stacked, axis=-1) != 0
            n_unique = 1 + diffs.sum(axis=-1)
            vertex = (n_unique >= 3)
            # Dilate slightly so the bright vertex spot has visible size
            self._vertex_mask = cv2.dilate(
                vertex.astype(np.uint8), np.ones((2, 2), np.uint8),
                iterations=max(1, s // 2),
            ).astype(bool)
        # Vertex brightening: +25% on top of junction intensity.
        membrane[self._vertex_mask] = (
            membrane[self._vertex_mask] * 1.25 + 18.0
        )

        # Punctate density variation along the junction (real ZA shows
        # bead-on-string E-cadherin clusters): multiply the boundary by
        # a tile of low-frequency noise so brightness modulates along
        # the contour without breaking it.
        punct_rng = np.random.default_rng(self._seed + 4242)
        punct_lo = punct_rng.uniform(0.7, 1.15, (h // (2 * s) + 1, w // (2 * s) + 1)).astype(np.float32)
        punct = cv2.resize(punct_lo, (w, h), interpolation=cv2.INTER_LINEAR)
        membrane[boundary_thick] *= punct[boundary_thick]

        # OOF haze so the background isn't dead-flat
        haze_sigma = max(8.0 * s, 4.0)
        haze = cv2.GaussianBlur(membrane, (0, 0), haze_sigma)
        membrane = membrane * 0.85 + haze * 0.15

        membrane = np.clip(membrane, 0, 255).astype(np.uint8)
        return np.stack([membrane, membrane, membrane], axis=2)

    # ── Template hooks ──

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Return full-resolution BGR image for the active channel."""
        if mode == 0:
            return self._render_bf_full()
        elif mode == 1:
            return self._render_nuc_full()
        elif mode == 2:
            return self._render_mem_full()
        elif mode in self._extra_channels:
            return self._extra_channels[mode]["image"]
        else:
            return self._render_bf_full()

    def _handle_mask(self, mask: np.ndarray) -> None:
        """Read SLM-Mode device and downsample mask to coarse PDE grid."""
        # Read SLM-Mode device if present (0=excite, 1=inhibit)
        if "SLM-Mode" in self.state_devices:
            mode_dev = self.state_devices["SLM-Mode"]
            label = mode_dev.get("Label", mode_dev.get("label", "excite"))
            self._slm_mode = 1 if label == "inhibit" else 0

        # Downsample mask to coarse grid. Preserve intensity as float in
        # [0, 1] so dose-response challenges can scale the stim by mask
        # values (was bool — every non-zero pixel got the same stim
        # strength, which made intensity-dose challenges unworkable).
        # Handle both uint8 (0-255) and float (0-1 or 0-N) masks: coerce
        # to float32, then normalise so the maximum is 1.0 (preserves
        # relative intensity within the mask while keeping the per-pixel
        # scale predictable downstream).
        if np.any(mask):
            arr = mask.astype(np.float32)
            if arr.max() > 1.5:                # likely uint8 in [0,255]
                arr = arr / 255.0
            arr = np.clip(arr, 0.0, 1.0)
            coarse = cv2.resize(
                arr, (self.SIM_SIZE, self.SIM_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )
            self._stim_mask = coarse
        else:
            self._stim_mask = None

    def reset(self, seed: int = None):
        super().reset(seed)
        N = self.SIM_SIZE
        self.u = np.full((N, N), -1.0, dtype=np.float64)
        self.w = np.full((N, N), -0.6, dtype=np.float64)
        self._snap_count = 0
        self._time = 0.0

    def reset_sample(self, seed: int = None):
        """ResetDevice hook — return field to rest without touching pacemakers.

        Used by SLM dose-response scenarios (ch595) where the agent
        sweeps mask intensities and needs each trial to start from a
        clean field. Distinct from `reset()` which also re-seeds
        pacemakers and erases pacemaker positions; reset_sample()
        keeps pacemakers, GCaMP cell layout, and the SLM mask intact
        — only the PDE state itself is wiped to rest.
        """
        N = self.SIM_SIZE
        self.u[:] = -1.0
        self.w[:] = -0.6
        # Wipe in-flight GCaMP indicator state too
        if hasattr(self, '_gcamp_state'):
            self._gcamp_state[:] = 0.0
        # Reset pacemaker timers so the next trial doesn't inherit a
        # mid-cycle phase
        if self._pacemaker_configs:
            for cfg in self._pacemaker_configs:
                cfg["accum"] = 0.0
                cfg.pop("next", None)
        else:
            self._pacemaker_accum = 0.0
            self._pacemaker_next = None
        self._time = 0.0

    # ── Ground truth helpers ──

    def get_wave_coverage(self, threshold: float = 0.0) -> float:
        """Fraction of field with active calcium signal (u > threshold)."""
        return round(float((self.u > threshold).mean()), 4)

    def get_wave_front(self, threshold: float = 0.5) -> list:
        """Get positions of wavefront pixels (leading edge of active region).

        Returns list of (x, y) in world coordinates where the wave is actively
        rising (u > threshold and gradient is positive).
        """
        # Find active region on coarse grid
        active = self.u > threshold
        # Erode to find interior, then subtract to get boundary
        from scipy.ndimage import binary_erosion
        interior = binary_erosion(active)
        front = active & ~interior
        fy, fx = np.nonzero(front)
        # Scale to world coordinates
        scale = self._scale
        return [(round(float(x * scale), 1), round(float(y * scale), 1))
                for x, y in zip(fx, fy)]

    def get_ground_truth(self) -> dict:
        front = self.get_wave_front()
        return {
            "wave_coverage": self.get_wave_coverage(),
            "mean_u": round(float(self.u.mean()), 4),
            "max_u": round(float(self.u.max()), 4),
            "grid_size": self.width,
            "sim_size": self.SIM_SIZE,
            "time": round(self._time, 2),
            "slm_mode": "inhibit" if self._slm_mode == 1 else "excite",
            "n_wavefront_pixels": len(front),
        }
