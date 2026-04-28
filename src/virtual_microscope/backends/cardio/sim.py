"""
CardioSim — Beating cardiomyocyte monolayer with wave propagation.

Dense confluent tissue with excitable-wave cellular automaton on a
128×128 grid, overlaid with ~300 packed cells for rendering.
Produces visible propagating calcium wavefronts (GCaMP-like signal).

Key features:
  - Planar calcium waves from a primary pacemaker site
  - Arrhythmic ectopic focus with faster firing rate
  - SLM optogenetic pacing: illuminate region to trigger waves
  - Drug response: frequency, coupling, amplitude modifiers
  - Dense tissue rendering: Voronoi-like at high magnification

Wave model: 3-state cellular automaton (resting → excited → refractory)
with nearest-neighbor propagation.  GCaMP fluorescence accumulates
during excitation and decays exponentially, giving wide bright bands.

Usage via SimulationBridge:
    sim = CardioSim(grid_size=512, seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class CardioSim(SimBase):
    """Beating cardiomyocyte monolayer with FHN-based wave propagation.

    A confluent monolayer of ~300 cardiomyocytes coupled by gap junctions.
    Calcium dynamics on a 128×128 PDE grid produce visible propagating
    wavefronts. Each cell samples its intensity from the calcium field.

    Channels:
      - mode 0: Brightfield — dense cell outlines, contraction visible
      - mode 1: GCaMP (nucleus channel) — calcium transient (bright = systole)
      - mode 2: Membrane channel — cell boundaries (gap junctions)
    """

    continuous = True

    # PDE grid size (coarse for speed)
    SIM_SIZE = 128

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
        grid_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_cells: int = 300,
        seed: int = 42,
        fixed_dt: float = 0.0,
        normal_freq: float = 1.0,
        arrhythmia_freq: float = 1.8,
        arrhythmia_fraction: float = 0.12,
        coupling_strength: float = 2.0,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=grid_size, height=grid_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "GREEN"): 1,      # GCaMP
                ("mScarlet3(569/582)", "ORANGE"): 2,   # cell-junctions
            },
        )

        self.n_cells = n_cells
        self._noise_rng = np.random.default_rng(seed + 7777)
        self._seed = seed
        self.normal_freq = normal_freq
        self.arrhythmia_freq = arrhythmia_freq
        self.coupling_strength = coupling_strength

        # ── Dense cell layout (Poisson-disk-like) ──
        self._generate_cells(n_cells, grid_size)

        # ── Excitable-wave cellular automaton ──
        N = self.SIM_SIZE
        self._pde_scale = grid_size / N  # world px per PDE pixel (4.0)

        # Automaton parameters
        self._APD = 4           # excited for 4 steps
        self._RRP = 8           # refractory for 8 more steps (min cycle = 12)
        # v6 (2026-04-28): reduced from 20 → 8 substeps/snap. The old
        # rate compressed wave nucleation + propagation across the entire
        # 128×128 grid into ~3 frames; pacemaker/ectopic focal spots were
        # invisible on rendered output because the very first rendered
        # frame already showed a wave 20 PDE-px (160 world-px) wide. With
        # 8 substeps/snap, the pacemaker firing spreads ~8 PDE-px per
        # frame so the first 1-2 post-fire frames show a focal bright
        # spot localised at the pacemaker site. Pacemaker period scales
        # accordingly (see _pacemaker_period_steps below) so the
        # observable beat frequency is preserved.
        self.steps_per_snap = 8  # automaton steps per step()

        # State field: 0=resting, 1.._APD=excited, _APD+1.._APD+_RRP=refractory
        self._ca_state = np.zeros((N, N), dtype=np.int32)

        # GCaMP fluorescence (accumulates during excitation, decays)
        self._gcamp = np.zeros((N, N), dtype=np.float64)
        self._tau_gcamp = 40.0    # decay time constant (steps)
        self._alpha_gcamp = 0.25  # accumulation rate per excited step
        self._gcamp_decay = np.exp(-1.0 / self._tau_gcamp)

        # Time since last excitation onset (per PDE pixel).
        # Used at render time to shape the calcium transient as a sharp
        # upstroke + slower decay (Cell Reports / Circ Res GCaMP6f traces:
        # rise ~30-50 ms, decay tau ~250-400 ms). Without this, the bare
        # _gcamp accumulation field renders as a uniform plateau across
        # the whole excited region — no leading bright edge, no recovery
        # trail. Sentinel: large value = never fired (or fired long ago).
        self._t_since_ex = np.full((N, N), 1e6, dtype=np.float32)
        # Per-PDE-pixel excitability (heterogeneous coupling). Real CM
        # cultures have weakly-coupled patches that fire weakly even
        # mid-wave; bake one noise field at sim-construct time so the
        # wavefront is amplitude-modulated.
        ex_rng = np.random.default_rng(seed + 1313)
        ex_field = ex_rng.normal(0, 1.0, (N, N)).astype(np.float32)
        ex_field = cv2.GaussianBlur(ex_field, (5, 5), 1.5)
        # Map to [0.55, 1.15] excitability gain — most cells normal, tail
        # of weak responders gives "spark"-like dim regions.
        self._excitability = (0.85 + 0.30 * np.tanh(ex_field * 0.7)).astype(np.float32)

        # Backward-compat aliases (some code reads self.u / self.Du)
        self.Du = 1.0   # nominal diffusion (for GT/drug interface)
        self.pde_dt = 0.005  # nominal PDE dt (for GT calculations)

        # Pacemaker sites (on automaton grid)
        # Primary pacemaker: cluster at bottom-left quadrant
        self._pacemaker_main = (N // 4, N // 4)
        self._pacemaker_radius = 6
        # Period in automaton steps: steps_per_snap * frames_per_beat
        # At 1 Hz with 10 frames/s (steps_per_snap=20 per step, step=1 frame):
        # pm_period = steps_per_snap / normal_freq * 10  -- but simplified:
        # We want PM to fire every N steps → frequency = steps_per_snap/pm_period Hz
        self._pacemaker_period_steps = round(self.steps_per_snap * 10.0 / normal_freq)
        self._pacemaker_accum = 0

        # Arrhythmic ectopic focus: cluster at top-right
        n_arrhythmic = max(1, int(n_cells * arrhythmia_fraction))
        self._ectopic_center = (3 * N // 4, 3 * N // 4)
        self._ectopic_radius = 4
        self._ectopic_period_steps = round(self.steps_per_snap * 10.0 / arrhythmia_freq)
        self._ectopic_accum = round(self._ectopic_period_steps * 0.3)
        self._ectopic_active = True

        # Build pacemaker/ectopic masks on grid
        Y, X = np.ogrid[:N, :N]
        self._pm_mask = (
            (X - self._pacemaker_main[0]) ** 2
            + (Y - self._pacemaker_main[1]) ** 2
            < self._pacemaker_radius ** 2
        )
        self._ec_mask = (
            (X - self._ectopic_center[0]) ** 2
            + (Y - self._ectopic_center[1]) ** 2
            < self._ectopic_radius ** 2
        )

        # Backward-compat period properties (in seconds for GT)
        self._pacemaker_period = 1.0 / normal_freq
        self._ectopic_period = 1.0 / arrhythmia_freq

        # Mark arrhythmic cells (those near ectopic focus)
        ectopic_world = (
            self._ectopic_center[0] * self._pde_scale,
            self._ectopic_center[1] * self._pde_scale,
        )
        dist_to_ectopic = np.sqrt(
            (self.centers[:, 0] - ectopic_world[0]) ** 2
            + (self.centers[:, 1] - ectopic_world[1]) ** 2
        )
        sorted_idx = np.argsort(dist_to_ectopic)
        self._is_arrhythmic = np.zeros(n_cells, dtype=bool)
        self._is_arrhythmic[sorted_idx[:n_arrhythmic]] = True

        # SLM stimulation
        self._stim_mask = None  # bool array on SIM_SIZE grid
        self._stim_strength = 2.0

        # Cell intensity cache
        self._cell_intensities = np.zeros(n_cells)
        # Per-cell dye loading variation (heterogeneous baseline)
        self._dye_loading = 0.6 + 0.4 * self.rng.random(n_cells)

        # Drug response
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_onset_rate = 0.05
        self._drug_washout_rate = 0.03
        self._drug_washing_out = False
        self._base_Du = self.Du
        self._base_pacemaker_period = self._pacemaker_period
        self._base_ectopic_period = self._ectopic_period
        self._base_pm_period_steps = self._pacemaker_period_steps
        self._base_ec_period_steps = self._ectopic_period_steps
        self._drug_profiles = {
            "isoproterenol": {"freq_mult": 1.5, "Du_mult": 1.0, "amplitude_mult": 1.0},
            "verapamil": {"freq_mult": 0.7, "Du_mult": 0.6, "amplitude_mult": 0.8},
            "lidocaine": {"freq_mult": 1.0, "Du_mult": 0.4, "amplitude_mult": 1.0},
            "caffeine": {"freq_mult": 1.3, "Du_mult": 0.85, "amplitude_mult": 1.1},
        }
        self._drug_amplitude_mult = 1.0

        # Cell-to-PDE coordinate mapping (precomputed)
        self._cell_pde_y = np.clip(
            (self.centers[:, 1] / self._pde_scale).astype(int), 0, N - 1)
        self._cell_pde_x = np.clip(
            (self.centers[:, 0] / self._pde_scale).astype(int), 0, N - 1)

        # Pre-run: advance to a clean quiescent baseline JUST BEFORE the
        # primary pacemaker's next fire. This makes the first rendered
        # frame after construct (or after reset) deterministically show
        # the wave nucleating at the pacemaker site — load-bearing for
        # any scenario that asks the agent to identify the pacemaker
        # location from a single early-cycle GCaMP frame (e.g. the
        # cardio-two-pacemaker variants).
        # Run ~1 cycle minus a few substeps so pacemaker_accum lands
        # just below period_steps; next step() fires the pacemaker
        # within the first few substeps and the focal spot is visible.
        self._evolve(self._pacemaker_period_steps - 4)
        # Suppress any residual GCaMP from the warmup so the first
        # post-construct snap shows a clean baseline (otherwise the
        # exponential decay from the warmup wave still glows).
        self._gcamp[:] = 0.0
        self._t_since_ex[:] = 1e6
        self._ca_state[:] = 0
        # Re-seed pacemaker accum so it fires within the first 1-2
        # substeps of the first user step() call.
        self._pacemaker_accum = self._pacemaker_period_steps - 1
        self._ectopic_accum = round(self._ectopic_period_steps * 0.3)
        self._update_intensities()

        # Precompute Voronoi tessellation for rendering
        self._build_voronoi()

        # Optical pipelines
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

    # ── Cell generation ──

    def _generate_cells(self, n_cells, grid_size):
        """Generate dense packed cell layout using jittered grid."""
        side = int(np.ceil(np.sqrt(n_cells * 1.1)))
        spacing = grid_size / side
        self.cell_radius = spacing * 0.45  # nearly touching

        candidates = []
        for row in range(side):
            for col in range(side):
                x = (col + 0.5) * spacing + self.rng.uniform(-spacing * 0.15, spacing * 0.15)
                y = (row + 0.5) * spacing + self.rng.uniform(-spacing * 0.15, spacing * 0.15)
                x = np.clip(x, 2, grid_size - 2)
                y = np.clip(y, 2, grid_size - 2)
                candidates.append([x, y])

        candidates = np.array(candidates)
        # Randomly select n_cells from candidates
        if len(candidates) > n_cells:
            idx = self.rng.choice(len(candidates), n_cells, replace=False)
            self.centers = candidates[idx]
        else:
            self.centers = candidates[:n_cells]
            self.n_cells = len(self.centers)

    def _build_voronoi(self):
        """Precompute Voronoi cell labels and sarcomere texture.

        Computed at world resolution (512×512) and upscaled to internal
        resolution for speed. Cell boundaries are warped by a low-frequency
        Perlin-like noise field so they read as wobbly biological membranes
        rather than perfect polygons. Sarcomere striations computed per
        cell orientation.
        """
        s = self.internal_scale
        h_w, w_w = self.height, self.width  # world resolution
        h_i, w_i = self._ih, self._iw      # internal resolution

        # ── Boundary-warp displacement field (multi-scale) ──
        # Real cardiomyocyte membranes are not straight lines. We add a
        # multi-octave 2D displacement field to the lookup coordinates so
        # the nearest-centroid assignment produces wavy biological
        # boundaries instead of perfect Voronoi polygons.
        warp_rng = np.random.default_rng(self._seed + 222)

        def _make_octave(noise_grid, sigma_blur):
            n = warp_rng.normal(0, 1.0, (noise_grid, noise_grid)).astype(np.float32)
            n = cv2.GaussianBlur(n, (5, 5), sigma_blur)
            return cv2.resize(n, (w_w, h_w), interpolation=cv2.INTER_CUBIC)

        # Octave 1: coarse warp (wavelength ~ grid_size/8 ≈ 64 world px)
        warp_x = _make_octave(8, 1.0) * 1.0
        warp_y = _make_octave(8, 1.0) * 1.0
        # Octave 2: medium warp (wavelength ~ 32 world px)
        warp_x += _make_octave(16, 1.2) * 0.6
        warp_y += _make_octave(16, 1.2) * 0.6
        # Octave 3: fine warp (wavelength ~ 16 world px → membrane ruffle)
        warp_x += _make_octave(32, 1.0) * 0.35
        warp_y += _make_octave(32, 1.0) * 0.35

        # Renormalize to target amplitude. 8 world-px ≈ ~8 µm membrane
        # wobble, comparable to in-vitro hiPSC-CM membrane irregularity.
        warp_amp = 8.0
        warp_x *= warp_amp / max(1e-6, np.std(warp_x))
        warp_y *= warp_amp / max(1e-6, np.std(warp_y))

        # Compute label map at world resolution (fast)
        yy, xx = np.mgrid[:h_w, :w_w]
        # Apply warp to lookup coords — each pixel "looks" from a slightly
        # displaced position, bending boundaries.
        xx_w = (xx.astype(np.float32) + warp_x)
        yy_w = (yy.astype(np.float32) + warp_y)
        cx = self.centers[:, 0].astype(np.float32)
        cy = self.centers[:, 1].astype(np.float32)

        labels_world = np.zeros((h_w, w_w), dtype=np.int32)
        chunk = 64
        for y0 in range(0, h_w, chunk):
            y1 = min(y0 + chunk, h_w)
            dy = yy_w[y0:y1, :, None] - cy[None, None, :]
            dx = xx_w[y0:y1, :, None] - cx[None, None, :]
            labels_world[y0:y1] = np.argmin(dy ** 2 + dx ** 2, axis=2)

        # Upscale to internal resolution using nearest-neighbor
        if s > 1:
            self._cell_labels = cv2.resize(
                labels_world.astype(np.float32), (w_i, h_i),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.int32)
        else:
            self._cell_labels = labels_world

        # Precompute boundary mask (pixels where neighbors differ)
        # Use 4-connectivity for thin boundaries (intercalated discs)
        shifted_r = np.roll(self._cell_labels, 1, axis=1)
        shifted_d = np.roll(self._cell_labels, 1, axis=0)
        self._boundary_mask = (
            (self._cell_labels != shifted_r) | (self._cell_labels != shifted_d)
        )

        # ── Anti-aliased boundary intensity field ──
        # The internal-resolution boundary mask comes from INTER_NEAREST
        # upsample of the world-res label map → 1-internal-px-wide
        # stairstepped lines, clearly visible at 100x as 90° jaggies.
        # Strategy: keep the boundary thin (1 world-px = 4 internal-px
        # tall) BUT compute it at world-resolution then INTER_LINEAR
        # upsample. INTER_LINEAR interpolation across the world-pixel
        # grid naturally produces smooth diagonals from a stairstepped
        # binary, so the upsampled boundary has clean anti-aliased lines
        # at internal resolution without losing line crispness.
        sr_w = np.roll(labels_world, 1, axis=1)
        sd_w = np.roll(labels_world, 1, axis=0)
        bmask_w = ((labels_world != sr_w) | (labels_world != sd_w)).astype(np.float32)
        # Distance transform at world resolution
        dist_w = cv2.distanceTransform(
            (1 - bmask_w).astype(np.uint8), cv2.DIST_L2, 3,
        )
        # LINEAR upsample raw mask to internal — diagonals are interpolated
        if s > 1:
            self._boundary_intensity = cv2.resize(
                bmask_w, (w_i, h_i), interpolation=cv2.INTER_LINEAR,
            )
        else:
            self._boundary_intensity = bmask_w.copy()
        # Tiny final blur to clean up residual aliasing without spreading
        self._boundary_intensity = cv2.GaussianBlur(
            self._boundary_intensity, (3, 3), 0.6,
        )
        # Renormalise so peak is 1.0
        peak = float(self._boundary_intensity.max()) + 1e-6
        self._boundary_intensity /= peak

        # Phase contrast halo: gradient-fading bright fringe flanking
        # the dark intercalated disc lines — where OPL changes abruptly.
        # Compute halo at world-res from the world-res distance, then
        # LINEAR-upsample (matches the boundary-intensity treatment, so
        # halo and boundary stay aligned without stairstep artifacts).
        halo_width_w = 3.0  # world px
        halo_falloff_w = np.clip(1.0 - dist_w / halo_width_w, 0, 1)
        halo_falloff_w[bmask_w > 0] = 0  # boundary itself is dark
        if s > 1:
            halo_falloff = cv2.resize(
                halo_falloff_w, (w_i, h_i), interpolation=cv2.INTER_LINEAR,
            )
        else:
            halo_falloff = halo_falloff_w
        self._halo_gradient = (halo_falloff ** 1.2 * 55.0).astype(np.float32)

        # Precompute nucleus mask + chromatin texture + nucleoli (visible at 20x+)
        # CM nuclei: ~10 µm diameter, slightly offset from cell centroid,
        # ovoid (not circular), with internal chromatin speckles and 1-2
        # bright perinucleolar dense spots. References:
        # PMC10487505 (mechanosensing in CM nuclei), Specialized compartments
        # of cardiac nuclei (PMC3013444): heterochromatin patchy at periphery,
        # nucleoli visible as dense phase-contrast structures.
        nuc_mask = np.zeros((h_i, w_i), dtype=np.float32)
        nucleolus_mask = np.zeros((h_i, w_i), dtype=np.float32)
        nuc_world_centers = np.zeros((self.n_cells, 2), dtype=np.float32)
        nuc_world_radii = np.zeros(self.n_cells, dtype=np.float32)
        nuc_rng = np.random.default_rng(self._seed + 4242)
        nuc_radius_world = 4.0  # world px ≈ 4 µm radius
        for ci in range(self.n_cells):
            # Slight offset from cell centroid (real nuclei aren't perfectly centered)
            off_x = nuc_rng.normal(0, 1.5)
            off_y = nuc_rng.normal(0, 1.5)
            cx_world = self.centers[ci, 0] + off_x
            cy_world = self.centers[ci, 1] + off_y
            cx_i = int(cx_world * s)
            cy_i = int(cy_world * s)
            # Ovoid: separate radii on x/y axes
            r_world = nuc_radius_world + nuc_rng.normal(0, 0.5)
            r_world = max(2.5, r_world)
            ax_x = max(2 * s, int(r_world * s * nuc_rng.uniform(0.85, 1.15)))
            ax_y = max(2 * s, int(r_world * s * nuc_rng.uniform(0.85, 1.15)))
            angle_deg = float(nuc_rng.uniform(0, 180))
            cv2.ellipse(nuc_mask, (cx_i, cy_i), (ax_x, ax_y),
                        angle_deg, 0, 360, 1.0, -1)
            nuc_world_centers[ci] = (cx_world, cy_world)
            nuc_world_radii[ci] = r_world
            # Nucleoli: 1-2 bright dense spots inside nucleus (~0.8-1.5 µm)
            n_nucleoli = nuc_rng.choice([1, 1, 2], p=[0.4, 0.4, 0.2])
            for _ in range(n_nucleoli):
                # Random spot inside nucleus (within 0.55 of radius)
                rho = nuc_rng.uniform(0, 0.55) * r_world * s
                phi = nuc_rng.uniform(0, 2 * np.pi)
                nx_i = int(cx_i + rho * np.cos(phi))
                ny_i = int(cy_i + rho * np.sin(phi))
                nr = max(1, int(nuc_rng.uniform(0.7, 1.4) * s))
                cv2.circle(nucleolus_mask, (nx_i, ny_i), nr, 1.0, -1)
        # Soften nucleus boundary slightly (real nuclei have a fuzzy envelope edge)
        nuc_mask = cv2.GaussianBlur(nuc_mask, (3, 3), 0.6)
        nucleolus_mask = cv2.GaussianBlur(nucleolus_mask, (3, 3), 0.7)
        self._nuc_mask = nuc_mask
        self._nucleolus_mask = nucleolus_mask
        self._nuc_world_centers = nuc_world_centers
        self._nuc_world_radii = nuc_world_radii

        # Per-pixel chromatin texture inside nuclei (heterochromatin speckles).
        # Two octaves of low-pass noise modulated by the nucleus mask.
        chrom_rng = np.random.default_rng(self._seed + 8181)
        # Coarse heterochromatin patches (~1.5 µm clumps)
        coarse = chrom_rng.normal(0, 1.0,
                                  (max(8, h_i // 6), max(8, w_i // 6))).astype(np.float32)
        coarse = cv2.resize(coarse, (w_i, h_i), interpolation=cv2.INTER_CUBIC)
        coarse = cv2.GaussianBlur(coarse, (5, 5), 1.5)
        # Fine speckle (chromocenters, ~0.4 µm)
        fine = chrom_rng.normal(0, 1.0,
                                (max(8, h_i // 3), max(8, w_i // 3))).astype(np.float32)
        fine = cv2.resize(fine, (w_i, h_i), interpolation=cv2.INTER_CUBIC)
        fine = cv2.GaussianBlur(fine, (3, 3), 0.8)
        self._chromatin_texture = (0.65 * coarse + 0.35 * fine).astype(np.float32)
        # Normalize to roughly unit std so amplitude scaling is predictable.
        cstd = float(np.std(self._chromatin_texture)) + 1e-6
        self._chromatin_texture /= cstd

        # Precompute sarcomere striation texture (visible at 40x)
        # Per-cell myofibril orientation (random, 0..π) — but with a weak
        # global preference (anisotropic monolayers tend to align).
        global_orient = self.rng.uniform(0, np.pi)
        per_cell_jitter = self.rng.normal(0, 0.6, self.n_cells)  # rad
        self._cell_orientation = np.mod(global_orient + per_cell_jitter, np.pi)

        # Per-cell phase offset — sarcomere bands don't align across cell-cell
        # boundaries (each cell builds myofibrils independently).
        per_cell_phase = self.rng.uniform(0, 2 * np.pi, self.n_cells)

        orient_map = self._cell_orientation[self._cell_labels]
        phase_map = per_cell_phase[self._cell_labels]
        yy, xx = np.mgrid[:h_i, :w_i]

        # Sarcomere period ≈ 1.8-2.2 µm ≈ 2.5 world px ≈ 10 internal px
        # Add per-cell period jitter (myofibril spacing varies cell-to-cell
        # depending on maturation state).
        per_cell_period = 2.5 * (1.0 + 0.15 * self.rng.normal(0, 1.0, self.n_cells))
        period_map = per_cell_period[self._cell_labels] * s

        phase = (xx * np.cos(orient_map) + yy * np.sin(orient_map)) \
            * (2.0 * np.pi / period_map) + phase_map
        sarc = np.sin(phase)

        # Per-cell sarcomere visibility (some cells have organised myofibrils,
        # others are immature with weak striations). Beta-distributed: most
        # cells have moderate-to-good striation, a tail of immature cells.
        sarc_visibility = self.rng.beta(2.5, 1.5, self.n_cells)
        vis_map = sarc_visibility[self._cell_labels]

        # Modulate amplitude with low-freq noise → striation contrast varies
        # locally within each cell. v5: stronger bundle/gap modulation so
        # each cell has visible regions of dense myofibril packing
        # alternating with sparser cytoplasm — real CMs don't show
        # uniform sarcomere stripes from edge to edge (Bray et al. Cell
        # Motil Cytoskeleton 2008; SarcGraph regional analysis paper
        # arxiv:2511.11913). Two-octave bundle field:
        bundle_rng = np.random.default_rng(self._seed + 333)
        # Coarse bundles (~6-8 µm regions of dense packing)
        coarse = bundle_rng.normal(0, 1.0, (h_i // 12, w_i // 12)).astype(np.float32)
        coarse = cv2.GaussianBlur(coarse, (5, 5), 1.5)
        coarse = cv2.resize(coarse, (w_i, h_i), interpolation=cv2.INTER_CUBIC)
        # Fine bundle structure (~2-3 µm sub-regions)
        fine = bundle_rng.normal(0, 1.0, (h_i // 6, w_i // 6)).astype(np.float32)
        fine = cv2.GaussianBlur(fine, (3, 3), 1.0)
        fine = cv2.resize(fine, (w_i, h_i), interpolation=cv2.INTER_CUBIC)
        bundle_field = 0.7 * coarse + 0.3 * fine
        # Map to [0.0, 1.4] — cells now have actual bundle gaps where
        # bundle_field falls below threshold, giving visible breaks in
        # the sarcomere pattern. Without this, every cell renders
        # uniform parallel stripes from edge to edge.
        bundle_mod = np.clip(0.7 + 0.9 * np.tanh(bundle_field * 0.9), 0.0, 1.4)

        self._striation_tex = (sarc * vis_map * bundle_mod * 8.0).astype(np.float32)
        # Mask out boundary pixels (no striations at cell edges)
        self._striation_tex[self._boundary_mask] = 0

    # ── Backwards-compatible properties ──

    @property
    def theta(self):
        """Backwards compat: cell phases derived from calcium intensity."""
        return self._cell_intensities * 2 * np.pi

    @theta.setter
    def theta(self, val):
        """Accept theta writes for backward compat (resets automaton)."""
        self._ca_state[:] = 0
        self._gcamp[:] = 0.0
        self._t_since_ex[:] = 1e6
        self._pacemaker_accum = 0
        self._ectopic_accum = round(self._ectopic_period_steps * 0.3)
        self._update_intensities()

    @property
    def omega(self):
        """Backwards compat: frequency array (same as pacemaker freq)."""
        freqs = np.full(self.n_cells, 2 * np.pi * self.get_pacemaker_freq())
        freqs[self._is_arrhythmic] = 2 * np.pi * self.get_ectopic_freq()
        return freqs

    @omega.setter
    def omega(self, val):
        """Accept omega writes — maps to pacemaker period."""
        mean_omega = np.mean(val)
        if mean_omega > 0:
            self._pacemaker_period = 2 * np.pi / mean_omega

    @property
    def _base_omega(self):
        """Backwards compat."""
        return self.omega

    @_base_omega.setter
    def _base_omega(self, val):
        pass

    @property
    def _base_coupling(self):
        """Backwards compat."""
        return self.coupling_strength

    @_base_coupling.setter
    def _base_coupling(self, val):
        self.coupling_strength = val

    # ── Cellular automaton wave dynamics ──

    def _evolve(self, n_steps):
        """Advance excitable-wave automaton for n_steps.

        3-state model per grid point:
          0         = resting (can be triggered by excited neighbor)
          1.._APD   = excited (emits GCaMP, triggers resting neighbors)
          _APD+1.._APD+_RRP = refractory (unresponsive)

        Wave propagation: resting cells become excited if any
        nearest-neighbor is in early excitation (state 1..2).
        """
        state = self._ca_state
        gcamp = self._gcamp
        APD, RRP = self._APD, self._RRP
        total_cycle = APD + RRP
        gc_decay = self._gcamp_decay
        gc_alpha = self._alpha_gcamp

        # Prepare SLM mask (resize if needed)
        stim = None
        if self._stim_mask is not None and np.any(self._stim_mask):
            stim = self._stim_mask
            N = self.SIM_SIZE
            if stim.shape != (N, N):
                stim = cv2.resize(
                    stim.astype(np.uint8), (N, N),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)

        for _ in range(n_steps):
            # Advance all active cells
            active = state > 0
            state[active] += 1

            # Cells that complete refractory → resting
            state[state > total_cycle] = 0

            # Trigger: resting cells excited by neighbors in early excitation
            # 8-connectivity for isotropic (circular) wavefront propagation
            resting = state == 0
            early_ex = (state >= 1) & (state <= 2)
            # Cardinal neighbors
            trigger = (
                np.roll(early_ex, 1, 0) | np.roll(early_ex, -1, 0)
                | np.roll(early_ex, 1, 1) | np.roll(early_ex, -1, 1)
            )
            # Diagonal neighbors
            trigger |= (
                np.roll(np.roll(early_ex, 1, 0), 1, 1)
                | np.roll(np.roll(early_ex, 1, 0), -1, 1)
                | np.roll(np.roll(early_ex, -1, 0), 1, 1)
                | np.roll(np.roll(early_ex, -1, 0), -1, 1)
            )
            state[resting & trigger] = 1

            # Pacemaker firing
            self._pacemaker_accum += 1
            if self._pacemaker_accum >= self._pacemaker_period_steps:
                self._pacemaker_accum = 0
                resting_pm = (state[self._pm_mask] == 0)
                if resting_pm.sum() > 0.5 * self._pm_mask.sum():
                    state[self._pm_mask & (state == 0)] = 1

            # Ectopic focus firing
            if self._ectopic_active:
                self._ectopic_accum += 1
                if self._ectopic_accum >= self._ectopic_period_steps:
                    self._ectopic_accum = 0
                    resting_ec = (state[self._ec_mask] == 0)
                    if resting_ec.sum() > 0.5 * self._ec_mask.sum():
                        state[self._ec_mask & (state == 0)] = 1

            # SLM stimulation: trigger resting cells under illumination
            if stim is not None:
                state[stim & (state == 0)] = 1

            # GCaMP fluorescence
            excited = (state >= 1) & (state <= APD)
            gcamp[excited] += gc_alpha
            gcamp *= gc_decay
            np.clip(gcamp, 0, 1.5, out=gcamp)

            # Track time-since-excitation-onset (state==1 = onset).
            # Tracks per-pixel age of the most recent calcium upstroke so
            # the renderer can shape the transient as a sharp leading
            # edge with a trailing recovery dim, instead of the bare
            # gcamp accumulator's uniform plateau.
            self._t_since_ex += 1.0
            self._t_since_ex[state == 1] = 0.0

        self._ca_state = state
        self._gcamp = gcamp
        self._time += n_steps
        self._update_intensities()

    def _update_intensities(self):
        """Sample GCaMP field at each cell's position."""
        gc_vals = self._gcamp[self._cell_pde_y, self._cell_pde_x]
        self._cell_intensities = (
            np.clip(gc_vals, 0, 1) * self._dye_loading * self._drug_amplitude_mult
        )

    def _get_stimulated_cells(self) -> np.ndarray:
        """Check which cells are under SLM illumination."""
        stimulated = np.zeros(self.n_cells, dtype=bool)
        if self._stim_mask is None:
            return stimulated
        for i in range(self.n_cells):
            gx = self._cell_pde_x[i]
            gy = self._cell_pde_y[i]
            if self._stim_mask[gy, gx]:
                stimulated[i] = True
        return stimulated

    # ── Temperature response ──

    def _temp_rate_factor(self) -> float:
        """Beating-rate multiplier. Cardiomyocytes optimal at 37°C.

        Q10 ≈ 2.5 for cardiac conduction. Hypothermia slows beating;
        hyperthermia speeds it up. Below 20°C cells are essentially
        quiescent; above 42°C heat damage begins.
        """
        temp = self._get_temperature()
        if temp < 15:
            return 0.05  # near-quiescent
        factor = 2.5 ** ((temp - 37) / 10.0)
        if temp > 42:
            factor *= max(0.1, 1.0 - (temp - 42) * 0.3)
        return factor

    def step(self, dt: float = 1.0):
        """Advance simulation, scaling PDE steps proportional to dt."""
        temp_factor = self._temp_rate_factor()
        n_steps = max(1, round(dt * self.steps_per_snap * temp_factor))
        self._accumulate_z_drift(dt)
        self._update_drug_effect()
        self._evolve(n_steps)

    def step_autonomous(self, dt: float = 1.0):
        """Advance PDE WITH continuous SLM optogenetic pacing.

        Used by RealtimeEngine for background dynamics. SLM stimulation
        triggers resting cells under illumination — this is continuous
        optogenetic pacing and must be applied during background stepping.
        Drug effects and pacemakers also continue firing.
        """
        temp_factor = self._temp_rate_factor()
        n_steps = max(1, round(dt * self.steps_per_snap * temp_factor))
        self._accumulate_z_drift(dt)
        self._update_drug_effect()
        self._evolve(n_steps)

    # ── Rendering ──

    def _render_bf_full(self) -> np.ndarray:
        """Brightfield: dense confluent tissue with phase contrast rendering.

        Phase contrast cardiomyocyte monolayer:
          - Cell bodies are darker than background (higher refractive index)
          - Intercalated discs (cell-cell junctions) are prominent dark lines
          - Phase halos flank boundaries (bright ring from OPL gradient)
          - Sarcomere striations visible at 40x (~2 µm period)
          - Nuclei lighter (less dense, shade-off)
          - Contraction: cells darken + boundary gaps widen during systole
        """
        h, w = self._ih, self._iw

        # Base: cell bodies with contraction-dependent darkening
        # Resting ~120 gray, contracting ~95 gray (darker in phase contrast)
        cell_vals = 120.0 - 25.0 * self._cell_intensities
        body = cell_vals[self._cell_labels].astype(np.float32)

        # Nuclei: lighter ovals (nuclear shade-off, less dense cytoplasm)
        # then add chromatin texture and dark nucleoli (PC nucleoli are
        # bright phase-dense → appear DARK in positive PC convention here).
        body += self._nuc_mask * 16.0
        # Heterochromatin speckles inside nuclei: ±5 grey amplitude, modulated
        # by nucleus mask so cytoplasm is unaffected. Real CM nuclei show
        # patchy heterochromatin even in PC.
        body += self._nuc_mask * self._chromatin_texture * 5.0
        # Nucleoli: dense phase-contrast structures → darker spots inside
        # the bright nuclear shade. Subtract ~20 grey at nucleolus pixels.
        body -= self._nucleolus_mask * 22.0

        # Sarcomere striations (visible at 40x, averaged out at 10x)
        body += self._striation_tex

        # Phase contrast halo: gradient bright fringe flanking cell boundaries
        # Brightest near the boundary edge, fading toward cell interior
        body += self._halo_gradient

        # Intercalated discs: anti-aliased dark lines at cell-cell junctions
        # v5: soft Gaussian intensity profile instead of v4's hard 1-px
        # line threshold — the hard line was clearly visible as stair-
        # stepped 90° jaggies at 100x because the boundary mask itself
        # comes from INTER_NEAREST upsample of the world-res label map.
        # Lerp body toward the dark-disc value (60) by boundary_intensity:
        # peak boundary → body=60, off-boundary → body unchanged.
        # Discs at 60 (was 82 in v4) gives a stronger dark line that
        # reads clearly even after the line is anti-aliased thinner.
        # References: Drew et al. PMC4410286 hiPSC-CM phase contrast
        # (intercalated discs as dark lines), Bray et al. Cell Motil
        # Cytoskeleton 2008.
        bi = self._boundary_intensity
        body = body * (1.0 - bi) + 60.0 * bi

        # Contraction-dependent halo brightening: contracting cells
        # cause more phase shift → brighter halo
        px_calcium = self._cell_intensities[self._cell_labels]
        body += self._halo_gradient * px_calcium * 0.3

        # Subcellular texture: faint granular cytoplasm (mitochondria,
        # myofibril bundles edge-on). Two-tier: small global granularity
        # plus stronger cell-modulated organelle texture so cells don't
        # render as flat polygons. Mask out boundary so junctions remain
        # crisp dark lines.
        if not hasattr(self, '_bf_texture'):
            tex_rng = np.random.default_rng(self._seed + 555)
            # Fine grain (read noise of the image, organelle haze)
            self._bf_texture = tex_rng.normal(0, 2.5, (h, w)).astype(np.float32)
            # Coarser cytoplasmic granularity (~2-3 µm patches: mito clusters)
            coarse = tex_rng.normal(0, 1.0, (max(16, h // 8), max(16, w // 8))).astype(np.float32)
            coarse = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
            coarse = cv2.GaussianBlur(coarse, (5, 5), 1.2)
            self._bf_organelles = coarse * 4.0
            # Damp organelle texture inside nuclei (nuclei are organelle-poor).
            self._bf_organelles_cyto_only = self._bf_organelles * (1.0 - 0.85 * self._nuc_mask)
        body += self._bf_texture
        body += self._bf_organelles_cyto_only

        body = np.clip(body, 0, 255).astype(np.uint8)
        img = np.stack([body, body, body], axis=2)
        return img

    def _render_nuc_full(self) -> np.ndarray:
        """GCaMP channel: calcium wave with proper transient shape.

        v5 (this audit) changes over v3+v4:
          * Wave field is now built from `_t_since_ex` (per-pixel age of
            the most recent excitation onset) instead of the bare `_gcamp`
            accumulator. The age field is mapped through a GCaMP6f-style
            transient response (sharp 50ms upstroke, 250-400ms decay) so
            the rendered wave has a bright leading edge and a darker
            recovery trail behind it — instead of a uniform plateau over
            the whole excited region (Sun et al., Cell Reports
            10.1016/j.celrep.2020.108097; Chen et al. Nature 2013 GCaMP6).
          * Two-pass isotropisation: a small morphological close (round
            kernel) on the upsampled field rounds the diamond-front
            corners produced by the 8-connectivity automaton, then a
            wider Gaussian (sigma ~6*s ≈ 1.5 PDE pixels) suppresses the
            16-internal-px lattice harmonic. v4's 4*s sigma still left a
            visible block lattice.
          * Per-pixel excitability: bakes a low-frequency noise field
            during construct and modulates the wave amplitude per PDE
            pixel — so the wavefront is amplitude-bumpy (mimicking the
            patchy coupling of in-vitro hiPSC-CM monolayers; PMC4410286).
            Without this, every cell mid-wave fires at the same brightness.
          * Cytoplasmic microdomain texture (carry-over from v3).
        """
        h, w = self._ih, self._iw
        s = self.internal_scale

        # ── Per-PDE-pixel transient shape from age field ──
        # Map age (PDE-substeps since last excitation onset) to a GCaMP
        # response amplitude. Two regimes:
        #   age < APD : rising — linear ramp (sharp upstroke)
        #   age >= APD : decaying — exponential with tau_gcamp
        # APD = 4 substeps (≈ 50 ms at 10 substeps/s real time scale).
        # Decay tau_gcamp = 40 substeps (≈ 400 ms).
        APD = self._APD
        age = self._t_since_ex
        # Rising fraction (0..1) over APD substeps
        rise = np.clip(age / max(1.0, APD), 0.0, 1.0)
        # Exponential decay after the peak
        decay_age = np.maximum(0.0, age - APD)
        decay = np.exp(-decay_age / self._tau_gcamp).astype(np.float32)
        # Modulate by per-pixel excitability so weakly-coupled patches
        # fire dimmer. Multiply only the rising/peak region to preserve
        # the basal F0 in dark regions.
        transient = (rise * decay) * self._excitability
        # Saturate at 1.0 (peak ~ 1.0)
        np.clip(transient, 0, 1.0, out=transient)

        # ── Wavefront isotropisation (PDE-resolution preprocessing) ──
        # The 8-connectivity automaton produces square/diamond wavefronts
        # (Chebyshev-distance front geometry). We need to render circular
        # wave fronts. Three-stage isotropisation:
        #
        # (1) PDE-resolution radial blur with an ELLIPSE-kernel close to
        #     round the corners of the active region.
        # (2) PDE-resolution Gaussian blur (sigma=1 PDE pixel) before
        #     upsample — this softens the diamond geometry into a near-
        #     circular profile.
        # (3) Internal-resolution wider Gaussian (sigma 8*s ≈ 2 PDE pixels)
        #     to fully erase the 16-internal-px lattice harmonic.
        # v6: stronger PDE-resolution rounding so we can keep the
        # internal-resolution blur small and preserve the focal
        # pacemaker spot. 7×7 ellipse close (was 5×5) plus sigma=2 PDE
        # pixel blur (was 1) does most of the diamond-front correction
        # at PDE resolution.
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        active_mask = (transient > 0.05).astype(np.uint8)
        closed_mask = cv2.morphologyEx(active_mask, cv2.MORPH_CLOSE, kernel_close)
        transient = transient * (closed_mask.astype(np.float32) * 0.85 + 0.15)
        # PDE-resolution pre-blur with sigma=2.5 PDE pixels — this is
        # the main isotropisation pass. Doing it at PDE-res means the
        # focal pacemaker spot (radius 6 PDE-px) survives as a
        # localised peak; doing it at internal-res with the same FWHM
        # would dilute the spot 4x harder (sigma×s). 2.5-PDE-px sigma
        # rounds the diamond front while still preserving sub-grid
        # locality of the pacemaker on the first AP cycle.
        transient = cv2.GaussianBlur(transient, (9, 9), 2.5)

        # Upsample with INTER_CUBIC (smoother than the bare automaton)
        gcamp_field = cv2.resize(
            transient, (w, h), interpolation=cv2.INTER_CUBIC,
        )
        # v6: dropped sigma from 8*s → 3*s. The 8*s (=32 internal-px =
        # 8 PDE-px FWHM ~19 PDE-px) was so wide it swallowed the
        # 24-world-px-radius pacemaker focal spot into the surrounding
        # tissue baseline, defeating the "wave nucleates at this site"
        # visual contract. The PDE-resolution pre-blur (sigma 1 PDE-px)
        # plus the morphological close already break the diamond-front
        # geometry. The internal-res blur only needs to suppress the
        # 4-internal-px upsample lattice from INTER_CUBIC, not erase a
        # 16-internal-px lattice (that was a v4/v5 leftover artifact).
        sigma = max(3.0, 3.0 * s)
        ksize = int(2 * round(3 * sigma) + 1)
        gcamp_field = cv2.GaussianBlur(gcamp_field, (ksize, ksize), sigma)
        np.clip(gcamp_field, 0, 1.2, out=gcamp_field)

        # ── Per-cell intensity (cellular-resolution sample of PDE) ──
        # Smooth this map slightly too so adjacent cells with different
        # PDE-pixel samples blend at the cell-cell boundary instead of
        # tiling sharply.
        per_cell_raw = self._cell_intensities[self._cell_labels]
        per_cell = cv2.GaussianBlur(per_cell_raw, (5, 5), 1.5)

        # Per-pixel dye loading (multiplicative gain — quiescent cells stay
        # dark, not flashed at their loading baseline).
        dye = (self._dye_loading * self._drug_amplitude_mult)[self._cell_labels]

        # Wave amplitude: smooth field carries the wavefront (85%) plus a
        # small cellular sharpening (15%) for per-cell discreteness without
        # tiling the wavefront.
        wave = 0.85 * gcamp_field + 0.15 * per_cell

        # ── Cytoplasmic microdomain texture (active-only) ──
        # Real GCaMP shows ~5-12% bright speckle modulation during firing
        # from local SR Ca²⁺ release events. Static texture pre-baked,
        # gated by current activity so it only appears when wave is on.
        if not hasattr(self, '_gcamp_microdomain'):
            md_rng = np.random.default_rng(self._seed + 6161)
            md = md_rng.normal(0, 1.0,
                               (max(16, h // 4), max(16, w // 4))).astype(np.float32)
            md = cv2.resize(md, (w, h), interpolation=cv2.INTER_CUBIC)
            md = cv2.GaussianBlur(md, (5, 5), 1.0)
            mstd = float(np.std(md)) + 1e-6
            self._gcamp_microdomain = md / mstd
        # Gate microdomain noise by local wave amplitude — speckle only
        # visible where calcium is firing (wave ≥ ~0.2).
        microdomain_gain = np.clip((wave - 0.15) * 1.5, 0, 1)
        wave = wave + self._gcamp_microdomain * 0.10 * microdomain_gain

        # Apply dye loading as multiplicative gain — but compress the
        # variation so very low-loading cells aren't invisible. Map
        # _dye_loading [0.6, 1.0] to effective gain [0.75, 1.05].
        eff_gain = 0.75 + 0.30 * (dye - 0.6) / 0.4
        signal = wave * np.clip(eff_gain, 0.5, 1.3)

        # Resting baseline: real GCaMP shows ~F0 = 15-20% of peak even at
        # rest (basal Ca²⁺). Add a small per-cell baseline so quiescent
        # cells aren't pitch black — they show their dye-loading baseline.
        # F0 modulated by per-cell dye loading.
        f0 = 0.10 * dye
        signal = signal + f0
        np.clip(signal, 0, 1.5, out=signal)

        # Map to pixel intensity: baseline + signal * scale
        base = 12.0
        img_f = base + signal * 200.0

        # ── Nuclear exclusion (GCaMP is cytoplasmic) ──
        # Real iPSC-CM GCaMP nuclei show ~60-70% of cytoplasmic intensity
        # (small NLS-free leak through nuclear pores). Apply 30% reduction
        # plus chromatin texture so nuclei aren't smooth flat ovals.
        nuc_loss_frac = 0.30 + 0.10 * self._chromatin_texture  # 20-40% loss
        img_f -= self._nuc_mask * signal * nuc_loss_frac * 200.0
        # Nucleoli are dense protein bodies ⇒ ~70% GCaMP exclusion (small
        # dark spots inside the nucleus).
        img_f -= self._nucleolus_mask * (signal * 70.0 + 8.0)

        # Subtle boundary dimming (cell-cell gaps attenuate signal)
        img_f[self._boundary_mask] -= 4.0

        np.clip(img_f, 0, 255, out=img_f)
        gcamp_img = img_f.astype(np.uint8)
        img = np.stack([gcamp_img, gcamp_img, gcamp_img], axis=2)
        return img

    def _render_mem_full(self) -> np.ndarray:
        """Membrane channel: punctate intercalated discs (Cx43 / N-cadherin).

        Real Cx43/N-cadherin staining is concentrated at end-to-end cell
        junctions (intercalated discs) as puncta, not continuous lines —
        plus weak diffuse cytoplasmic staining. Compute by:
          1. faint diffuse cytoplasm baseline
          2. boundary skeleton dilated for visible width
          3. random per-pixel punctation along boundaries (Cx43 plaques)
          4. extra brightness at boundary "endcap" regions where many
             cells meet (where intercalated discs are concentrated)
        """
        h, w = self._ih, self._iw

        if not hasattr(self, '_mem_static'):
            mem_rng = np.random.default_rng(self._seed + 444)
            s = self.internal_scale

            # Diffuse cytoplasm
            base = np.full((h, w), 14, dtype=np.float32)

            # Dilate boundary 1-2 px so it has visible width at native scale
            boundary_u8 = self._boundary_mask.astype(np.uint8) * 255
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            dilated = cv2.dilate(boundary_u8, kernel, iterations=1)
            boundary_thick = dilated > 0

            # Punctate Cx43 plaques along boundary — random clustering
            puncta_field = mem_rng.uniform(0, 1, (h, w)).astype(np.float32)
            # Smooth slightly so puncta have ~3-5px size
            puncta_field = cv2.GaussianBlur(puncta_field, (5, 5), 1.0)
            # Threshold to plaques
            plaques = (puncta_field > 0.55).astype(np.float32)
            # Smooth plaques to give them soft edges
            plaques = cv2.GaussianBlur(plaques, (3, 3), 0.7)

            # Find triple-junctions: places where many neighbouring cells
            # meet — Cx43 is concentrated there in real intercalated discs.
            cross = cv2.boxFilter(boundary_u8.astype(np.float32) / 255.0,
                                  -1, (5, 5))
            triple_junctions = (cross > 0.35).astype(np.float32)
            triple_junctions = cv2.GaussianBlur(triple_junctions, (5, 5), 1.0)

            # Cytoplasmic Cx43-vesicle field — Cx43 has a half-life of ~1-3h
            # so in real IF a substantial pool is en-route to the membrane in
            # cytoplasmic vesicles. Sparse bright dots scattered through the
            # cytoplasm (NOT at boundary, NOT in nucleus).
            cytoplasm_only = (~boundary_thick) & (self._nuc_mask < 0.3)
            n_vesicles = max(50, int(self.n_cells * 8))
            vesicle_field = np.zeros((h, w), dtype=np.float32)
            # Sample vesicle positions inside cells
            ys = mem_rng.integers(0, h, n_vesicles)
            xs = mem_rng.integers(0, w, n_vesicles)
            for yy, xx in zip(ys, xs):
                if cytoplasm_only[yy, xx]:
                    rad = mem_rng.integers(max(1, s // 2), max(2, s))
                    cv2.circle(vesicle_field, (int(xx), int(yy)),
                               int(rad), 1.0, -1)
            vesicle_field = cv2.GaussianBlur(vesicle_field, (3, 3), 0.7)

            # Diffuse cytoplasmic Cx43 (low-level haze, modulated per-cell —
            # some cells express more)
            cyto_haze_rng = np.random.default_rng(self._seed + 909)
            per_cell_expr = 0.5 + 0.7 * cyto_haze_rng.random(self.n_cells)
            per_cell_expr_map = per_cell_expr[self._cell_labels].astype(np.float32)

            # Diffuse base + plaque-boundary modulation + triple-junction boost
            mem = base.copy()
            # Cytoplasmic haze (per-cell varying low-level signal, ~0-12 grey)
            mem += per_cell_expr_map * cytoplasm_only.astype(np.float32) * 8.0
            # Cytoplasmic vesicles (bright dots ~30-50 grey)
            mem += vesicle_field * 38.0 * per_cell_expr_map
            # Boundary region: intermediate signal (~80) modulated by plaques
            mem[boundary_thick] = 65.0
            mem += plaques * boundary_thick * 100.0
            mem += triple_junctions * 50.0
            # Add subtle granular noise everywhere
            mem += mem_rng.normal(0, 2.0, (h, w)).astype(np.float32)

            np.clip(mem, 0, 255, out=mem)
            self._mem_static = mem.astype(np.uint8)

        membrane = self._mem_static
        img = np.stack([membrane, membrane, membrane], axis=2)
        return img

    # ── Template-method hooks ──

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

    def _handle_mask(self, mask) -> None:
        """Handle SLM mask -- map to PDE grid."""
        if np.any(mask):
            pde_mask = cv2.resize(
                mask.astype(np.uint8), (self.SIM_SIZE, self.SIM_SIZE),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            self._stim_mask = pde_mask
        else:
            self._stim_mask = None

    def reset(self, seed: int = None):
        super().reset(seed)
        self._ca_state[:] = 0
        self._gcamp[:] = 0.0
        self._t_since_ex[:] = 1e6
        self._pacemaker_accum = self._pacemaker_period_steps - 1
        self._ectopic_accum = round(self._ectopic_period_steps * 0.3)
        self._snap_count = 0
        self._time = 0.0
        self._stim_mask = None
        self._drug_active = False
        self._drug_effect = 0.0
        self._drug_amplitude_mult = 1.0
        self._pacemaker_period_steps = self._base_pm_period_steps
        self._ectopic_period_steps = self._base_ec_period_steps
        # v6: don't re-burn-in to mid-cycle. Reset state lands at
        # quiescent-just-before-fire, so first user step() shows the
        # wave nucleating from the pacemaker site (focal-source
        # contract). See __init__ for rationale.
        self._update_intensities()

    # ── Drug response ──

    def apply_drug(self, drug_name: str, onset_rate: float = 0.05):
        """Apply a cardiac drug with gradual onset.

        Drugs modify pacemaker frequency and/or conduction velocity:
          - isoproterenol: +50% freq (beta agonist, positive chronotropy)
          - verapamil: -30% freq, -40% conduction (Ca channel blocker)
          - lidocaine: -60% conduction (Na channel blocker)
          - caffeine: +30% freq, -15% conduction (mild stimulant)
        """
        if drug_name not in self._drug_profiles:
            raise ValueError(f"Unknown drug: {drug_name}. "
                             f"Available: {list(self._drug_profiles.keys())}")
        self._drug_active = True
        self._drug_name = drug_name
        self._drug_effect = 0.0
        self._drug_onset_rate = onset_rate
        self._drug_washing_out = False

    def remove_drug(self, washout_rate: float = 0.03):
        """Remove drug — effect washes out gradually."""
        if not self._drug_active:
            return
        self._drug_washing_out = True
        self._drug_washout_rate = washout_rate

    def _update_drug_effect(self):
        """Update drug effect level and apply to automaton parameters."""
        if not self._drug_active:
            return

        if self._drug_washing_out:
            self._drug_effect = max(0.0, self._drug_effect - self._drug_washout_rate)
            if self._drug_effect <= 0.001:
                self._drug_active = False
                self._drug_name = None
                self._drug_effect = 0.0
                self._drug_washing_out = False
                self.Du = self._base_Du
                self._pacemaker_period = self._base_pacemaker_period
                self._ectopic_period = self._base_ectopic_period
                self._pacemaker_period_steps = self._base_pm_period_steps
                self._ectopic_period_steps = self._base_ec_period_steps
                self._drug_amplitude_mult = 1.0
                return
        else:
            self._drug_effect = min(1.0, self._drug_effect + self._drug_onset_rate)

        profile = self._drug_profiles[self._drug_name]
        e = self._drug_effect

        # Interpolate pacemaker frequency
        freq_mult = 1.0 + e * (profile["freq_mult"] - 1.0)
        self._pacemaker_period = self._base_pacemaker_period / max(0.1, freq_mult)
        self._ectopic_period = self._base_ectopic_period / max(0.1, freq_mult)

        # Update automaton period steps (what _evolve actually uses)
        self._pacemaker_period_steps = max(
            self._APD + self._RRP + 1,
            round(self._base_pm_period_steps / max(0.1, freq_mult)),
        )
        self._ectopic_period_steps = max(
            self._APD + self._RRP + 1,
            round(self._base_ec_period_steps / max(0.1, freq_mult)),
        )

        # Interpolate conduction velocity (nominal — automaton uses
        # nearest-neighbor propagation so Du only affects GT reporting)
        Du_mult = 1.0 + e * (profile["Du_mult"] - 1.0)
        self.Du = self._base_Du * Du_mult

        # Amplitude multiplier for rendering
        self._drug_amplitude_mult = 1.0 + e * (profile["amplitude_mult"] - 1.0)

    # ── Ground truth / analysis ──

    def get_mean_calcium(self, group: str = "all") -> float:
        """Mean calcium level for a group of cells."""
        if group == "normal":
            idx = ~self._is_arrhythmic
        elif group == "arrhythmic":
            idx = self._is_arrhythmic
        else:
            idx = np.ones(self.n_cells, dtype=bool)
        return round(float(self._cell_intensities[idx].mean()), 4)

    def get_active_fraction(self, threshold: float = 0.3) -> float:
        """Fraction of cells currently above calcium threshold (systole)."""
        return round(float((self._cell_intensities > threshold).mean()), 4)

    def get_pacemaker_freq(self) -> float:
        """Current pacemaker firing frequency (Hz)."""
        return round(1.0 / max(0.01, self._pacemaker_period), 3)

    def get_ectopic_freq(self) -> float:
        """Current ectopic focus frequency (Hz)."""
        return round(1.0 / max(0.01, self._ectopic_period), 3)

    def get_order_parameter(self) -> float:
        """Spatial synchrony measure: fraction of tissue in the same state.

        Analogous to the Kuramoto order parameter. Computed from the
        calcium field: 1.0 = all cells in same phase, 0.0 = desynchronised.
        """
        # Use complex-valued order parameter on calcium intensities
        # Map intensity [0,1] → phase [0, 2π]
        phases = self._cell_intensities * 2 * np.pi
        z = np.exp(1j * phases)
        return round(float(abs(z.mean())), 4)

    def get_group_order(self, group: str = "all") -> float:
        """Order parameter for a subset of cells."""
        if group == "normal":
            idx = ~self._is_arrhythmic
        elif group == "arrhythmic":
            idx = self._is_arrhythmic
        else:
            idx = np.ones(self.n_cells, dtype=bool)
        phases = self._cell_intensities[idx] * 2 * np.pi
        z = np.exp(1j * phases)
        return round(float(abs(z.mean())), 4)

    def get_mean_frequency(self, group: str = "all") -> float:
        """Pacemaker frequency for a group (Hz)."""
        if group == "arrhythmic":
            return self.get_ectopic_freq()
        return self.get_pacemaker_freq()

    def get_ground_truth(self) -> dict:
        gt = {
            "n_cells": self.n_cells,
            "order_parameter": self.get_order_parameter(),
            "normal_R": self.get_group_order("normal"),
            "arrhythmic_R": self.get_group_order("arrhythmic"),
            "normal_freq": self.get_pacemaker_freq(),
            "arrhythmic_freq": self.get_ectopic_freq(),
            "pacemaker_freq": self.get_pacemaker_freq(),
            "ectopic_freq": self.get_ectopic_freq(),
            "ectopic_active": self._ectopic_active,
            "n_arrhythmic": int(self._is_arrhythmic.sum()),
            "mean_calcium": self.get_mean_calcium(),
            "active_fraction": self.get_active_fraction(),
            "pacemaker_position_pde": self._pacemaker_main,
            "ectopic_position_pde": self._ectopic_center,
            "time": round(self._time, 2),
            "conduction_Du": round(self.Du, 2),
        }
        if self._drug_active:
            gt["drug"] = {
                "name": self._drug_name,
                "effect_level": round(self._drug_effect, 3),
                "washing_out": self._drug_washing_out,
                "effective_pacemaker_freq": self.get_pacemaker_freq(),
                "effective_Du": round(self.Du, 2),
            }
        return gt
