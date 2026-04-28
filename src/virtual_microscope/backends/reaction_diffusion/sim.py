"""
ReactionDiffusionSim — Gray-Scott reaction-diffusion pattern backend.

Renders traveling waves, spirals, and self-replicating spots from a
Gray-Scott activator-inhibitor system. Can be perturbed with optogenetics
(SLM mask locally changes feed/kill rates).

Usage via SimulationBridge:
    sim = ReactionDiffusionSim(grid_size=512, seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class ReactionDiffusionSim(SimBase):
    """Gray-Scott reaction-diffusion simulation compatible with SimulationBridge.

    The system evolves two chemicals (U and V) on a 2D grid:
      dU/dt = Du * laplacian(U) - U*V^2 + F*(1-U)
      dV/dt = Dv * laplacian(V) + U*V^2 - (F+K)*V

    Different (F, K) parameters produce different patterns:
      - Spirals:  F=0.014, K=0.045
      - Spots:    F=0.035, K=0.065
      - Stripes:  F=0.025, K=0.060
      - Waves:    F=0.018, K=0.050

    Channels (matched to the .cfg ConfigGroup labels):
      - mode 0 ``both-species`` (CYAN+Electra1):  BF transmitted-light view
        of both chemicals (V-rich regions absorb, dark; U-rich, light).
      - mode 1 ``activator-U`` (GREEN+TagGFP2):  fluorescence of activator U.
        Bright where U is high (uncatalyzed background between wave fronts).
      - mode 2 ``inhibitor-V`` (ORANGE+mScarlet3):  fluorescence of inhibitor V.
        Bright on the wave fronts / pattern peaks themselves.

    Optogenetics: SLM mask in snap_frame locally increases feed rate F,
    nucleating new wave fronts in stimulated regions.
    """

    continuous = True
    _default_temperature = 25.0

    # Preset parameter sets (standard Du=0.21, Dv=0.105).
    # Anchored to Pearson 1993 (Science 261) parameter atlas + xmorphia map.
    # NB. classical "spiral cores" in Gray-Scott require both the right
    # F/K and an asymmetric (half-arc) seed — a symmetric disc seed at the
    # spiral parameters drives the system into the U=1, V=0 trivial fixed
    # point. The v3 "spirals" preset uses asymmetric seeding (see
    # _seed_perturbation) at F=0.022/K=0.051 to land in the slow-spiral
    # regime; the trivially-symmetric labyrinth/maze look from v1/v2 is
    # preserved as the "labyrinth" alias for backward compatibility.
    PRESETS = {
        "spirals":  {"F": 0.022, "K": 0.051, "Du": 0.21, "Dv": 0.105},
        "spots":    {"F": 0.018, "K": 0.051, "Du": 0.21, "Dv": 0.105},
        "stripes":  {"F": 0.040, "K": 0.060, "Du": 0.21, "Dv": 0.105},
        "waves":    {"F": 0.018, "K": 0.050, "Du": 0.21, "Dv": 0.105},
        "mitosis":  {"F": 0.034, "K": 0.059, "Du": 0.21, "Dv": 0.105},
        "coral":    {"F": 0.058, "K": 0.063, "Du": 0.21, "Dv": 0.105},
        "labyrinth": {"F": 0.026, "K": 0.051, "Du": 0.21, "Dv": 0.105},
    }

    def __init__(
        self,
        grid_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        preset: str = "waves",
        F: float = None,
        K: float = None,
        Du: float = None,
        Dv: float = None,
        dt: float = 1.0,
        steps_per_snap: int = 200,
        seed: int = 42,
        fixed_dt: float = 0.0,
        noise_amplitude: float = 0.001,
    ):
        super().__init__(
            width=grid_size, height=grid_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=1, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "GREEN"): 1,
                ("mScarlet3(569/582)", "ORANGE"): 2,
            },
        )

        # Override: no 100x objective for this sim
        self._objectif_dict = {"10x": 10, "20x": 20, "40x": 40}
        self._dof_table = {10: 6.0, 20: 4.0, 40: 1.5}
        self._blur_scale_table = {10: 0.3, 20: 0.5, 40: 1.0}

        # Load preset parameters (can be overridden)
        params = self.PRESETS.get(preset, self.PRESETS["waves"]).copy()
        self.F = F if F is not None else params["F"]
        self.K = K if K is not None else params["K"]
        self.Du = Du if Du is not None else params["Du"]
        self.Dv = Dv if Dv is not None else params["Dv"]
        self.dt = dt
        self.steps_per_snap = steps_per_snap
        self.noise_amplitude = noise_amplitude

        self._noise_rng = np.random.default_rng(seed + 7777)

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
                psf_sigma=0.6, noise={"photon_scale": 6.0, "read_std": 2.0},
                vignette=0.08, rng_seed=seed + 200),
            1: OpticalPipeline(
                psf_sigma=1.0, noise={"photon_scale": 3.0, "read_std": 3.0},
                vignette=0.12, chromatic=chromatic_fl, rng_seed=seed + 201),
            2: OpticalPipeline(
                psf_sigma=1.0, noise={"photon_scale": 3.0, "read_std": 3.0},
                vignette=0.12, chromatic=chromatic_fl, rng_seed=seed + 202),
        }

        # Initialize grid
        self.U = np.ones((grid_size, grid_size), dtype=np.float64)
        self.V = np.zeros((grid_size, grid_size), dtype=np.float64)

        # Seed initial perturbation. Spirals preset uses asymmetric
        # half-arc seeds so cores have a defined chirality (a symmetric
        # disc seed in the spiral parameter regime collapses to the
        # trivial U=1/V=0 fixed point — Pearson 1993 §"spiral defects").
        self._seed_perturbation(seed, asymmetric=(preset == "spirals"))

        # Pre-evolve to get interesting patterns. Each preset needs enough
        # PDE time for the seeded perturbations to grow / replicate / spiral
        # until they fully populate the 512×512 grid — otherwise the
        # default-mag snap shows half a sparse field of un-developed seeds
        # next to a flat homogeneous trivial-attractor region.
        # Empirical convergence (V coverage > 30% AND replication-front past
        # the grid edge): coral/mitosis/spots all need ~15-20k steps; the
        # earlier 3-5k values left coral at ~9% coverage and mitosis with
        # an obvious half-empty hemisphere at the periodic boundary.
        pre_steps = {"spirals": 8000, "spots": 12000, "stripes": 8000,
                     "coral": 18000, "mitosis": 15000, "waves": 4000,
                     "labyrinth": 4000}.get(preset, 4000)
        self._evolve(pre_steps)

        # Optogenetic stimulation state
        self._stim_mask = None  # set by SLM
        self._stim_strength = 0.05  # local F increase when stimulated (excite)
        self._inhibit_strength = 0.02  # local K increase when inhibited
        self._slm_mode = 0  # 0 = excite (increase F), 1 = inhibit (increase K)

        # Stage drift attributes inherited from SimBase

    def _seed_perturbation(self, seed: int, asymmetric: bool = False):
        """Add initial seed regions to break symmetry.

        When ``asymmetric=True``, each seed is a half-disc (hemispherical
        perturbation) — this gives the resulting wave an initial broken
        symmetry that nucleates a spiral core, instead of the symmetric
        outward target wave produced by full discs. (Murray 2003,
        Mathematical Biology II, §13.6 "Spiral wave initiation".)

        v4: bumped seed count from 4-10 to 8-16. The 4-10 range was
        engineered for spiral nucleation (each seed needs space to wind
        cores) but on slow-replicating presets (coral, mitosis, spots) the
        sparse seeds left big homogeneous hemispheres trivial-attractor-
        locked even after ~5k pre-evolve. Denser seeding fills the grid
        faster without affecting spiral chirality (each asymmetric seed
        still nucleates one spiral; agents just see more cores).
        """
        rng = np.random.default_rng(seed)
        n_seeds = rng.integers(8, 16)
        for _ in range(n_seeds):
            cx = rng.integers(60, self.width - 60)
            cy = rng.integers(60, self.height - 60)
            r = rng.integers(12, 30)
            Y, X = np.ogrid[:self.height, :self.width]
            disc = (X - cx) ** 2 + (Y - cy) ** 2 < r ** 2
            if asymmetric:
                # Random orientation half-plane mask combined with disc.
                theta = rng.uniform(0, 2 * np.pi)
                nx, ny = float(np.cos(theta)), float(np.sin(theta))
                half = ((X - cx) * nx + (Y - cy) * ny) > 0
                mask = disc & half
            else:
                mask = disc
            self.U[mask] = 0.50 + rng.uniform(-0.02, 0.02, mask.sum())
            self.V[mask] = 0.25 + rng.uniform(-0.02, 0.02, mask.sum())

    def _laplacian(self, Z: np.ndarray) -> np.ndarray:
        """Compute discrete Laplacian with periodic boundary conditions."""
        return (
            np.roll(Z, 1, axis=0) + np.roll(Z, -1, axis=0) +
            np.roll(Z, 1, axis=1) + np.roll(Z, -1, axis=1) -
            4 * Z
        )

    def _evolve(self, n_steps: int):
        """Evolve the Gray-Scott system for n_steps with stochastic noise."""
        U, V = self.U, self.V
        F, K = self.F, self.K
        Du, Dv = self.Du, self.Dv
        dt = self.dt
        noise_amp = self.noise_amplitude

        for _ in range(n_steps):
            uvv = U * V * V
            lu = self._laplacian(U)
            lv = self._laplacian(V)

            U += dt * (Du * lu - uvv + F * (1.0 - U))
            V += dt * (Dv * lv + uvv - (F + K) * V)

            # Stochastic noise (thermal fluctuations)
            if noise_amp > 0:
                V += noise_amp * self._noise_rng.normal(0, 1, V.shape) * dt

            # Clamp to valid range
            np.clip(U, 0, 1, out=U)
            np.clip(V, 0, 1, out=V)

        self.U = U
        self.V = V

    def _temp_rate_factor(self) -> float:
        """Temperature-dependent rate factor for Gray-Scott reaction-diffusion.

        Arrhenius-like scaling. Reaction and diffusion rates both increase
        with temperature. Reference at 25°C. Q10 ~ 2.0.
        """
        temp = self._get_temperature()
        if temp < 5:
            return 0.1
        return 2.0 ** ((temp - 25) / 10.0)

    def step(self, dt: float = 1.0):
        """Advance simulation, scaling PDE steps proportional to dt."""
        temp_factor = self._temp_rate_factor()
        n_steps = max(1, round(dt * self.steps_per_snap * temp_factor))

        if self._stim_mask is not None:
            stim = self._stim_mask.astype(np.float64)
            if self._slm_mode == 0:
                # EXCITE: increase F locally → nucleate new patterns
                F_map = self.F + stim * self._stim_strength
                K_val = self.K
            else:
                # INHIBIT: increase K locally → suppress patterns
                F_map = self.F
                K_val = self.K + stim * self._inhibit_strength
            self._evolve_with_stim(n_steps, F_map, K_val)
        else:
            self._evolve(n_steps)

        self._time += n_steps * self.dt

    def step_autonomous(self, dt: float = 1.0):
        """Advance simulation WITH SLM optogenetic effects.

        For reaction-diffusion, optogenetic illumination is continuous
        (independent of imaging), so the background thread must apply
        the SLM mask at every step — unlike photobleaching which is
        observation-coupled.
        """
        # Read SLM-Mode from state_devices (updated by core.setState)
        if "SLM-Mode" in self.state_devices:
            mode_dev = self.state_devices["SLM-Mode"]
            label = mode_dev.get("label", mode_dev.get("Label", "excite"))
            self._slm_mode = 1 if label == "inhibit" else 0

        temp_factor = self._temp_rate_factor()
        n_steps = max(1, round(dt * self.steps_per_snap * temp_factor))

        if self._stim_mask is not None:
            stim = self._stim_mask.astype(np.float64)
            if self._slm_mode == 0:
                F_map = self.F + stim * self._stim_strength
                K_val = self.K
            else:
                F_map = self.F
                K_val = self.K + stim * self._inhibit_strength
            self._evolve_with_stim(n_steps, F_map, K_val)
        else:
            self._evolve(n_steps)

        self._time += n_steps * self.dt

    def _evolve_with_stim(self, n_steps: int, F_map, K_map):
        """Evolve with spatially varying F and/or K (optogenetic stimulation).

        F_map and K_map can be scalar or 2D array — numpy broadcasts correctly.
        Noise is still active during stimulated evolution.
        """
        U, V = self.U, self.V
        Du, Dv = self.Du, self.Dv
        dt = self.dt
        noise_amp = self.noise_amplitude

        for _ in range(n_steps):
            uvv = U * V * V
            lu = self._laplacian(U)
            lv = self._laplacian(V)

            U += dt * (Du * lu - uvv + F_map * (1.0 - U))
            V += dt * (Dv * lv + uvv - (F_map + K_map) * V)

            if noise_amp > 0:
                V += noise_amp * self._noise_rng.normal(0, 1, V.shape) * dt

            np.clip(U, 0, 1, out=U)
            np.clip(V, 0, 1, out=V)

        self.U = U
        self.V = V

    # ── Rendering ──

    def _render_bf_full(self) -> np.ndarray:
        """Brightfield: transmitted-light view of thin-film chemical reaction.

        Real BZ/CIMA reactions viewed under transmitted light (e.g. Wikipedia
        "Belousov-Zhabotinsky reaction in dish", Mario Markus's photographs)
        show smooth, fluid wave fronts with continuous gradients — not the
        woodcut-with-Sobel-edges look the previous v1 render produced. The
        DIC relief and Laplacian halo were each saturating their clip bands,
        creating black outlines around every blob (visible in v2-before:
        spirals row had "lily pad" edge artifacts).

        v2: heavier upstream chemical-diffusion blur (sigma 1.2 → 2.0) so
        binary-looking V boundaries become smooth gradients before the
        sigmoid; DIC and Laplacian coefficients dropped ~3× and clipped
        tighter so they add subtle relief instead of dominating.
        """
        # Smooth the concentration fields more aggressively (chemical
        # diffusion blur) to avoid sharp binary-looking boundaries that the
        # downstream sigmoid would amplify into hard edges.
        v_smooth = cv2.GaussianBlur(self.V.astype(np.float32), (0, 0), 2.0)

        # Percentile stretch: map the current V distribution to the full
        # transmitted-light contrast range. Without this, the sigmoid is
        # calibrated for one V regime and low-amplitude presets render as
        # near-uniform grey. p2/p98 keeps a few outlier hot spots saturated
        # rather than dragging the whole curve into a narrow band.
        v_lo = float(np.percentile(v_smooth, 2.0))
        v_hi = float(np.percentile(v_smooth, 98.0))
        if v_hi - v_lo < 1e-3:
            v_norm = np.zeros_like(v_smooth)
        else:
            v_norm = np.clip((v_smooth - v_lo) / (v_hi - v_lo), 0.0, 1.0)

        # Gentler sigmoid (slope 5 vs old 7) preserves smooth gradient ramps
        # in the transition regions instead of snapping to binary.
        v_sig = 1.0 / (1.0 + np.exp(-5.0 * (v_norm - 0.45)))

        # Transmitted light: V-rich regions absorb more (darker).
        # Background ~205, pattern troughs ~55 (~60% modulation, unchanged).
        base = 205.0 - v_sig * 150.0

        # Low-frequency background variation (film thickness, illumination)
        bg_rng = np.random.default_rng(self.rng.integers(0, 2**31) + 8888)
        bg_noise = bg_rng.normal(0, 1, (self.height // 8, self.width // 8)).astype(np.float32)
        bg_noise = cv2.resize(bg_noise, (self.width, self.height),
                              interpolation=cv2.INTER_LINEAR)
        bg_noise = cv2.GaussianBlur(bg_noise, (0, 0), 8.0)
        base += bg_noise * 5.0  # ~2-3% amplitude variation

        # Subtle DIC-like shading. v1 had coefficient 0.7*90=63 clipped ±22 —
        # at typical Sobel magnitudes this saturated the clip band on every
        # wave-front edge, creating the etched-woodcut look. Drop ~3× and
        # tighten the clip so it stays a hint of relief, not a hard rim.
        grad_x = cv2.Sobel(v_norm, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(v_norm, cv2.CV_32F, 0, 1, ksize=3)
        dic_relief = (grad_x + grad_y) * 22.0
        base += np.clip(dic_relief, -8, 8)

        # Faint refractive halo. v1 had coeff 35 clipped ±12 — also
        # dominant. Drop to coeff 12 clipped ±5 so wave fronts have a
        # whisper of edge enhancement, not a Laplacian sharpening filter.
        laplacian_v = cv2.Laplacian(v_norm, cv2.CV_32F, ksize=3)
        base += np.clip(laplacian_v * 12.0, -5, 5)

        combined = np.clip(base, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
        return img

    def _render_nuc_full(self) -> np.ndarray:
        """``activator-U`` (TagGFP2) channel: activator concentration U.

        Bright where U is high (the un-reacted "background" matrix between
        wave fronts), dark on the wave fronts themselves where U is consumed.

        Auto-stretches to the per-snap U dynamic range so all presets
        (whose U attractors sit at very different baselines: ~0.97 for coral
        vs. ~0.49 for spirals) render with comparable contrast.

        Uses a raised baseline (~25) representing cytoplasmic
        autofluorescence + bleed-through, so dim regions render as dark grey
        rather than pure black — matches typical GCaMP / GFP-fused-channel
        microscopy where even unactivated cells have a measurable floor.
        """
        u_smooth = cv2.GaussianBlur(self.U.astype(np.float32), (0, 0), 0.8)

        # Percentile-stretch U to its current dynamic range.
        u_lo = float(np.percentile(u_smooth, 2.0))
        u_hi = float(np.percentile(u_smooth, 98.0))
        if u_hi - u_lo < 1e-3:
            u_norm_field = np.zeros_like(u_smooth)
        else:
            u_norm_field = np.clip(
                (u_smooth - u_lo) / (u_hi - u_lo), 0.0, 1.0
            )
        # Sigmoid centered at 0.35 (was 0.45) — most U fields are
        # left-skewed (low-V regions dominate), so a midpoint of 0.45 puts
        # the median pixel well into the dim tail. Centering at 0.35 lifts
        # mid-range dim regions to ~80 grey instead of ~30, so background
        # textures (concentration gradients, OOF haze) are visible rather
        # than crushed to black.
        u_norm = 1.0 / (1.0 + np.exp(-7.0 * (u_norm_field - 0.35)))

        # Scale to fluorescence range: raised baseline 50 (autofluorescence
        # + bleed-through floor), peaks at ~245. After exposure scaling
        # (~0.5× at default 50ms) the visible floor is ~25 grey which
        # matches typical wide-field fluorescence backgrounds.
        u_img = (u_norm * 195 + 50).clip(0, 255)

        # OOF haze: additive (not blended) so it adds illumination floor
        # rather than pulling bright signal down. Real wide-field fluorescence
        # has a low-frequency haze contribution from out-of-focus planes that
        # raises the local background, doesn't multiply it. v3: reduced from
        # 0.12 → 0.06 because the higher coefficient was washing out the U
        # vs V anti-correlation that defines the chemistry — pixel-Pearson
        # corr(U_render, V_render) was -0.12 (essentially uncorrelated) vs
        # the underlying chem-field corr of -0.93. Halving the haze restores
        # the visible inverse relationship.
        haze = cv2.GaussianBlur(u_img, (0, 0), 14.0)
        u_img = u_img + haze * 0.06

        u_img = u_img.clip(0, 255).astype(np.uint8)
        img = cv2.cvtColor(u_img, cv2.COLOR_GRAY2BGR)
        return img

    def _render_mem_full(self) -> np.ndarray:
        """``inhibitor-V`` (mScarlet3) channel: inhibitor concentration V.

        Bright on wave fronts / pattern peaks (where V is high), dark
        background. Same percentile-based stretch as the U channel so all
        presets render with comparable visible contrast.

        Raised baseline ~20 (slightly lower than U because mScarlet3 has
        less cellular autofluorescence at 569 nm than TagGFP2 at 483 nm).
        """
        v_smooth = cv2.GaussianBlur(self.V.astype(np.float32), (0, 0), 0.8)

        v_lo = float(np.percentile(v_smooth, 2.0))
        v_hi = float(np.percentile(v_smooth, 98.0))
        if v_hi - v_lo < 1e-3:
            v_norm_field = np.zeros_like(v_smooth)
        else:
            v_norm_field = np.clip(
                (v_smooth - v_lo) / (v_hi - v_lo), 0.0, 1.0
            )
        # Sigmoid midpoint 0.40 — V fields are usually right-skewed (only
        # active fronts have high V) so a slightly lower midpoint than U.
        v_norm = 1.0 / (1.0 + np.exp(-7.0 * (v_norm_field - 0.40)))

        # Raised baseline 40, peaks at ~235. ~80% modulation depth.
        v_img = (v_norm * 195 + 40).clip(0, 255)

        # Additive OOF haze. v3: dropped 0.10 → 0.05 (same reason as U
        # channel — preserve the chemistry's strong anti-correlation in
        # the rendered pixels instead of blurring it out into a haze pedestal).
        haze = cv2.GaussianBlur(v_img, (0, 0), 12.0)
        v_img = v_img + haze * 0.05

        v_img = v_img.clip(0, 255).astype(np.uint8)
        img = cv2.cvtColor(v_img, cv2.COLOR_GRAY2BGR)
        return img

    def _apply_noise(self, img: np.ndarray) -> np.ndarray:
        """[Unused — OpticalPipeline owns noise. Kept for back-compat.]"""
        f = img.astype(np.float32)
        if f.max() > 0:
            photon_scale = 80.0
            photons = f / 255.0 * photon_scale
            noisy = self._noise_rng.poisson(np.clip(photons, 0, None))
            f = noisy.astype(np.float32) / photon_scale * 255.0
        f += self._noise_rng.normal(0, 2, f.shape).astype(np.float32)
        return np.clip(f, 0, 255).astype(np.uint8)

    def _apply_exposure(self, viewport: np.ndarray, exposure: float,
                        intensity: float) -> np.ndarray:
        """Override base: the base fluorescence scale (×0.5 at exposure=50)
        was halving the renderer's already-baseline-balanced output, so the
        per-snap-stretched 0–255 fluorescence renderers were clipping at 127
        — the entire bright half of the dynamic range was unused, leaving
        wave fronts at half-intensity grey instead of the saturated peaks
        characteristic of high-SNR fluorescence wide-field of a thin film
        of BZ-style chemistry (the activator-front contrast in real ferroin
        catalysed BZ images shows ≥10:1 modulation; capping at 127 drops
        that to ~5:1).

        v3: BF keeps the base 2× scale; fluorescence channels use a 1.0×
        scale so the renderer's 50–245 working range lands as 50–245 grey
        instead of 25–127 grey. The renderers already include the
        autofluorescence baseline + OOF haze — exposure should not double-
        attenuate them.
        """
        if self.mode == 0:
            scale = min(intensity * 0.02 * exposure, 2.0)
        else:
            # 1.0× nominal at exposure=50; still scales with exposure for
            # under/over-exposed snaps and saturates the 8-bit range at ~100ms.
            scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    # ── Template-method hooks ──

    def _render_for_mode(self, mode):
        if mode == 0:
            return self._render_bf_full()
        elif mode == 1:
            return self._render_nuc_full()
        elif mode == 2:
            return self._render_mem_full()
        elif mode in self._extra_channels:
            return self._extra_channels[mode]["image"]
        return self._render_bf_full()

    def snap_frame(self, mask=None, exposure=50.0, intensity=1.0,
                   **kwargs) -> np.ndarray:
        """Clear SLM stimulation each frame, then delegate to SimBase pipeline.

        The stim mask is ephemeral: active only for the snap in which it is
        supplied. Without this reset, a previously sent mask would persist
        across subsequent snaps that do not provide one.
        """
        if mask is None:
            self._stim_mask = None
        return super().snap_frame(mask=mask, exposure=exposure,
                                  intensity=intensity, **kwargs)

    def _handle_mask(self, mask):
        """Apply SLM optogenetic mask: downsample to grid and store for step().

        Reads SLM-Mode device to determine excite vs inhibit, then resizes the
        viewport-space mask to grid resolution for use in the PDE solver.
        """
        # Read SLM-Mode device if present (0=excite, 1=inhibit)
        if "SLM-Mode" in self.state_devices:
            mode_dev = self.state_devices["SLM-Mode"]
            label = mode_dev.get("label", mode_dev.get("Label", "excite"))
            self._slm_mode = 1 if label == "inhibit" else 0

        # Resize mask to grid size if needed
        if mask.shape != (self.height, self.width):
            mask_resized = cv2.resize(
                mask.astype(np.uint8), (self.width, self.height),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        else:
            mask_resized = mask.astype(bool)
        self._stim_mask = mask_resized

    def _get_pad_bg(self) -> int:
        """Background for out-of-bounds padding: 120 for BF, 0 for fluoro."""
        return 120 if self.mode == 0 else 0

    def reset(self, seed: int = None):
        """Reset to initial conditions."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.U = np.ones((self.height, self.width), dtype=np.float64)
        self.V = np.zeros((self.height, self.width), dtype=np.float64)
        # Match constructor seeding policy: asymmetric for spiral-regime
        # parameters (F < 0.024 with K ≤ 0.052) so the post-reset state
        # nucleates spirals rather than collapsing to U=1 trivial.
        is_spiral = self.F < 0.024 and self.K <= 0.052
        self._seed_perturbation(seed or 42, asymmetric=is_spiral)
        # Match constructor pre-evolve. Coral / mitosis / spots are the slow
        # replicating regimes that need extra time to populate the grid.
        # Detect by F/K parameters since reset() doesn't know the preset name.
        if self.F > 0.05 and self.K > 0.06:  # coral-like
            n_pre = 18000
        elif self.F > 0.03 and self.K > 0.058:  # mitosis-like
            n_pre = 15000
        elif self.F < 0.025 and self.K < 0.055:  # spots-like
            n_pre = 12000
        else:
            n_pre = 4000
        self._evolve(n_pre)
        self._snap_count = 0
        self._time = 0.0

    # ── Ground truth for grading ──

    def get_wave_speed(self, n_steps: int = 500) -> float:
        """Estimate wave propagation speed by tracking front movement."""
        # Save state
        U_save = self.U.copy()
        V_save = self.V.copy()

        # Find current wave fronts (V > threshold)
        thresh = 0.15
        front_before = (self.V > thresh).astype(np.float64)
        centroid_before = np.array(np.where(front_before > 0)).mean(axis=1)

        # Evolve
        self._evolve(n_steps)
        front_after = (self.V > thresh).astype(np.float64)
        centroid_after = np.array(np.where(front_after > 0)).mean(axis=1)

        # Restore
        self.U = U_save
        self.V = V_save

        dist = np.linalg.norm(centroid_after - centroid_before)
        return dist / n_steps

    def get_pattern_stats(self) -> dict:
        """Return statistics about the current pattern."""
        v = self.V
        thresh = 0.10
        active = v > thresh
        n_active = int(active.sum())
        total = self.width * self.height
        coverage = round(n_active / total, 3)

        # Mean and max concentrations
        mean_v = round(float(v.mean()), 4)
        max_v = round(float(v.max()), 4)
        mean_u = round(float(self.U.mean()), 4)

        return {
            "coverage_v": coverage,
            "mean_v": mean_v,
            "max_v": max_v,
            "mean_u": mean_u,
            "n_active_pixels": n_active,
            "grid_size": self.width,
            "F": self.F,
            "K": self.K,
            "time": self._time,
        }

    def get_ground_truth(self) -> dict:
        """Return full ground truth for grading."""
        stats = self.get_pattern_stats()
        stats["slm_mode"] = "inhibit" if self._slm_mode == 1 else "excite"
        return stats
