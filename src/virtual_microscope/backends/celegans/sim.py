"""
CelegansSim — C. elegans crawling organism backend.

A deformable worm body with sinusoidal locomotion that moves through the
world. Forces stage tracking: the worm leaves the FOV if the agent doesn't
follow it.

Usage via SimulationBridge:
    sim = CelegansSim(world_size=2048, seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class CelegansSim(SimBase):
    """C. elegans (nematode) simulation compatible with SimulationBridge.

    Renders a single worm on a large world (default 2048x2048).
    The worm crawls using sinusoidal body waves and moves through the world.
    The agent must track it by moving the stage.

    Channels:
      - mode 0: Brightfield — worm body visible as dark/transparent shape
      - mode 1: GFP-pharynx — bright spot in head region (nucleus channel)
      - mode 2: mCherry-body — dim body wall fluorescence (membrane channel)
    """

    continuous = True
    _default_temperature = 20.0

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
        world_size: int = 2048,
        viewport_width: int = 512,
        viewport_height: int = 512,
        worm_length: float = 250.0,
        worm_width: float = 18.0,
        n_segments: int = 50,
        speed: float = 40.0,
        wave_frequency: float = 0.6,
        wave_amplitude: float = 35.0,
        # v5: wavelength tuned to ~0.55 of body length so 1.7-1.8 full
        # waves fit along the worm (Stephens et al. 2008 PLoS Comp Biol;
        # Karbowski et al. 2008 PLoS ONE). Previous 200 px on a 250 px
        # body gave only 1.25 wavelengths — adult crawling shows nearly
        # 2 full bends.
        wavelength: float = 140.0,
        seed: int = 42,
        fixed_dt: float = 0.0,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=1, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "GREEN"): 1,      # GFP-pharynx
                ("mScarlet3(569/582)", "ORANGE"): 2,   # mCherry-body
            },
        )

        self._noise_rng = np.random.default_rng(seed + 9999)
        self._seed = seed
        # Per-cell RNG for seam cells & per-anatomical heterogeneity.
        # Precompute so frames are temporally stable.
        self._seam_rng = np.random.default_rng(seed=int(seed) + 7777)

        # Worm body parameters
        self.worm_length = worm_length
        self.worm_width = worm_width
        self.n_segments = n_segments
        self.speed = speed
        self.wave_frequency = wave_frequency
        self.wave_amplitude = wave_amplitude
        self.wavelength = wavelength

        # Optical pipelines per channel
        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.8, noise={"photon_scale": 8.0, "read_std": 2.5},
                vignette=0.10, rng_seed=seed + 100),
            1: OpticalPipeline(
                psf_sigma=1.2, noise={"photon_scale": 4.0, "read_std": 3.0},
                vignette=0.12, rng_seed=seed + 101),
            2: OpticalPipeline(
                psf_sigma=1.2, noise={"photon_scale": 4.0, "read_std": 3.0},
                vignette=0.12, rng_seed=seed + 102),
        }

        # Worm state: position and heading
        self._head_pos = np.array([
            world_size / 2.0,
            world_size / 2.0,
        ], dtype=np.float64)
        self._heading = self.rng.uniform(0, 2 * np.pi)
        self._phase = 0.0

        # Turn dynamics — worm occasionally changes direction
        self._turn_rate = 0.0  # current angular velocity (rad/s)
        self._turn_timer = 0.0
        self._next_turn_time = self.rng.uniform(3.0, 8.0)
        self._next_turn_rate = 0.0

        # v6: reversal / pirouette events (Pierce-Shimomura et al. 1999;
        # Gray, Hill, Bargmann 2005). Real N2 worms reverse for 1-3s
        # at intervals of ~20-60s during basal foraging, then often
        # turn (the "pirouette") before resuming forward locomotion.
        # We model this as a Poisson process: schedule next reversal,
        # flip heading by π for `_reversal_remaining` seconds, then
        # add a random small turn at re-emergence.
        self._reversing = False
        self._reversal_remaining = 0.0
        self._next_reversal_time = self.rng.uniform(20.0, 60.0)

        # Precompute width profile (tapered at ends)
        self._width_profile = self._compute_width_profile()

        # Precompute seam-cell layout: segment index, lateral nudge, radius,
        # brightness — all stable across frames so cells don't shimmer.
        seam_indices = []
        seam_sizes = []
        seam_intensities = []
        seam_jitter = []
        i = 4
        n_seg = self.n_segments
        while i < n_seg - 3:
            seam_indices.append(i)
            seam_sizes.append(int(self._seam_rng.integers(2, 5)))
            seam_intensities.append(int(self._seam_rng.uniform(150, 220)))
            seam_jitter.append(float(self._seam_rng.uniform(-1.0, 1.0)))
            i += int(self._seam_rng.integers(5, 9))
        self._seam_indices = np.asarray(seam_indices, dtype=np.int32)
        self._seam_sizes = np.asarray(seam_sizes, dtype=np.int32)
        self._seam_intensities = np.asarray(seam_intensities, dtype=np.int32)
        self._seam_jitter = np.asarray(seam_jitter, dtype=np.float32)

        # Precompute per-muscle-cell brightness for mCherry-body. Real
        # myo-3::mCherry shows clear cell-to-cell intensity variation —
        # each of the ~24 mononucleate cells per quadrant has its own
        # expression level. v2 used a single flat 115-grey fill which
        # reads as a smooth painted band, not biological tissue.
        # Use a fresh RNG seeded per side so dorsal/ventral diverge.
        self._n_muscle_cells = 24
        cell_rng_d = np.random.default_rng(seed=int(seed) + 5555)
        cell_rng_v = np.random.default_rng(seed=int(seed) + 5556)
        # Lognormal-ish around 115, σ ≈ 25 → range ~[80, 175], occasional
        # bright cell at ~210. Clamped to [60, 220] for safety.
        self._muscle_brightness_dorsal = np.clip(
            cell_rng_d.normal(118, 28, self._n_muscle_cells), 60, 220
        ).astype(np.float32)
        self._muscle_brightness_ventral = np.clip(
            cell_rng_v.normal(118, 28, self._n_muscle_cells), 60, 220
        ).astype(np.float32)
        # Per-cell nucleus offset (small jitter)
        self._muscle_nuc_jitter_d = cell_rng_d.uniform(-0.3, 0.3, self._n_muscle_cells)
        self._muscle_nuc_jitter_v = cell_rng_v.uniform(-0.3, 0.3, self._n_muscle_cells)

        # Compute initial body
        self._body_points = self._compute_body()

        # Background texture (agar surface)
        self._bg_texture = self._generate_background()

        # Drug response state
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0  # 0=none, 1=full effect
        self._drug_washing_out = False
        # Store original locomotion parameters for recovery
        self._base_speed = self.speed
        self._base_wave_amplitude = self.wave_amplitude
        self._base_wave_frequency = self.wave_frequency

        # Drug profiles: each defines how locomotion parameters change
        self._drug_profiles = {
            "levamisole": {
                "speed_mult": 0.0,       # complete paralysis
                "amplitude_mult": 0.15,  # hypercontraction → rigid posture
                "frequency_mult": 0.0,   # wave stops
                "onset_rate": 0.20,      # fast onset (cholinergic agonist)
                "washout_rate": 0.08,
            },
            "aldicarb": {
                "speed_mult": 0.05,      # near-complete paralysis
                "amplitude_mult": 0.10,  # very reduced movement
                "frequency_mult": 0.05,
                "onset_rate": 0.05,      # slow onset (AChE inhibitor)
                "washout_rate": 0.03,
            },
            "ivermectin": {
                "speed_mult": 0.0,       # flaccid paralysis
                "amplitude_mult": 0.0,   # no body bends
                "frequency_mult": 0.0,
                "onset_rate": 0.10,      # moderate onset
                "washout_rate": 0.02,    # very slow washout (irreversible-ish)
            },
        }

        # Optical pipeline (optional)
        self.pipeline = None
        self.live_pipeline = False

    def _compute_width_profile(self) -> np.ndarray:
        """Worm width along body: tapered at head and tail.

        Real C. elegans tapers smoothly to a *point* at both ends — the
        nose and tail tip are not blunt cylinders.  Earlier versions
        kept a 30 % residual width at index 0 and n-1, which the
        polygon outline turned into a perpendicular flat edge that
        looked like a kink/hook on the worm's silhouette.  We now
        taper all the way to ~0 at the very tips so the polygon
        converges cleanly.
        """
        profile = np.ones(self.n_segments)
        head_len = int(self.n_segments * 0.15)
        tail_len = int(self.n_segments * 0.20)
        # Head: rise from 0 → 1.  sin(0)=0 puts the nose at a point.
        for i in range(head_len):
            profile[i] = np.sin(np.pi / 2 * i / max(1, head_len - 1))
        # Tail: cos(0)=1 at the start of the taper region, cos(π/2)=0
        # at the very tip.
        for i in range(tail_len):
            idx = self.n_segments - tail_len + i
            profile[idx] = np.cos(np.pi / 2 * i / max(1, tail_len - 1))
        return profile * self.worm_width

    def _compute_body(self) -> np.ndarray:
        """Compute worm body centerline as array of (x, y) points.

        The worm is defined by its head position and heading.
        A sinusoidal wave propagates from head to tail.
        """
        points = np.zeros((self.n_segments, 2))
        seg_length = self.worm_length / self.n_segments

        # Head is at index 0
        points[0] = self._head_pos

        # Build body backwards from head
        for i in range(1, self.n_segments):
            # Distance along body from head
            s = i * seg_length
            # Sinusoidal lateral displacement
            wave = self.wave_amplitude * np.sin(
                2 * np.pi * s / self.wavelength - self._phase
            )
            # Local heading adjusted by wave
            local_heading = self._heading + np.pi  # body extends behind head
            # Perpendicular direction for wave displacement
            perp = local_heading + np.pi / 2

            points[i, 0] = (points[0, 0]
                            + s * np.cos(local_heading)
                            + wave * np.cos(perp))
            points[i, 1] = (points[0, 1]
                            + s * np.sin(local_heading)
                            + wave * np.sin(perp))

        return points

    def _temp_speed_factor(self) -> float:
        """Temperature-dependent locomotion speed factor.

        C. elegans is ectothermic, optimal at ~20°C.
        Q10 ~ 1.5 for locomotion below optimum.
        Cold arrest below 8°C, heat stress above 25°C, near-lethal above 37°C.
        """
        temp = self._get_temperature()
        if temp < 8:
            return 0.05  # cold arrest
        if temp <= 20:
            return 1.5 ** ((temp - 20) / 10.0)  # Q10 = 1.5
        if temp <= 25:
            # Slight decline above optimum
            return 1.0 - 0.03 * (temp - 20)  # 25°C → 0.85
        # Progressive heat stress
        # 30°C → 0.45, 37°C → 0.12, 42°C → 0.05
        return max(0.05, 0.85 * (0.5 ** ((temp - 25) / 5.0)))

    def step(self, dt: float = 1.0):
        """Advance the worm by one time step."""
        if self.fixed_dt > 0:
            dt = self.fixed_dt

        # Temperature scaling for locomotion
        temp_factor = self._temp_speed_factor()

        # Z-drift accumulation
        self._accumulate_z_drift(dt)

        self._time += dt

        # v5: turn dynamics — softer + slower. The previous ±0.8 rad/s
        # range gave a tightly looping random-walk trajectory (sinuosity
        # ~5 over 40 steps) that doesn't look like real foraging crawl
        # (Pierce-Shimomura et al. 1999 J Neurosci; sinuosity for
        # exploring N2 worms ≈ 1.3-1.8 over the same timescale). Real
        # locomotion is bias-direction stable for many seconds, with
        # occasional Ω-turn / pirouette events. We model the gradual
        # bias-drift only here; sharp reorientations could be added as
        # a separate Poisson event in a future pass.
        self._turn_timer += dt
        if self._turn_timer >= self._next_turn_time:
            self._turn_rate = self.rng.uniform(-0.18, 0.18)
            self._next_turn_time = self.rng.uniform(6.0, 14.0)
            self._turn_timer = 0.0

        # Smooth turn decay
        self._heading += self._turn_rate * dt
        self._turn_rate *= 0.96  # decay slightly faster than v4

        # v6: reversal / pirouette state machine. See _reversal_remaining
        # init for citation; without this, prior versions had no sharp
        # direction changes — only smooth bias-drift. Locomotion-pattern
        # analysis (forward bouts vs reversals vs pirouettes) was
        # impossible to test on synthetic data.
        if self._reversing:
            self._reversal_remaining -= dt
            if self._reversal_remaining <= 0:
                # End of reversal — flip back forward + small pirouette turn
                self._heading += np.pi + self.rng.uniform(-1.5, 1.5)
                self._reversing = False
                self._next_reversal_time = self._time + self.rng.uniform(20.0, 60.0)
        elif self._time >= self._next_reversal_time:
            # Begin reversal: flip heading, hold for 1-3 s
            self._heading += np.pi
            self._reversing = True
            self._reversal_remaining = self.rng.uniform(1.0, 3.0)

        # Advance phase (wave propagation) — temperature scales wave speed
        self._phase += 2 * np.pi * self.wave_frequency * dt * temp_factor

        # v5: head undergoes a lateral sweep matching the body wave.
        # Previously the head moved only along _heading, so the head
        # trajectory was a smooth (sometimes looping) path with no
        # wave imprint — but real C. elegans tracks on agar are visible
        # sinusoidal grooves of width ≈ body diameter (Croll 1976;
        # Berri et al. 2009 HFSP J). We track a *bias position* that
        # drifts forward in the heading direction, and offset the head
        # by a smooth lateral sway about that bias. This guarantees the
        # head sweeps as a continuous sinusoid (not a sawtooth from
        # velocity-derivative integration).
        effective_speed = self.speed * temp_factor
        if not hasattr(self, "_bias_pos"):
            self._bias_pos = self._head_pos.copy()
        fwd_x = np.cos(self._heading)
        fwd_y = np.sin(self._heading)
        perp_x = -np.sin(self._heading)
        perp_y = np.cos(self._heading)
        self._bias_pos[0] += effective_speed * fwd_x * dt
        self._bias_pos[1] += effective_speed * fwd_y * dt
        # Head lateral sway ≈ 0.18 × wave_amplitude — keeps the agar
        # track wave-width similar to body width (real worm tracks are
        # ~1–1.5 body widths peak-to-peak).
        sway = 0.18 * self.wave_amplitude * np.sin(-self._phase)
        self._head_pos[0] = self._bias_pos[0] + perp_x * sway
        self._head_pos[1] = self._bias_pos[1] + perp_y * sway

        # v6: replaced abrupt reflection with U-turn nudge inside a
        # wide margin. Real worms don't "bounce" off the FOV — but we
        # also can't let the head wander outside the world buffer
        # without breaking rendering. The compromise: when the head
        # gets within ~40 px of the world edge, gently bend the
        # heading inward over several steps (no instantaneous π flip).
        # This produces a smooth U-curve that looks like the worm
        # exploring near a barrier rather than the prior phantom-bounce.
        soft = 40
        cx, cy = self.width * 0.5, self.height * 0.5
        # Distance to nearest world edge along x and y.
        dx_edge = min(self._head_pos[0], self.width - self._head_pos[0])
        dy_edge = min(self._head_pos[1], self.height - self._head_pos[1])
        if dx_edge < soft or dy_edge < soft:
            # Inward bias: small heading nudge toward world centre,
            # weighted by how close to the edge we are.
            to_centre = np.arctan2(cy - self._head_pos[1],
                                   cx - self._head_pos[0])
            ang_diff = (to_centre - self._heading + np.pi) % (2 * np.pi) - np.pi
            urgency = 1.0 - min(dx_edge, dy_edge) / soft  # 0..1
            self._heading += ang_diff * 0.15 * urgency
        # Hard clamp inside world (no head outside the buffer).
        self._head_pos[0] = float(np.clip(self._head_pos[0], 5, self.width - 5))
        self._head_pos[1] = float(np.clip(self._head_pos[1], 5, self.height - 5))
        self._bias_pos[0] = float(np.clip(self._bias_pos[0], 5, self.width - 5))
        self._bias_pos[1] = float(np.clip(self._bias_pos[1], 5, self.height - 5))

        # Update drug effects on locomotion
        self._update_drug_effect()

        # Recompute body
        self._body_points = self._compute_body()

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — same as step (no SLM effects)."""
        self.step(dt)

    def apply_drug(self, name):
        """Apply a drug that modulates locomotion.

        Available drugs:
          - 'levamisole': cholinergic agonist → hypercontraction then paralysis (fast)
          - 'aldicarb': AChE inhibitor → progressive paralysis (slow)
          - 'ivermectin': glutamate-gated Cl channel → flaccid paralysis (irreversible)
        """
        name = name.lower()
        if name not in self._drug_profiles:
            raise ValueError(f"Unknown drug: {name}. Available: {list(self._drug_profiles)}")
        self._drug_active = True
        self._drug_name = name
        self._drug_effect = 0.0
        self._drug_washing_out = False

    def remove_drug(self):
        """Remove drug — begins washout phase."""
        if self._drug_active:
            self._drug_active = False
            self._drug_washing_out = True

    def _update_drug_effect(self):
        """Update drug effect level and apply to locomotion parameters."""
        if not self._drug_active and not self._drug_washing_out:
            return

        profile = self._drug_profiles.get(self._drug_name, {})

        # Update effect level
        if self._drug_washing_out:
            rate = profile.get("washout_rate", 0.05)
            self._drug_effect = max(0.0, self._drug_effect - rate)
            if self._drug_effect <= 0.01:
                self._drug_effect = 0.0
                self._drug_washing_out = False
                self._drug_name = None
        else:
            rate = profile.get("onset_rate", 0.10)
            self._drug_effect = min(1.0, self._drug_effect + rate)

        # Apply effect to locomotion parameters
        eff = self._drug_effect
        speed_mult = 1.0 + (profile.get("speed_mult", 1.0) - 1.0) * eff
        amp_mult = 1.0 + (profile.get("amplitude_mult", 1.0) - 1.0) * eff
        freq_mult = 1.0 + (profile.get("frequency_mult", 1.0) - 1.0) * eff

        self.speed = self._base_speed * max(0.0, speed_mult)
        self.wave_amplitude = self._base_wave_amplitude * max(0.0, amp_mult)
        self.wave_frequency = self._base_wave_frequency * max(0.0, freq_mult)

    def _generate_background(self) -> np.ndarray:
        """Generate agar-like background texture for brightfield.

        Real DIC of a worm on an NGM plate is not a flat grey field — the
        OP50 bacterial lawn shows patchy low-frequency mottling and there
        are scattered debris particles + faint scratches. We synthesize:
          - low-frequency Perlin-like patches (bacteria lawn variation)
          - high-frequency grain (agar texture)
          - a sparse population of small dark debris specks
          - radial vignetting
        """
        # Low-frequency patchiness: blur a coarse noise field
        coarse = self._noise_rng.normal(0, 1, (self.height // 32 + 1,
                                                self.width // 32 + 1))
        coarse = cv2.resize(coarse.astype(np.float32),
                            (self.width, self.height),
                            interpolation=cv2.INTER_CUBIC)
        coarse = cv2.GaussianBlur(coarse, (0, 0), 24.0)
        # Normalise to ±1 then scale: ~6 counts amplitude (bacteria lawn)
        if coarse.std() > 1e-6:
            coarse = coarse / coarse.std()

        bg = np.full((self.height, self.width), 200, dtype=np.float32)
        bg += coarse * 6.0
        # Fine grain noise
        bg += self._noise_rng.normal(0, 2.5, (self.height, self.width))

        # Sparse debris specks (small dark dots)
        n_debris = max(20, (self.height * self.width) // 80000)
        for _ in range(n_debris):
            dx = self._noise_rng.integers(0, self.width)
            dy = self._noise_rng.integers(0, self.height)
            dr = self._noise_rng.integers(1, 4)
            shade = self._noise_rng.uniform(140, 175)
            cv2.circle(bg, (int(dx), int(dy)), int(dr), float(shade),
                       -1, cv2.LINE_AA)

        bg = np.clip(bg, 0, 255).astype(np.uint8)
        # Slight radial vignetting
        cy, cx = self.height / 2, self.width / 2
        Y, X = np.ogrid[:self.height, :self.width]
        r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        r_max = np.sqrt(cx ** 2 + cy ** 2)
        vignette = 1.0 - 0.08 * (r / r_max) ** 2
        bg = (bg.astype(np.float32) * vignette).clip(0, 255).astype(np.uint8)
        return bg

    # ── Rendering ──

    def _render_bf_full(self) -> np.ndarray:
        """Render brightfield with phase-contrast-like optics.

        Real C. elegans under phase contrast:
        - Body is semi-transparent with visible optical path difference
        - Prominent bright halo around the entire body (phase ring artifact)
        - Dark body outline inside the halo
        - Intestine is the most visible internal feature (dark, granular)
        - Pharynx terminal bulb is very prominent (muscular, opaque)
        - Cuticle creates thin dark edge
        """
        img = cv2.cvtColor(self._bg_texture.copy(), cv2.COLOR_GRAY2BGR)

        body = self._body_points
        n = len(body)
        if n < 2:
            return img

        # Compute normals and outline at each segment
        left_pts = []
        right_pts = []
        normals = []
        for i in range(n):
            if i == 0:
                tangent = body[1] - body[0]
            elif i == n - 1:
                tangent = body[-1] - body[-2]
            else:
                tangent = body[i + 1] - body[i - 1]
            length = np.linalg.norm(tangent)
            if length < 1e-6:
                tangent = np.array([1.0, 0.0])
            else:
                tangent = tangent / length
            normal = np.array([-tangent[1], tangent[0]])
            normals.append(normal)

            w = self._width_profile[i] / 2.0
            left_pts.append(body[i] + normal * w)
            right_pts.append(body[i] - normal * w)

        outline = np.array(left_pts + right_pts[::-1], dtype=np.int32)
        left_arr = np.array(left_pts, dtype=np.int32)
        right_arr = np.array(right_pts, dtype=np.int32)

        # --- Phase contrast bright halo (drawn BEFORE body) ---
        # Outer bright halo: 3px wide around the body outline
        halo_left = []
        halo_right = []
        for i in range(n):
            halo_w = 4.0  # halo width in px
            halo_left.append(body[i] + normals[i] * (self._width_profile[i] / 2.0 + halo_w))
            halo_right.append(body[i] - normals[i] * (self._width_profile[i] / 2.0 + halo_w))
        halo_outline = np.array(halo_left + halo_right[::-1], dtype=np.int32)

        # Draw bright halo band between halo_outline and body outline
        halo_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        cv2.fillPoly(halo_mask, [halo_outline], 255)
        cv2.fillPoly(halo_mask, [outline], 0)  # subtract body interior
        halo_region = halo_mask > 0
        img[halo_region] = np.clip(
            img[halo_region].astype(np.int16) + 45, 0, 255
        ).astype(np.uint8)

        # --- DIC directional shading on body fill ---
        # Real DIC images of C. elegans show a strong directional embossing:
        # one side of the body (the side facing the optical shear axis) is
        # noticeably brighter than background, the opposite side is darker.
        # v1/v2 used a uniform mid-grey fill which read as "phase contrast",
        # not DIC. Here we render the body as a smooth bright→dark gradient
        # across the worm's local lateral axis (perpendicular to the
        # centerline). The shading direction is fixed in WORLD coords so
        # the embossing stays consistent as the worm bends — that matches
        # how a microscope's Wollaston prism imposes a fixed shear axis on
        # the whole field of view.
        body_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        cv2.fillPoly(body_mask, [outline], 255)
        ys, xs = np.where(body_mask > 0)
        if ys.size > 0:
            # Project pixels onto the DIC shear axis (here ~45° NE-SW).
            # Use small bbox for efficiency: shading lookup is per-pixel.
            yc = ys.mean(); xc = xs.mean()
            # Shear unit vector: (dx, dy) in world coords. NE-SW = (1, -1)/√2.
            sh_dx, sh_dy =  0.7071, -0.7071
            proj = (xs - xc) * sh_dx + (ys - yc) * sh_dy
            # Normalise per-worm so ends taper gracefully (use 95th percentile)
            denom = max(1.0, np.percentile(np.abs(proj), 95))
            shade = np.clip(proj / denom, -1.0, 1.0)
            # Map to ±25 counts around mean=145 (body baseline). Bright side
            # ~170 (lighter than 200 bg → bright ridge), dark side ~120
            # (darker than bg → DIC shadow). Body interior alpha-blend at 0.55.
            base = 145.0
            amp = 28.0

            # v5: cuticle annulations — transverse circumferential ridges
            # spaced ~1 µm apart along the body. In our pixel scale
            # (worm 250 px ≈ 1 mm body, 4 µm/px), 1 µm = ~0.25 px which
            # is sub-resolution; visible annulations under DIC at 40-100x
            # are oversampled by a factor of internal_scale * mag, so we
            # use a 4 px period to give visible transverse striations
            # without aliasing at low mag (Cox et al. 1981; Page &
            # Johnstone 2007 WormBook). Compute per-pixel arc length s
            # by projecting onto the local body tangent then summing.
            # Cheap proxy: project onto the worm's principal axis using
            # the centerline closest-point (PCA gives a global axis but
            # the worm bends, so use a per-segment lookup table).
            # Build a coarse arc-length raster: for each pixel, find the
            # nearest centerline segment index k and use cumulative
            # arc-length up to k.
            seg_lengths = np.linalg.norm(np.diff(body, axis=0), axis=1)
            cum_arc = np.concatenate([[0.0], np.cumsum(seg_lengths)])
            # Closest centerline index per pixel (vectorised over body
            # vertices, which is small: n_segments ~ 50).
            # dist_sq has shape (n_pix, n_seg); arg-min gives the index.
            px_xy = np.stack([xs, ys], axis=1).astype(np.float32)
            # Memory: 50 * len(xs) * 4 bytes. For 250x18 worm body
            # ~4500 px * 50 = 225K floats = manageable.
            d2 = ((px_xy[:, None, 0] - body[None, :, 0]) ** 2
                  + (px_xy[:, None, 1] - body[None, :, 1]) ** 2)
            nearest = np.argmin(d2, axis=1)
            arc_per_pixel = cum_arc[nearest]
            annul_period = 6.0
            annul_amp = 14.0  # ~10% of base — visible at 10x, prominent at 40x+
            annul = annul_amp * np.cos(2 * np.pi * arc_per_pixel / annul_period)

            grey = (base + amp * shade + annul).astype(np.float32)
            alpha = 0.55
            for c in range(3):
                src = img[ys, xs, c].astype(np.float32)
                blended = src * (1 - alpha) + grey * alpha
                img[ys, xs, c] = np.clip(blended, 0, 255).astype(np.uint8)

        # Internal structures (pharynx, gut, gonad)
        self._draw_internal_structures_bf(img, body)

        # --- Dark cuticle edge ---
        # The cuticle creates a thin dark boundary around the body
        cv2.polylines(img, [outline], isClosed=True, color=(120, 115, 105),
                       thickness=2, lineType=cv2.LINE_AA)

        return img

    def _draw_internal_structures_bf(self, img: np.ndarray,
                                      body: np.ndarray):
        """Draw pharynx, gut, gonad, and other internal structures in DIC.

        Anatomy mapped to body fraction (head-to-tail):
        - Procorpus       0–4%   (anterior cylinder, opaque muscular)
        - Metacorpus       4–7%   (anterior bulb, swelling, with valve)
        - Isthmus          7–11%  (thin connector with lumen)
        - Terminal bulb   11–16%  (largest, with grinder)
        - Intestine       18–78%  (dark granular, ~9 cells visible end-on,
                                   transverse cell-cell junctions)
        - Gonad           35–65%  (faint reflexed tube along one side)
        """
        n = len(body)
        rng = self._noise_rng

        # Compute pharyngeal landmarks
        i_proc_start = max(1, int(n * 0.005))
        i_proc_end   = max(i_proc_start + 1, int(n * 0.04))
        i_meta_end   = max(i_proc_end + 1,   int(n * 0.075))
        i_isth_end   = max(i_meta_end + 1,   int(n * 0.115))
        i_tb_end     = max(i_isth_end + 2,   int(n * 0.16))
        ww = self.worm_width

        # ── Procorpus: slender muscular cylinder (mid-grey) ──
        for i in range(i_proc_start, i_proc_end):
            pt = body[i]
            r = max(2, int(self._width_profile[i] * 0.35))
            cv2.circle(img, (int(pt[0]), int(pt[1])), r,
                       (130, 125, 115), -1, cv2.LINE_AA)

        # ── Metacorpus: small anterior swelling ──
        meta_n = max(1, i_meta_end - i_proc_end)
        for j, i in enumerate(range(i_proc_end, i_meta_end)):
            pt = body[i]
            t = (j + 0.5) / meta_n
            bulge = np.sin(np.pi * t)
            r = max(2, int(ww * (0.32 + 0.18 * bulge)))
            cv2.circle(img, (int(pt[0]), int(pt[1])), r,
                       (120, 115, 105), -1, cv2.LINE_AA)
        # Tiny dark valve in middle of metacorpus
        m_mid = (i_proc_end + i_meta_end) // 2
        if 0 <= m_mid < n:
            mp = body[m_mid]
            cv2.circle(img, (int(mp[0]), int(mp[1])), max(1, int(ww * 0.07)),
                       (80, 75, 65), -1, cv2.LINE_AA)

        # ── Isthmus: thin connector with central bright lumen line ──
        for i in range(i_meta_end, i_isth_end):
            pt = body[i]
            r = max(1, int(self._width_profile[i] * 0.18))
            cv2.circle(img, (int(pt[0]), int(pt[1])), r,
                       (135, 130, 120), -1, cv2.LINE_AA)
        # Lumen as thin bright line through pharynx (procorpus → terminal bulb)
        lumen_pts = body[i_proc_start:i_isth_end].astype(np.int32)
        if len(lumen_pts) > 1:
            cv2.polylines(img, [lumen_pts], isClosed=False,
                          color=(170, 165, 155), thickness=1,
                          lineType=cv2.LINE_AA)

        # ── Terminal bulb: largest, with grinder ──
        tb_mid = (i_isth_end + i_tb_end) // 2
        bp = body[tb_mid]
        bx, by = int(bp[0]), int(bp[1])
        bulb_r = max(3, int(ww * 0.50))
        # Pear-shaped: a few stacked circles for body
        for j, i in enumerate(range(i_isth_end, i_tb_end)):
            pt = body[i]
            t = (j + 0.5) / max(1, i_tb_end - i_isth_end)
            bulge = np.sin(np.pi * t) ** 0.7
            r = max(3, int(ww * (0.35 + 0.30 * bulge)))
            cv2.circle(img, (int(pt[0]), int(pt[1])), r,
                       (105, 100, 90), -1, cv2.LINE_AA)
        # Grinder plates: 3 short dark teeth-like reflections inside bulb
        # Get the local frame
        if 1 <= tb_mid < n - 1:
            tang = body[tb_mid + 1] - body[tb_mid - 1]
            tlen = np.linalg.norm(tang)
            if tlen > 1e-6:
                tang = tang / tlen
                norm = np.array([-tang[1], tang[0]])
                # Grinder body: small dark cup at the centre of the bulb
                cv2.circle(img, (bx, by), max(2, int(bulb_r * 0.40)),
                           (85, 80, 70), -1, cv2.LINE_AA)
                # Three short refractile teeth (subtle, single-px wide)
                grinder_r = int(bulb_r * 0.40)
                for ang in (-0.7, 0.0, 0.7):
                    dx = np.cos(ang) * tang + np.sin(ang) * norm
                    p1 = bp + dx * (grinder_r * 0.30)
                    p2 = bp + dx * (grinder_r * 0.90)
                    cv2.line(img, (int(p1[0]), int(p1[1])),
                             (int(p2[0]), int(p2[1])),
                             (95, 90, 80), 1, cv2.LINE_AA)
                # Bright lumen reflection in centre (small, soft)
                cv2.circle(img, (bx, by), max(1, int(bulb_r * 0.10)),
                           (165, 160, 150), -1, cv2.LINE_AA)

        # ── Intestine: dark granular with transverse cell-cell junctions ──
        gut_start = int(n * 0.18)
        gut_end = int(n * 0.78)
        gut_pts = body[gut_start:gut_end].astype(np.int32)
        gut_w = int(ww * 0.40)
        if len(gut_pts) > 1:
            cv2.polylines(img, [gut_pts], isClosed=False,
                          color=(115, 110, 100), thickness=gut_w,
                          lineType=cv2.LINE_AA)

        # Transverse cell-cell junctions: ~9 intestinal cells along the gut
        n_int_cells = 9
        cell_indices = np.linspace(gut_start, gut_end, n_int_cells + 1)
        for ci in cell_indices[1:-1]:
            ii = int(ci)
            if 1 <= ii < n - 1:
                tang = body[ii + 1] - body[ii - 1]
                tlen = np.linalg.norm(tang)
                if tlen > 1e-6:
                    tang = tang / tlen
                    norm = np.array([-tang[1], tang[0]])
                    half = self._width_profile[ii] * 0.32
                    p1 = body[ii] + norm * half
                    p2 = body[ii] - norm * half
                    cv2.line(img, (int(p1[0]), int(p1[1])),
                             (int(p2[0]), int(p2[1])),
                             (95, 90, 80), 1, cv2.LINE_AA)
                    # Pair of intestinal nuclei (ovals) flanking the junction
                    nuc_off = norm * (self._width_profile[ii] * 0.16)
                    np_pos = body[ii] + nuc_off
                    cv2.circle(img, (int(np_pos[0]), int(np_pos[1])),
                               max(2, int(ww * 0.08)),
                               (155, 150, 140), -1, cv2.LINE_AA)

        # Gut granules — clustered (lipofuscin clumps), not uniformly scattered
        n_clumps = max(8, (gut_end - gut_start) // 6)
        for _ in range(n_clumps):
            base_i = int(rng.integers(gut_start, gut_end))
            pt = body[base_i]
            cw = self._width_profile[base_i]
            cluster_size = int(rng.integers(3, 8))
            for _ in range(cluster_size):
                gx = int(pt[0] + rng.integers(-int(cw * 0.30),
                                              int(cw * 0.30) + 1))
                gy = int(pt[1] + rng.integers(-4, 5))
                gr = int(rng.integers(1, 3))
                shade = int(rng.uniform(70, 95))
                cv2.circle(img, (gx, gy), gr,
                           (shade, shade - 5, shade - 15),
                           -1, cv2.LINE_AA)

        # ── Gonad: stacked oocytes in the proximal arm ──
        # Real adult hermaphrodite gonad has fully-cellularised oocytes in
        # diakinesis arranged as a single-file row (assembly line) in the
        # proximal arm. They appear in DIC as ovals roughly 30-40 µm long,
        # each with a clearly visible nucleolus. v1/v2 rendered them as a
        # thin polyline with periodic dots — not the iconic stacked-oocyte
        # look. Here we draw 4-6 large rectangular-ish oocytes packed end
        # to end along the proximal arm, each with a darker nucleolus dot.
        gonad_start = int(n * 0.40)
        gonad_end = int(n * 0.62)
        # Collect centerline + lateral axis along proximal gonad
        gonad_centers = []
        gonad_normals = []
        for i in range(gonad_start, gonad_end):
            if 1 <= i < n - 1:
                tang = body[i + 1] - body[i - 1]
                tang_len = np.linalg.norm(tang)
                if tang_len > 1e-6:
                    tang = tang / tang_len
                    norm = np.array([-tang[1], tang[0]])
                    # Place oocyte chain offset to one lateral side
                    side_off = self._width_profile[i] * 0.22
                    cpt = body[i] + norm * side_off
                    gonad_centers.append(cpt)
                    gonad_normals.append(norm)
        if len(gonad_centers) > 6:
            gc = np.array(gonad_centers)
            gn = np.array(gonad_normals)
            n_oocytes = 5  # typical visible row in adult hermaphrodite
            stride = len(gc) // (n_oocytes + 1)
            for k in range(1, n_oocytes + 1):
                idx = min(k * stride, len(gc) - 1)
                center = gc[idx]
                norm = gn[idx]
                # Tangent at this oocyte
                if idx + 1 < len(gc):
                    tang = gc[idx + 1] - gc[idx]
                else:
                    tang = gc[idx] - gc[idx - 1]
                tlen = np.linalg.norm(tang)
                if tlen < 1e-6:
                    continue
                tang = tang / tlen
                # Oocyte ellipse: long axis along body, short axis lateral
                long_r = max(4, int(ww * 0.55))
                short_r = max(3, int(ww * 0.32))
                # Build rotated rectangle for ellipse
                angle_deg = float(np.degrees(np.arctan2(tang[1], tang[0])))
                cv2.ellipse(img,
                            (int(center[0]), int(center[1])),
                            (long_r, short_r),
                            angle_deg, 0, 360,
                            (165, 160, 150), -1, cv2.LINE_AA)
                # Cell membrane edge (slightly darker outline)
                cv2.ellipse(img,
                            (int(center[0]), int(center[1])),
                            (long_r, short_r),
                            angle_deg, 0, 360,
                            (115, 110, 100), 1, cv2.LINE_AA)
                # Nucleolus: small dark spot inside the oocyte, slightly
                # offset from oocyte centre for realism
                nuc_off = norm * (short_r * 0.25)
                ncx = int(center[0] + nuc_off[0])
                ncy = int(center[1] + nuc_off[1])
                cv2.circle(img, (ncx, ncy), max(1, int(ww * 0.06)),
                           (90, 85, 75), -1, cv2.LINE_AA)

        # ── Vulva: ventral slit at ~50% body length (hermaphrodite) ──
        # In lateral DIC view the vulva appears as a small lens-shaped dark
        # invagination on the ventral surface. Without this an adult
        # C. elegans looks juvenile-like. Real images show ~5-8 µm dark slit.
        i_vulva = int(n * 0.50)
        if 1 <= i_vulva < n - 1:
            tang = body[i_vulva + 1] - body[i_vulva - 1]
            tlen = np.linalg.norm(tang)
            if tlen > 1e-6:
                tang = tang / tlen
                norm = np.array([-tang[1], tang[0]])
                # Use the side OPPOSITE to gonad as ventral
                ventral_off = -norm * (self._width_profile[i_vulva] * 0.45)
                vp = body[i_vulva] + ventral_off
                vx, vy = int(vp[0]), int(vp[1])
                # Outer dark notch (cuticle invagination)
                angle_deg = float(np.degrees(np.arctan2(tang[1], tang[0])))
                cv2.ellipse(img, (vx, vy),
                            (max(3, int(ww * 0.18)), max(2, int(ww * 0.10))),
                            angle_deg, 0, 360,
                            (75, 70, 60), -1, cv2.LINE_AA)
                # Inner bright lumen line (the slit itself)
                lp1 = vp + tang * (ww * 0.16)
                lp2 = vp - tang * (ww * 0.16)
                cv2.line(img, (int(lp1[0]), int(lp1[1])),
                         (int(lp2[0]), int(lp2[1])),
                         (180, 175, 165), 1, cv2.LINE_AA)

    def _render_nuc_full(self) -> np.ndarray:
        """Render GFP-pharynx (nucleus channel) with proper bipartite anatomy.

        Real myo-2::GFP labels pharyngeal muscle, which is shaped like:
          - procorpus (slender anterior, ~0-4% body length, dim)
          - metacorpus = anterior bulb (~4-7%, swelling, brighter)
          - isthmus (~7-11%, very thin connector, dim)
          - terminal bulb (~11-15%, large posterior bulb with grinder; brightest)
        The grinder cavity inside the terminal bulb is unlabelled (lumen),
        so it shows as a small dark spot in the middle of the bright bulb.
        """
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        body = self._body_points
        n = len(body)
        if n < 2:
            return img

        seg = max(1, n)
        i_proc_start = max(1, int(seg * 0.005))
        i_proc_end   = int(seg * 0.04)
        i_meta_end   = int(seg * 0.075)
        i_isth_end   = int(seg * 0.115)
        i_tb_end     = int(seg * 0.155)
        i_tb_end = max(i_tb_end, i_isth_end + 2)

        ww = self.worm_width

        # Procorpus — slender, dim
        for i in range(i_proc_start, i_proc_end):
            pt = body[i]
            r = max(2, int(ww * 0.20))
            val = 110
            cv2.circle(img, (int(pt[0]), int(pt[1])), r,
                       (val, val, val), -1, cv2.LINE_AA)

        # Metacorpus (anterior bulb) — wider swelling, brighter
        meta_n = max(1, i_meta_end - i_proc_end)
        for j, i in enumerate(range(i_proc_end, i_meta_end)):
            pt = body[i]
            # Bell-shaped: wider in middle of metacorpus
            t = (j + 0.5) / meta_n
            bulge = np.sin(np.pi * t)
            r = max(2, int(ww * (0.22 + 0.18 * bulge)))
            val = int(170 + 50 * bulge)
            cv2.circle(img, (int(pt[0]), int(pt[1])), r,
                       (val, val, val), -1, cv2.LINE_AA)

        # Isthmus — thin connector, dim
        for i in range(i_meta_end, i_isth_end):
            pt = body[i]
            r = max(1, int(ww * 0.12))
            val = 95
            cv2.circle(img, (int(pt[0]), int(pt[1])), r,
                       (val, val, val), -1, cv2.LINE_AA)

        # Terminal bulb — largest, brightest. Has unlabelled grinder lumen.
        tb_n = max(1, i_tb_end - i_isth_end)
        # First pass: fill bright muscle
        for j, i in enumerate(range(i_isth_end, i_tb_end)):
            pt = body[i]
            t = (j + 0.5) / tb_n
            # Pear-shaped: widest just past start
            bulge = np.sin(np.pi * t) ** 0.7
            r = max(3, int(ww * (0.30 + 0.30 * bulge)))
            val = int(210 + 40 * bulge)
            cv2.circle(img, (int(pt[0]), int(pt[1])), r,
                       (min(255, val), min(255, val), min(255, val)),
                       -1, cv2.LINE_AA)

        # Grinder lumen: small dark spot in center of terminal bulb (unlabelled).
        grinder_idx = i_isth_end + tb_n // 2
        if 0 <= grinder_idx < n:
            gp = body[grinder_idx]
            grinder_r = max(1, int(ww * 0.10))
            cv2.circle(img, (int(gp[0]), int(gp[1])), grinder_r,
                       (40, 40, 40), -1, cv2.LINE_AA)

        # Faint pharyngeal nerve ring / posterior bulb edge: dim halo
        # at the back of the terminal bulb (gives it dimensionality).
        if i_tb_end < n:
            pt = body[min(i_tb_end, n - 1)]
            r = max(2, int(ww * 0.25))
            cv2.circle(img, (int(pt[0]), int(pt[1])), r,
                       (60, 60, 60), -1, cv2.LINE_AA)

        # ── Intestinal autofluorescence: lipofuscin gut granules ──
        # The single most-iconic feature of C. elegans GFP imaging: even
        # in a strain expressing pharyngeal-only myo-2::GFP, the intestine
        # glows from autofluorescent gut granules (anthranilic acid /
        # kynurenine pathway). This shows as a clustered, granular,
        # ~3-cell-wide band running along the worm's mid-body. Without
        # it, the GFP channel reads as a synthetic "two clean bulbs on
        # black" — utterly unlike a real C. elegans GFP image.
        # Reference: Coburn & Gems (2013) Front Genet 4:151; Pincus et
        # al. (2018) PMC6067662.
        rng = self._noise_rng
        gut_start = int(n * 0.18)
        gut_end = int(n * 0.78)
        # Diffuse gut glow: dim bright band along intestine
        gut_pts = body[gut_start:gut_end].astype(np.int32)
        if len(gut_pts) > 1:
            gut_w = max(3, int(ww * 0.42))
            cv2.polylines(img, [gut_pts], isClosed=False,
                          color=(28, 28, 28), thickness=gut_w,
                          lineType=cv2.LINE_AA)
        # Lipofuscin granules: clustered punctate autofluorescence.
        # Real granules are ~0.5-2 µm; brighter than the diffuse gut glow.
        n_clusters = max(8, (gut_end - gut_start) // 5)
        for _ in range(n_clusters):
            base_i = int(rng.integers(gut_start, gut_end))
            pt = body[base_i]
            cw = self._width_profile[base_i]
            cluster_size = int(rng.integers(3, 7))
            for _ in range(cluster_size):
                gx = int(pt[0] + rng.integers(-int(cw * 0.28),
                                              int(cw * 0.28) + 1))
                gy = int(pt[1] + rng.integers(-3, 4))
                gr = int(rng.integers(1, 3))
                # Lipofuscin emits broadly (yellowish in real spectra);
                # in a single-channel GFP filter set we see them as bright
                # speckles in the same channel as the GFP signal.
                shade = int(rng.uniform(85, 145))
                cv2.circle(img, (gx, gy), gr,
                           (shade, shade, shade), -1, cv2.LINE_AA)

        # Apply Gaussian blur for fluorescence spread
        img = cv2.GaussianBlur(img, (5, 5), 1.5)

        return img

    def _render_mem_full(self) -> np.ndarray:
        """Render mCherry-body wall: dorsal/ventral muscle quadrants.

        Real myo-3::mCherry labels the four longitudinal body-wall muscle
        quadrants (two dorsal, two ventral), running the length of the
        animal. From above (lateral view) you see two thick bright bands
        either side of a darker midline (gut), with periodic obliquely-
        striated sarcomeres giving low-frequency banding. The body
        outline itself isn't a sharp wireframe — that artefact in v0
        (a 3-px polylines stroke) reads as a contour overlay rather
        than muscle-quadrant fluorescence.
        """
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        body = self._body_points
        n = len(body)
        if n < 2:
            return img

        # Compute outline + per-segment normals (re-used for muscle bands)
        left_pts = []
        right_pts = []
        normals = []
        for i in range(n):
            if i == 0:
                tangent = body[1] - body[0]
            elif i == n - 1:
                tangent = body[-1] - body[-2]
            else:
                tangent = body[i + 1] - body[i - 1]
            length = np.linalg.norm(tangent)
            if length < 1e-6:
                tangent = np.array([1.0, 0.0])
            else:
                tangent = tangent / length
            normal = np.array([-tangent[1], tangent[0]])
            normals.append(normal)
            w = self._width_profile[i] / 2.0
            left_pts.append(body[i] + normal * w)
            right_pts.append(body[i] - normal * w)

        outline = np.array(left_pts + right_pts[::-1], dtype=np.int32)

        # Dim cytoplasmic fill (background fluorescence)
        cv2.fillPoly(img, [outline], (35, 35, 35))

        # Two muscle quadrants: bright bands offset from the midline
        # (sub-lateral), tapered with width profile. Each quadrant is
        # rendered as a smooth filled polygon plus a centerline stroke
        # to add interior brightness, then sparse oblique striations
        # spaced over a longer period so they don't tile every segment.
        for side in (+1, -1):
            band_outer = []
            band_inner = []
            band_centerline = []
            valid_indices = []
            for i in range(n):
                w = self._width_profile[i] / 2.0
                if w < 2.5:
                    continue
                offset_outer = w * 0.88
                offset_inner = w * 0.32
                offset_center = w * 0.60
                p_outer = body[i] + normals[i] * (side * offset_outer)
                p_inner = body[i] + normals[i] * (side * offset_inner)
                p_center = body[i] + normals[i] * (side * offset_center)
                band_outer.append(p_outer)
                band_inner.append(p_inner)
                band_centerline.append(p_center)
                valid_indices.append(i)

            if len(band_outer) < 3:
                continue

            # Per-cell muscle quadrant fill: ~24 mononucleate cells per
            # quadrant, each with its own brightness (precomputed in
            # __init__ from a per-side RNG so dorsal and ventral diverge).
            # Each cell is a slice of the band along the body axis.
            n_band = len(band_outer)
            n_cells = self._n_muscle_cells
            cell_brightness = (self._muscle_brightness_dorsal if side > 0
                               else self._muscle_brightness_ventral)
            nuc_jitter_arr = (self._muscle_nuc_jitter_d if side > 0
                              else self._muscle_nuc_jitter_v)

            # Walk along the band, slice into n_cells chunks, fill each
            # with its own grey value. This breaks the smooth-ribbon look.
            # v5: also draw a darker inter-cell membrane line between
            # adjacent muscle cells (Moerman & Williams 2006 WormBook,
            # Body wall muscle: real myo-3::mCherry shows transverse
            # dark lines between mononucleate cells in each quadrant).
            cell_polys = []
            cell_vals = []
            for c in range(n_cells):
                seg_start = int(c * n_band / n_cells)
                seg_end = int((c + 1) * n_band / n_cells)
                if seg_end - seg_start < 2:
                    continue
                cell_outer = band_outer[seg_start:seg_end + 1]
                cell_inner = band_inner[seg_start:seg_end + 1]
                cell_poly = np.array(cell_outer + cell_inner[::-1],
                                     dtype=np.int32)
                val = int(cell_brightness[c])
                cell_polys.append((cell_poly, val, seg_start, seg_end))
                cv2.fillPoly(img, [cell_poly], (val, val, val))

            # v5: draw transverse cell-cell boundary lines from outer
            # to inner band at each junction. Real myo-3::mCherry shows
            # these as ~1 px dark gaps between cells.
            for c in range(1, len(cell_polys)):
                _, _, seg_start, _ = cell_polys[c]
                if seg_start < len(band_outer):
                    p_o = band_outer[seg_start]
                    p_i = band_inner[seg_start]
                    cv2.line(img,
                             (int(p_o[0]), int(p_o[1])),
                             (int(p_i[0]), int(p_i[1])),
                             (10, 10, 10), 1, cv2.LINE_AA)

                # Per-cell nucleus: each muscle cell has one mononucleus
                # visible as a brighter dot near the centre. Position is
                # midway along the cell's slice with a small jitter.
                mid_local = (seg_start + seg_end) // 2
                if mid_local < len(band_centerline):
                    cp = np.asarray(band_centerline[mid_local])
                    # Nuc offset: slightly outward toward the outer edge
                    if mid_local < len(band_outer):
                        outer_dir = (np.asarray(band_outer[mid_local]) - cp)
                        olen = np.linalg.norm(outer_dir)
                        if olen > 1e-6:
                            outer_dir = outer_dir / olen
                            nuc_pos = cp + outer_dir * (1.5 + nuc_jitter_arr[c])
                            nuc_val = min(255, val + 50)
                            cv2.circle(img,
                                       (int(nuc_pos[0]), int(nuc_pos[1])),
                                       1, (nuc_val, nuc_val, nuc_val),
                                       -1, cv2.LINE_AA)

            # Sparse oblique sarcomeric striations: every ~6 segments,
            # angled relative to the band normal (real sarcomeres are
            # obliquely striated in C. elegans body-wall muscle).
            stride = 6
            for k in range(2, len(valid_indices) - 2, stride):
                idx_local = k
                # Add a sub-stride jitter so striations aren't perfectly
                # aligned across both quadrants (would read as banding)
                phase = (valid_indices[idx_local] + (0 if side > 0 else 3))
                if phase % stride != 0:
                    continue
                p_o = band_outer[idx_local]
                p_i = band_inner[idx_local]
                # Rotate slightly along band axis for oblique look
                if idx_local + 1 < len(band_outer):
                    p_o2 = band_outer[idx_local + 1]
                    p_i2 = band_inner[idx_local + 1]
                    p1 = (p_o + p_o2) * 0.5
                    p2 = (p_i + p_i2) * 0.5
                else:
                    p1, p2 = p_o, p_i
                cv2.line(img,
                         (int(p1[0]), int(p1[1])),
                         (int(p2[0]), int(p2[1])),
                         (190, 190, 190), 1, cv2.LINE_AA)

        # Seam cells: bright spots along the lateral edge. Layout is
        # precomputed at __init__ to keep the cells stable frame-to-frame.
        for k, i in enumerate(self._seam_indices):
            if i >= n:
                break
            pt = body[i]
            sr = int(self._seam_sizes[k])
            sval = int(self._seam_intensities[k])
            nudge = normals[i] * float(self._seam_jitter[k]) * 1.5
            sx = int(pt[0] + nudge[0])
            sy = int(pt[1] + nudge[1])
            cv2.circle(img, (sx, sy), sr, (sval, sval, sval),
                       -1, cv2.LINE_AA)

        # Faint dark gut shadow down the midline (unlabelled intestine)
        gut_pts = body[int(n * 0.18):int(n * 0.78)].astype(np.int32)
        if len(gut_pts) > 1:
            gut_w = max(2, int(self.worm_width * 0.22))
            cv2.polylines(img, [gut_pts], isClosed=False,
                          color=(15, 15, 15), thickness=gut_w,
                          lineType=cv2.LINE_AA)

        # Apply blur for fluorescence PSF
        img = cv2.GaussianBlur(img, (3, 3), 1.0)

        return img

    def _apply_noise(self, img: np.ndarray) -> np.ndarray:
        """Apply Poisson + Gaussian noise to fluorescence image."""
        f = img.astype(np.float32)
        # Poisson shot noise
        if f.max() > 0:
            photon_scale = 50.0
            photons = f / 255.0 * photon_scale
            photons = np.clip(photons, 0, None)
            noisy = self._noise_rng.poisson(photons).astype(np.float32)
            f = noisy / photon_scale * 255.0
        # Read noise
        f += self._noise_rng.normal(0, 3, f.shape).astype(np.float32)
        return np.clip(f, 0, 255).astype(np.uint8)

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

    def _get_pad_bg(self) -> int:
        """Background value for out-of-bounds padding.

        Brightfield uses 200 (agar background), fluorescence uses 0.
        """
        return 200 if self.mode == 0 else 0

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Apply defocus blur based on focal plane distance."""
        dz = abs(self.focal_plane - self.tissue_z)
        half_dof = self._dof / 2.0
        if dz <= half_dof:
            return img
        defocus_um = dz - half_dof
        blur_scale = self._blur_scale_table.get(self.current_objectiv, 0.5)
        sigma = defocus_um * blur_scale
        if sigma < 0.3:
            return img
        sigma = min(sigma, 30.0)
        blurred = cv2.GaussianBlur(img, (0, 0), sigma)
        opacity = max(0.2, 1.0 / (1.0 + 0.3 * (defocus_um / max(0.5, self._dof))))
        if opacity < 0.99:
            bg_val = 200 if self.mode == 0 else 0
            bg = np.full_like(blurred, bg_val)
            blurred = cv2.addWeighted(blurred, opacity, bg, 1.0 - opacity, 0)
        return blurred

    def reset(self, seed: int = None):
        """Reset worm to initial state. Optionally with a new seed."""
        super().reset(seed)
        self._head_pos[:] = [self.width / 2.0, self.height / 2.0]
        # v5: bias_pos drifts forward with the heading; head sways
        # laterally about it.
        self._bias_pos = self._head_pos.copy()
        self._heading = self.rng.uniform(0, 2 * np.pi)
        self._phase = 0.0
        self._time = 0.0
        self._turn_rate = 0.0
        self._turn_timer = 0.0
        self._next_turn_time = self.rng.uniform(3.0, 8.0)
        self._snap_count = 0
        self._body_points = self._compute_body()

    # ── Ground truth for grading ──

    def get_head_position(self) -> tuple:
        """Return worm head position in world coordinates."""
        return (float(self._head_pos[0]), float(self._head_pos[1]))

    def get_body_center(self) -> tuple:
        """Return center of mass of worm body."""
        cx = float(np.mean(self._body_points[:, 0]))
        cy = float(np.mean(self._body_points[:, 1]))
        return (cx, cy)

    def get_heading(self) -> float:
        """Return current heading in degrees."""
        return float(np.degrees(self._heading) % 360)

    def get_body_length(self) -> float:
        """Return actual body length (arc length along centerline)."""
        diffs = np.diff(self._body_points, axis=0)
        return float(np.sum(np.linalg.norm(diffs, axis=1)))

    def get_ground_truth(self) -> dict:
        """Return full ground truth for grading."""
        hx, hy = self.get_head_position()
        cx, cy = self.get_body_center()
        gt = {
            "head_position": [hx, hy],
            "body_center": [cx, cy],
            "heading_deg": self.get_heading(),
            "body_length": self.get_body_length(),
            "time": self._time,
            "n_segments": self.n_segments,
            "speed": round(self.speed, 2),
            "wave_amplitude": round(self.wave_amplitude, 2),
            "wave_frequency": round(self.wave_frequency, 3),
        }

        if self._drug_active or self._drug_washing_out:
            gt["drug"] = {
                "name": self._drug_name,
                "effect": round(self._drug_effect, 3),
                "active": self._drug_active,
                "washing_out": self._drug_washing_out,
            }

        return gt
