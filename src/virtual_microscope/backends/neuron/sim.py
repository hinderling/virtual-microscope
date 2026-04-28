"""
NeuronSim — Cultured neuron simulation backend.

Simulates dissociated cortical neurons growing on a coverslip.
Neurons have branching dendritic arbors, axons, and synaptic puncta —
a fundamentally different morphology from compact cells or tissues.

Cell types:
  - Pyramidal: large soma, apical dendrite + basal arbor, long axon
  - Stellate: medium soma, radial dendrite arbor, shorter axon
  - Bipolar: small soma, two primary processes

Channels:
  - mode 0 (brightfield): Phase contrast — soma + thick processes visible
  - mode 1 (nucleus): MAP2 immunostaining (dendrite marker, green)
  - mode 2 (membrane): Synaptophysin puncta (synaptic marker, red)

Ground truth:
  - Neuron count, positions, types
  - Total neurite length per neuron
  - Branch points per neuron
  - Synapse (puncta) count and positions

Usage:
    sim = NeuronSim(n_neurons=8, seed=42)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class NeuronSim(SimBase):
    """Cultured neuron simulation with branching morphology."""

    continuous = True

    def __init__(self, n_neurons=8, world_size=512, seed=42,
                 viewport_width=512, viewport_height=512,
                 neuron_types=None, density="medium",
                 internal_scale: int = 4):
        """
        Parameters:
            n_neurons: number of neurons in the field
            world_size: full image size
            seed: random seed
            neuron_types: list of types per neuron, or None for random mix
            density: "sparse" (3-5), "medium" (6-10), "dense" (12-20)
            internal_scale: render at world_size * scale internally (default 4)
        """
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=1.0,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "GREEN"): 1,
                ("mScarlet3(569/582)", "ORANGE"): 2,
            },
        )

        self.n_neurons = n_neurons
        self._seed = seed

        # Override DOF table entry for 20x
        self._dof_table[20] = 3.0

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
                psf_sigma=0.4, noise={"photon_scale": 8.0, "read_std": 2.0},
                vignette=0.08, rng_seed=seed + 600),
            1: OpticalPipeline(
                psf_sigma=0.6, noise={"photon_scale": 5.0, "read_std": 2.5},
                vignette=0.10, chromatic=chromatic_fl, rng_seed=seed + 601),
            2: OpticalPipeline(
                psf_sigma=0.5, noise={"photon_scale": 6.0, "read_std": 2.0},
                vignette=0.10, chromatic=chromatic_fl, rng_seed=seed + 602),
        }

        # Modality profiles. STED depletion targets synaptophysin
        # puncta only (mScarlet3 channel) — synaptic boutons are the
        # right sub-diffraction target; MAP2-GFP shows dendritic
        # morphology and doesn't reward STED depletion. Confocal is
        # the moderate-detail middle ground for live MAP2 + synapsin
        # co-imaging.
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
                "channels_allowed": ["mScarlet3(569/582)"],
            },
        })

        self._rng = np.random.default_rng(seed)
        # v4 realism: _generate_neurons now builds curved polylines after
        # the skeleton is generated and BEFORE spines/puncta, so the
        # protrusion structures get placed on the actual rendered curve
        # rather than the straight skeleton. See _build_curved_paths.
        self._generate_neurons(neuron_types)

        # Pre-render all channels at internal resolution
        self._bf_full = self._render_brightfield()
        self._map2_full = self._render_map2()
        self._syn_full = self._render_synaptophysin()

        # Calcium activity (opt-in)
        self._calcium_enabled = False
        self._ca_base_dim = 1.0  # no dimming until calcium enabled
        self._ca_levels = np.zeros(self.n_neurons, dtype=np.float64)
        self._ca_time = 0
        self._ca_fire_log = []  # [(time, neuron_idx), ...]

        # Synaptic connectivity (opt-in via enable_synaptic_connections)
        self._synaptic_enabled = False
        self._synaptic_adj = {}       # {pre_idx: [(post_idx, weight), ...]}
        self._synaptic_delay = 0      # steps delay before post receives input
        self._synaptic_queue = []     # [(fire_time, post_idx, weight), ...]
        self._synaptic_fire_threshold = 0.5  # calcium level to trigger cascade
        self._synaptic_refractory = 5.0  # steps after firing before neuron can fire again
        self._ca_last_fire = np.full(self.n_neurons, -100.0)  # last fire time per neuron

        # SLM optogenetics (ChR2: light → neuron depolarization → calcium)
        self._slm_mask = None  # world-coordinate bool mask
        self._snap_counter_auto = 0

        # Drug response
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0   # 0 = no effect, 1 = full effect
        self._drug_washing_out = False
        self._drug_profiles = {
            "ttx": {
                "target_effect": 1.0, "onset_rate": 0.12,
                "washout_rate": 0.06, "firing_mult": 0.0,
                "description": "sodium channel blocker — silences activity",
            },
            "glutamate": {
                "target_effect": 1.0, "onset_rate": 0.15,
                "washout_rate": 0.08, "firing_mult": 4.0,
                "description": "excitatory neurotransmitter — increases firing",
            },
            "gabazine": {
                "target_effect": 1.0, "onset_rate": 0.10,
                "washout_rate": 0.05, "firing_mult": 3.0,
                "description": "GABA antagonist — disinhibition, increases firing",
            },
            "kcl": {
                "target_effect": 1.0, "onset_rate": 0.20,
                "washout_rate": 0.10, "firing_mult": 8.0,
                "description": "depolarization — strong synchronized firing",
            },
        }

    def _pear_contour(self, cx, cy, r, apical_angle, n_pts=48):
        """Generate a pear-shaped contour for pyramidal neuron soma.

        The soma is wider at the basal end (opposite the apical dendrite)
        and narrower at the apical end, creating the characteristic
        triangular/pear shape of pyramidal neurons.

        Returns array of (x, y) points at internal-scale resolution.
        """
        s = self.internal_scale
        angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        # Pear modulation: narrower toward apical, wider at base
        # cos(θ - apical) = 1 at apical direction, -1 opposite
        # Subtract at apical end (narrow), add at basal end (wide)
        modulation = 1.0 - 0.2 * np.cos(angles - apical_angle)
        rx = r * s * modulation
        ry = r * s * 0.92 * modulation  # slight overall elongation
        pts = np.stack([
            cx * s + rx * np.cos(angles),
            cy * s + ry * np.sin(angles),
        ], axis=-1).astype(np.int32)
        return pts

    def _generate_neurons(self, neuron_types=None):
        """Generate neurons with branching morphology."""
        rng = self._rng
        margin = 60

        # Place soma positions (avoid overlap)
        self.neurons = []
        positions = []
        min_dist = 50  # minimum distance between somata

        for i in range(self.n_neurons):
            for _ in range(200):  # rejection sampling
                x = rng.uniform(margin, self.width - margin)
                y = rng.uniform(margin, self.height - margin)
                if all(np.hypot(x - px, y - py) > min_dist
                       for px, py in positions):
                    positions.append((x, y))
                    break
            else:
                # Fallback: place anyway
                x = rng.uniform(margin, self.width - margin)
                y = rng.uniform(margin, self.height - margin)
                positions.append((x, y))

        # Assign types
        type_options = ["pyramidal", "stellate", "bipolar"]
        type_weights = [0.5, 0.35, 0.15]

        for i, (sx, sy) in enumerate(positions):
            if neuron_types and i < len(neuron_types):
                ntype = neuron_types[i]
            else:
                ntype = rng.choice(type_options, p=type_weights)

            neuron = self._build_neuron(sx, sy, ntype, rng)
            self.neurons.append(neuron)

        # v4: build curved polylines BEFORE spines/puncta so those structures
        # get placed along the actual rendered curve, not the straight skeleton.
        # Otherwise spines visually float off-axis and puncta drift off the
        # curving dendrite.
        self._build_curved_paths()

        # Generate dendritic spines (tiny protrusions along dendrites)
        self._generate_spines(rng)

        # Generate synaptic puncta along dendrites
        self._generate_puncta(rng)

    def _build_neuron(self, sx, sy, ntype, rng):
        """Build a single neuron with soma, dendrites, and axon."""
        neuron = {
            "type": ntype,
            "soma_x": sx,
            "soma_y": sy,
            "segments": [],  # list of (x0,y0,x1,y1,width,is_dendrite)
            "branch_points": [],
        }

        if ntype == "pyramidal":
            soma_r = rng.uniform(7, 10)
            neuron["soma_r"] = soma_r
            # Apical dendrite: upward, long, branches
            apical_angle = -np.pi/2 + rng.normal(0, 0.15)
            neuron["apical_angle"] = apical_angle  # for pear-shaped soma
            self._grow_dendrite(neuron, sx, sy, apical_angle,
                                length=rng.uniform(80, 140), width=2.5,
                                branch_prob=0.35, depth=0, max_depth=4, rng=rng,
                                soma_r=soma_r)
            # Basal dendrites: 3-5 radiating downward
            n_basal = rng.integers(3, 6)
            for j in range(n_basal):
                angle = np.pi/2 + rng.uniform(-0.8, 0.8) * np.pi / n_basal + j * np.pi / n_basal - np.pi/2
                self._grow_dendrite(neuron, sx, sy, angle,
                                    length=rng.uniform(40, 80), width=2.0,
                                    branch_prob=0.30, depth=0, max_depth=3, rng=rng,
                                    soma_r=soma_r)
            # Axon: one long thin process
            axon_angle = np.pi/2 + rng.normal(0, 0.3)
            self._grow_axon(neuron, sx, sy, axon_angle,
                            length=rng.uniform(100, 200), rng=rng,
                            soma_r=soma_r)

        elif ntype == "stellate":
            soma_r = rng.uniform(5, 8)
            neuron["soma_r"] = soma_r
            # Radial dendrites: 4-7 processes
            n_dend = rng.integers(4, 8)
            for j in range(n_dend):
                angle = 2 * np.pi * j / n_dend + rng.normal(0, 0.2)
                self._grow_dendrite(neuron, sx, sy, angle,
                                    length=rng.uniform(50, 100), width=2.0,
                                    branch_prob=0.25, depth=0, max_depth=3, rng=rng,
                                    soma_r=soma_r)
            # Axon
            axon_angle = rng.uniform(0, 2 * np.pi)
            self._grow_axon(neuron, sx, sy, axon_angle,
                            length=rng.uniform(80, 160), rng=rng,
                            soma_r=soma_r)

        elif ntype == "bipolar":
            soma_r = rng.uniform(4, 6)
            neuron["soma_r"] = soma_r
            # Two opposing primary processes
            angle1 = rng.uniform(0, np.pi)
            self._grow_dendrite(neuron, sx, sy, angle1,
                                length=rng.uniform(60, 120), width=2.0,
                                branch_prob=0.15, depth=0, max_depth=2, rng=rng,
                                soma_r=soma_r)
            self._grow_dendrite(neuron, sx, sy, angle1 + np.pi + rng.normal(0, 0.2),
                                length=rng.uniform(60, 120), width=2.0,
                                branch_prob=0.15, depth=0, max_depth=2, rng=rng,
                                soma_r=soma_r)
            # Short axon from soma
            axon_angle = angle1 + np.pi/2 + rng.normal(0, 0.3)
            self._grow_axon(neuron, sx, sy, axon_angle,
                            length=rng.uniform(40, 80), rng=rng,
                            soma_r=soma_r)

        return neuron

    def _grow_dendrite(self, neuron, x0, y0, angle, length, width,
                       branch_prob, depth, max_depth, rng,
                       soma_r=None, proximal_width=None):
        """Recursively grow a dendrite with random branching and continuous taper.

        Real cortical pyramidal dendrites taper from ~2-3 μm proximal
        (10-50 μm from soma) down to <1 μm distal (>150 μm from soma)
        — about a 3-fold decrease (Spruston 2008 NRN; Pyramidal cell
        review, Cerebral Cortex 2024). Previously the simulation
        stayed at ~95% per segment which over only 5-7 segments lost
        only ~25% width, so dendrites read as uniform-width tubes.

        v3: replace the per-segment 0.95 multiplier with a smooth
        path-distance-driven taper:
          width(d) = max(distal_w, proximal_w * exp(-d / tau_taper))
        where d is path length from the dendrite root, tau_taper is
        ~80 world px (so width drops e-fold per ~80 px ≈ 80 μm at 10x),
        and distal_w ≈ 0.6 px ≈ 0.6 μm — the real terminal-branch
        floor.

        For primary dendrites (depth=0) the proximal_cone bump
        (1.6× wider at soma junction tapering off in first ~20 world
        px) is preserved.
        """
        if depth > max_depth or length < 8:
            return

        # Primary dendrites start at soma surface, not center
        if depth == 0 and soma_r is not None:
            x0 = x0 + soma_r * np.cos(angle)
            y0 = y0 + soma_r * np.sin(angle)

        # Proximal width = base width with cone bump for primary dendrites
        if proximal_width is None:
            proximal_width = width * (1.6 if depth == 0 else 1.0)

        # Continuous taper parameters
        # tau_taper sets the decay length of the soma-to-tip taper.
        # 80 world px ≈ 80 μm at 10x, matching Spruston 2008 ~1.5 μm at 50 μm
        # for apical dendrite (≈e^(-50/80)*proximal ≈ 0.5*proximal width).
        tau_taper = 80.0
        # Distal floor: real terminal branches stay ≥0.5-0.8 μm; we cap at 0.6
        distal_floor = 0.6
        # Hillock cone collapses over ~20px from 1.6× to 1.0×
        hillock_zone = 20.0

        seg_len = min(length, rng.uniform(15, 30))
        remaining = length
        cx, cy = x0, y0
        dist_from_start = 0.0

        while remaining > 5:
            seg = min(seg_len, remaining)
            # Slight random curvature
            angle += rng.normal(0, 0.15)
            nx = cx + seg * np.cos(angle)
            ny = cy + seg * np.sin(angle)

            # Clip to world bounds
            nx = np.clip(nx, 2, self.width - 2)
            ny = np.clip(ny, 2, self.height - 2)

            # Continuous taper: combine smooth distance decay + hillock cone
            taper = float(np.exp(-dist_from_start / tau_taper))
            base_w = max(distal_floor, proximal_width * taper)
            # Add hillock-cone bump for primary dendrites: starts at +60% then
            # decays linearly to zero over hillock_zone
            if depth == 0 and dist_from_start < hillock_zone:
                cone_bump = 0.6 * (1.0 - dist_from_start / hillock_zone)
                base_w *= 1.0 + cone_bump

            # Subtle varicosities: random thickness modulation ±15%
            seg_width = max(distal_floor, base_w * rng.uniform(0.85, 1.15))
            neuron["segments"].append(
                (cx, cy, nx, ny, seg_width, True))
            remaining -= seg
            dist_from_start += seg

            # Branch?
            if remaining > 15 and rng.random() < branch_prob:
                neuron["branch_points"].append((nx, ny))
                branch_angle = angle + rng.choice([-1, 1]) * rng.uniform(0.3, 1.3)
                # Daughter branch starts at 0.7× current local width (Rall-like)
                daughter_proximal = base_w * 0.7
                self._grow_dendrite(
                    neuron, nx, ny, branch_angle,
                    length=remaining * rng.uniform(0.4, 0.7),
                    width=daughter_proximal,
                    branch_prob=branch_prob * 0.7,
                    depth=depth + 1, max_depth=max_depth, rng=rng,
                    proximal_width=daughter_proximal)

            cx, cy = nx, ny

    def _grow_axon(self, neuron, x0, y0, angle, length, rng,
                   soma_r=None):
        """Grow a thin axon with en passant varicosities (bouton swellings).

        Axons originate from the axon hillock — a slight cone-shaped
        thickening at the soma surface that tapers to normal axon width
        over the first ~15 world px.
        """
        # Start from soma surface
        if soma_r is not None:
            x0 = x0 + soma_r * np.cos(angle)
            y0 = y0 + soma_r * np.sin(angle)
        cx, cy = x0, y0
        remaining = length
        width = 2.0 if soma_r else 1.2  # hillock starts wider
        varicosity_interval = rng.uniform(12, 25)  # world px between boutons
        dist_since_varicosity = 0

        dist_from_start = 0.0
        hillock_zone = 15.0  # world px for axon hillock taper

        while remaining > 5:
            seg = min(rng.uniform(20, 40), remaining)
            angle += rng.normal(0, 0.2)  # more wandering than dendrites
            nx = cx + seg * np.cos(angle)
            ny = cy + seg * np.sin(angle)
            nx = np.clip(nx, 2, self.width - 2)
            ny = np.clip(ny, 2, self.height - 2)

            neuron["segments"].append(
                (cx, cy, nx, ny, width, False))  # is_dendrite=False

            # Track distance for varicosity placement
            dist_since_varicosity += seg
            if dist_since_varicosity >= varicosity_interval:
                if "varicosities" not in neuron:
                    neuron["varicosities"] = []
                neuron["varicosities"].append((nx, ny))
                dist_since_varicosity = 0
                varicosity_interval = rng.uniform(12, 25)

            remaining -= seg
            dist_from_start += seg
            cx, cy = nx, ny

            # Axon hillock taper: quickly narrow from 2.0 to normal 1.2
            if dist_from_start < hillock_zone and width > 1.2:
                width = max(1.2, width * 0.85)
            # Normal axon doesn't taper further

    def _generate_spines(self, rng):
        """Generate dendritic spines along dendrite segments.

        Real neurons have 1-10 spines per 10µm of dendrite. Spines are
        tiny protrusions (0.5-2µm) perpendicular to the shaft, with
        mushroom, thin, or stubby morphology. Visible at 40x/100x in
        both phase contrast and MAP2 fluorescence.
        """
        self.spines = []  # list of (x, y, head_r, type) in world coords

        # v4: walk the curved polyline so spines sit perpendicular to the
        # local tangent of the visible dendrite curve, not the straight
        # skeleton.
        for ni, neuron in enumerate(self.neurons):
            for si, (x0, y0, x1, y1, w, is_dend) in enumerate(neuron["segments"]):
                if not is_dend:
                    continue
                seg_len = np.hypot(x1 - x0, y1 - y0)
                if seg_len < 3:
                    continue
                # Spine density: ~0.5-1.0 per world px of dendrite
                n_spines = rng.poisson(max(1, seg_len * 0.6))
                for _ in range(n_spines):
                    t = rng.uniform(0.05, 0.95)
                    sx, sy, tx, ty = self._sample_curved_segment(ni, si, t)
                    # Perpendicular to local tangent
                    perp_x, perp_y = -ty, tx
                    off = rng.choice([-1, 1]) * rng.uniform(1.0, 2.5)
                    sx = sx + perp_x * off
                    sy = sy + perp_y * off
                    # Spine head radius (0.3-0.8 world px)
                    head_r = rng.uniform(0.3, 0.8)
                    stype = rng.choice(["mushroom", "thin", "stubby"],
                                       p=[0.3, 0.5, 0.2])
                    self.spines.append((sx, sy, head_r, stype))

    def _generate_puncta(self, rng):
        """Generate synaptic puncta along dendrites + somatic puncta.

        Real synaptophysin IF in mature cortical/hippocampal cultures
        (DIV14-21) shows dense puncta decorating dendrites at roughly
        0.2-0.7 puncta/µm, plus a halo of perisomatic terminals on cell
        bodies (axosomatic synapses).

        **Apparent puncta size in fluorescence imaging:** Real synaptic
        vesicle clusters are 200-500 nm by EM, but appear as 0.4-4 µm
        spots after diffraction broadening (Imaris/Oxford Instruments
        synapse-quantification guide). Crucially, even the *dimmest*
        physically-real punctum still occupies a PSF-wide footprint —
        a tiny dim disc is unrealistic. We therefore couple `size_factor`
        to brightness only weakly: dim puncta are slightly *larger* on
        average (smaller vesicle pool, but same diffraction floor) so
        their summed photon counts stay above shot noise.

        **Brightness floor:** raised from 40 → 70. Below ~70 grayscale
        the rendered punctum sinks into the shot-noise + diffuse-haze
        floor (~10-15 grayscale at viewport) and becomes physically
        undetectable. Counting such "puncta" in the ground truth
        artificially caps detector recall (Intellicount eNeuro 2017
        notes ML detectors top out at SNR-limited recall regardless of
        method). Truncating the lognormal tail at 70 represents the
        biologically-real population that an experimenter would count.

        Refs: Fletcher et al. J Neurosci 1991 (synapsin/synaptophysin
        distribution in cultured hippocampal neurons), SynPAnal PLOS ONE
        2014, Intellicount eNeuro 2017 (puncta quantification
        methodology + detection-limit considerations), Imaris Oxford
        Instruments synapse analysis guide (apparent puncta size).
        """
        self.puncta = []  # list of (x, y, brightness, size_factor)

        # Density target: ~0.25 puncta per world px ≈ 0.25/µm at 10x
        # (one punctum every ~4 world px of dendrite)
        # v3: increased transverse jitter 1.0 → 2.5 (perpendicular to shaft).
        # Real synaptic puncta sit at axon-dendrite contacts which scatter
        # off-shaft when an axon crosses obliquely. Pure-line "beads on
        # string" rendering was the dominant cheap-fakes signal at 100x.
        # v4: walk the curved polyline so puncta sit perpendicular to the
        # local tangent of the visible dendrite curve, not the straight
        # skeleton. The anisotropic jitter convention is preserved.
        for ni, neuron in enumerate(self.neurons):
            for si, (x0, y0, x1, y1, w, is_dendrite) in enumerate(neuron["segments"]):
                if not is_dendrite:
                    continue
                seg_len = np.hypot(x1 - x0, y1 - y0)
                if seg_len < 1e-6:
                    continue
                n_puncta = rng.poisson(seg_len / 4.0)
                for _ in range(n_puncta):
                    t = rng.uniform(0, 1)
                    cx, cy, tx, ty = self._sample_curved_segment(ni, si, t)
                    # Anisotropic jitter: perpendicular >> along-tangent
                    perp_x, perp_y = -ty, tx
                    perp_off = rng.normal(0, 2.5)
                    along_off = rng.normal(0, 0.8)
                    px = cx + perp_off * perp_x + along_off * tx
                    py = cy + perp_off * perp_y + along_off * ty
                    # Wide brightness distribution (vesicle pool variability).
                    # Floor raised 40→70 — below this, puncta sink into shot
                    # noise + haze floor and are physically undetectable.
                    brightness = float(np.clip(
                        rng.lognormal(np.log(115), 0.50), 70, 250))
                    # Couple size weakly to brightness: dim puncta keep a
                    # PSF-wide footprint (diffraction floor), bright puncta
                    # vary normally. Maps brightness 70→size_factor ~+0.10
                    # boost so dim puncta get r≥3 internal px after rounding.
                    base_size = rng.uniform(0.85, 1.4)
                    dim_boost = max(0.0, (110 - brightness) / 110.0) * 0.3
                    size_factor = base_size + dim_boost
                    self.puncta.append((px, py, brightness, size_factor))

        # Perisomatic puncta: axosomatic synapses ring the soma at ~1 punctum
        # per 4 world px of soma circumference. Same floor + size coupling.
        for neuron in self.neurons:
            sx, sy = neuron["soma_x"], neuron["soma_y"]
            sr = neuron["soma_r"]
            circumference = 2 * np.pi * sr
            n_peri = rng.poisson(circumference / 4.0)
            for _ in range(n_peri):
                a = rng.uniform(0, 2 * np.pi)
                # Puncta sit just outside soma surface (presynaptic boutons
                # apposed to postsynaptic plasma membrane)
                r_off = sr + rng.uniform(0.5, 2.5)
                px = sx + r_off * np.cos(a)
                py = sy + r_off * np.sin(a)
                brightness = float(np.clip(rng.lognormal(np.log(145), 0.40),
                                           80, 250))
                base_size = rng.uniform(0.95, 1.5)
                dim_boost = max(0.0, (130 - brightness) / 130.0) * 0.3
                size_factor = base_size + dim_boost
                self.puncta.append((px, py, brightness, size_factor))

    # ── Curved-path generation (v4 realism) ──

    def _build_curved_paths(self):
        """Build a smoothly-curving polyline for each neurite segment.

        Each ``segments`` entry is (x0, y0, x1, y1, width, is_dend) and was
        rendered prior to v4 as a single straight ``cv2.line`` between
        endpoints. At 40x/100x mag (4-8 internal-px per world-px) a 22 px
        median segment becomes an 88-176-camera-px straight run with sharp
        ~10° kinks at every connection — visibly machine-drawn.

        Real cortical dendrites/axons curve smoothly along their length
        (microtubule cytoskeleton + membrane tension produce continuous
        bends with curvature radius ~30-100 µm; Bray 1979, Vannini 2018).
        We model this by sub-dividing each segment into N≈8 sub-points
        and perturbing each sub-point perpendicular to the segment axis
        with a 1D random walk of σ ~0.6 world px. This gives:

          - smooth visible curvature at all magnifications
          - each segment's endpoints unchanged → length GT preserved
          - kink at branch_points → reduced (because both sides curve)

        ``self._curved_paths`` is a list parallel to the flattened
        segments-across-all-neurons; each entry is an (M, 2) float array
        of world-px polyline points. Renderers iterate self.neurons →
        segments and look up by ``self._segment_idx[(neuron_idx, seg_idx)]``.

        Width perturbation: also generate a per-sub-point width array
        modulating the segment width with low-frequency noise (varicosity
        beading). Range ±15% over ~3 sub-points — gives the natural
        beaded appearance of fine processes.
        """
        rng = np.random.default_rng(self._seed + 4242)
        self._curved_paths = []     # list of (pts, widths, is_dend) per segment
        self._segment_idx = {}      # (neuron_idx, seg_idx_in_neuron) → flat idx

        flat_idx = 0
        for ni, neuron in enumerate(self.neurons):
            for si, (x0, y0, x1, y1, w, is_dend) in enumerate(neuron["segments"]):
                seg_len = float(np.hypot(x1 - x0, y1 - y0))
                if seg_len < 1e-3:
                    pts = np.array([[x0, y0], [x1, y1]], dtype=np.float32)
                    widths = np.array([w, w], dtype=np.float32)
                else:
                    # Sub-divide every ~3 world px so the curvature samples
                    # densely; clamped to 4-12 sub-segments per segment.
                    n_sub = int(np.clip(seg_len / 3.0, 4, 12))
                    ts = np.linspace(0.0, 1.0, n_sub + 1)
                    base_x = x0 + ts * (x1 - x0)
                    base_y = y0 + ts * (y1 - y0)
                    # Perpendicular unit vector
                    px = -(y1 - y0) / seg_len
                    py = (x1 - x0) / seg_len
                    # 1D random walk perpendicular: cumulative gaussian
                    # steps, then anchor the endpoints to zero offset by
                    # subtracting a linear ramp (Brownian-bridge construction).
                    # Larger sigma for dendrites than axons — dendrites are
                    # mechanically thicker and bend on a longer length scale,
                    # but in dissociated culture both processes show clear
                    # micro-curvature.
                    sigma_step = 0.45 if is_dend else 0.30
                    walk = rng.normal(0.0, sigma_step, size=n_sub + 1)
                    walk[0] = 0.0
                    walk = np.cumsum(walk)
                    # Brownian bridge: subtract linear ramp so endpoints land
                    # exactly on the original (x0,y0)→(x1,y1) anchors. This
                    # preserves segment length GT and branch_point continuity.
                    walk -= walk[-1] * ts
                    pts = np.stack([base_x + px * walk, base_y + py * walk],
                                   axis=-1).astype(np.float32)
                    # Per-sub-point width modulation: low-frequency noise
                    # produces visible varicosities/beading along the shaft.
                    # Convolve white noise with a small kernel for smoothness.
                    raw = rng.normal(0.0, 1.0, size=n_sub + 1)
                    # 3-tap moving average smooths the width profile
                    kernel = np.array([0.25, 0.5, 0.25])
                    pad = np.concatenate([[raw[0]], raw, [raw[-1]]])
                    smooth = np.convolve(pad, kernel, mode="valid")
                    widths = (w * (1.0 + 0.15 * smooth)).astype(np.float32)
                    widths = np.maximum(widths, 0.6)  # distal floor
                self._curved_paths.append((pts, widths, is_dend))
                self._segment_idx[(ni, si)] = flat_idx
                flat_idx += 1

    def _curved_pts_internal(self, neuron_idx, seg_idx_in_neuron):
        """Return curved polyline points scaled to internal pixel grid."""
        flat_idx = self._segment_idx[(neuron_idx, seg_idx_in_neuron)]
        pts, widths, is_dend = self._curved_paths[flat_idx]
        s = self.internal_scale
        scaled = (pts * s).astype(np.int32).reshape(-1, 1, 2)
        return scaled, widths, is_dend

    def _sample_curved_segment(self, neuron_idx, seg_idx_in_neuron, t):
        """Sample (x, y, tangent_x, tangent_y) at fractional position t∈[0,1]
        along the curved polyline, in world-px coordinates.

        Used by _generate_spines and _generate_puncta so protrusions/puncta
        sit on the actual rendered curve rather than the straight skeleton.
        Returns the local tangent unit vector for perpendicular jitter.
        """
        flat_idx = self._segment_idx[(neuron_idx, seg_idx_in_neuron)]
        pts, _, _ = self._curved_paths[flat_idx]
        if len(pts) < 2:
            return float(pts[0, 0]), float(pts[0, 1]), 1.0, 0.0
        # Find which sub-segment t lands in (uniform parametrisation by index)
        n_sub = len(pts) - 1
        u = np.clip(t, 0.0, 1.0) * n_sub
        i = int(np.floor(u))
        if i >= n_sub:
            i = n_sub - 1
        frac = u - i
        p0 = pts[i]
        p1 = pts[i + 1]
        x = float(p0[0] + frac * (p1[0] - p0[0]))
        y = float(p0[1] + frac * (p1[1] - p0[1]))
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        norm = np.hypot(dx, dy) + 1e-9
        return x, y, dx / norm, dy / norm

    def _draw_curved_neurite(self, img, neuron_idx, seg_idx_in_neuron,
                              base_thickness, color, taper_thickness=False):
        """Draw a curved neurite segment as a smoothly varying polyline.

        Uses ``cv2.polylines`` for a single uniform-thickness draw, OR
        if ``taper_thickness=True`` draws each sub-segment with its own
        thickness from the per-sub-point width profile (creates visible
        varicosities/beading).
        """
        flat_idx = self._segment_idx[(neuron_idx, seg_idx_in_neuron)]
        pts, widths, _ = self._curved_paths[flat_idx]
        s = self.internal_scale
        scaled = (pts * s).astype(np.int32)
        if not taper_thickness or len(scaled) < 3:
            cv2.polylines(img, [scaled.reshape(-1, 1, 2)], False,
                          float(color), int(max(1, base_thickness)),
                          cv2.LINE_AA)
            return
        # Per-sub-segment varying thickness — draw as overlapping line segments.
        # Each sub-segment uses the average of its endpoint widths.
        for i in range(len(scaled) - 1):
            avg_w = 0.5 * (widths[i] + widths[i + 1])
            t = max(1, int(round(avg_w * s * (base_thickness / max(widths[0] * s, 1.0)))))
            cv2.line(img, tuple(scaled[i]), tuple(scaled[i + 1]),
                     float(color), t, cv2.LINE_AA)

    # ── Rendering ──

    def _render_for_mode(self, mode):
        if mode == 0:
            return self._bf_full
        elif mode == 1:
            full = self._map2_full
            if self._calcium_enabled and self._ca_base_dim < 1.0:
                full = (full.astype(np.float32) * self._ca_base_dim).astype(np.uint8)
            if self._calcium_enabled and np.any(self._ca_levels > 0.05):
                full = self._overlay_calcium(full)
            return full
        elif mode == 2:
            return self._syn_full
        elif mode in self._extra_channels:
            ch = self._extra_channels[mode]
            if ch.get("image") is not None:
                return ch["image"]
            elif ch.get("render_fn"):
                return ch["render_fn"]()
            return self._bf_full
        return self._bf_full

    def _handle_mask(self, mask):
        """Map SLM mask to world coordinates and apply ChR2 stimulation."""
        if np.any(mask):
            self._slm_mask = self._map_slm_to_world(mask)
        else:
            self._slm_mask = None
        # SLM optogenetic stimulation (ChR2) — observation-coupled effect.
        if self._slm_mask is not None and self._calcium_enabled:
            self._apply_slm_stimulation()

    def _auto_step_tick(self):
        """Auto-step only when calcium is enabled."""
        if self.auto_step and self._calcium_enabled:
            self._snap_counter_auto += 1
            if self._snap_counter_auto >= self.snaps_per_step:
                self._snap_counter_auto = 0
                self.step()

    def _apply_exposure(self, viewport, exposure, intensity):
        """Neuron backend skips exposure scaling."""
        return viewport

    def _overlay_calcium(self, base_map2):
        """Add calcium transient glow to MAP2 image (non-destructive).

        GCaMP is cytoplasmic — excluded from the nucleus. Active neurons
        show a soft cytoplasmic flash (with a darker nuclear hole) plus
        calcium that propagates along proximal dendrite paths with
        distance-dependent attenuation. This matches real GCaMP6f imaging
        where back-propagating APs produce visible dendritic calcium
        signals (Chen 2013, Tian 2009).

        v3: replaced the hard-edged uniform-fill soma mask with a smooth
        radial cytoplasmic profile. Real GCaMP soma flashes have a
        soft bright corona that decreases gradually toward the membrane
        edge — a hard disc with sharp ring read as a CGI sticker.
        """
        s = self.internal_scale
        img = base_map2.astype(np.float32)

        for i, neuron in enumerate(self.neurons):
            level = self._ca_levels[i]
            if level < 0.05:
                continue

            sx = int(round(self._sf(neuron["soma_x"])))
            sy = int(round(self._sf(neuron["soma_y"])))
            sr = int(round(self._sf(neuron["soma_r"])))

            added = self._ca_peak * level

            # ── Soma flash: smooth cytoplasmic blush with nuclear hole ──
            glow_r = sr + max(2, int(3 * s))
            y0 = max(0, sy - glow_r)
            y1 = min(self._ih, sy + glow_r + 1)
            x0 = max(0, sx - glow_r)
            x1 = min(self._iw, sx + glow_r + 1)
            if y1 > y0 and x1 > x0:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                dist_sq = (xx - sx) ** 2 + (yy - sy) ** 2
                # Smooth radial profile: 100% at r=0.5*sr, falls to 0 at r=sr
                # → matches real cytoplasmic GCaMP signal which is brightest
                # in mid-cytoplasm and dims toward both nucleus and membrane.
                glow_patch = np.zeros_like(dist_sq, dtype=np.float32)
                soma_mask = dist_sq <= sr ** 2
                # Cosine-shaped corona: bright in cytoplasm ring, soft edges
                r_norm = np.sqrt(dist_sq[soma_mask].astype(np.float32)) / max(sr, 1)
                # peak at r/sr ≈ 0.55 (mid-cytoplasm), low at 0 and 1
                corona = np.exp(-((r_norm - 0.55) ** 2) / (2 * 0.27 ** 2))
                glow_patch[soma_mask] = added * corona
                # Soft cytoplasmic haze just outside membrane (membrane glow)
                outer = (dist_sq > sr ** 2) & (dist_sq < (sr * 1.4) ** 2)
                if outer.any():
                    falloff = np.exp(-(dist_sq[outer] - sr ** 2) / (2 * (sr * 0.4) ** 2 + 1))
                    glow_patch[outer] = added * 0.25 * falloff
                img[y0:y1, x0:x1] += glow_patch

            # ── Dendritic calcium propagation ──
            # Back-propagating APs spread calcium into proximal dendrites.
            # Intensity attenuates exponentially with path distance from soma.
            soma_wx = neuron["soma_x"]
            soma_wy = neuron["soma_y"]
            decay_length = 60.0  # world px — calcium fades over ~60px

            for si, (x0s, y0s, x1s, y1s, w, is_dend) in enumerate(neuron["segments"]):
                if not is_dend:
                    continue
                # Distance of segment midpoint from soma
                mid_x = (x0s + x1s) / 2
                mid_y = (y0s + y1s) / 2
                dist = np.hypot(mid_x - soma_wx, mid_y - soma_wy)
                atten = np.exp(-dist / decay_length)
                if atten < 0.05:
                    continue
                seg_bright = added * atten * 0.7  # 70% of soma intensity
                thickness = max(2, int(w * 1.3 * s))
                # v4: GCaMP propagation also follows the curved polyline.
                scaled, _, _ = self._curved_pts_internal(i, si)
                cv2.polylines(img, [scaled], False,
                              float(seg_bright), thickness, cv2.LINE_AA)

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_brightfield(self):
        """Render phase contrast at internal resolution.

        Real phase contrast of cultured neurons shows:
        - Dark somata (phase-dense) with bright halo ring
        - Lighter nuclear region inside dark soma (shade-off)
        - Tiny dark nucleolus dot inside nuclear region
        - Dark processes with subtle bright edge halos
        - Faint flat glial patches in background
        - Small dark debris particles scattered across field
        """
        s = self.internal_scale
        lt = max(1, s // 2)
        rng = np.random.default_rng(self._seed + 777)
        img = np.full((self._ih, self._iw), 175, dtype=np.float32)

        # ── Faint glial cell patches (astrocytes under neurons) ──
        n_glia = rng.integers(3, 8)
        for _ in range(n_glia):
            gx = rng.integers(20 * s, self._iw - 20 * s)
            gy = rng.integers(20 * s, self._ih - 20 * s)
            gr = rng.integers(15 * s, 40 * s)
            # Irregular elliptical shape
            axes = (int(gr * rng.uniform(0.6, 1.0)),
                    int(gr * rng.uniform(0.6, 1.0)))
            angle = rng.uniform(0, 360)
            cv2.ellipse(img, (int(gx), int(gy)), axes, angle,
                        0, 360, 168.0, -1, cv2.LINE_AA)

        # ── Debris particles ──
        n_debris = rng.integers(20, 50)
        for _ in range(n_debris):
            dx = rng.integers(0, self._iw)
            dy = rng.integers(0, self._ih)
            dr = rng.integers(1, max(2, s))
            cv2.circle(img, (int(dx), int(dy)), dr, 130.0, -1)

        # ── Neurite processes with phase contrast halos ──
        # v4: draw the smoothly-curved polyline cached in
        # self._curved_paths instead of a single straight cv2.line.
        for ni, neuron in enumerate(self.neurons):
            for si, (x0, y0, x1, y1, w, is_dend) in enumerate(neuron["segments"]):
                scaled, _, _ = self._curved_pts_internal(ni, si)
                thickness = max(lt, int(w * s))
                halo_t = thickness + max(2, s)
                # Bright halo edges (draw wider bright line first)
                cv2.polylines(img, [scaled], False, 195.0,
                              halo_t, cv2.LINE_AA)
                # Dark process core
                dark = 130.0 if is_dend else 148.0
                cv2.polylines(img, [scaled], False, float(dark),
                              thickness, cv2.LINE_AA)

        # ── Axon varicosities: small dark swellings (en passant boutons) ──
        for neuron in self.neurons:
            for (vx, vy) in neuron.get("varicosities", []):
                ix, iy = self._s(vx), self._s(vy)
                vr = max(2, int(1.5 * s))
                if 0 <= ix < self._iw and 0 <= iy < self._ih:
                    cv2.circle(img, (ix, iy), vr + max(1, s // 2),
                               192.0, -1, cv2.LINE_AA)  # halo
                    cv2.circle(img, (ix, iy), vr,
                               135.0, -1, cv2.LINE_AA)  # dark bouton

        # ── Dendritic spines: tiny dark dots with halo at high magnification ──
        for (sx, sy, head_r, stype) in self.spines:
            ix, iy = self._s(sx), self._s(sy)
            ir = max(1, int(round(head_r * s)))
            if 0 <= ix < self._iw and 0 <= iy < self._ih:
                # Bright halo around spine head
                cv2.circle(img, (ix, iy), ir + max(1, s // 2), 190.0,
                           -1, cv2.LINE_AA)
                # Dark spine head (phase-dense)
                cv2.circle(img, (ix, iy), ir, 120.0, -1, cv2.LINE_AA)

        # ── Soma rendering with proper phase contrast ──
        for ni, neuron in enumerate(self.neurons):
            sx, sy = neuron["soma_x"], neuron["soma_y"]
            sr = neuron["soma_r"]
            isx = int(round(sx * s))
            isy = int(round(sy * s))
            isr = max(1, int(round(sr * s)))
            soma_rng = np.random.default_rng(self._seed + 3000 + ni)
            is_pyramidal = neuron["type"] == "pyramidal"

            if is_pyramidal and "apical_angle" in neuron:
                # Pear-shaped soma for pyramidal neurons
                apical = neuron["apical_angle"]
                contour = self._pear_contour(sx, sy, sr, apical)
                # Bright halo (draw enlarged contour)
                halo_contour = self._pear_contour(
                    sx, sy, sr + 1.5, apical)
                cv2.polylines(img, [halo_contour], True, 210.0,
                              max(2, int(1.2 * s)), cv2.LINE_AA)
                # Dark cytoplasm fill
                cv2.fillPoly(img, [contour], 85.0, cv2.LINE_AA)
                # Organellar texture
                mask_y0 = max(0, isy - isr - s)
                mask_y1 = min(self._ih, isy + isr + s + 1)
                mask_x0 = max(0, isx - isr - s)
                mask_x1 = min(self._iw, isx + isr + s + 1)
                if mask_y1 > mask_y0 and mask_x1 > mask_x0:
                    ph, pw = mask_y1 - mask_y0, mask_x1 - mask_x0
                    sm = np.zeros((ph, pw), dtype=np.uint8)
                    shifted = contour.copy()
                    shifted[:, 0] -= mask_x0
                    shifted[:, 1] -= mask_y0
                    cv2.fillPoly(sm, [shifted], 255)
                    soma_px = sm > 0
                    noise = soma_rng.normal(0, 3.5, (ph, pw)).astype(np.float32)
                    noise = cv2.GaussianBlur(noise, (0, 0), 0.6 * s)
                    img[mask_y0:mask_y1, mask_x0:mask_x1][soma_px] += noise[soma_px]
            else:
                # Elliptical soma for stellate/bipolar
                ecc = soma_rng.uniform(0.85, 1.0)
                angle = soma_rng.uniform(0, 360)
                axes_a = isr
                axes_b = max(1, int(isr * ecc))
                # Bright halo ring
                halo_a = axes_a + max(2, int(1.5 * s))
                halo_b = axes_b + max(2, int(1.5 * s))
                halo_w = max(2, int(1.2 * s))
                cv2.ellipse(img, (isx, isy), (halo_a, halo_b), angle,
                            0, 360, 210.0, halo_w, cv2.LINE_AA)
                # Dark cytoplasm fill
                cv2.ellipse(img, (isx, isy), (axes_a, axes_b), angle,
                            0, 360, 85.0, -1, cv2.LINE_AA)
                # Organellar texture
                mask_y0 = max(0, isy - isr - 1)
                mask_y1 = min(self._ih, isy + isr + 2)
                mask_x0 = max(0, isx - isr - 1)
                mask_x1 = min(self._iw, isx + isr + 2)
                if mask_y1 > mask_y0 and mask_x1 > mask_x0:
                    ph, pw = mask_y1 - mask_y0, mask_x1 - mask_x0
                    sm = np.zeros((ph, pw), dtype=np.uint8)
                    cv2.ellipse(sm, (isx - mask_x0, isy - mask_y0),
                                (axes_a, axes_b), angle, 0, 360, 255, -1)
                    soma_px = sm > 0
                    noise = soma_rng.normal(0, 3.5, (ph, pw)).astype(np.float32)
                    noise = cv2.GaussianBlur(noise, (0, 0), 0.6 * s)
                    img[mask_y0:mask_y1, mask_x0:mask_x1][soma_px] += noise[soma_px]

            # Nuclear region and nucleolus (same for all types)
            nuc_r = max(1, int(sr * s * 0.55))
            cv2.circle(img, (isx, isy), nuc_r, 105.0, -1, cv2.LINE_AA)

            nucl_r = max(1, int(sr * s * 0.15))
            nucl_off = max(1, int(nuc_r * 0.25))
            nucl_angle = soma_rng.uniform(0, 2 * np.pi)
            nucl_dx = int(nucl_off * np.cos(nucl_angle))
            nucl_dy = int(nucl_off * np.sin(nucl_angle))
            cv2.circle(img, (isx + nucl_dx, isy + nucl_dy),
                       nucl_r, 55.0, -1, cv2.LINE_AA)

            # v3: organelle inclusions (mitochondria, lipid droplets) in
            # the perinuclear cytoplasm. Real phase-contrast neuron somata
            # show 3-7 small darker dots scattered between the nucleus
            # and membrane — phase-dense organelles. Without these the
            # soma reads as a smooth grey disc with a pasted-on nucleus.
            n_organelles = soma_rng.integers(3, 8)
            for _ in range(n_organelles):
                # Place in cytoplasm ring: between nuc_r and 0.92*sr*s
                org_r_min = nuc_r + max(1, int(0.05 * sr * s))
                org_r_max = max(org_r_min + 1, int(0.92 * sr * s))
                org_dist = soma_rng.uniform(org_r_min, org_r_max)
                org_angle = soma_rng.uniform(0, 2 * np.pi)
                ox = int(isx + org_dist * np.cos(org_angle))
                oy = int(isy + org_dist * np.sin(org_angle))
                # Small dark dot (1-2 internal-px radius)
                org_size = max(1, int(soma_rng.uniform(0.6, 1.6) * (s // 2 or 1)))
                # Mitochondria are slightly darker than cytoplasm (~70 vs 85)
                org_intensity = soma_rng.uniform(60, 78)
                cv2.circle(img, (ox, oy), org_size, float(org_intensity),
                           -1, cv2.LINE_AA)

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_map2(self):
        """Render MAP2 immunostaining at internal resolution.

        MAP2 is a dendritic marker: bright soma + dendrites, dim axons.
        Proximal dendrites brighter than distal (MAP2 accumulates near soma).
        Branch points show bright hotspots (microtubule intersections).
        Faint out-of-focus haze from processes in other Z-planes.
        """
        s = self.internal_scale
        lt = max(1, s // 2)
        img = np.zeros((self._ih, self._iw), dtype=np.float32)

        img += 4.0

        for ni, neuron in enumerate(self.neurons):
            sx, sy = self._sf(neuron["soma_x"]), self._sf(neuron["soma_y"])
            sr = self._sf(neuron["soma_r"])
            isx, isy = int(round(sx)), int(round(sy))

            for si, (x0, y0, x1, y1, w, is_dend) in enumerate(neuron["segments"]):
                # v4: render the smoothly-curved polyline (cached) instead
                # of a straight cv2.line — eliminates piecewise-linear
                # appearance at 40x/100x.
                scaled, _, _ = self._curved_pts_internal(ni, si)
                if is_dend:
                    thickness = max(lt, int(w * 1.2 * s))
                    # Proximal-distal gradient: brighter near soma
                    midx = (x0 + x1) / 2
                    midy = (y0 + y1) / 2
                    dist = np.hypot(midx - neuron["soma_x"],
                                    midy - neuron["soma_y"])
                    prox_frac = max(0.15, 1.0 - dist / 120.0)
                    brightness = (140.0 + 60.0 * min(w / 2.5, 1.0)) * prox_frac
                    cv2.polylines(img, [scaled], False, float(brightness),
                                  thickness, cv2.LINE_AA)
                else:
                    thickness = max(lt, int(w * 0.8 * s))
                    cv2.polylines(img, [scaled], False, 20.0,
                                  thickness, cv2.LINE_AA)

            # Soma: bright fill with dark nuclear hole (MAP2 is cytoplasmic)
            is_pyramidal = neuron["type"] == "pyramidal"
            if is_pyramidal and "apical_angle" in neuron:
                contour = self._pear_contour(
                    neuron["soma_x"], neuron["soma_y"],
                    neuron["soma_r"], neuron["apical_angle"])
                cv2.fillPoly(img, [contour], 190.0, cv2.LINE_AA)
            else:
                cv2.circle(img, (isx, isy),
                           max(1, int(round(sr))), 190.0, -1)
            # Dark nuclear hole (MAP2 is excluded from nucleus)
            nuc_r = max(1, int(sr * 0.5))
            cv2.circle(img, (isx, isy), nuc_r, 35.0, -1)

            # Branch point hotspots — modest local enrichment of MAP2-bound
            # microtubules at branch nodes. Real IF shows a subtle bump,
            # not a bright dot, so keep brightness close to the local shaft.
            for bx, by in neuron["branch_points"]:
                bp_x, bp_y = self._s(bx), self._s(by)
                bp_r = max(2, int(1.8 * s))
                cv2.circle(img, (bp_x, bp_y), bp_r, 175.0, -1, cv2.LINE_AA)

        # ── Dendritic spines: bright dots along dendrites ──
        for (sx, sy, head_r, stype) in self.spines:
            ix, iy = self._s(sx), self._s(sy)
            ir = max(1, int(round(head_r * s)))
            if 0 <= ix < self._iw and 0 <= iy < self._ih:
                brightness = 160.0 if stype == "mushroom" else 110.0
                cv2.circle(img, (ix, iy), ir, brightness, -1, cv2.LINE_AA)

        # Dead cell debris: faint dim remnants (common in culture).
        # Real dying neurons lose MAP2 staining as microtubules depolymerise;
        # remnants appear as small dim circles or diffuse blobs, not bright
        # punched-out discs.
        rng_debris = np.random.default_rng(self._seed + 888)
        n_dead = rng_debris.integers(2, 5)
        for _ in range(n_dead):
            dx = rng_debris.integers(10 * s, self._iw - 10 * s)
            dy = rng_debris.integers(10 * s, self._ih - 10 * s)
            dr = rng_debris.integers(2 * s, 4 * s)
            # Soft, low-contrast — not bright pyknotic UFOs
            brightness = rng_debris.uniform(20, 55)
            cv2.circle(img, (int(dx), int(dy)), int(dr),
                       brightness, -1, cv2.LINE_AA)

        # Out-of-focus haze from neuropil in other Z-planes
        haze = cv2.GaussianBlur(img, (0, 0), 6.0 * s)
        img = np.clip(img + haze * 0.20, 0, 255)

        # Subtle autofluorescence background texture (culture substrate)
        rng_bg = np.random.default_rng(self._seed + 777)
        bg_noise = rng_bg.normal(0, 2.0, size=img.shape).astype(np.float32)
        bg_noise = cv2.GaussianBlur(bg_noise, (0, 0), 3.0 * s)
        img = np.clip(img + bg_noise, 0, 255)

        return img.astype(np.uint8)

    def _render_synaptophysin(self):
        """Render synaptophysin immunofluorescence at internal resolution.

        Real synaptophysin IF in mature cortical/hippocampal cultures shows:
          - Dense punctate decoration of all dendritic processes (~0.25
            puncta/µm = roughly continuous bead-on-string pattern).
          - Perisomatic ring of axosomatic puncta apposed to cell bodies.
          - Bright en passant boutons along axons.
          - Faint diffuse "neuropil" background from out-of-focus puncta
            in other Z-planes.
          - Very dim cytoplasmic shadow of the dendrite shaft itself
            (synaptic vesicle precursors transiting through dendrites
            give a faint trace, not pure black).
        """
        s = self.internal_scale
        lt = max(1, s // 2)
        img = np.zeros((self._ih, self._iw), dtype=np.float32)

        # v3: raise diffuse pedestal from 3 → 12. Real synaptophysin IF on
        # dissociated DIV14 cultures shows a soft autofluorescence "wash" —
        # 97% of pixels were sub-5 grayscale before, leaving puncta floating
        # on punched-out black. Adding a 12-grayscale pedestal puts the
        # background at the "barely-visible neuropil" level you see in
        # Fletcher 1991 J Neurosci and SynPAnal 2014 reference panels.
        img += 12.0

        # Faint dendrite shaft trace (very dim — synaptic vesicle transport).
        # v4: use the curved polyline so the shaft trace follows the same
        # micro-curvature visible in MAP2 / phase-contrast.
        for ni, neuron in enumerate(self.neurons):
            for si, (x0, y0, x1, y1, w, is_dend) in enumerate(neuron["segments"]):
                if is_dend:
                    scaled, _, _ = self._curved_pts_internal(ni, si)
                    cv2.polylines(img, [scaled], False, 14.0,
                                  lt, cv2.LINE_AA)

        # Punctate decoration. Each punctum is sub-resolution: rendered as
        # a small filled disc; PSF blur in the optical pipeline diffraction-
        # limits it to ~1 camera-px-wide bright spots after downsample.
        for entry in self.puncta:
            # Backwards-compat shim if anyone constructed 3-tuples
            if len(entry) == 3:
                px, py, brightness = entry
                size_factor = 1.0
            else:
                px, py, brightness, size_factor = entry
            x, y = self._s(px), self._s(py)
            if 0 <= x < self._iw and 0 <= y < self._ih:
                # Radius in internal px: real synaptophysin puncta appear
                # 0.4-1 µm wide after diffraction broadening (Imaris/Oxford
                # synapse-quant guide). Bumped 0.7→0.85 + min radius
                # 1→2 so even smallest puncta get r≥3 internal px →
                # survive downsample without losing too much energy.
                # Combined with the dim-puncta size_factor boost in
                # _generate_puncta, this keeps the dim 1/3 of the
                # population visibly above background.
                r = max(2, int(round(size_factor * 0.85 * s)))
                cv2.circle(img, (x, y), r, float(brightness), -1, cv2.LINE_AA)

        # Axon varicosities: bright en passant boutons (densely vesicled —
        # often the brightest puncta in the field).
        for neuron in self.neurons:
            for (vx, vy) in neuron.get("varicosities", []):
                ix, iy = self._s(vx), self._s(vy)
                vr = max(2, int(1.2 * s))
                if 0 <= ix < self._iw and 0 <= iy < self._ih:
                    cv2.circle(img, (ix, iy), vr, 215.0, -1, cv2.LINE_AA)

        # Diffuse out-of-focus "neuropil" background from puncta in other
        # Z-planes. Scaled down (0.18→0.10) and broadened (4σ→6σ) so the
        # haze is a flatter pedestal — locally bright haze patches were
        # previously swallowing dim puncta and tanking detector recall.
        haze = cv2.GaussianBlur(img, (0, 0), 6.0 * s)
        img = np.clip(img + haze * 0.10, 0, 255)

        # v3: scattered out-of-focus puncta from neighbouring Z-planes.
        # Real wide-field synaptophysin IF shows ~5-15 dim diffuse blobs
        # per FOV from synapses 2-5 μm above/below the focal plane. Render
        # these as broad low-amplitude Gaussian-blurred dots (NOT in puncta
        # ground truth) so the field stops reading as "vacuum between
        # in-focus puncta".
        oof_rng = np.random.default_rng(self._seed + 779)
        n_oof = oof_rng.integers(8, 18)
        oof_layer = np.zeros_like(img)
        for _ in range(n_oof):
            ox = oof_rng.integers(0, self._iw)
            oy = oof_rng.integers(0, self._ih)
            # Out-of-focus blob: broad low-intensity Gaussian
            r = oof_rng.integers(3 * s, 8 * s)
            amp = oof_rng.uniform(20, 45)
            cv2.circle(oof_layer, (int(ox), int(oy)), int(r), float(amp), -1)
        oof_layer = cv2.GaussianBlur(oof_layer, (0, 0), 2.5 * s)
        img = np.clip(img + oof_layer, 0, 255)

        # Subtle autofluorescence noise floor — bumped 1.2→2.5 so the
        # background pedestal has visible grain rather than reading as
        # a flat printed colour.
        rng_bg = np.random.default_rng(self._seed + 778)
        bg_noise = rng_bg.normal(0, 2.5, size=img.shape).astype(np.float32)
        bg_noise = cv2.GaussianBlur(bg_noise, (0, 0), 2.0 * s)
        img = np.clip(img + bg_noise, 0, 255)

        return img.astype(np.uint8)

    def enable_calcium_activity(self, frequency=0.08, decay_rate=0.45,
                                peak_intensity=220, spread_radius=25,
                                base_dim=0.30):
        """Enable GCaMP-like calcium transients (visible in MAP2 channel).

        Each neuron fires independently with Poisson probability per step.
        Firing produces a bright calcium flash at the soma that decays
        exponentially over subsequent steps and spreads into proximal dendrites.

        Parameters:
            frequency: probability that an idle neuron fires per step
            decay_rate: exponential decay per step. v3 default 0.45 gives
                ~1.2-step half-life ≈ 120 ms, closer to real GCaMP6f
                decay tau ~140-200 ms (Chen 2013). Old 0.25 default
                gave ~3-step half-life (300 ms) which read as too slow.
            peak_intensity: max added brightness at soma on firing (0-255)
            spread_radius: how far calcium glow extends from soma (world px)
            base_dim: dim the MAP2 baseline by this factor (0-1). Lower values
                model resting GCaMP (dim baseline → high dynamic range for
                transients). v3 default 0.30 (was 0.15) gives a ~30 grayscale
                resting baseline that still leaves dendrite morphology
                visible while preserving the 3-5x peak ΔF/F. Real GCaMP6f
                resting baseline is detectable, not pure black.
        """
        self._calcium_enabled = True
        self._ca_frequency = frequency
        self._ca_decay = decay_rate
        self._ca_peak = peak_intensity
        self._ca_spread = spread_radius
        self._ca_base_dim = max(0.05, min(1.0, base_dim))
        self._ca_levels = np.zeros(self.n_neurons, dtype=np.float64)
        self._ca_time = 0
        self._ca_fire_log = []
        self._ca_rng = np.random.default_rng(self._seed + 5000)

    def enable_synaptic_connections(self, connection_prob=0.3, max_distance=200,
                                       weight=0.6, delay=1,
                                       inhibitory_fraction=0.0,
                                       refractory=3.0):
        """Enable synaptic connectivity between neurons.

        Creates a distance-dependent random connectivity graph. When a
        presynaptic neuron fires, connected postsynaptic neurons receive
        a calcium boost after a configurable delay. Strong enough weights
        trigger propagation; weaker weights increase firing probability.

        A refractory period prevents re-firing: after firing, a neuron
        cannot be synaptically activated again until refractory steps
        have passed. This prevents infinite cycling in recurrent networks.
        ChR2 stimulation bypasses the refractory period (direct ion channel).

        Args:
            connection_prob: Probability of connection between neuron pairs
                             within max_distance. At 0.3, ~30% of in-range
                             pairs connect.
            max_distance: Maximum distance (world px) for possible connections.
            weight: Calcium boost delivered to postsynaptic neuron (0-1).
                    At 0.6, a single input triggers firing (threshold ~0.15).
                    At 0.3, needs ~2 concurrent inputs to trigger.
            delay: Steps of delay before signal arrives (models axonal
                   conduction). At delay=1, propagation takes 1 step per synapse.
            inhibitory_fraction: Fraction of connections that are inhibitory
                                 (negative weight, reduces calcium). Default 0.
            refractory: Steps after firing before neuron can fire synaptically
                        again. Models the biological refractory period. Default 3.
        """
        self._synaptic_refractory = refractory
        self._synaptic_enabled = True
        self._synaptic_delay = max(0, delay)
        self._synaptic_adj = {i: [] for i in range(self.n_neurons)}
        self._synaptic_queue = []

        conn_rng = np.random.default_rng(self._seed + 9000)

        for i in range(self.n_neurons):
            si = self.neurons[i]
            for j in range(self.n_neurons):
                if i == j:
                    continue
                sj = self.neurons[j]
                dist = np.hypot(si["soma_x"] - sj["soma_x"],
                                si["soma_y"] - sj["soma_y"])
                if dist > max_distance:
                    continue
                # Distance-weighted probability (closer = more likely)
                dist_factor = 1.0 - (dist / max_distance) ** 2
                if conn_rng.random() < connection_prob * dist_factor:
                    w = weight
                    if inhibitory_fraction > 0 and conn_rng.random() < inhibitory_fraction:
                        w = -weight * 0.5  # inhibitory weaker than excitatory
                    self._synaptic_adj[i].append((j, w))

        # Count connections for ground truth
        total = sum(len(v) for v in self._synaptic_adj.values())
        self._n_synapses = total

    def get_connectivity_ground_truth(self):
        """Return connectivity graph for ground truth.

        Returns dict with adjacency list and connection statistics.
        """
        if not self._synaptic_enabled:
            return {"enabled": False}

        adj = {}
        for pre, posts in self._synaptic_adj.items():
            if posts:
                adj[pre] = [(post, round(w, 2)) for post, w in posts]

        return {
            "enabled": True,
            "n_neurons": self.n_neurons,
            "n_synapses": self._n_synapses,
            "delay_steps": self._synaptic_delay,
            "adjacency": adj,
        }

    def apply_drug(self, drug_name, onset_rate=None):
        """Apply a neuroactive drug that modifies calcium activity."""
        drug_name = drug_name.lower()
        if drug_name not in self._drug_profiles:
            raise ValueError(f"Unknown drug: {drug_name}. "
                             f"Available: {list(self._drug_profiles.keys())}")
        self._drug_active = True
        self._drug_name = drug_name
        self._drug_washing_out = False
        if onset_rate is not None:
            self._drug_profiles[drug_name]["onset_rate"] = onset_rate

    def remove_drug(self, washout_rate=None):
        """Remove drug (washout)."""
        if not self._drug_active:
            return
        self._drug_washing_out = True
        if washout_rate is not None and self._drug_name:
            self._drug_profiles[self._drug_name]["washout_rate"] = washout_rate

    def _update_drug_effect(self, dt: float = 1.0):
        """Update drug effect level (gradual onset/washout, dt-scaled)."""
        if not self._drug_active:
            return
        profile = self._drug_profiles[self._drug_name]
        if self._drug_washing_out:
            self._drug_effect -= profile["washout_rate"] * dt
            if self._drug_effect <= 0:
                self._drug_effect = 0.0
                self._drug_active = False
                self._drug_name = None
                self._drug_washing_out = False
        else:
            target = profile["target_effect"]
            self._drug_effect += profile["onset_rate"] * (target - self._drug_effect) * dt

    def _temp_rate_factor(self) -> float:
        """Temperature-dependent rate factor for neural dynamics.

        Q10 ~ 2.5 for ion channel kinetics and synaptic transmission.
        Optimal at 37°C. Cold slows firing, heat accelerates then denatures.
        """
        temp = self._get_temperature()
        if temp < 10:
            return 0.05
        factor = 2.5 ** ((temp - 37) / 10.0)
        if temp > 42:
            factor *= max(0.05, 1.0 - (temp - 42) * 0.3)
        return factor

    # ── SLM optogenetics (ChR2) ──

    def _apply_slm_stimulation(self):
        """ChR2 optogenetic stimulation: illuminated neurons fire.

        Blue light activates channelrhodopsin-2 → depolarization → calcium
        transient. ChR2 directly opens cation channels, bypassing the
        refractory period — illuminated neurons maintain high calcium.
        """
        if self._slm_mask is None or not self._calcium_enabled:
            return

        for i in range(self.n_neurons):
            n = self.neurons[i]
            sx = int(n["soma_x"])
            sy = int(n["soma_y"])
            if (0 <= sx < self.width and 0 <= sy < self.height
                    and self._slm_mask[sy, sx]):
                # ChR2 forces depolarization — bypasses refractory period
                was_low = self._ca_levels[i] < 0.5
                if was_low:
                    self._ca_fire_log.append((self._ca_time, i))
                self._ca_levels[i] = 1.0
                self._ca_last_fire[i] = self._ca_time  # record fire time
                # Propagate through synapses
                if was_low and self._synaptic_enabled:
                    for (post, w) in self._synaptic_adj.get(i, []):
                        delivery_t = self._ca_time + self._synaptic_delay
                        self._synaptic_queue.append((delivery_t, post, w))

    def step(self, dt: float = 1.0):
        """Advance dynamics by one timestep."""
        # Z-drift (mechanical — not temperature-dependent)
        self._accumulate_z_drift(dt)

        if not self._calcium_enabled:
            return

        temp_factor = self._temp_rate_factor()

        self._ca_time += dt
        self._update_drug_effect(dt)

        # Decay existing calcium levels (dt-scaled exponential, faster at higher temp)
        effective_decay = min(1.0, self._ca_decay * temp_factor)
        self._ca_levels *= (1.0 - effective_decay) ** dt

        # Compute effective firing probability (drug + temperature modulated, dt-scaled)
        base_freq = self._ca_frequency * temp_factor
        if self._drug_active and self._drug_name:
            profile = self._drug_profiles[self._drug_name]
            mult = profile["firing_mult"]
            eff_freq = base_freq * (1.0 + (mult - 1.0) * self._drug_effect)
            eff_freq = max(0.0, min(1.0, eff_freq))
        else:
            eff_freq = min(1.0, base_freq)  # clamp to valid probability

        # Process synaptic queue: deliver delayed inputs
        if self._synaptic_enabled:
            pending = []
            for (fire_t, post_idx, w) in self._synaptic_queue:
                if self._ca_time >= fire_t:
                    # Check refractory period — skip if neuron fired recently
                    time_since_fire = self._ca_time - self._ca_last_fire[post_idx]
                    if time_since_fire <= self._synaptic_refractory:
                        continue  # neuron is refractory, discard input
                    self._ca_levels[post_idx] = np.clip(
                        self._ca_levels[post_idx] + w, 0.0, 1.0)
                    if self._ca_levels[post_idx] >= self._synaptic_fire_threshold:
                        # Synaptic input strong enough to fire
                        self._ca_levels[post_idx] = 1.0
                        self._ca_last_fire[post_idx] = self._ca_time
                        self._ca_fire_log.append((self._ca_time, post_idx))
                        # Propagate further (chain reaction)
                        for (post2, w2) in self._synaptic_adj.get(post_idx, []):
                            delivery_t = self._ca_time + self._synaptic_delay
                            pending.append((delivery_t, post2, w2))
                else:
                    pending.append((fire_t, post_idx, w))
            self._synaptic_queue = pending

        # Fire idle neurons with Poisson probability (dt-scaled)
        fire_prob = min(1.0, eff_freq * dt)
        for i in range(self.n_neurons):
            if self._ca_levels[i] < 0.15:  # only fire if calcium is low
                time_since_fire = self._ca_time - self._ca_last_fire[i]
                if time_since_fire < self._synaptic_refractory:
                    continue  # still in refractory period
                if self._ca_rng.random() < fire_prob:
                    self._ca_levels[i] = 1.0
                    self._ca_last_fire[i] = self._ca_time
                    self._ca_fire_log.append((self._ca_time, i))
                    # Queue synaptic outputs
                    if self._synaptic_enabled:
                        for (post, w) in self._synaptic_adj.get(i, []):
                            delivery_t = self._ca_time + self._synaptic_delay
                            self._synaptic_queue.append((delivery_t, post, w))

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — same as step() (SLM is snap-coupled)."""
        self.step(dt)

    # ── Extra channels ──

    def add_channel(self, mode_id, name, led, filt, render_fn):
        """Register an extra fluorescence channel."""
        self._extra_channels[mode_id] = {
            "name": name, "led": led, "filter": filt,
            "render_fn": render_fn, "image": None,
        }

    # ── Ground truth ──

    def get_ground_truth(self):
        """Return ground truth for grading."""
        neuron_data = []
        total_length = 0.0
        total_branches = 0
        total_puncta = len(self.puncta)

        for neuron in self.neurons:
            # Total neurite length
            n_length = sum(
                np.hypot(x1 - x0, y1 - y0)
                for (x0, y0, x1, y1, w, is_d) in neuron["segments"]
            )
            n_dend_length = sum(
                np.hypot(x1 - x0, y1 - y0)
                for (x0, y0, x1, y1, w, is_d) in neuron["segments"] if is_d
            )
            n_branches = len(neuron["branch_points"])
            total_length += n_length
            total_branches += n_branches

            neuron_data.append({
                "type": neuron["type"],
                "soma_x": round(neuron["soma_x"], 1),
                "soma_y": round(neuron["soma_y"], 1),
                "soma_r": round(neuron["soma_r"], 1),
                "total_neurite_length": round(n_length, 1),
                "dendrite_length": round(n_dend_length, 1),
                "n_branch_points": n_branches,
                "n_segments": len(neuron["segments"]),
            })

        total_spines = len(self.spines)
        total_varicosities = sum(len(n.get("varicosities", []))
                                 for n in self.neurons)

        gt = {
            "n_neurons": self.n_neurons,
            "neurons": neuron_data,
            "total_neurite_length": round(total_length, 1),
            "total_branch_points": total_branches,
            "total_puncta": total_puncta,
            "total_spines": total_spines,
            "total_varicosities": total_varicosities,
            "type_counts": {
                "pyramidal": sum(1 for n in self.neurons if n["type"] == "pyramidal"),
                "stellate": sum(1 for n in self.neurons if n["type"] == "stellate"),
                "bipolar": sum(1 for n in self.neurons if n["type"] == "bipolar"),
            },
        }

        if self._calcium_enabled:
            gt["calcium"] = {
                "time": self._ca_time,
                "levels": [round(float(v), 3) for v in self._ca_levels],
                "n_active": int(np.sum(self._ca_levels > 0.15)),
                "total_fires": len(self._ca_fire_log),
                "fire_log": self._ca_fire_log[-50:],  # last 50 events
            }

        if self._drug_active:
            profile = self._drug_profiles[self._drug_name]
            gt["drug"] = {
                "name": self._drug_name,
                "effect": round(self._drug_effect, 3),
                "firing_mult": profile["firing_mult"],
                "washing_out": self._drug_washing_out,
            }

        return gt
