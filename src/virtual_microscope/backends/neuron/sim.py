"""
NeuronSim — Cultured neuron simulation backend.

Simulates dissociated primary cortical neurons growing on a coverslip (DIV 10–14).
Neurons have organic pyramidal/multipolar/bipolar somata with conical dendritic
roots, smoothly curving branching dendritic arbors, long winding axons with en
passant varicosities, dendritic spines, and presynaptic puncta.

Cell types:
  - Pyramidal: large tear-drop/triangular soma, long apical dendrite + basal
    arbor, long winding axon with collaterals
  - Stellate: medium multipolar soma, organic branching dendrite arbor, axon
  - Bipolar: smaller spindle soma, two opposing branching processes, axon

Channels:
  - mode 0 (brightfield): Phase contrast — 3D refractile somata with luminous
    phase halos derived from unified thickness gradients, pale shade-off nuclei
    & dark nucleoli, tapering sinuous dendrites, and a delicate background
    axon/neurite mesh
  - mode 1 (nucleus): MAP2-GFP immunostaining (cytoplasmic/dendritic marker,
    bright somata with dark nuclear exclusion holes, smoothly tapering curved
    dendrites, widefield glow)
  - mode 2 (membrane): Synaptophysin puncta (crisp diffraction-limited
    presynaptic boutons clustering along curved dendrites and perisomatic borders)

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
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


def _fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for float32 2D arrays; near-constant cost for any sigma.

    Larger kernels are computed on a power-of-two downsampled copy and
    bilinearly interpolated back (a smooth blur has no high-frequency loss).
    """
    if sigma <= 0.3:
        return img
    if sigma < 2.2:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << max(1, int(np.log2(sigma / 1.5)))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _wrap_angle(a: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle difference to [-pi, pi]."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class NeuronSim(SimBase):
    """Cultured primary cortical neuron simulation with organic morphology."""

    continuous = True
    wellplate_expand_world: int = 1024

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
                ("TagGFP2(483/506)", "BLUE"): 1,
                ("mScarlet3(569/592)", "GREEN"): 2,
            },
        )

        self.n_neurons = n_neurons
        self._seed = seed

        # Override DOF table entry for 20x
        self._dof_table[20] = 3.0

        # Optical pipelines per channel.
        # Fluorescence channels (1, 2) get a fluorite-grade chromatic config.
        # Shot + read sCMOS noise is applied via fast Gaussian-approximated
        # sensor noise in _apply_pipeline() (bypassing slow per-pixel rng.poisson
        # while preserving all PSF, chromatic, vignette, modality, STED, AO,
        # and photobleaching behavior).
        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }

        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.35, noise={},
                vignette=0.06, rng_seed=seed + 600),
            1: OpticalPipeline(
                psf_sigma=0.50, noise={},
                vignette=0.08, chromatic=chromatic_fl, rng_seed=seed + 601),
            2: OpticalPipeline(
                psf_sigma=0.40, noise={},
                vignette=0.08, chromatic=chromatic_fl, rng_seed=seed + 602),
        }

        # Fast per-channel sCMOS sensor noise RNGs (deterministic)
        self._cam_rng = {
            0: np.random.default_rng(seed + 1600),
            1: np.random.default_rng(seed + 1601),
            2: np.random.default_rng(seed + 1602),
        }
        self._cam_noise_params = {
            # (read_std, photon_k, offset)
            0: (1.1, 0.12, 0.0),
            1: (1.4, 0.24, 1.5),
            2: (1.3, 0.26, 1.2),
        }

        # Modality profiles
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
                "channels_allowed": ["mScarlet3(569/592)"],
            },
        })

        self._rng = np.random.default_rng(seed)

        # Build organic neuron arbors, smooth Catmull-Rom splines, background
        # neuropil mesh, spines, and synaptic puncta.
        self._generate_neurons(neuron_types)

        # Pre-render all static channels at internal resolution
        self._tx_scale = max(1, min(self.internal_scale, 2))
        self._tx_opd_full = None
        self._tx_abs_full = None
        self._tx_scat_full = None
        self._bf_full = self._render_brightfield()
        self._map2_full = self._render_map2()
        self._syn_full = self._render_synaptophysin()

        # Modular rig optics declarations (TransmittedOpticsEngine + FPbase spectral mixing)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("map2_gcamp", 1, "EGFP"),
            SampleFluorophore("synaptophysin", 2, "mScarlet3"),
        ]

        # Pre-render cached dimmed MAP2 base (updated lazily when calcium enabled)
        self._map2_dimmed_cache = None
        self._map2_dimmed_factor = None

        # Calcium activity (opt-in)
        self._calcium_enabled = False
        self._ca_base_dim = 1.0
        self._ca_levels = np.zeros(self.n_neurons, dtype=np.float64)
        self._ca_time = 0
        self._ca_fire_log = []

        # Synaptic connectivity (opt-in via enable_synaptic_connections)
        self._synaptic_enabled = False
        self._synaptic_adj = {}
        self._synaptic_delay = 0
        self._synaptic_queue = []
        self._synaptic_fire_threshold = 0.5
        self._synaptic_refractory = 5.0
        self._ca_last_fire = np.full(self.n_neurons, -100.0)

        # SLM optogenetics (ChR2: light -> neuron depolarization -> calcium)
        self._slm_mask = None
        self._snap_counter_auto = 0

        # Drug response
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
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

    # ── Soma geometry helpers ──

    def _pear_contour(self, cx, cy, r, apical_angle, n_pts=48):
        """Generate a pear-shaped contour for pyramidal neuron soma.

        Preserved for backwards compatibility; internal rendering uses the
        richer organic ``_soma_contour`` method.
        """
        s = self.internal_scale
        angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        modulation = 1.0 - 0.2 * np.cos(angles - apical_angle)
        rx = r * s * modulation
        ry = r * s * 0.92 * modulation
        pts = np.stack([
            cx * s + rx * np.cos(angles),
            cy * s + ry * np.sin(angles),
        ], axis=-1).astype(np.int32)
        return pts

    def _soma_contour_world(self, neuron, scale_r: float = 1.0, n_pts: int = 72) -> np.ndarray:
        """Organic pyramidal / multipolar / bipolar soma outline in world px.

        Produces softly rounded tear-drop / pear / triangular / oval somata
        with gentle concave pull-outs along each primary dendrite exit angle
        (avoiding both rigid circles and spiky stars).
        """
        sx = neuron["soma_x"]
        sy = neuron["soma_y"]
        sr = neuron["soma_r"] * scale_r
        ntype = neuron["type"]
        angles = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)

        if ntype == "pyramidal":
            ap = neuron.get("apical_angle", -np.pi / 2.0)
            da = angles - ap
            # Soft tear-drop / rounded triangle: plump basal body tapering
            # smoothly toward the apical root
            mod = (1.0
                   + 0.16 * np.cos(da)
                   - 0.06 * np.cos(2.0 * da)
                   + 0.08 * np.cos(3.0 * da))
        elif ntype == "bipolar":
            ax = neuron.get("bipolar_angle", 0.0)
            da = angles - ax
            # Plump fusiform spindle
            mod = 0.88 + 0.26 * np.cos(2.0 * da)
        else:
            # Stellate / multipolar: gently irregular rounded body
            p2 = neuron.get("shape_phase2", 0.0)
            p3 = neuron.get("shape_phase3", 1.0)
            mod = (1.0
                   + 0.09 * np.cos(2.0 * angles + p2)
                   + 0.07 * np.cos(3.0 * angles + p3))

        # Subtle broad conical pull-outs toward primary dendrites (organic
        # webbed fillets without spiky star points)
        for (p_ang, p_width) in neuron.get("primary_angles", []):
            dtheta = _wrap_angle(angles - p_ang)
            pull = min(0.30, 0.08 + 0.065 * p_width)
            sigma_ang = 0.46 if p_width >= 2.8 else 0.40
            mod = mod + pull * np.exp(-0.5 * (dtheta / sigma_ang) ** 2)

        r = sr * mod
        pts = np.stack([sx + r * np.cos(angles),
                        sy + r * np.sin(angles)], axis=-1).astype(np.float32)
        return pts

    def _soma_contour(self, neuron, scale_r: float = 1.0, n_pts: int = 72) -> np.ndarray:
        """Organic soma outline in internal pixel coordinates (int32)."""
        pts = self._soma_contour_world(neuron, scale_r=scale_r, n_pts=n_pts)
        return np.rint(pts * self.internal_scale).astype(np.int32)

    def _nucleus_contour(self, neuron, scale_r: float = 1.0, n_pts: int = 40) -> np.ndarray:
        """Slightly irregular oval nucleus contour in internal pixels."""
        s = self.internal_scale
        ncx, ncy = neuron["nuc_x"], neuron["nuc_y"]
        nr = neuron["nuc_r"] * scale_r
        ecc = neuron["nuc_ecc"]
        rot = neuron["nuc_rot"]
        p2 = neuron.get("shape_phase2", 0.0)
        angles = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
        wobble = 1.0 + 0.035 * np.cos(3.0 * angles + p2)
        lx = nr * wobble * np.cos(angles)
        ly = nr * ecc * wobble * np.sin(angles)
        cr, sr_rot = np.cos(rot), np.sin(rot)
        wx = ncx + lx * cr - ly * sr_rot
        wy = ncy + lx * sr_rot + ly * cr
        return np.rint(np.stack([wx * s, wy * s], axis=-1)).astype(np.int32)

    # ── Morphology generation ──

    def _generate_neurons(self, neuron_types=None):
        """Generate cultured cortical neurons with organic branching arbors."""
        rng = self._rng
        margin = min(56, max(24, int(self.width * 0.11)))

        self.neurons = []
        positions = []
        target_min_dist = max(
            52.0,
            min(105.0, self.width / (np.sqrt(max(self.n_neurons, 1)) * 1.55)),
        )

        # Jittered stratified candidate cells so somata span the culture dish
        # naturally without leaving half the FOV bare or reading as a grid.
        n_grid = max(1, int(np.ceil(np.sqrt(max(self.n_neurons, 1)))))
        cells = [(gx, gy) for gy in range(n_grid) for gx in range(n_grid)]
        rng.shuffle(cells)
        cell_w = (self.width - 2 * margin) / n_grid
        cell_h = (self.height - 2 * margin) / n_grid

        for i in range(self.n_neurons):
            placed = False
            if i < len(cells):
                gx, gy = cells[i]
                for _ in range(40):
                    x = margin + (gx + rng.uniform(0.10, 0.90)) * cell_w
                    y = margin + (gy + rng.uniform(0.10, 0.90)) * cell_h
                    if all(np.hypot(x - px, y - py) >= target_min_dist
                           for px, py in positions):
                        positions.append((float(x), float(y)))
                        placed = True
                        break
            if not placed:
                for attempt in range(200):
                    md = target_min_dist * (0.72 if attempt > 120 else 1.0)
                    x = rng.uniform(margin, self.width - margin)
                    y = rng.uniform(margin, self.height - margin)
                    if all(np.hypot(x - px, y - py) >= md
                           for px, py in positions):
                        positions.append((float(x), float(y)))
                        placed = True
                        break
            if not placed:
                x = rng.uniform(margin, self.width - margin)
                y = rng.uniform(margin, self.height - margin)
                positions.append((float(x), float(y)))

        type_options = ["pyramidal", "stellate", "bipolar"]
        type_weights = [0.55, 0.30, 0.15]

        for i, (sx, sy) in enumerate(positions):
            if neuron_types and i < len(neuron_types):
                ntype = neuron_types[i]
            else:
                u = float(rng.random())
                if u < type_weights[0]:
                    ntype = type_options[0]
                elif u < type_weights[0] + type_weights[1]:
                    ntype = type_options[1]
                else:
                    ntype = type_options[2]

            neuron = self._build_neuron(sx, sy, ntype, rng)
            self.neurons.append(neuron)

        # Build smooth C1-continuous Catmull-Rom splines BEFORE soma fields & spines/puncta
        self._build_curved_paths()

        # Build unified smooth-union 3D soma + conical dendritic hillock SDF fields
        # (ensures pixel-exact concave pyramidal/teardrop/multipolar silhouettes across
        # phase-contrast, GFP/MAP2, GCaMP6f calcium flashes, and perisomatic puncta)
        self._build_soma_fields()

        # Generate delicate background neurite mesh from off-field neighbors
        self._generate_bg_neurites(rng)

        # Generate dendritic spines along curved dendrites
        self._generate_spines(rng)

        # Generate synaptic puncta along curved dendrites + organic soma contours
        self._generate_puncta(rng)

        # Initialize live bidirectional axonal/dendritic transport vesicles
        self._init_transport_vesicles(rng)

    def _init_transport_vesicles(self, rng):
        """Populate ~55 bidirectional axonal/dendritic transport puncta along neurite splines."""
        self._transport_tracks: list[tuple[np.ndarray, np.ndarray, float]] = []
        self._transport_vesicles: list[dict] = []
        self._vesicle_time = 0.0

        # Assemble contiguous world-coordinate spline tracks from neuron chains
        for ni, neuron in enumerate(self.neurons):
            for chain in neuron.get("chains", []):
                if len(chain) < 2:
                    continue
                pts_parts = []
                for si in chain:
                    flat_idx = self._segment_idx[(ni, si)]
                    pts_c, _, _ = self._curved_paths[flat_idx]
                    pts_parts.append(pts_c if not pts_parts else pts_c[1:])
                pts_all = np.vstack(pts_parts).astype(np.float32)
                if len(pts_all) < 3:
                    continue
                diffs = np.diff(pts_all, axis=0)
                seg_l = np.hypot(diffs[:, 0], diffs[:, 1])
                cum = np.concatenate([[0.0], np.cumsum(seg_l)]).astype(np.float32)
                total_l = float(cum[-1])
                if total_l >= 28.0:
                    self._transport_tracks.append((pts_all, cum, total_l))

        if not self._transport_tracks:
            return

        n_ves = min(68, max(32, len(self._transport_tracks) * 2))
        for _ in range(n_ves):
            ti = int(rng.integers(0, len(self._transport_tracks)))
            _, _, total_l = self._transport_tracks[ti]
            direction = 1.0 if rng.random() < 0.5 else -1.0
            speed = float(rng.uniform(2.8, 7.5)) * direction
            self._transport_vesicles.append({
                "track": ti,
                "s": float(rng.uniform(0.0, total_l)),
                "v": speed,
                "r": float(rng.uniform(0.75, 1.35)),
                "bright": bool(rng.random() < 0.42),
                "amp": float(rng.uniform(0.65, 1.0)),
                "pause_t": 0.0,
            })

    def _build_neuron(self, sx, sy, ntype, rng):
        """Build a single cortical neuron with soma, sinuous dendrites, and axon."""
        neuron = {
            "type": ntype,
            "soma_x": float(sx),
            "soma_y": float(sy),
            "segments": [],       # list of (x0,y0,x1,y1,width,is_dendrite)
            "branch_points": [],
            "varicosities": [],
            "primary_angles": [], # list of (angle, root_width)
            "chains": [],         # contiguous segment-index chains for splines
            "seg_w0": [],         # start width per segment
            "seg_dist": [],       # path distance from soma at segment start
            "shape_phase2": float(rng.uniform(0, 2 * np.pi)),
            "shape_phase3": float(rng.uniform(0, 2 * np.pi)),
            # Realistic cell-to-cell expression and subtle Z-focus spread
            "expr_map2": float(np.clip(np.exp(rng.normal(0.0, 0.24)), 0.56, 1.28)),
            "expr_phase": float(rng.uniform(0.90, 1.12)),
        }

        if ntype == "pyramidal":
            soma_r = float(rng.uniform(10.0, 12.8))
            neuron["soma_r"] = soma_r
            apical_angle = float(rng.uniform(0, 2 * np.pi))
            neuron["apical_angle"] = apical_angle

            # Apical dendrite: prominent conical trunk, oblique branches + tuft
            ap_w = float(rng.uniform(2.6, 3.3))
            neuron["primary_angles"].append((apical_angle, ap_w))
            self._grow_dendrite(
                neuron, sx, sy, apical_angle,
                length=float(rng.uniform(165, 255)), width=ap_w,
                branch_prob=0.35, depth=0, max_depth=4, rng=rng,
                soma_r=soma_r, is_apical=True,
            )

            # Basal dendrites: 3-5 organically distributed across basal ~215° arc
            n_basal = int(rng.integers(3, 6))
            basal_center = apical_angle + np.pi
            arc = np.deg2rad(215.0)
            base_offsets = np.linspace(-arc * 0.5, arc * 0.5, n_basal)
            for j in range(n_basal):
                angle = float(basal_center + base_offsets[j] + rng.uniform(-0.26, 0.26))
                bw = float(rng.uniform(1.7, 2.3))
                neuron["primary_angles"].append((angle, bw))
                self._grow_dendrite(
                    neuron, sx, sy, angle,
                    length=float(rng.uniform(105, 190)), width=bw,
                    branch_prob=0.31, depth=0, max_depth=3, rng=rng,
                    soma_r=soma_r,
                )

            # Long thin winding axon from basal hemisphere with fine collaterals
            axon_angle = float(basal_center + rng.normal(0, 0.50))
            self._grow_axon(
                neuron, sx, sy, axon_angle,
                length=float(rng.uniform(240, 400)), rng=rng,
                soma_r=soma_r, allow_collaterals=True,
            )

            # Nucleus sits slightly toward the wider basal half of pyramidal soma
            nuc_shift = soma_r * 0.10
            neuron["nuc_x"] = float(sx - nuc_shift * np.cos(apical_angle))
            neuron["nuc_y"] = float(sy - nuc_shift * np.sin(apical_angle))
            neuron["nuc_r"] = float(soma_r * rng.uniform(0.46, 0.54))
            neuron["nuc_ecc"] = float(rng.uniform(0.78, 0.90))
            neuron["nuc_rot"] = float(apical_angle + rng.normal(0, 0.22))

        elif ntype == "stellate":
            soma_r = float(rng.uniform(8.8, 11.4))
            neuron["soma_r"] = soma_r
            n_dend = int(rng.integers(4, 7))
            base_ang = float(rng.uniform(0, 2 * np.pi))
            raw_gaps = rng.uniform(0.55, 1.45, size=n_dend)
            raw_gaps = raw_gaps / raw_gaps.sum() * (2.0 * np.pi)
            angles = base_ang + np.cumsum(raw_gaps)
            for angle in angles:
                dw = float(rng.uniform(1.7, 2.3))
                neuron["primary_angles"].append((float(angle), dw))
                self._grow_dendrite(
                    neuron, sx, sy, float(angle),
                    length=float(rng.uniform(110, 195)), width=dw,
                    branch_prob=0.30, depth=0, max_depth=3, rng=rng,
                    soma_r=soma_r,
                )

            axon_angle = float(rng.uniform(0, 2 * np.pi))
            self._grow_axon(
                neuron, sx, sy, axon_angle,
                length=float(rng.uniform(200, 340)), rng=rng,
                soma_r=soma_r, allow_collaterals=True,
            )

            neuron["nuc_x"] = float(sx + rng.normal(0, soma_r * 0.05))
            neuron["nuc_y"] = float(sy + rng.normal(0, soma_r * 0.05))
            neuron["nuc_r"] = float(soma_r * rng.uniform(0.47, 0.55))
            neuron["nuc_ecc"] = float(rng.uniform(0.80, 0.92))
            neuron["nuc_rot"] = float(rng.uniform(0, np.pi))

        else:  # bipolar
            soma_r = float(rng.uniform(8.0, 10.4))
            neuron["soma_r"] = soma_r
            angle1 = float(rng.uniform(0, np.pi))
            neuron["bipolar_angle"] = angle1
            angle2 = float(angle1 + np.pi + rng.normal(0, 0.20))

            for ang in (angle1, angle2):
                dw = float(rng.uniform(1.8, 2.4))
                neuron["primary_angles"].append((ang, dw))
                self._grow_dendrite(
                    neuron, sx, sy, ang,
                    length=float(rng.uniform(125, 220)), width=dw,
                    branch_prob=0.28, depth=0, max_depth=3, rng=rng,
                    soma_r=soma_r,
                )
            if rng.random() < 0.45:
                ang3 = float(angle1 + (1.0 if rng.random() < 0.5 else -1.0) * rng.uniform(1.1, 1.9))
                dw3 = float(rng.uniform(1.4, 1.9))
                neuron["primary_angles"].append((ang3, dw3))
                self._grow_dendrite(
                    neuron, sx, sy, ang3,
                    length=float(rng.uniform(65, 125)), width=dw3,
                    branch_prob=0.22, depth=0, max_depth=2, rng=rng,
                    soma_r=soma_r,
                )

            axon_angle = float(angle1 + np.pi / 2.0 + rng.normal(0, 0.4))
            self._grow_axon(
                neuron, sx, sy, axon_angle,
                length=float(rng.uniform(160, 280)), rng=rng,
                soma_r=soma_r, allow_collaterals=True,
            )

            neuron["nuc_x"] = float(sx + rng.normal(0, soma_r * 0.04))
            neuron["nuc_y"] = float(sy + rng.normal(0, soma_r * 0.04))
            neuron["nuc_r"] = float(soma_r * rng.uniform(0.46, 0.54))
            neuron["nuc_ecc"] = float(rng.uniform(0.66, 0.80))
            neuron["nuc_rot"] = float(angle1)

        # 1-2 small dark nucleoli inside the nucleus
        n_nucl = int(rng.integers(1, 3))
        neuron["nucleoli"] = [
            (float(rng.uniform(0, 2 * np.pi)),
             float(rng.uniform(0.14, 0.38)),
             float(rng.uniform(0.16, 0.24)))
            for _ in range(n_nucl)
        ]

        return neuron

    def _grow_dendrite(self, neuron, x0, y0, angle, length, width,
                       branch_prob, depth, max_depth, rng,
                       soma_r=None, proximal_width=None,
                       start_dist: float = 0.0, is_apical: bool = False):
        """Recursively grow a gracefully meandering dendrite with conical root
        and Rall-like acute Y-bifurcations.
        """
        if depth > max_depth or length < 10.0:
            return

        # Primary dendrites originate inside the soma so their conical root
        # merges continuously into the unified soma thickness dome.
        if depth == 0 and soma_r is not None:
            x0 = x0 + 0.55 * soma_r * np.cos(angle)
            y0 = y0 + 0.55 * soma_r * np.sin(angle)

        if proximal_width is None:
            proximal_width = width

        tau_taper = 110.0 if is_apical else 90.0
        distal_floor = 0.52
        hillock_zone = 22.0

        remaining = float(length)
        cx, cy = float(x0), float(y0)
        dist_local = 0.0
        dist_total = float(start_dist)

        # Damped persistent curvature: graceful sweeping S-curves without
        # curling into unrealistic 180° fishhooks
        kappa = float(rng.normal(0.0, 0.008))
        curv_sigma = 0.011 if depth == 0 else 0.015
        max_kappa = 0.028 if depth == 0 else 0.038

        chain_indices = []
        local_w_mult = 1.0

        def _width_at(d_loc: float) -> float:
            taper = float(np.exp(-d_loc / tau_taper))
            bw = max(distal_floor, proximal_width * local_w_mult * taper)
            if depth == 0 and d_loc < hillock_zone:
                flare = 0.95 * float(np.exp(-((d_loc / 10.5) ** 1.4)))
                bw = bw * (1.0 + flare)
            return bw

        min_branch_dist = (soma_r * 1.40) if (depth == 0 and soma_r is not None) else 14.0
        dist_since_branch = 0.0

        while remaining > 5.0:
            seg = min(float(rng.uniform(10.0, 15.0)), remaining)

            # Damped OU curvature walk
            kappa = 0.56 * kappa + float(rng.normal(0.0, curv_sigma))
            kappa = float(np.clip(kappa, -max_kappa, max_kappa))
            angle = float(angle + kappa * seg + rng.normal(0.0, 0.055))

            nx = cx + seg * np.cos(angle)
            ny = cy + seg * np.sin(angle)

            hit_border = (nx < 1.5 or nx > self.width - 1.5
                          or ny < 1.5 or ny > self.height - 1.5)
            nx = float(np.clip(nx, 1.5, self.width - 1.5))
            ny = float(np.clip(ny, 1.5, self.height - 1.5))
            actual_seg = float(np.hypot(nx - cx, ny - cy))
            if actual_seg < 2.0:
                break

            w0 = _width_at(dist_local)
            w1 = _width_at(dist_local + actual_seg)
            var_mod = float(rng.uniform(0.91, 1.09))
            seg_w = max(distal_floor, 0.5 * (w0 + w1) * var_mod)

            seg_idx = len(neuron["segments"])
            neuron["segments"].append((cx, cy, nx, ny, seg_w, True))
            neuron["seg_w0"].append(max(distal_floor, w0 * var_mod))
            neuron["seg_dist"].append(dist_total)
            chain_indices.append(seg_idx)

            remaining -= actual_seg
            dist_local += actual_seg
            dist_total += actual_seg
            dist_since_branch += actual_seg

            if hit_border:
                break

            # Natural acute Y-bifurcation (20°–50°)
            can_branch = (
                remaining > 16.0
                and dist_local >= min_branch_dist
                and dist_since_branch >= 15.0
                and depth < max_depth
            )
            if can_branch and rng.random() < branch_prob:
                neuron["branch_points"].append((nx, ny))
                dist_since_branch = 0.0
                side = 1.0 if rng.random() < 0.5 else -1.0
                fork_angle = float(rng.uniform(0.34, 0.85))
                branch_angle = angle + side * fork_angle
                # Gentle opposite deflection on parent trunk -> true Y-fork
                angle -= side * float(rng.uniform(0.10, 0.24))
                kappa = -side * float(rng.uniform(0.003, 0.010))

                parent_local_w = _width_at(dist_local)
                daughter_w = max(distal_floor, parent_local_w * float(rng.uniform(0.65, 0.80)))
                local_w_mult *= 0.86

                daughter_len = remaining * float(rng.uniform(0.62, 0.96))
                self._grow_dendrite(
                    neuron, nx, ny, branch_angle,
                    length=daughter_len,
                    width=daughter_w,
                    branch_prob=branch_prob * 0.80,
                    depth=depth + 1, max_depth=max_depth, rng=rng,
                    proximal_width=daughter_w,
                    start_dist=dist_total,
                )

            cx, cy = nx, ny

        if chain_indices:
            neuron["chains"].append(chain_indices)

    def _grow_axon(self, neuron, x0, y0, angle, length, rng,
                   soma_r=None, allow_collaterals: bool = True,
                   depth: int = 0):
        """Grow a long, delicate, winding axon with en passant varicosities
        and fine axonal collaterals."""
        if soma_r is not None:
            x0 = x0 + 0.72 * soma_r * np.cos(angle)
            y0 = y0 + 0.72 * soma_r * np.sin(angle)

        cx, cy = float(x0), float(y0)
        remaining = float(length)
        base_w = 0.68 if depth == 0 else 0.55
        hillock_zone = 15.0
        dist_from_start = 0.0
        varicosity_interval = float(rng.uniform(16.0, 28.0))
        dist_since_var = 0.0
        dist_since_coll = 0.0

        kappa = float(rng.normal(0.0, 0.012))
        chain_indices = []

        while remaining > 6.0:
            seg = min(float(rng.uniform(12.0, 18.0)), remaining)
            kappa = 0.62 * kappa + float(rng.normal(0.0, 0.016))
            kappa = float(np.clip(kappa, -0.042, 0.042))
            angle = float(angle + kappa * seg + rng.normal(0.0, 0.06))

            nx = cx + seg * np.cos(angle)
            ny = cy + seg * np.sin(angle)

            hit_border = (nx < 1.5 or nx > self.width - 1.5
                          or ny < 1.5 or ny > self.height - 1.5)
            nx = float(np.clip(nx, 1.5, self.width - 1.5))
            ny = float(np.clip(ny, 1.5, self.height - 1.5))
            actual_seg = float(np.hypot(nx - cx, ny - cy))
            if actual_seg < 2.0:
                break

            if depth == 0 and soma_r is not None and dist_from_start < hillock_zone:
                t_h = dist_from_start / hillock_zone
                w0 = base_w + (1.5 - base_w) * (1.0 - t_h)
                w1 = base_w + (1.5 - base_w) * max(0.0, 1.0 - (dist_from_start + actual_seg) / hillock_zone)
            else:
                w0 = base_w
                w1 = base_w

            seg_idx = len(neuron["segments"])
            neuron["segments"].append((cx, cy, nx, ny, 0.5 * (w0 + w1), False))
            neuron["seg_w0"].append(w0)
            neuron["seg_dist"].append(dist_from_start)
            chain_indices.append(seg_idx)

            dist_since_var += actual_seg
            dist_since_coll += actual_seg
            if dist_since_var >= varicosity_interval and dist_from_start > 18.0:
                neuron["varicosities"].append((nx, ny))
                dist_since_var = 0.0
                varicosity_interval = float(rng.uniform(16.0, 28.0))

            remaining -= actual_seg
            dist_from_start += actual_seg

            if hit_border:
                break

            if (allow_collaterals and depth == 0
                    and dist_from_start > 40.0 and dist_since_coll > 45.0
                    and remaining > 30.0 and rng.random() < 0.28):
                dist_since_coll = 0.0
                side = 1.0 if rng.random() < 0.5 else -1.0
                coll_angle = angle + side * float(rng.uniform(0.50, 1.20))
                self._grow_axon(
                    neuron, nx, ny, coll_angle,
                    length=float(rng.uniform(65.0, 160.0)),
                    rng=rng, soma_r=None,
                    allow_collaterals=False, depth=1,
                )

            cx, cy = nx, ny

        if chain_indices:
            neuron["chains"].append(chain_indices)

    def _generate_bg_neurites(self, rng):
        """Generate delicate crossing axons and distal dendrites entering from
        off-field neighboring neurons, forming the authentic DIV 14 monolayer
        neurite mesh without altering neuron or puncta ground-truth counts.
        """
        self._bg_neurites = []  # list of (pts_world, widths, is_dend, brightness_scale)
        n_filaments = int(rng.integers(32, 44))

        def _trace_filament(x, y, ang, total_len, base_w, is_dend, b_scale, can_branch):
            pts = [(x, y)]
            widths = [base_w]
            kappa = float(rng.normal(0.0, 0.009))
            traveled = 0.0
            ds = 7.5
            branched = False
            while traveled < total_len:
                kappa = 0.62 * kappa + float(rng.normal(0.0, 0.013))
                kappa = float(np.clip(kappa, -0.034, 0.034))
                ang += kappa * ds + float(rng.normal(0.0, 0.04))
                x += ds * np.cos(ang)
                y += ds * np.sin(ang)
                pts.append((x, y))
                taper = float(np.exp(-traveled / 190.0)) if is_dend else 1.0
                cur_w = max(0.42, base_w * taper)
                widths.append(cur_w)
                traveled += ds
                if (can_branch and not branched and traveled > 55.0
                        and (total_len - traveled) > 45.0 and rng.random() < 0.25):
                    branched = True
                    side = 1.0 if rng.random() < 0.5 else -1.0
                    _trace_filament(
                        x, y, ang + side * float(rng.uniform(0.38, 0.85)),
                        (total_len - traveled) * float(rng.uniform(0.55, 0.85)),
                        max(0.45, cur_w * 0.72), is_dend, b_scale * 0.85,
                        can_branch=False,
                    )
                if x < -14 or x > self.width + 14 or y < -14 or y > self.height + 14:
                    break
            if len(pts) >= 4:
                self._bg_neurites.append((
                    np.array(pts, dtype=np.float32),
                    np.array(widths, dtype=np.float32),
                    is_dend,
                    b_scale,
                ))

        for i in range(n_filaments):
            edge = i % 4
            if edge == 0:
                x, y = 0.0, float(rng.uniform(8, self.height - 8))
                ang = float(rng.uniform(-0.75, 0.75))
            elif edge == 1:
                x, y = float(self.width), float(rng.uniform(8, self.height - 8))
                ang = float(np.pi + rng.uniform(-0.75, 0.75))
            elif edge == 2:
                x, y = float(rng.uniform(8, self.width - 8)), 0.0
                ang = float(np.pi / 2.0 + rng.uniform(-0.75, 0.75))
            else:
                x, y = float(rng.uniform(8, self.width - 8)), float(self.height)
                ang = float(-np.pi / 2.0 + rng.uniform(-0.75, 0.75))

            is_dend = (i < 14)  # ~14 faint distal crossing dendrites; ~20-30 fine axons
            total_len = float(rng.uniform(160, 420))
            base_w = float(rng.uniform(0.80, 1.35)) if is_dend else float(rng.uniform(0.46, 0.72))
            b_scale = float(rng.uniform(0.45, 0.85)) if is_dend else float(rng.uniform(0.65, 1.05))
            _trace_filament(x, y, ang, total_len, base_w, is_dend, b_scale, can_branch=True)

    # ── Smooth Catmull-Rom curved path generation ──

    def _build_curved_paths(self):
        """Build silky-smooth C1-continuous Catmull-Rom spline polylines for
        every neurite segment, with continuous width taper and subtle organic
        micro-varicosities.
        """
        rng = np.random.default_rng(self._seed + 4242)
        n_total = sum(len(n["segments"]) for n in self.neurons)
        self._curved_paths = [None] * n_total
        self._segment_idx = {}

        flat_idx = 0
        for ni, neuron in enumerate(self.neurons):
            segs = neuron["segments"]
            seg_w0 = neuron.get("seg_w0", [])
            n_segs = len(segs)

            base_flat = flat_idx
            for si in range(n_segs):
                self._segment_idx[(ni, si)] = base_flat + si
            flat_idx += n_segs

            visited = set()
            for chain in neuron.get("chains", []):
                if not chain:
                    continue
                ctrl = [np.array([segs[chain[0]][0], segs[chain[0]][1]], dtype=np.float32)]
                ctrl_w = [float(seg_w0[chain[0]]) if chain[0] < len(seg_w0) else float(segs[chain[0]][4])]
                for si in chain:
                    _, _, x1, y1, w, _ = segs[si]
                    ctrl.append(np.array([x1, y1], dtype=np.float32))
                    ctrl_w.append(float(w))

                K = len(chain)
                for k, si in enumerate(chain):
                    visited.add(si)
                    x0, y0, x1, y1, w, is_dend = segs[si]
                    p1 = ctrl[k]
                    p2 = ctrl[k + 1]
                    p0 = ctrl[k - 1] if k > 0 else (2.0 * p1 - p2)
                    p3 = ctrl[k + 2] if (k + 2) <= K else (2.0 * p2 - p1)

                    seg_len = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                    n_sub = int(np.clip(seg_len / 2.4, 4, 8))
                    ts = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float32)
                    t2 = ts * ts
                    t3 = t2 * ts

                    pts = 0.5 * (
                        (2.0 * p1)[None, :]
                        + (-p0 + p2)[None, :] * ts[:, None]
                        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3)[None, :] * t2[:, None]
                        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3)[None, :] * t3[:, None]
                    )

                    if seg_len > 3.0:
                        px = -(p2[1] - p1[1]) / seg_len
                        py = (p2[0] - p1[0]) / seg_len
                        amp = float(rng.normal(0.0, 0.30 if is_dend else 0.22))
                        wave = amp * np.sin(np.pi * ts)
                        pts[:, 0] += px * wave
                        pts[:, 1] += py * wave

                    wa = ctrl_w[k]
                    wb = ctrl_w[k + 1]
                    base_widths = wa + (wb - wa) * ts
                    raw = rng.normal(0.0, 1.0, size=n_sub + 1).astype(np.float32)
                    pad = np.concatenate([[raw[0]], raw, [raw[-1]]])
                    smooth = np.convolve(
                        pad, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="valid"
                    )
                    widths = np.maximum(0.48, base_widths * (1.0 + 0.10 * smooth)).astype(np.float32)

                    self._curved_paths[base_flat + si] = (pts.astype(np.float32), widths, is_dend)

            for si in range(n_segs):
                if si not in visited:
                    x0, y0, x1, y1, w, is_dend = segs[si]
                    pts = np.array([[x0, y0], [x1, y1]], dtype=np.float32)
                    widths = np.array([w, w], dtype=np.float32)
                    self._curved_paths[base_flat + si] = (pts, widths, is_dend)

    @staticmethod
    def _smin_poly(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
        """C1-continuous polynomial smooth-minimum of two SDF arrays."""
        h = np.clip(0.5 + 0.5 * (b - a) / np.float32(k), 0.0, 1.0)
        return b * (1.0 - h) + a * h - np.float32(k) * h * (1.0 - h)

    def _build_soma_fields(self):
        """Build unified smooth-union 3D soma + conical dendritic hillock SDF fields.

        For every neuron, computes a compact local patch containing:
          - ``d_union``: smooth-minimum SDF combining an authentic pyramidal,
            multipolar, or fusiform soma core with smoothly tapering curved
            conical dendritic hillocks along each primary dendrite spline
          - ``dome``: continuous 3D lenticular cytoplasmic thickness profile [0, 1]
          - ``mask``: smooth antialiased cell silhouette mask [0, 1]
          - ``nuc_3d``: 3D ellipsoidal nuclear profile [0, 1] for subtle GFP
            nuclear exclusion and crisp phase-contrast nucleus rendering
          - ``contour_world``: exact zero-level soma+hillock perimeter in world px
            for perisomatic synaptophysin puncta placement
        """
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        # Evaluate SDF at half internal scale (2 px/world-px when s=4) -> fast & silky smooth
        s_eval = max(1, s // 2) if s >= 4 else s
        self._soma_fields = []

        for ni, neuron in enumerate(self.neurons):
            sx = float(neuron["soma_x"])
            sy = float(neuron["soma_y"])
            sr = float(neuron["soma_r"])
            ntype = neuron["type"]

            # Patch bounds in world coordinates (covers soma + full ~36px hillock flare)
            pad_w = max(38.0, sr * 3.4)
            wx0 = max(0.0, np.floor(sx - pad_w))
            wy0 = max(0.0, np.floor(sy - pad_w))
            wx1 = min(float(self.width), np.ceil(sx + pad_w))
            wy1 = min(float(self.height), np.ceil(sy + pad_w))

            ix0 = int(round(wx0 * s))
            iy0 = int(round(wy0 * s))
            ix1 = min(iw, int(round(wx1 * s)))
            iy1 = min(ih, int(round(wy1 * s)))
            ph = max(2, iy1 - iy0)
            pw = max(2, ix1 - ix0)

            eh = max(8, int(round((wy1 - wy0) * s_eval)))
            ew = max(8, int(round((wx1 - wx0) * s_eval)))
            gx = np.linspace(wx0 + 0.5 / s_eval, wx1 - 0.5 / s_eval, ew, dtype=np.float32)
            gy = np.linspace(wy0 + 0.5 / s_eval, wy1 - 0.5 / s_eval, eh, dtype=np.float32)
            X, Y = np.meshgrid(gx, gy)
            dx = X - np.float32(sx)
            dy = Y - np.float32(sy)
            r_grid = np.hypot(dx, dy)
            ang = np.arctan2(dy, dx)

            # 1. Plump organic core soma SDF by cell type (authentic rounded/teardrop somas like ref_neuron_pc)
            if ntype == "pyramidal":
                ap = float(neuron.get("apical_angle", -np.pi / 2.0))
                da = ang - np.float32(ap)
                # Authentic plump teardrop / rounded-triangular pyramidal core
                r_core = np.float32(sr) * (
                    np.float32(0.89)
                    + np.float32(0.13) * np.cos(da)
                    - np.float32(0.04) * np.cos(np.float32(2.0) * da)
                    + np.float32(0.04) * np.cos(np.float32(3.0) * da)
                )
                d_soma = r_grid - r_core
                k_blend = 3.2
            elif ntype == "bipolar":
                ax_a = float(neuron.get("bipolar_angle", 0.0))
                ca, sa = np.float32(np.cos(ax_a)), np.float32(np.sin(ax_a))
                u = dx * ca + dy * sa
                v = -dx * sa + dy * ca
                rx = np.float32(sr * 1.04)
                ry = np.float32(sr * 0.72)
                q = np.hypot(u / rx, v / ry)
                d_soma = (q - np.float32(1.0)) * np.float32(0.5 * (rx + ry))
                k_blend = 2.8
            else:  # stellate / multipolar
                p2 = np.float32(neuron.get("shape_phase2", 0.0))
                p3 = np.float32(neuron.get("shape_phase3", 1.0))
                r_core = np.float32(sr) * (
                    np.float32(0.88)
                    + np.float32(0.05) * np.cos(np.float32(2.0) * ang + p2)
                    + np.float32(0.04) * np.cos(np.float32(3.0) * ang + p3)
                )
                d_soma = r_grid - r_core
                k_blend = 3.0

            # 2. Collect curved proximal primary dendrite hillock capsules from Catmull-Rom splines
            d_union = d_soma.copy()
            max_hillock_dist = pad_w - 3.5

            for chain in neuron.get("chains", []):
                if not chain:
                    continue
                first_si = chain[0]
                fx0, fy0, _, _, _, is_dend = neuron["segments"][first_si]
                if np.hypot(fx0 - sx, fy0 - sy) > sr * 1.15:
                    continue

                # Assemble continuous polyline starting inside the soma core
                poly_pts = [np.array([sx, sy], dtype=np.float32)]
                poly_w = [float(neuron["segments"][first_si][4])]
                s_cum = [0.0]
                is_apical_chain = (
                    ntype == "pyramidal"
                    and is_dend
                    and abs(_wrap_angle(np.arctan2(fy0 - sy, fx0 - sx) - neuron.get("apical_angle", 0.0))) < 0.45
                )

                for si in chain:
                    flat_idx = self._segment_idx[(ni, si)]
                    pts_c, widths_c, _ = self._curved_paths[flat_idx]
                    for m in range(len(pts_c)):
                        p = pts_c[m]
                        step_d = float(np.hypot(p[0] - poly_pts[-1][0], p[1] - poly_pts[-1][1]))
                        if step_d < 0.35:
                            continue
                        new_s = s_cum[-1] + step_d
                        poly_pts.append(p)
                        poly_w.append(float(widths_c[m]))
                        s_cum.append(new_s)
                        if new_s >= max_hillock_dist:
                            break
                    if s_cum[-1] >= max_hillock_dist:
                        break

                if len(poly_pts) < 2:
                    continue

                # Compute exact capsule SDF along this curved primary root with gentle hillock flare
                d_branch = np.full((eh, ew), 1e4, dtype=np.float32)
                if is_dend:
                    flare_amp = sr * (0.18 if is_apical_chain else 0.10)
                    flare_len = 9.5 if is_apical_chain else 7.2
                    # Smooth fade-out near patch boundary so distal shaft blends invisibly
                    fade_start = max_hillock_dist - 10.0
                else:
                    flare_amp = sr * 0.06
                    flare_len = 6.0
                    fade_start = max_hillock_dist - 14.0

                for m in range(len(poly_pts) - 1):
                    ax_p, ay_p = float(poly_pts[m][0]), float(poly_pts[m][1])
                    bx_p, by_p = float(poly_pts[m + 1][0]), float(poly_pts[m + 1][1])
                    abx = bx_p - ax_p
                    aby = by_p - ay_p
                    ab2 = abx * abx + aby * aby
                    if ab2 < 1e-6:
                        continue
                    t_proj = np.clip(
                        ((X - np.float32(ax_p)) * np.float32(abx)
                         + (Y - np.float32(ay_p)) * np.float32(aby)) / np.float32(ab2),
                        0.0, 1.0,
                    )
                    px_c = np.float32(ax_p) + t_proj * np.float32(abx)
                    py_c = np.float32(ay_p) + t_proj * np.float32(aby)
                    dist_seg = np.hypot(X - px_c, Y - py_c)

                    s_loc = np.float32(s_cum[m]) + t_proj * np.float32(s_cum[m + 1] - s_cum[m])
                    w_loc = np.float32(poly_w[m]) + t_proj * np.float32(poly_w[m + 1] - poly_w[m])
                    flare = np.float32(flare_amp) * np.exp(
                        -np.power(s_loc / np.float32(flare_len), np.float32(1.35))
                    )
                    r_tube = np.float32(0.50) * w_loc + flare
                    # Taper tube cleanly inside patch boundary so zero patch-edge clip occurs
                    if s_cum[m + 1] > fade_start:
                        fade = np.clip(
                            (np.float32(max_hillock_dist) - s_loc)
                            / np.float32(max(max_hillock_dist - fade_start, 1.0)),
                            0.0, 1.0,
                        )
                        r_tube = r_tube * fade
                    d_branch = np.minimum(d_branch, dist_seg - r_tube)

                branch_k = k_blend if is_dend else 2.8
                d_union = self._smin_poly(d_union, d_branch, branch_k)

            # 3. Continuous 3D cytoplasmic dome thickness & smooth membrane mask
            alpha = np.clip((np.float32(0.35) - d_union) / np.float32(0.95), 0.0, 1.0)
            mask_e = alpha * alpha * (np.float32(3.0) - np.float32(2.0) * alpha)
            depth = np.maximum(-d_union, np.float32(0.0))
            # Smooth 3D lenticular cross-section: rises gently at edge, plumps over soma
            dome_e = mask_e * np.power(depth / (depth + np.float32(2.1)), np.float32(0.56))
            # Normalize soma interior peak cleanly to ~1.0 (while hillocks taper smoothly)
            soma_peak = float(np.percentile(dome_e[d_soma < -1.0], 95)) if np.any(d_soma < -1.0) else 0.85
            dome_e = np.clip(dome_e / max(soma_peak, 0.25), 0.0, 1.05).astype(np.float32)

            # 4. 3D ellipsoidal nuclear profile (full soft ovoid shadow for GFP + crisp nucleus for phase)
            ncx = np.float32(neuron["nuc_x"])
            ncy = np.float32(neuron["nuc_y"])
            nr = np.float32(neuron["nuc_r"] * 1.12)
            ecc = np.float32(neuron["nuc_ecc"])
            rot = float(neuron["nuc_rot"])
            cr_n, sr_n = np.float32(np.cos(rot)), np.float32(np.sin(rot))
            ndx = X - ncx
            ndy = Y - ncy
            lu = ndx * cr_n + ndy * sr_n
            lv = -ndx * sr_n + ndy * cr_n
            n_ang = np.arctan2(lv, lu)
            wob = np.float32(1.0) + np.float32(0.03) * np.cos(
                np.float32(3.0) * n_ang + np.float32(neuron.get("shape_phase2", 0.0))
            )
            nr_eff = nr * wob
            r_nuc2 = (lu / nr_eff) ** 2 + (lv / (nr_eff * ecc)) ** 2
            # Plump 3D ovoid profile (power 0.38 keeps nuclear interior evenly shaded with soft rim)
            nuc_3d_e = np.power(np.clip(np.float32(1.0) - r_nuc2, 0.0, 1.0), np.float32(0.38)).astype(np.float32)
            # Keep nucleus strictly inside the soma membrane
            nuc_3d_e *= mask_e

            # Subtle perinuclear cytoplasmic enrichment ring around nucleus (authentic GFP/ER profile)
            peri_r = np.sqrt(np.maximum(r_nuc2, np.float32(0.0)))
            peri_ring_e = (
                np.exp(-0.5 * ((peri_r - np.float32(1.18)) / np.float32(0.38)) ** 2) * mask_e
            ).astype(np.float32)

            # Extract exact zero-level contour of the soma core + hillock shoulders (within 1.55*sr)
            # for perisomatic synaptophysin puncta placement
            peri_mask = ((d_union <= 0.0) & (r_grid <= sr * 1.55)).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(peri_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                largest = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
                c_wx = wx0 + (largest[:, 0] + 0.5) / float(s_eval)
                c_wy = wy0 + (largest[:, 1] + 0.5) / float(s_eval)
                contour_world = np.stack([c_wx, c_wy], axis=-1).astype(np.float32)
            else:
                contour_world = self._soma_contour_world(neuron, scale_r=1.0, n_pts=72)

            # Upsample smooth fields cleanly to internal resolution patch (ph, pw)
            if (eh, ew) != (ph, pw):
                dome = cv2.resize(dome_e, (pw, ph), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask_e, (pw, ph), interpolation=cv2.INTER_LINEAR)
                nuc_3d = cv2.resize(nuc_3d_e, (pw, ph), interpolation=cv2.INTER_LINEAR)
                peri_ring = cv2.resize(peri_ring_e, (pw, ph), interpolation=cv2.INTER_LINEAR)
            else:
                dome, mask, nuc_3d, peri_ring = dome_e, mask_e, nuc_3d_e, peri_ring_e

            self._soma_fields.append({
                "x0": ix0, "y0": iy0, "x1": ix1, "y1": iy1,
                "dome": dome.astype(np.float32),
                "mask": mask.astype(np.float32),
                "nuc_3d": nuc_3d.astype(np.float32),
                "peri_ring": peri_ring.astype(np.float32),
                "contour_world": contour_world,
            })

    def _curved_pts_internal(self, neuron_idx, seg_idx_in_neuron):
        """Return curved polyline points scaled to internal pixel grid."""
        flat_idx = self._segment_idx[(neuron_idx, seg_idx_in_neuron)]
        pts, widths, is_dend = self._curved_paths[flat_idx]
        s = self.internal_scale
        scaled = np.rint(pts * s).astype(np.int32).reshape(-1, 1, 2)
        return scaled, widths, is_dend

    def _sample_curved_segment(self, neuron_idx, seg_idx_in_neuron, t):
        """Sample (x, y, tangent_x, tangent_y) at fractional position t in [0, 1]
        along the curved polyline, in world-px coordinates.
        """
        flat_idx = self._segment_idx[(neuron_idx, seg_idx_in_neuron)]
        pts, _, _ = self._curved_paths[flat_idx]
        if len(pts) < 2:
            return float(pts[0, 0]), float(pts[0, 1]), 1.0, 0.0
        n_sub = len(pts) - 1
        u = float(np.clip(t, 0.0, 1.0)) * n_sub
        i = min(int(np.floor(u)), n_sub - 1)
        frac = u - i
        p0 = pts[i]
        p1 = pts[i + 1]
        x = float(p0[0] + frac * (p1[0] - p0[0]))
        y = float(p0[1] + frac * (p1[1] - p0[1]))
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        norm = float(np.hypot(dx, dy)) + 1e-9
        return x, y, dx / norm, dy / norm

    def _draw_curved_neurite(self, img, neuron_idx, seg_idx_in_neuron,
                             base_thickness, color, taper_thickness=False):
        """Draw a curved neurite segment as a smoothly varying polyline."""
        flat_idx = self._segment_idx[(neuron_idx, seg_idx_in_neuron)]
        pts, widths, _ = self._curved_paths[flat_idx]
        s = self.internal_scale
        scaled = np.rint(pts * s).astype(np.int32)
        if not taper_thickness or len(scaled) < 3:
            cv2.polylines(img, [scaled.reshape(-1, 1, 2)], False,
                          float(color), int(max(1, base_thickness)),
                          cv2.LINE_AA)
            return
        scale_ratio = base_thickness / max(float(widths[0]) * s, 1.0)
        for i in range(len(scaled) - 1):
            avg_w = 0.5 * (float(widths[i]) + float(widths[i + 1]))
            t = max(1, int(round(avg_w * s * scale_ratio)))
            cv2.line(img, tuple(scaled[i]), tuple(scaled[i + 1]),
                     float(color), t, cv2.LINE_AA)

    # ── Spines & Synaptic Puncta (fast generation) ──

    def _generate_spines(self, rng):
        """Generate delicate dendritic spines along curved dendrite shafts."""
        self.spines = []  # list of (x, y, head_r, type) in world coords

        for ni, neuron in enumerate(self.neurons):
            sx0, sy0, sr = neuron["soma_x"], neuron["soma_y"], neuron["soma_r"]
            sr_min = sr * 1.15
            for si, (x0, y0, x1, y1, w, is_dend) in enumerate(neuron["segments"]):
                if not is_dend:
                    continue
                seg_len = float(np.hypot(x1 - x0, y1 - y0))
                if seg_len < 3.0:
                    continue
                if np.hypot(0.5 * (x0 + x1) - sx0, 0.5 * (y0 + y1) - sy0) < sr_min:
                    continue
                n_spines = int(rng.poisson(max(0.5, seg_len * 0.42)))
                if n_spines <= 0:
                    continue
                ts = rng.uniform(0.05, 0.95, size=n_spines)
                sides = np.where(rng.random(n_spines) < 0.5, -1.0, 1.0)
                offs = sides * rng.uniform(0.55 + 0.35 * w, 1.35 + 0.45 * w, size=n_spines)
                head_rs = rng.uniform(0.24, 0.52, size=n_spines)
                type_u = rng.random(n_spines)
                for k in range(n_spines):
                    sx, sy, tx, ty = self._sample_curved_segment(ni, si, float(ts[k]))
                    px = sx - ty * float(offs[k])
                    py = sy + tx * float(offs[k])
                    tu = float(type_u[k])
                    stype = "mushroom" if tu < 0.30 else ("thin" if tu < 0.80 else "stubby")
                    self.spines.append((px, py, float(head_rs[k]), stype))

    def _generate_puncta(self, rng):
        """Generate realistic synaptophysin presynaptic puncta along curved
        dendrites and hugging the organic perisomatic contours.
        """
        self.puncta = []  # list of (x, y, brightness, size_factor)
        w_lim = self.width - 1.0
        h_lim = self.height - 1.0

        for ni, neuron in enumerate(self.neurons):
            sx0, sy0, sr = neuron["soma_x"], neuron["soma_y"], neuron["soma_r"]
            sr_min = sr * 0.78
            for si, (x0, y0, x1, y1, w, is_dendrite) in enumerate(neuron["segments"]):
                if not is_dendrite:
                    continue
                seg_len = float(np.hypot(x1 - x0, y1 - y0))
                if seg_len < 1e-6:
                    continue
                if np.hypot(0.5 * (x0 + x1) - sx0, 0.5 * (y0 + y1) - sy0) < sr_min:
                    continue

                n_puncta = int(rng.poisson(seg_len / 4.2))
                if n_puncta <= 0:
                    continue
                ts = rng.uniform(0.0, 1.0, size=n_puncta)
                near_mask = rng.random(n_puncta) < 0.84
                sides = np.where(rng.random(n_puncta) < 0.5, -1.0, 1.0)
                perp_near = sides * (0.35 * w + np.abs(rng.normal(0.0, 0.95, size=n_puncta)))
                perp_far = rng.normal(0.0, 2.5, size=n_puncta)
                perp_offs = np.where(near_mask, perp_near, perp_far)
                along_offs = rng.normal(0.0, 0.65, size=n_puncta)
                # Wide lognormal presynaptic vesicle-pool brightness spread
                brights = np.clip(rng.lognormal(np.log(120.0), 0.58, size=n_puncta), 70.0, 255.0)
                base_sizes = rng.uniform(0.70, 1.20, size=n_puncta)
                dim_boosts = np.maximum(0.0, (115.0 - brights) / 115.0) * 0.22
                sizes = base_sizes + dim_boosts

                for k in range(n_puncta):
                    cx, cy, tx, ty = self._sample_curved_segment(ni, si, float(ts[k]))
                    po = float(perp_offs[k])
                    ao = float(along_offs[k])
                    px = cx - ty * po + tx * ao
                    py = cy + tx * po + ty * ao
                    if 1.0 <= px < w_lim and 1.0 <= py < h_lim:
                        self.puncta.append((px, py, float(brights[k]), float(sizes[k])))

            # Perisomatic axosomatic puncta hugging the exact concave soma+hillock contour
            if hasattr(self, "_soma_fields") and ni < len(self._soma_fields):
                contour = self._soma_fields[ni]["contour_world"]
            else:
                contour = self._soma_contour_world(neuron, scale_r=1.0, n_pts=72)
            diffs = np.roll(contour, -1, axis=0) - contour
            seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
            perim = float(seg_lens.sum())
            cum_len = np.cumsum(seg_lens)
            n_peri = int(rng.poisson(perim / 4.0))
            if n_peri > 0:
                us = rng.uniform(0.0, perim, size=n_peri)
                idxs = np.searchsorted(cum_len, us) % len(contour)
                out_offs = rng.uniform(-0.2, 1.7, size=n_peri)
                brights = np.clip(rng.lognormal(np.log(148.0), 0.45, size=n_peri), 80.0, 255.0)
                base_sizes = rng.uniform(0.75, 1.22, size=n_peri)
                sizes = base_sizes + np.maximum(0.0, (130.0 - brights) / 130.0) * 0.22
                for k in range(n_peri):
                    p = contour[int(idxs[k])]
                    dx = float(p[0]) - sx0
                    dy = float(p[1]) - sy0
                    dn = float(np.hypot(dx, dy)) + 1e-6
                    oo = float(out_offs[k])
                    px = float(p[0]) + oo * dx / dn
                    py = float(p[1]) + oo * dy / dn
                    if 1.0 <= px < w_lim and 1.0 <= py < h_lim:
                        self.puncta.append((px, py, float(brights[k]), float(sizes[k])))

    # ── Rendering helpers ──

    @staticmethod
    def _stamp_gaussian_spot(canvas: np.ndarray, cx: float, cy: float,
                             sigma: float, amp: float, mode: str = "add"):
        """Stamp a crisp sub-pixel 2D Gaussian spot onto a float32 canvas."""
        h, w = canvas.shape
        rad = max(2, int(np.ceil(sigma * 2.8)))
        ix = int(round(cx))
        iy = int(round(cy))
        x0 = max(0, ix - rad)
        x1 = min(w, ix + rad + 1)
        y0 = max(0, iy - rad)
        y1 = min(h, iy + rad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        xs = np.arange(x0, x1, dtype=np.float32) - cx
        ys = np.arange(y0, y1, dtype=np.float32) - cy
        inv2s2 = -0.5 / max(sigma * sigma, 1e-4)
        gx = np.exp(xs * xs * inv2s2)
        gy = np.exp(ys * ys * inv2s2)
        patch = (amp * gy[:, None] * gx[None, :]).astype(np.float32)
        if mode == "max":
            np.maximum(canvas[y0:y1, x0:x1], patch, out=canvas[y0:y1, x0:x1])
        else:
            canvas[y0:y1, x0:x1] += patch

    def _draw_tapered_polyline(self, canvas: np.ndarray, pts_world: np.ndarray,
                               widths_world: np.ndarray, intensities: np.ndarray,
                               width_scale: float = 1.0):
        """Draw a smoothly tapering polyline with per-sub-segment width and
        intensity onto a float32 canvas.

        Uses fast ``cv2.polylines`` when width and intensity are uniform across
        the segment (e.g., axons and background threads), and per-sub-segment
        tapered ``cv2.line`` when tapering is active.
        """
        s = self.internal_scale
        scaled = np.rint(pts_world * s).astype(np.int32)
        n = len(scaled)
        if n < 2:
            return
        w_min = float(widths_world.min()) * width_scale * s
        w_max = float(widths_world.max()) * width_scale * s
        i_span = float(intensities.max() - intensities.min())
        if (w_max - w_min) < 0.75 and i_span < 3.0:
            t = max(1, int(round(0.5 * (w_min + w_max))))
            val = float(0.5 * (intensities[0] + intensities[-1]))
            cv2.polylines(canvas, [scaled.reshape(-1, 1, 2)], False,
                          val, t, cv2.LINE_AA)
            return
        for i in range(n - 1):
            w_avg = 0.5 * (float(widths_world[i]) + float(widths_world[i + 1])) * width_scale
            t = max(1, int(round(w_avg * s)))
            val = float(0.5 * (intensities[i] + intensities[i + 1]))
            cv2.line(canvas, (int(scaled[i, 0]), int(scaled[i, 1])),
                     (int(scaled[i + 1, 0]), int(scaled[i + 1, 1])),
                     val, t, cv2.LINE_AA)

    @staticmethod
    def _splat_points(canvas: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                      amps: np.ndarray):
        """Fast vectorized bilinear sub-pixel splat of points onto float32 canvas."""
        if len(xs) == 0:
            return
        h, w = canvas.shape
        x0 = np.floor(xs).astype(np.int32)
        y0 = np.floor(ys).astype(np.int32)
        valid = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
        if not np.any(valid):
            return
        x0 = x0[valid]
        y0 = y0[valid]
        fx = (xs[valid] - x0).astype(np.float32)
        fy = (ys[valid] - y0).astype(np.float32)
        a = amps[valid].astype(np.float32)
        np.add.at(canvas, (y0, x0), a * (1.0 - fx) * (1.0 - fy))
        np.add.at(canvas, (y0, x0 + 1), a * fx * (1.0 - fy))
        np.add.at(canvas, (y0 + 1, x0), a * (1.0 - fx) * fy)
        np.add.at(canvas, (y0 + 1, x0 + 1), a * fx * fy)

    def _render_brightfield(self):
        """Render realistic phase-contrast micrograph of DIV 10-14 primary
        cortical neurons at internal resolution.

        Uses a single unified physical optical-thickness field ``T_cell``
        (smooth union of organic 3D soma domes and tapering conical dendrites)
        so dendritic roots flow seamlessly into somata with zero double-dark
        overlap seams, surrounded by a luminous exterior phase-contrast halo
        ``clip(blur(T) - T, 0)``.
        """
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        rng = np.random.default_rng(self._seed + 777)

        # ── 1. Phase-contrast substrate + faint flat protoplasmic glial/astrocyte shadows ──
        bg = np.full((ih, iw), 122.0, dtype=np.float32)
        coarse_h, coarse_w = max(8, ih // (24 * s)), max(8, iw // (24 * s))
        sub_tex = rng.normal(0.0, 1.05, (coarse_h, coarse_w)).astype(np.float32)
        bg += cv2.resize(sub_tex, (iw, ih), interpolation=cv2.INTER_CUBIC)
        med_h, med_w = max(16, ih // (6 * s)), max(16, iw // (6 * s))
        sub_med = rng.normal(0.0, 0.85, (med_h, med_w)).astype(np.float32)
        bg += cv2.resize(sub_med, (iw, ih), interpolation=cv2.INTER_LINEAR)

        # Flat phase-dark background astrocyte/glial ghost sheets (authentic DIV 10-14 primary culture!)
        glia_scale = max(1, min(s, 2))
        gh, gw = self.height * glia_scale, self.width * glia_scale
        glia_body = np.zeros((gh, gw), dtype=np.float32)
        glia_nuc = np.zeros((gh, gw), dtype=np.float32)
        glia_speck = np.zeros((gh, gw), dtype=np.float32)
        n_glia = int(rng.integers(7, 12))
        g_ang_grid = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
        for _ in range(n_glia):
            gx = float(rng.uniform(25.0, self.width - 25.0)) * glia_scale
            gy = float(rng.uniform(25.0, self.height - 25.0)) * glia_scale
            gr = float(rng.uniform(28.0, 62.0)) * glia_scale
            g_asp = float(rng.uniform(1.15, 1.85))
            g_ori = float(rng.uniform(0.0, np.pi))
            p2, p3, p4, p5 = rng.uniform(0.0, 2.0 * np.pi, 4)
            wob = (
                1.0
                + float(rng.uniform(0.12, 0.28)) * np.cos(2.0 * g_ang_grid + p2)
                + float(rng.uniform(0.10, 0.24)) * np.cos(3.0 * g_ang_grid + p3)
                + float(rng.uniform(0.06, 0.16)) * np.cos(4.0 * g_ang_grid + p4)
                + float(rng.uniform(0.04, 0.10)) * np.cos(5.0 * g_ang_grid + p5)
            )
            lx = gr * g_asp * wob * np.cos(g_ang_grid)
            ly = gr * wob * np.sin(g_ang_grid)
            cg, sg = np.cos(g_ori), np.sin(g_ori)
            pts_g = np.rint(np.stack([gx + lx * cg - ly * sg, gy + lx * sg + ly * cg], axis=-1)).astype(np.int32)
            g_op = float(rng.uniform(0.45, 0.95))
            cv2.fillPoly(glia_body, [pts_g], g_op, lineType=cv2.LINE_AA)
            # Faint flat glial oval nucleus + dark perinuclear speckles
            gnx = int(round(gx + rng.uniform(-0.18, 0.18) * gr))
            gny = int(round(gy + rng.uniform(-0.18, 0.18) * gr))
            gnr = max(3, int(round(gr * float(rng.uniform(0.18, 0.25)))))
            cv2.ellipse(
                glia_nuc, (gnx, gny), (int(round(gnr * 1.25)), gnr),
                float(np.degrees(g_ori)), 0, 360, g_op, -1, cv2.LINE_AA,
            )
            for _ in range(int(rng.integers(5, 12))):
                sa = float(rng.uniform(0.0, 2.0 * np.pi))
                sd = float(rng.uniform(gnr * 0.9, gr * 0.65))
                sx_g = int(round(gnx + np.cos(sa) * sd))
                sy_g = int(round(gny + np.sin(sa) * sd))
                if 0 <= sx_g < gw and 0 <= sy_g < gh:
                    cv2.circle(glia_speck, (sx_g, sy_g), max(1, int(round(rng.uniform(0.6, 1.3) * glia_scale))),
                               g_op, -1, cv2.LINE_AA)
        glia_body = _fast_blur(glia_body, 1.8 * glia_scale)
        glia_edge = np.clip(_fast_blur(glia_body, 2.8 * glia_scale) - glia_body, 0.0, None)
        glia_nuc_f = _fast_blur(glia_nuc, 1.2 * glia_scale)
        glia_speck_f = _fast_blur(glia_speck, 0.65 * glia_scale)
        glia_delta = -14.0 * glia_body + 16.0 * glia_edge - 8.5 * glia_nuc_f - 14.0 * glia_speck_f
        if (gh, gw) != (ih, iw):
            bg += cv2.resize(glia_delta, (iw, ih), interpolation=cv2.INTER_LINEAR)
        else:
            bg += glia_delta

        # ── 2. Fine crossing background neurite & axon mesh ──
        T_fine = np.zeros((ih, iw), dtype=np.float32)
        for pts_w, widths_w, is_dend, b_scale in self._bg_neurites:
            n = len(pts_w)
            base_t = 0.44 if is_dend else 0.34
            t_vals = np.full(n, base_t * b_scale, dtype=np.float32)
            self._draw_tapered_polyline(T_fine, pts_w, widths_w, t_vals, width_scale=0.68)
            # Subtle varicosity beads along crossing background axons
            if n >= 6:
                for k_v in range(2, n - 1, int(rng.integers(3, 6))):
                    ix, iy = self._s(float(pts_w[k_v, 0])), self._s(float(pts_w[k_v, 1]))
                    vr = max(1, int(round(rng.uniform(0.55, 1.05) * s)))
                    if 0 <= ix < iw and 0 <= iy < ih:
                        cv2.circle(T_fine, (ix, iy), vr, 0.50 * b_scale, -1, cv2.LINE_AA)

        # ── 3. In-focus crisp ultra-thin dark-core dendrites, axons, varicosities & growth cones ──
        T_dend = np.zeros((ih, iw), dtype=np.float32)
        T_beads = np.zeros((ih, iw), dtype=np.float32)
        T_cones = np.zeros((ih, iw), dtype=np.float32)
        terminal_tips: list[tuple[float, float, float]] = []

        for ni, neuron in enumerate(self.neurons):
            ep = neuron.get("expr_phase", 1.0)
            for si, (x0, y0, x1, y1, w, is_dend) in enumerate(neuron["segments"]):
                flat_idx = self._segment_idx[(ni, si)]
                pts_w, widths_w, _ = self._curved_paths[flat_idx]
                if is_dend:
                    # Sleek, delicate neurites (thinner distal shafts matching ref_neuron_pc)
                    t_vals = np.clip((0.40 + 0.16 * widths_w) * ep, 0.34, 0.88).astype(np.float32)
                    self._draw_tapered_polyline(T_dend, pts_w, widths_w, t_vals, width_scale=0.72)
                    # Small synaptic varicosities/beads along dendrites
                    if len(pts_w) >= 3 and rng.random() < 0.42:
                        k_b = int(rng.integers(1, len(pts_w) - 1))
                        bx, by = self._s(float(pts_w[k_b, 0])), self._s(float(pts_w[k_b, 1]))
                        br = max(1, int(round(rng.uniform(0.70, 1.25) * s)))
                        if 0 <= bx < iw and 0 <= by < ih:
                            cv2.circle(T_beads, (bx, by), br, 0.72 * ep, -1, cv2.LINE_AA)
                else:
                    t_vals = np.clip((0.36 + 0.12 * widths_w) * ep, 0.30, 0.54).astype(np.float32)
                    self._draw_tapered_polyline(T_fine, pts_w, widths_w, t_vals, width_scale=0.65)

            # Collect distal chain tips for delicate fan-like growth cones
            for chain in neuron.get("chains", []):
                if len(chain) >= 3:
                    last_si = chain[-1]
                    lx0, ly0, lx1, ly1, _, _ = neuron["segments"][last_si]
                    if 22.0 < lx1 < self.width - 22.0 and 22.0 < ly1 < self.height - 22.0:
                        tip_ang = float(np.arctan2(ly1 - ly0, lx1 - lx0))
                        terminal_tips.append((float(lx1), float(ly1), tip_ang))

            # Crisp en passant axonal varicosities/beads
            for (vx, vy) in neuron.get("varicosities", []):
                ix, iy = self._s(vx), self._s(vy)
                vr = max(1, int(round(rng.uniform(0.75, 1.35) * s)))
                if 0 <= ix < iw and 0 <= iy < ih:
                    cv2.circle(T_beads, (ix, iy), vr, 0.78, -1, cv2.LINE_AA)

        # Render delicate fan-like flat phase-dark growth cones with filopodia at ~45% of distal tips
        for (tx, ty, tang) in terminal_tips:
            if rng.random() > 0.48:
                continue
            fan_len = float(rng.uniform(7.5, 14.5))
            fan_spread = float(rng.uniform(0.45, 0.85))
            n_fan = 9
            ang_f = np.linspace(tang - fan_spread, tang + fan_spread, n_fan)
            fan_pts = [(tx * s, ty * s)]
            for af in ang_f:
                rl = fan_len * float(rng.uniform(0.68, 1.15))
                fx_p = (tx + rl * np.cos(af)) * s
                fy_p = (ty + rl * np.sin(af)) * s
                fan_pts.append((fx_p, fy_p))
                # Delicate radiating filopodia spikes beyond the lamellipodial veil
                if rng.random() < 0.65:
                    fl = rl + float(rng.uniform(3.0, 8.5))
                    p_tip = (int(round((tx + fl * np.cos(af + rng.uniform(-0.1, 0.1))) * s)),
                             int(round((ty + fl * np.sin(af + rng.uniform(-0.1, 0.1))) * s)))
                    cv2.line(T_cones, (int(round(fx_p)), int(round(fy_p))), p_tip,
                             0.42, max(1, int(round(0.32 * s))), cv2.LINE_AA)
            poly_gc = np.rint(np.array(fan_pts, dtype=np.float32)).astype(np.int32)
            cv2.fillPoly(T_cones, [poly_gc], 0.34, lineType=cv2.LINE_AA)

        # Subtle delicate dendritic spine haze
        for (sx, sy, head_r, stype) in self.spines:
            ix, iy = self._s(sx), self._s(sy)
            ir = max(1, int(round(head_r * 0.65 * s)))
            if 0 <= ix < iw and 0 <= iy < ih:
                cv2.circle(T_dend, (ix, iy), ir, 0.25, -1, cv2.LINE_AA)

        T_dend = _fast_blur(T_dend, 0.20 * s)
        T_fine = _fast_blur(T_fine, 0.20 * s)
        T_beads = _fast_blur(T_beads, 0.22 * s)
        T_cones = _fast_blur(T_cones, 0.45 * s)

        # ── 4. Unified 3D concave pyramidal/multipolar soma + hillock domes, nuclei & nucleoli ──
        T_soma = np.zeros((ih, iw), dtype=np.float32)
        soma_mask_f = np.zeros((ih, iw), dtype=np.float32)
        nuc_dome = np.zeros((ih, iw), dtype=np.float32)
        nucl_canvas = np.zeros((ih, iw), dtype=np.float32)

        for ni, neuron in enumerate(self.neurons):
            ep = float(neuron.get("expr_phase", 1.0))
            sf = self._soma_fields[ni]
            x0, y0, x1, y1 = sf["x0"], sf["y0"], sf["x1"], sf["y1"]

            np.maximum(T_soma[y0:y1, x0:x1], sf["dome"] * np.float32(ep), out=T_soma[y0:y1, x0:x1])
            np.maximum(soma_mask_f[y0:y1, x0:x1], sf["mask"], out=soma_mask_f[y0:y1, x0:x1])
            np.maximum(nuc_dome[y0:y1, x0:x1], sf["nuc_3d"], out=nuc_dome[y0:y1, x0:x1])

            ncx, ncy = neuron["nuc_x"] * s, neuron["nuc_y"] * s
            nr_px = neuron["nuc_r"] * s
            for (na, nd, nrr) in neuron.get("nucleoli", []):
                ox = int(round(ncx + np.cos(na) * nd * nr_px))
                oy = int(round(ncy + np.sin(na) * nd * nr_px))
                rr = max(1, int(round(nrr * nr_px * 1.15)))
                if 0 <= ox < iw and 0 <= oy < ih:
                    cv2.circle(nucl_canvas, (ox, oy), rr, 1.0, -1, cv2.LINE_AA)

        T_soma = _fast_blur(T_soma, 0.35 * s)
        nuc_dome = _fast_blur(nuc_dome, 0.38 * s) * soma_mask_f
        nucl_f = _fast_blur(nucl_canvas, 0.28 * s)

        # Fine vesicular / organellar texture inside somata & proximal trunks
        gran_h, gran_w = max(16, ih // 2), max(16, iw // 2)
        gran = rng.normal(0.0, 1.0, (gran_h, gran_w)).astype(np.float32)
        gran = cv2.GaussianBlur(gran, (0, 0), 0.65 * max(1, s // 2))
        gran = cv2.resize(gran, (iw, ih), interpolation=cv2.INTER_LINEAR)
        gran /= (float(gran.std()) + 1e-6)

        # ── 5. Realistic tiny phase-refractile debris specks & bright phase dots ──
        T_debris = np.zeros((ih, iw), dtype=np.float32)
        n_debris = int(rng.integers(22, 38))
        for _ in range(n_debris):
            dx = int(rng.integers(4 * s, iw - 4 * s))
            dy = int(rng.integers(4 * s, ih - 4 * s))
            dr = max(1, int(round(rng.uniform(0.55, 1.85) * s)))
            amp = float(rng.uniform(0.55, 1.05))
            cv2.circle(T_debris, (dx, dy), dr, amp, -1, cv2.LINE_AA)
        T_debris = _fast_blur(T_debris, 0.32 * s)

        # ── 6. Unified physical cell thickness & authentic Zernike phase-contrast optics ──
        # Bright luminous phase halos strongly hug the 3D refractile somas + hillocks,
        # while thin neurites stay crisp high-contrast dark threads (matching ref_neuron_pc!).
        T_neurites = np.maximum(T_dend, np.maximum(T_fine, T_beads))
        T_cell = np.maximum(T_soma, T_dend)

        # Soma + proximal hillock luminous halo (strong bright white phase ring like ref_neuron_pc)
        soma_halo_tight = np.clip(_fast_blur(T_soma, 1.45 * s) - T_soma, 0.0, None)
        soma_halo_broad = np.clip(_fast_blur(T_soma, 3.20 * s) - T_soma, 0.0, None)
        # Subtle delicate fringe flanking neurites (masked strictly OUTSIDE dark neurite cores!)
        neurite_halo = np.clip(_fast_blur(T_neurites, 1.25 * s) - T_neurites, 0.0, None)
        neurite_core_mask = np.clip(T_neurites * 2.2, 0.0, 1.0)
        ext_soma = 1.0 - 0.88 * np.clip(soma_mask_f * 1.12, 0.0, 1.0)
        ext_neurite = (1.0 - 0.94 * neurite_core_mask) * ext_soma

        # Crisp delicate dark nuclear envelope outline
        nuc_rim = np.clip(_fast_blur(nuc_dome, 0.65 * s) - nuc_dome, 0.0, None)

        # Cytoplasmic vesicular granularity around nucleus inside soma & hillocks
        cyto_region = np.clip(T_cell * (1.0 - 0.55 * nuc_dome), 0.0, 1.0)
        cyto_gran = gran * cyto_region
        dark_gran = np.clip(gran - 0.55, 0.0, None) * T_soma * (1.0 - 0.65 * nuc_dome)

        # Assemble phase-contrast intensity matching ref_neuron_pc:
        # - Medium gray substrate (~122) with flat phase-dark glial shadows (~109-116)
        # - Luminous white phase-haloed pyramidal/multipolar somas (~215-248 halo, ~100-130 interior)
        # - Clear dark nuclear/nucleolar detail inside somata (~42-62 nucleoli)
        # - Crisp dark ultra-thin branching neurites (~45-75) with abundant dark/bright varicosities
        # - Delicate flat phase-dark fan-shaped growth cones at distal tips
        img = (
            bg
            - 18.0 * T_soma
            - 88.0 * np.maximum(T_dend - 0.65 * T_soma, 0.0)
            - 82.0 * np.maximum(T_fine - 0.65 * T_soma, 0.0)
            - 58.0 * T_beads
            - 44.0 * T_cones
            - 48.0 * T_debris
            + 20.0 * nuc_dome
            - 64.0 * nucl_f
            - 28.0 * nuc_rim
            - 13.0 * dark_gran
            + 12.0 * cyto_gran
            + 385.0 * soma_halo_tight * (0.30 + 0.70 * ext_soma)
            + 265.0 * soma_halo_broad * ext_soma
            + 80.0 * neurite_halo * ext_neurite
        )

        # Bright refractile phase halo on floating debris specks & occasional bright varicosity highlights
        img += 105.0 * np.clip(_fast_blur(T_debris, 1.2 * s) - T_debris, 0.0, None)
        img += 32.0 * np.clip(_fast_blur(T_beads, 1.0 * s) - T_beads, 0.0, None) * ext_neurite

        # ── 7. Bake physical transmitted optical fields (OPD, absorb, scatter) ──
        # Cached at tx_scale (2x world res) for < 3 ms steady-state viewport crops:
        #   - Pyramidal/multipolar somas: opd ~ 0.72 tall refractive domes + central nucleus & dark nucleolus
        #   - Delicate branching neurites: opd ~ 0.18–0.28 + synaptic varicosities
        #   - Thin fan-like flat growth cones: opd ~ 0.09
        #   - Faint flat protoplasmic glial background sheets: opd ~ 0.08
        tx_s = int(getattr(self, "_tx_scale", max(1, min(s, 2))))
        th, tw = self.height * tx_s, self.width * tx_s

        def _to_tx(arr: np.ndarray) -> np.ndarray:
            if arr.shape[0] == th and arr.shape[1] == tw:
                return arr
            interp = cv2.INTER_AREA if arr.shape[0] > th else cv2.INTER_LINEAR
            return cv2.resize(arr, (tw, th), interpolation=interp)

        tx_soma = _to_tx(T_soma)
        tx_dend = _to_tx(T_dend)
        tx_fine = _to_tx(T_fine)
        tx_beads = _to_tx(T_beads)
        tx_cones = _to_tx(T_cones)
        tx_debris = _to_tx(T_debris)
        tx_nuc = _to_tx(nuc_dome)
        tx_nucl = _to_tx(nucl_f)
        tx_nrim = _to_tx(nuc_rim)
        tx_cgran = _to_tx(cyto_gran)
        tx_dgran = _to_tx(dark_gran)
        tx_glia_b = _to_tx(glia_body)
        tx_glia_n = _to_tx(glia_nuc_f)
        tx_glia_s = _to_tx(glia_speck_f)

        # Seamless union of tall somas (~0.72) and delicate branching neurites (~0.18-0.28)
        opd_neurites = np.maximum(
            np.float32(0.28) * tx_dend,
            np.float32(0.20) * tx_fine,
        ) + np.float32(0.24) * tx_beads
        opd_neuron = np.maximum(np.float32(0.72) * tx_soma, opd_neurites)

        tx_opd = (
            np.float32(0.08) * tx_glia_b
            + np.float32(0.04) * tx_glia_n
            + np.float32(0.08) * tx_glia_s
            + np.float32(0.09) * tx_cones
            + opd_neuron
            + np.float32(0.14) * tx_nuc
            + np.float32(0.14) * tx_nrim
            + np.float32(0.36) * tx_nucl
            + np.float32(0.065) * tx_cgran
            + np.float32(0.085) * tx_dgran
            + np.float32(0.38) * tx_debris
        ).astype(np.float32)
        np.clip(tx_opd, 0.0, None, out=tx_opd)

        tx_abs = (
            np.float32(0.018) * tx_glia_b
            + np.float32(0.040) * tx_glia_s
            + np.float32(0.025) * tx_cones
            + np.float32(0.055) * tx_soma
            + np.float32(0.11) * tx_dend
            + np.float32(0.09) * tx_fine
            + np.float32(0.15) * tx_beads
            + np.float32(0.095) * tx_nrim
            + np.float32(0.25) * tx_nucl
            + np.float32(0.10) * tx_dgran
            + np.float32(0.16) * tx_debris
        ).astype(np.float32)
        np.clip(tx_abs, 0.0, None, out=tx_abs)

        tx_scat = (
            np.float32(0.05) * tx_glia_s
            + np.float32(0.07) * tx_cones
            + np.float32(0.10) * tx_dend
            + np.float32(0.08) * tx_fine
            + np.float32(0.26) * tx_beads
            + np.float32(0.16) * tx_nrim
            + np.float32(0.38) * tx_nucl
            + np.float32(0.20) * tx_dgran
            + np.float32(0.10) * np.abs(tx_cgran)
            + np.float32(0.56) * tx_debris
        ).astype(np.float32)
        np.clip(tx_scat, 0.0, None, out=tx_scat)

        self._tx_opd_full = tx_opd
        self._tx_abs_full = tx_abs
        self._tx_scat_full = tx_scat

        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def _render_map2(self):
        """Render cytosolic GFP / MAP2-GFP fluorescence at internal resolution.

        Uses the unified smooth-union 3D soma + conical dendritic hillock fields
        so every soma displays:
          - Authentic pyramidal, teardrop, multipolar, or fusiform silhouette
            flowing seamlessly via curved dendritic hillocks into primary dendrites
          - Continuous 3D cytoplasmic thickness profile with warm perinuclear
            enrichment and subtle darker ovoid nuclear exclusion shadow (~42% dip,
            matching live cytosolic GFP/GCaMP6f widefield microscopy — never a
            flat neon disc with a punched-out black hole!)
          - Multi-scale organic cytoplasmic mottling, subtle dendritic varicosities
            and spines, and soft widefield PSF + out-of-focus diffraction glow
        """
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        rng = np.random.default_rng(self._seed + 888)

        sig = np.zeros((ih, iw), dtype=np.float32)

        # ── 1. Faint background crossing distal dendrites (out-of-focus depth) ──
        bg_dend = np.zeros((ih, iw), dtype=np.float32)
        for pts_w, widths_w, is_dend, b_scale in self._bg_neurites:
            if not is_dend:
                continue
            n = len(pts_w)
            taper_b = np.linspace(1.0, 0.45, n, dtype=np.float32)
            vals = (36.0 * b_scale * taper_b).astype(np.float32)
            self._draw_tapered_polyline(bg_dend, pts_w, widths_w, vals, width_scale=0.88)
        sig += _fast_blur(bg_dend, 0.75 * s)

        # ── 2. In-focus curving dendrites, varicosities & spines ──
        dend_layer = np.zeros((ih, iw), dtype=np.float32)
        soma_layer = np.zeros((ih, iw), dtype=np.float32)
        nuc_excl_layer = np.zeros((ih, iw), dtype=np.float32)

        for ni, neuron in enumerate(self.neurons):
            expr = float(neuron.get("expr_map2", 1.0))
            seg_dists = neuron.get("seg_dist", [])
            sx0, sy0 = neuron["soma_x"], neuron["soma_y"]

            for si, (x0, y0, x1, y1, w, is_dend) in enumerate(neuron["segments"]):
                flat_idx = self._segment_idx[(ni, si)]
                pts_w, widths_w, _ = self._curved_paths[flat_idx]
                n = len(pts_w)
                if is_dend:
                    d0 = seg_dists[si] if si < len(seg_dists) else float(np.hypot(x0 - sx0, y0 - sy0))
                    seg_l = float(np.hypot(x1 - x0, y1 - y0))
                    ds_arr = d0 + np.linspace(0.0, seg_l, n, dtype=np.float32)
                    prox = np.exp(-ds_arr / 145.0)
                    caliber = np.clip(widths_w / 2.4, 0.28, 1.12)
                    # Smooth intensity gradient: bright proximal shaft tapering gracefully to delicate tips
                    vals = (expr * (26.0 + 104.0 * prox * (0.40 + 0.60 * caliber))).astype(np.float32)
                    self._draw_tapered_polyline(dend_layer, pts_w, widths_w, vals, width_scale=0.94)
                else:
                    vals = np.full(n, 7.0 * expr, dtype=np.float32)
                    self._draw_tapered_polyline(dend_layer, pts_w, widths_w, vals, width_scale=0.65)

            # Unified 3D concave soma + seamless conical dendritic hillocks
            sf = self._soma_fields[ni]
            x0, y0, x1, y1 = sf["x0"], sf["y0"], sf["x1"], sf["y1"]
            # Continuous 3D cytoplasmic fluorescence profile (thick perinuclear dome + gentle hillock taper)
            cyto_3d = sf["dome"] * (np.float32(1.0) + np.float32(0.24) * sf["peri_ring"])
            soma_val = cyto_3d * np.float32(152.0 * expr)
            np.maximum(soma_layer[y0:y1, x0:x1], soma_val, out=soma_layer[y0:y1, x0:x1])
            np.maximum(nuc_excl_layer[y0:y1, x0:x1], sf["nuc_3d"], out=nuc_excl_layer[y0:y1, x0:x1])

        # Delicate dendritic spine protrusions & subtle distal varicosities
        for (sx, sy, head_r, stype) in self.spines:
            ix, iy = self._s(sx), self._s(sy)
            ir = max(1, int(round(head_r * 0.62 * s)))
            if 0 <= ix < iw and 0 <= iy < ih:
                b = 48.0 if stype == "mushroom" else 30.0
                cv2.circle(dend_layer, (ix, iy), ir, b, -1, cv2.LINE_AA)

        # Gentle optical PSF on soma+hillocks and dendrites before seamless union
        soma_soft = _fast_blur(soma_layer, 0.38 * s)
        dend_soft = _fast_blur(dend_layer, 0.34 * s)
        arbor = np.maximum(soma_soft, dend_soft)

        # Multi-scale organic cytoplasmic mottling (ER/vesicular granularity + cytoskeletal texture)
        t_fine_h, t_fine_w = max(16, ih // 2), max(16, iw // 2)
        t_fine = rng.normal(0.0, 1.0, (t_fine_h, t_fine_w)).astype(np.float32)
        t_fine = cv2.GaussianBlur(t_fine, (0, 0), 0.75 * max(1, s // 2))
        t_fine = cv2.resize(t_fine, (iw, ih), interpolation=cv2.INTER_LINEAR)
        t_fine /= (float(t_fine.std()) + 1e-6)

        t_med_h, t_med_w = max(16, ih // 4), max(16, iw // 4)
        t_med = rng.normal(0.0, 1.0, (t_med_h, t_med_w)).astype(np.float32)
        t_med = cv2.GaussianBlur(t_med, (0, 0), 1.4 * max(1, s // 4))
        t_med = cv2.resize(t_med, (iw, ih), interpolation=cv2.INTER_LINEAR)
        t_med /= (float(t_med.std()) + 1e-6)

        tex_mod = np.clip(1.0 + 0.11 * t_fine + 0.09 * t_med, 0.70, 1.30)
        self._map2_tex_mod = tex_mod
        arbor *= tex_mod

        # Subtle, realistic 3D ovoid nuclear exclusion shadow (~54% attenuation over
        # the ovoid nucleus — clearly legible darker ovoid shadow framed by warm
        # perinuclear cytoplasm, NEVER a harsh black punched donut hole or flat neon disc!)
        nuc_soft = np.clip(_fast_blur(nuc_excl_layer, 0.36 * s), 0.0, 1.0)
        arbor *= (1.0 - 0.54 * nuc_soft)

        sig += arbor

        # Authentic widefield diffraction PSF halo around bright somata & proximal trunks
        glow_near = _fast_blur(sig, 2.2 * s)
        glow_wide = _fast_blur(sig, 7.0 * s)
        sig = sig + 0.09 * glow_near + 0.06 * glow_wide

        # Photographic soft-knee highlight compression (keeps 3D soma & nuclear shading crisp!)
        over = np.maximum(sig - 185.0, 0.0)
        sig = np.where(sig > 185.0, 185.0 + 48.0 * np.tanh(over / 48.0), sig)

        # Faint clean dark floor
        bg_h, bg_w = max(16, ih // (8 * s)), max(16, iw // (8 * s))
        bg_var = rng.normal(0.0, 0.65, (bg_h, bg_w)).astype(np.float32)
        sig = sig + 2.8 + cv2.resize(bg_var, (iw, ih), interpolation=cv2.INTER_LINEAR)

        return np.clip(sig, 0.0, 255.0).astype(np.uint8)

    def _render_synaptophysin(self):
        """Render synaptophysin presynaptic immunofluorescence at internal res.

        Features:
          - Clean dark background with ultra-faint dendritic transport trace
          - Crisp diffraction-limited Gaussian presynaptic puncta clustering
            along curved dendritic shafts and perisomatic borders
          - Wide lognormal intensity spread (bright sparkling hotspots + delicate
            dim puncta) + bright axonal varicosities
          - Subtle faint background puncta along crossing axons and gentle
            out-of-focus neuropil haze
        """
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        rng = np.random.default_rng(self._seed + 779)

        img = np.full((ih, iw), 3.0, dtype=np.float32)

        # ── 1. Ultra-faint dendrite shaft trace ──
        shaft = np.zeros((ih, iw), dtype=np.float32)
        for ni, neuron in enumerate(self.neurons):
            for si, (x0, y0, x1, y1, w, is_dend) in enumerate(neuron["segments"]):
                if is_dend:
                    scaled, _, _ = self._curved_pts_internal(ni, si)
                    cv2.polylines(shaft, [scaled], False, 4.0,
                                  max(1, int(round(0.60 * w * s))), cv2.LINE_AA)
        img += _fast_blur(shaft, 0.65 * s)

        # ── 2. Subtle faint puncta along off-field crossing neurites ──
        bg_xs, bg_ys, bg_amps = [], [], []
        for pts_w, _, is_dend, b_scale in self._bg_neurites:
            n_pts = len(pts_w)
            if n_pts < 3:
                continue
            n_bg_p = max(1, int(rng.poisson(n_pts * 0.42)))
            idxs = rng.integers(0, n_pts - 1, size=n_bg_p)
            fracs = rng.random(n_bg_p).astype(np.float32)
            px = pts_w[idxs, 0] + fracs * (pts_w[idxs + 1, 0] - pts_w[idxs, 0])
            py = pts_w[idxs, 1] + fracs * (pts_w[idxs + 1, 1] - pts_w[idxs, 1])
            px += rng.normal(0.0, 0.75, size=n_bg_p).astype(np.float32)
            py += rng.normal(0.0, 0.75, size=n_bg_p).astype(np.float32)
            amps = (rng.uniform(26.0, 72.0, size=n_bg_p) * b_scale).astype(np.float32)
            bg_xs.append(px * s)
            bg_ys.append(py * s)
            bg_amps.append(amps)

        if bg_xs:
            bg_layer = np.zeros((ih, iw), dtype=np.float32)
            sig_bg = max(1.0, 0.55 * s)
            gain_bg = 2.0 * np.pi * sig_bg * sig_bg
            self._splat_points(
                bg_layer,
                np.concatenate(bg_xs),
                np.concatenate(bg_ys),
                np.concatenate(bg_amps) * gain_bg,
            )
            img += cv2.GaussianBlur(bg_layer, (0, 0), sig_bg)

        # ── 3. Crisp diffraction-limited in-focus presynaptic puncta (GT) ──
        # Vectorized two-scale PSF splatting: identical to stamping 2D Gaussians
        # per punctum, ~20x faster at internal_scale=4!
        small_layer = np.zeros((ih, iw), dtype=np.float32)
        med_layer = np.zeros((ih, iw), dtype=np.float32)

        if self.puncta:
            p_arr = np.array(
                [(e[0], e[1], e[2], e[3] if len(e) > 3 else 1.0) for e in self.puncta],
                dtype=np.float32,
            )
            pxs = p_arr[:, 0] * s
            pys = p_arr[:, 1] * s
            brs = p_arr[:, 2]
            szs = p_arr[:, 3]

            # Add axonal en passant varicosities as crisp bright boutons
            v_pts = [
                (vx * s, vy * s, 215.0, 1.05)
                for n in self.neurons
                for (vx, vy) in n.get("varicosities", [])
            ]
            if v_pts:
                v_arr = np.array(v_pts, dtype=np.float32)
                pxs = np.concatenate([pxs, v_arr[:, 0]])
                pys = np.concatenate([pys, v_arr[:, 1]])
                brs = np.concatenate([brs, v_arr[:, 2]])
                szs = np.concatenate([szs, v_arr[:, 3]])

            sig_sm = max(1.0, 0.44 * s)
            sig_md = max(1.3, 0.62 * s)
            gain_sm = float(2.0 * np.pi * sig_sm * sig_sm)
            gain_md = float(2.0 * np.pi * sig_md * sig_md)

            is_small = szs < 1.02
            if np.any(is_small):
                self._splat_points(small_layer, pxs[is_small], pys[is_small],
                                   brs[is_small] * gain_sm)
            if np.any(~is_small):
                self._splat_points(med_layer, pxs[~is_small], pys[~is_small],
                                   brs[~is_small] * gain_md)

        puncta_layer = (
            cv2.GaussianBlur(small_layer, (0, 0), max(1.0, 0.44 * s))
            + cv2.GaussianBlur(med_layer, (0, 0), max(1.3, 0.62 * s))
        )

        # Soft highlight compression preserving crisp sparkle at both 10x and 40x
        puncta_layer = 255.0 * (1.0 - np.exp(-puncta_layer / 155.0)) * 1.18
        img += puncta_layer

        # ── 5. Subtle out-of-focus neuropil haze ──
        haze = _fast_blur(puncta_layer, 5.5 * s)
        img += 0.06 * haze

        # A handful of very faint, small out-of-focus puncta from adjacent Z-planes
        n_oof = int(rng.integers(10, 16))
        for _ in range(n_oof):
            ox = float(rng.uniform(0, iw))
            oy = float(rng.uniform(0, ih))
            sig_oof = float(rng.uniform(1.4, 2.4) * s)
            amp_oof = float(rng.uniform(8.0, 18.0))
            self._stamp_gaussian_spot(img, ox, oy, sig_oof, amp_oof, mode="add")

        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Modular Rig Optics Hooks ──

    def _crop_tx_field(self, arr: np.ndarray, tx_scale: int) -> tuple[np.ndarray, float, float, float]:
        """Crop a full-world float32 physical field to viewport with _mirror_tile support."""
        ih, iw = arr.shape[:2]
        out_w, out_h = self.viewport_width, self.viewport_height
        obj = self.current_objectiv
        fov_world = float(self._FOV_MAP.get(obj, min(512, self.width)))
        fov_int = int(round(fov_world * tx_scale))

        cx_world = int(self.camera_offset[0] + self._drift_accumulator[0]) + out_w // 2
        cy_world = int(self.camera_offset[1] + self._drift_accumulator[1]) + out_h // 2
        cx_int = int(cx_world * tx_scale)
        cy_int = int(cy_world * tx_scale)
        half = fov_int // 2

        if getattr(self, "_mirror_tile", False):
            x0 = cx_int - half
            y0 = cy_int - half
            px = max(1, 2 * (iw - 1))
            py = max(1, 2 * (ih - 1))
            rx = (np.arange(x0, x0 + fov_int, dtype=np.int64)) % px
            ry = (np.arange(y0, y0 + fov_int, dtype=np.int64)) % py
            ix = np.where(rx < iw, rx, px - rx).astype(np.intp)
            iy = np.where(ry < ih, ry, py - ry).astype(np.intp)
            crop = arr[iy][:, ix].copy()
        else:
            x0 = max(0, min(cx_int - half, iw - fov_int))
            y0 = max(0, min(cy_int - half, ih - fov_int))
            crop = arr[y0:y0 + fov_int, x0:x0 + fov_int].copy()
            if crop.shape[0] < fov_int or crop.shape[1] < fov_int:
                padded = np.zeros((fov_int, fov_int), dtype=np.float32)
                padded[:crop.shape[0], :crop.shape[1]] = crop
                crop = padded

        if crop.shape[0] > out_h or crop.shape[1] > out_w:
            crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        elif crop.shape[0] < out_h or crop.shape[1] < out_w:
            crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        vp_scale = float(out_w) / float(max(fov_world, 1.0))
        x0_w = float(x0) / float(tx_scale)
        y0_w = float(y0) / float(tx_scale)
        return crop, vp_scale, x0_w, y0_w

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space physical OpticalPathField with live axonal transport vesicles."""
        tx_s = int(getattr(self, "_tx_scale", max(1, min(self.internal_scale, 2))))
        opd, vp_scale, x0_w, y0_w = self._crop_tx_field(self._tx_opd_full, tx_s)
        absorb, _, _, _ = self._crop_tx_field(self._tx_abs_full, tx_s)
        scatter, _, _, _ = self._crop_tx_field(self._tx_scat_full, tx_s)

        # Overlay live gliding axonal/dendritic transport vesicles onto physical fields
        vesicles = getattr(self, "_transport_vesicles", None)
        if vesicles:
            tracks = self._transport_tracks
            out_h, out_w = opd.shape[:2]
            for v in vesicles:
                pts, cum, total_l = tracks[v["track"]]
                sv = float(np.clip(v["s"], 0.0, total_l))
                idx = int(np.searchsorted(cum, sv, side="right")) - 1
                idx = max(0, min(idx, len(pts) - 2))
                seg_d = max(float(cum[idx + 1] - cum[idx]), 1e-5)
                frac = (sv - float(cum[idx])) / seg_d
                wx = float(pts[idx, 0] + frac * (pts[idx + 1, 0] - pts[idx, 0]))
                wy = float(pts[idx, 1] + frac * (pts[idx + 1, 1] - pts[idx, 1]))
                vx = (wx - x0_w) * vp_scale
                vy = (wy - y0_w) * vp_scale
                if not (2.0 <= vx < out_w - 2.0 and 2.0 <= vy < out_h - 2.0):
                    continue
                r_px = max(0.85, float(v["r"]) * vp_scale)
                sig_v = max(0.75, r_px * 0.65)
                amp_v = float(v["amp"])
                self._stamp_gaussian_spot(opd, vx, vy, sig_v, 0.24 * amp_v, mode="add")
                self._stamp_gaussian_spot(
                    absorb, vx, vy, sig_v,
                    (0.05 if v["bright"] else 0.14) * amp_v, mode="add",
                )
                self._stamp_gaussian_spot(
                    scatter, vx, vy, sig_v,
                    (0.45 if v["bright"] else 0.28) * amp_v, mode="add",
                )

        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=vp_scale)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without baked dark pedestal or noise."""
        if mode_id in (1, 2):
            saved_mode = self.mode
            try:
                self.mode = mode_id
                full = self._render_for_mode(mode_id)
                vp = self._crop_fov(full)
            finally:
                self.mode = saved_mode
            if vp.ndim == 3:
                vp = cv2.cvtColor(vp, cv2.COLOR_BGR2GRAY)
            floor = np.float32(2.8 if mode_id == 1 else 3.0)
            return np.maximum(vp.astype(np.float32) - floor, np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    # ── Pipeline & Runtime Rendering ──

    def _render_for_mode(self, mode):
        if mode == 0:
            return self._bf_full
        elif mode == 1:
            if self._calcium_enabled:
                if (self._map2_dimmed_cache is None
                        or self._map2_dimmed_factor != self._ca_base_dim):
                    if self._ca_base_dim < 1.0:
                        self._map2_dimmed_cache = np.clip(
                            self._map2_full.astype(np.float32) * self._ca_base_dim,
                            0, 255,
                        ).astype(np.uint8)
                    else:
                        self._map2_dimmed_cache = self._map2_full
                    self._map2_dimmed_factor = self._ca_base_dim
                full = self._map2_dimmed_cache
                if np.any(self._ca_levels > 0.05):
                    full = self._overlay_calcium(full)
                return full
            return self._map2_full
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

    def _crop_fov(self, full):
        """Crop FOV and overlay live axonal/dendritic vesicle transport at viewport res."""
        vp = super()._crop_fov(full)
        vesicles = getattr(self, "_transport_vesicles", None)
        if not vesicles or self.mode not in (0, 2):
            return vp
        tracks = self._transport_tracks
        out_h, out_w = vp.shape[:2]
        obj = self.current_objectiv
        fov_world = float(self._FOV_MAP.get(obj, min(512, self.width)))
        s = self.internal_scale
        fov_int = int(fov_world * s)
        cx_world = int(self.camera_offset[0] + self._drift_accumulator[0]) + out_w // 2
        cy_world = int(self.camera_offset[1] + self._drift_accumulator[1]) + out_h // 2
        half = fov_int // 2
        x0_int = max(0, min(int(cx_world * s) - half, self._iw - fov_int))
        y0_int = max(0, min(int(cy_world * s) - half, self._ih - fov_int))
        x0_w = x0_int / float(s)
        y0_w = y0_int / float(s)
        px_per_w = float(out_w) / fov_world

        canvas = vp.astype(np.float32) if vp.ndim == 2 else vp[:, :, 0].astype(np.float32)
        for v in vesicles:
            pts, cum, total_l = tracks[v["track"]]
            sv = float(np.clip(v["s"], 0.0, total_l))
            idx = int(np.searchsorted(cum, sv, side="right")) - 1
            idx = max(0, min(idx, len(pts) - 2))
            seg_d = max(float(cum[idx + 1] - cum[idx]), 1e-5)
            frac = (sv - float(cum[idx])) / seg_d
            wx = float(pts[idx, 0] + frac * (pts[idx + 1, 0] - pts[idx, 0]))
            wy = float(pts[idx, 1] + frac * (pts[idx + 1, 1] - pts[idx, 1]))
            vx = (wx - x0_w) * px_per_w
            vy = (wy - y0_w) * px_per_w
            if not (2.0 <= vx < out_w - 2.0 and 2.0 <= vy < out_h - 2.0):
                continue
            r_px = max(0.85, float(v["r"]) * px_per_w)
            if self.mode == 0:
                # Tiny gliding bright-refractile or phase-dark axonal/dendritic vesicle puncta
                amp = float(v["amp"]) * (36.0 if v["bright"] else -38.0)
                self._stamp_gaussian_spot(canvas, vx, vy, max(0.75, r_px * 0.65), amp, mode="add")
            elif self.mode == 2:
                # Subtle trafficking synaptic vesicle packet along neurites
                amp = float(v["amp"]) * 52.0
                self._stamp_gaussian_spot(canvas, vx, vy, max(0.85, r_px * 0.72), amp, mode="add")

        out_u8 = np.clip(canvas, 0.0, 255.0).astype(np.uint8)
        return cv2.merge([out_u8, out_u8, out_u8]) if vp.ndim == 3 else out_u8

    def _apply_pipeline(self, viewport: np.ndarray,
                        exposure: float) -> np.ndarray:
        """Apply OpticalPipeline (PSF, modality, STED, AO, chromatic, vignette,
        bleaching) followed by fast realistic sCMOS shot + read noise.
        """
        out = super()._apply_pipeline(viewport, exposure)

        if not np.any(out):
            return out

        mode = self.mode
        if mode in self._cam_noise_params:
            read_std, photon_k, offset = self._cam_noise_params[mode]
            rng = self._cam_rng[mode]
            exp_factor = max(float(exposure) / 50.0, 0.1)
            eff_photon_k = photon_k / float(np.sqrt(exp_factor))

            f = out.astype(np.float32)
            if offset > 0.0:
                f += offset
            noise = rng.standard_normal(f.shape, dtype=np.float32)
            f += noise * (read_std + eff_photon_k * np.sqrt(np.maximum(f, 0.0)))
            out = np.clip(f, 0.0, 255.0).astype(np.uint8)
        return out

    def _handle_mask(self, mask):
        """Map SLM mask to world coordinates and apply ChR2 stimulation."""
        if np.any(mask):
            self._slm_mask = self._map_slm_to_world(mask)
        else:
            self._slm_mask = None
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
        """Scale signal linearly by exposure time and illumination intensity.

        At default exposure=50.0 and intensity=1.0, scale=1.0 (identity).
        """
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        if abs(scale - 1.0) < 1e-6:
            return viewport
        if scale <= 0.0:
            return np.zeros_like(viewport)
        return np.clip(
            viewport.astype(np.float32) * np.float32(scale), 0.0, 255.0
        ).astype(np.uint8)

    def _overlay_calcium(self, base_map2):
        """Add realistic GCaMP6f calcium transient glow to MAP2 image (non-destructive).

        Active neurons brighten smoothly across their exact cached 3D concave
        soma + conical dendritic hillock profile (preserving the subtle darker
        ovoid nuclear exclusion shadow and organic cytoplasmic mottling) plus
        back-propagating calcium along curved proximal dendrites, with soft-knee
        highlight compression so firing somata glow luminously without clipping
        into flat neon blobs.
        """
        s = self.internal_scale
        img = base_map2.astype(np.float32)
        tex_mod = getattr(self, "_map2_tex_mod", None)

        for i, neuron in enumerate(self.neurons):
            level = float(self._ca_levels[i])
            if level < 0.05:
                continue

            added = float(self._ca_peak * level)
            sf = self._soma_fields[i]
            x0, y0, x1, y1 = sf["x0"], sf["y0"], sf["x1"], sf["y1"]

            # 1. Unified 3D soma + conical hillock calcium flash with subtle nuclear shadow
            cyto_3d = sf["dome"] * (np.float32(1.0) + np.float32(0.24) * sf["peri_ring"])
            nuc_soft = _fast_blur(sf["nuc_3d"], 0.36 * s)
            soma_sig = cyto_3d * (np.float32(1.0) - np.float32(0.52) * nuc_soft)
            if tex_mod is not None:
                soma_sig = soma_sig * tex_mod[y0:y1, x0:x1]
            halo_blur = _fast_blur(soma_sig, 2.4 * s)

            # Soft-knee photographic compression keeps 3D soma & ovoid nuclear shading
            # crisp and legible even at peak GCaMP6f firing under 1.15x movie gain!
            roi = img[y0:y1, x0:x1] + np.float32(added * 0.56) * (soma_sig + np.float32(0.14) * halo_blur)
            over = np.maximum(roi - np.float32(148.0), np.float32(0.0))
            img[y0:y1, x0:x1] = np.where(
                roi > np.float32(148.0),
                np.float32(148.0) + np.float32(48.0) * np.tanh(over / np.float32(48.0)),
                roi,
            )

            # 2. Smooth back-propagating dendritic calcium beyond the hillock zone
            soma_wx = neuron["soma_x"]
            soma_wy = neuron["soma_y"]
            decay_length = 72.0

            for si, (x0s, y0s, x1s, y1s, w, is_dend) in enumerate(neuron["segments"]):
                if not is_dend:
                    continue
                mid_x = 0.5 * (x0s + x1s)
                mid_y = 0.5 * (y0s + y1s)
                dist = float(np.hypot(mid_x - soma_wx, mid_y - soma_wy))
                # Skip segments fully inside the soma core (already illuminated by sf["dome"])
                if dist < neuron["soma_r"] * 1.15:
                    continue
                atten = float(np.exp(-dist / decay_length))
                if atten < 0.06:
                    continue
                # Ramp in smoothly across the hillock-to-shaft transition (r ~ 14..28 world px)
                shaft_ramp = float(np.clip((dist - neuron["soma_r"] * 1.15) / 16.0, 0.25, 1.0))
                seg_bright = min(220.0, added * atten * 0.55 * shaft_ramp)
                thickness = max(2, int(round(w * 1.05 * s)))
                scaled, _, _ = self._curved_pts_internal(i, si)
                bx0 = max(0, int(scaled[:, 0, 0].min()) - thickness - 3)
                bx1 = min(self._iw, int(scaled[:, 0, 0].max()) + thickness + 4)
                by0 = max(0, int(scaled[:, 0, 1].min()) - thickness - 3)
                by1 = min(self._ih, int(scaled[:, 0, 1].max()) + thickness + 4)
                if bx1 > bx0 and by1 > by0:
                    local_pts = scaled.copy()
                    local_pts[:, 0, 0] -= bx0
                    local_pts[:, 0, 1] -= by0
                    seg_patch = np.zeros((by1 - by0, bx1 - bx0), dtype=np.float32)
                    cv2.polylines(seg_patch, [local_pts], False,
                                  seg_bright, thickness, cv2.LINE_AA)
                    seg_patch = _fast_blur(seg_patch, 0.35 * s)
                    roi_s = img[by0:by1, bx0:bx1] + seg_patch
                    over_s = np.maximum(roi_s - np.float32(195.0), np.float32(0.0))
                    img[by0:by1, bx0:bx1] = np.where(
                        roi_s > np.float32(195.0),
                        np.float32(195.0) + np.float32(52.0) * np.tanh(over_s / np.float32(52.0)),
                        roi_s,
                    )

        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Calcium, Synaptic Connectivity, Drugs, Optogenetics ──

    def enable_calcium_activity(self, frequency=0.08, decay_rate=0.45,
                                peak_intensity=220, spread_radius=25,
                                base_dim=0.30):
        """Enable GCaMP-like calcium transients (visible in MAP2 channel)."""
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
        self._map2_dimmed_cache = None

    def enable_synaptic_connections(self, connection_prob=0.3, max_distance=200,
                                    weight=0.6, delay=1,
                                    inhibitory_fraction=0.0,
                                    refractory=3.0):
        """Enable distance-dependent synaptic connectivity between neurons."""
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
                dist_factor = 1.0 - (dist / max_distance) ** 2
                if conn_rng.random() < connection_prob * dist_factor:
                    w = weight
                    if inhibitory_fraction > 0 and conn_rng.random() < inhibitory_fraction:
                        w = -weight * 0.5
                    self._synaptic_adj[i].append((j, w))

        total = sum(len(v) for v in self._synaptic_adj.values())
        self._n_synapses = total

    def get_connectivity_ground_truth(self):
        """Return connectivity graph for ground truth."""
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
        """Temperature-dependent rate factor for neural dynamics (Q10 ~ 2.5)."""
        temp = self._get_temperature()
        if temp < 10:
            return 0.05
        factor = 2.5 ** ((temp - 37) / 10.0)
        if temp > 42:
            factor *= max(0.05, 1.0 - (temp - 42) * 0.3)
        return factor

    def _apply_slm_stimulation(self):
        """ChR2 optogenetic stimulation: illuminated neurons fire."""
        if self._slm_mask is None or not self._calcium_enabled:
            return

        for i in range(self.n_neurons):
            n = self.neurons[i]
            sx = int(n["soma_x"])
            sy = int(n["soma_y"])
            if (0 <= sx < self.width and 0 <= sy < self.height
                    and self._slm_mask[sy, sx]):
                was_low = self._ca_levels[i] < 0.5
                if was_low:
                    self._ca_fire_log.append((self._ca_time, i))
                self._ca_levels[i] = 1.0
                self._ca_last_fire[i] = self._ca_time
                if was_low and self._synaptic_enabled:
                    for (post, w) in self._synaptic_adj.get(i, []):
                        delivery_t = self._ca_time + self._synaptic_delay
                        self._synaptic_queue.append((delivery_t, post, w))

    def _step_vesicles(self, dt: float) -> None:
        """Smoothly advance axonal/dendritic vesicle transport along neurite splines."""
        vesicles = getattr(self, "_transport_vesicles", None)
        if not vesicles or dt <= 0.0:
            return
        tracks = self._transport_tracks
        temp_factor = self._temp_rate_factor()
        eff_dt = float(dt) * temp_factor
        self._vesicle_time = getattr(self, "_vesicle_time", 0.0) + eff_dt
        for v in vesicles:
            _, _, total_l = tracks[v["track"]]
            if v["pause_t"] > 0.0:
                v["pause_t"] = max(0.0, v["pause_t"] - eff_dt)
                continue
            s_new = v["s"] + v["v"] * eff_dt
            if s_new < 0.0:
                s_new = -s_new
                v["v"] = abs(v["v"])
                v["pause_t"] = 0.6
            elif s_new > total_l:
                s_new = max(0.0, 2.0 * total_l - s_new)
                v["v"] = -abs(v["v"])
                v["pause_t"] = 0.6
            v["s"] = float(np.clip(s_new, 0.0, total_l))

    def step(self, dt: float = 1.0):
        """Advance dynamics by one timestep (vesicle transport + optional calcium activity)."""
        self._time += float(dt)
        self._accumulate_z_drift(dt)
        self._step_vesicles(dt)

        if not self._calcium_enabled:
            return

        temp_factor = self._temp_rate_factor()

        self._ca_time += dt
        self._update_drug_effect(dt)

        effective_decay = min(1.0, self._ca_decay * temp_factor)
        self._ca_levels *= (1.0 - effective_decay) ** dt

        base_freq = self._ca_frequency * temp_factor
        if self._drug_active and self._drug_name:
            profile = self._drug_profiles[self._drug_name]
            mult = profile["firing_mult"]
            eff_freq = base_freq * (1.0 + (mult - 1.0) * self._drug_effect)
            eff_freq = max(0.0, min(1.0, eff_freq))
        else:
            eff_freq = min(1.0, base_freq)

        if self._synaptic_enabled:
            pending = []
            for (fire_t, post_idx, w) in self._synaptic_queue:
                if self._ca_time >= fire_t:
                    time_since_fire = self._ca_time - self._ca_last_fire[post_idx]
                    if time_since_fire <= self._synaptic_refractory:
                        continue
                    self._ca_levels[post_idx] = np.clip(
                        self._ca_levels[post_idx] + w, 0.0, 1.0)
                    if self._ca_levels[post_idx] >= self._synaptic_fire_threshold:
                        self._ca_levels[post_idx] = 1.0
                        self._ca_last_fire[post_idx] = self._ca_time
                        self._ca_fire_log.append((self._ca_time, post_idx))
                        for (post2, w2) in self._synaptic_adj.get(post_idx, []):
                            delivery_t = self._ca_time + self._synaptic_delay
                            pending.append((delivery_t, post2, w2))
                else:
                    pending.append((fire_t, post_idx, w))
            self._synaptic_queue = pending

        fire_prob = min(1.0, eff_freq * dt)
        for i in range(self.n_neurons):
            if self._ca_levels[i] < 0.15:
                time_since_fire = self._ca_time - self._ca_last_fire[i]
                if time_since_fire < self._synaptic_refractory:
                    continue
                if self._ca_rng.random() < fire_prob:
                    self._ca_levels[i] = 1.0
                    self._ca_last_fire[i] = self._ca_time
                    self._ca_fire_log.append((self._ca_time, i))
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
                "fire_log": self._ca_fire_log[-50:],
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
