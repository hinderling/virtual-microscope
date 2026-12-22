"""
NeuronSim — Primary cultured hippocampal neuron simulation backend (DIV 14).

Simulates living dissociated primary hippocampal neurons growing over a flat
protoplasmic astrocyte feeder carpet, with:
  - Native physical ``OpticalPathField(opd, absorb, scatter)`` driving Zernike
    Phase-Contrast, Nomarski DIC, Köhler Brightfield, and Oblique Darkfield
    consistently across both ``neuron.cfg`` and ``MicroscopeRig``, with 3D
    axial focus sectioning across astrocyte, neurite, and soma/nucleolus planes.
  - Plump pyramidal, multipolar (stellate), and bipolar somata with translucent
    oval nuclei, prominent 3D nucleoli, perinuclear Golgi/organelle granules,
    smoothly tapering curved dendrites studded with dynamic mushroom/thin/stubby
    dendritic spines, and long crisscrossing axonal fascicles.
  - Real-time bidirectional kinesin/dynein axonal & dendritic vesicular transport
    (run–pause–reversal kinetics) visible in transmitted optics and synaptophysin
    fluorescence, alongside stationary presynaptic boutons apposed to spines.
  - Synaptically coupled excitatory/inhibitory integrate-and-fire bursting
    network with spontaneous network bursts, propagating back-propagating action
    potential (bAP) dendritic GCaMP6f Ca2+ waves (strictly preserving dark ovoid
    nuclear exclusion inside firing somata), ChR2 SLM optogenetic cascades,
    reversible Perfusion pharmacology (TTX / Bicuculline / Wash / Fix), and
    Temperature Q10 kinetics.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import (
    OpticalPathField,
    TransmittedOpticsEngine,
)

from ._culture import (
    build_astrocyte_carpet,
    draw_tapered_polyline,
    smin_poly,
    splat_points,
    stamp_gaussian_spot,
    wrap_angle,
)


class NeuronSim(SimBase):
    """Living DIV 14 hippocampal neuron culture over an astrocyte feeder carpet."""

    continuous = True
    wellplate_expand_world: int = 1024

    def __init__(
        self,
        n_neurons: int = 8,
        world_size: int = 512,
        seed: int = 42,
        viewport_width: int = 512,
        viewport_height: int = 512,
        neuron_types=None,
        density: str = "medium",
        internal_scale: int = 4,
    ):
        super().__init__(
            width=world_size,
            height=world_size,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            seed=seed,
            internal_scale=internal_scale,
            fixed_dt=1.0,
            auto_step=False,
            snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,
                ("mScarlet3(569/592)", "GREEN"): 2,
            },
        )

        self.n_neurons = int(n_neurons)
        self._seed = int(seed)
        self._dof_table[20] = 3.0

        # Static baked-field supersampling scale:
        #   2x for 512x512 worlds (1024x1024 -> crisp 4x MSAA, fast init)
        #   1x for expanded 1024x1024 wellplate worlds (<0.3s init/catch-up)
        self._render_scale = (
            min(2, max(1, int(internal_scale))) if max(world_size, world_size) <= 640 else 1
        )
        self._tx_scale = self._render_scale

        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }
        # Mode 0 renders through TransmittedOpticsEngine (which applies Köhler vignette),
        # so vignette=0.0 on pipeline[0] prevents double-vignetting while preserving
        # PSF, AO, SIM, modality, and sCMOS sensor noise.
        self._pipeline = {
            0: OpticalPipeline(psf_sigma=0.25, noise={}, vignette=0.0, rng_seed=seed + 600),
            1: OpticalPipeline(
                psf_sigma=0.42, noise={}, vignette=0.07, chromatic=chromatic_fl, rng_seed=seed + 601
            ),
            2: OpticalPipeline(
                psf_sigma=0.35, noise={}, vignette=0.07, chromatic=chromatic_fl, rng_seed=seed + 602
            ),
        }

        self._cam_rng = {
            0: np.random.default_rng(seed + 1600),
            1: np.random.default_rng(seed + 1601),
            2: np.random.default_rng(seed + 1602),
        }
        self._cam_noise_params = {
            # (read_std, photon_k, offset)
            0: (1.05, 0.11, 0.0),
            1: (1.25, 0.21, 1.4),
            2: (1.15, 0.22, 1.1),
        }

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
        self._vesicle_rng = np.random.default_rng(seed + 11007)
        self._spine_rng = np.random.default_rng(seed + 13009)
        self._local_tx_engine = TransmittedOpticsEngine(seed=seed + 2201)

        # Modular rig optics declarations
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("map2_gcamp", 1, "EGFP"),
            SampleFluorophore("synaptophysin", 2, "mScarlet3"),
        ]
        self._last_was_direct_vp = False
        self._state_version = 0

        # Build living hippocampal neuronal network & astrocyte feeder carpet
        self._generate_neurons(neuron_types)
        self._bake_static_fields()

        # Biophysical LIF/bursting electrophysiology & synaptic network (active by default!)
        self._fixed = False
        self._perfusion_prev_label = "Off"
        self._slm_mask = None
        self._slm_last_stim_time = -1e9
        self._snap_counter_auto = 0

        # Drug profiles (Perfusion=Drug -> ttx, Perfusion=Drug_B -> bicuculline)
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_washing_out = False
        self._drug_profiles = {
            "ttx": {
                "target_effect": 1.0,
                "onset_rate": 0.35,
                "washout_rate": 0.28,
                "firing_mult": 0.0,
                "ttx_block": 1.0,
                "gaba_block": 0.0,
                "exc_boost": 0.0,
                "description": "Na+ channel blocker (TTX) — silences firing while vesicular transport continues",
            },
            "bicuculline": {
                "target_effect": 1.0,
                "onset_rate": 0.35,
                "washout_rate": 0.25,
                "firing_mult": 3.4,
                "ttx_block": 0.0,
                "gaba_block": 1.0,
                "exc_boost": 1.65,
                "description": "GABA_A antagonist — disinhibition triggering synchronized high-amplitude network bursts",
            },
            "glutamate": {
                "target_effect": 1.0,
                "onset_rate": 0.22,
                "washout_rate": 0.14,
                "firing_mult": 4.0,
                "ttx_block": 0.0,
                "gaba_block": 0.2,
                "exc_boost": 1.4,
                "description": "Excitatory neurotransmitter — increases firing rate",
            },
            "gabazine": {
                "target_effect": 1.0,
                "onset_rate": 0.25,
                "washout_rate": 0.16,
                "firing_mult": 3.2,
                "ttx_block": 0.0,
                "gaba_block": 1.0,
                "exc_boost": 1.45,
                "description": "GABA_A antagonist — disinhibition, synchronized bursting",
            },
            "kcl": {
                "target_effect": 1.0,
                "onset_rate": 0.28,
                "washout_rate": 0.16,
                "firing_mult": 6.5,
                "ttx_block": 0.0,
                "gaba_block": 0.3,
                "exc_boost": 2.2,
                "description": "High-K+ depolarization — strong synchronized firing",
            },
        }

        # Enable biophysical LIF spiking & synaptic connectivity out of the box
        # (bright resting baseline base_dim=0.76 so t=0 MAP2-GFP is vivid like ref_fluo!)
        self.enable_calcium_activity(
            frequency=0.075,
            decay_rate=0.34,
            peak_intensity=235,
            spread_radius=36,
            base_dim=0.76,
        )
        self.enable_synaptic_connections(
            connection_prob=0.58,
            max_distance=295,
            weight=0.75,
            delay=1,
            inhibitory_fraction=0.22,
            refractory=3.0,
        )

    # ── Legacy contour helper (backwards compatibility) ──────────────────────

    def _pear_contour(self, cx, cy, r, apical_angle, n_pts=48):
        """Generate a pear-shaped contour for pyramidal neuron soma."""
        s = self.internal_scale
        angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        modulation = 1.0 - 0.2 * np.cos(angles - apical_angle)
        rx = r * s * modulation
        ry = r * s * 0.92 * modulation
        pts = np.stack([cx * s + rx * np.cos(angles), cy * s + ry * np.sin(angles)], axis=-1)
        return pts.astype(np.int32)

    def _soma_contour_world(self, neuron, scale_r: float = 1.0, n_pts: int = 72) -> np.ndarray:
        """Organic pyramidal / multipolar / bipolar soma outline in world px."""
        sx, sy = neuron["soma_x"], neuron["soma_y"]
        sr = neuron["soma_r"] * scale_r
        ntype = neuron["type"]
        angles = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)

        if ntype == "pyramidal":
            ap = neuron.get("apical_angle", -np.pi / 2.0)
            da = angles - ap
            mod = 1.0 + 0.14 * np.cos(da) - 0.05 * np.cos(2.0 * da) + 0.06 * np.cos(3.0 * da)
        elif ntype == "bipolar":
            ax = neuron.get("bipolar_angle", 0.0)
            da = angles - ax
            mod = 0.88 + 0.24 * np.cos(2.0 * da)
        else:
            p2 = neuron.get("shape_phase2", 0.0)
            p3 = neuron.get("shape_phase3", 1.0)
            mod = 1.0 + 0.08 * np.cos(2.0 * angles + p2) + 0.06 * np.cos(3.0 * angles + p3)

        for p_ang, p_width in neuron.get("primary_angles", []):
            dtheta = wrap_angle(angles - p_ang)
            pull = min(0.24, 0.06 + 0.052 * p_width)
            sigma_ang = 0.48 if p_width >= 2.8 else 0.42
            mod = mod + pull * np.exp(-0.5 * (dtheta / sigma_ang) ** 2)

        r = sr * mod
        return np.stack([sx + r * np.cos(angles), sy + r * np.sin(angles)], axis=-1).astype(
            np.float32
        )

    # ── Morphology generation ────────────────────────────────────────────────

    def _generate_neurons(self, neuron_types=None):
        """Generate primary hippocampal neurons with plump somata & curved arbors."""
        rng = self._rng
        margin = min(64, max(32, int(self.width * 0.125)))

        self.neurons = []
        positions = []
        target_min_dist = max(
            72.0,
            min(126.0, self.width / (math.sqrt(max(self.n_neurons, 1)) * 1.38)),
        )

        n_grid = max(1, int(math.ceil(math.sqrt(max(self.n_neurons, 1)))))
        cells = [(gx, gy) for gy in range(n_grid) for gx in range(n_grid)]
        rng.shuffle(cells)
        cell_w = (self.width - 2 * margin) / n_grid
        cell_h = (self.height - 2 * margin) / n_grid

        for i in range(self.n_neurons):
            placed = False
            if i < len(cells):
                gx, gy = cells[i]
                for _ in range(45):
                    x = margin + (gx + rng.uniform(0.12, 0.88)) * cell_w
                    y = margin + (gy + rng.uniform(0.12, 0.88)) * cell_h
                    if all(math.hypot(x - px, y - py) >= target_min_dist for px, py in positions):
                        positions.append((float(x), float(y)))
                        placed = True
                        break
            if not placed:
                for attempt in range(220):
                    md = target_min_dist * (0.70 if attempt > 130 else 1.0)
                    x = rng.uniform(margin, self.width - margin)
                    y = rng.uniform(margin, self.height - margin)
                    if all(math.hypot(x - px, y - py) >= md for px, py in positions):
                        positions.append((float(x), float(y)))
                        placed = True
                        break
            if not placed:
                positions.append(
                    (float(rng.uniform(margin, self.width - margin)),
                     float(rng.uniform(margin, self.height - margin)))
                )

        type_options = ["pyramidal", "stellate", "bipolar"]
        type_weights = [0.58, 0.28, 0.14]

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

        self._build_curved_paths()
        self._build_soma_fields()
        self._generate_bg_neurites(rng)
        self._generate_spines(rng)
        self._generate_puncta(rng)
        self._init_transport_vesicles(rng)

    def _build_neuron(self, sx: float, sy: float, ntype: str, rng) -> dict:
        """Build one DIV 14 hippocampal neuron with plump soma & graceful arbor."""
        neuron = {
            "type": ntype,
            "soma_x": float(sx),
            "soma_y": float(sy),
            "segments": [],       # (x0, y0, x1, y1, width, is_dendrite)
            "branch_points": [],
            "varicosities": [],
            "primary_angles": [], # (angle, root_width)
            "chains": [],         # contiguous segment-index chains
            "seg_w0": [],
            "seg_dist": [],       # path distance from soma at segment start
            "shape_phase2": float(rng.uniform(0, 2 * np.pi)),
            "shape_phase3": float(rng.uniform(0, 2 * np.pi)),
            "expr_map2": float(np.clip(np.exp(rng.normal(0.0, 0.18)), 0.72, 1.24)),
            "expr_phase": float(rng.uniform(0.92, 1.10)),
            "inhibitory": False,
        }

        if ntype == "pyramidal":
            # Plump pyramidal / triangular soma (matching reference scale!)
            soma_r = float(rng.uniform(14.8, 18.2))
            neuron["soma_r"] = soma_r
            apical_angle = float(rng.uniform(0, 2 * np.pi))
            neuron["apical_angle"] = apical_angle

            # Prominent curving apical dendrite with oblique branches & distal tuft
            ap_w = float(rng.uniform(3.2, 4.1))
            neuron["primary_angles"].append((apical_angle, ap_w))
            self._grow_dendrite(
                neuron, sx, sy, apical_angle,
                length=float(rng.uniform(185, 285)), width=ap_w,
                branch_prob=0.38, depth=0, max_depth=4, rng=rng,
                soma_r=soma_r, is_apical=True,
            )

            # 2-4 sweeping basal dendrites (clean pyramidal geometry, never spiky star!)
            n_basal = int(rng.integers(2, 5))
            basal_center = apical_angle + math.pi
            arc = math.radians(175.0)
            base_offsets = (
                np.linspace(-arc * 0.5, arc * 0.5, n_basal)
                if n_basal > 1
                else np.array([0.0])
            )
            for j in range(n_basal):
                angle = float(basal_center + base_offsets[j] + rng.uniform(-0.22, 0.22))
                bw = float(rng.uniform(2.1, 2.9))
                neuron["primary_angles"].append((angle, bw))
                self._grow_dendrite(
                    neuron, sx, sy, angle,
                    length=float(rng.uniform(125, 225)), width=bw,
                    branch_prob=0.35, depth=0, max_depth=3, rng=rng,
                    soma_r=soma_r,
                )

            # Long thin winding axon + fine collaterals
            axon_angle = float(basal_center + rng.normal(0, 0.55))
            self._grow_axon(
                neuron, sx, sy, axon_angle,
                length=float(rng.uniform(280, 460)), rng=rng,
                soma_r=soma_r, allow_collaterals=True,
            )

            nuc_shift = soma_r * 0.10
            neuron["nuc_x"] = float(sx - nuc_shift * math.cos(apical_angle))
            neuron["nuc_y"] = float(sy - nuc_shift * math.sin(apical_angle))
            neuron["nuc_r"] = float(soma_r * rng.uniform(0.54, 0.61))
            neuron["nuc_ecc"] = float(rng.uniform(0.80, 0.92))
            neuron["nuc_rot"] = float(apical_angle + rng.normal(0, 0.20))

        elif ntype == "stellate":
            soma_r = float(rng.uniform(13.2, 16.4))
            neuron["soma_r"] = soma_r
            n_dend = int(rng.integers(4, 6))
            base_ang = float(rng.uniform(0, 2 * np.pi))
            raw_gaps = rng.uniform(0.65, 1.38, size=n_dend)
            raw_gaps = raw_gaps / raw_gaps.sum() * (2.0 * math.pi)
            for angle in base_ang + np.cumsum(raw_gaps):
                dw = float(rng.uniform(2.0, 2.75))
                neuron["primary_angles"].append((float(angle), dw))
                self._grow_dendrite(
                    neuron, sx, sy, float(angle),
                    length=float(rng.uniform(125, 220)), width=dw,
                    branch_prob=0.34, depth=0, max_depth=3, rng=rng,
                    soma_r=soma_r,
                )

            axon_angle = float(rng.uniform(0, 2 * np.pi))
            self._grow_axon(
                neuron, sx, sy, axon_angle,
                length=float(rng.uniform(230, 390)), rng=rng,
                soma_r=soma_r, allow_collaterals=True,
            )

            neuron["nuc_x"] = float(sx + rng.normal(0, soma_r * 0.06))
            neuron["nuc_y"] = float(sy + rng.normal(0, soma_r * 0.06))
            neuron["nuc_r"] = float(soma_r * rng.uniform(0.54, 0.61))
            neuron["nuc_ecc"] = float(rng.uniform(0.82, 0.93))
            neuron["nuc_rot"] = float(rng.uniform(0, math.pi))

        else:  # bipolar
            soma_r = float(rng.uniform(11.8, 14.5))
            neuron["soma_r"] = soma_r
            angle1 = float(rng.uniform(0, math.pi))
            neuron["bipolar_angle"] = angle1
            angle2 = float(angle1 + math.pi + rng.normal(0, 0.18))
            for ang in (angle1, angle2):
                dw = float(rng.uniform(2.1, 2.8))
                neuron["primary_angles"].append((ang, dw))
                self._grow_dendrite(
                    neuron, sx, sy, ang,
                    length=float(rng.uniform(140, 240)), width=dw,
                    branch_prob=0.32, depth=0, max_depth=3, rng=rng,
                    soma_r=soma_r,
                )
            if rng.random() < 0.48:
                ang3 = float(
                    angle1 + (1.0 if rng.random() < 0.5 else -1.0) * rng.uniform(1.1, 1.85)
                )
                dw3 = float(rng.uniform(1.5, 2.1))
                neuron["primary_angles"].append((ang3, dw3))
                self._grow_dendrite(
                    neuron, sx, sy, ang3,
                    length=float(rng.uniform(75, 145)), width=dw3,
                    branch_prob=0.26, depth=0, max_depth=2, rng=rng,
                    soma_r=soma_r,
                )

            axon_angle = float(angle1 + math.pi / 2.0 + rng.normal(0, 0.42))
            self._grow_axon(
                neuron, sx, sy, axon_angle,
                length=float(rng.uniform(190, 320)), rng=rng,
                soma_r=soma_r, allow_collaterals=True,
            )

            neuron["nuc_x"] = float(sx + rng.normal(0, soma_r * 0.05))
            neuron["nuc_y"] = float(sy + rng.normal(0, soma_r * 0.05))
            neuron["nuc_r"] = float(soma_r * rng.uniform(0.53, 0.60))
            neuron["nuc_ecc"] = float(rng.uniform(0.68, 0.82))
            neuron["nuc_rot"] = float(angle1)

        # 1-2 prominent dark 3D nucleoli inside the pale translucent nucleus
        n_nucl = 1 if rng.random() < 0.68 else 2
        nucleoli = []
        base_a = float(rng.uniform(0, 2 * math.pi))
        for m in range(n_nucl):
            ang = base_a + m * math.pi + float(rng.uniform(-0.55, 0.55))
            dist_f = float(rng.uniform(0.06, 0.26)) if n_nucl == 1 else float(rng.uniform(0.24, 0.44))
            rad_f = float(rng.uniform(0.22, 0.30)) if m == 0 else float(rng.uniform(0.16, 0.23))
            nucleoli.append((ang, dist_f, rad_f))
        neuron["nucleoli"] = nucleoli

        return neuron

    def _grow_dendrite(
        self,
        neuron,
        x0,
        y0,
        angle,
        length,
        width,
        branch_prob,
        depth,
        max_depth,
        rng,
        soma_r=None,
        proximal_width=None,
        start_dist: float = 0.0,
        is_apical: bool = False,
    ):
        """Recursively grow a gracefully tapering sinuous dendrite with Rall Y-forks."""
        if depth > max_depth or length < 10.0:
            return
        if depth == 0 and soma_r is not None:
            x0 = x0 + 0.52 * soma_r * math.cos(angle)
            y0 = y0 + 0.52 * soma_r * math.sin(angle)
        if proximal_width is None:
            proximal_width = width

        tau_taper = 135.0 if is_apical else 108.0
        distal_floor = 0.56
        hillock_zone = 24.0

        remaining = float(length)
        cx, cy = float(x0), float(y0)
        dist_local = 0.0
        dist_total = float(start_dist)

        kappa = float(rng.normal(0.0, 0.007))
        curv_sigma = 0.010 if depth == 0 else 0.014
        max_kappa = 0.024 if depth == 0 else 0.034

        chain_indices = []
        local_w_mult = 1.0

        def _width_at(d_loc: float) -> float:
            taper = math.exp(-d_loc / tau_taper)
            bw = max(distal_floor, proximal_width * local_w_mult * taper)
            if depth == 0 and d_loc < hillock_zone:
                flare = 0.85 * math.exp(-((d_loc / 11.0) ** 1.4))
                bw *= 1.0 + flare
            return bw

        min_branch_dist = (soma_r * 1.45) if (depth == 0 and soma_r is not None) else 15.0
        dist_since_branch = 0.0

        while remaining > 5.0:
            seg = min(float(rng.uniform(10.0, 15.0)), remaining)
            kappa = 0.58 * kappa + float(rng.normal(0.0, curv_sigma))
            if kappa < -max_kappa:
                kappa = -max_kappa
            elif kappa > max_kappa:
                kappa = max_kappa
            angle = float(angle + kappa * seg + rng.normal(0.0, 0.048))

            nx = cx + seg * math.cos(angle)
            ny = cy + seg * math.sin(angle)

            hit_border = (
                nx < 1.5 or nx > self.width - 1.5 or ny < 1.5 or ny > self.height - 1.5
            )
            nx = 1.5 if nx < 1.5 else (self.width - 1.5 if nx > self.width - 1.5 else nx)
            ny = 1.5 if ny < 1.5 else (self.height - 1.5 if ny > self.height - 1.5 else ny)
            actual_seg = math.hypot(nx - cx, ny - cy)
            if actual_seg < 2.0:
                break

            w0 = _width_at(dist_local)
            w1 = _width_at(dist_local + actual_seg)
            var_mod = float(rng.uniform(0.92, 1.08))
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

            can_branch = (
                remaining > 18.0
                and dist_local >= min_branch_dist
                and dist_since_branch >= 16.0
                and depth < max_depth
            )
            if can_branch and rng.random() < branch_prob:
                neuron["branch_points"].append((nx, ny))
                dist_since_branch = 0.0
                side = 1.0 if rng.random() < 0.5 else -1.0
                fork_angle = float(rng.uniform(0.32, 0.78))
                branch_angle = angle + side * fork_angle
                angle -= side * float(rng.uniform(0.08, 0.22))
                kappa = -side * float(rng.uniform(0.002, 0.008))

                parent_local_w = _width_at(dist_local)
                daughter_w = max(distal_floor, parent_local_w * float(rng.uniform(0.68, 0.84)))
                local_w_mult *= 0.87

                daughter_len = remaining * float(rng.uniform(0.65, 0.96))
                self._grow_dendrite(
                    neuron, nx, ny, branch_angle,
                    length=daughter_len,
                    width=daughter_w,
                    branch_prob=branch_prob * 0.82,
                    depth=depth + 1, max_depth=max_depth, rng=rng,
                    proximal_width=daughter_w,
                    start_dist=dist_total,
                )

            cx, cy = nx, ny

        if chain_indices:
            neuron["chains"].append(chain_indices)

    def _grow_axon(
        self,
        neuron,
        x0,
        y0,
        angle,
        length,
        rng,
        soma_r=None,
        allow_collaterals: bool = True,
        depth: int = 0,
    ):
        """Grow a long, smooth, delicate winding axon with en passant varicosities."""
        if soma_r is not None:
            x0 = x0 + 0.70 * soma_r * math.cos(angle)
            y0 = y0 + 0.70 * soma_r * math.sin(angle)

        cx, cy = float(x0), float(y0)
        remaining = float(length)
        base_w = 0.66 if depth == 0 else 0.54
        hillock_zone = 15.0
        dist_from_start = 0.0
        varicosity_interval = float(rng.uniform(14.0, 24.0))
        dist_since_var = 0.0
        dist_since_coll = 0.0

        kappa = float(rng.normal(0.0, 0.010))
        chain_indices = []

        while remaining > 6.0:
            seg = min(float(rng.uniform(12.0, 18.0)), remaining)
            kappa = 0.64 * kappa + float(rng.normal(0.0, 0.014))
            if kappa < -0.036:
                kappa = -0.036
            elif kappa > 0.036:
                kappa = 0.036
            angle = float(angle + kappa * seg + rng.normal(0.0, 0.05))

            nx = cx + seg * math.cos(angle)
            ny = cy + seg * math.sin(angle)

            hit_border = (
                nx < 1.5 or nx > self.width - 1.5 or ny < 1.5 or ny > self.height - 1.5
            )
            nx = 1.5 if nx < 1.5 else (self.width - 1.5 if nx > self.width - 1.5 else nx)
            ny = 1.5 if ny < 1.5 else (self.height - 1.5 if ny > self.height - 1.5 else ny)
            actual_seg = math.hypot(nx - cx, ny - cy)
            if actual_seg < 2.0:
                break

            if depth == 0 and soma_r is not None and dist_from_start < hillock_zone:
                t_h = dist_from_start / hillock_zone
                w0 = base_w + (1.4 - base_w) * (1.0 - t_h)
                w1 = base_w + (1.4 - base_w) * max(0.0, 1.0 - (dist_from_start + actual_seg) / hillock_zone)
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
            if dist_since_var >= varicosity_interval and dist_from_start > 16.0:
                neuron["varicosities"].append((nx, ny))
                dist_since_var = 0.0
                varicosity_interval = float(rng.uniform(14.0, 24.0))

            remaining -= actual_seg
            dist_from_start += actual_seg

            if hit_border:
                break

            if (
                allow_collaterals
                and depth == 0
                and dist_from_start > 36.0
                and dist_since_coll > 42.0
                and remaining > 32.0
                and rng.random() < 0.32
            ):
                dist_since_coll = 0.0
                side = 1.0 if rng.random() < 0.5 else -1.0
                coll_angle = angle + side * float(rng.uniform(0.45, 1.15))
                self._grow_axon(
                    neuron, nx, ny, coll_angle,
                    length=float(rng.uniform(80.0, 190.0)),
                    rng=rng, soma_r=None,
                    allow_collaterals=False, depth=1,
                )

            cx, cy = nx, ny

        if chain_indices:
            neuron["chains"].append(chain_indices)

    def _generate_bg_neurites(self, rng):
        """Generate delicate crossing axonal fascicles & distal dendrites from off-field neighbors."""
        self._bg_neurites = []  # (pts_world, widths, is_dend, brightness_scale)
        area_scale = math.sqrt((self.width * self.height) / float(512 * 512))
        n_filaments = int(round(rng.integers(38, 52) * area_scale))

        def _trace(x, y, ang, total_len, base_w, is_dend, b_scale, can_branch):
            pts = [(x, y)]
            widths = [base_w]
            kappa = float(rng.normal(0.0, 0.008))
            traveled = 0.0
            ds = 7.5
            branched = False
            while traveled < total_len:
                kappa = 0.64 * kappa + float(rng.normal(0.0, 0.011))
                if kappa < -0.028:
                    kappa = -0.028
                elif kappa > 0.028:
                    kappa = 0.028
                ang += kappa * ds + float(rng.normal(0.0, 0.036))
                x += ds * math.cos(ang)
                y += ds * math.sin(ang)
                pts.append((x, y))
                taper = math.exp(-traveled / 210.0) if is_dend else 1.0
                cur_w = max(0.42, base_w * taper)
                widths.append(cur_w)
                traveled += ds
                if (
                    can_branch
                    and not branched
                    and traveled > 55.0
                    and (total_len - traveled) > 45.0
                    and rng.random() < 0.28
                ):
                    branched = True
                    side = 1.0 if rng.random() < 0.5 else -1.0
                    _trace(
                        x, y, ang + side * float(rng.uniform(0.35, 0.80)),
                        (total_len - traveled) * float(rng.uniform(0.55, 0.85)),
                        max(0.42, cur_w * 0.74), is_dend, b_scale * 0.85,
                        can_branch=False,
                    )
                if x < -14 or x > self.width + 14 or y < -14 or y > self.height + 14:
                    break
            if len(pts) >= 4:
                pts_arr = np.array(pts, dtype=np.float32)
                w_arr = np.array(widths, dtype=np.float32)
                self._bg_neurites.append((pts_arr, w_arr, is_dend, b_scale))
                # Occasional loose companion axon forming a delicate 2-fiber fascicle
                if not is_dend and rng.random() < 0.28 and len(pts) >= 8:
                    diffs = np.gradient(pts_arr, axis=0)
                    norms = np.hypot(diffs[:, 0], diffs[:, 1])[:, None] + 1e-5
                    nx_v = -diffs[:, 1:2] / norms
                    ny_v = diffs[:, 0:1] / norms
                    t_param = np.linspace(0.0, 1.0, len(pts_arr), dtype=np.float32)
                    sep = (1.6 + 1.8 * np.sin(np.pi * t_param + float(rng.uniform(0, 2.0))))[:, None]
                    side_f = 1.0 if rng.random() < 0.5 else -1.0
                    pts_pair = pts_arr + side_f * sep * np.hstack([nx_v, ny_v])
                    self._bg_neurites.append(
                        (pts_pair.astype(np.float32), w_arr * 0.86, False, b_scale * 0.82)
                    )

        for i in range(n_filaments):
            edge = i % 4
            if edge == 0:
                x, y = 0.0, float(rng.uniform(8, self.height - 8))
                ang = float(rng.uniform(-0.70, 0.70))
            elif edge == 1:
                x, y = float(self.width), float(rng.uniform(8, self.height - 8))
                ang = float(math.pi + rng.uniform(-0.70, 0.70))
            elif edge == 2:
                x, y = float(rng.uniform(8, self.width - 8)), 0.0
                ang = float(math.pi / 2.0 + rng.uniform(-0.70, 0.70))
            else:
                x, y = float(rng.uniform(8, self.width - 8)), float(self.height)
                ang = float(-math.pi / 2.0 + rng.uniform(-0.70, 0.70))

            is_dend = i < int(n_filaments * 0.28)
            total_len = float(rng.uniform(180, self.width * 0.92))
            base_w = float(rng.uniform(0.85, 1.40)) if is_dend else float(rng.uniform(0.46, 0.72))
            b_scale = float(rng.uniform(0.48, 0.88)) if is_dend else float(rng.uniform(0.68, 1.06))
            _trace(x, y, ang, total_len, base_w, is_dend, b_scale, can_branch=True)

    # ── Smooth Catmull-Rom curved splines ────────────────────────────────────

    def _build_curved_paths(self):
        """Build C1-continuous Catmull-Rom splines for every neurite segment."""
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
                ctrl_w = [
                    float(seg_w0[chain[0]]) if chain[0] < len(seg_w0) else float(segs[chain[0]][4])
                ]
                for si in chain:
                    _, _, x1, y1, w, _ = segs[si]
                    ctrl.append(np.array([x1, y1], dtype=np.float32))
                    ctrl_w.append(float(w))

                K = len(chain)
                for k, si in enumerate(chain):
                    visited.add(si)
                    _, _, _, _, _, is_dend = segs[si]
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
                        amp = float(rng.normal(0.0, 0.26 if is_dend else 0.18))
                        wave = amp * np.sin(np.pi * ts)
                        pts[:, 0] += px * wave
                        pts[:, 1] += py * wave

                    wa, wb = ctrl_w[k], ctrl_w[k + 1]
                    base_widths = wa + (wb - wa) * ts
                    raw = rng.normal(0.0, 1.0, size=n_sub + 1).astype(np.float32)
                    pad = np.concatenate([[raw[0]], raw, [raw[-1]]])
                    smooth = np.convolve(
                        pad, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="valid"
                    )
                    widths = np.maximum(0.46, base_widths * (1.0 + 0.09 * smooth)).astype(
                        np.float32
                    )
                    self._curved_paths[base_flat + si] = (pts.astype(np.float32), widths, is_dend)

            for si in range(n_segs):
                if si not in visited:
                    x0, y0, x1, y1, w, is_dend = segs[si]
                    self._curved_paths[base_flat + si] = (
                        np.array([[x0, y0], [x1, y1]], dtype=np.float32),
                        np.array([w, w], dtype=np.float32),
                        is_dend,
                    )

    def _build_soma_fields(self):
        """Build unified smooth-union 3D soma + conical dendritic hillock SDF fields."""
        rs = self._render_scale
        # Evaluate smooth SDFs at 1 px/world-px (~4x faster init, zero visual loss!)
        s_eval = 1
        rh, rw = self.height * rs, self.width * rs
        self._soma_fields = []

        for ni, neuron in enumerate(self.neurons):
            sx = float(neuron["soma_x"])
            sy = float(neuron["soma_y"])
            sr = float(neuron["soma_r"])
            ntype = neuron["type"]

            pad_w = max(42.0, sr * 3.2)
            wx0 = max(0.0, math.floor(sx - pad_w))
            wy0 = max(0.0, math.floor(sy - pad_w))
            wx1 = min(float(self.width), math.ceil(sx + pad_w))
            wy1 = min(float(self.height), math.ceil(sy + pad_w))

            rx0 = int(round(wx0 * rs))
            ry0 = int(round(wy0 * rs))
            rx1 = min(rw, int(round(wx1 * rs)))
            ry1 = min(rh, int(round(wy1 * rs)))
            ph = max(4, ry1 - ry0)
            pw = max(4, rx1 - rx0)

            eh = max(8, int(round((wy1 - wy0) * s_eval)))
            ew = max(8, int(round((wx1 - wx0) * s_eval)))
            gx = np.linspace(wx0 + 0.5 / s_eval, wx1 - 0.5 / s_eval, ew, dtype=np.float32)
            gy = np.linspace(wy0 + 0.5 / s_eval, wy1 - 0.5 / s_eval, eh, dtype=np.float32)
            X, Y = np.meshgrid(gx, gy)
            dx = X - np.float32(sx)
            dy = Y - np.float32(sy)
            r_grid = np.hypot(dx, dy)
            ang = np.arctan2(dy, dx)

            # 1. Plump, sculpted concave-triangular pyramidal / multipolar / fusiform soma core
            if ntype == "pyramidal":
                ap = float(neuron.get("apical_angle", -math.pi / 2.0))
                da = ang - np.float32(ap)
                r_core = np.float32(sr) * (
                    np.float32(0.91)
                    + np.float32(0.15) * np.cos(da)
                    - np.float32(0.05) * np.cos(np.float32(2.0) * da)
                    + np.float32(0.07) * np.cos(np.float32(3.0) * da)
                )
                d_soma = r_grid - r_core
                k_blend = 5.2
            elif ntype == "bipolar":
                ax_a = float(neuron.get("bipolar_angle", 0.0))
                ca, sa = np.float32(math.cos(ax_a)), np.float32(math.sin(ax_a))
                u = dx * ca + dy * sa
                v = -dx * sa + dy * ca
                rx = np.float32(sr * 1.08)
                ry = np.float32(sr * 0.74)
                q = np.hypot(u / rx, v / ry)
                d_soma = (q - np.float32(1.0)) * np.float32(0.5 * (rx + ry))
                k_blend = 3.8
            else:
                p2 = np.float32(neuron.get("shape_phase2", 0.0))
                p3 = np.float32(neuron.get("shape_phase3", 1.0))
                r_core = np.float32(sr) * (
                    np.float32(0.90)
                    + np.float32(0.06) * np.cos(np.float32(2.0) * ang + p2)
                    + np.float32(0.05) * np.cos(np.float32(3.0) * ang + p3)
                )
                d_soma = r_grid - r_core
                k_blend = 4.4

            # 2. Smooth-union curved primary dendritic hillock capsules
            d_union = d_soma.copy()
            max_hillock_dist = pad_w - 4.0

            for chain in neuron.get("chains", []):
                if not chain:
                    continue
                first_si = chain[0]
                fx0, fy0, _, _, _, is_dend = neuron["segments"][first_si]
                if math.hypot(fx0 - sx, fy0 - sy) > sr * 1.15:
                    continue

                poly_pts = [np.array([sx, sy], dtype=np.float32)]
                poly_w = [float(neuron["segments"][first_si][4])]
                s_cum = [0.0]
                is_apical_chain = (
                    ntype == "pyramidal"
                    and is_dend
                    and abs(wrap_angle(math.atan2(fy0 - sy, fx0 - sx) - neuron.get("apical_angle", 0.0)))
                    < 0.48
                )

                for si in chain:
                    flat_idx = self._segment_idx[(ni, si)]
                    pts_c, widths_c, _ = self._curved_paths[flat_idx]
                    for m in range(len(pts_c)):
                        p = pts_c[m]
                        step_d = math.hypot(float(p[0] - poly_pts[-1][0]), float(p[1] - poly_pts[-1][1]))
                        if step_d < 0.8:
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

                d_branch = np.full((eh, ew), 1e4, dtype=np.float32)
                if is_dend:
                    flare_amp = sr * (0.24 if is_apical_chain else 0.14)
                    flare_len = 13.0 if is_apical_chain else 9.0
                    fade_start = max_hillock_dist - 10.0
                else:
                    flare_amp = sr * 0.05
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
                         + (Y - np.float32(ay_p)) * np.float32(aby))
                        / np.float32(ab2),
                        np.float32(0.0),
                        np.float32(1.0),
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
                    if s_cum[m + 1] > fade_start:
                        fade = np.clip(
                            (np.float32(max_hillock_dist) - s_loc)
                            / np.float32(max(max_hillock_dist - fade_start, 1.0)),
                            np.float32(0.0),
                            np.float32(1.0),
                        )
                        r_tube = r_tube * fade
                    d_branch = np.minimum(d_branch, dist_seg - r_tube)

                branch_k = k_blend if is_dend else 2.6
                d_union = smin_poly(d_union, d_branch, branch_k)

            # 3. Continuous 3D lenticular cytoplasmic dome thickness & smooth mask
            alpha = np.clip((np.float32(0.45) - d_union) / np.float32(1.15), np.float32(0.0), np.float32(1.0))
            mask_e = alpha * alpha * (np.float32(3.0) - np.float32(2.0) * alpha)
            depth = np.maximum(-d_union, np.float32(0.0))
            dome_e = mask_e * np.power(depth / (depth + np.float32(2.8)), np.float32(0.54))
            soma_peak = float(np.percentile(dome_e[d_soma < -1.0], 95)) if np.any(d_soma < -1.0) else 0.85
            dome_e = np.clip(dome_e / max(soma_peak, 0.25), 0.0, 1.05).astype(np.float32)

            # 4. Translucent 3D oval nucleus + crisp nuclear envelope rim + prominent 3D nucleoli
            ncx = np.float32(neuron["nuc_x"])
            ncy = np.float32(neuron["nuc_y"])
            nr = np.float32(neuron["nuc_r"])
            ecc = np.float32(neuron["nuc_ecc"])
            rot = float(neuron["nuc_rot"])
            cr_n, sr_n = np.float32(math.cos(rot)), np.float32(math.sin(rot))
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
            r_nuc = np.sqrt(np.maximum(r_nuc2, np.float32(0.0)))

            nuc_3d_e = (
                np.power(np.clip(np.float32(1.0) - r_nuc2, np.float32(0.0), np.float32(1.0)), np.float32(0.35))
                * mask_e
            ).astype(np.float32)
            nuc_rim_e = (
                np.exp(-0.5 * ((r_nuc - np.float32(0.96)) / np.float32(0.095)) ** 2) * mask_e
            ).astype(np.float32)
            peri_ring_e = (
                np.exp(-0.5 * ((r_nuc - np.float32(1.22)) / np.float32(0.38)) ** 2) * mask_e
            ).astype(np.float32)

            nucl_3d_e = np.zeros((eh, ew), dtype=np.float32)
            for na, nd, nrr in neuron.get("nucleoli", []):
                ox = float(ncx) + math.cos(na) * nd * float(nr)
                oy = float(ncy) + math.sin(na) * nd * float(nr) * float(ecc)
                rad_n = max(1.65, nrr * float(nr))
                d2_n = (X - np.float32(ox)) ** 2 + (Y - np.float32(oy)) ** 2
                spot = np.exp(-np.float32(0.5) * d2_n / np.float32(rad_n * rad_n * 0.42))
                np.maximum(nucl_3d_e, spot * mask_e, out=nucl_3d_e)

            peri_mask = ((d_union <= 0.0) & (r_grid <= sr * 1.50)).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(peri_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts:
                largest = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
                c_wx = wx0 + (largest[:, 0] + 0.5) / float(s_eval)
                c_wy = wy0 + (largest[:, 1] + 0.5) / float(s_eval)
                contour_world = np.stack([c_wx, c_wy], axis=-1).astype(np.float32)
            else:
                contour_world = self._soma_contour_world(neuron, scale_r=1.0, n_pts=72)

            if (eh, ew) != (ph, pw):
                dome = cv2.resize(dome_e, (pw, ph), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask_e, (pw, ph), interpolation=cv2.INTER_LINEAR)
                nuc_3d = cv2.resize(nuc_3d_e, (pw, ph), interpolation=cv2.INTER_LINEAR)
                nuc_rim = cv2.resize(nuc_rim_e, (pw, ph), interpolation=cv2.INTER_LINEAR)
                nucl_3d = cv2.resize(nucl_3d_e, (pw, ph), interpolation=cv2.INTER_LINEAR)
                peri_ring = cv2.resize(peri_ring_e, (pw, ph), interpolation=cv2.INTER_LINEAR)
            else:
                dome, mask, nuc_3d, nuc_rim, nucl_3d, peri_ring = (
                    dome_e, mask_e, nuc_3d_e, nuc_rim_e, nucl_3d_e, peri_ring_e
                )

            self._soma_fields.append({
                "wx0": float(wx0),
                "wy0": float(wy0),
                "wx1": float(wx1),
                "wy1": float(wy1),
                "x0": rx0,
                "y0": ry0,
                "x1": rx1,
                "y1": ry1,
                "dome": dome.astype(np.float32),
                "mask": mask.astype(np.float32),
                "nuc_3d": nuc_3d.astype(np.float32),
                "nuc_rim": nuc_rim.astype(np.float32),
                "nucl_3d": nucl_3d.astype(np.float32),
                "peri_ring": peri_ring.astype(np.float32),
                "contour_world": contour_world,
            })

    def _sample_curved_segment(self, neuron_idx: int, seg_idx: int, t: float):
        """Sample (x, y, tx, ty) at fractional position t in [0, 1] in world coords."""
        flat_idx = self._segment_idx[(neuron_idx, seg_idx)]
        pts, _, _ = self._curved_paths[flat_idx]
        if len(pts) < 2:
            return float(pts[0, 0]), float(pts[0, 1]), 1.0, 0.0
        n_sub = len(pts) - 1
        tc = 0.0 if t < 0.0 else (1.0 if t > 1.0 else float(t))
        u = tc * n_sub
        i = min(int(math.floor(u)), n_sub - 1)
        frac = u - i
        p0, p1 = pts[i], pts[i + 1]
        x = float(p0[0] + frac * (p1[0] - p0[0]))
        y = float(p0[1] + frac * (p1[1] - p0[1]))
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        norm = math.hypot(dx, dy) + 1e-9
        return x, y, dx / norm, dy / norm

    # ── Spines, Synaptic Puncta & Bidirectional Vesicular Transport ──────────

    def _generate_spines(self, rng):
        """Generate mushroom, thin, and stubby dendritic spines (with live motile subset)."""
        self.spines = []          # (x, y, head_r, stype) GT preserved
        self._spine_static = []   # static spine descriptors
        self._spine_dynamic = []  # live actin-motile spines (updated in step())

        for ni, neuron in enumerate(self.neurons):
            sx0, sy0, sr = neuron["soma_x"], neuron["soma_y"], neuron["soma_r"]
            sr_min = sr * 1.16
            expr = float(neuron.get("expr_map2", 1.0))
            for si, (x0, y0, x1, y1, w, is_dend) in enumerate(neuron["segments"]):
                if not is_dend:
                    continue
                seg_len = math.hypot(x1 - x0, y1 - y0)
                if seg_len < 3.0:
                    continue
                if math.hypot(0.5 * (x0 + x1) - sx0, 0.5 * (y0 + y1) - sy0) < sr_min:
                    continue
                n_spines = int(rng.poisson(max(0.60, seg_len * 0.44)))
                if n_spines <= 0:
                    continue
                ts = rng.uniform(0.05, 0.95, size=n_spines)
                sides = np.where(rng.random(n_spines) < 0.5, -1.0, 1.0)
                base_lens = rng.uniform(0.80 + 0.34 * w, 1.95 + 0.42 * w, size=n_spines)
                head_rs = rng.uniform(0.45, 0.82, size=n_spines)
                type_u = rng.random(n_spines)
                seg_d0 = neuron["seg_dist"][si] if si < len(neuron["seg_dist"]) else 0.0

                for k in range(n_spines):
                    sx, sy, tx, ty = self._sample_curved_segment(ni, si, float(ts[k]))
                    side = float(sides[k])
                    length = float(base_lens[k])
                    # Normal vector pointing outward from shaft
                    nx_v = -ty * side
                    ny_v = tx * side
                    px = sx + nx_v * length
                    py = sy + ny_v * length
                    tu = float(type_u[k])
                    stype = "mushroom" if tu < 0.38 else ("thin" if tu < 0.80 else "stubby")
                    hr = float(head_rs[k]) * (1.15 if stype == "mushroom" else 0.88)
                    spine_idx = len(self.spines)
                    self.spines.append((px, py, hr, stype))

                    # ~28% of thin/mushroom spines show live actin-driven micro-motility
                    if stype != "stubby" and rng.random() < 0.28 and len(self._spine_dynamic) < 260:
                        self._spine_dynamic.append({
                            "idx": spine_idx,
                            "ni": ni,
                            "path_dist": float(seg_d0 + ts[k] * seg_len),
                            "bx": sx,
                            "by": sy,
                            "nx": nx_v,
                            "ny": ny_v,
                            "tx": tx,
                            "ty": ty,
                            "base_len": length,
                            "len_cur": length,
                            "sway_cur": 0.0,
                            "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
                            "omega": float(rng.uniform(0.32, 0.78)),
                            "amp_len": float(rng.uniform(0.38, 0.88)),
                            "amp_sway": float(rng.uniform(0.28, 0.65)),
                            "head_r": hr,
                            "stype": stype,
                            "expr": expr,
                            "px": px,
                            "py": py,
                        })
                    else:
                        self._spine_static.append((sx, sy, px, py, hr, stype, expr))

    def _generate_puncta(self, rng):
        """Generate crisp synaptophysin presynaptic boutons apposed to spines, dendrites & somata."""
        self.puncta = []       # (x, y, brightness, size_factor) GT preserved
        self._puncta_owner = []  # neuron index for activity-coupled vesicle sparkle
        w_lim = self.width - 1.0
        h_lim = self.height - 1.0

        # 1. Spine-apposed excitatory synapses (~26% of mushroom/thin spines get a crisp pinpoint bouton!)
        for ni_dummy, (px, py, hr, stype) in enumerate(self.spines):
            p_syn = 0.32 if stype == "mushroom" else (0.16 if stype == "thin" else 0.12)
            if rng.random() < p_syn:
                bx = px + float(rng.normal(0.0, 0.40))
                by = py + float(rng.normal(0.0, 0.40))
                if 1.0 <= bx < w_lim and 1.0 <= by < h_lim:
                    br = float(np.clip(rng.lognormal(math.log(158.0), 0.52), 75.0, 255.0))
                    sz = float(rng.uniform(0.62, 1.06))
                    self.puncta.append((bx, by, br, sz))
                    self._puncta_owner.append(-1)

        # 2. Shaft-apposed & perisomatic GABAergic/glutamatergic boutons
        for ni, neuron in enumerate(self.neurons):
            sx0, sy0, sr = neuron["soma_x"], neuron["soma_y"], neuron["soma_r"]
            sr_min = sr * 0.82
            for si, (x0, y0, x1, y1, w, is_dend) in enumerate(neuron["segments"]):
                if not is_dend:
                    continue
                seg_len = math.hypot(x1 - x0, y1 - y0)
                if seg_len < 1e-6:
                    continue
                if math.hypot(0.5 * (x0 + x1) - sx0, 0.5 * (y0 + y1) - sy0) < sr_min:
                    continue
                n_puncta = int(rng.poisson(seg_len / 20.0))
                if n_puncta <= 0:
                    continue
                ts = rng.uniform(0.0, 1.0, size=n_puncta)
                sides = np.where(rng.random(n_puncta) < 0.5, -1.0, 1.0)
                perp_offs = sides * (0.40 * w + np.abs(rng.normal(0.0, 0.65, size=n_puncta)))
                along_offs = rng.normal(0.0, 0.50, size=n_puncta)
                brights = np.clip(rng.lognormal(math.log(148.0), 0.55, size=n_puncta), 72.0, 255.0)
                sizes = rng.uniform(0.62, 1.08, size=n_puncta)
                for k in range(n_puncta):
                    cx, cy, tx, ty = self._sample_curved_segment(ni, si, float(ts[k]))
                    px = cx - ty * float(perp_offs[k]) + tx * float(along_offs[k])
                    py = cy + tx * float(perp_offs[k]) + ty * float(along_offs[k])
                    if 1.0 <= px < w_lim and 1.0 <= py < h_lim:
                        self.puncta.append((px, py, float(brights[k]), float(sizes[k])))
                        self._puncta_owner.append(ni)

            # Perisomatic axosomatic boutons hugging exact concave soma+hillock contour
            contour = self._soma_fields[ni]["contour_world"]
            diffs = np.roll(contour, -1, axis=0) - contour
            seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
            perim = float(seg_lens.sum())
            if perim <= 1.0:
                continue
            cum_len = np.cumsum(seg_lens)
            n_peri = int(rng.poisson(perim / 10.5))
            if n_peri > 0:
                us = rng.uniform(0.0, perim, size=n_peri)
                idxs = np.searchsorted(cum_len, us) % len(contour)
                out_offs = rng.uniform(-0.2, 1.2, size=n_peri)
                brights = np.clip(rng.lognormal(math.log(158.0), 0.48, size=n_peri), 82.0, 255.0)
                sizes = rng.uniform(0.64, 1.06, size=n_peri)
                for k in range(n_peri):
                    p = contour[int(idxs[k])]
                    dx, dy = float(p[0]) - sx0, float(p[1]) - sy0
                    dn = math.hypot(dx, dy) + 1e-6
                    oo = float(out_offs[k])
                    px = float(p[0]) + oo * dx / dn
                    py = float(p[1]) + oo * dy / dn
                    if 1.0 <= px < w_lim and 1.0 <= py < h_lim:
                        self.puncta.append((px, py, float(brights[k]), float(sizes[k])))
                        self._puncta_owner.append(ni)

    def _init_transport_vesicles(self, rng):
        """Initialize bidirectional axonal & dendritic trafficking vesicles (kinesin/dynein)."""
        self._transport_tracks: list[tuple[np.ndarray, np.ndarray, float, bool]] = []
        self._transport_vesicles: list[dict] = []
        self._vesicle_time = 0.0

        # 1. Neuron axonal & dendritic spline tracks
        for ni, neuron in enumerate(self.neurons):
            for chain in neuron.get("chains", []):
                if len(chain) < 2:
                    continue
                is_dend_chain = bool(neuron["segments"][chain[0]][5])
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
                    self._transport_tracks.append((pts_all, cum, total_l, not is_dend_chain))

        # 2. Long crossing background axonal tracks (for visible neuropil trafficking!)
        for pts_w, _, is_dend, _ in self._bg_neurites:
            if is_dend or len(pts_w) < 6:
                continue
            diffs = np.diff(pts_w, axis=0)
            seg_l = np.hypot(diffs[:, 0], diffs[:, 1])
            cum = np.concatenate([[0.0], np.cumsum(seg_l)]).astype(np.float32)
            total_l = float(cum[-1])
            if total_l >= 60.0:
                self._transport_tracks.append((pts_w.astype(np.float32), cum, total_l, True))

        if not self._transport_tracks:
            return

        # Prioritize axonal tracks (~65% axonal, ~35% dendritic), balanced anterograde/retrograde
        track_weights = np.array(
            [(2.4 if is_ax else 1.0) * min(total_l, 220.0) for _, _, total_l, is_ax in self._transport_tracks],
            dtype=np.float64,
        )
        track_weights /= track_weights.sum()

        area_scale = (self.width * self.height) / float(512 * 512)
        n_ves = int(np.clip(round(88 * area_scale), 48, 220))
        chosen_tracks = rng.choice(len(self._transport_tracks), size=n_ves, p=track_weights)

        for k in range(n_ves):
            ti = int(chosen_tracks[k])
            _, _, total_l, is_ax = self._transport_tracks[ti]
            # Strict ~50/50 split between anterograde (kinesin +1) and retrograde (dynein -1)
            direction = 1.0 if (k % 2 == 0) else -1.0
            base_speed = float(rng.uniform(3.4, 8.8)) if is_ax else float(rng.uniform(2.6, 6.2))
            is_paused = bool(rng.random() < 0.14)
            s_init = float(rng.uniform(0.08 * total_l, 0.92 * total_l))
            self._transport_vesicles.append({
                "id": k,
                "track": ti,
                "is_axon": is_ax,
                "s": s_init,
                "s0": s_init,
                "dir": direction,
                "speed": base_speed,
                "v": 0.0 if is_paused else direction * base_speed,
                "state": "paused" if is_paused else ("anterograde" if direction > 0 else "retrograde"),
                "pause_t": float(rng.uniform(0.5, 1.8)) if is_paused else 0.0,
                "r": float(rng.uniform(0.75, 1.32)),
                "bright": bool(rng.random() < 0.45),
                "amp": float(rng.uniform(0.72, 1.15)),
                "n_pauses": 0,
                "n_reversals": 0,
            })

    def _vesicle_world_xy(self, v: dict) -> tuple[float, float]:
        """Interpolate world (x, y) position of vesicle along its Catmull-Rom spline track."""
        pts, cum, total_l, _ = self._transport_tracks[v["track"]]
        sv = float(np.clip(v["s"], 0.0, total_l))
        idx = int(np.searchsorted(cum, sv, side="right")) - 1
        idx = max(0, min(idx, len(pts) - 2))
        seg_d = max(float(cum[idx + 1] - cum[idx]), 1e-5)
        frac = (sv - float(cum[idx])) / seg_d
        wx = float(pts[idx, 0] + frac * (pts[idx + 1, 0] - pts[idx, 0]))
        wy = float(pts[idx, 1] + frac * (pts[idx + 1, 1] - pts[idx, 1]))
        return wx, wy

    def get_vesicle_positions(self) -> list[dict]:
        """Return live world positions & kinesin/dynein states of all trafficking vesicles."""
        out = []
        for v in self._transport_vesicles:
            wx, wy = self._vesicle_world_xy(v)
            out.append({
                "id": v["id"],
                "x": round(wx, 2),
                "y": round(wy, 2),
                "s": round(float(v["s"]), 2),
                "ds": round(float(v["s"] - v["s0"]), 2),
                "dir": float(v["dir"]),
                "state": v["state"],
                "is_axon": bool(v["is_axon"]),
                "n_pauses": int(v["n_pauses"]),
                "n_reversals": int(v["n_reversals"]),
            })
        return out

    # ── Static physical & fluorescence field baking ──────────────────────────

    def _bake_static_fields(self):
        """Bake Z-separated transmitted OpticalPathFields + resting MAP2/Synaptophysin maps."""
        rs = self._render_scale
        rh, rw = self.height * rs, self.width * rs
        rng = np.random.default_rng(self._seed + 777)

        # ── 1. Layer A (z = -1.5 um): Flat protoplasmic astrocyte cobblestone carpet ──
        astro_opd, astro_abs, astro_scat = build_astrocyte_carpet(
            self.width, self.height, rs, self._seed
        )
        self._astro_opd = astro_opd
        self._astro_abs = astro_abs
        self._astro_scat = astro_scat

        # ── 2. Layer B (z = 0.0 um): Tapering dendrites, static spines & axonal fascicles ──
        T_dend = np.zeros((rh, rw), dtype=np.float32)
        T_axon = np.zeros((rh, rw), dtype=np.float32)
        T_beads = np.zeros((rh, rw), dtype=np.float32)

        for pts_w, widths_w, is_dend, b_scale in self._bg_neurites:
            n = len(pts_w)
            t_vals = np.full(n, (0.46 if is_dend else 0.36) * b_scale, dtype=np.float32)
            draw_tapered_polyline(
                T_dend if is_dend else T_axon,
                pts_w, widths_w, t_vals, scale=float(rs), width_scale=0.68,
            )
            if n >= 6:
                for k_v in range(2, n - 1, int(rng.integers(3, 6))):
                    ix, iy = int(round(pts_w[k_v, 0] * rs)), int(round(pts_w[k_v, 1] * rs))
                    vr = max(1, int(round(rng.uniform(0.55, 0.95) * rs)))
                    if 0 <= ix < rw and 0 <= iy < rh:
                        cv2.circle(T_beads, (ix, iy), vr, 0.48 * b_scale, -1, cv2.LINE_AA)

        for ni, neuron in enumerate(self.neurons):
            ep = float(neuron.get("expr_phase", 1.0))
            for si, (_, _, _, _, _, is_dend) in enumerate(neuron["segments"]):
                flat_idx = self._segment_idx[(ni, si)]
                pts_w, widths_w, _ = self._curved_paths[flat_idx]
                if is_dend:
                    t_vals = np.clip((0.44 + 0.16 * widths_w) * ep, 0.38, 0.92).astype(np.float32)
                    draw_tapered_polyline(
                        T_dend, pts_w, widths_w, t_vals, scale=float(rs), width_scale=0.72
                    )
                    if len(pts_w) >= 3 and rng.random() < 0.38:
                        k_b = int(rng.integers(1, len(pts_w) - 1))
                        bx, by = int(round(pts_w[k_b, 0] * rs)), int(round(pts_w[k_b, 1] * rs))
                        br = max(1, int(round(rng.uniform(0.65, 1.10) * rs)))
                        if 0 <= bx < rw and 0 <= by < rh:
                            cv2.circle(T_beads, (bx, by), br, 0.65 * ep, -1, cv2.LINE_AA)
                else:
                    t_vals = np.clip((0.36 + 0.12 * widths_w) * ep, 0.30, 0.56).astype(np.float32)
                    draw_tapered_polyline(
                        T_axon, pts_w, widths_w, t_vals, scale=float(rs), width_scale=0.64
                    )

            for vx, vy in neuron.get("varicosities", []):
                ix, iy = int(round(vx * rs)), int(round(vy * rs))
                vr = max(1, int(round(rng.uniform(0.70, 1.15) * rs)))
                if 0 <= ix < rw and 0 <= iy < rh:
                    cv2.circle(T_beads, (ix, iy), vr, 0.72, -1, cv2.LINE_AA)

        # Ultra-delicate miniature dendritic spine nubs in phase & DIC (keeps dendrites sleek!)
        neck_w_tx = max(1, int(round(0.24 * rs)))
        for bx, by, px, py, hr, stype, _ in self._spine_static:
            ibx, iby = int(round(bx * rs)), int(round(by * rs))
            ipx, ipy = int(round(px * rs)), int(round(py * rs))
            if 0 <= ipx < rw and 0 <= ipy < rh:
                cv2.line(T_dend, (ibx, iby), (ipx, ipy), 0.14, neck_w_tx, cv2.LINE_AA)
                ir = max(1, int(round(hr * 0.42 * rs)))
                cv2.circle(
                    T_dend, (ipx, ipy), ir, 0.20 if stype == "mushroom" else 0.15, -1, cv2.LINE_AA
                )

        # Sparse tiny phase-refractile culture debris specks
        T_debris = np.zeros((rh, rw), dtype=np.float32)
        n_debris = max(12, int(round(16 * (self.width * self.height) / float(512 * 512))))
        for _ in range(n_debris):
            dx = int(rng.integers(4 * rs, rw - 4 * rs))
            dy = int(rng.integers(4 * rs, rh - 4 * rs))
            dr = max(1, int(round(rng.uniform(0.55, 1.45) * rs)))
            cv2.circle(T_debris, (dx, dy), dr, float(rng.uniform(0.50, 0.88)), -1, cv2.LINE_AA)

        T_dend = fast_blur(T_dend, 0.22 * rs)
        T_axon = fast_blur(T_axon, 0.20 * rs)
        T_beads = fast_blur(T_beads, 0.22 * rs)
        T_debris = fast_blur(T_debris, 0.30 * rs)

        self._neurite_opd = (
            np.maximum(np.float32(0.42) * T_dend, np.float32(0.38) * T_axon)
            + np.float32(0.20) * T_beads
            + np.float32(0.30) * T_debris
        ).astype(np.float32)
        self._neurite_abs = (
            np.float32(0.20) * T_dend
            + np.float32(0.20) * T_axon
            + np.float32(0.15) * T_beads
            + np.float32(0.14) * T_debris
        ).astype(np.float32)
        self._neurite_scat = (
            np.float32(0.10) * T_dend
            + np.float32(0.10) * T_axon
            + np.float32(0.24) * T_beads
            + np.float32(0.42) * T_debris
        ).astype(np.float32)

        # ── 3. Layer C (z = +0.25 um): Plump 3D somata, translucent oval nuclei & 3D nucleoli ──
        T_soma = np.zeros((rh, rw), dtype=np.float32)
        soma_mask_f = np.zeros((rh, rw), dtype=np.float32)
        nuc_dome = np.zeros((rh, rw), dtype=np.float32)
        nuc_rim_f = np.zeros((rh, rw), dtype=np.float32)
        nucl_f = np.zeros((rh, rw), dtype=np.float32)
        peri_f = np.zeros((rh, rw), dtype=np.float32)

        for ni, neuron in enumerate(self.neurons):
            ep = float(neuron.get("expr_phase", 1.0))
            sf = self._soma_fields[ni]
            x0, y0, x1, y1 = sf["x0"], sf["y0"], sf["x1"], sf["y1"]
            np.maximum(T_soma[y0:y1, x0:x1], sf["dome"] * np.float32(ep), out=T_soma[y0:y1, x0:x1])
            np.maximum(soma_mask_f[y0:y1, x0:x1], sf["mask"], out=soma_mask_f[y0:y1, x0:x1])
            np.maximum(nuc_dome[y0:y1, x0:x1], sf["nuc_3d"], out=nuc_dome[y0:y1, x0:x1])
            np.maximum(nuc_rim_f[y0:y1, x0:x1], sf["nuc_rim"], out=nuc_rim_f[y0:y1, x0:x1])
            np.maximum(nucl_f[y0:y1, x0:x1], sf["nucl_3d"], out=nucl_f[y0:y1, x0:x1])
            np.maximum(peri_f[y0:y1, x0:x1], sf["peri_ring"], out=peri_f[y0:y1, x0:x1])

        T_soma = fast_blur(T_soma, 0.38 * rs)
        nuc_dome = fast_blur(nuc_dome, 0.30 * rs) * soma_mask_f
        nuc_rim_f = fast_blur(nuc_rim_f, 0.24 * rs) * soma_mask_f
        nucl_f = fast_blur(nucl_f, 0.22 * rs) * soma_mask_f

        # Fine perinuclear Golgi / Nissl organelle granularity inside somata
        gh, gw = max(32, rh // max(1, rs)), max(32, rw // max(1, rs))
        gran_raw = rng.normal(0.0, 1.0, (gh, gw)).astype(np.float32)
        gran_fine = cv2.GaussianBlur(gran_raw, (0, 0), 0.72)
        gran_fine /= float(gran_fine.std()) + 1e-6
        gran_hi = (
            cv2.resize(gran_fine, (rw, rh), interpolation=cv2.INTER_LINEAR)
            if (gh, gw) != (rh, rw)
            else gran_fine
        )
        cyto_collar = np.clip(soma_mask_f * (np.float32(1.0) - np.float32(0.85) * nuc_dome), 0.0, 1.0)
        golgi_gran = np.clip(gran_hi - np.float32(0.35), np.float32(0.0), None) * cyto_collar * (
            np.float32(0.55) + np.float32(0.65) * peri_f
        )

        # Tall smooth refractive soma dome (produces creamy pearlescent Zernike phase halo!)
        self._soma_dome_opd = (np.float32(0.80) * T_soma).astype(np.float32)
        # Signed internal nuclear/organellar detail:
        #   - Shallow lower-RI nucleoplasm bowl (-0.22 * nuc_dome) -> translucent pale oval nucleus!
        #   - Crisp dark nuclear envelope rim (+0.17 * nuc_rim_f)
        #   - Prominent high-index dark 3D nucleoli (+0.74 * nucl_f)
        #   - Perinuclear organelle speckles (+0.13 * golgi_gran)
        self._soma_detail_opd = (
            np.float32(-0.22) * nuc_dome
            + np.float32(0.17) * nuc_rim_f
            + np.float32(0.74) * nucl_f
            + np.float32(0.13) * golgi_gran
            + np.float32(0.030) * gran_hi * cyto_collar
        ).astype(np.float32)
        self._soma_abs = np.clip(
            np.float32(0.045) * T_soma * (np.float32(1.0) - np.float32(0.55) * nuc_dome)
            + np.float32(0.16) * nuc_rim_f
            + np.float32(0.52) * nucl_f
            + np.float32(0.14) * golgi_gran,
            0.0,
            None,
        ).astype(np.float32)
        self._soma_scat = np.clip(
            np.float32(0.05) * T_soma
            + np.float32(0.22) * nuc_rim_f
            + np.float32(0.58) * nucl_f
            + np.float32(0.34) * golgi_gran,
            0.0,
            None,
        ).astype(np.float32)

        # ── 4. Resting MAP2-GFP / GCaMP6f fluorescence base field (float32, no floor) ──
        self._bake_map2_base(rs, rh, rw)

        # ── 5. Resting Synaptophysin fluorescence base field (float32, no floor) ──
        self._bake_syn_base(rs, rh, rw)

    def _bake_map2_base(self, rs: int, rh: int, rw: int):
        """Bake clean float32 resting MAP2/GCaMP6f fluorescence field (matching ref neuron_fluo)."""
        rng = np.random.default_rng(self._seed + 888)
        sig = np.zeros((rh, rw), dtype=np.float32)

        # 1. Dreamy out-of-focus deep-plane background neurons & crossing dendrites (3D culture depth!)
        bg_dend = np.zeros((rh, rw), dtype=np.float32)
        for pts_w, widths_w, is_dend, b_scale in self._bg_neurites:
            if not is_dend:
                continue
            n = len(pts_w)
            taper_b = np.linspace(1.0, 0.50, n, dtype=np.float32)
            vals = (36.0 * b_scale * taper_b).astype(np.float32)
            draw_tapered_polyline(bg_dend, pts_w, widths_w, vals, scale=float(rs), width_scale=0.92)
        n_oof_somas = max(3, int(round(3.5 * (self.width * self.height) / float(512 * 512))))
        for _ in range(n_oof_somas):
            ox = float(rng.uniform(36.0, self.width - 36.0)) * rs
            oy = float(rng.uniform(36.0, self.height - 36.0)) * rs
            stamp_gaussian_spot(
                bg_dend, ox, oy, float(rng.uniform(11.0, 16.5) * rs), float(rng.uniform(28.0, 44.0))
            )
            # Faint blurred nucleus exclusion on deep soma + 2 radiating arms
            for _a in range(3):
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                arm_l = float(rng.uniform(32.0, 65.0)) * rs
                p1 = (int(round(ox)), int(round(oy)))
                p2 = (int(round(ox + math.cos(ang) * arm_l)), int(round(oy + math.sin(ang) * arm_l)))
                cv2.line(bg_dend, p1, p2, float(rng.uniform(16.0, 24.0)), max(2, int(round(2.6 * rs))), cv2.LINE_AA)
        sig += fast_blur(bg_dend, 2.6 * rs)

        # 2. Lush in-focus tapering dendrites + plump 3D somata
        dend_layer = np.zeros((rh, rw), dtype=np.float32)
        soma_layer = np.zeros((rh, rw), dtype=np.float32)
        nuc_excl_layer = np.zeros((rh, rw), dtype=np.float32)

        for ni, neuron in enumerate(self.neurons):
            expr = float(neuron.get("expr_map2", 1.0))
            seg_dists = neuron.get("seg_dist", [])
            sx0, sy0 = neuron["soma_x"], neuron["soma_y"]

            for si, (x0, y0, x1, y1, _, is_dend) in enumerate(neuron["segments"]):
                flat_idx = self._segment_idx[(ni, si)]
                pts_w, widths_w, _ = self._curved_paths[flat_idx]
                n = len(pts_w)
                if is_dend:
                    d0 = seg_dists[si] if si < len(seg_dists) else math.hypot(x0 - sx0, y0 - sy0)
                    seg_l = math.hypot(x1 - x0, y1 - y0)
                    ds_arr = d0 + np.linspace(0.0, seg_l, n, dtype=np.float32)
                    # Gentle attenuation keeps secondary/tertiary dendrites vividly legible!
                    prox = np.exp(-ds_arr / 215.0)
                    caliber = np.clip(widths_w / 2.4, 0.38, 1.15)
                    vals = (expr * (68.0 + 132.0 * prox * (0.46 + 0.54 * caliber))).astype(np.float32)
                    draw_tapered_polyline(
                        dend_layer, pts_w, widths_w, vals, scale=float(rs), width_scale=1.0
                    )
                else:
                    vals = np.full(n, 10.0 * expr, dtype=np.float32)
                    draw_tapered_polyline(
                        dend_layer, pts_w, widths_w, vals, scale=float(rs), width_scale=0.62
                    )

            sf = self._soma_fields[ni]
            x0, y0, x1, y1 = sf["x0"], sf["y0"], sf["x1"], sf["y1"]
            cyto_3d = sf["dome"] * (np.float32(1.0) + np.float32(0.30) * sf["peri_ring"])
            soma_val = cyto_3d * np.float32(174.0 * expr)
            np.maximum(soma_layer[y0:y1, x0:x1], soma_val, out=soma_layer[y0:y1, x0:x1])
            np.maximum(nuc_excl_layer[y0:y1, x0:x1], sf["nuc_3d"], out=nuc_excl_layer[y0:y1, x0:x1])

        # Static dendritic spines (crisp glowing necks + mushroom/thin heads)
        neck_w = max(1, int(round(0.36 * rs)))
        for bx, by, px, py, hr, stype, expr in self._spine_static:
            ibx, iby = int(round(bx * rs)), int(round(by * rs))
            ipx, ipy = int(round(px * rs)), int(round(py * rs))
            if 0 <= ipx < rw and 0 <= ipy < rh:
                b_neck = (68.0 if stype == "mushroom" else 52.0) * expr
                b_head = (128.0 if stype == "mushroom" else (96.0 if stype == "thin" else 84.0)) * expr
                cv2.line(dend_layer, (ibx, iby), (ipx, ipy), b_neck, neck_w, cv2.LINE_AA)
                ir = max(1, int(round(hr * 0.88 * rs)))
                cv2.circle(dend_layer, (ipx, ipy), ir, b_head, -1, cv2.LINE_AA)

        soma_soft = fast_blur(soma_layer, 0.34 * rs)
        dend_soft = fast_blur(dend_layer, 0.28 * rs)
        arbor = np.maximum(soma_soft, dend_soft)

        # Multi-scale organic cytoplasmic ER/vesicle mottling + bright perinuclear puncta
        t_fine = rng.normal(0.0, 1.0, (max(16, rh // 2), max(16, rw // 2))).astype(np.float32)
        t_fine = cv2.GaussianBlur(t_fine, (0, 0), 0.72 * max(1, rs // 2))
        t_fine = cv2.resize(t_fine, (rw, rh), interpolation=cv2.INTER_LINEAR)
        t_fine /= float(t_fine.std()) + 1e-6

        t_med = rng.normal(0.0, 1.0, (max(16, rh // 4), max(16, rw // 4))).astype(np.float32)
        t_med = cv2.GaussianBlur(t_med, (0, 0), 1.3 * max(1, rs // 4))
        t_med = cv2.resize(t_med, (rw, rh), interpolation=cv2.INTER_LINEAR)
        t_med /= float(t_med.std()) + 1e-6

        tex_mod = np.clip(1.0 + 0.14 * t_fine + 0.10 * t_med, 0.66, 1.36).astype(np.float32)
        self._map2_tex_mod = tex_mod
        arbor *= tex_mod

        # Unmistakable MAP2/GCaMP6f-NES dark ovoid nuclear exclusion shadow (~78% dip!)
        nuc_soft = np.clip(fast_blur(nuc_excl_layer, 0.28 * rs), 0.0, 1.0)
        arbor *= np.float32(1.0) - np.float32(0.78) * nuc_soft

        # Gentle widefield diffraction halo (attenuated over nucleus so dark oval stays sharp!)
        glow_near = fast_blur(arbor, 1.9 * rs) * (np.float32(1.0) - np.float32(0.72) * nuc_soft)
        glow_wide = fast_blur(arbor, 6.2 * rs) * (np.float32(1.0) - np.float32(0.55) * nuc_soft)
        sig += arbor + np.float32(0.085) * glow_near + np.float32(0.048) * glow_wide

        self._map2_base_f32 = np.clip(sig, 0.0, 340.0).astype(np.float32)

        # Precompute compact per-neuron calcium soma flash patches (fast O(1) runtime stamping!)
        self._ca_soma_patches = []
        for ni, sf in enumerate(self._soma_fields):
            x0, y0, x1, y1 = sf["x0"], sf["y0"], sf["x1"], sf["y1"]
            cyto_3d = sf["dome"] * (np.float32(1.0) + np.float32(0.28) * sf["peri_ring"])
            ns_loc = np.clip(fast_blur(sf["nuc_3d"], 0.28 * rs), 0.0, 1.0)
            # Strictly preserve dark ovoid nuclear exclusion even during intense firing!
            soma_sig = cyto_3d * (np.float32(1.0) - np.float32(0.84) * ns_loc) * tex_mod[y0:y1, x0:x1]
            halo_loc = fast_blur(soma_sig, 2.0 * rs) * (np.float32(1.0) - np.float32(0.78) * ns_loc)
            flash_pat = (soma_sig + np.float32(0.14) * halo_loc).astype(np.float32)
            self._ca_soma_patches.append({
                "wx0": sf["wx0"],
                "wy0": sf["wy0"],
                "wx1": sf["wx1"],
                "wy1": sf["wy1"],
                "patch": flash_pat,
            })

    def _bake_syn_base(self, rs: int, rh: int, rw: int):
        """Bake clean float32 resting synaptophysin presynaptic bouton & fine axonal mesh field."""
        rng = np.random.default_rng(self._seed + 779)
        img = np.zeros((rh, rw), dtype=np.float32)

        # 1. Delicate gossamer axonal network trace (matches fine pink axons in ref neuron_fluo!)
        axon_trace = np.zeros((rh, rw), dtype=np.float32)
        for ni, neuron in enumerate(self.neurons):
            for si, (_, _, _, _, w, is_dend) in enumerate(neuron["segments"]):
                flat_idx = self._segment_idx[(ni, si)]
                pts_w, _, _ = self._curved_paths[flat_idx]
                scaled = np.rint(pts_w * rs).astype(np.int32).reshape(-1, 1, 2)
                if not is_dend:
                    cv2.polylines(
                        axon_trace, [scaled], False, 19.0, max(1, int(round(0.48 * rs))), cv2.LINE_AA
                    )
                else:
                    cv2.polylines(
                        axon_trace, [scaled], False, 2.5, max(1, int(round(0.42 * w * rs))), cv2.LINE_AA
                    )
        for pts_w, _, is_dend, b_scale in self._bg_neurites:
            if is_dend:
                continue
            scaled = np.rint(pts_w * rs).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                axon_trace, [scaled], False, float(17.5 * b_scale), max(1, int(round(0.42 * rs))), cv2.LINE_AA
            )
        img += fast_blur(axon_trace, 0.42 * rs)

        # 2. En passant boutons along crossing background axons
        bg_xs, bg_ys, bg_amps = [], [], []
        for pts_w, _, is_dend, b_scale in self._bg_neurites:
            n_pts = len(pts_w)
            if n_pts < 3:
                continue
            rate = 0.22 if not is_dend else 0.08
            n_bg_p = max(1, int(rng.poisson(n_pts * rate)))
            idxs = rng.integers(0, n_pts - 1, size=n_bg_p)
            fracs = rng.random(n_bg_p).astype(np.float32)
            px = pts_w[idxs, 0] + fracs * (pts_w[idxs + 1, 0] - pts_w[idxs, 0])
            py = pts_w[idxs, 1] + fracs * (pts_w[idxs + 1, 1] - pts_w[idxs, 1])
            px += rng.normal(0.0, 0.38, size=n_bg_p).astype(np.float32)
            py += rng.normal(0.0, 0.38, size=n_bg_p).astype(np.float32)
            amps = (rng.lognormal(math.log(68.0), 0.58, size=n_bg_p) * b_scale).astype(np.float32)
            amps = np.clip(amps, 24.0, 230.0)
            bg_xs.append(px * rs)
            bg_ys.append(py * rs)
            bg_amps.append(amps)

        if bg_xs:
            bg_layer = np.zeros((rh, rw), dtype=np.float32)
            sig_bg = max(0.55, 0.52 * rs)
            gain_bg = float(2.0 * math.pi * sig_bg * sig_bg)
            splat_points(
                bg_layer,
                np.concatenate(bg_xs),
                np.concatenate(bg_ys),
                np.concatenate(bg_amps) * gain_bg,
            )
            img += cv2.GaussianBlur(bg_layer, (0, 0), sig_bg)

        # 3. Crisp jewel-like diffraction-limited presynaptic boutons & axonal varicosities
        small_layer = np.zeros((rh, rw), dtype=np.float32)
        med_layer = np.zeros((rh, rw), dtype=np.float32)
        if self.puncta:
            p_arr = np.array(
                [(e[0], e[1], e[2], e[3] if len(e) > 3 else 1.0) for e in self.puncta],
                dtype=np.float32,
            )
            pxs = p_arr[:, 0] * rs
            pys = p_arr[:, 1] * rs
            brs = p_arr[:, 2]
            szs = p_arr[:, 3]

            v_pts = [
                (vx * rs, vy * rs, 220.0, 0.96)
                for n in self.neurons
                for (vx, vy) in n.get("varicosities", [])
            ]
            if v_pts:
                v_arr = np.array(v_pts, dtype=np.float32)
                pxs = np.concatenate([pxs, v_arr[:, 0]])
                pys = np.concatenate([pys, v_arr[:, 1]])
                brs = np.concatenate([brs, v_arr[:, 2]])
                szs = np.concatenate([szs, v_arr[:, 3]])

            sig_sm = max(0.52, 0.38 * rs)
            sig_md = max(0.76, 0.56 * rs)
            gain_sm = float(2.0 * math.pi * sig_sm * sig_sm)
            gain_md = float(2.0 * math.pi * sig_md * sig_md)

            is_small = szs < 0.88
            if np.any(is_small):
                splat_points(small_layer, pxs[is_small], pys[is_small], brs[is_small] * gain_sm)
            if np.any(~is_small):
                splat_points(med_layer, pxs[~is_small], pys[~is_small], brs[~is_small] * gain_md)

        puncta_layer = (
            cv2.GaussianBlur(small_layer, (0, 0), max(0.52, 0.38 * rs))
            + cv2.GaussianBlur(med_layer, (0, 0), max(0.76, 0.56 * rs))
        )
        puncta_layer = np.float32(250.0) * (
            np.float32(1.0) - np.exp(-puncta_layer / np.float32(142.0))
        ) * np.float32(1.20)
        img += puncta_layer

        # Subtle widefield neuropil haze + a few out-of-focus deep boutons
        img += np.float32(0.05) * fast_blur(puncta_layer, 4.8 * rs)
        for _ in range(12):
            ox = float(rng.uniform(0, rw))
            oy = float(rng.uniform(0, rh))
            stamp_gaussian_spot(
                img, ox, oy, float(rng.uniform(1.4, 2.3) * rs), float(rng.uniform(10.0, 22.0))
            )

        self._syn_base_f32 = np.clip(img, 0.0, 320.0).astype(np.float32)

    # ── Viewport-Direct Transmitted & Fluorescence Rendering ─────────────────

    def _crop_tx_field(self, arr: np.ndarray, tx_scale: int) -> tuple[np.ndarray, float, float, float]:
        """Crop a full-world float32 physical field to viewport."""
        vb = self._viewport_bounds(snap_int=True)
        return self._crop_float_field(arr, scale=tx_scale), vb.scale, vb.x0, vb.y0

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space physical OpticalPathField with 3D Z-sectioning, live spines & vesicles."""
        rs = self._render_scale
        vb = self._viewport_bounds(snap_int=True)
        vp_scale = float(vb.scale)
        x0_w, y0_w = float(vb.x0), float(vb.y0)
        sqrt_s = math.sqrt(max(vp_scale, 0.25))

        # Crop Z-separated layers to viewport
        astro_opd = self._crop_float_field(self._astro_opd, scale=rs)
        astro_abs = self._crop_float_field(self._astro_abs, scale=rs)
        astro_scat = self._crop_float_field(self._astro_scat, scale=rs)

        neur_opd = self._crop_float_field(self._neurite_opd, scale=rs)
        neur_abs = self._crop_float_field(self._neurite_abs, scale=rs)
        neur_scat = self._crop_float_field(self._neurite_scat, scale=rs)

        soma_dome = self._crop_float_field(self._soma_dome_opd, scale=rs)
        soma_det = self._crop_float_field(self._soma_detail_opd, scale=rs)
        soma_abs = self._crop_float_field(self._soma_abs, scale=rs)
        soma_scat = self._crop_float_field(self._soma_scat, scale=rs)

        # Fine 3D axial optical sectioning across coverslip astrocyte (-1.5 um),
        # neurite (0.0 um), and upper soma/nucleolus (+0.25 um) planes
        z_rel = float(self.focal_plane - self.tissue_z)
        dz_astro = abs(z_rel - (-1.5))
        dz_neur = abs(z_rel - 0.0)
        dz_soma = abs(z_rel - 0.25)

        if dz_astro > 0.35:
            sig_a = min(3.2, 0.16 * (dz_astro - 0.35) * sqrt_s)
            if sig_a >= 0.25:
                astro_opd = fast_blur(astro_opd, sig_a)
                astro_abs = fast_blur(astro_abs, sig_a)
                astro_scat = fast_blur(astro_scat, sig_a)
        if dz_neur > 0.35:
            sig_n = min(3.2, 0.20 * (dz_neur - 0.35) * sqrt_s)
            if sig_n >= 0.25:
                neur_opd = fast_blur(neur_opd, sig_n)
                neur_abs = fast_blur(neur_abs, sig_n)
                neur_scat = fast_blur(neur_scat, sig_n)
        if dz_soma > 0.45:
            sig_s = min(3.2, 0.18 * (dz_soma - 0.45) * sqrt_s)
            if sig_s >= 0.25:
                soma_dome = fast_blur(soma_dome, sig_s)
                soma_det = fast_blur(soma_det, sig_s)
                soma_abs = fast_blur(soma_abs, sig_s)
                soma_scat = fast_blur(soma_scat, sig_s)

        # Seamless physical combination: astrocyte carpet underneath + union of soma domes & neurites + nuclear/nucleolar detail
        opd = astro_opd + np.maximum(soma_dome, neur_opd) + soma_det
        absorb = astro_abs + neur_abs + soma_abs
        scatter = astro_scat + neur_scat + soma_scat

        out_h, out_w = opd.shape[:2]

        # Overlay live motile dendritic spines directly at viewport resolution (delicate in phase!)
        neck_px = max(1, int(round(0.28 * vp_scale)))
        for sp in self._spine_dynamic:
            bx = (sp["bx"] - x0_w) * vp_scale
            by = (sp["by"] - y0_w) * vp_scale
            px = (sp["px"] - x0_w) * vp_scale
            py = (sp["py"] - y0_w) * vp_scale
            if not (2.0 <= px < out_w - 2.0 and 2.0 <= py < out_h - 2.0):
                continue
            ibx, iby = int(round(bx)), int(round(by))
            ipx, ipy = int(round(px)), int(round(py))
            cv2.line(opd, (ibx, iby), (ipx, ipy), 0.11, neck_px, cv2.LINE_AA)
            cv2.line(absorb, (ibx, iby), (ipx, ipy), 0.05, neck_px, cv2.LINE_AA)
            r_px = max(0.60, sp["head_r"] * 0.45 * vp_scale)
            stamp_gaussian_spot(opd, px, py, r_px, 0.12, mode="add")
            stamp_gaussian_spot(absorb, px, py, r_px, 0.06, mode="add")

        # Overlay live bidirectional axonal/dendritic transport vesicles onto physical fields
        for v in self._transport_vesicles:
            wx, wy = self._vesicle_world_xy(v)
            vx = (wx - x0_w) * vp_scale
            vy = (wy - y0_w) * vp_scale
            if not (2.0 <= vx < out_w - 2.0 and 2.0 <= vy < out_h - 2.0):
                continue
            r_px = max(0.85, float(v["r"]) * vp_scale)
            sig_v = max(0.70, r_px * 0.62)
            amp_v = float(v["amp"])
            stamp_gaussian_spot(opd, vx, vy, sig_v, 0.26 * amp_v, mode="add")
            stamp_gaussian_spot(
                absorb, vx, vy, sig_v, (0.06 if v["bright"] else 0.16) * amp_v, mode="add"
            )
            stamp_gaussian_spot(
                scatter, vx, vy, sig_v, (0.48 if v["bright"] else 0.30) * amp_v, mode="add"
            )

        np.maximum(opd, np.float32(0.0), out=opd)
        np.maximum(absorb, np.float32(0.0), out=absorb)
        np.maximum(scatter, np.float32(0.0), out=scatter)
        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=vp_scale)

    def _render_phase_viewport(self) -> np.ndarray:
        """Render mode 0 (Zernike Phase-Contrast) natively from OpticalPathField."""
        field = self._render_transmitted_fields()
        # Use TransmittedOpticsEngine with noise_std=0.0 (pipeline adds sCMOS noise once)
        # and defocus_um=0.0 (_apply_defocus handles coarse ZStage defocus consistently).
        img = self._local_tx_engine.render(
            field,
            modality="phase",
            defocus_um=0.0,
            bg_level=self._transmitted_bg_level,
            illumination_power=1.0,
            exposure_scale=1.0,
            noise_std=0.0,
        )
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def _render_map2_raw_viewport(self) -> np.ndarray:
        """Render clean float32 MAP2-GFP / GCaMP6f photon field in viewport space (no dark floor)."""
        rs = self._render_scale
        vb = self._viewport_bounds(snap_int=True)
        vp_scale = float(vb.scale)
        x0_w, y0_w = float(vb.x0), float(vb.y0)

        vp = self._crop_float_field(self._map2_base_f32, scale=rs)
        out_h, out_w = vp.shape[:2]

        base_dim = float(self._ca_base_dim) if self._calcium_enabled else 1.0
        if abs(base_dim - 1.0) > 1e-4:
            vp = vp * np.float32(base_dim)

        # 1. Overlay live actin-motile dendritic spines (with Ca2+ brightening during parent bAP!)
        neck_px = max(1, int(round(0.38 * vp_scale)))
        for sp in self._spine_dynamic:
            bx = (sp["bx"] - x0_w) * vp_scale
            by = (sp["by"] - y0_w) * vp_scale
            px = (sp["px"] - x0_w) * vp_scale
            py = (sp["py"] - y0_w) * vp_scale
            if not (2.0 <= px < out_w - 2.0 and 2.0 <= py < out_h - 2.0):
                continue
            ni = sp["ni"]
            ca_boost = 0.0
            if self._calcium_enabled and self._ca_levels[ni] > 0.05:
                ca_boost = float(self._ca_levels[ni]) * math.exp(-sp["path_dist"] / 115.0) * 1.4
            scale_b = sp["expr"] * (base_dim + ca_boost)
            b_neck = (64.0 if sp["stype"] == "mushroom" else 48.0) * scale_b
            b_head = (122.0 if sp["stype"] == "mushroom" else 92.0) * scale_b
            cv2.line(
                vp,
                (int(round(bx)), int(round(by))),
                (int(round(px)), int(round(py))),
                float(b_neck),
                neck_px,
                cv2.LINE_AA,
            )
            stamp_gaussian_spot(vp, px, py, max(0.75, sp["head_r"] * 0.72 * vp_scale), b_head, mode="add")

        # 2. Overlay GCaMP6f somatic flashes (preserving dark ovoid nucleus!) & propagating bAP dendritic waves
        if self._calcium_enabled and np.any(self._ca_levels > 0.04):
            ca_peak = float(self._ca_peak)
            wave_layer = np.zeros((out_h, out_w), dtype=np.float32)
            has_waves = False

            for ni, neuron in enumerate(self.neurons):
                level = float(self._ca_levels[ni])
                if level < 0.04:
                    continue
                added = ca_peak * level

                # Soma + hillock flash with strict dark ovoid nuclear exclusion!
                cp = self._ca_soma_patches[ni]
                vx0 = int(math.floor((cp["wx0"] - x0_w) * vp_scale))
                vy0 = int(math.floor((cp["wy0"] - y0_w) * vp_scale))
                vx1 = int(math.ceil((cp["wx1"] - x0_w) * vp_scale))
                vy1 = int(math.ceil((cp["wy1"] - y0_w) * vp_scale))
                if vx1 > 0 and vy1 > 0 and vx0 < out_w and vy0 < out_h:
                    pw = max(1, vx1 - vx0)
                    ph = max(1, vy1 - vy0)
                    pat = cp["patch"]
                    if pat.shape != (ph, pw):
                        interp = cv2.INTER_AREA if pat.shape[0] > ph else cv2.INTER_LINEAR
                        pat_vp = cv2.resize(pat, (pw, ph), interpolation=interp)
                    else:
                        pat_vp = pat
                    # Clip intersection against viewport bounds
                    sx0 = max(0, -vx0)
                    sy0 = max(0, -vy0)
                    dx0 = max(0, vx0)
                    dy0 = max(0, vy0)
                    dx1 = min(out_w, vx1)
                    dy1 = min(out_h, vy1)
                    sx1 = sx0 + (dx1 - dx0)
                    sy1 = sy0 + (dy1 - dy0)
                    if dx1 > dx0 and dy1 > dy0:
                        vp[dy0:dy1, dx0:dx1] += np.float32(added * 0.62) * pat_vp[sy0:sy1, sx0:sx1]

                # True path-distance propagating bAP dendritic Ca2+ wave!
                waves = self._ca_waves[ni]
                if not waves:
                    ca_age = max(0.0, float(self._ca_time - self._ca_last_fire[ni]))
                    waves = [(self._ca_last_fire[ni], level)] if ca_age < 8.0 else []
                if not waves:
                    continue

                sr_min = neuron["soma_r"] * 0.95
                seg_dists = neuron.get("seg_dist", [])
                for si, (x0s, y0s, x1s, y1s, w, is_dend) in enumerate(neuron["segments"]):
                    if not is_dend:
                        continue
                    d_path = seg_dists[si] if si < len(seg_dists) else math.hypot(
                        0.5 * (x0s + x1s) - neuron["soma_x"], 0.5 * (y0s + y1s) - neuron["soma_y"]
                    )
                    if d_path < sr_min * 0.7:
                        continue
                    # Sum contributions of recent action-potential bAP wavefronts
                    w_env = 0.0
                    for t_fire, w_amp in waves:
                        age = max(0.0, float(self._ca_time - t_fire))
                        front = 22.0 + 68.0 * age
                        # Smooth advancing front + exponential dendritic attenuation
                        f_sig = 1.0 / (1.0 + math.exp((d_path - front) / 14.0))
                        # Localized propagating crest boosts visibility of the traveling wave!
                        crest = 1.0 + 0.55 * math.exp(-0.5 * ((d_path - (front - 18.0)) / 24.0) ** 2)
                        t_dec = math.exp(-age * max(0.22, self._ca_decay * 0.85))
                        w_env = max(w_env, w_amp * f_sig * crest * t_dec)
                    atten = math.exp(-d_path / 120.0) * w_env
                    if atten < 0.04:
                        continue
                    flat_idx = self._segment_idx[(ni, si)]
                    pts_w, _, _ = self._curved_paths[flat_idx]
                    pts_vp = np.empty_like(pts_w)
                    pts_vp[:, 0] = (pts_w[:, 0] - x0_w) * vp_scale
                    pts_vp[:, 1] = (pts_w[:, 1] - y0_w) * vp_scale
                    if (
                        pts_vp[:, 0].max() < -6
                        or pts_vp[:, 0].min() > out_w + 6
                        or pts_vp[:, 1].max() < -6
                        or pts_vp[:, 1].min() > out_h + 6
                    ):
                        continue
                    seg_bright = min(215.0, ca_peak * atten * 0.68)
                    thick = max(1, int(round(w * 0.98 * vp_scale)))
                    cv2.polylines(
                        wave_layer,
                        [np.rint(pts_vp).astype(np.int32).reshape(-1, 1, 2)],
                        False,
                        float(seg_bright),
                        thick,
                        cv2.LINE_AA,
                    )
                    has_waves = True

            if has_waves:
                vp += fast_blur(wave_layer, max(0.5, 0.55 * math.sqrt(vp_scale)))

        # Soft-knee photographic compression preserves 3D soma & ovoid nuclear shading even at peak burst!
        knee = np.float32(182.0)
        headroom = np.float32(62.0)
        over = np.maximum(vp - knee, np.float32(0.0))
        vp = np.where(vp > knee, knee + headroom * np.tanh(over / headroom), vp)
        return np.clip(vp, 0.0, 255.0).astype(np.float32)

    def _render_syn_raw_viewport(self) -> np.ndarray:
        """Render clean float32 synaptophysin photon field with live trafficking vesicles."""
        rs = self._render_scale
        vb = self._viewport_bounds(snap_int=True)
        vp_scale = float(vb.scale)
        x0_w, y0_w = float(vb.x0), float(vb.y0)

        vp = self._crop_float_field(self._syn_base_f32, scale=rs)
        out_h, out_w = vp.shape[:2]

        # Subtle activity-dependent presynaptic vesicle-pool sparkle during Ca2+ firing
        if self._calcium_enabled and np.any(self._ca_levels > 0.25):
            for idx_p, ni in enumerate(self._puncta_owner):
                if ni < 0 or self._ca_levels[ni] <= 0.25:
                    continue
                px, py, br, sz = self.puncta[idx_p]
                vx = (px - x0_w) * vp_scale
                vy = (py - y0_w) * vp_scale
                if 2.0 <= vx < out_w - 2.0 and 2.0 <= vy < out_h - 2.0:
                    amp = float(self._ca_levels[ni]) * 0.28 * br
                    stamp_gaussian_spot(vp, vx, vy, max(0.75, 0.65 * sz * vp_scale), amp, mode="add")

        # Live bidirectional trafficking synaptophysin vesicle transport packets (STVs)!
        for v in self._transport_vesicles:
            wx, wy = self._vesicle_world_xy(v)
            vx = (wx - x0_w) * vp_scale
            vy = (wy - y0_w) * vp_scale
            if not (2.0 <= vx < out_w - 2.0 and 2.0 <= vy < out_h - 2.0):
                continue
            r_px = max(0.80, float(v["r"]) * vp_scale)
            # Moving vesicles shine crisply as bright trafficking magenta puncta
            amp = float(v["amp"]) * (135.0 if v["bright"] else 92.0)
            stamp_gaussian_spot(vp, vx, vy, max(0.72, r_px * 0.68), amp, mode="add")

        return np.clip(vp, 0.0, 255.0).astype(np.float32)

    def _spectral_state_key(self) -> tuple:
        return super()._spectral_state_key() + (int(self._state_version),)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without baked pedestal or noise."""
        if mode_id == 1:
            return self._render_map2_raw_viewport()
        if mode_id == 2:
            return self._render_syn_raw_viewport()
        return super()._render_raw_fluo_channel(mode_id)

    def _render_for_mode(self, mode: int):
        """Render active channel directly into viewport space."""
        if mode in self._extra_channels:
            self._last_was_direct_vp = False
            ch = self._extra_channels[mode]
            if ch.get("image") is not None:
                return ch["image"]
            if ch.get("render_fn"):
                return ch["render_fn"]()
            self._last_was_direct_vp = True
            return self._render_phase_viewport()

        self._last_was_direct_vp = True
        if mode == 0:
            return self._render_phase_viewport()
        if mode == 1:
            raw = self._render_map2_raw_viewport()
            return np.clip(raw + np.float32(2.6), 0.0, 255.0).astype(np.uint8)
        if mode == 2:
            raw = self._render_syn_raw_viewport()
            return np.clip(raw + np.float32(2.4), 0.0, 255.0).astype(np.uint8)
        return self._render_phase_viewport()

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Return directly when _render_for_mode already rendered viewport pixels."""
        return full if self._last_was_direct_vp else super()._crop_fov(full)

    def _apply_pipeline(self, viewport: np.ndarray, exposure: float) -> np.ndarray:
        """Apply OpticalPipeline + fast sCMOS shot & read noise."""
        out = super()._apply_pipeline(viewport, exposure)
        if not np.any(out):
            return out
        mode = self.mode
        if mode in self._cam_noise_params:
            read_std, photon_k, offset = self._cam_noise_params[mode]
            rng = self._cam_rng[mode]
            exp_factor = max(float(exposure) / 50.0, 0.1)
            eff_photon_k = photon_k / math.sqrt(exp_factor)

            f = out.astype(np.float32)
            if offset > 0.0:
                f += np.float32(offset)
            noise = rng.standard_normal(f.shape, dtype=np.float32)
            f += noise * (np.float32(read_std) + np.float32(eff_photon_k) * np.sqrt(np.maximum(f, 0.0)))
            out = np.clip(f, 0.0, 255.0).astype(np.uint8)
        return out

    def _apply_exposure(self, viewport, exposure, intensity):
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        if abs(scale - 1.0) < 1e-6:
            return viewport
        if scale <= 0.0:
            return np.zeros_like(viewport)
        return np.clip(viewport.astype(np.float32) * np.float32(scale), 0.0, 255.0).astype(
            np.uint8
        )

    def _auto_step_tick(self):
        if self.auto_step:
            self._snap_counter_auto += 1
            if self._snap_counter_auto >= self.snaps_per_step:
                self._snap_counter_auto = 0
                self.step()

    # ── Electrophysiology, Synaptic Network, SLM ChR2, Perfusion & Transport ─

    def enable_calcium_activity(
        self,
        frequency: float = 0.075,
        decay_rate: float = 0.34,
        peak_intensity: float = 235,
        spread_radius: float = 36,
        base_dim: float = 0.76,
    ):
        """Enable / reconfigure biophysical LIF spiking & GCaMP6f Ca2+ dynamics."""
        self._calcium_enabled = True
        self._ca_frequency = float(frequency)
        self._ca_decay = float(decay_rate)
        self._ca_peak = float(peak_intensity)
        self._ca_spread = float(spread_radius)
        self._ca_base_dim = max(0.05, min(1.0, float(base_dim)))
        self._ca_levels = np.zeros(self.n_neurons, dtype=np.float64)
        self._ca_time = 0.0
        self._ca_fire_log = []
        self._ca_last_fire = np.full(self.n_neurons, -100.0, dtype=np.float64)
        self._ca_waves: list[list[tuple[float, float]]] = [[] for _ in range(self.n_neurons)]
        self._ca_rng = np.random.default_rng(self._seed + 5000)

        # LIF + AHP + synaptic conductance state
        self._v_mem = self._ca_rng.uniform(-66.5, -58.5, size=self.n_neurons).astype(np.float64)
        self._w_ahp = np.zeros(self.n_neurons, dtype=np.float64)
        self._g_exc = np.zeros(self.n_neurons, dtype=np.float64)
        self._g_inh = np.zeros(self.n_neurons, dtype=np.float64)
        self._state_version += 1

    def enable_synaptic_connections(
        self,
        connection_prob: float = 0.58,
        max_distance: float = 295,
        weight: float = 0.75,
        delay: int = 1,
        inhibitory_fraction: float = 0.22,
        refractory: float = 3.0,
    ):
        """Build distance-dependent excitatory/inhibitory synaptic network."""
        self._synaptic_refractory = float(refractory)
        self._synaptic_enabled = True
        self._synaptic_delay = max(0, int(delay))
        self._synaptic_adj = {i: [] for i in range(self.n_neurons)}
        self._synaptic_queue = []

        conn_rng = np.random.default_rng(self._seed + 9000)

        # Assign ~inhibitory_fraction of neurons as GABAergic interneurons (stellate cells only
        # when available so pyramidal neurons remain glutamatergic excitatory!)
        n_inh = int(round(self.n_neurons * float(inhibitory_fraction)))
        stellate_ids = [i for i, n in enumerate(self.neurons) if n["type"] == "stellate"]
        bipolar_ids = [i for i, n in enumerate(self.neurons) if n["type"] == "bipolar"]
        conn_rng.shuffle(stellate_ids)
        conn_rng.shuffle(bipolar_ids)
        inh_pool = stellate_ids + bipolar_ids
        inh_set = set(inh_pool[: min(n_inh, len(inh_pool))])
        for i, n in enumerate(self.neurons):
            n["inhibitory"] = i in inh_set

        for i in range(self.n_neurons):
            si = self.neurons[i]
            is_inh = si["inhibitory"]
            for j in range(self.n_neurons):
                if i == j:
                    continue
                sj = self.neurons[j]
                dist = math.hypot(si["soma_x"] - sj["soma_x"], si["soma_y"] - sj["soma_y"])
                if dist > max_distance:
                    continue
                dist_factor = 1.0 - (dist / max_distance) ** 2
                if conn_rng.random() < connection_prob * max(0.25, dist_factor):
                    w = -abs(weight) * 0.65 if is_inh else abs(weight)
                    self._synaptic_adj[i].append((j, float(w)))

            # Guarantee every excitatory neuron with neighbors has >=1 outgoing excitatory synapse
            if not is_inh and not self._synaptic_adj[i] and self.n_neurons > 1:
                dists = [
                    (math.hypot(si["soma_x"] - self.neurons[j]["soma_x"], si["soma_y"] - self.neurons[j]["soma_y"]), j)
                    for j in range(self.n_neurons)
                    if j != i
                ]
                dists.sort()
                if dists and dists[0][0] <= max_distance * 1.45:
                    self._synaptic_adj[i].append((dists[0][1], float(abs(weight))))

        self._n_synapses = sum(len(v) for v in self._synaptic_adj.values())

    def get_connectivity_ground_truth(self):
        """Return synaptic connectivity graph & E/I identities for ground truth."""
        if not self._synaptic_enabled:
            return {"enabled": False}
        adj = {
            pre: [(post, round(w, 2)) for post, w in posts]
            for pre, posts in self._synaptic_adj.items()
            if posts
        }
        return {
            "enabled": True,
            "n_neurons": self.n_neurons,
            "n_synapses": self._n_synapses,
            "delay_steps": self._synaptic_delay,
            "inhibitory_neurons": [i for i, n in enumerate(self.neurons) if n.get("inhibitory")],
            "adjacency": adj,
        }

    def apply_drug(self, drug_name: str, onset_rate: float | None = None):
        """Apply a neuroactive drug ('ttx', 'bicuculline', 'glutamate', 'gabazine', 'kcl')."""
        drug_name = drug_name.lower()
        if drug_name not in self._drug_profiles:
            raise ValueError(
                f"Unknown drug: {drug_name}. Available: {list(self._drug_profiles.keys())}"
            )
        self._drug_active = True
        self._drug_name = drug_name
        self._drug_washing_out = False
        if onset_rate is not None:
            self._drug_profiles[drug_name]["onset_rate"] = float(onset_rate)

    def remove_drug(self, washout_rate: float | None = None):
        """Initiate drug washout back to baseline."""
        if not self._drug_active:
            return
        self._drug_washing_out = True
        if washout_rate is not None and self._drug_name:
            self._drug_profiles[self._drug_name]["washout_rate"] = float(washout_rate)

    def _read_perfusion(self) -> None:
        """Sync Perfusion state device -> reversible TTX / Bicuculline / Wash / Fix pharmacology."""
        perf = self.state_devices.get("Perfusion")
        if not isinstance(perf, dict):
            return
        label = str(perf.get("label") or perf.get("Label") or "Off")
        low = label.lower()
        before = (self._perfusion_prev_label or "").lower()
        self._perfusion_prev_label = label

        self._fixed = low == "fix"
        if self._fixed:
            return

        drug_map = {"drug": "ttx", "drug_b": "bicuculline"}
        if low in drug_map:
            target_drug = drug_map[low]
            if not (self._drug_active and self._drug_name == target_drug and not self._drug_washing_out):
                self.apply_drug(target_drug)
        elif low == "wash":
            self.remove_drug(washout_rate=0.35)
        elif low == "off" and before in ("drug", "drug_b"):
            self.remove_drug(washout_rate=0.30)
        elif before in ("drug", "drug_b") and low not in drug_map:
            self.remove_drug(washout_rate=0.28)

    def _update_drug_effect(self, dt: float = 1.0):
        """Update drug concentration/effect level with dt-scaled exponential onset/washout."""
        if not self._drug_active or not self._drug_name:
            return
        profile = self._drug_profiles[self._drug_name]
        if self._drug_washing_out:
            self._drug_effect = max(0.0, self._drug_effect - profile["washout_rate"] * dt)
            if self._drug_effect <= 1e-4:
                self._drug_effect = 0.0
                self._drug_active = False
                self._drug_name = None
                self._drug_washing_out = False
        else:
            target = profile["target_effect"]
            self._drug_effect += profile["onset_rate"] * (target - self._drug_effect) * dt
            self._drug_effect = min(1.0, self._drug_effect)

    def _temp_rate_factor(self) -> float:
        """Temperature-dependent Q10 rate multiplier (~2.4 at 37 °C)."""
        return self._temp_q10_factor(q10=2.4)

    def _drug_blocks(self) -> tuple[float, float, float, float]:
        """Return (ttx_block, gaba_block, exc_boost, firing_mult_eff)."""
        if not (self._drug_active and self._drug_name and self._drug_effect > 1e-4):
            return 0.0, 0.0, 0.0, 1.0
        p = self._drug_profiles[self._drug_name]
        e = float(self._drug_effect)
        ttx_b = p.get("ttx_block", 0.0) * e
        gaba_b = p.get("gaba_block", 0.0) * e
        exc_b = p.get("exc_boost", 0.0) * e
        f_mult = 1.0 + (p.get("firing_mult", 1.0) - 1.0) * e
        return ttx_b, gaba_b, exc_b, max(0.0, f_mult)

    def _trigger_spike(self, idx: int, *, amp: float = 1.0, is_optogenetic: bool = False):
        """Record an action potential on neuron idx, launch bAP Ca2+ wave, enqueue synapses."""
        self._v_mem[idx] = -70.0
        self._w_ahp[idx] = min(18.0, self._w_ahp[idx] + (3.2 if is_optogenetic else 4.2))
        self._ca_levels[idx] = float(np.clip(self._ca_levels[idx] + 0.92 * amp, 0.0, 1.32))
        self._ca_last_fire[idx] = self._ca_time
        self._ca_fire_log.append((round(float(self._ca_time), 3), int(idx)))
        self._ca_waves[idx].append((float(self._ca_time), float(amp)))
        if len(self._ca_waves[idx]) > 6:
            self._ca_waves[idx] = self._ca_waves[idx][-6:]

        if self._synaptic_enabled:
            ttx_b, gaba_b, _, _ = self._drug_blocks()
            if ttx_b < 0.72:
                rel_scale = max(0.0, 1.0 - ttx_b) * (1.42 if is_optogenetic else 1.0)
                for post, w in self._synaptic_adj.get(idx, []):
                    w_eff = w * rel_scale
                    if w_eff < 0.0:
                        w_eff *= max(0.0, 1.0 - gaba_b)
                    if abs(w_eff) > 0.02:
                        delivery_t = self._ca_time + max(0.5, float(self._synaptic_delay))
                        self._synaptic_queue.append((delivery_t, post, w_eff))

    def _map_mask_to_world_bool(self, mask: np.ndarray) -> np.ndarray:
        """Convert viewport-space or world-space SLM mask to (height, width) bool."""
        arr = np.asarray(mask)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1)
        if arr.shape == (self.height, self.width):
            return arr > 0
        mapped = self._map_slm_to_world(arr)
        return np.asarray(mapped) > 0

    def _is_neuron_illuminated(self, idx: int) -> bool:
        """Check whether SLM light falls on neuron soma or proximal hillock."""
        if self._slm_mask is None:
            return False
        n = self.neurons[idx]
        sx, sy = int(round(n["soma_x"])), int(round(n["soma_y"]))
        r = max(3, int(round(n["soma_r"] * 0.75)))
        x0 = max(0, sx - r)
        x1 = min(self.width, sx + r + 1)
        y0 = max(0, sy - r)
        y1 = min(self.height, sy + r + 1)
        if x1 <= x0 or y1 <= y0:
            return False
        return bool(np.any(self._slm_mask[y0:y1, x0:x1]))

    def _handle_mask(self, mask):
        """Map SLM mask to world coordinates and deliver ChR2 optogenetic depolarization."""
        if mask is not None and np.any(mask):
            self._slm_mask = self._map_mask_to_world_bool(mask)
        else:
            self._slm_mask = None
        if self._slm_mask is not None and self._calcium_enabled and not self._fixed:
            self._apply_slm_stimulation()
            self._state_version += 1

    def apply_slm_mask(self, mask: np.ndarray) -> None:
        """Apply an SLM ChR2 stimulation mask directly (convenience helper)."""
        self._handle_mask(mask)

    def _apply_slm_stimulation(self):
        """ChR2 optogenetic stimulation: illuminated neurons immediately depolarize & fire."""
        if self._slm_mask is None or not self._calcium_enabled or self._fixed:
            return
        self._read_perfusion()
        ttx_b, _, _, _ = self._drug_blocks()
        if ttx_b >= 0.72:
            return

        # Guard against duplicate immediate firing when setSLMImage + displaySLMImage
        # are called back-to-back at the exact same simulation timestamp
        same_tick = abs(self._ca_time - self._slm_last_stim_time) < 1e-6
        fired_any = False
        for i in range(self.n_neurons):
            if not self._is_neuron_illuminated(i):
                continue
            if same_tick and (self._ca_time - self._ca_last_fire[i]) < 0.25:
                continue
            if self._ca_levels[i] < 0.55 or (self._ca_time - self._ca_last_fire[i]) >= 1.5:
                self._trigger_spike(i, amp=1.08, is_optogenetic=True)
                fired_any = True
            else:
                self._v_mem[i] = min(-50.5, self._v_mem[i] + 8.0)
        if fired_any:
            self._slm_last_stim_time = self._ca_time

    def _step_vesicles(self, dt: float) -> None:
        """Advance bidirectional kinesin/dynein axonal & dendritic vesicular transport.

        Continues uninterrupted during TTX (Na+ channel block does not halt ATP-driven
        molecular motors!), scales with Temperature Q10, and stops only under Fix.
        """
        if not self._transport_vesicles or dt <= 0.0:
            return
        tracks = self._transport_tracks
        temp_factor = self._temp_rate_factor()
        eff_dt = float(dt) * temp_factor
        self._vesicle_time += eff_dt
        rng = self._vesicle_rng

        # Stochastic run-pause-reversal transition probabilities (dt-invariant)
        p_pause = 1.0 - math.exp(-0.14 * eff_dt)
        p_reverse_on_resume = 0.26

        for v in self._transport_vesicles:
            _, _, total_l, _ = tracks[v["track"]]
            if v["state"] == "paused":
                v["pause_t"] -= eff_dt
                if v["pause_t"] <= 0.0:
                    v["pause_t"] = 0.0
                    if rng.random() < p_reverse_on_resume:
                        v["dir"] = -v["dir"]
                        v["n_reversals"] += 1
                    v["state"] = "anterograde" if v["dir"] > 0.0 else "retrograde"
                    v["v"] = v["dir"] * v["speed"]
                else:
                    v["v"] = 0.0
                continue

            # Processive kinesin/dynein run along spline
            s_new = v["s"] + v["dir"] * v["speed"] * eff_dt
            if s_new <= 0.0:
                s_new = -s_new
                v["dir"] = 1.0
                v["n_reversals"] += 1
                v["state"] = "paused"
                v["pause_t"] = float(rng.uniform(0.45, 1.35))
                v["v"] = 0.0
            elif s_new >= total_l:
                s_new = max(0.0, 2.0 * total_l - s_new)
                v["dir"] = -1.0
                v["n_reversals"] += 1
                v["state"] = "paused"
                v["pause_t"] = float(rng.uniform(0.45, 1.35))
                v["v"] = 0.0
            else:
                if rng.random() < p_pause:
                    v["state"] = "paused"
                    v["pause_t"] = float(rng.uniform(0.55, 2.10))
                    v["n_pauses"] += 1
                    v["v"] = 0.0
                else:
                    v["v"] = v["dir"] * v["speed"]

            v["s"] = float(np.clip(s_new, 0.0, total_l))

    def _step_spines(self, dt: float) -> None:
        """Subtle actin-driven micro-motility of dynamic thin/mushroom dendritic spines."""
        if not self._spine_dynamic or dt <= 0.0:
            return
        eff_dt = float(dt) * self._temp_rate_factor()
        for sp in self._spine_dynamic:
            sp["phase"] += sp["omega"] * eff_dt
            ph = sp["phase"]
            cur_len = max(0.85, sp["base_len"] + sp["amp_len"] * math.sin(ph))
            sway = sp["amp_sway"] * math.cos(0.73 * ph + 0.5)
            sp["len_cur"] = cur_len
            sp["sway_cur"] = sway
            px = sp["bx"] + sp["nx"] * cur_len + sp["tx"] * sway
            py = sp["by"] + sp["ny"] * cur_len + sp["ty"] * sway
            sp["px"] = px
            sp["py"] = py
            self.spines[sp["idx"]] = (px, py, sp["head_r"], sp["stype"])

    def step(self, dt: float = 1.0):
        """Advance vesicular transport, spine motility, pharmacology, and LIF spiking network."""
        dt = float(dt)
        self._read_perfusion()
        self._accumulate_z_drift(dt)
        if self._fixed:
            return

        self._time += dt
        self._state_version += 1

        # 1. Live bidirectional kinesin/dynein vesicular transport & spine motility
        self._step_vesicles(dt)
        self._step_spines(dt)

        if not self._calcium_enabled:
            return

        temp_factor = self._temp_rate_factor()
        self._ca_time += dt
        self._update_drug_effect(dt)

        # Prune expired dendritic bAP wave entries
        for ni in range(self.n_neurons):
            if self._ca_waves[ni]:
                self._ca_waves[ni] = [
                    (tf, amp) for (tf, amp) in self._ca_waves[ni] if (self._ca_time - tf) < 9.0
                ]

        # Exponential GCaMP6f Ca2+ decay (Q10-scaled)
        effective_decay = min(2.5, self._ca_decay * temp_factor)
        self._ca_levels *= math.exp(-effective_decay * dt)

        ttx_b, gaba_b, exc_b, f_mult = self._drug_blocks()

        # Deliver due synaptic events into excitatory / inhibitory conductances
        if self._synaptic_enabled and self._synaptic_queue:
            pending = []
            for fire_t, post_idx, w in self._synaptic_queue:
                if self._ca_time >= fire_t:
                    if ttx_b < 0.72:
                        if w >= 0.0:
                            # Bicuculline disinhibition enhances recurrent excitation
                            boost = 1.0 + 0.65 * exc_b
                            self._g_exc[post_idx] = min(
                                3.5, self._g_exc[post_idx] + w * boost
                            )
                        else:
                            inh_w = abs(w) * max(0.0, 1.0 - gaba_b)
                            self._g_inh[post_idx] = min(3.0, self._g_inh[post_idx] + inh_w)
                else:
                    pending.append((fire_t, post_idx, w))
            self._synaptic_queue = pending

        # Substepped Leaky Integrate-and-Fire (LIF) + AHP bursting dynamics
        n_sub = max(1, int(math.ceil(dt / 0.25)))
        sub_dt = dt / n_sub
        eff_h = sub_dt * temp_factor

        # Spontaneous synaptic noise scales smoothly with frequency & temperature
        # (completely silenced under TTX!)
        spont_drive = (
            max(0.0, self._ca_frequency * f_mult) * max(0.0, 1.0 - ttx_b)
        )
        # Under Bicuculline (GABA_A block), coordinated network burst pacemaker drive
        burst_sync_kick = 0.0
        if gaba_b > 0.35 and ttx_b < 0.3:
            # Periodic disinhibited network burst initiation when AHP has recovered
            mean_ahp = float(np.mean(self._w_ahp))
            if mean_ahp < 3.4 and self._ca_rng.random() < (0.18 * gaba_b * eff_h * n_sub):
                burst_sync_kick = 14.5 * gaba_b

        for _ in range(n_sub):
            # Decay synaptic conductances & AHP adaptation
            self._g_exc *= math.exp(-eff_h / 1.55)
            self._g_inh *= math.exp(-eff_h / 2.30)
            self._w_ahp *= math.exp(-eff_h / 6.20)

            for i in range(self.n_neurons):
                time_since_fire = self._ca_time - self._ca_last_fire[i]
                # Sustained SLM ChR2 photocurrent
                chr2_i = (
                    38.0
                    if (self._slm_mask is not None and self._is_neuron_illuminated(i) and ttx_b < 0.72)
                    else 0.0
                )

                # Synaptic currents (Excitatory pushes toward 0 mV, Inhibitory clamps near -74 mV)
                i_syn = (
                    self._g_exc[i] * (0.0 - self._v_mem[i]) * 0.96
                    + self._g_inh[i] * (-74.0 - self._v_mem[i]) * 0.68
                )
                # Background noisy synaptic drive
                i_bg = (
                    (7.5 * spont_drive + 4.8 * exc_b + burst_sync_kick) * max(0.0, 1.0 - ttx_b)
                    + self._ca_rng.normal(0.0, 5.2 * math.sqrt(max(spont_drive, 0.01))) * math.sqrt(max(eff_h, 1e-4)) / max(eff_h, 1e-4) * 0.25
                )

                dv = ((-65.0 - self._v_mem[i]) - self._w_ahp[i] * 2.1 + i_syn + i_bg + chr2_i) / 2.35
                self._v_mem[i] = float(np.clip(self._v_mem[i] + dv * eff_h, -78.0, -44.0))

                # Action potential threshold crossing (blocked under TTX!)
                refr = self._synaptic_refractory * (0.55 if gaba_b > 0.4 else 1.0)
                if ttx_b < 0.72 and time_since_fire >= refr:
                    fired = self._v_mem[i] >= -50.0
                    # Small stochastic spontaneous spike chance matching configured _ca_frequency
                    if (
                        not fired
                        and self._ca_levels[i] < 0.16
                        and self._ca_rng.random() < min(0.85, spont_drive * eff_h)
                    ):
                        fired = True
                    if fired:
                        spike_amp = 1.24 if gaba_b > 0.4 else 1.0
                        self._trigger_spike(i, amp=spike_amp, is_optogenetic=(chr2_i > 0.0))

            burst_sync_kick = 0.0

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — identical to step()."""
        self.step(dt)

    # ── Extra channels & Ground Truth ────────────────────────────────────────

    def add_channel(self, mode_id, name, led, filt, render_fn):
        """Register an extra fluorescence channel."""
        self._extra_channels[mode_id] = {
            "name": name,
            "led": led,
            "filter": filt,
            "render_fn": render_fn,
            "image": None,
        }

    def get_ground_truth(self):
        """Return comprehensive morphological, electrophysiological & transport ground truth."""
        neuron_data = []
        total_length = 0.0
        total_branches = 0
        total_puncta = len(self.puncta)

        for ni, neuron in enumerate(self.neurons):
            n_length = sum(
                math.hypot(x1 - x0, y1 - y0) for (x0, y0, x1, y1, _, _) in neuron["segments"]
            )
            n_dend_length = sum(
                math.hypot(x1 - x0, y1 - y0)
                for (x0, y0, x1, y1, _, is_d) in neuron["segments"]
                if is_d
            )
            n_branches = len(neuron["branch_points"])
            total_length += n_length
            total_branches += n_branches
            neuron_data.append({
                "type": neuron["type"],
                "inhibitory": bool(neuron.get("inhibitory", False)),
                "soma_x": round(neuron["soma_x"], 1),
                "soma_y": round(neuron["soma_y"], 1),
                "soma_r": round(neuron["soma_r"], 1),
                "total_neurite_length": round(n_length, 1),
                "dendrite_length": round(n_dend_length, 1),
                "n_branch_points": n_branches,
                "n_segments": len(neuron["segments"]),
            })

        total_spines = len(self.spines)
        total_varicosities = sum(len(n.get("varicosities", [])) for n in self.neurons)

        n_antero = sum(1 for v in self._transport_vesicles if v["state"] == "anterograde")
        n_retro = sum(1 for v in self._transport_vesicles if v["state"] == "retrograde")
        n_paused = sum(1 for v in self._transport_vesicles if v["state"] == "paused")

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
            "vesicle_transport": {
                "n_vesicles": len(self._transport_vesicles),
                "n_anterograde": n_antero,
                "n_retrograde": n_retro,
                "n_paused": n_paused,
                "total_pauses": sum(int(v["n_pauses"]) for v in self._transport_vesicles),
                "total_reversals": sum(int(v["n_reversals"]) for v in self._transport_vesicles),
                "vesicle_time": round(float(self._vesicle_time), 2),
            },
        }

        if self._calcium_enabled:
            gt["calcium"] = {
                "time": round(float(self._ca_time), 3),
                "levels": [round(float(v), 3) for v in self._ca_levels],
                "v_mem": [round(float(v), 2) for v in self._v_mem],
                "n_active": int(np.sum(self._ca_levels > 0.15)),
                "total_fires": len(self._ca_fire_log),
                "fire_log": self._ca_fire_log[-50:],
            }

        if self._drug_active:
            profile = self._drug_profiles[self._drug_name]
            gt["drug"] = {
                "name": self._drug_name,
                "effect": round(float(self._drug_effect), 3),
                "firing_mult": profile["firing_mult"],
                "washing_out": self._drug_washing_out,
            }

        return gt
