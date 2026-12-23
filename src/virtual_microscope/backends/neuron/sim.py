"""NeuronSim: a living hippocampal culture (about two weeks in vitro).

One state drives all channels.  The neurites are elastic chains of nodes (``morphology``)
that hang between the somata and the glial carpet; the carpet creeps, microglia squeeze
through and push neurites aside, growth cones explore, vesicles commute (``dynamics``,
``residents``).  Membrane potential, spikes and calcium are computed for every neuron and
calcium for every dendritic node and spine, so an action potential runs into the dendrites
and a single synapse can light up alone.

Every frame is drawn from this state at the resolution of the active objective
(``raster``): fluorescence and refractive index are integrated along the optical axis, each
object has its own height, and moving the focus brings somata, neurites or glia into focus.

Channels
  0  phase contrast (or brightfield, DIC, darkfield on a ``MicroscopeRig``)
  1  green cell fill: MAP2-GFP structure plus GCaMP6f activity
  2  synaptophysin-mScarlet3: presynaptic boutons and travelling vesicle packets
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur, vignette_map
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

from . import dynamics as dyn
from . import raster as rs
from .glia import PAD, AstrocyteCarpet
from .morphology import AXON, DENDRITE, DS_AXON, DS_DENDRITE, grow_culture, place_somata
from .residents import Debris, GrowthCones, Microglia

# Optical path per world px of glia, debris and organelles (rad)
_PHASE = 0.135
# Neurons: the path saturates with thickness (_BULK rad at most, half of it at _HALF world px), because a
# lens of this aperture collects less and less contrast from a thick body.  They stay grey, never black.
_BULK, _HALF = 0.38, 3.2
_GLIA = 0.78
# The same for fluorescence: light from above and below the focal plane is spread out
_DEEP = 17.0
# Diffraction blur (sigma, world px) and widening per um of defocus (world px / um)
_PSF = {10: 0.72, 20: 0.42, 40: 0.23, 100: 0.155}
_DEFOCUS = {10: 0.07, 20: 0.20, 40: 0.33, 100: 0.42}
# Exposure is usually shorter at 10x than what the thin branches need at 100x
_GAIN = {10: 1.45, 20: 1.22, 40: 1.22, 100: 1.22}
_Z_CARPET = -1.5
# Cell bodies are spread: thickness at the centre / radius
_FLAT = 0.66
_HALO_PX = {10: 10.5, 20: 15.0, 40: 25.0, 100: 45.0}

_DRUGS = {
    # onset / washout per s, and what the drug does
    "ttx": dict(onset=0.55, washout=0.30, ttx=1.0, gaba=0.0, boost=0.0,
                description="Na+ channel blocker: action potentials stop, single synapses and transport go on"),
    "bicuculline": dict(onset=0.45, washout=0.25, ttx=0.0, gaba=1.0, boost=0.6,
                        description="GABA_A antagonist: the network fires in large synchronous bursts"),
    "glutamate": dict(onset=0.22, washout=0.14, ttx=0.0, gaba=0.2, boost=1.4,
                      description="excitatory transmitter: raises the firing rate"),
    "gabazine": dict(onset=0.25, washout=0.16, ttx=0.0, gaba=1.0, boost=0.4,
                     description="GABA_A antagonist: synchronous bursting"),
    "kcl": dict(onset=0.28, washout=0.16, ttx=0.0, gaba=0.3, boost=2.2,
                description="depolarisation by high potassium: strong firing"),
}


class NeuronSim(SimBase):
    """Living hippocampal neurons on an astrocyte carpet."""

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
        internal_scale: int = 4,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale,
            fixed_dt=1.0, auto_step=False, snaps_per_step=1,
            mode_map={("TagGFP2(483/506)", "BLUE"): 1, ("mScarlet3(569/592)", "GREEN"): 2},
        )
        self.n_neurons = int(n_neurons)
        self._seed = int(seed)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("map2_gcamp", 1, "EGFP"),
            SampleFluorophore("synaptophysin", 2, "mScarlet3"),
        ]
        chromatic = {"objective_type": "fluorite", "reference_wavelength": 550, "magnification": 40}
        # Diffraction is part of the drawing; the pipeline adds aberrations and bleaching
        self._pipeline = {
            0: OpticalPipeline(psf_sigma=0.0, noise={}, vignette=0.0, rng_seed=seed + 600),
            1: OpticalPipeline(psf_sigma=0.30, noise={}, vignette=0.0, chromatic=dict(chromatic), rng_seed=seed + 601),
            2: OpticalPipeline(psf_sigma=0.30, noise={}, vignette=0.0, chromatic=dict(chromatic), rng_seed=seed + 602),
        }
        self._register_modality_profiles({
            "widefield_scout": {"psf_sigma_mult": 1.0, "exposure_ceiling_ms": 200.0, "bleach_rate_mult": 0.3},
            "confocal": {"psf_sigma_mult": 0.7, "exposure_ceiling_ms": 500.0, "bleach_rate_mult": 1.0},
            "sted_burst": {"psf_sigma_mult": 0.25, "exposure_ceiling_ms": 50.0, "bleach_rate_mult": 8.0,
                           "channels_allowed": ["mScarlet3(569/592)"]},
        })
        self._cam_rng = np.random.default_rng(seed + 1600)
        self._tiles = rs.noise_tiles(seed + 11, 1.6)
        self._state_version = 0

        self._grow(neuron_types)
        self._wire()
        self._start_clocks()
        self._advance_slow(40)                               # the culture is already in motion at t = 0

    # ── Building the culture ─────────────────────────────────────────────────

    def _grow(self, neuron_types) -> None:
        rng = np.random.default_rng(self._seed)
        size, n = float(self.width), self.n_neurons
        area = (size / 512.0) ** 2

        kinds = []
        for i in range(n):
            if neuron_types and i < len(neuron_types):
                kinds.append(str(neuron_types[i]))
            else:
                kinds.append(str(rng.choice(["pyramidal", "stellate", "bipolar"], p=[0.62, 0.26, 0.12])))
        if not neuron_types and kinds:
            kinds[0] = "pyramidal"                             # the first one seen should be the textbook cell
        # GABAergic interneurons: about a fifth, never pyramidal cells if there is a choice
        order = sorted(range(n), key=lambda i: (kinds[i] == "pyramidal", rng.random()))
        inhibitory = set(order[: int(round(0.22 * n))])
        radii = np.array([rng.uniform(*{"pyramidal": (10.0, 15.6), "stellate": (8.6, 13.6), "bipolar": (8.0, 11.0)}
                                      .get(k, (10.0, 14.0))) for k in kinds])
        pos = place_somata(rng, n, size, radii)
        somata = [self._new_soma(rng, *pos[i], radii[i], kinds[i], i in inhibitory) for i in range(n)]
        # Neighbours whose cell body lies just outside the field
        n_out = int(round(5 * math.sqrt(area)))
        for _ in range(n_out):
            k = str(rng.choice(["pyramidal", "stellate"], p=[0.75, 0.25]))
            r = rng.uniform(10.5, 15.0)
            u, d = rng.uniform(0.0, size), rng.uniform(r + 14.0, r + 60.0)
            x, y = ((-d, u), (size + d, u), (u, -d), (u, size + d))[int(rng.integers(0, 4))]
            somata.append(self._new_soma(rng, x, y, r, k, k == "stellate"))
        self._somata = somata
        self._n_all = len(somata)

        net = self._net = grow_culture(rng, somata, size, n_through=int(round(46 * area ** 0.75)))
        nn = len(net.x)
        self._x, self._y = net.x.copy(), net.y.copy()          # where the nodes are now
        self._dx, self._dy = np.zeros(nn), np.zeros(nn)        # elastic displacement
        self._nx, self._ny = np.zeros(nn), np.zeros(nn)
        dyn.normals(net.x, net.y, net.c0, net.c1, self._nx, self._ny)
        clen = net.c1 - net.c0
        self._node_step = np.where(net.kind == AXON, DS_AXON, DS_DENDRITE)
        chain_of = np.repeat(np.arange(len(net.c0)), clen)
        is_ax = net.kind[chain_of] == AXON
        free = np.clip(1.0 - net.stiff / 0.5, 0.0, 1.0)
        self._sway = np.where(is_ax, 0.085 * free, 0.05)
        pr = np.random.default_rng(self._seed + 21)
        ph = pr.uniform(0, 2 * np.pi, (2, len(net.c0)))[:, chain_of]
        a1, a2 = ph[0] + net.arc / 21.0, ph[1] - net.arc / 33.0
        self._sway_ph = np.stack([np.sin(a1), np.cos(a1), np.sin(a2), np.cos(a2)], 1)
        # Slow creep of the carpet: a handful of long waves with wandering amplitudes
        k = 2 * np.pi / pr.uniform(260.0, 620.0, 5)
        a = pr.uniform(0, 2 * np.pi, 5)
        self._wave_k = (k * np.cos(a), k * np.sin(a), pr.uniform(0, 2 * np.pi, 5))
        self._wave_amp = dyn.SmoothNoise(pr, (2, 5), 16.0, 0.95)
        self._modes = dyn.carpet_modes(net.x, net.y, *self._wave_k)
        self._bx, self._by = net.x.copy(), net.y.copy()        # where they are attached

        # Brightness of the fill differs strongly between cells
        expr = np.exp(pr.normal(0.0, 0.33, self._n_all))
        self._expr = np.clip(expr, 0.65, 1.30)
        self._expr[n:] *= 0.8
        ax_expr = np.exp(pr.normal(-0.2, 0.45, len(net.c0)))
        self._chain_expr = np.where(net.cell >= 0, self._expr[net.cell], ax_expr)
        self._node_expr = self._chain_expr[chain_of]
        self._syn_expr = np.exp(pr.normal(0.0, 0.4, len(net.c0)))
        # Synaptophysin passes through the first stretch of an axon without staying there
        root = (net.cell >= 0) & (net.kind == AXON) & (net.parent == -1)
        self._axon_root = np.where(root[chain_of], np.clip(net.arc / 11.0, 0.0, 1.0), 1.0)     # hidden in the soma
        self._sorting = np.where(root[chain_of], np.clip((net.arc - 6.0) / 40.0, 0.0, 1.0), 1.0)

        self._split_near_far(chain_of)
        self._soma_appearance(pr)
        soma_xy = np.array([[s["x"], s["y"]] for s in somata])
        soma_r = np.array([s["r"] for s in somata])
        self._soma_rest, self._soma_r = soma_xy, soma_r
        self._soma_xy = soma_xy.copy()

        self._carpet = AstrocyteCarpet(size, self._seed)
        self._phi_glia = _GLIA * _PHASE * float(np.median(self._carpet.relief))
        self._microglia = Microglia(max(1, int(round(2 * area))), size, self._seed, soma_xy, soma_r)
        self._debris = Debris(int(round(38 * area)), size, self._seed, soma_xy, soma_r, max(1, int(round(area))))
        # Fine grit from the dissociation: specks and short shreds stuck to everything
        k = int(260 * area)
        self._grit = (*pr.uniform(-10.0, size + 10.0, (2, k)), 0.26 * np.exp(pr.normal(0.0, 0.45, k)),
                      1.7 * np.exp(pr.normal(0.0, 0.4, k)))
        self._choose_growth_cones(pr, area)
        self._load_vesicles(pr, area)
        self._load_mitochondria(pr)

        self.neurons = []
        for i, s in enumerate(somata[:n]):
            mine = np.flatnonzero(net.cell == i)
            dend = [c for c in mine if net.kind[c] == DENDRITE]
            self.neurons.append({
                "type": s["type"], "inhibitory": bool(s["inhibitory"]),
                "soma_x": float(s["x"]), "soma_y": float(s["y"]), "soma_r": float(s["r"]),
                "nuc_x": 0.0, "nuc_y": 0.0, "nuc_r": float(s["nuc_r"]),
                "primary_angles": [(float(a), float(r)) for a, r, _ in s["primaries"]],
                "dendrite_length": float(sum(net.arc[net.c1[c] - 1] for c in dend)),
                "axon_length": float(sum(net.arc[net.c1[c] - 1] for c in mine if net.kind[c] == AXON)),
                "n_branches": sum(1 for _, c, _ in net.branch_points if c == i),
                "n_chains": len(mine),
            })

    def _new_soma(self, rng, x, y, r, kind, inhibitory) -> dict:
        """Cell body with the angles, calibres and growth budgets of its processes."""
        ax = rng.uniform(-math.pi, math.pi)
        prim = []

        def around(k, start, span, even):
            """``k`` directions within ``span``: irregular gaps, but never two on top of each other."""
            gaps = rng.dirichlet(np.full(k + 1, even)) * max(0.1, span - 0.42 * (k - 1))
            return start + np.cumsum(gaps[:k]) + 0.42 * np.arange(k)

        if kind == "pyramidal":
            # One thick apical dendrite, a tuft of thin basal ones of unequal calibre
            prim.append((ax, rng.uniform(2.1, 3.3), rng.uniform(260.0, 420.0)))
            span = rng.uniform(2.2, 4.2)
            for a in around(int(rng.integers(2, 6)), ax + math.pi + rng.normal(0.0, 0.35) - 0.5 * span, span, 1.6):
                prim.append((a, float(np.clip(1.0 * math.exp(rng.normal(0.0, 0.32)), 0.65, 1.8)), rng.uniform(110.0, 260.0)))
            branching = 0.046
        elif kind == "bipolar":
            prim += [(ax, rng.uniform(1.5, 2.3), rng.uniform(150.0, 280.0)),
                     (ax + math.pi + rng.normal(0.0, 0.45), rng.uniform(0.9, 1.7), rng.uniform(120.0, 260.0))]
            if rng.random() < 0.45:
                prim.append((ax + rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 2.0), rng.uniform(0.6, 0.95), rng.uniform(60.0, 130.0)))
            branching = 0.030
        else:
            for a in around(int(rng.integers(3, 8)), ax, 2.0 * math.pi - 0.42, 1.8):
                prim.append((a, float(np.clip(1.15 * math.exp(rng.normal(0.0, 0.40)), 0.65, 2.4)), rng.uniform(100.0, 260.0)))
            branching = 0.034
        # The axon leaves where there is room, often opposite the apical dendrite
        c = np.concatenate([[ax + math.pi + rng.normal(0.0, 0.7)], rng.uniform(-math.pi, math.pi, 8)])
        room = [min(abs((q - a + math.pi) % (2 * math.pi) - math.pi) for a, _, _ in prim) for q in c]
        axon = c[0] if room[0] > 0.45 else c[int(np.argmax(room))]
        return dict(x=float(x), y=float(y), r=float(r), type=kind, inhibitory=bool(inhibitory), axis=ax,
                    primaries=[(float(a), float(q), float(b)) for a, q, b in prim], branching=branching,
                    axon_angle=float(axon), z=float(rng.uniform(0.4, 2.4)), nuc_r=float(r * rng.uniform(0.50, 0.60)))

    def _split_near_far(self, chain_of) -> None:
        """Primary dendrites start inside the cell body and are drawn together with it."""
        net = self._net
        far0 = net.c0.copy()
        self._near = [[] for _ in range(self._n_all)]
        for c in np.flatnonzero((net.kind == DENDRITE) & (net.parent == -1)):
            i = net.cell[c]
            cut = net.c0[c] + int(np.searchsorted(net.s[net.c0[c]:net.c1[c]], self._somata[i]["r"] + 26.0))
            far0[c] = min(cut, net.c1[c] - 1)
            self._near[i].append(c)
        self._far0 = far0
        # Primary dendrites fade out inside the cell body
        r_soma = np.array([s["r"] for s in self._somata])[np.maximum(net.node_cell, 0)]
        first = (net.parent == -1)[chain_of]
        self._root_amp = np.where(first, np.clip(net.arc / (0.55 * r_soma), 0.0, 1.0) ** 2, net.amp)
        # Thick stretches lie flat on the carpet: broader than tall
        self._flat = 1.0 / (1.0 + (net.r / 4.6) ** 2)
        # MAP2 binds the microtubules of dendrites: more of it there than in the cell body
        self._map2 = 1.0 + 0.6 * np.clip((net.s - r_soma) / 45.0, 0.0, 1.0) + 1.1 * np.clip((net.s - 60.0) / 110.0, 0.0, 1.0)
        self._root_amp *= self._flat
        self._near = [np.array(v, np.int64) for v in self._near]
        self._dend = np.flatnonzero(net.kind == DENDRITE)
        self._axons = np.flatnonzero(net.kind == AXON)

    def _soma_appearance(self, rng) -> None:
        """Outline, nucleus, nucleoli and organelles of every cell body."""
        ang = rs.polar_angles()
        total = 0
        for s in self._somata:
            r, kind = s["r"], s["type"]
            a = ang - s["axis"]
            # Elongated along the axis, drawn out towards the thick dendrite, lumpy
            long = {"pyramidal": rng.uniform(1.12, 1.55), "bipolar": rng.uniform(1.45, 1.95)}.get(kind, rng.uniform(1.0, 1.28))
            t = 1.0 / np.sqrt(np.cos(a) ** 2 / long + np.sin(a) ** 2 * long)
            if kind == "pyramidal":
                t *= 1.0 + rng.uniform(0.10, 0.20) * np.cos(a) - 0.06 * np.cos(3 * a + rng.normal(0.0, 0.5))
            for m, q in ((2, 0.055), (3, 0.040), (4, 0.020), (5, 0.012), (7, 0.006)):
                t += rng.normal(0.0, q) * np.cos(m * ang) + rng.normal(0.0, q) * np.sin(m * ang)
            for p, q, _ in s["primaries"]:
                d = np.abs((ang - p + np.pi) % (2 * np.pi) - np.pi)
                # The body is drawn out into every dendrite, with hollow flanks
                w = d / (0.27 + 0.085 * q)
                t += max(0.20 + 0.050 * q, 0.98 - t[int(np.argmin(d))]) * np.exp(-np.abs(w) ** 1.35)
            t *= 0.93 / np.sqrt(np.mean(t * t))
            s["outline"] = r * t
            nr = s["nuc_r"]
            q = 0.09 * r
            s["nuc_off"] = rng.normal(0.0, q, 2) - 0.08 * r * np.array([math.cos(s["axis"]), math.sin(s["axis"])]) * (kind == "pyramidal")
            e, f = rng.uniform(0.0, 0.10), s["axis"] + rng.normal(0.0, 0.4)
            s["nuc_outline"] = nr * (1.0 + e * np.cos(2 * (ang - f)) + 0.022 * np.cos(3 * ang + rng.uniform(0, 6))
                                     + 0.014 * np.cos(5 * ang + rng.uniform(0, 6)))
            # The nucleus may lie off centre, but always inside a rind of cytoplasm
            for _ in range(12):
                px = s["nuc_off"][0] + s["nuc_outline"] * np.cos(ang)
                py = s["nuc_off"][1] + s["nuc_outline"] * np.sin(ang)
                rind = np.interp(np.arctan2(py, px), ang, s["outline"], period=2 * np.pi) - np.hypot(px, py)
                if rind.min() > 0.13 * r:
                    break
                s["nuc_off"] = 0.8 * s["nuc_off"]
                s["nuc_outline"] = 0.975 * s["nuc_outline"]
            nr = s["nuc_r"] = float(s["nuc_outline"].mean())
            k = 1 if rng.random() < 0.62 else int(rng.integers(2, 4))
            d, f = rng.uniform(0.0, 0.5, k) * nr, rng.uniform(0, 2 * np.pi, k)
            s["nucleoli"] = np.stack([d * np.cos(f), d * np.sin(f), rng.uniform(1.05, 1.7, k) * (0.75 if k > 1 else 1.0)], 1)
            m = int(17.0 * r)
            f = rng.uniform(0, 2 * np.pi, m)
            # Organelles crowd between nucleus and membrane, and at one side (Golgi)
            u = rng.uniform(0.0, 1.0, m) ** 0.8
            s["org_f"], s["org_u"] = f, u
            s["org_out"] = np.interp(f, ang % (2 * np.pi), s["outline"], period=2 * np.pi)
            # They lie around the nucleus; a few pass over it
            px, py = s["nuc_off"][0] + s["nuc_outline"] * np.cos(ang), s["nuc_off"][1] + s["nuc_outline"] * np.sin(ang)
            s["org_in"] = np.interp(f, np.arctan2(py, px), np.hypot(px, py), period=2 * np.pi)
            s["org_in"] = np.minimum(s["org_in"] * np.where(rng.random(m) < 0.07, 0.5, 1.03), 0.88 * s["org_out"])
            s["org_r"] = 0.30 * np.exp(rng.normal(0.0, 0.42, m))
            s["org_w"] = np.exp(rng.normal(-0.1, 0.38, m))
            # Few fit in where the nucleus comes close to the membrane
            s["org_w"] *= np.clip((0.93 * s["org_out"] - s["org_in"]) / (0.34 * r), 0.0, 1.0)
            s["org_a"] = rng.uniform(0.0, np.pi, m)
            s["org_e"] = 1.0 + 1.6 * rng.random(m) ** 2             # mitochondria among round vesicles
            s["org_z"] = rng.normal(0.0, 1.5, m)
            s["org_dense"] = np.where(rng.random(m) < 0.85, 1.0, -0.30)      # a few pale vacuoles
            s["plump"] = rng.uniform(0.35, 1.0)                     # flat cells are grey, tall ones paler in the middle
            s["golgi"] = rng.uniform(-math.pi, math.pi)
            s["lobe"] = (rng.uniform(-math.pi, math.pi), rng.uniform(0.3, 1.0))     # side and strength of the brighter halo
            s["tile"] = rng.uniform(0.0, 256.0, 2)
            s["breath"] = rng.uniform(0, 2 * np.pi, 3)
            s["org_i"], total = total, total + m
        self._org_noise = dyn.SmoothNoise(np.random.default_rng(self._seed + 77), (2, total), 1.6, 0.42)

    def _choose_growth_cones(self, rng, area) -> None:
        """Some axon branches that end inside the field are still growing."""
        net = self._net
        hosts = set(net.parent.tolist())
        size = self.width
        cand = []
        for c in self._axons:
            a, b = net.c0[c], net.c1[c]
            m = b - a
            if m < 24 or any(p in hosts for p in range(a, b)):
                continue
            x, y = net.x[a:b], net.y[a:b]
            if np.all((x[m // 3:] > 8) & (x[m // 3:] < size - 8) & (y[m // 3:] > 8) & (y[m // 3:] < size - 8)):
                cand.append(c)
        rng.shuffle(cand)
        chains = np.array(sorted(cand[: max(2, int(round(5 * area)))]), np.int64)
        self._cones = GrowthCones(chains, net.arc[net.c1[chains] - 1] if len(chains) else np.zeros(0), self._seed)
        self._cone_set = np.isin(np.arange(len(net.c0)), chains)
        # Nothing but the bare shaft exists beyond the point to which a tip may retract
        lo = np.full(len(net.c0), np.inf)
        lo[chains] = self._cones.lo - 6.0
        chain_of = np.searchsorted(net.c0, net.bo_node, side="right") - 1
        keep = net.arc[net.bo_node] < lo[chain_of]
        for f in ("bo_node", "bo_frac", "bo_amp", "bo_size", "bo_contact"):
            setattr(net, f, getattr(net, f)[keep])
        nb = len(net.bo_node)
        self._bo_ph = rng.uniform(0, 2 * np.pi, (2, nb))
        self._bo_pools = np.stack([rng.normal(0.0, 0.95, (3, nb)), rng.normal(0.0, 0.42, (3, nb)),
                                   rng.uniform(0.15, 1.0, (3, nb))], 1)
        self._bo_elong = rng.uniform(1.0, 1.75, nb)
        self._bo_chain = np.searchsorted(net.c0, net.bo_node, side="right") - 1
        self._sp_ph = rng.uniform(0, 2 * np.pi, (4, len(net.sp_node)))
        self._sp_w = rng.uniform(0.22, 0.75, (2, len(net.sp_node)))
        self._track_len = net.arc[net.c1 - 1].copy()
        self._track_len[chains] = self._cones.lo - 6.0

    def _load_vesicles(self, rng, area) -> None:
        net = self._net
        ok = np.flatnonzero(self._track_len > 34.0)
        w = np.minimum(self._track_len[ok], 260.0) * np.where(net.kind[ok] == AXON, 1.5, 1.0)
        m = int(round(170 * area))
        t = rng.choice(ok, m, p=w / w.sum())
        ax = net.kind[t] == AXON
        self._ves = dict(
            track=t.astype(np.int64), s=rng.uniform(0.06, 0.94, m) * self._track_len[t], v=np.zeros(m),
            way=np.where(np.arange(m) % 2 == 0, 1.0, -1.0),
            pause=np.where(rng.random(m) < 0.25, rng.uniform(0.3, 2.0, m), 0.0),
            speed=np.where(ax, rng.uniform(2.6, 7.5, m), rng.uniform(1.8, 4.6, m)),
            travel=np.zeros(m), n_pause=np.zeros(m, np.int64), n_turn=np.zeros(m, np.int64),
            size=0.40 * np.exp(rng.normal(0.0, 0.22, m)), amp=np.exp(rng.normal(0.0, 0.40, m)), axon=ax,
        )
        self._ves["v"] = np.where(self._ves["pause"] > 0, 0.0, self._ves["way"] * self._ves["speed"])
        self._bouton_near = np.zeros(len(net.x), np.bool_)
        for d in (-1, 0, 1):
            self._bouton_near[np.clip(net.bo_node + d, 0, len(net.x) - 1)] = True

    def _load_mitochondria(self, rng) -> None:
        """Mitochondria inside the thicker dendrites: rods that lie along the microtubules."""
        net = self._net
        # Chains start inside the cell body, which has organelles of its own
        body = np.append(1.05 * np.array([q["r"] for q in self._somata]), 0.0)[net.node_cell]
        node = np.flatnonzero((np.repeat(net.kind, net.c1 - net.c0) == DENDRITE) & (net.r > 0.85)
                              & (net.amp > 0.6) & (net.s > body))
        # The thicker the dendrite, the more of them lie side by side
        node = node[rng.random(len(node)) < np.clip(0.30 * net.r[node], 0.0, 0.85)]
        m = len(node)
        track = np.searchsorted(net.c0, node, side="right") - 1
        self._mito = dict(
            node=node, track=track.astype(np.int64), s=net.arc[node] + rng.uniform(-1.2, 1.2, m),
            side=rng.uniform(-0.62, 0.62, m), dz=0.4 * net.r[node] * rng.uniform(-1.0, 1.0, m),
            size=0.34 * np.exp(rng.normal(0.0, 0.18, m)), elong=rng.uniform(1.6, 5.0, m),
            amp=rng.uniform(0.45, 1.2, m), ph=rng.uniform(0, 2 * np.pi, (3, m)), w=rng.uniform(0.10, 0.34, (3, m)),
        )

    def _wire(self) -> None:
        """Distance-dependent synapses between the visible neurons."""
        rng = np.random.default_rng(self._seed + 9000)
        n, nall = self.n_neurons, self._n_all
        self._weight = np.zeros((nall, nall))
        reach = 300.0
        p = self._soma_rest[:n]
        d = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1]) + 1e9 * np.eye(n)
        for i in range(n):
            inh = self._somata[i]["inhibitory"]
            for j in np.flatnonzero(d[i] < reach):
                if rng.random() < 0.55 * max(0.25, 1.0 - (d[i, j] / reach) ** 2):
                    self._weight[i, j] = (-1.0 if inh else 1.3) * rng.uniform(0.75, 1.25)
            if not inh and n > 1 and not np.any(self._weight[i] > 0):
                self._weight[i, int(np.argmin(d[i]))] = 1.0
        dist = np.hypot(self._soma_rest[:, None, 0] - self._soma_rest[None, :, 0],
                        self._soma_rest[:, None, 1] - self._soma_rest[None, :, 1])
        self._delay = np.clip((2 + dist / 60.0).astype(np.int64), 2, 12)

    def _start_clocks(self) -> None:
        n, nn = self._n_all, len(self._x)
        net = self._net
        self._el_rng = np.random.default_rng(self._seed + 5000)
        self._ves_rng = np.random.default_rng(self._seed + 11007)
        self._mini_rng = np.random.default_rng(self._seed + 12011)
        r = self._el_rng
        z = lambda: np.zeros(n)
        self._v, self._w = r.uniform(0.0, 0.3, n), z()
        self._ge, self._gi, self._refr, self._depot = z(), z(), z(), np.ones(n)
        self._up_t, self._up_a, self._noise = z(), z(), z()
        self._pop = np.array([-1.0, 0.0, r.uniform(0.82, 0.95), 0.0])
        self._part, self._lag = np.ones(n), z()
        self._syn_e, self._syn_i = np.zeros((n, dyn.HISTORY)), np.zeros((n, dyn.HISTORY))
        self._spikes = np.zeros((n, dyn.HISTORY))
        self._ca, self._g = z(), z()
        self._lit, self._pulse = z(), z()                    # ChR2: light on the soma, rest of a flash (s)
        self._mask_is_view = False
        self._last_spike = np.full(n, -100.0)
        self._inh = np.array([float(s["inhibitory"]) for s in self._somata])
        self._head = 0
        self._ca_node, self._g_node = np.zeros(nn), np.zeros(nn)
        self._sp_ca, self._sp_g = np.zeros(len(net.sp_node)), np.zeros(len(net.sp_node))
        # Dendrites follow the soma with a short delay and lose amplitude with distance
        self._wait = np.minimum((net.s / 520.0 / dyn.H_FAST).astype(np.int64), dyn.HISTORY - 2)
        self._atten = np.exp(-net.s / 230.0)
        self._fire_log: list[tuple[float, int]] = []
        self._spike_log: list[tuple[float, int]] = []
        self._rate = 0.05
        self._active = True
        self._acc_fast = self._acc_slow = 0.0
        self._bio_time = 0.0
        self._clock = 0.0
        self._fixed = False
        self._slm_mask = None
        self._perfusion_prev = "Off"
        self._drug_name: str | None = None
        self._drug_effect = 0.0
        self._drug_washing = False
        self._drug_rate = 0.0

    # ── Configuration kept from earlier versions ─────────────────────────────

    def enable_calcium_activity(self, frequency: float = 0.05, **_ignored) -> None:
        """Set how often a neuron fires on its own (events per second); 0 silences the culture."""
        self._rate = max(0.0, float(frequency))
        self._active = True

    @property
    def _ca_levels(self) -> np.ndarray:
        """Somatic GCaMP signal of the visible neurons (0 at rest, about 1 in a strong burst)."""
        return 1.3 * self._g[: self.n_neurons]

    # ── Time ─────────────────────────────────────────────────────────────────

    def step(self, dt: float = 1.0) -> None:
        dt = float(dt)
        self._read_perfusion()
        self._accumulate_z_drift(dt)
        if dt <= 0.0:
            return
        self._time += dt
        if self._fixed:
            return
        self._state_version += 1
        self._acc_fast += dt
        n = int(self._acc_fast / dyn.H_FAST + 1e-6)
        self._acc_fast -= n * dyn.H_FAST
        # Slices short enough for the drug to wash in smoothly within a long step
        while n > 0:
            k = min(n, 5 - self._head % 5)
            self._advance_drug(k * dyn.H_FAST)
            self._advance_fast(k)
            np.maximum(self._pulse - k * dyn.H_FAST, 0.0, out=self._pulse)
            n -= k
        self._acc_slow += dt
        m = int(self._acc_slow / dyn.H_SLOW + 1e-6)
        self._acc_slow -= m * dyn.H_SLOW
        if m:
            self._advance_slow(m)

    def step_autonomous(self, dt: float = 1.0) -> None:
        self.step(dt)

    def fast_forward(self, lag: float) -> None:
        """Bounded catch-up when a well is revisited: the last seconds are simulated in full."""
        lag = float(lag)
        if lag <= 0.0:
            return
        shown = min(lag, 8.0)
        self.step(shown)
        self._time += lag - shown
        self._clock += lag - shown

    def _temp_rate_factor(self) -> float:
        return self._temp_q10_factor(q10=2.4)

    def _advance_fast(self, n: int) -> None:
        tf = self._temp_rate_factor()
        ttx, gaba, boost = self._drug_action()
        lt, li, ln = np.zeros(4096), np.zeros(4096, np.int64), np.zeros(4096, np.bool_)
        n_log = np.zeros(1, np.int64)
        head0 = self._head
        self._head = dyn.membrane(
            self._el_rng, n, head0, self._clock, self._v, self._w, self._ge, self._gi, self._refr, self._depot,
            self._up_t, self._up_a, self._noise, self._pop, self._part, self._lag, self._syn_e, self._syn_i,
            self._spikes, self._weight, self._delay, self._inh, self._ca, self._g, np.maximum(self._lit, self._pulse > 0.0), self._last_spike,
            self._rate, ttx, gaba, boost, tf, self._active, True, lt, li, ln, n_log)
        for q in range(int(n_log[0])):
            if li[q] < self.n_neurons:
                e = (round(float(lt[q]), 3), int(li[q]))
                self._spike_log.append(e)
                if ln[q]:
                    self._fire_log.append(e)
        del self._spike_log[:-4000]
        net = self._net
        area = (self.width / 512.0) ** 2
        dyn.dendritic_calcium(
            self._mini_rng, n, head0, self._spikes, net.c0, net.c1, self._dend, net.node_cell, self._wait,
            self._atten, self._ca_node, self._g_node, net.sp_node, self._sp_ca, self._sp_g, 2.4 * area * tf, tf)
        self._clock += n * dyn.H_FAST

    def _advance_slow(self, n: int) -> None:
        """Carpet, neurites, crawling cells, growth cones, debris, organelles, transport."""
        net, h, v = self._net, dyn.H_SLOW, self._ves
        tf = self._temp_rate_factor()
        for _ in range(n):
            self._bio_time += h * tf
            self._wave_amp.step(h * tf)
            self._microglia.step(h * tf, self._soma_xy, self._soma_r, self._debris)
            self._cones.step(h * tf)
            self._debris.step(h * tf, self._microglia)
            self._org_noise.step(h * tf)
            dyn.carry(net.x, net.y, *self._modes, self._wave_amp.value, self._bx, self._by)
            dyn.relax_neurites(self._dx, self._dy, self._bx, self._by, net.stiff, net.c0, net.c1, net.kind, net.parent,
                               self._sway, self._nx, self._ny, self._sway_ph, self._bio_time,
                               self._microglia.bodies(), 2, 0.5 * h)
        if n:
            dyn.transport(self._ves_rng, n, tf, self._track_len, v["track"], v["s"], v["v"], v["way"],
                          v["pause"], v["speed"], v["travel"], v["n_pause"], v["n_turn"], self._bouton_near, net.c0,
                          self._node_step)
        self._x, self._y = self._bx + self._dx, self._by + self._dy
        self._soma_xy = np.stack(self._carried(self._soma_rest[:, 0], self._soma_rest[:, 1]), 1)
        for i, d in enumerate(self.neurons):
            d["soma_x"], d["soma_y"] = float(self._soma_xy[i, 0]), float(self._soma_xy[i, 1])
            d["nuc_x"] = d["soma_x"] + float(self._somata[i]["nuc_off"][0])
            d["nuc_y"] = d["soma_y"] + float(self._somata[i]["nuc_off"][1])

    # ── Drugs and light ──────────────────────────────────────────────────────

    def apply_drug(self, drug_name: str, onset_rate: float | None = None) -> None:
        """Wash in 'ttx', 'bicuculline', 'gabazine', 'glutamate' or 'kcl'."""
        name = drug_name.lower()
        if name not in _DRUGS:
            raise ValueError(f"Unknown drug: {drug_name}. Available: {list(_DRUGS)}")
        self._drug_name, self._drug_washing = name, False
        self._drug_rate = float(onset_rate) if onset_rate is not None else _DRUGS[name]["onset"]

    def remove_drug(self, washout_rate: float | None = None) -> None:
        """Wash the drug out again."""
        if self._drug_name is None:
            return
        self._drug_washing = True
        self._drug_rate = float(washout_rate) if washout_rate is not None else _DRUGS[self._drug_name]["washout"]

    def _advance_drug(self, dt: float) -> None:
        if self._drug_name is None:
            return
        aim = 0.0 if self._drug_washing else 1.0
        self._drug_effect += (aim - self._drug_effect) * (1.0 - math.exp(-self._drug_rate * dt * (2.0 if self._drug_washing else 1.0)))
        if self._drug_washing and self._drug_effect < 0.01:
            self._drug_name, self._drug_effect, self._drug_washing = None, 0.0, False

    def _drug_action(self) -> tuple[float, float, float]:
        """Strength of Na+ block, GABA_A block and extra excitation."""
        if self._drug_name is None:
            return 0.0, 0.0, 0.0
        d, e = _DRUGS[self._drug_name], self._drug_effect
        return d["ttx"] * e, d["gaba"] * e, d["boost"] * e

    def _read_perfusion(self) -> None:
        perf = self.state_devices.get("Perfusion")
        if not isinstance(perf, dict):
            return
        label = str(perf.get("label") or perf.get("Label") or "Off").lower()
        before, self._perfusion_prev = self._perfusion_prev, label
        self._fixed = label == "fix"
        target = {"drug": "ttx", "drug_b": "bicuculline"}.get(label)
        if target is not None:
            if self._drug_name != target or self._drug_washing:
                self.apply_drug(target)
        elif label == "wash" or before in ("drug", "drug_b"):
            if self._drug_name is not None and not self._drug_washing:
                self.remove_drug()

    def snap_frame(self, mask=None, exposure=50.0, intensity=1.0, **kwargs) -> np.ndarray:
        # A mask handed over with a snap is in camera pixels, one from the SLM device in world pixels
        self._mask_is_view = True
        try:
            return super().snap_frame(mask=mask, exposure=exposure, intensity=intensity, **kwargs)
        finally:
            self._mask_is_view = False

    def _handle_mask(self, mask) -> None:
        """Blue light on ChR2: lit neurons are depolarised for as long as the light stays on.

        Only the light is set here; the cells respond to it when time goes on.  A flash that is
        switched off again before the next step still counts as a brief pulse.
        """
        if mask is None:
            return
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m.max(axis=-1)
        lit = np.zeros(self._n_all)
        self._slm_mask = None
        if m.any():
            whole = m.shape == (self.height, self.width) and not self._mask_is_view
            self._slm_mask = world = m > 0 if whole else self._map_slm_to_world(m > 0)
            for i, d in enumerate(self.neurons):
                x, y, r = int(round(d["soma_x"])), int(round(d["soma_y"])), max(3, int(0.75 * d["soma_r"]))
                lit[i] = float(world[max(0, y - r): y + r + 1, max(0, x - r): x + r + 1].any())
        self._pulse[(lit > 0.0) & (self._lit == 0.0)] = 0.15
        self._lit = lit

    def apply_slm_mask(self, mask: np.ndarray) -> None:
        """Project a stimulation mask directly (same effect as the SLM device)."""
        self._handle_mask(mask)

    # ── Geometry of the present moment ───────────────────────────────────────

    def _view(self) -> dict:
        vb = self._viewport_bounds()
        obj = int(self.current_objectiv)
        prof = self._active_modality_profile()
        S = float(vb.scale)
        psf = _PSF.get(obj, 0.4) * S * max(0.45, float(prof.get("psf_sigma_mult", 1.0)))
        return dict(S=S, x0=float(vb.x0), y0=float(vb.y0), W=int(vb.out_w), H=int(vb.out_h),
                    psf=max(0.45, 0.72 * psf), post=0.68 * psf, slope=_DEFOCUS.get(obj, 0.4) * S,
                    focus=float(self.focal_plane - self.tissue_z), obj=obj)

    @staticmethod
    def _blur(view, z):
        """Blur (px) of something at height ``z`` um."""
        d = np.minimum(np.abs(np.asarray(z) - view["focus"]) * view["slope"], 46.0)
        return np.sqrt(view["psf"] ** 2 + d * d)

    def _px(self, view, x, y):
        S = view["S"]
        return (np.asarray(x) - view["x0"]) * S, (np.asarray(y) - view["y0"]) * S

    def _carried(self, x, y):
        """Points stuck to the carpet, at their present place."""
        ux, uy = np.empty(len(x)), np.empty(len(x))
        dyn.substrate_shift(np.ascontiguousarray(x), np.ascontiguousarray(y), self._wave_amp.value, *self._wave_k, ux, uy)
        return x + ux, y + uy

    def _boil_weights(self, period: float) -> tuple[float, float]:
        """Two tiles rotated into each other: texture that churns without ever repeating a jump."""
        a = 2.0 * math.pi * self._bio_time / period
        return math.cos(a), math.sin(a)

    def _spines_now(self) -> dict:
        """Base and head of every spine; heads wobble, necks stretch, filopodia come and go."""
        net, t, p, w = self._net, self._bio_time, self._sp_ph, self._sp_w
        i, f = net.sp_node, net.sp_frac
        x = self._x[i] + f * (self._x[i + 1] - self._x[i])
        y = self._y[i] + f * (self._y[i + 1] - self._y[i])
        ex, ey = self._x[i + 1] - self._x[i], self._y[i + 1] - self._y[i]
        n = np.hypot(ex, ey) + 1e-9
        ex, ey = ex / n, ey / n
        live = np.array([0.08, 0.17, 0.08, 0.26])[net.sp_kind]
        length = net.sp_len * (1.0 + live * (0.6 * np.sin(w[0] * t + p[0]) + 0.4 * np.sin(1.7 * w[1] * t + p[1])))
        lean = net.sp_lean + live * 1.1 * np.sin(0.8 * w[1] * t + p[2])
        c, s = np.cos(lean), np.sin(lean)
        nx, ny = -ey * net.sp_side, ex * net.sp_side
        ux, uy = c * nx + s * ex, c * ny + s * ey
        r = net.r[i]
        out = net.sp_kind == 3
        length = np.where(out, np.maximum(0.0, length * np.sin(0.21 * w[0] * t + p[3])), length)
        head = net.sp_head * (1.0 + 0.08 * np.sin(0.9 * w[0] * t + p[3]))
        return dict(bx=x + 0.55 * r * nx, by=y + 0.55 * r * ny, hx=x + r * 0.8 * nx + length * ux,
                    hy=y + r * 0.8 * ny + length * uy, ux=ux, uy=uy, head=head, node=i)

    def _boutons_now(self):
        net = self._net
        i, f = net.bo_node, net.bo_frac
        ex, ey = self._x[i + 1] - self._x[i], self._y[i + 1] - self._y[i]
        n = np.hypot(ex, ey) + 1e-9
        t, p = self._bio_time, self._bo_ph
        slide = 0.25 * np.sin(0.23 * t + p[1]) / DS_AXON
        return self._x[i] + (f + slide) * ex, self._y[i] + (f + slide) * ey, ex / n, ey / n

    def _vesicles_now(self):
        net, v = self._net, self._ves
        m = len(v["s"])
        px, py, tx, ty = (np.zeros(m) for _ in range(4))
        dyn.along(net.c0, net.c1, net.arc, self._x, self._y, v["track"], v["s"], px, py, tx, ty)
        return px, py, tx, ty

    def _mitochondria_now(self):
        """Dendritic mitochondria shuffle back and forth along the shaft and jostle sideways."""
        net, q, t = self._net, self._mito, self._bio_time
        m = len(q["s"])
        px, py, tx, ty = (np.zeros(m) for _ in range(4))
        a = np.sin(q["w"] * t + q["ph"])
        s = np.clip(q["s"] + 1.3 * a[0] + 0.7 * a[1], 0.0, net.arc[net.c1[q["track"]] - 1])
        dyn.along(net.c0, net.c1, net.arc, self._x, self._y, q["track"], s, px, py, tx, ty)
        d = net.r[q["node"]] * (q["side"] + 0.10 * a[2])
        return px - d * ty, py + d * tx, tx, ty

    def _cone_shafts(self):
        """Growing axons, cut off at their tips; returns arrays for one ribbon call, and the tips."""
        net, g = self._net, self._cones
        xs, ys, r, e, c0, c1, tips = [], [], [], [], [], [], []
        n = 0
        for q, c in enumerate(g.chain):
            a = net.c0[c]
            k = int(g.tip[q] / DS_AXON)
            f = g.tip[q] / DS_AXON - k
            i = a + k
            x = np.append(self._x[a:i + 1], self._x[i] + f * (self._x[i + 1] - self._x[i]))
            y = np.append(self._y[a:i + 1], self._y[i] + f * (self._y[i + 1] - self._y[i]))
            d = g.tip[q] - np.append(np.arange(k + 1) * DS_AXON, g.tip[q])
            w = np.exp(-d / 13.0) * g.side.value[q]
            j = max(0, len(x) - 4)
            hx, hy = x[-1] - x[j], y[-1] - y[j]
            m = math.hypot(hx, hy) + 1e-9
            x, y = x - w * hy / m, y + w * hx / m
            tips.append((x[-1], y[-1], math.atan2(hy, hx) + 0.10 * g.side.value[q], c))
            xs.append(x), ys.append(y)
            r.append(0.27 + 0.30 * np.exp(-(((d - 5.0) / 5.0) ** 2)))
            e.append(np.full(len(x), self._chain_expr[c]))
            c0.append(n)
            n += len(x)
            c1.append(n)
        if not xs:
            return None, []
        x = np.concatenate(xs)
        return (x, np.concatenate(ys), np.concatenate(r), np.concatenate(e), np.array(c0, np.int64), np.array(c1, np.int64)), tips

    # ── Drawing helpers ──────────────────────────────────────────────────────

    def _ribbons(self, view, buf, x, y, r, value, z, c0, c1, e0=None, e1=None, arc=None, tex=0.0, merge=False, off=(0, 0), first=0):
        X, Y = self._px(view, x, y)
        n = len(X)
        if view["S"] < 1.5:                                  # the streaks are finer than a pixel
            tex = 0.0
        wa, wb = self._boil_weights(17.0)
        b = np.broadcast_to(np.asarray(self._blur(view, z), np.float64), (n,)).copy()
        rs.draw_ribbons(buf, X - off[0], Y - off[1], np.asarray(r, np.float64),
                        np.broadcast_to(np.asarray(value, np.float64), (n,)).copy(), b, c0, c1,
                        c0 if e0 is None else e0, c1 if e1 is None else e1, view["S"],
                        np.zeros(n) if arc is None else arc, self._tiles, wa, wb, tex, merge, first)

    def _spots(self, view, buf, x, y, r, amp, z, ex=1.0, ey=0.0, elong=1.0, off=(0, 0)):
        X, Y = self._px(view, x, y)
        X, Y = X - off[0], Y - off[1]
        h, w = buf.shape
        keep = (X > -60) & (X < w + 60) & (Y > -60) & (Y < h + 60)
        if not keep.any():
            return
        n = len(X)
        sel = lambda a: np.broadcast_to(np.asarray(a, np.float64), (n,))[keep]
        ru, rv, pk = rs.spot_shape(sel(r), view["S"], self._blur(view, sel(z)), sel(elong))
        rs.stamp_spots(buf, X[keep], Y[keep], ru, rv, sel(ex), sel(ey), pk * sel(amp))

    def _patch(self, view, x, y, radius):
        """Frame-clipped pixel rectangle around a body, or ``None``."""
        S = view["S"]
        X, Y = (x - view["x0"]) * S, (y - view["y0"]) * S
        m = radius * S + 3.0 * view["psf"] + 4
        x0, x1 = max(0, int(X - m)), min(view["W"], int(X + m) + 1)
        y0, y1 = max(0, int(Y - m)), min(view["H"], int(Y + m) + 1)
        return (x0, y0, x1, y1) if x1 - x0 > 1 and y1 - y0 > 1 else None

    def _body(self, view, box, x, y, table, height, power=0.5, lamella=0.0, rim=False):
        x0, y0, x1, y1 = box
        S = view["S"]
        out = np.zeros((y1 - y0, x1 - x0), np.float32)
        edge = np.zeros_like(out) if rim else np.zeros((0, 0), np.float32)
        rs.polar_body(out, edge, x0 + view["x0"] * S, y0 + view["y0"] * S, S, float(x), float(y),
                      np.asarray(table, np.float64), float(height), float(power), float(lamella))
        return (out, edge) if rim else out

    def _soma_layers(self, view, i, power=0.66, tex=0.16, level=None, deep=0.0):
        """Thickness of the cell body with its proximal dendrites; share of the nucleus in it (0..1).

        ``level`` (per node) weights the dendrites relative to the cell body, ``deep`` limits
        what the thick middle contributes.
        """
        s, net = self._somata[i], self._net
        x, y = self._soma_xy[i]
        box = self._patch(view, x, y, s["r"] + 34.0)
        if box is None:
            return None
        t, b = self._bio_time, s["breath"]
        a = rs.polar_angles()
        wob = 1.0 + 0.012 * np.sin(0.31 * t + b[0]) * np.cos(2 * a + b[1]) + 0.010 * np.sin(0.43 * t + b[2]) * np.cos(3 * a)
        dome = self._body(view, box, x, y, s["outline"] * wob, _FLAT * s["r"], power)
        dz = abs(view["focus"] - s["z"])
        soft = (max(0.0, dz - 2.4) + 0.18 * min(dz, 2.4)) * view["slope"]
        if soft > 0.4:
            dome = fast_blur(dome, min(soft, 40.0))
        nx, ny = x + s["nuc_off"][0], y + s["nuc_off"][1]
        nuc, rim = self._body(view, box, nx, ny, s["nuc_outline"], 1.05 * s["nuc_r"], 0.42, rim=True)
        if soft > 0.4:
            nuc, rim = fast_blur(nuc, min(soft, 40.0)), fast_blur(rim, min(soft, 40.0))
        if view["S"] > 3.0:                                  # cytoplasm wraps over the edge of the nucleus
            nuc = fast_blur(nuc, 0.38 * view["S"])
        nuc *= np.float32(1.0 / (1.05 * s["nuc_r"]))
        body = np.zeros_like(dome)
        c = self._near[i]
        if len(c):
            stop = np.minimum(self._far0[c] + 1, net.c1[c])
            a, b = int(net.c0[c].min()), int(stop.max()) + 1             # the primary dendrites of a cell lie together
            q = np.s_[a:b]
            amp = self._root_amp[q] if level is None else self._root_amp[q] * level[q]
            self._ribbons(view, body, self._x[q], self._y[q], net.r[q], amp, net.z[q], net.c0[c] - a, stop - a,
                          net.c0[c] - a, np.minimum(net.c1[c], b) - a, net.arc[q], tex, True, box[:2], a)
        if deep:
            dome = dome / (1.0 + dome / deep)
        rs.merge_bodies(body, dome)
        return box, body, nuc, rim, dome

    def _organelles(self, i):
        """Positions of the organelles of soma ``i`` between nucleus and membrane."""
        s = self._somata[i]
        x, y = self._soma_xy[i]
        q = self._org_noise.value[:, s["org_i"]:s["org_i"] + len(s["org_f"])]
        f = s["org_f"] + 0.05 * q[0]
        d = s["org_in"] + (0.93 * s["org_out"] - s["org_in"]) * s["org_u"] + 0.7 * q[1]
        return x + d * np.cos(f), y + d * np.sin(f)

    def _all_blebs(self, view, buf, gain_dense, gain_glow):
        x, y, r, z, dense, glow = self._debris.blebs()
        ok = r > 0.02
        x, y = self._carried(x, y)
        amp = gain_dense * dense + gain_glow * glow
        self._spots(view, buf, x[ok], y[ok], r[ok], amp[ok], z[ok])

    # ── Fluorescence ─────────────────────────────────────────────────────────

    def _render_green(self) -> np.ndarray:
        """GFP / GCaMP fill: thickness x dye, with calcium on top of the resting level."""
        view, net = self._view(), self._net
        buf = np.zeros((view["H"], view["W"]), np.float32)
        rest, gain = 18.0, 25.0           # an active cell must not clip: nucleus and dF/F stay readable
        n_all = self._n_all
        thin = 1.0 / (1.0 + 2.0 * net.r * self._flat / _DEEP)
        node = self._node_expr * net.amp * self._flat * thin
        g_axon = np.append(self._g, 0.0)[net.node_cell]
        is_dend = np.repeat(net.kind == DENDRITE, net.c1 - net.c0)
        node = node * self._axon_root
        bright = node * np.where(is_dend, self._map2 * (rest + gain * self._g_node), 0.42 * (rest + gain * g_axon))
        c = self._dend
        self._ribbons(view, buf, self._x, self._y, net.r, bright, net.z, self._far0[c], net.c1[c], net.c0[c], net.c1[c], net.arc, 0.12)
        c = self._axons[~self._cone_set[self._axons]]
        self._ribbons(view, buf, self._x, self._y, net.r, bright, net.z, net.c0[c], net.c1[c], arc=net.arc)
        shafts, tips = self._cone_shafts()
        if shafts is not None:
            x, y, r, e, c0, c1 = shafts
            self._ribbons(view, buf, x, y, r, 0.75 * rest * e, 0.0, c0, c1)
            self._draw_cones(view, buf, tips, 0.75 * rest * self._chain_expr)

        # Spines
        sp = self._spines_now()
        level = self._node_expr[sp["node"]] * (rest + gain * (self._g_node[sp["node"]] + 3.0 * self._sp_g))
        self._draw_spines(view, buf, sp, 0.90 * level)
        x, y, *_ = self._boutons_now()
        self._spots(view, buf, x, y, net.bo_size, 0.45 * rest * self._chain_expr[self._bo_chain], net.z[net.bo_node])

        wa, wb = self._boil_weights(11.0)
        for i in range(n_all):
            # Calcium in the first stretch of a dendrite may differ from that in the cell body
            lay = self._soma_layers(view, i, tex=0.12, level=thin * self._map2 * (rest + gain * self._g_node) / (rest + gain * self._g[i]), deep=_DEEP)
            if lay is None:
                continue
            box, body, nuc, _, _ = lay
            s = self._somata[i]
            tex = np.empty_like(body)
            du = 1.5 / view["S"]
            rs.boil(tex, (box[0] / view["S"] + view["x0"] - self._soma_xy[i, 0]) * 1.5 + s["tile"][0],
                    (box[1] / view["S"] + view["y0"] - self._soma_xy[i, 1]) * 1.5 + s["tile"][1], du, self._tiles, wa, wb)
            near_g = self._g[i]
            sig = body * (1.0 - 0.57 * nuc) * (1.0 + 0.10 * tex)
            buf[box[1]:box[3], box[0]:box[2]] += (self._expr[i] * (rest + gain * near_g)) * np.maximum(sig, 0.0)
        if view["S"] > 1.5:                                  # mitochondria keep the dye out
            q = self._mito
            x, y, ex, ey = self._mitochondria_now()
            i = q["node"]
            hole = 0.75 * q["amp"] * self._node_expr[i] * (rest + gain * self._g_node[i])
            self._spots(view, buf, x, y, q["size"], -hole, net.z[i] + q["dz"], ex, ey, q["elong"])
            np.maximum(buf, 0.0, out=buf)
        # Lipofuscin and dead material glow a little in the green
        self._all_blebs(view, buf, 0.0, 9.0)
        self._add_carpet_glow(view, buf, 5.0)
        buf = cv2.GaussianBlur(buf, (0, 0), max(0.35, view["post"]))
        buf = rs.widefield_haze(buf, 0.10, 0.24, view["S"])
        return self._shoulder(_GAIN.get(view["obj"], 1.0) * buf + 6.5)

    def _render_red(self) -> np.ndarray:
        """Synaptophysin: boutons, vesicle packets in transit, a trace of dye along axons."""
        view, net = self._view(), self._net
        buf = np.zeros((view["H"], view["W"]), np.float32)
        ch = self._syn_expr
        c = self._axons[~self._cone_set[self._axons]]
        per_node = np.repeat(ch, net.c1 - net.c0) * self._sorting
        self._ribbons(view, buf, self._x, self._y, net.r, 30.0 * per_node, net.z, net.c0[c], net.c1[c], arc=net.arc, tex=0.3)
        shafts, tips = self._cone_shafts()
        if shafts is not None:
            x, y, r, e, c0, c1 = shafts
            self._ribbons(view, buf, x, y, r, 22.0 * e, 0.0, c0, c1)
            self._draw_cones(view, buf, tips, np.full(len(net.c0), 7.0))
        x, y, ex, ey = self._boutons_now()
        t, p = self._bio_time, self._bo_ph
        a = 80.0 * net.bo_amp * (1.0 + 0.14 * np.sin(0.17 * t + p[0]))
        z = net.z[net.bo_node]
        if view["S"] < 3.0:
            self._spots(view, buf, x, y, net.bo_size, a, z, ex, ey, self._bo_elong)
        else:                                                # a bouton is a clump of vesicle pools
            for u, v, w in self._bo_pools:
                self._spots(view, buf, x + net.bo_size * (u * ex - v * ey), y + net.bo_size * (u * ey + v * ex),
                            0.66 * net.bo_size, a * w, z, ex, ey, self._bo_elong)
        v = self._ves
        x, y, ex, ey = self._vesicles_now()
        dim = np.where(v["axon"], 1.0, 0.45)
        stretch = 1.0 + 0.10 * np.abs(v["v"])
        self._spots(view, buf, x, y, v["size"], 92.0 * v["amp"] * dim, net.z[net.c0[v["track"]]] * 0.3, ex, ey, stretch)
        # Newly made synaptophysin sits in the Golgi, hence a faint glow beside the nucleus
        for i in range(self._n_all):
            s = self._somata[i]
            x, y = self._soma_xy[i]
            box = self._patch(view, x, y, s["r"] + 6.0)
            if box is None:
                continue
            body = self._body(view, box, x, y, s["outline"], s["r"], 0.6)
            g = s["golgi"]
            nuc = self._body(view, box, x + s["nuc_off"][0], y + s["nuc_off"][1], s["nuc_outline"], 1.4 * s["nuc_r"], 0.42)
            sig = 0.9 * np.maximum(body - nuc, 0.0)
            m = 11
            u = np.linspace(-0.9, 0.9, m)
            f = g + u
            rr = s["nuc_r"] * (1.12 + 0.12 * np.sin(5.0 * u + g))
            self._spots(view, sig, x + rr * np.cos(f), y + rr * np.sin(f), 0.9 + 0.35 * np.cos(9 * u + g), 5.0, s["z"] * 0.4,
                        -np.sin(f), np.cos(f), 1.5, box[:2])
            buf[box[1]:box[3], box[0]:box[2]] += self._expr[i] * fast_blur(sig, 0.5 * view["S"])
        self._all_blebs(view, buf, 0.0, 7.0)
        self._add_carpet_glow(view, buf, 3.4)
        buf = cv2.GaussianBlur(buf, (0, 0), max(0.35, view["post"]))
        buf = rs.widefield_haze(buf, 0.12, 0.26, view["S"])
        return self._shoulder(_GAIN.get(view["obj"], 1.0) * buf + 5.0)

    @staticmethod
    def _shoulder(img):
        """Camera response: linear, with a soft shoulder before saturation."""
        knee, room = 178.0, 74.0
        over = np.maximum(img - knee, 0.0)
        return (np.minimum(img, knee) + room * (1.0 - np.exp(-over / room))).astype(np.float32)

    def _draw_spines(self, view, buf, sp, level):
        X, Y = self._px(view, sp["hx"], sp["hy"])
        k = np.flatnonzero((X > -30) & (X < view["W"] + 30) & (Y > -30) & (Y < view["H"] + 30))
        if not k.size:
            return
        n = len(k)
        z = self._net.z[sp["node"][k]]
        if view["S"] > 1.5:
            x = np.stack([sp["bx"][k], sp["hx"][k]], 1).ravel()
            y = np.stack([sp["by"][k], sp["hy"][k]], 1).ravel()
            c0 = np.arange(n, dtype=np.int64) * 2
            self._ribbons(view, buf, x, y, np.full(2 * n, 0.24), np.repeat(1.25 * level[k], 2), np.repeat(z, 2), c0, c0 + 2)
        self._spots(view, buf, sp["hx"][k], sp["hy"][k], sp["head"][k], level[k], z,
                    np.cos(self._sp_ph[0, k]), np.sin(self._sp_ph[0, k]), 1.05 + 0.14 * self._sp_ph[1, k])

    def _draw_cones(self, view, buf, tips, level):
        g = self._cones
        for q, (x, y, a, c) in enumerate(tips):
            box = self._patch(view, x, y, 11.0)
            if box is None:
                continue
            # Thin veil at the periphery, thicker centre where the microtubules end
            table = g.outline(q, a)
            palm = self._body(view, box, x, y, table, 0.50, 0.9, 0.35) + self._body(view, box, x, y, 0.55 * table, 0.95, 1.6)
            buf[box[1]:box[3], box[0]:box[2]] += float(level[c]) * fast_blur(palm, max(0.6, 0.30 * view["S"]))
            fx, fy, on = g.filopodia(q, x, y, a)
            m = len(fx)
            c0 = np.arange(m, dtype=np.int64) * 4
            self._ribbons(view, buf, fx.ravel(), fy.ravel(), np.tile([0.24, 0.17, 0.14, 0.10], m),
                          np.repeat(on, 4) * float(level[c]) * 1.3, 0.0, c0, c0 + 4)

    def _carpet_view(self, view, field):
        """Resample a carpet map into the view, following the creep of the carpet."""
        S, H, W, res = view["S"], view["H"], view["W"], self._carpet.res
        g = 17
        gx = view["x0"] + np.linspace(0.0, W, g) / S
        gy = view["y0"] + np.linspace(0.0, H, g) / S
        X, Y = (a.ravel() for a in np.meshgrid(gx, gy))
        ux, uy = np.zeros_like(X), np.zeros_like(X)
        kx, ky, ph = self._wave_k
        dyn.substrate_shift(X, Y, self._wave_amp.value, kx, ky, ph, ux, uy)
        ux, uy = (cv2.resize(a.reshape(g, g).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) for a in (ux, uy))
        mx = ((view["x0"] + (np.arange(W, dtype=np.float32) + 0.5) / S + PAD) * res - 0.5)[None, :] - ux * np.float32(res)
        my = ((view["y0"] + (np.arange(H, dtype=np.float32) + 0.5) / S + PAD) * res - 0.5)[:, None] - uy * np.float32(res)
        return cv2.remap(field, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _add_carpet_glow(self, view, buf, gain):
        c = self._carpet
        k = c.autofluor
        S, res = view["S"], c.res
        x0, y0 = (view["x0"] + PAD) * res, (view["y0"] + PAD) * res
        w = view["W"] / S * res
        m = k[int(y0):int(y0 + w), int(x0):int(x0 + w)]
        buf += np.float32(gain) * cv2.resize(m, (view["W"], view["H"]), interpolation=cv2.INTER_LINEAR)

    # ── Transmitted light ────────────────────────────────────────────────────

    def _phase_layers(self) -> dict:
        """Optical path (rad), absorption, path of small dense inclusions, whole cells, uneven halo sources."""
        view, net, t = self._view(), self._net, self._bio_time
        W, H, S = view["W"], view["H"], view["S"]
        phi = self._carpet_view(view, self._carpet.relief)
        b = float(self._blur(view, _Z_CARPET))
        if b > 0.9:
            phi = fast_blur(phi, b)
        phi *= np.float32(_GLIA * _PHASE)
        pale = np.zeros((H, W), np.float32)                   # nuclei: less dense than the cytoplasm around them
        grain = np.zeros((H, W), np.float32)                  # clumps in the cytoplasm of cell bodies
        glow = np.zeros((H, W), np.float32)
        rest = np.zeros((H, W), np.float32)                   # debris, world px

        thick = np.zeros((H, W), np.float32)                  # cytoplasm, world px
        dense = np.zeros((H, W), np.float32)                  # organelles, world px (denser material)
        c = self._carpet
        mx, my = self._carried(*c.mitochondria(t))
        if len(c.m0):
            self._ribbons(view, dense, mx, my, c.mr, 1.5, _Z_CARPET * 0.5, c.m0, c.m1)
        gx, gy = self._carried(*c.granules(t))
        self._spots(view, dense, gx, gy, c.gr, 1.6, _Z_CARPET * 0.5)
        x, y, r, a = self._grit
        self._spots(view, dense, *self._carried(x, y), r, a, 0.0)

        k = self._dend
        self._ribbons(view, thick, self._x, self._y, net.r, net.amp * self._flat, net.z, self._far0[k], net.c1[k], net.c0[k], net.c1[k], net.arc, 0.26)
        k = self._axons[~self._cone_set[self._axons]]
        self._ribbons(view, thick, self._x, self._y, net.r, 1.55 * self._axon_root, net.z, net.c0[k], net.c1[k], arc=net.arc)
        shafts, tips = self._cone_shafts()
        if shafts is not None:
            x, y, r, _, c0, c1 = shafts
            self._ribbons(view, thick, x, y, r, 1.5, 0.0, c0, c1)
            self._draw_cones(view, thick, tips, np.full(len(net.c0), 1.25))
        x, y, ex, ey = self._boutons_now()
        self._spots(view, dense, x, y, 0.85 * net.bo_size, 0.55, net.z[net.bo_node], ex, ey, self._bo_elong)
        sp = self._spines_now()
        self._draw_spines(view, thick, sp, np.full(len(sp["head"]), 0.60))
        v = self._ves
        x, y, ex, ey = self._vesicles_now()
        self._spots(view, dense, x, y, v["size"], 1.1, 0.0, ex, ey, np.where(v["axon"], 1.2, 2.0))
        if S > 1.5:
            q = self._mito
            x, y, ex, ey = self._mitochondria_now()
            self._spots(view, dense, x, y, q["size"], 1.5 * q["amp"], net.z[q["node"]] + q["dz"], ex, ey, q["elong"])

        wa, wb = self._boil_weights(9.0)
        for i in range(self._n_all):
            lay = self._soma_layers(view, i, 0.5, 0.26)
            if lay is None:
                continue
            box, body, nuc, rim, dome = lay
            s = self._somata[i]
            sl = np.s_[box[1]:box[3], box[0]:box[2]]
            # Nissl bodies and vesicle clouds: coarse clumps with finer grain in them
            ux, uy = box[0] / S + view["x0"] - self._soma_xy[i, 0], box[1] / S + view["y0"] - self._soma_xy[i, 1]
            tex, fine = np.empty_like(body), np.empty_like(body)
            rs.boil(tex, ux * 1.1 + s["tile"][1], uy * 1.1 + s["tile"][0], 1.1 / S, self._tiles, wa, wb)
            rs.boil(fine, ux * 3.1 + s["tile"][0], uy * 3.1 + s["tile"][1], 3.1 / S, self._tiles, wb, wa)
            inside = np.minimum(1.0, 0.3 * dome)
            thick[sl] += body
            grain[sl] += (0.11 * tex + 0.09 * fine) * inside * (1.0 - 0.60 * nuc)
            pale[sl] += (0.080 * nuc + 0.022 * s["plump"] * inside * (dome / (_FLAT * s["r"])) ** 2) * inside
            side, k = s["lobe"]
            self._spots(view, glow, self._soma_xy[i:i + 1, 0] + 0.75 * s["r"] * math.cos(side),
                        self._soma_xy[i:i + 1, 1] + 0.75 * s["r"] * math.sin(side), np.array([0.62 * s["r"]]), 0.026 * k, s["z"])
            x, y = self._soma_xy[i]
            local = 0.34 * rim * np.minimum(1.0, body)
            nl = s["nucleoli"]
            self._spots(view, local, x + s["nuc_off"][0] + nl[:, 0] + 0.25 * np.sin(0.2 * t + nl[:, 1]),
                        y + s["nuc_off"][1] + nl[:, 1] + 0.25 * np.cos(0.17 * t + nl[:, 0]), nl[:, 2], 1.15, 0.7 * s["z"], off=box[:2])
            ox, oy = self._organelles(i)
            self._spots(view, local, ox, oy, s["org_r"], 1.15 * s["org_dense"] * s["org_w"], 0.8 * s["z"] + s["org_z"],
                        np.cos(s["org_a"]), np.sin(s["org_a"]), s["org_e"], off=box[:2])
            dense[sl] += local
        self._draw_microglia(view, thick, dense, grain, pale, wa, wb)
        self._all_blebs(view, rest, 1.6, 0.0)

        soft = max(0.35, view["post"])
        bulk = cv2.GaussianBlur(rs.cell_phase(thick, grain, pale, _BULK, _HALF), (0, 0), soft)
        phi += np.float32(_PHASE) * rest
        phi = cv2.GaussianBlur(phi, (0, 0), soft) + bulk
        dense = cv2.GaussianBlur(np.float32(1.6 * _PHASE) * dense, (0, 0), soft)
        return dict(phi=phi, absorb=np.float32(0.05) * phi, dense=dense, bulk=bulk, glow=glow)

    def _draw_microglia(self, view, thick, dense, grain, pale, wa, wb) -> None:
        g = self._microglia
        for i in range(g.n):
            x, y = float(g.x[i]), float(g.y[i])
            box = self._patch(view, x, y, 2.4 * g.r[i])
            if box is None:
                continue
            sl = np.s_[box[1]:box[3], box[0]:box[2]]
            out, core = g.outline(i)
            S = view["S"]
            sheet, edge = self._body(view, box, x, y, out, 1.1, 0.8, 0.35, rim=True)
            h = g.heading[i]
            bx, by = x - 0.18 * g.r[i] * math.cos(h), y - 0.18 * g.r[i] * math.sin(h)
            dome = self._body(view, box, bx, by, core, 1.0, 0.5)
            # Folds rise and fall along the ruffling margin; the body is packed with vesicles
            tex, fine = np.empty_like(sheet), np.empty_like(sheet)
            ux, uy = box[0] / S + view["x0"] - x + 40.0 * i, box[1] / S + view["y0"] - y
            rs.boil(tex, ux * 0.9, uy * 0.9 + 31.0, 0.9 / S, self._tiles, wb, wa)
            rs.boil(fine, ux * 2.6 + 90.0, uy * 2.6, 2.6 / S, self._tiles, wa, wb)
            sheet *= np.maximum(0.3, 1.0 + 0.55 * tex)
            thick[sl] += fast_blur(sheet + g.r[i] * 0.52 * dome * dome, max(0.6, 0.22 * S))
            dense[sl] += 0.55 * np.maximum(0.0, 0.25 + tex) * edge
            grain[sl] += (0.20 * tex + 0.17 * fine) * np.minimum(1.0, 1.6 * dome)
            nx, ny = x + 0.10 * g.r[i] * math.cos(h + 0.8), y + 0.10 * g.r[i] * math.sin(h + 0.8)
            pale[sl] += fast_blur(self._body(view, box, nx, ny, 0.52 * core, 0.055, 0.35), 0.4 * S)
            gx, gy, gr = g.granules(i)
            self._spots(view, dense, gx, gy, gr, g.gran_w[i], np.linspace(-1.0, 1.8, len(gx)))

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Fields for the shared condenser optics of a ``MicroscopeRig``."""
        q = self._phase_layers()
        dense = q["dense"]
        return OpticalPathField(opd=1.1 * q["phi"] + 0.9 * dense, absorb=q["absorb"] + 0.5 * np.maximum(dense, 0.0),
                                scatter=0.9 * np.maximum(dense, 0.0), scale=float(self._viewport_bounds().scale))

    def _render_phase(self) -> np.ndarray:
        q = self._phase_layers()
        halo = _HALO_PX.get(int(self.current_objectiv), 10.0)
        img = rs.phase_contrast(q["phi"], q["absorb"], q["dense"], q["bulk"], q["glow"], halo, self._phi_glia)
        h, w = img.shape
        # Film-like shoulder for the bright halos, uneven Koehler illumination, dust on the optics
        img = np.where(img > 1.0, 1.0 + 0.62 * np.tanh((img - 1.0) / 0.62), img).astype(np.float32)
        img *= np.float32(self._transmitted_bg_level - 18.0) * vignette_map((h, w), 0.075, (0.10, -0.07))
        return img * self._dust(h, w)

    def _dust(self, h: int, w: int) -> np.ndarray:
        """Specks on camera window and relay lens: fixed on the sensor, whatever the stage does."""
        cached = getattr(self, "_dust_map", None)
        if cached is not None and cached.shape == (h, w):
            return cached
        rng = np.random.default_rng(90210)
        m = np.zeros((h, w), np.float32)
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        for _ in range(9):
            x, y, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(4.0, 13.0)
            d = np.hypot(xx - x, (yy - y) * rng.uniform(0.85, 1.15)) / r
            m -= rng.uniform(0.012, 0.030) * (np.exp(-0.5 * ((d - 0.8) / 0.22) ** 2) + 0.5 * np.exp(-0.5 * (d / 0.7) ** 2))
        m += 0.012 * cv2.resize(rng.standard_normal((5, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        self._dust_map = 1.0 + m
        return self._dust_map

    # ── SimBase hooks ────────────────────────────────────────────────────────

    def _spectral_state_key(self) -> tuple:
        return super()._spectral_state_key() + (int(self._state_version),)

    def _effective_modular_defocus_um(self) -> float:
        # Heights are part of the drawing; the condenser optics only add their contrast change
        return 0.35 * float(self.focal_plane - self.tissue_z)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        if mode_id == 1:
            return self._render_green()
        if mode_id == 2:
            return self._render_red()
        return super()._render_raw_fluo_channel(mode_id)

    def _render_for_mode(self, mode: int):
        if mode in self._extra_channels:
            ch = self._extra_channels[mode]
            if ch.get("image") is not None:
                return ch["image"]
            if ch.get("render_fn"):
                return ch["render_fn"]()
        if mode in (1, 2):
            img = self._render_green() if mode == 1 else self._render_red()
            return img * vignette_map(img.shape, 0.085, (-0.12, 0.08))
        return self._render_phase()

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        return full if full.shape[:2] == (self.viewport_height, self.viewport_width) else super()._crop_fov(full)

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        return img                                           # every object is drawn at its own focus

    def _apply_pipeline(self, viewport: np.ndarray, exposure: float) -> np.ndarray:
        out = super()._apply_pipeline(np.clip(viewport, 0.0, 255.0), exposure)
        if not np.any(out):
            return out.astype(np.uint8)
        read, shot = {0: (0.9, 0.10), 1: (1.05, 0.23), 2: (1.0, 0.23)}.get(self.mode, (1.0, 0.2))
        f = out.astype(np.float32)
        shot = shot / math.sqrt(max(float(exposure) / 50.0, 0.1))
        noise = self._cam_rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (np.float32(read) + np.float32(shot) * np.sqrt(np.maximum(f, 0.0)))
        return np.clip(f + 0.5, 0.0, 255.0).astype(np.uint8)

    def _apply_exposure(self, viewport, exposure, intensity):
        scale = max(0.0, float(exposure) / 50.0 * float(intensity))
        if abs(scale - 1.0) < 1e-6:
            return viewport
        return np.clip(viewport.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)

    def _auto_step_tick(self) -> None:
        if self.auto_step and self._snap_count % max(1, self.snaps_per_step) == 0:
            self.step()

    def add_channel(self, mode_id, name, led, filt, render_fn):
        """Register an extra fluorescence channel."""
        self._extra_channels[mode_id] = {"name": name, "led": led, "filter": filt, "render_fn": render_fn, "image": None}

    # ── Ground truth ─────────────────────────────────────────────────────────

    def get_label_image(self, kind: str = "soma") -> np.ndarray:
        """Instance labels of the present view (0 background, i + 1 = neuron i).

        ``kind``: 'soma' (cell bodies), 'nucleus' or 'neuron' (body and dendrites).
        """
        if kind not in ("soma", "nucleus", "neuron"):
            raise ValueError("kind must be 'soma', 'nucleus' or 'neuron'")
        view = self._view()
        lab = np.zeros((view["H"], view["W"]), np.int32)
        best = np.full(lab.shape, 0.35, np.float32)
        net = self._net
        for i in range(self.n_neurons):
            s = self._somata[i]
            x, y = self._soma_xy[i]
            t = np.zeros(lab.shape, np.float32)
            if kind == "neuron":
                c = self._dend[net.cell[self._dend] == i]
                self._ribbons(view, t, self._x, self._y, net.r, net.amp, 0.0, net.c0[c], net.c1[c], merge=True)
            box = self._patch(view, x, y, 2.0 * s["r"])
            if box is not None:
                sl = np.s_[box[1]:box[3], box[0]:box[2]]
                if kind == "nucleus":
                    t[sl] = self._body(view, box, x + s["nuc_off"][0], y + s["nuc_off"][1], s["nuc_outline"], 5.0)
                else:
                    t[sl] = np.maximum(t[sl], self._body(view, box, x, y, s["outline"], _FLAT * s["r"], 0.66))
            win = t > best
            lab[win], best[win] = i + 1, t[win]
        return lab

    def get_vesicle_positions(self) -> list[dict]:
        """Position and motor state of every travelling vesicle packet."""
        v = self._ves
        x, y, _, _ = self._vesicles_now()
        out = []
        for k in range(len(x)):
            state = "paused" if v["pause"][k] > 0.0 else ("anterograde" if v["way"][k] > 0 else "retrograde")
            out.append({
                "id": k, "x": round(float(x[k]), 2), "y": round(float(y[k]), 2),
                "s": round(float(v["s"][k]), 2), "ds": round(float(v["travel"][k]), 2),
                "track": int(v["track"][k]), "track_length": round(float(self._track_len[v["track"][k]]), 2),
                "dir": float(v["way"][k]), "state": state, "is_axon": bool(v["axon"][k]),
                "n_pauses": int(v["n_pause"][k]), "n_reversals": int(v["n_turn"][k]),
            })
        return out

    def get_bouton_positions(self) -> np.ndarray:
        """Presynaptic boutons as rows ``x, y, brightness, contact`` (contact: touches a dendrite or soma)."""
        x, y, _, _ = self._boutons_now()
        return np.stack([x, y, self._net.bo_amp, self._net.bo_contact.astype(float)], 1)

    def get_connectivity_ground_truth(self) -> dict:
        """Synaptic graph and transmitter identity of the visible neurons."""
        n = self.n_neurons
        adj = {}
        for i in range(n):
            posts = [(int(j), round(float(self._weight[i, j]), 2)) for j in np.flatnonzero(self._weight[i, :n])]
            if posts:
                adj[i] = posts
        return {
            "enabled": True, "n_neurons": n, "n_synapses": sum(len(v) for v in adj.values()),
            "inhibitory_neurons": [i for i, d in enumerate(self.neurons) if d["inhibitory"]], "adjacency": adj,
        }

    def get_ground_truth(self) -> dict:
        net, v, n = self._net, self._ves, self.n_neurons
        cells = [{
            "type": d["type"], "inhibitory": d["inhibitory"],
            "soma_x": round(d["soma_x"], 1), "soma_y": round(d["soma_y"], 1), "soma_r": round(d["soma_r"], 1),
            "total_neurite_length": round(d["dendrite_length"] + d["axon_length"], 1),
            "dendrite_length": round(d["dendrite_length"], 1),
            "n_branch_points": d["n_branches"], "n_segments": d["n_chains"],
        } for d in self.neurons]
        paused = v["pause"] > 0.0
        kinds = [d["type"] for d in self.neurons]
        gt = {
            "n_neurons": n, "neurons": cells,
            "total_neurite_length": round(sum(c["total_neurite_length"] for c in cells), 1),
            "total_branch_points": sum(c["n_branch_points"] for c in cells),
            "total_puncta": int(len(net.bo_node)), "total_spines": int(len(net.sp_node)),
            "total_varicosities": int((~net.bo_contact).sum()),
            "type_counts": {k: kinds.count(k) for k in ("pyramidal", "stellate", "bipolar")},
            "vesicle_transport": {
                "n_vesicles": int(len(paused)), "n_paused": int(paused.sum()),
                "n_anterograde": int((~paused & (v["way"] > 0)).sum()), "n_retrograde": int((~paused & (v["way"] < 0)).sum()),
                "total_pauses": int(v["n_pause"].sum()), "total_reversals": int(v["n_turn"].sum()),
                "vesicle_time": round(self._bio_time, 2),
            },
            "calcium": {
                "time": round(self._clock, 3), "levels": [round(float(q), 3) for q in self._ca_levels],
                "v_mem": [round(-65.0 + 15.0 * float(q), 2) for q in self._v[:n]],
                "n_active": int((self._ca_levels > 0.15).sum()),
                "total_fires": len(self._fire_log), "fire_log": self._fire_log[-50:],      # onsets of calcium events
                "spike_log": self._spike_log[-400:],                                        # single action potentials
            },
            "microglia": [(round(float(a), 1), round(float(b), 1)) for a, b in zip(self._microglia.x, self._microglia.y)],
            "growth_cones": [(round(float(a), 1), round(float(b), 1)) for a, b, *_ in self._cone_shafts()[1]],
        }
        if self._drug_name is not None:
            gt["drug"] = {"name": self._drug_name, "effect": round(float(self._drug_effect), 3), "washing_out": self._drug_washing}
        return gt
