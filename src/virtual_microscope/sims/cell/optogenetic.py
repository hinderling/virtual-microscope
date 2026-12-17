"""Optogenetic migrating fibroblast module (PA-Rac1 spatially local protrusion).

Models adherent NIH 3T3-like migrating fibroblasts with an explicit **2D
focal-adhesion organic catenary-arc boundary representation**:
  - 3x natural biological size diversity & non-repetitive adherent phenotypes:
      * Broad crescent-fan polarized migrators (wide 12-20 micro-scalloped
        translucent lamellipodium sweeping into curved concave flanks & tail).
      * Irregular 3-to-5-lobed polygonal spread fibroblasts (asymmetric arms,
        delicate forked tips, ruffled leading edges, sweeping concave bays).
      * Asymmetric tripolar / Y-spread fibroblasts.
      * Graceful C/S-curved slender spindles with needle-tapered or delicately
        forked ends (NEVER squared-off blunt blocks or rigid straight diamonds).
  - High-resolution per-edge Bezier contours (`_SEG_N = 20`) with rich irregular
    micro-scalloping on lamellipodia, subtle organic tension wobble on concave
    margins, and delicate branching filopodia & long wispy retraction threads.
  - True spatially local PA-Rac1 activation: ``stimulate(mask, camera_offset)``
    samples the SLM mask directly at the cell's real 2D boundary vertices,
    locally activating ``local_rac1`` ONLY where illuminated and sprouting a
    translucent ruffled lamellipodium into the light beam while steering smooth
    crawling migration.
  - Co-registered ultrastructure:
      * Phase-contrast: continuous OPD dome, asymmetric juxtanuclear organelle
        cloud anchor, 42-60 fine dark vermicular mitochondrial/ER filaments,
        10-18 tiny pinpoint (1-1.5 px) bright refractile vesicles (zero giant
        polka-dot confetti!), and 1-3 strongly diversified irregular-sized
        tilted nucleoli (30% single, 40% unequal off-axis pair, 30% triple).
      * Epifluorescence: 52-74 long continuous anchor-to-anchor silky ventral
        stress fibers, 2-4 crisp faint apical actin-cap filaments over the
        nucleus, 3-zone leading lamellipodium (bright scalloped Arp2/3 rim +
        darker lamella with radial micro-ribs & 2-3 curved transverse dorsal
        arcs + elongated focal-adhesion streaks), spiky filopodial tufts, and
        16-24 crisp pinpoint DAPI heterochromatin chromocenters.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from virtual_microscope.sims.cell.cell import CellBase

# Periodic world-angle PA-Rac1 activation grid (72 sectors = 5 deg resolution)
N_ANG = 72
_THETA = np.linspace(0.0, 2.0 * math.pi, N_ANG, endpoint=False, dtype=np.float64)
_COS_TH = np.cos(_THETA)
_SIN_TH = np.sin(_THETA)

# Fast periodic neighbor index tables
_IDX = np.arange(N_ANG, dtype=np.intp)
_PREV1 = (_IDX - 1) % N_ANG
_NEXT1 = (_IDX + 1) % N_ANG
_PREV2 = (_IDX - 2) % N_ANG
_NEXT2 = (_IDX + 2) % N_ANG

# Smooth ovoid nucleus angular grid
_N_NUC = 32
_ANG_NUC = np.linspace(0.0, 2.0 * math.pi, _N_NUC, endpoint=False, dtype=np.float64)
_COS_NUC = np.cos(_ANG_NUC)
_SIN_NUC = np.sin(_ANG_NUC)

# High-resolution vectorized cubic Bezier basis (20 samples/edge for fine micro-scallops!)
_SEG_N = 20
_T_SEG = np.linspace(0.0, 1.0, _SEG_N, endpoint=False, dtype=np.float64)
_OM_SEG = 1.0 - _T_SEG
_CB0 = (_OM_SEG ** 3)[None, :, None]
_CB1 = (3.0 * _OM_SEG * _OM_SEG * _T_SEG)[None, :, None]
_CB2 = (3.0 * _OM_SEG * _T_SEG * _T_SEG)[None, :, None]
_CB3 = (_T_SEG ** 3)[None, :, None]
_WIN_SEG = np.sin(math.pi * _T_SEG) ** 0.65
_WIN_CONC = np.sin(math.pi * _T_SEG) ** 0.52

# Precomputed quadratic Bezier basis for long continuous stress fibers (11 samples)
_T_SF = np.linspace(0.0, 1.0, 11, dtype=np.float64)
_OM_SF = 1.0 - _T_SF
_SF_B0 = (_OM_SF * _OM_SF)[None, :, None]
_SF_B1 = (2.0 * _OM_SF * _T_SF)[None, :, None]
_SF_B2 = (_T_SF * _T_SF)[None, :, None]

# Precomputed quadratic Bezier basis for vermicular mitochondrial strands (5 samples)
_T_MITO = np.linspace(0.0, 1.0, 5, dtype=np.float64)
_OM_MITO = 1.0 - _T_MITO
_MITO_B0 = (_OM_MITO * _OM_MITO)[None, :, None]
_MITO_B1 = (2.0 * _OM_MITO * _T_MITO)[None, :, None]
_MITO_B2 = (_T_MITO * _T_MITO)[None, :, None]


# Precomputed quadratic Bezier basis for smooth 7-point fading filopodia & retraction splines
_T_FILO = np.linspace(0.0, 1.0, 7, dtype=np.float64)
_OM_FILO = 1.0 - _T_FILO
_F_B0 = (_OM_FILO * _OM_FILO)[:, None]
_F_B1 = (2.0 * _OM_FILO * _T_FILO)[:, None]
_F_B2 = (_T_FILO * _T_FILO)[:, None]


def _smooth_spline(p0: Tuple[float, float], pm: Tuple[float, float], p1: Tuple[float, float]) -> np.ndarray:
    """Return a smooth 7-point quadratic Bezier curve from p0 through pm to p1."""
    a0 = np.array(p0, dtype=np.float64)[None, :]
    am = np.array(pm, dtype=np.float64)[None, :]
    a1 = np.array(p1, dtype=np.float64)[None, :]
    return _F_B0 * a0 + _F_B1 * am + _F_B2 * a1


def _wrap_angle(a: float) -> float:
    """Wrap scalar angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _smooth_periodic_2(arr: np.ndarray) -> np.ndarray:
    """Two passes of [0.25, 0.5, 0.25] periodic binomial filter in one expression."""
    return (
        0.375 * arr
        + 0.25 * (arr[_PREV1] + arr[_NEXT1])
        + 0.0625 * (arr[_PREV2] + arr[_NEXT2])
    )


def _sample_periodic_linear(arr: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Linearly interpolate a periodic ``N_ANG``-element array at arbitrary ``angles``."""
    u = ((angles % (2.0 * math.pi)) / (2.0 * math.pi)) * N_ANG
    i0 = np.floor(u).astype(np.intp) % N_ANG
    i1 = (i0 + 1) % N_ANG
    f = u - np.floor(u)
    return arr[i0] * (1.0 - f) + arr[i1] * f


def _angle_to_idx(ang: float) -> int:
    return int(round(((ang % (2.0 * math.pi)) / (2.0 * math.pi)) * N_ANG)) % N_ANG


def _extract_active_arcs_var(
    pts: np.ndarray,
    weights: np.ndarray,
    threshold: float,
    min_len: int = 3,
) -> List[Tuple[np.ndarray, float]]:
    """Extract contiguous periodic polyline segments where ``weights >= threshold``."""
    active = weights >= threshold
    n = len(active)
    if n == 0 or not active.any():
        return []
    if active.all():
        closed = np.vstack([pts, pts[0:1]])
        return [(closed, float(np.mean(weights)))]

    false_idx = int(np.flatnonzero(~active)[0])
    if false_idx != 0:
        order = (np.arange(n, dtype=np.intp) + false_idx) % n
        shifted_act = active[order]
        shifted_pts = pts[order]
        shifted_w = weights[order]
    else:
        shifted_act = active
        shifted_pts = pts
        shifted_w = weights

    arcs: List[Tuple[np.ndarray, float]] = []
    i = 0
    while i < n:
        if not shifted_act[i]:
            i += 1
            continue
        j = i
        while j < n and shifted_act[j]:
            j += 1
        if j - i >= min_len:
            i0 = max(0, i - 1)
            j0 = min(n, j + 1)
            seg_pts = shifted_pts[i0:j0]
            seg_w = float(np.mean(shifted_w[i:j]))
            arcs.append((seg_pts, seg_w))
        i = j
    return arcs


def _sample_contour_normals(pts: np.ndarray) -> np.ndarray:
    """Compute smooth unit outward normals for a CCW closed 2D polygon ``pts (N, 2)``."""
    prev_p = np.roll(pts, 1, axis=0)
    next_p = np.roll(pts, -1, axis=0)
    tang = next_p - prev_p
    nx = tang[:, 1]
    ny = -tang[:, 0]
    ln = np.hypot(nx, ny)
    ln = np.where(ln > 1e-8, ln, 1.0)
    nrm = np.column_stack([nx / ln, ny / ln])
    area2 = float(np.sum(pts[:, 0] * next_p[:, 1] - next_p[:, 0] * pts[:, 1]))
    if area2 < 0.0:
        nrm = -nrm
    return nrm


class OptogeneticCell(CellBase):
    """Adherent migrating NIH 3T3 fibroblast with organic 2D catenary geometry & local PA-Rac1."""

    def __init__(
        self,
        *args,
        protrusion_gain: float = 0.05,
        impulse: float = 24.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.protrusion_gain = protrusion_gain
        self.impulse = impulse
        self.is_stimulated = False

        rng = self._rng
        # 3x natural biological area diversity calibrated for realistic 10x (~45-88px) & 20x (~90-165px, ~10-13 cells/FOV)!
        self.base_r = float(self.base_r * rng.uniform(0.76, 1.18))
        self.area0 = math.pi * self.base_r * self.base_r

        # Four authentic, diverse adherent NIH 3T3 phenotypes (ZERO compact 4-point shurikens!):
        #   36% diverse skewed/asymmetric crescent-fan & oblique sheet migrators
        #   32% elongated asymmetric polygonal/tripolar fibroblasts (aspect ratio 1.7-3.0:1)
        #   32% graceful C/S-curved slender spindles with forked/feathered tips
        u_morph = rng.random()
        if u_morph < 0.36:
            self.morphotype: str = "fan"
            self.spindle_factor: float = float(rng.uniform(0.0, 0.12))
        elif u_morph < 0.54:
            self.morphotype = "polygonal"
            self.spindle_factor = float(rng.uniform(0.12, 0.32))
        elif u_morph < 0.68:
            self.morphotype = "tripolar"
            self.spindle_factor = float(rng.uniform(0.14, 0.34))
        else:
            self.morphotype = "spindle"
            self.spindle_factor = float(rng.uniform(0.80, 1.0))

        # Calibrated spread amplitude so 20x shows ~10-13 crisp complete cells with open glass background
        self._spread_scale: float = float(rng.uniform(0.58, 0.94))

        # Initial front-rear polarity
        self.polarity_angle: float = float(rng.uniform(0.0, 2.0 * math.pi))
        self.polarity_mag: float = float(rng.uniform(0.55, 0.85))

        # Per-cell intrinsic motility & individuality
        self._base_crawl_speed: float = float(rng.uniform(1.5, 2.8))
        self._stim_crawl_speed: float = float(rng.uniform(12.5, 17.5))
        self._turn_responsiveness: float = float(rng.uniform(1.55, 2.45))
        self._heading_bias: float = float(rng.uniform(-0.18, 0.18))
        self._shoulder_asym: float = float(rng.uniform(-0.10, 0.10))

        # Proportionate ovoid nucleus matching ref_fluo_10x & ref_actin_dapi_20x
        s = self.spindle_factor
        self.nuc_semi_major_frac: float = float(rng.uniform(0.39, 0.49) * (1.0 + 0.14 * s))
        self.nuc_semi_minor_frac: float = float(rng.uniform(0.28, 0.36) * (1.0 - 0.32 * s))
        self.nuc_center_local = np.array(
            [
                float(rng.uniform(-0.16, 0.05)),
                float(rng.uniform(-0.07, 0.07)),
            ],
            dtype=np.float64,
        )
        self.nuc_tilt: float = float(rng.uniform(-0.26, 0.26) * (1.0 - 0.65 * s))
        # Subtle 3-5% organic nuclear contour irregularity (never rigid geometric ellipses!)
        na2 = float(rng.uniform(0.020, 0.052))
        np2 = float(rng.uniform(0.0, 2.0 * math.pi))
        na3 = float(rng.uniform(0.015, 0.038))
        np3 = float(rng.uniform(0.0, 2.0 * math.pi))
        self._nuc_mod: np.ndarray = (
            1.0 + na2 * np.cos(2.0 * _ANG_NUC + np2) + na3 * np.cos(3.0 * _ANG_NUC + np3)
        ).astype(np.float64)

        # Strongly diversified nucleoli (ZERO identical twin bowling-ball dots!):
        #   30% single irregular nucleolus
        #   40% two clearly unequal, off-axis, different-darkness nucleoli
        #   30% three irregular nucleoli (from tiny faint speck to prominent irregular oval)
        u_ncl = rng.random()
        # (u, v, rad_frac, aspect, angle_deg, darkness_weight)
        self.nucleoli_local: List[Tuple[float, float, float, float, float, float]] = []
        if u_ncl < 0.30:
            self.nucleoli_local.append(
                (
                    float(rng.uniform(-0.26, 0.26)),
                    float(rng.uniform(-0.22, 0.22)),
                    float(rng.uniform(0.19, 0.31)),
                    float(rng.uniform(0.72, 1.34)),
                    float(rng.uniform(0.0, 180.0)),
                    float(rng.uniform(0.84, 1.08)),
                )
            )
        elif u_ncl < 0.70:
            # Distinctly unequal sizes & off-axis placement!
            ang_pair = float(rng.uniform(0.0, 2.0 * math.pi))
            r_big = float(rng.uniform(0.20, 0.29))
            r_sml = float(rng.uniform(0.09, 0.17))
            d1 = float(rng.uniform(0.12, 0.42))
            d2 = float(rng.uniform(0.18, 0.46))
            ang2 = ang_pair + math.pi + float(rng.uniform(-0.85, 0.85))
            self.nucleoli_local.append(
                (
                    math.cos(ang_pair) * d1,
                    math.sin(ang_pair) * d1,
                    r_big,
                    float(rng.uniform(0.74, 1.32)),
                    float(rng.uniform(0.0, 180.0)),
                    float(rng.uniform(0.90, 1.10)),
                )
            )
            self.nucleoli_local.append(
                (
                    math.cos(ang2) * d2,
                    math.sin(ang2) * d2,
                    r_sml,
                    float(rng.uniform(0.74, 1.30)),
                    float(rng.uniform(0.0, 180.0)),
                    float(rng.uniform(0.58, 0.88)),
                )
            )
        else:
            # 3 irregular varied-size, varied-darkness nucleoli
            a0 = float(rng.uniform(0.0, 2.0 * math.pi))
            for k_n, (r_lo, r_hi, dk_lo, dk_hi) in enumerate(
                [(0.17, 0.25, 0.88, 1.08), (0.11, 0.18, 0.68, 0.94), (0.08, 0.14, 0.50, 0.78)]
            ):
                ak = a0 + k_n * (2.0 * math.pi / 3.0) + float(rng.uniform(-0.48, 0.48))
                dk = float(rng.uniform(0.16, 0.48))
                self.nucleoli_local.append(
                    (
                        math.cos(ak) * dk,
                        math.sin(ak) * dk,
                        float(rng.uniform(r_lo, r_hi)),
                        float(rng.uniform(0.76, 1.28)),
                        float(rng.uniform(0.0, 180.0)),
                        float(rng.uniform(dk_lo, dk_hi)),
                    )
                )

        # 16-24 crisp pinpoint heterochromatin chromocenters inside nucleus (native sub-pixel/1px!)
        n_cc = int(rng.randint(16, 25))
        cc_list: List[Tuple[float, float, float, float]] = []
        for _ in range(n_cc):
            ang_c = float(rng.uniform(0.0, 2.0 * math.pi))
            rad_c = float(rng.uniform(0.14, 0.88)) ** 0.70
            cu = math.cos(ang_c) * rad_c
            cv = math.sin(ang_c) * rad_c
            too_close = False
            for nu, nv, nrf, _, _, _ in self.nucleoli_local:
                if math.hypot(cu - nu, cv - nv) < nrf * 1.12:
                    too_close = True
                    break
            if not too_close:
                cc_list.append((cu, cv, float(rng.uniform(0.05, 0.10)), float(rng.uniform(0.45, 1.0))))
        self._chromocenters = cc_list

        # Multi-frequency organic perimeter micro-roughness harmonics
        self._edge_rough_phases = rng.uniform(0.0, 2.0 * math.pi, size=5).astype(np.float64)
        self._edge_rough_amp = float(rng.uniform(0.020, 0.042))
        # Asymmetric juxtanuclear organelle cloud direction (Golgi/centrosome pole)
        self._org_pole_angle = float(rng.uniform(-1.35, 1.35))

        # Build explicit 2D organic anchor topology & edge arrays
        self._anchor_specs: List[Dict[str, object]] = []
        self._edge_specs: List[Dict[str, object]] = []
        self._tail_idx_anchor: int = 0
        self._build_morphology_topology(rng)

        K = len(self._anchor_specs)
        self._a_phi = np.array([float(a["phi"]) for a in self._anchor_specs], dtype=np.float64)
        self._a_reach = np.array([float(a["reach"]) for a in self._anchor_specs], dtype=np.float64)
        self._a_sharp = np.array([float(a["tip_sharp"]) for a in self._anchor_specs], dtype=np.float64)
        self._a_has_fa = np.array([bool(a["has_fa"]) for a in self._anchor_specs], dtype=bool)
        self._e_is_lam = np.array([e["kind"] == "lamellipodium" for e in self._edge_specs], dtype=bool)
        self._e_is_foot = np.array([e["kind"] == "foot" for e in self._edge_specs], dtype=bool)
        self._e_bow = np.array([float(e["bow"]) for e in self._edge_specs], dtype=np.float64)
        self._e_sc_amp = np.array([float(e["scallop_amp"]) for e in self._edge_specs], dtype=np.float64)
        self._e_sc_ph = np.array([float(e["scallop_phase"]) for e in self._edge_specs], dtype=np.float64)
        self._e_sc_k = np.array([float(e.get("scallop_k", 5.0)) for e in self._edge_specs], dtype=np.float64)
        self._max_reach_px: float = float(np.max(self._a_reach) * self.base_r * 1.25)

        # World-anchored 2D focal-adhesion anchor vectors (center-relative world coords).
        # Storing anchors in world space (instead of rotating rigidly with polarity_angle)
        # prevents cardboard-cutout "swinging around" when cells turn and allows passive
        # substrate-pinned tail dragging + smooth inward retraction!
        p0 = np.array([math.cos(self.polarity_angle), math.sin(self.polarity_angle)], dtype=np.float64)
        ang0 = self.polarity_angle + self._a_phi
        rad0 = self._a_reach * self.base_r
        self._anchor_rel: np.ndarray = np.column_stack([np.cos(ang0) * rad0, np.sin(ang0) * rad0]).astype(np.float64)

        self._natural_tail_reach = float(self._a_reach[self._tail_idx_anchor])
        self._natural_tail_phi = float(self._a_phi[self._tail_idx_anchor])
        self.tail_rel = self._anchor_rel[self._tail_idx_anchor].copy()
        self.tail_releasing: bool = False
        self.tail_snap_progress: float = 0.0
        # Realistic restrained tail detach threshold so dragging tails never stretch/jump too far
        self.tail_detach_len: float = self.base_r * float(
            max(self._natural_tail_reach + 0.25, rng.uniform(1.85, 2.35) * self._spread_scale + 0.35 * self.spindle_factor)
        )
        self.retraction_anchor_rel: np.ndarray = self.tail_rel.copy() * 1.15
        self.retraction_fiber_alpha: float = float(rng.uniform(0.32, 0.72))

        self.vel = p0 * self._base_crawl_speed
        # Smooth migration-direction tracker (used to align passive rear tail formation with
        # actual cell trajectory instead of an arbitrary sideways offset)
        self._mig_dir: np.ndarray = p0.copy()
        # Smooth nuclear orientation (turns gradually rather than snapping rigidly)
        self._nuc_angle: float = float(self.polarity_angle + self.nuc_tilt)
        # Continuous biological clock for smooth living cytosol/nuclear texture morphing
        self.morph_time: float = float(rng.uniform(0.0, 24.0))

        # Dynamic ruffling & remodeling oscillators
        self.crawl_phase: float = float(rng.uniform(0.0, 2.0 * math.pi))
        self.ruffle_phases: np.ndarray = rng.uniform(0.0, 2.0 * math.pi, size=4).astype(np.float64)
        self._ruffle_omegas: np.ndarray = np.array(
            [
                rng.uniform(1.8, 2.8),
                -rng.uniform(3.0, 4.4),
                rng.uniform(4.5, 6.2),
                -rng.uniform(6.2, 8.0),
            ],
            dtype=np.float64,
        )
        self.turn_rate_ou: float = float(rng.uniform(-0.26, 0.26))

        # True spatially local PA-Rac1 activation field
        self.local_rac1: np.ndarray = np.zeros(N_ANG, dtype=np.float64)
        self._stim_input: np.ndarray = np.zeros(N_ANG, dtype=np.float64)
        self.protrusion_boost: float = 0.0
        self.stim_dir: np.ndarray = p0.copy()
        self.stim_strength: float = 0.0

        # Soft contact inhibition state
        self.contact_push: np.ndarray = np.zeros(2, dtype=np.float64)
        self.contact_indent: float = 0.0
        self.contact_dir: np.ndarray = np.zeros(2, dtype=np.float64)

        # Fine dark mitochondrial/ER filaments (42-60) + ONLY 10-18 tiny pinpoint bright refractile vesicles!
        self._init_organelles(rng)

        # 52-74 long continuous silky parallel & crisscrossing ventral stress fibers + dorsal cap!
        self._init_cytoskeleton(rng)

        # Delicate branching trailing retraction fibers (long wispy threads with occasional Y-forks!)
        self._retract_angles = rng.uniform(-0.34, 0.34, size=3).astype(np.float64)
        self._retract_lengths = rng.uniform(0.45, 1.25, size=3).astype(np.float64)
        self._retract_bend = rng.uniform(-0.32, 0.32, size=3).astype(np.float64)
        self._retract_has_fork = rng.random(size=3) < 0.55
        self._retract_fork_t = rng.uniform(0.40, 0.72, size=3).astype(np.float64)
        self._retract_fork_ang = rng.choice([-1.0, 1.0], size=3) * rng.uniform(0.28, 0.58, size=3)

        # Irregular delicate spiky filopodia along scalloped leading margins & corners
        n_filo = int(rng.randint(12, 22))
        self._filo_t: np.ndarray = rng.uniform(0.0, 1.0, size=n_filo).astype(np.float64)
        self._filo_lens: np.ndarray = rng.uniform(0.14, 0.42, size=n_filo).astype(np.float64)
        self._filo_bends: np.ndarray = rng.uniform(-0.26, 0.26, size=n_filo).astype(np.float64)
        self._filo_phases: np.ndarray = rng.uniform(0.0, 2.0 * math.pi, size=n_filo).astype(np.float64)
        # Asymmetric wispy tip extensions (55% of adhesion tips sprout a single organic curved hair,
        # 25% of those sprout a tiny fine side twig -> authentic, NEVER symmetric twin whiskers!)
        self._tip_has_hair = rng.random(size=12) < 0.55
        self._tip_hair_angle = rng.uniform(-0.24, 0.24, size=12).astype(np.float64)
        self._tip_hair_len = rng.uniform(0.28, 0.92, size=12).astype(np.float64)
        self._tip_hair_bend = rng.uniform(-0.28, 0.28, size=12).astype(np.float64)
        self._tip_hair_fork = rng.random(size=12) < 0.30
        self._tip_fork_sign = rng.choice([-1.0, 1.0], size=12).astype(np.float64)

        # Versioned local-frame geometry cache
        self._geom_version: int = 0
        self._poly_cache_ver: int = -1
        self._poly_cache: Dict[str, object] | None = None
        self._local_cache_ver: int = -1
        self._local_cache: Dict[int, Dict[str, object]] = {}

        # Legacy radial arrays
        self._curr_r: np.ndarray = np.full(N_ANG, self.base_r * 1.35, dtype=np.float64)
        self._update_cached_radii()
        self._sync_legacy_radii()

    # ── Explicit 2D Organic Anchor Topology Builder ─────────────────────

    def _build_morphology_topology(self, rng: np.random.RandomState) -> None:
        """Create diverse, non-repetitive 2D anchors with graceful tapered/forked spindles & ruffled fans."""
        sc = self._spread_scale
        anchors: List[Dict[str, object]] = []

        def _add_anchor(
            phi: float,
            reach: float,
            is_tail: bool = False,
            is_leading: bool = False,
            tip_sharp: float = 0.78,
            has_fa: bool = True,
            foot_pair: int = -1,
        ) -> None:
            anchors.append(
                {
                    "phi": _wrap_angle(phi),
                    "reach": float(reach * sc),
                    "is_tail": is_tail,
                    "is_leading": is_leading,
                    "tip_sharp": float(tip_sharp),
                    "has_fa": has_fa,
                    "foot_pair": foot_pair,
                }
            )

        def _add_arm(
            phi: float,
            reach: float,
            foot_id: int,
            is_leading: bool = False,
        ) -> None:
            """Mix gracefully tapered points (55%), delicately forked tips (25%), and narrow ruffled feet (20%)."""
            u = rng.random()
            if u < 0.55:
                _add_anchor(phi, reach, is_leading=is_leading, tip_sharp=float(rng.uniform(0.76, 0.94)))
            elif u < 0.80:
                # Delicately forked / bifurcated adhesion tip (tiny concave cleft between 2 unequal points!)
                fk = float(rng.uniform(0.09, 0.16))
                _add_anchor(phi - fk, reach * float(rng.uniform(0.88, 1.03)), is_leading=is_leading, tip_sharp=0.90)
                _add_anchor(phi + fk, reach * float(rng.uniform(0.86, 1.02)), is_leading=is_leading, tip_sharp=0.90)
            else:
                # Narrow rounded/ruffled adhesive foot
                hw = float(rng.uniform(0.08, 0.14))
                _add_anchor(phi - hw, reach * float(rng.uniform(0.94, 1.03)), is_leading=is_leading, tip_sharp=0.48, foot_pair=foot_id)
                _add_anchor(phi + hw, reach * float(rng.uniform(0.94, 1.03)), is_leading=is_leading, tip_sharp=0.48, foot_pair=foot_id)

        if self.morphotype == "fan":
            # Diverse asymmetric crescent-fan & oblique motile sheet migrators (NEVER identical symmetric ginkgos!)
            skew = float(rng.uniform(-0.44, 0.44))
            w_fan = float(rng.uniform(0.88, 1.56))
            r_fan = float(rng.uniform(1.42, 2.05))
            r_sh_l = float(rng.uniform(1.28, 2.12))
            r_sh_r = float(rng.uniform(1.28, 2.12))
            if abs(r_sh_l - r_sh_r) < 0.18:
                r_sh_l *= 1.16

            _add_anchor(-w_fan + skew * 0.45, r_sh_r, is_leading=True, tip_sharp=float(rng.uniform(0.45, 0.72)))
            _add_anchor(-0.38 * w_fan + skew * 0.55, r_fan * float(rng.uniform(0.86, 1.12)), is_leading=True, tip_sharp=0.05, has_fa=False)
            _add_anchor(0.40 * w_fan + skew * 0.55, r_fan * float(rng.uniform(0.86, 1.12)), is_leading=True, tip_sharp=0.05, has_fa=False)
            _add_anchor(w_fan + skew * 0.45, r_sh_l, is_leading=True, tip_sharp=float(rng.uniform(0.45, 0.72)))

            if rng.random() < 0.42:
                side = 1.0 if rng.random() < 0.5 else -1.0
                _add_arm(side * float(rng.uniform(1.88, 2.48)), float(rng.uniform(1.28, 1.92)), foot_id=1)

            tail_phi = math.pi + float(rng.uniform(-0.55, 0.55))
            _add_anchor(tail_phi, float(rng.uniform(1.85, 2.75)), is_tail=True, tip_sharp=0.94)

        elif self.morphotype == "polygonal":
            # Elongated asymmetric polygonal/trapezoidal fibroblast (aspect ratio 1.7-3.0:1, ZERO 4-point shurikens!)
            side = 1.0 if rng.random() < 0.5 else -1.0
            lead_c = float(rng.uniform(-0.24, 0.24))
            hw = float(rng.uniform(0.32, 0.62))
            r_lead = float(rng.uniform(1.88, 2.58))
            _add_anchor(lead_c - hw, r_lead * float(rng.uniform(0.84, 1.06)), is_leading=True, tip_sharp=0.52)
            _add_anchor(lead_c + hw, r_lead * float(rng.uniform(0.92, 1.12)), is_leading=True, tip_sharp=0.52)

            # Unequal oblique lateral arms (non-orthogonal angles -> breaks star symmetry!)
            _add_arm(side * float(rng.uniform(0.92, 1.56)), float(rng.uniform(1.25, 1.98)), foot_id=2)
            if rng.random() < 0.65:
                _add_arm(-side * float(rng.uniform(1.62, 2.38)), float(rng.uniform(1.10, 1.68)), foot_id=3)

            tail_phi = math.pi + float(rng.uniform(-0.34, 0.34))
            _add_anchor(tail_phi, float(rng.uniform(2.05, 2.95)), is_tail=True, tip_sharp=0.94)

        elif self.morphotype == "tripolar":
            # Elongated asymmetric Y / skewed-tripolar spread fibroblast
            side = 1.0 if rng.random() < 0.5 else -1.0
            lead_phi = -side * float(rng.uniform(0.04, 0.36))
            if rng.random() < 0.68:
                hw = float(rng.uniform(0.30, 0.56))
                r_l = float(rng.uniform(1.82, 2.48))
                _add_anchor(lead_phi - hw, r_l * float(rng.uniform(0.86, 1.06)), is_leading=True, tip_sharp=0.48)
                _add_anchor(lead_phi + hw, r_l * float(rng.uniform(0.92, 1.10)), is_leading=True, tip_sharp=0.48)
            else:
                _add_arm(lead_phi, float(rng.uniform(1.98, 2.68)), foot_id=1, is_leading=True)

            _add_arm(side * float(rng.uniform(1.12, 1.92)), float(rng.uniform(1.52, 2.32)), foot_id=2)

            tail_phi = math.pi - side * float(rng.uniform(0.06, 0.36))
            _add_anchor(tail_phi, float(rng.uniform(2.05, 2.88)), is_tail=True, tip_sharp=0.94)

        else:
            # Graceful asymmetric C-curved / S-curved slender spindle (ZERO symmetric <> diamonds!):
            # Enforced non-zero curvature + unequal arm lengths + asymmetric lateral belly + tapered/forked tips!
            bend_sign = 1.0 if rng.random() < 0.5 else -1.0
            bend = bend_sign * float(rng.uniform(0.13, 0.29))
            s_curve = float(rng.uniform(-0.24, 0.24))
            # Clearly unequal front vs rear arm lengths for natural migrating asymmetry
            if rng.random() < 0.5:
                r_front = float(rng.uniform(1.90, 2.65))
                r_rear = float(rng.uniform(2.55, 3.35))
            else:
                r_front = float(rng.uniform(2.55, 3.35))
                r_rear = float(rng.uniform(1.90, 2.65))

            u_tip = rng.random()
            if u_tip < 0.42:
                # Delicately forked feathered tip (tiny asymmetric concave notch between two fine points)
                fk = float(rng.uniform(0.06, 0.12))
                _add_anchor(bend - fk, r_front * float(rng.uniform(0.88, 1.02)), is_leading=True, tip_sharp=0.95)
                _add_anchor(bend + fk * 1.15, r_front * float(rng.uniform(0.86, 1.00)), is_leading=True, tip_sharp=0.95)
            elif u_tip < 0.68:
                # Tiny splayed/ruffled leading adhesive foot (like ref_phase_20x spindles!)
                hw = float(rng.uniform(0.07, 0.12))
                _add_anchor(bend - hw, r_front * float(rng.uniform(0.92, 1.02)), is_leading=True, tip_sharp=0.52, foot_pair=7)
                _add_anchor(bend + hw, r_front * float(rng.uniform(0.92, 1.02)), is_leading=True, tip_sharp=0.52, foot_pair=7)
            else:
                _add_anchor(bend, r_front, is_leading=True, tip_sharp=0.96)

            # Asymmetric curved mid-body nuclear bulge (breaks straight-edged diamond symmetry!)
            w_bulge = float(rng.uniform(0.42, 0.54))
            _add_anchor(
                math.pi * 0.5 + bend_sign * float(rng.uniform(-0.12, 0.34)),
                w_bulge * float(rng.uniform(0.84, 1.18)),
                tip_sharp=0.05,
                has_fa=False,
            )
            _add_anchor(
                -math.pi * 0.5 + bend_sign * float(rng.uniform(-0.34, 0.12)),
                w_bulge * float(rng.uniform(0.84, 1.18)),
                tip_sharp=0.05,
                has_fa=False,
            )

            if rng.random() < 0.34:
                side = 1.0 if rng.random() < 0.5 else -1.0
                _add_anchor(
                    side * float(rng.uniform(0.82, 1.52)),
                    float(rng.uniform(0.88, 1.38)),
                    tip_sharp=0.90,
                )

            _add_anchor(math.pi + bend * 0.42 + s_curve, r_rear, is_tail=True, tip_sharp=0.96)

        # Sort strictly counter-clockwise by phi in [-pi, pi)
        anchors.sort(key=lambda a: float(a["phi"]))  # type: ignore[arg-type]

        cleaned: List[Dict[str, object]] = []
        for a in anchors:
            if not cleaned:
                cleaned.append(a)
                continue
            dphi = float(a["phi"]) - float(cleaned[-1]["phi"])  # type: ignore[arg-type]
            if dphi < 0.14:
                if a["is_tail"] or (not cleaned[-1]["is_tail"] and float(a["reach"]) > float(cleaned[-1]["reach"])):  # type: ignore[arg-type]
                    cleaned[-1] = a
            else:
                cleaned.append(a)
        if len(cleaned) >= 2:
            wrap_gap = (float(cleaned[0]["phi"]) + 2.0 * math.pi) - float(cleaned[-1]["phi"])  # type: ignore[arg-type]
            if wrap_gap < 0.14:
                if cleaned[-1]["is_tail"]:
                    cleaned.pop(0)
                else:
                    cleaned.pop()

        self._anchor_specs = cleaned
        self._tail_idx_anchor = 0
        for idx, a in enumerate(cleaned):
            if a["is_tail"]:
                self._tail_idx_anchor = idx
                break

        K = len(cleaned)
        edges: List[Dict[str, object]] = []
        for i in range(K):
            a0 = cleaned[i]
            a1 = cleaned[(i + 1) % K]
            dphi = (float(a1["phi"]) - float(a0["phi"])) % (2.0 * math.pi)  # type: ignore[arg-type]
            both_lead = bool(a0["is_leading"]) and bool(a1["is_leading"])
            same_foot = (
                int(a0.get("foot_pair", -1)) >= 0
                and int(a0.get("foot_pair", -1)) == int(a1.get("foot_pair", -2))
                and dphi < 0.40
            )

            if same_foot:
                edges.append(
                    {
                        "kind": "foot",
                        "bow": float(rng.uniform(0.05, 0.14)),
                        "scallop_amp": float(rng.uniform(0.030, 0.062)),
                        "scallop_phase": float(rng.uniform(0.0, 2.0 * math.pi)),
                        "scallop_k": float(rng.uniform(3.5, 6.0)),
                    }
                )
            elif self.morphotype == "spindle":
                # Smoothly tapering concave/fusiform curved spindle edge (zero blunt boxes!)
                edges.append(
                    {
                        "kind": "concave",
                        "bow": float(rng.uniform(0.42, 0.64)) if dphi > 0.25 else 0.34,
                        "scallop_amp": float(rng.uniform(0.012, 0.026)),
                        "scallop_phase": float(rng.uniform(0.0, 2.0 * math.pi)),
                        "scallop_k": float(rng.uniform(3.0, 6.0)),
                    }
                )
            elif both_lead and dphi < 2.1:
                # Rich irregular multi-lobed micro-scalloped lamellipodium (12-20 fine wavelets!)
                bow_out = float(rng.uniform(0.10, 0.24)) if self.morphotype == "fan" else float(rng.uniform(0.08, 0.20))
                edges.append(
                    {
                        "kind": "lamellipodium",
                        "bow": bow_out,
                        "scallop_amp": float(rng.uniform(0.045, 0.092)),
                        "scallop_phase": float(rng.uniform(0.0, 2.0 * math.pi)),
                        "scallop_k": float(rng.uniform(4.5, 8.5)),
                    }
                )
            else:
                sag = float(rng.uniform(0.28, 0.46)) if dphi < 0.35 else float(rng.uniform(0.52, 0.82))
                edges.append(
                    {
                        "kind": "concave",
                        "bow": sag,
                        "scallop_amp": float(rng.uniform(0.014, 0.030)),
                        "scallop_phase": float(rng.uniform(0.0, 2.0 * math.pi)),
                        "scallop_k": float(rng.uniform(3.0, 6.0)),
                    }
                )
        self._edge_specs = edges

    # ── Fine Mitochondrial/ER Network + Pinpoint Bright Refractile Vesicles ──

    def _init_organelles(self, rng: np.random.RandomState) -> None:
        """Create 42-60 fine dark vermicular mitochondria + ONLY 10-18 tiny pinpoint bright vesicles.

        Note: Fine dense micro-granules are rendered from a native-resolution procedural
        high-frequency texture weighted by an asymmetric perinuclear density cloud — NEVER
        scaled gravel polka-dot circles!
        """
        s = self.spindle_factor
        nc_u, nc_v = float(self.nuc_center_local[0]), float(self.nuc_center_local[1])
        nmaj = self.nuc_semi_major_frac
        nmin = self.nuc_semi_minor_frac
        cluster_ang = self._org_pole_angle

        # (a) 42-60 fine dark curved/vermicular mitochondrial & ER strands streaming along cell axes
        n_mito = int(rng.randint(42, 62)) if self.morphotype != "spindle" else int(rng.randint(24, 38))
        mitos = np.empty((n_mito, 7), dtype=np.float64)
        for k in range(n_mito):
            u_z = rng.random()
            if u_z < 0.56:
                ang = cluster_ang + float(rng.normal(0.0, 1.05))
                d0 = 1.02 + float(rng.exponential(0.38))
                d0 = min(d0, 2.25)
            elif u_z < 0.80:
                ang = math.pi + cluster_ang * 0.35 + float(rng.normal(0.0, 0.90))
                d0 = 1.04 + float(rng.exponential(0.42))
                d0 = min(d0, 2.30)
            else:
                if self.morphotype == "spindle":
                    ang = (0.0 if rng.random() < 0.5 else math.pi) + float(rng.normal(0.0, 0.22))
                    d0 = float(rng.uniform(1.25, 2.75))
                else:
                    ang = float(rng.uniform(-math.pi, math.pi))
                    d0 = float(rng.uniform(1.42, 2.35))

            p0u = nc_u + math.cos(ang) * d0 * nmaj
            p0v = nc_v + math.sin(ang) * d0 * nmin * (1.16 - 0.18 * s)
            dir_ang = ang + float(rng.uniform(-0.82, 0.82))
            slen = float(rng.uniform(0.12, 0.36))
            du = math.cos(dir_ang) * slen
            dv = math.sin(dir_ang) * slen
            bend = float(rng.uniform(-0.44, 0.44)) * slen
            pmu = p0u + 0.5 * du - math.sin(dir_ang) * bend
            pmv = p0v + 0.5 * dv + math.cos(dir_ang) * bend
            p1u = p0u + du
            p1v = p0v + dv
            mitos[k] = (p0u, p0v, pmu, pmv, p1u, p1v, float(rng.uniform(0.42, 1.0)))
        self._mito_strands = mitos
        self._mito_phases = rng.uniform(0.0, 2.0 * math.pi, size=n_mito).astype(np.float64)

        # (b) ONLY 10-18 tiny pinpoint (1.0-1.5 px at ALL mags!) bright refractile vesicles
        #     + 24-38 fine pinpoint dark endosomes scattered with exponential radial falloff!
        n_bright = int(rng.randint(10, 19)) if self.morphotype != "spindle" else int(rng.randint(6, 13))
        n_dark = int(rng.randint(26, 42)) if self.morphotype != "spindle" else int(rng.randint(16, 28))
        n_tot = n_bright + n_dark
        # Columns: u, v, polarity(+1 bright / -1 dark), shimmer_phase, strength
        gran = np.empty((n_tot, 5), dtype=np.float64)
        for k in range(n_tot):
            is_bright = 1.0 if k < n_bright else -1.0
            u_zone = rng.random()
            if u_zone < 0.60:
                ang_g = cluster_ang + float(rng.normal(0.0, 0.92))
                dist_g = 1.03 + float(rng.exponential(0.36))
                dist_g = min(dist_g, 2.35)
            elif u_zone < 0.82:
                ang_g = math.pi + cluster_ang * 0.35 + float(rng.normal(0.0, 1.00))
                dist_g = 1.05 + float(rng.exponential(0.44))
                dist_g = min(dist_g, 2.35)
            else:
                if self.morphotype == "spindle":
                    ang_g = (0.0 if rng.random() < 0.5 else math.pi) + float(rng.normal(0.0, 0.22))
                    dist_g = float(rng.uniform(1.25, 2.80))
                else:
                    ang_g = float(rng.uniform(-math.pi, math.pi))
                    dist_g = float(rng.uniform(1.38, 2.45))

            u_g = nc_u + math.cos(ang_g) * dist_g * nmaj
            v_g = nc_v + math.sin(ang_g) * dist_g * nmin * (1.18 - 0.24 * s)
            fade = max(0.35, 1.15 - 0.28 * (dist_g - 1.0))
            strength = float(rng.uniform(0.55, 1.18)) * fade
            gran[k] = (u_g, v_g, is_bright, float(rng.uniform(0.0, 2.0 * math.pi)), strength)
        self.perinuclear_granules = gran
        # Independent live Ornstein-Uhlenbeck Brownian organelle motion (zero frozen constellation!)
        self._gran_off: np.ndarray = np.zeros((n_tot, 2), dtype=np.float64)
        self._gran_vel: np.ndarray = np.zeros((n_tot, 2), dtype=np.float64)

    # ── Long Continuous Silky F-Actin Stress-Fiber Sheets (52-74 fibers!) ─

    def _init_cytoskeleton(self, rng: np.random.RandomState) -> None:
        """Create 52-74 long continuous anchor-to-anchor ventral stress fibers + dorsal nuclear cap."""
        K = len(self._anchor_specs)
        fa_ids = [i for i, a in enumerate(self._anchor_specs) if a["has_fa"]]
        if len(fa_ids) < 2:
            fa_ids = list(range(K))

        pairs: List[Tuple[int, int, float]] = []
        for ii in range(len(fa_ids)):
            for jj in range(ii + 1, len(fa_ids)):
                ia, ib = fa_ids[ii], fa_ids[jj]
                pa = float(self._anchor_specs[ia]["phi"])  # type: ignore[arg-type]
                pb = float(self._anchor_specs[ib]["phi"])  # type: ignore[arg-type]
                sep = abs(_wrap_angle(pb - pa))
                if sep > 0.45:
                    pairs.append((ia, ib, sep))
        pairs.sort(key=lambda t: -t[2])
        if not pairs:
            pairs = [(0, min(1, K - 1), math.pi)]

        # Coherent silky PARALLEL ventral stress-fiber sheets gliding past the nucleus
        # (NEVER shooting radially out of the nucleus like bicycle spokes!):
        #   Primary longitudinal sheet (~72%) + secondary shoulder-to-shoulder/oblique sheet (~28%)
        target_total = 36 if self.morphotype == "spindle" else (64 if self.morphotype == "fan" else 58)
        n_pairs_use = 1 if self.morphotype == "spindle" else min(len(pairs), 2)
        use_pairs = pairs[:n_pairs_use]
        pw = np.array([1.0] if n_pairs_use == 1 else [0.68, 0.32], dtype=np.float64)

        ia_l: List[int] = []
        ib_l: List[int] = []
        oa_l: List[float] = []
        ob_l: List[float] = []
        bow_l: List[float] = []
        w_l: List[float] = []
        ra_l: List[float] = []
        rb_l: List[float] = []
        ds_l: List[float] = []

        for p_idx, (ia, ib, _sep) in enumerate(use_pairs):
            n_f = max(10, int(round(target_total * float(pw[p_idx]))))
            sheet_bow = float(rng.uniform(-0.14, 0.14))
            # Secondary bundle is gentler so intersections NEVER flash into bright neon X-hotspots
            sec_gain = 1.0 if p_idx == 0 else 0.58
            offs = np.linspace(-1.05, 1.05, n_f, dtype=np.float64)
            offs = np.clip(offs + rng.uniform(-0.045, 0.045, size=n_f), -1.14, 1.14)
            for k in range(n_f):
                u_w = rng.random()
                if u_w > 0.86:
                    w_sf = float(rng.uniform(0.66, 0.90)) * sec_gain
                elif u_w > 0.44:
                    w_sf = float(rng.uniform(0.36, 0.62)) * sec_gain
                else:
                    w_sf = float(rng.uniform(0.16, 0.34)) * sec_gain
                oa = float(offs[k])
                # Smooth lateral edge feathering + gentle organic fanning -> ZERO straight ribbon seam!
                edge_taper = max(0.22, 1.0 - 0.62 * oa * oa)
                w_sf *= edge_taper
                ob = float(np.clip(oa * float(rng.uniform(0.84, 1.16)) + rng.uniform(-0.14, 0.14), -1.16, 1.16))
                ia_l.append(ia)
                ib_l.append(ib)
                oa_l.append(oa)
                ob_l.append(ob)
                bow_l.append(sheet_bow + float(rng.uniform(-0.05, 0.05)))
                w_l.append(w_sf)
                ra_l.append(float(rng.uniform(0.76, 0.96)))
                rb_l.append(float(rng.uniform(0.76, 0.96)))
                ds_l.append(1.0 if (oa + ob) >= 0.0 else -1.0)

        self._sf_ia = np.array(ia_l, dtype=np.intp)
        self._sf_ib = np.array(ib_l, dtype=np.intp)
        self._sf_oa = np.array(oa_l, dtype=np.float64)
        self._sf_ob = np.array(ob_l, dtype=np.float64)
        self._sf_bow = np.array(bow_l, dtype=np.float64)
        self._sf_w = np.array(w_l, dtype=np.float64)
        self._sf_ra = np.array(ra_l, dtype=np.float64)
        self._sf_rb = np.array(rb_l, dtype=np.float64)
        self._sf_ds = np.array(ds_l, dtype=np.float64)

        # ZERO radial bicycle-spoke fibers shooting out of the nucleus!
        # (Fans instead use longitudinal shoulder-to-tail sheets + curved transverse arcs!)
        self._lsf_e = np.empty(0, dtype=np.intp)
        self._lsf_t = np.empty(0, dtype=np.float64)
        self._lsf_ro = np.empty(0, dtype=np.float64)
        self._lsf_w = np.empty(0, dtype=np.float64)
        self._lsf_bow = np.empty(0, dtype=np.float64)

        # 3-5 delicate translucent apical actin-cap filaments sweeping gracefully over the nuclear dome
        n_cap = int(rng.randint(3, 6))
        self._cap_off = np.linspace(-0.62, 0.62, n_cap) + rng.uniform(-0.10, 0.10, size=n_cap)
        self._cap_bow = rng.uniform(-0.16, 0.16, size=n_cap)
        self._cap_w = rng.uniform(0.22, 0.42, size=n_cap)
        # Single subtle soft curved dorsal arc per cell (ZERO concentric onion-ring banding!)
        self._tr_fracs = np.array([float(rng.uniform(0.30, 0.48))], dtype=np.float64)
        self._tr_phases = np.array([float(rng.uniform(0.0, 2.0 * math.pi))], dtype=np.float64)

        # Substrate-anchored dynamic stress-fiber pool:
        # Stress fibers attach to the glass via focal adhesions and DO NOT glide with the cell!
        # Instead, endpoints stay pinned in world space (-= disp) while fibers continuously
        # disassemble at the trailing rear and freshly assemble at advancing focal adhesions.
        n_sf = len(self._sf_ia)
        self._sf_p0: np.ndarray = np.zeros((n_sf, 2), dtype=np.float64)
        self._sf_p1: np.ndarray = np.zeros((n_sf, 2), dtype=np.float64)
        self._sf_life: np.ndarray = rng.uniform(2.2, 4.4, size=n_sf).astype(np.float64)
        # Initialize at steady-state mature/mid-life ages so t=0 renders at full lush density
        self._sf_age: np.ndarray = self._sf_life * rng.uniform(0.18, 0.72, size=n_sf)
        self._spawn_stress_fibers(np.arange(n_sf, dtype=np.intp), initial=True)

    def _spawn_stress_fibers(self, idxs: np.ndarray, initial: bool = False) -> None:
        """Nucleate substrate-anchored stress fibers on the cell's current focal-adhesion anchors."""
        if len(idxs) == 0:
            return
        R = max(self.base_r, 1e-6)
        rng = self._rng
        ncent, _, _, _, _ = self._compute_nucleus_frame()
        anc = self._anchor_rel

        ia = self._sf_ia[idxs]
        ib = self._sf_ib[idxs]
        pa = anc[ia]
        pb = anc[ib]

        va = pa - ncent[None, :]
        vb = pb - ncent[None, :]
        la = np.maximum(np.hypot(va[:, 0], va[:, 1]), 1e-4)
        lb = np.maximum(np.hypot(vb[:, 0], vb[:, 1]), 1e-4)
        ua = va / la[:, None]
        ub = vb / lb[:, None]
        ta = np.column_stack([-ua[:, 1], ua[:, 0]])
        tb = np.column_stack([-ub[:, 1], ub[:, 0]])

        wa_span = np.where(self._a_sharp[ia] > 0.72, 0.32, 0.56) * R
        wb_span = np.where(self._a_sharp[ib] > 0.72, 0.32, 0.56) * R

        # Slight per-nucleation organic jitter so newly assembled fibers don't clone old ones
        if initial:
            oa = self._sf_oa[idxs]
            ob = self._sf_ob[idxs]
            ra = self._sf_ra[idxs]
            rb = self._sf_rb[idxs]
        else:
            n_sp = len(idxs)
            oa = np.clip(self._sf_oa[idxs] + rng.uniform(-0.16, 0.16, size=n_sp), -1.16, 1.16)
            ob = np.clip(self._sf_ob[idxs] + rng.uniform(-0.16, 0.16, size=n_sp), -1.16, 1.16)
            ra = rng.uniform(0.78, 0.98, size=n_sp)
            rb = rng.uniform(0.78, 0.98, size=n_sp)

        # Slightly bias freshly nucleated fibers forward into active leading lamellipodium
        # when migrating under PA-Rac1 so newly polymerizing bundles span the advancing front!
        fwd_shift = (0.14 * R * self.protrusion_boost) * self.stim_dir[None, :] if (not initial and self.protrusion_boost > 0.15) else 0.0
        self._sf_p0[idxs] = ncent[None, :] + va * ra[:, None] + (oa * wa_span)[:, None] * ta + fwd_shift
        self._sf_p1[idxs] = ncent[None, :] + vb * rb[:, None] + (ob * wb_span)[:, None] * tb + fwd_shift
        if not initial:
            self._sf_age[idxs] = 0.0
            self._sf_life[idxs] = rng.uniform(2.0, 4.2, size=len(idxs))

    # ── Fast Vectorized Organic Fold-Free 2D Catenary Boundary ──────────

    def _compute_nucleus_frame(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Compute center-relative nuclear center, axes, and semi-axes."""
        R = max(self.base_r, 1e-6)
        cos_p = math.cos(self.polarity_angle)
        sin_p = math.sin(self.polarity_angle)
        ncx = self.nuc_center_local[0] * R * cos_p - self.nuc_center_local[1] * R * sin_p
        ncy = self.nuc_center_local[0] * R * sin_p + self.nuc_center_local[1] * R * cos_p
        if self.protrusion_boost > 0.02:
            sh = 0.04 * R * self.protrusion_boost
            ncx -= sh * float(self.stim_dir[0])
            ncy -= sh * float(self.stim_dir[1])
        ncent = np.array([ncx, ncy], dtype=np.float64)

        n_ang = self._nuc_angle
        cn = math.cos(n_ang)
        sn = math.sin(n_ang)
        np_hat = np.array([cn, sn], dtype=np.float64)
        nq_hat = np.array([-sn, cn], dtype=np.float64)
        return ncent, np_hat, nq_hat, self.nuc_semi_major_frac * R, self.nuc_semi_minor_frac * R

    def _compute_boundary_2d(self) -> Dict[str, object]:
        """Evaluate the organic, fold-free 2D catenary-arc boundary in ONE vectorized pass."""
        if self._poly_cache_ver == self._geom_version and self._poly_cache is not None:
            return self._poly_cache

        R = max(self.base_r, 1e-6)
        s = self.spindle_factor
        ncent, np_hat, nq_hat, n_maj, n_min = self._compute_nucleus_frame()

        pad_maj = n_maj * (1.36 if self.morphotype != "spindle" else 1.28)
        pad_min = n_min * (1.42 if self.morphotype != "spindle" else 1.20)

        def _clear_r_at_angles(ang_arr: np.ndarray) -> np.ndarray:
            ux = np.cos(ang_arr)
            uy = np.sin(ang_arr)
            cu = ux * np_hat[0] + uy * np_hat[1]
            cv = ux * nq_hat[0] + uy * nq_hat[1]
            return (pad_maj * pad_min) / np.sqrt((pad_min * cu) ** 2 + (pad_maj * cv) ** 2)

        K = len(self._a_phi)
        # Use persistent world-space focal-adhesion anchor positions (ZERO rigid swinging!)
        anchor_pts = self._anchor_rel.copy()
        anchor_pts[self._tail_idx_anchor] = self.tail_rel

        rel_a = anchor_pts - ncent[None, :]
        a_phi = np.arctan2(rel_a[:, 1], rel_a[:, 0])
        a_rad = np.hypot(rel_a[:, 0], rel_a[:, 1])

        order = np.argsort(a_phi)
        orig_to_sorted = np.empty(K, dtype=np.intp)
        orig_to_sorted[order] = np.arange(K, dtype=np.intp)

        is_cyclic = bool(np.all((order - np.roll(order, 1)) % K == 1))
        a_phi_s = a_phi[order]
        a_rad_s = a_rad[order]
        pts_s = anchor_pts[order]
        sharp_s = self._a_sharp[order]
        has_fa_s = self._a_has_fa[order]
        if is_cyclic:
            is_lam_e = self._e_is_lam[order]
            is_foot_e = self._e_is_foot[order]
            bow_e = self._e_bow[order]
            sc_amp_e = self._e_sc_amp[order]
            sc_ph_e = self._e_sc_ph[order]
            sc_k_e = self._e_sc_k[order]
        else:
            nxt_o = np.roll(order, -1)
            matched = ((order + 1) % K) == nxt_o
            is_lam_e = np.where(matched, self._e_is_lam[order], False)
            is_foot_e = np.where(matched, self._e_is_foot[order], False)
            bow_e = np.where(matched, self._e_bow[order], 0.58)
            sc_amp_e = np.where(matched, self._e_sc_amp[order], 0.020)
            sc_ph_e = np.where(matched, self._e_sc_ph[order], 0.0)
            sc_k_e = np.where(matched, self._e_sc_k[order], 5.0)

        phi_A = a_phi_s
        phi_B = np.roll(a_phi_s, -1)
        dphi = (phi_B - phi_A) % (2.0 * math.pi)
        dphi = np.where(dphi < 1e-4, 2.0 * math.pi, dphi)

        r_A = a_rad_s
        r_B = np.roll(a_rad_s, -1)
        sh_A = sharp_s
        sh_B = np.roll(sharp_s, -1)

        is_out_e = is_lam_e | is_foot_e
        u1 = np.where(is_out_e, 0.32, 0.22 + 0.09 * (1.0 - sh_A))
        u2 = np.where(is_out_e, 0.68, 1.0 - (0.22 + 0.09 * (1.0 - sh_B)))
        phi1 = phi_A + u1 * dphi
        phi2 = phi_A + u2 * dphi

        r_cl1 = _clear_r_at_angles(phi1)
        r_cl2 = _clear_r_at_angles(phi2)

        dphi_c = np.minimum(dphi, 2.55)
        sin_d = np.sin(dphi_c)
        r_ch1 = (r_A * r_B * sin_d) / np.maximum(r_B * np.sin(u1 * dphi_c) + r_A * np.sin((1.0 - u1) * dphi_c), 1e-4)
        r_ch2 = (r_A * r_B * sin_d) / np.maximum(r_B * np.sin(u2 * dphi_c) + r_A * np.sin((1.0 - u2) * dphi_c), 1e-4)

        r_lin1 = (1.0 - u1) * r_A + u1 * r_B
        r_lin2 = (1.0 - u2) * r_A + u2 * r_B
        r_cap1 = np.minimum(r_ch1, r_lin1)
        r_cap2 = np.minimum(r_ch2, r_lin2)

        wide_w = np.clip((dphi - 1.55) / 0.85, 0.0, 1.0)
        r_ref1 = (1.0 - wide_w) * r_cap1 + wide_w * np.maximum(r_cl1 * 1.14, 0.46 * r_lin1)
        r_ref2 = (1.0 - wide_w) * r_cap2 + wide_w * np.maximum(r_cl2 * 1.14, 0.46 * r_lin2)

        r_conc1 = r_cl1 + (1.0 - bow_e) * np.maximum(0.0, r_ref1 - r_cl1)
        r_conc2 = r_cl2 + (1.0 - bow_e) * np.maximum(0.0, r_ref2 - r_cl2)

        r_out1 = np.maximum(r_cl1 * 1.10, (0.72 * r_A + 0.28 * r_B) * (1.0 + bow_e))
        r_out2 = np.maximum(r_cl2 * 1.10, (0.28 * r_A + 0.72 * r_B) * (1.0 + bow_e))

        r1 = np.where(is_out_e, r_out1, r_conc1)
        r2 = np.where(is_out_e, r_out2, r_conc2)

        P0 = pts_s
        P3 = np.roll(pts_s, -1, axis=0)
        C1 = ncent[None, :] + np.column_stack([r1 * np.cos(phi1), r1 * np.sin(phi1)])
        C2 = ncent[None, :] + np.column_stack([r2 * np.cos(phi2), r2 * np.sin(phi2)])

        seg_pts = (
            _CB0 * P0[:, None, :]
            + _CB1 * C1[:, None, :]
            + _CB2 * C2[:, None, :]
            + _CB3 * P3[:, None, :]
        )

        # Rich irregular micro-scalloping (12-20 fine asymmetric wavelets/notches along leading fans!)
        ph = self.ruffle_phases
        t_g = _T_SEG[None, :]
        sc_p = sc_ph_e[:, None]
        sc_k = sc_k_e[:, None]
        ruffle_e = (
            0.38 * np.sin(sc_k * math.pi * t_g + sc_p + 0.25 * ph[0])
            + 0.26 * np.cos((sc_k * 1.83) * math.pi * t_g - 1.3 * sc_p + 0.35 * ph[1])
            + 0.20 * np.sin((sc_k * 2.91) * math.pi * t_g + 0.7 * sc_p + 0.45 * ph[2])
            + 0.16 * np.cos((sc_k * 4.37) * math.pi * t_g - 0.5 * sc_p + 0.30 * ph[3])
        )
        rel_seg = seg_pts - ncent[None, None, :]
        d_seg = np.hypot(rel_seg[..., 0], rel_seg[..., 1])
        u_rad_seg = rel_seg / np.maximum(d_seg[..., None], 1e-6)
        amp_g = (sc_amp_e * R)[:, None] * _WIN_SEG[None, :]
        seg_pts = seg_pts + (amp_g * ruffle_e)[..., None] * u_rad_seg

        body_base = seg_pts.reshape(K * _SEG_N, 2)
        n_tot = K * _SEG_N

        out_nrm = _sample_contour_normals(body_base)
        v_angs = np.arctan2(body_base[:, 1], body_base[:, 0])

        # Fine fractal-like micro-scallop wobble (stronger on lamellipodia, subtle on concave arcs)
        base_lam_2d = np.where(
            is_lam_e[:, None],
            0.32 + 0.68 * _WIN_SEG[None, :],
            np.where(is_foot_e[:, None], 0.38 + 0.38 * _WIN_SEG[None, :], 0.0),
        )
        chord_len = np.hypot(P3[:, 0] - P0[:, 0], P3[:, 1] - P0[:, 1])
        long_e = np.where(chord_len > 0.40 * R, 1.0, 0.35)
        base_conc_2d = np.where(is_out_e[:, None], 0.0, (0.35 + 0.65 * _WIN_CONC[None, :]) * long_e[:, None])
        base_lam = base_lam_2d.reshape(n_tot)
        base_conc = base_conc_2d.reshape(n_tot)

        ep = self._edge_rough_phases
        win_flat = np.broadcast_to(_WIN_SEG[None, :], (K, _SEG_N)).reshape(n_tot)
        rel_all = body_base - ncent[None, :]
        d_all = np.hypot(rel_all[:, 0], rel_all[:, 1])
        u_rad_all = rel_all / np.maximum(d_all[:, None], 1e-6)
        fine_scallop = (0.45 + 1.15 * base_lam) * win_flat * self._edge_rough_amp * R * (
            0.34 * np.sin(7.0 * v_angs + ep[0])
            + 0.28 * np.cos(13.0 * v_angs + ep[1])
            + 0.22 * np.sin(21.0 * v_angs + ep[2])
            + 0.16 * np.cos(31.0 * v_angs + ep[3])
        )
        body_base = body_base + fine_scallop[:, None] * u_rad_all

        # True spatially local PA-Rac1 protrusion (ONLY where illuminated!)
        rac_smooth = _smooth_periodic_2(self.local_rac1)
        rac_v = np.power(np.clip(_sample_periodic_linear(rac_smooth, v_angs), 0.0, 1.0), 0.86)

        mean_rac = float(np.mean(rac_smooth))
        area_damp = 1.0 / (1.0 + 1.10 * max(0.0, mean_rac - 0.22))
        prot_gain = (0.44 + 0.08 * (1.0 - s)) * R * area_damp

        prot_dir = out_nrm
        if self.protrusion_boost > 0.03:
            sd = self.stim_dir
            dot_sd = out_nrm[:, 0] * sd[0] + out_nrm[:, 1] * sd[1]
            w_sd = np.clip(dot_sd, 0.0, 1.0) * 0.35
            pdx = (1.0 - w_sd) * out_nrm[:, 0] + w_sd * sd[0]
            pdy = (1.0 - w_sd) * out_nrm[:, 1] + w_sd * sd[1]
            pd_n = np.maximum(np.hypot(pdx, pdy), 1e-6)
            prot_dir = np.column_stack([pdx / pd_n, pdy / pd_n])

        wave = (
            0.38 * np.sin(4.0 * v_angs + ph[0])
            + 0.28 * np.sin(8.0 * v_angs + ph[1])
            + 0.20 * np.sin(13.0 * v_angs + ph[2])
            + 0.14 * np.sin(19.0 * v_angs + ph[3])
        )
        ruf_amp = (0.024 * base_lam + 0.052 * rac_v * (1.0 - 0.20 * s) + 0.002) * R

        contact_push_v = 0.0
        if self.contact_indent > 0.02:
            hit_align = np.clip(
                out_nrm[:, 0] * float(self.contact_dir[0]) + out_nrm[:, 1] * float(self.contact_dir[1]),
                0.0,
                1.0,
            )
            contact_push_v = 0.20 * R * self.contact_indent * (hit_align ** 2)

        body = (
            body_base
            + (prot_gain * rac_v)[:, None] * prot_dir
            + (ruf_amp * wave - contact_push_v)[:, None] * out_nrm
        )

        rel_b = body - ncent[None, :]
        dist_b = np.hypot(rel_b[:, 0], rel_b[:, 1])
        ang_b = np.arctan2(rel_b[:, 1], rel_b[:, 0])
        r_min_b = _clear_r_at_angles(ang_b) * 0.88
        too_in = dist_b < r_min_b
        if np.any(too_in):
            dist_b = np.where(too_in, r_min_b, dist_b)
            body[too_in] = ncent[None, :] + (rel_b[too_in] / np.maximum(np.hypot(rel_b[too_in, 0], rel_b[too_in, 1]), 1e-6)[:, None]) * dist_b[too_in, None]

        # Strict star-shaped angular monotonicity safeguard around ncent:
        # mathematically guarantees 100% simple, fold-free, pinhole-free polygons!
        th_unw = np.unwrap(ang_b)
        if th_unw[-1] < th_unw[0]:
            th_unw = -th_unw
            sign_th = -1.0
        else:
            sign_th = 1.0
        # Enforce strictly increasing angles spanning < 2*pi - eps
        d_th = np.diff(th_unw)
        if np.any(d_th <= 1e-4) or (th_unw[-1] - th_unw[0]) >= (2.0 * math.pi - 1e-3):
            eps_a = 1e-3
            th_mon = np.empty_like(th_unw)
            th_mon[0] = th_unw[0]
            hi_lim = th_unw[0] + 2.0 * math.pi - 2.0 * eps_a
            for vi in range(1, n_tot):
                rem = n_tot - 1 - vi
                lo_v = th_mon[vi - 1] + eps_a
                hi_v = hi_lim - rem * eps_a
                v_cl = th_unw[vi]
                if v_cl < lo_v:
                    v_cl = lo_v
                elif v_cl > hi_v:
                    v_cl = hi_v
                th_mon[vi] = v_cl
            ang_fix = sign_th * th_mon
            body = ncent[None, :] + np.column_stack([dist_b * np.cos(ang_fix), dist_b * np.sin(ang_fix)])

        # Thick optical soma contour (pulls smoothly behind translucent leading & PA-Rac1 veils!)
        lam_act = np.clip(rac_v * 1.18 + base_lam * (0.86 if self.morphotype == "fan" else 0.72), 0.0, 1.0)
        lam_act_s = 0.50 * lam_act + 0.25 * (np.roll(lam_act, 1) + np.roll(lam_act, -1))

        veil_frac = np.clip(
            (0.48 if self.morphotype == "fan" else 0.38) * base_lam + 0.40 * rac_v,
            0.0,
            0.56,
        )
        rel_s = body - ncent[None, :]
        dist_s = np.hypot(rel_s[:, 0], rel_s[:, 1])
        target_s = np.minimum(dist_s, np.maximum(r_min_b * 1.02, dist_s * (1.0 - veil_frac)))
        soma = ncent[None, :] + rel_s * (target_s / np.maximum(dist_s, 1e-6))[:, None]

        conc_act = np.clip(base_conc * (1.0 - 1.45 * rac_v), 0.0, 1.0)

        anchor_world_pos = body[0::_SEG_N]
        tail_sorted = int(orig_to_sorted[self._tail_idx_anchor])

        res: Dict[str, object] = {
            "body": body,
            "soma": soma,
            "out_nrm": out_nrm,
            "v_angs": v_angs,
            "lam_act": lam_act_s,
            "rac_v": rac_v,
            "conc_act": conc_act,
            "ncent": ncent,
            "np_hat": np_hat,
            "nq_hat": nq_hat,
            "n_maj": n_maj,
            "n_min": n_min,
            "anchor_pos": anchor_world_pos,
            "sharp_s": sharp_s,
            "has_fa_s": has_fa_s,
            "orig_to_sorted": orig_to_sorted,
            "tail_sorted": tail_sorted,
            "K": K,
        }
        self._poly_cache_ver = self._geom_version
        self._poly_cache = res
        return res

    def _update_cached_radii(self) -> None:
        """Fast lightweight 72-sector radial profile sync."""
        R = self.base_r
        if self._poly_cache_ver == self._geom_version and self._poly_cache is not None:
            body: np.ndarray = self._poly_cache["body"]  # type: ignore[assignment]
            r_v = np.hypot(body[:, 0], body[:, 1])
            ang_v = np.arctan2(body[:, 1], body[:, 0]) % (2.0 * math.pi)
            bins = np.rint((ang_v / (2.0 * math.pi)) * N_ANG).astype(np.intp) % N_ANG
            out = np.zeros(N_ANG, dtype=np.float64)
            np.maximum.at(out, bins, r_v)
            valid = out > 0.0
            if valid.any() and not valid.all():
                idx = np.arange(N_ANG, dtype=np.float64)
                v_idx = idx[valid]
                v_val = out[valid]
                ext_x = np.concatenate([v_idx - N_ANG, v_idx, v_idx + N_ANG])
                ext_y = np.concatenate([v_val, v_val, v_val])
                out = np.interp(idx, ext_x, ext_y)
            elif not valid.any():
                out.fill(R * 1.35)
            self._curr_r = np.maximum(out, 0.45 * R)
        else:
            t_len = math.hypot(float(self.tail_rel[0]), float(self.tail_rel[1]))
            self._curr_r.fill(max(R * 1.30, 0.55 * t_len))

    # ── True Spatially Local SLM Optogenetic Sensing (PA-Rac1) ──────────

    def stimulate(self, mask: np.ndarray, camera_offset: Tuple[float, float] = (0.0, 0.0)) -> None:
        """Sample SLM mask directly at the cell's real 2D boundary vertices."""
        if mask is None or not mask.any():
            return

        h, w = mask.shape[:2]
        ox, oy = float(camera_offset[0]), float(camera_offset[1])
        cx, cy = float(self.center[0]), float(self.center[1])

        poly = self._compute_boundary_2d()
        body: np.ndarray = poly["body"]  # type: ignore[assignment]
        out_nrm: np.ndarray = poly["out_nrm"]  # type: ignore[assignment]
        v_angs: np.ndarray = poly["v_angs"]  # type: ignore[assignment]

        m_max = float(mask.max())
        inv_scale = (1.0 / 255.0) if m_max > 1.0 else (1.0 / max(m_max, 1e-6))

        wrap_world = (
            abs(ox) < 1e-3
            and abs(oy) < 1e-3
            and w == int(round(self.width))
            and h == int(round(self.height))
        )

        def _sample_pts(pts_rel: np.ndarray) -> np.ndarray:
            vx = cx + pts_rel[:, 0] - ox
            vy = cy + pts_rel[:, 1] - oy
            out = np.zeros(len(pts_rel), dtype=np.float64)
            if wrap_world:
                ix = np.rint(vx).astype(np.int32) % w
                iy = np.rint(vy).astype(np.int32) % h
                out[:] = np.clip(mask[iy, ix].astype(np.float64) * inv_scale, 0.0, 1.0)
            else:
                inside = (vx >= 0.0) & (vx < w) & (vy >= 0.0) & (vy < h)
                if inside.any():
                    ix = np.clip(np.rint(vx[inside]).astype(np.int32), 0, w - 1)
                    iy = np.clip(np.rint(vy[inside]).astype(np.int32), 0, h - 1)
                    out[inside] = np.clip(mask[iy, ix].astype(np.float64) * inv_scale, 0.0, 1.0)
            return out

        v_rim = _sample_pts(body)
        v_in = _sample_pts(0.74 * body)
        v_out = _sample_pts(body + 2.8 * out_nrm)

        hit_v = np.maximum(v_rim, np.maximum(0.85 * v_in, 0.65 * v_out))
        if float(hit_v.max()) > 0.01:
            bins = np.rint(((v_angs % (2.0 * math.pi)) / (2.0 * math.pi)) * N_ANG).astype(np.intp) % N_ANG
            np.maximum.at(self._stim_input, bins, hit_v)
            np.maximum.at(self._stim_input, (bins - 1) % N_ANG, 0.72 * hit_v)
            np.maximum.at(self._stim_input, (bins + 1) % N_ANG, 0.72 * hit_v)
            self.is_stimulated = True

    # ── Polarized Crawling & Local PA-Rac1 Physics ──────────────────────

    def step_fibroblast(self, dt: float) -> None:
        """Advance local PA-Rac1 dynamics, crawling, turning, tail stick-slip, and ruffling."""
        if dt <= 0.0:
            return
        n_sub = max(1, int(math.ceil(dt / 0.025)))
        sub_dt = dt / n_sub
        for _ in range(n_sub):
            self._step_sub(sub_dt)
        self._stim_input.fill(0.0)
        self._geom_version += 1
        self._update_cached_radii()
        self._sync_legacy_radii()

    def _step_sub(self, dt: float) -> None:
        rng = self._rng
        R = self.base_r

        # 1) Local PA-Rac1 reaction-diffusion
        target = self._stim_input
        k_on = 1.0 - math.exp(-dt / 0.22)
        k_off = 1.0 - math.exp(-dt / 0.65)
        rac = self.local_rac1
        rate = np.where(target > rac, k_on, k_off)
        rac += (target - rac) * rate

        lap = rac[_PREV1] + rac[_NEXT1] - 2.0 * rac
        np.clip(rac + (5.2 * dt) * lap, 0.0, 1.0, out=rac)

        fx = float(np.dot(rac, _COS_TH)) / N_ANG
        fy = float(np.dot(rac, _SIN_TH)) / N_ANG
        vec_mag = math.hypot(fx, fy)
        peak_rac = float(rac.max())

        self.stim_strength = min(1.0, max(0.0, vec_mag * 4.8))
        self.protrusion_boost += (self.stim_strength - self.protrusion_boost) * (
            1.0 - math.exp(-dt / 0.20)
        )
        self.is_stimulated = peak_rac > 0.10 or self.protrusion_boost > 0.08

        if vec_mag > 1e-4:
            self.stim_dir[0] = fx / vec_mag
            self.stim_dir[1] = fy / vec_mag

        # 2) Spontaneous persistent turning (OU) + smooth re-polarization toward local Rac1
        ou_decay = math.exp(-dt / 2.4)
        self.turn_rate_ou = (
            self.turn_rate_ou * ou_decay
            + math.sqrt(max(0.0, 1.0 - ou_decay * ou_decay)) * 0.36 * float(rng.normal())
        )

        ou_bias = math.exp(-dt / 5.0)
        self._heading_bias = min(
            0.22,
            max(
                -0.22,
                self._heading_bias * ou_bias
                + math.sqrt(max(0.0, 1.0 - ou_bias * ou_bias)) * 0.13 * float(rng.normal()),
            ),
        )

        dtheta_light = 0.0
        if self.protrusion_boost > 0.04:
            theta_light = math.atan2(float(self.stim_dir[1]), float(self.stim_dir[0])) + self._heading_bias
            dtheta_light = _wrap_angle(theta_light - self.polarity_angle)
            if abs(abs(dtheta_light) - math.pi) < 0.16:
                dtheta_light = (1.0 if self._shoulder_asym >= 0.0 else -1.0) * (math.pi - 0.18)
            omega_light = self._turn_responsiveness * self.protrusion_boost * (
                0.75 * math.sin(dtheta_light) + 0.48 * dtheta_light
            )
            self.polarity_angle = _wrap_angle(
                self.polarity_angle + (omega_light + 0.24 * self.turn_rate_ou) * dt
            )
        else:
            self.polarity_angle = _wrap_angle(self.polarity_angle + self.turn_rate_ou * dt)

        # Gentle Contact Inhibition of Locomotion (CIL)
        if self.contact_indent > 0.04:
            c_norm = math.hypot(float(self.contact_push[0]), float(self.contact_push[1]))
            if c_norm > 1e-6:
                away_ang = math.atan2(float(self.contact_push[1]), float(self.contact_push[0]))
                d_away = _wrap_angle(away_ang - self.polarity_angle)
                self.polarity_angle = _wrap_angle(
                    self.polarity_angle + 1.60 * self.contact_indent * math.sin(d_away) * dt
                )

        px = math.cos(self.polarity_angle)
        py = math.sin(self.polarity_angle)

        target_pol = min(
            1.0,
            max(
                0.40,
                0.60 + 0.32 * self.protrusion_boost - 0.16 * abs(math.sin(dtheta_light)) * self.protrusion_boost,
            ),
        )
        self.polarity_mag += (target_pol - self.polarity_mag) * (1.0 - math.exp(-dt / 0.55))

        # 3) Crawling propulsion (smooth, zero abrupt snap-lurch!)
        tx = float(self.tail_rel[0])
        ty = float(self.tail_rel[1])
        tail_len = math.hypot(tx, ty)
        nat_tail = self._natural_tail_reach * R
        stretch_ratio = min(
            1.1,
            max(0.0, (tail_len - nat_tail * 0.85) / max(1.0, self.tail_detach_len - nat_tail * 0.85)),
        )
        tension_drag = 1.0 - 0.18 * stretch_ratio
        snap_surge = 1.0 + 0.05 * self.tail_snap_progress
        crawl_pulse = 1.0 + 0.10 * math.sin(self.crawl_phase)

        mult = tension_drag * snap_surge * crawl_pulse
        auto_s = self._base_crawl_speed * (1.0 - 0.58 * self.protrusion_boost)
        stim_s = self._stim_crawl_speed * self.protrusion_boost
        tvx = (px * auto_s + float(self.stim_dir[0]) * stim_s) * mult + float(self.contact_push[0]) * 11.0
        tvy = (py * auto_s + float(self.stim_dir[1]) * stim_s) * mult + float(self.contact_push[1]) * 11.0

        vel_blend = 1.0 - math.exp(-dt / 0.22)
        self.vel[0] += (tvx - float(self.vel[0])) * vel_blend
        self.vel[1] += (tvy - float(self.vel[1])) * vel_blend

        dx = float(self.vel[0]) * dt
        dy = float(self.vel[1]) * dt
        wb = getattr(self, "_well_boundary", None)
        if wb is not None:
            nx_p = float(self.center[0]) + dx
            ny_p = float(self.center[1]) + dy
            cx_new, cy_new, hit, wnx, wny = wb.confine_points(
                nx_p, ny_p, margin=float(self.base_r) + 6.0
            )
            self.center[0] = float(np.clip(cx_new, self.base_r, self.width - self.base_r))
            self.center[1] = float(np.clip(cy_new, self.base_r, self.height - self.base_r))
            if hit:
                vn = float(self.vel[0]) * float(wnx) + float(self.vel[1]) * float(wny)
                if vn > 0.0:
                    self.vel[0] = float(self.vel[0]) - 2.0 * vn * float(wnx)
                    self.vel[1] = float(self.vel[1]) - 2.0 * vn * float(wny)
                inward_ang = math.atan2(-float(wny), -float(wnx))
                d_in = _wrap_angle(inward_ang - self.polarity_angle)
                self.polarity_angle = _wrap_angle(self.polarity_angle + 0.65 * d_in)
        else:
            self.center[0] = (float(self.center[0]) + dx) % self.width
            self.center[1] = (float(self.center[1]) + dy) % self.height

        # Track smooth actual migration heading (aligns passive rear tail directly behind motion)
        spd = math.hypot(float(self.vel[0]), float(self.vel[1]))
        if spd > 1.0:
            vx_h = float(self.vel[0]) / spd
            vy_h = float(self.vel[1]) / spd
            k_mig = 1.0 - math.exp(-dt / 0.45)
            mx = float(self._mig_dir[0]) + (vx_h - float(self._mig_dir[0])) * k_mig
            my = float(self._mig_dir[1]) + (vy_h - float(self._mig_dir[1])) * k_mig
            mn = math.hypot(mx, my)
            if mn > 1e-6:
                self._mig_dir[0] = mx / mn
                self._mig_dir[1] = my / mn

        # Smooth gradual nuclear reorientation (zero rigid snapping)
        d_nuc = _wrap_angle((self.polarity_angle + self.nuc_tilt) - self._nuc_angle)
        self._nuc_angle = _wrap_angle(self._nuc_angle + d_nuc * (1.0 - math.exp(-dt / 1.45)))

        # 4a) Non-swinging focal-adhesion remodeling for non-tail anchors:
        #     Existing focal adhesions stay passively pinned to the glass (-= disp);
        #     when the cell turns, misaligned protrusions retract INWARD smoothly along their
        #     own radial axis instead of swinging sideways like a rigid propeller blade!
        K = len(self._a_phi)
        tail_idx = self._tail_idx_anchor
        sc = self._spread_scale
        k_r_align = 1.0 - math.exp(-dt / 1.05)
        k_r_ret = 1.0 - math.exp(-dt / 0.55)
        for ak in range(K):
            if ak == tail_idx:
                continue
            ax = float(self._anchor_rel[ak, 0])
            ay = float(self._anchor_rel[ak, 1])
            # Leading lamellipodium anchors advance smoothly with front; lateral focal adhesions stay more pinned
            is_lead = bool(self._anchor_specs[ak]["is_leading"])
            pin_frac = 0.30 if is_lead else 0.78
            ax -= dx * pin_frac
            ay -= dy * pin_frac

            cur_r = math.hypot(ax, ay)
            cur_ang = math.atan2(ay, ax) if cur_r > 1e-5 else (self.polarity_angle + float(self._a_phi[ak]))
            tgt_ang = _wrap_angle(self.polarity_angle + float(self._a_phi[ak]))
            tgt_r = float(self._a_reach[ak]) * R
            d_ang = _wrap_angle(tgt_ang - cur_ang)
            cos_mis = math.cos(d_ang)

            if cos_mis >= 0.45:
                # Reasonably aligned: gentle viscous remodeling in radius & slow angle drift
                new_r = cur_r + (tgt_r - cur_r) * k_r_align
                k_a = 1.0 - math.exp(-dt / (1.35 if is_lead else 2.20))
                new_ang = _wrap_angle(cur_ang + d_ang * k_a)
            else:
                # Misaligned during a turn: retract smoothly INWARD first (NO wide sideways swing!)
                compact_r = max(0.68 * R, min(tgt_r, 0.92 * R * sc))
                new_r = cur_r + (compact_r - cur_r) * k_r_ret
                # Only rotate angle once retracted close to soma
                compact_w = min(1.0, max(0.06, (1.35 * R - cur_r) / max(1e-4, 0.65 * R)))
                k_a = 1.0 - math.exp(-dt * 1.45 * compact_w)
                new_ang = _wrap_angle(cur_ang + d_ang * k_a)

            new_r = min(max(new_r, 0.52 * R), max(2.85 * R * sc, tgt_r * 1.22))
            self._anchor_rel[ak, 0] = math.cos(new_ang) * new_r
            self._anchor_rel[ak, 1] = math.sin(new_ang) * new_r

        # 4b) Passive, migration-aligned dragging tail (ZERO sideways whip, ZERO jumping ahead!)
        #     While adhered, tail tip stays pinned on the glass (-= disp) so it passively forms
        #     straight behind the actual migration path; when detached, it retracts smoothly
        #     INWARD along its own existing vector without jumping or swinging!
        s = self.spindle_factor
        rear_x = -float(self._mig_dir[0])
        rear_y = -float(self._mig_dir[1])
        compact_tail_r = max(0.88 * R, min(nat_tail * 0.68, 1.12 * R * sc))

        if not self.tail_releasing:
            # Pure passive substrate pinning: soma moves forward, tail stays glued on glass!
            tx -= dx
            ty -= dy
            t_len = math.hypot(tx, ty)

            # Very gentle resting equilibrium ONLY when nearly stationary (never swings sideways!)
            if spd < 1.2 and t_len > 1e-6:
                rest_r = max(compact_tail_r, min(nat_tail, 1.65 * R * sc))
                new_l = t_len + (rest_r - t_len) * (1.0 - math.exp(-0.22 * dt))
                sc_l = new_l / t_len
                tx *= sc_l
                ty *= sc_l
                t_len = new_l

            # Check if tail is misaligned (sideways/ahead after a turn) or over-stretched or illuminated
            tail_ang = math.atan2(ty, tx) if t_len > 1e-4 else math.atan2(rear_y, rear_x)
            tail_lit = float(rac[_angle_to_idx(tail_ang)]) > 0.35
            dot_rear = ((tx * rear_x + ty * rear_y) / t_len) if t_len > 1e-5 else 1.0
            sideways_leftover = (spd > 2.0) and (dot_rear < 0.25) and (t_len > 1.08 * R)

            target_fiber = min(0.82, max(0.18, (t_len - compact_tail_r * 1.15) / max(1.0, 0.75 * R)))
            self.retraction_fiber_alpha += (target_fiber - self.retraction_fiber_alpha) * (
                1.0 - math.exp(-dt / 0.28)
            )
            if t_len > 1e-6:
                f_sc = 1.0 + 0.20 * self.retraction_fiber_alpha
                self.retraction_anchor_rel[0] = tx * f_sc
                self.retraction_anchor_rel[1] = ty * f_sc

            if t_len >= self.tail_detach_len or sideways_leftover or tail_lit:
                self.tail_releasing = True
                self.tail_snap_progress = 1.0
                self.retraction_anchor_rel[0] = tx
                self.retraction_anchor_rel[1] = ty
                self.retraction_fiber_alpha = 0.84 if not tail_lit else 0.22
        else:
            # Smooth viscoelastic retraction strictly INWARD along the tail's OWN vector (ZERO jump!)
            t_len = math.hypot(tx, ty)
            k_ret = 1.0 - math.exp(-dt / 0.42)
            if t_len > 1e-5:
                new_l = t_len + (compact_tail_r - t_len) * k_ret
                # Gently drift direction toward true rear (-mig_dir) ONLY once retracted short!
                ux_t = tx / t_len
                uy_t = ty / t_len
                short_w = min(1.0, max(0.0, (1.35 * R - t_len) / max(1e-4, 0.55 * R)))
                k_dir = (1.0 - math.exp(-dt / 0.35)) * short_w
                nx_t = ux_t + (rear_x - ux_t) * k_dir
                ny_t = uy_t + (rear_y - uy_t) * k_dir
                nn_t = math.hypot(nx_t, ny_t)
                if nn_t > 1e-6:
                    tx = (nx_t / nn_t) * new_l
                    ty = (ny_t / nn_t) * new_l
                else:
                    tx = rear_x * new_l
                    ty = rear_y * new_l
            else:
                tx = rear_x * compact_tail_r
                ty = rear_y * compact_tail_r

            self.tail_snap_progress *= math.exp(-dt / 0.45)
            self.retraction_anchor_rel[0] -= dx
            self.retraction_anchor_rel[1] -= dy
            self.retraction_fiber_alpha *= math.exp(-dt / 0.55)

            t_len = math.hypot(tx, ty)
            dot_rear = ((tx * rear_x + ty * rear_y) / t_len) if t_len > 1e-5 else 1.0
            if t_len <= compact_tail_r * 1.14 and (dot_rear > 0.65 or spd < 1.5):
                self.tail_releasing = False
                self.tail_detach_len = R * float(
                    max(compact_tail_r / R + 0.55, rng.uniform(1.85, 2.35) * sc + 0.35 * s)
                )

        t_len = math.hypot(tx, ty)
        min_tail = max(0.76 * R, compact_tail_r * 0.85)
        max_tail = max(2.65 * R * sc, self.tail_detach_len * 1.08)
        if t_len < min_tail:
            if t_len > 1e-6:
                sc_t = min_tail / t_len
                tx *= sc_t
                ty *= sc_t
            else:
                tx = rear_x * compact_tail_r
                ty = rear_y * compact_tail_r
        elif t_len > max_tail:
            sc_t = max_tail / t_len
            tx *= sc_t
            ty *= sc_t
        self.tail_rel[0] = tx
        self.tail_rel[1] = ty
        self._anchor_rel[tail_idx, 0] = tx
        self._anchor_rel[tail_idx, 1] = ty

        # 5) Substrate-anchored contractile stress-fiber turnover (ZERO gliding on glass!)
        #    Existing stress fibers stay pinned to their focal adhesions on the glass (-= disp),
        #    slowly shorten under slight myosin contractility, disassemble rapidly once left
        #    behind by migration, and continuously nucleate fresh bundles at current adhesions!
        self._sf_p0[:, 0] -= dx
        self._sf_p0[:, 1] -= dy
        self._sf_p1[:, 0] -= dx
        self._sf_p1[:, 1] -= dy
        # Very gentle myosin-II contractile tension shortening along fiber axis (endpoints stay
        # virtually rock-solid pinned to their focal adhesions on the glass until disassembly!)
        sf_vec = self._sf_p1 - self._sf_p0
        c_pull = 0.006 * dt
        self._sf_p0 += sf_vec * c_pull
        self._sf_p1 -= sf_vec * c_pull

        # Accelerate disassembly when endpoints are left behind by the moving cell
        r_lim = max(self._max_reach_px * 1.06, float(np.max(np.hypot(self._anchor_rel[:, 0], self._anchor_rel[:, 1]))) * 1.04)
        r0_sq = self._sf_p0[:, 0] ** 2 + self._sf_p0[:, 1] ** 2
        r1_sq = self._sf_p1[:, 0] ** 2 + self._sf_p1[:, 1] ** 2
        mid_x = 0.5 * (self._sf_p0[:, 0] + self._sf_p1[:, 0])
        mid_y = 0.5 * (self._sf_p0[:, 1] + self._sf_p1[:, 1])
        rm_sq = mid_x * mid_x + mid_y * mid_y
        left_behind = (r0_sq > r_lim * r_lim) | (r1_sq > r_lim * r_lim) | (rm_sq > (0.76 * r_lim) ** 2)
        # Migration speed also increases physiological focal-adhesion turnover rate
        turn_boost = 1.0 + 0.08 * min(spd, 14.0)
        age_rate = np.where(left_behind, 3.6, turn_boost)
        self._sf_age += dt * age_rate

        dead = np.flatnonzero(self._sf_age >= self._sf_life)
        if len(dead) > 0:
            self._spawn_stress_fibers(dead, initial=False)

        # 6) Live independent Ornstein-Uhlenbeck Brownian organelle motion (zero static cytosol!)
        g_dec = math.exp(-dt / 0.55)
        g_sig = math.sqrt(max(0.0, 1.0 - g_dec * g_dec)) * 0.14
        self._gran_vel = self._gran_vel * g_dec + rng.normal(0.0, g_sig, size=self._gran_vel.shape)
        self._gran_off += self._gran_vel * dt
        # Soft harmonic tether keeping organelles inside their perinuclear zone
        self._gran_off *= math.exp(-dt / 1.25)
        np.clip(self._gran_off, -0.14, 0.14, out=self._gran_off)

        # 7) Advance continuous biological clocks & ruffling oscillators
        self.morph_time += dt
        ruffle_rate = 1.0 + 0.75 * peak_rac + 0.20 * self.tail_snap_progress
        self.crawl_phase = (self.crawl_phase + (2.2 + 0.8 * self.protrusion_boost) * dt) % (2.0 * math.pi)
        self.ruffle_phases = (self.ruffle_phases + self._ruffle_omegas * ruffle_rate * dt) % (2.0 * math.pi)

        c_decay = math.exp(-dt / 0.22)
        self.contact_push *= c_decay
        self.contact_indent *= c_decay

    def update_behavior(self, dt: float) -> None:
        """Called by ScatteredCellSim.step()."""
        self.step_fibroblast(dt)

    # ── Soft Soma Collision & Contact Inhibition ────────────────────────

    def check_collision(self, other: CellBase) -> bool:
        """Soft elastic soma-to-soma collision preventing ghost soma overlaps."""
        dvec = other.center - self.center
        dvec[0] -= self.width * round(dvec[0] / self.width)
        dvec[1] -= self.height * round(dvec[1] / self.height)
        dist = float(math.hypot(dvec[0], dvec[1]))
        if dist < 1e-6:
            return False

        r_sum = 1.32 * (self.base_r + other.base_r)
        if dist >= r_sum:
            return False

        n = dvec / dist
        overlap = r_sum - dist

        core_sum = 1.08 * (self.base_r + other.base_r)
        if dist < core_sum:
            core_ov = core_sum - dist
            shift = 0.42 * core_ov * n
            self.center[0] = (self.center[0] - shift[0]) % self.width
            self.center[1] = (self.center[1] - shift[1]) % self.height
            other.center[0] = (other.center[0] + shift[0]) % other.width
            other.center[1] = (other.center[1] + shift[1]) % other.height

        strength = min(1.0, max(0.0, overlap / (0.55 * self.base_r)))
        self.contact_push -= n * (0.52 * strength)
        self.contact_indent = max(self.contact_indent, strength)
        self.contact_dir = n.copy()

        if isinstance(other, OptogeneticCell):
            other.contact_push += n * (0.52 * strength)
            other.contact_indent = max(other.contact_indent, strength)
            other.contact_dir = -n
        return True

    def _sync_legacy_radii(self) -> None:
        """Keep legacy 24-element radial array synced for SpatialGrid & API compat."""
        self.r = self._curr_r[::3].copy()

    # ── Local-Frame Geometry Builder (Cached per Version & Mode) ────────

    def _get_local_geometry(self, mode: int) -> Dict[str, object]:
        """Compute center-relative world-unit fibroblast anatomy (cached per version)."""
        if self._local_cache_ver != self._geom_version:
            self._local_cache.clear()
            self._local_cache_ver = self._geom_version

        cached = self._local_cache.get(mode)
        if cached is not None:
            return cached

        R = self.base_r
        s = self.spindle_factor

        # Fast-path DAPI mode=1: skips boundary completely!
        if mode == 1:
            ncent, np_hat, nq_hat, n_maj, n_min = self._compute_nucleus_frame()
            nm_h = self._nuc_mod
            nucleus = (
                ncent[None, :]
                + (n_maj * nm_h * _COS_NUC)[:, None] * np_hat[None, :]
                + (n_min * nm_h * _SIN_NUC)[:, None] * nq_hat[None, :]
            )
            nucleoli = [
                (
                    float(ncent[0] + nu * n_maj * np_hat[0] + nv_n * n_min * nq_hat[0]),
                    float(ncent[1] + nu * n_maj * np_hat[1] + nv_n * n_min * nq_hat[1]),
                    nrf * n_min,
                    nasp,
                    nang,
                    ndk,
                )
                for nu, nv_n, nrf, nasp, nang, ndk in self.nucleoli_local
            ]
            chromocenters = [
                (
                    float(ncent[0] + cu * n_maj * np_hat[0] + cv * n_min * nq_hat[0]),
                    float(ncent[1] + cu * n_maj * np_hat[1] + cv * n_min * nq_hat[1]),
                    crf * n_min,
                    cstr,
                )
                for cu, cv, crf, cstr in self._chromocenters
            ]
            out1: Dict[str, object] = {
                "nucleus": nucleus,
                "ncent": ncent,
                "nucleoli": nucleoli,
                "chromocenters": chromocenters,
                "morph_time": float(self.morph_time),
            }
            self._local_cache[1] = out1
            return out1

        cos_p = math.cos(self.polarity_angle)
        sin_p = math.sin(self.polarity_angle)
        p = np.array([cos_p, sin_p], dtype=np.float64)
        q = np.array([-sin_p, cos_p], dtype=np.float64)

        poly = self._compute_boundary_2d()
        ncent = poly["ncent"]  # type: ignore[assignment]
        np_hat = poly["np_hat"]  # type: ignore[assignment]
        nq_hat = poly["nq_hat"]  # type: ignore[assignment]
        n_maj = float(poly["n_maj"])  # type: ignore[arg-type]
        n_min = float(poly["n_min"])  # type: ignore[arg-type]
        body: np.ndarray = poly["body"]  # type: ignore[assignment]
        soma: np.ndarray = poly["soma"]  # type: ignore[assignment]
        out_nrm: np.ndarray = poly["out_nrm"]  # type: ignore[assignment]
        v_angs: np.ndarray = poly["v_angs"]  # type: ignore[assignment]
        lam_act: np.ndarray = poly["lam_act"]  # type: ignore[assignment]
        rac_v: np.ndarray = poly["rac_v"]  # type: ignore[assignment]
        conc_act: np.ndarray = poly["conc_act"]  # type: ignore[assignment]
        anchor_pos: np.ndarray = poly["anchor_pos"]  # type: ignore[assignment]
        sharp_s: np.ndarray = poly["sharp_s"]  # type: ignore[assignment]
        has_fa_s: np.ndarray = poly["has_fa_s"]  # type: ignore[assignment]
        orig_to_sorted: np.ndarray = poly["orig_to_sorted"]  # type: ignore[assignment]
        tail_sorted: int = int(poly["tail_sorted"])  # type: ignore[arg-type]
        K: int = int(poly["K"])  # type: ignore[arg-type]
        n_tot = len(body)

        nm_h = self._nuc_mod
        nucleus = (
            ncent[None, :]
            + (n_maj * nm_h * _COS_NUC)[:, None] * np_hat[None, :]
            + (n_min * nm_h * _SIN_NUC)[:, None] * nq_hat[None, :]
        )
        nucleoli = [
            (
                float(ncent[0] + nu * n_maj * np_hat[0] + nv_n * n_min * nq_hat[0]),
                float(ncent[1] + nu * n_maj * np_hat[1] + nv_n * n_min * nq_hat[1]),
                nrf * n_min,
                nasp,
                nang,
                ndk,
            )
            for nu, nv_n, nrf, nasp, nang, ndk in self.nucleoli_local
        ]

        lam_arcs = _extract_active_arcs_var(body, lam_act, threshold=0.28, min_len=4)

        # Curved translucent membrane-ruffle folds right behind scalloped leading edges
        ph = self.ruffle_phases
        lam_gap = body - soma
        ruf1_ring = soma + 0.64 * lam_gap - (0.025 * R * np.sin(6.0 * v_angs + ph[0]))[:, None] * out_nrm
        ruf2_ring = soma + 0.34 * lam_gap + (0.018 * R * np.cos(8.0 * v_angs + ph[1]))[:, None] * out_nrm
        ruffle_arcs = _extract_active_arcs_var(
            ruf1_ring,
            np.maximum(rac_v, 0.78 * lam_act - 0.12),
            threshold=0.26,
            min_len=4,
        )
        ruffle_arcs_inner = _extract_active_arcs_var(
            ruf2_ring,
            np.maximum(rac_v * 0.85, 0.70 * lam_act - 0.16),
            threshold=0.30,
            min_len=4,
        )

        # Authentic delicate branching trailing retraction fibers (long wispy threads + occasional Y-forks!)
        tail_vec = self.tail_rel
        tail_len = math.hypot(float(tail_vec[0]), float(tail_vec[1]))
        b = (tail_vec / tail_len) if tail_len > 1e-6 else (-p)
        tail_tip = tail_vec

        # Smooth 7-point curved retraction fiber splines (ZERO kinked wire coat-hangers!)
        retract_fibers: List[Tuple[np.ndarray, float]] = []
        if self.retraction_fiber_alpha > 0.14:
            anc = self.retraction_anchor_rel
            to_anc = anc - tail_tip
            anc_dist = math.hypot(float(to_anc[0]), float(to_anc[1]))
            base_dir = (to_anc / anc_dist) if anc_dist > 1.5 else b
            base_ang = math.atan2(float(base_dir[1]), float(base_dir[0]))
            n_fib = 1 if self.retraction_fiber_alpha < 0.45 else (2 if self.retraction_fiber_alpha < 0.75 else 3)
            for fi in range(n_fib):
                fa = base_ang + (0.0 if fi == 0 else float(self._retract_angles[fi]))
                flen = min(max(anc_dist * 0.78, float(self._retract_lengths[fi]) * R), 1.05 * R) * (1.0 if fi == 0 else 0.62)
                ca, sa = math.cos(fa), math.sin(fa)
                bv = float(self._retract_bend[fi]) * flen
                sx, sy = float(tail_tip[0]), float(tail_tip[1])
                mx = sx + ca * 0.50 * flen - sa * bv
                my = sy + sa * 0.50 * flen + ca * bv
                ex = sx + ca * flen - sa * 0.45 * bv
                ey = sy + sa * flen + ca * 0.45 * bv
                al = float(self.retraction_fiber_alpha * (0.74 if fi == 0 else 0.42))
                retract_fibers.append((_smooth_spline((sx, sy), (mx, my), (ex, ey)), al))
                if bool(self._retract_has_fork[fi]) and flen > 0.42 * R:
                    tf = float(self._retract_fork_t[fi])
                    fx0 = (1.0 - tf) ** 2 * sx + 2.0 * (1.0 - tf) * tf * mx + tf * tf * ex
                    fy0 = (1.0 - tf) ** 2 * sy + 2.0 * (1.0 - tf) * tf * my + tf * tf * ey
                    fa2 = fa + float(self._retract_fork_ang[fi])
                    fl2 = flen * 0.38
                    fmx = fx0 + math.cos(fa2) * 0.5 * fl2 - math.sin(fa2) * 0.14 * fl2
                    fmy = fy0 + math.sin(fa2) * 0.5 * fl2 + math.cos(fa2) * 0.14 * fl2
                    retract_fibers.append(
                        (_smooth_spline((fx0, fy0), (fmx, fmy), (fx0 + math.cos(fa2) * fl2, fy0 + math.sin(fa2) * fl2)), al * 0.58)
                    )

        # Smooth 7-point curved wispy tip extensions & feathery scalloped micro-spikes (ZERO coat-hangers!)
        filopodia: List[Tuple[np.ndarray, float]] = []
        for i in range(K):
            if not has_fa_s[i] or i == tail_sorted:
                continue
            slot = i % 12
            if not self._tip_has_hair[slot]:
                continue
            tip_p = anchor_pos[i]
            vx = float(tip_p[0] - ncent[0])
            vy = float(tip_p[1] - ncent[1])
            vl = max(math.hypot(vx, vy), 1e-4)
            ux, uy = vx / vl, vy / vl
            fa = math.atan2(uy, ux) + float(self._tip_hair_angle[slot])
            flen = float(self._tip_hair_len[slot]) * 0.78 * R
            ca, sa = math.cos(fa), math.sin(fa)
            bv = float(self._tip_hair_bend[slot]) * flen
            tx0, ty0 = float(tip_p[0]), float(tip_p[1])
            mx = tx0 + ca * 0.52 * flen - sa * bv
            my = ty0 + sa * 0.52 * flen + ca * bv
            ex = tx0 + ca * flen - sa * 0.52 * bv
            ey = ty0 + sa * flen + ca * 0.52 * bv
            filopodia.append(
                (_smooth_spline((tx0 - ux * 0.03 * R, ty0 - uy * 0.03 * R), (mx, my), (ex, ey)), 0.58)
            )
            if bool(self._tip_hair_fork[slot]) and flen > 0.32 * R:
                fa2 = fa + float(self._tip_fork_sign[slot]) * 0.40
                fl2 = flen * 0.36
                fmx = mx + math.cos(fa2) * 0.5 * fl2
                fmy = my + math.sin(fa2) * 0.5 * fl2
                filopodia.append(
                    (_smooth_spline((mx, my), (fmx, fmy), (mx + math.cos(fa2) * fl2, my + math.sin(fa2) * fl2)), 0.40)
                )

        # Delicate tiny feathery micro-spikes tucked along active scalloped leading margins
        for fk in range(len(self._filo_t)):
            idx_f = int(self._filo_t[fk] * n_tot) % n_tot
            act_f = float(lam_act[idx_f])
            if act_f > 0.32:
                pulse = 0.72 + 0.28 * math.sin(self.crawl_phase * 1.3 + float(self._filo_phases[fk]))
                flen = min(0.13 * R, float(self._filo_lens[fk]) * 0.40 * R * pulse * (0.78 + 0.55 * float(rac_v[idx_f])))
                ux = float(out_nrm[idx_f, 0])
                uy = float(out_nrm[idx_f, 1])
                tilt = float(self._filo_bends[fk]) * 2.0
                tx = ux - uy * tilt
                ty = uy + ux * tilt
                tn = max(math.hypot(tx, ty), 1e-6)
                tx /= tn
                ty /= tn
                bx0 = float(body[idx_f, 0])
                by0 = float(body[idx_f, 1])
                bv = float(self._filo_bends[fk]) * 0.35 * flen
                filopodia.append(
                    (
                        _smooth_spline(
                            (bx0 - ux * 0.03 * R, by0 - uy * 0.03 * R),
                            (bx0 + tx * 0.52 * flen - ty * bv, by0 + ty * 0.52 * flen + tx * bv),
                            (bx0 + tx * flen, by0 + ty * flen),
                        ),
                        float(0.32 + 0.38 * act_f),
                    )
                )

        # Radial fine actin micro-ribs crossing the lamella zone (used in BOTH phase & F-actin!)
        radial_ribs: List[Tuple[np.ndarray, np.ndarray]] = []
        gap_len = np.hypot(lam_gap[:, 0], lam_gap[:, 1])
        stride = max(2, n_tot // 34)
        for k in range(0, n_tot, stride):
            if lam_act[k] > 0.30 and gap_len[k] > 0.12 * R:
                p_in = soma[k] + 0.08 * lam_gap[k]
                p_out = body[k] - 0.04 * lam_gap[k]
                if math.hypot(float(p_out[0] - p_in[0]), float(p_out[1] - p_in[1])) > 1.4:
                    radial_ribs.append((p_in, p_out))

        # ── Mode 2 (Substrate-Anchored Dynamic F-Actin Stress Fibers) ───
        if mode == 2:
            # Render the persistent world-anchored stress-fiber pool with smooth
            # assembly (ramp-up) and disassembly (ramp-down) opacity lifecycle!
            p_start = self._sf_p0
            p_end = self._sf_p1
            chord = p_end - p_start
            c_len = np.maximum(np.hypot(chord[:, 0], chord[:, 1]), 1e-4)
            c_perp = np.column_stack([-chord[:, 1] / c_len, chord[:, 0] / c_len])

            mid = 0.46 * p_start + 0.46 * p_end + 0.08 * ncent[None, :]
            rel_m = mid - ncent[None, :]
            dist_m = np.hypot(rel_m[:, 0], rel_m[:, 1])
            clear_n = n_min * (0.96 + 0.28 * np.abs(self._sf_oa))
            need_push = dist_m < clear_n
            if np.any(need_push):
                pdir = np.where(
                    (dist_m > 1e-3)[:, None],
                    rel_m / np.maximum(dist_m, 1e-3)[:, None],
                    self._sf_ds[:, None] * c_perp,
                )
                mid[need_push] += pdir[need_push] * ((clear_n[need_push] - dist_m[need_push]) * 0.80)[:, None]
            mid += (self._sf_bow * 0.46 * R)[:, None] * c_perp

            stress_curves_arr = _SF_B0 * p_start[:, None, :] + _SF_B1 * mid[:, None, :] + _SF_B2 * p_end[:, None, :]

            # Smooth assembly -> mature hold -> disassembly opacity envelope
            u_age = np.clip(self._sf_age / np.maximum(self._sf_life, 1e-4), 0.0, 1.0)
            env_up = np.sin(0.5 * math.pi * np.clip(u_age / 0.26, 0.0, 1.0)) ** 1.35
            env_dn = np.sin(0.5 * math.pi * np.clip((1.0 - u_age) / 0.34, 0.0, 1.0)) ** 1.35
            sf_env = np.minimum(env_up, env_dn)
            stress_weights_arr = self._sf_w * sf_env

            # 2-4 crisp faint apical actin-cap filaments sweeping gracefully over the nuclear dome
            cap_p0 = ncent[None, :] - (1.40 * n_maj) * np_hat[None, :] + (self._cap_off * n_min)[:, None] * nq_hat[None, :]
            cap_p1 = ncent[None, :] + (1.40 * n_maj) * np_hat[None, :] + (self._cap_off * n_min)[:, None] * nq_hat[None, :]
            cap_mid = ncent[None, :] + ((self._cap_off + self._cap_bow) * n_min)[:, None] * nq_hat[None, :]
            dorsal_cap_arr = _SF_B0 * cap_p0[:, None, :] + _SF_B1 * cap_mid[:, None, :] + _SF_B2 * cap_p1[:, None, :]

            # Subtle substrate-pinned focal-adhesion streaks at the strongest active fiber endpoints
            fa_list = []
            top_idx = np.flatnonzero(stress_weights_arr > 0.38)
            if len(top_idx) > 0:
                if len(top_idx) > 10:
                    top_idx = top_idx[np.argsort(-stress_weights_arr[top_idx])[:10]]
                for fi_k in top_idx:
                    d_vec = p_end[fi_k] - p_start[fi_k]
                    dl = max(math.hypot(float(d_vec[0]), float(d_vec[1])), 1e-4)
                    ux_f = float(d_vec[0]) / dl
                    uy_f = float(d_vec[1]) / dl
                    fa_len = 0.22 * R
                    fa_list.append(np.array([p_start[fi_k], [p_start[fi_k, 0] + ux_f * fa_len, p_start[fi_k, 1] + uy_f * fa_len]], dtype=np.float64))
                    fa_list.append(np.array([p_end[fi_k], [p_end[fi_k, 0] - ux_f * fa_len, p_end[fi_k, 1] - uy_f * fa_len]], dtype=np.float64))
            fa_arr = np.stack(fa_list, axis=0) if fa_list else np.empty((0, 2, 2), dtype=np.float64)

            concave_arcs = _extract_active_arcs_var(body, conc_act, threshold=0.40, min_len=4)

            # Single subtle soft curved dorsal arc (ZERO concentric onion-ring banding!)
            transverse_arcs: List[Tuple[np.ndarray, float]] = []
            if self.morphotype != "spindle" or self.protrusion_boost > 0.20:
                for k_tr in range(len(self._tr_fracs)):
                    frac_a = float(self._tr_fracs[k_tr])
                    ph_a = float(self._tr_phases[k_tr])
                    wobble = 0.018 * np.sin(2.0 * v_angs + ph_a)
                    f_ring = np.clip(frac_a + wobble, 0.10, 0.82)[:, None]
                    ring_a = soma + f_ring * lam_gap
                    for seg_pts, seg_w in _extract_active_arcs_var(ring_a, lam_act, threshold=0.36, min_len=5):
                        w_tr = seg_w * (0.42 + 0.45 * math.sin(math.pi * frac_a))
                        transverse_arcs.append((seg_pts, w_tr))

            out2: Dict[str, object] = {
                "body": body,
                "soma": soma,
                "lam_arcs": lam_arcs,
                "ruffle_arcs": ruffle_arcs,
                "concave_arcs": concave_arcs,
                "transverse_arcs": transverse_arcs,
                "radial_ribs": radial_ribs,
                "nucleus": nucleus,
                "ncent": ncent,
                "stress_curves_arr": stress_curves_arr,
                "stress_weights_arr": stress_weights_arr,
                "dorsal_cap_arr": dorsal_cap_arr,
                "dorsal_cap_w": self._cap_w,
                "fa_arr": fa_arr,
                "retract_fibers": retract_fibers,
                "filopodia": filopodia,
                "protrusion": float(self.protrusion_boost),
                "spindle": s,
                "angle": float(self.polarity_angle),
                "morph_time": float(self.morph_time),
            }
            self._local_cache[2] = out2
            return out2

        # ── Mode 0 (Zernike Phase-Contrast) Specific Features ───────────
        d_maj = n_maj * 1.44
        d_min = n_min * (1.42 if self.morphotype != "spindle" else 1.22)
        dome = (
            (ncent + 0.03 * R * p)[None, :]
            + (d_maj * _COS_NUC)[:, None] * np_hat[None, :]
            + (d_min * _SIN_NUC)[:, None] * nq_hat[None, :]
        )
        # Asymmetric organelle cloud polygon (shifted toward centrosome/Golgi pole -> fades unevenly!)
        pole_dir = math.cos(self._org_pole_angle) * p + math.sin(self._org_pole_angle) * q
        org_center = ncent + (0.28 * n_maj) * pole_dir
        org_cloud = (
            org_center[None, :]
            + (n_maj * 1.85 * _COS_NUC)[:, None] * np_hat[None, :]
            + (n_min * 1.72 * _SIN_NUC)[:, None] * nq_hat[None, :]
        )

        # Gently writhing mitochondrial strands + independent live Brownian perinuclear vesicles
        ms = self._mito_strands
        m_wob = 0.035 * np.sin(self.morph_time * 1.4 + self._mito_phases)
        m_p0 = ((ms[:, 0:1] + m_wob[:, None] * 0.5) * R) * p[None, :] + (ms[:, 1:2] * R) * q[None, :]
        m_pm = (ms[:, 2:3] * R) * p[None, :] + ((ms[:, 3:4] + m_wob[:, None]) * R) * q[None, :]
        m_p1 = ((ms[:, 4:5] - m_wob[:, None] * 0.5) * R) * p[None, :] + (ms[:, 5:6] * R) * q[None, :]
        mito_curves = _MITO_B0 * m_p0[:, None, :] + _MITO_B1 * m_pm[:, None, :] + _MITO_B2 * m_p1[:, None, :]

        g = self.perinuclear_granules
        shimmer_u = self._gran_off[:, 0] + 0.018 * np.sin(self.morph_time * 1.6 + g[:, 3])
        shimmer_v = self._gran_off[:, 1] + 0.018 * np.cos(self.morph_time * 1.5 + g[:, 3] * 1.6)
        gu = (g[:, 0] + shimmer_u) * R
        gv = (g[:, 1] + shimmer_v) * R
        gx = gu * p[0] + gv * q[0]
        gy = gu * p[1] + gv * q[1]
        granules = np.column_stack([gx, gy, g[:, 2] * g[:, 4]])

        out0: Dict[str, object] = {
            "body": body,
            "soma": soma,
            "dome": dome,
            "org_cloud": org_cloud,
            "lam_arcs": lam_arcs,
            "ruffle_arcs": ruffle_arcs,
            "ruffle_arcs_inner": ruffle_arcs_inner,
            "radial_ribs": radial_ribs,
            "nucleus": nucleus,
            "ncent": ncent,
            "nucleoli": nucleoli,
            "granules": granules,
            "mito_curves": mito_curves,
            "mito_strengths": ms[:, 6],
            "retract_fibers": retract_fibers,
            "filopodia": filopodia,
            "spindle": s,
            "angle": float(self.polarity_angle),
            "morph_time": float(self.morph_time),
        }
        self._local_cache[0] = out0
        return out0

    # ── Co-Registered Screen-Space Geometry Builder ─────────────────────

    def build_fibroblast_geometry(
        self,
        camera_offset: Tuple[float, float] = (0.0, 0.0),
        scale: float = 1.0,
        viewport_center: Tuple[float, float] = (256.0, 256.0),
        world_shift: Tuple[float, float] = (0.0, 0.0),
        mode: int = 0,
    ) -> Dict[str, object]:
        """Transform cached center-relative fibroblast anatomy into screen pixels."""
        ox, oy = float(camera_offset[0]), float(camera_offset[1])
        vcx, vcy = float(viewport_center[0]), float(viewport_center[1])
        wx = float(self.center[0]) + float(world_shift[0])
        wy = float(self.center[1]) + float(world_shift[1])

        if scale == 1.0:
            C = np.array([wx - ox, wy - oy], dtype=np.float64)
        else:
            cam_cx = ox + vcx
            cam_cy = oy + vcy
            C = np.array(
                [(wx - cam_cx) * scale + vcx, (wy - cam_cy) * scale + vcy],
                dtype=np.float64,
            )

        loc = self._get_local_geometry(mode)
        sc = float(scale)

        if sc == 1.0:
            def _xform(arr: np.ndarray) -> np.ndarray:
                return arr + C
        else:
            def _xform(arr: np.ndarray) -> np.ndarray:
                return arr * sc + C

        ncent = _xform(loc["ncent"])  # type: ignore[arg-type]
        nucleus = _xform(loc["nucleus"])  # type: ignore[arg-type]

        if mode == 1:
            ncls = [
                (float(C[0] + nx * sc), float(C[1] + ny * sc), max(0.75, nr * sc), float(nasp), float(nang), float(ndk))
                for nx, ny, nr, nasp, nang, ndk in loc["nucleoli"]  # type: ignore[union-attr]
            ]
            # Crisp pinpoint chromocenters (NEVER blown up into big blobs at 20x!)
            ccs = [
                (float(C[0] + cx_c * sc), float(C[1] + cy_c * sc), max(0.55, min(1.35, cr * min(sc, 1.30))), float(cstr))
                for cx_c, cy_c, cr, cstr in loc["chromocenters"]  # type: ignore[union-attr]
            ]
            return {
                "nucleus": nucleus,
                "ncent": ncent,
                "nucleoli": ncls,
                "chromocenters": ccs,
                "morph_time": loc["morph_time"],
            }

        body = _xform(loc["body"])  # type: ignore[arg-type]
        lam_arcs = [(_xform(pts), w) for pts, w in loc["lam_arcs"]]  # type: ignore[union-attr]
        ruffle_arcs = [(_xform(pts), w) for pts, w in loc["ruffle_arcs"]]  # type: ignore[union-attr]
        retract_fibers = [(_xform(pts), a) for pts, a in loc["retract_fibers"]]  # type: ignore[union-attr]
        filopodia = [(_xform(pts), a) for pts, a in loc["filopodia"]]  # type: ignore[union-attr]
        ribs = [
            (
                (float(p0[0] * sc + C[0]), float(p0[1] * sc + C[1])),
                (float(p1[0] * sc + C[0]), float(p1[1] * sc + C[1])),
            )
            for p0, p1 in loc["radial_ribs"]  # type: ignore[union-attr]
        ]

        if mode == 2:
            sc_loc: np.ndarray = loc["stress_curves_arr"]  # type: ignore[assignment]
            cap_loc: np.ndarray = loc["dorsal_cap_arr"]  # type: ignore[assignment]
            fa_loc: np.ndarray = loc["fa_arr"]  # type: ignore[assignment]
            return {
                "body": body,
                "soma": _xform(loc["soma"]),  # type: ignore[arg-type]
                "lam_arcs": lam_arcs,
                "ruffle_arcs": ruffle_arcs,
                "concave_arcs": [(_xform(pts), w) for pts, w in loc["concave_arcs"]],  # type: ignore[union-attr]
                "transverse_arcs": [(_xform(pts), w) for pts, w in loc["transverse_arcs"]],  # type: ignore[union-attr]
                "radial_ribs": ribs,
                "nucleus": nucleus,
                "ncent": ncent,
                "stress_curves_arr": sc_loc * sc + C[None, None, :] if sc != 1.0 else sc_loc + C[None, None, :],
                "stress_weights_arr": loc["stress_weights_arr"],
                "dorsal_cap_arr": cap_loc * sc + C[None, None, :] if sc != 1.0 else cap_loc + C[None, None, :],
                "dorsal_cap_w": loc["dorsal_cap_w"],
                "fa_arr": fa_loc * sc + C[None, None, :] if (sc != 1.0 and len(fa_loc)) else (fa_loc + C[None, None, :] if len(fa_loc) else fa_loc),
                "retract_fibers": retract_fibers,
                "filopodia": filopodia,
                "protrusion": loc["protrusion"],
                "spindle": loc["spindle"],
                "angle": loc["angle"],
                "morph_time": loc["morph_time"],
            }

        # Mode 0 (Phase-Contrast)
        g_loc: np.ndarray = loc["granules"]  # type: ignore[assignment]
        granules = np.empty_like(g_loc)
        granules[:, 0] = g_loc[:, 0] * sc + C[0]
        granules[:, 1] = g_loc[:, 1] * sc + C[1]
        granules[:, 2] = g_loc[:, 2]

        m_loc: np.ndarray = loc["mito_curves"]  # type: ignore[assignment]
        mito_curves = m_loc * sc + C[None, None, :] if sc != 1.0 else m_loc + C[None, None, :]

        ncls0 = [
            (float(C[0] + nx * sc), float(C[1] + ny * sc), max(0.75, nr * sc), float(nasp), float(nang), float(ndk))
            for nx, ny, nr, nasp, nang, ndk in loc["nucleoli"]  # type: ignore[union-attr]
        ]

        return {
            "body": body,
            "soma": _xform(loc["soma"]),  # type: ignore[arg-type]
            "dome": _xform(loc["dome"]),  # type: ignore[arg-type]
            "org_cloud": _xform(loc["org_cloud"]),  # type: ignore[arg-type]
            "lam_arcs": lam_arcs,
            "ruffle_arcs": ruffle_arcs,
            "ruffle_arcs_inner": [(_xform(pts), w) for pts, w in loc["ruffle_arcs_inner"]],  # type: ignore[union-attr]
            "radial_ribs": ribs,
            "nucleus": nucleus,
            "ncent": ncent,
            "nucleoli": ncls0,
            "granules": granules,
            "mito_curves": mito_curves,
            "mito_strengths": loc["mito_strengths"],
            "retract_fibers": retract_fibers,
            "filopodia": filopodia,
            "spindle": loc["spindle"],
            "angle": loc["angle"],
            "morph_time": loc["morph_time"],
        }
