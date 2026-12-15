"""Optogenetic migrating fibroblast module (PA-Rac1 spatially local protrusion).

Models adherent mesenchymal / fibroblast cells with:
  - Natural, moderately spread adherent fibroblast morphology (diverse
    moderately spread polygonal/teardrop fibroblasts and elongated fusiform
    spindle cells — calm and well-proportioned when unstimulated).
  - True spatially local PA-Rac1 optogenetic activation: a 72-sector periodic
    cortical activation profile ``local_rac1[k]`` sampled directly at the
    cell's actual membrane perimeter inside the SLM illumination mask.
  - Strictly localized, restrained (~25-40%) leading-edge lamellipodium
    protrusion, ruffling, and Arp2/3 cortical actin enrichment ONLY in the
    membrane sectors touched by the SLM light, with smooth angular diffusion
    and dark reversion.
  - Net local Rac1 protrusion forces smoothly pull the soma toward the light
    and reorient cell polarity, ovoid nucleus, Golgi, and tethered trailing
    uropod tail with stick-slip retraction and ultra-fine retraction fibers.
  - Soft soma-to-soma collision and Contact Inhibition of Locomotion (CIL).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

from virtual_microscope.sims.cell.cell import CellBase

# Periodic world-angle perimeter grid (72 vertices = 5 deg resolution, guaranteed fold-free)
N_ANG = 72
_THETA = np.linspace(0.0, 2.0 * math.pi, N_ANG, endpoint=False, dtype=np.float64)
_COS_TH = np.cos(_THETA)
_SIN_TH = np.sin(_THETA)

# Smooth ovoid nucleus angular grid
_N_NUC = 28
_ANG_NUC = np.linspace(0.0, 2.0 * math.pi, _N_NUC, endpoint=False, dtype=np.float64)
_COS_NUC = np.cos(_ANG_NUC)
_SIN_NUC = np.sin(_ANG_NUC)

# Curved ventral stress fiber quadratic Bezier grid
_T_SF = np.linspace(0.0, 1.0, 9, dtype=np.float64)
_OM_SF = 1.0 - _T_SF
_SF_B0 = _OM_SF * _OM_SF
_SF_B1 = 2.0 * _OM_SF * _T_SF
_SF_B2 = _T_SF * _T_SF


def _wrap_angle(a: float) -> float:
    """Wrap scalar angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _smooth_periodic(arr: np.ndarray, passes: int = 1) -> np.ndarray:
    """Apply lightweight [0.25, 0.5, 0.25] periodic binomial smoothing."""
    out = arr
    for _ in range(passes):
        out = 0.5 * out + 0.25 * (np.roll(out, 1) + np.roll(out, -1))
    return out


def _extract_active_arcs(
    pts: np.ndarray,
    weights: np.ndarray,
    threshold: float,
    min_len: int = 3,
) -> List[Tuple[np.ndarray, float]]:
    """Extract contiguous periodic polyline segments where ``weights >= threshold``."""
    active = weights >= threshold
    n = len(active)
    if not active.any():
        return []
    if active.all():
        closed = np.vstack([pts, pts[0:1]])
        return [(closed, float(np.mean(weights)))]

    # Start right after a False->True transition so no active run is split at index 0
    false_idx = int(np.flatnonzero(~active)[0])
    shifted_act = np.roll(active, -false_idx)
    shifted_pts = np.roll(pts, -false_idx, axis=0)
    shifted_w = np.roll(weights, -false_idx)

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
            # Include 1 bordering point on each side for smooth visual feathering
            i0 = max(0, i - 1)
            j0 = min(n, j + 1)
            seg_pts = shifted_pts[i0:j0]
            seg_w = float(np.mean(shifted_w[i:j]))
            arcs.append((seg_pts, seg_w))
        i = j
    return arcs


class OptogeneticCell(CellBase):
    """Adherent migrating fibroblast with spatially local PA-Rac1 light response."""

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
        # Natural biological size dispersion
        self.base_r = float(self.base_r * rng.uniform(0.88, 1.12))
        self.area0 = math.pi * self.base_r * self.base_r

        # Diverse natural adherent fibroblast phenotypes:
        #   ~72% moderately spread adherent fibroblasts (spindle in [0.0, 0.36])
        #   ~28% elongated bipolar spindle fibroblasts (spindle in [0.62, 1.0])
        if rng.random() < 0.72:
            self.spindle_factor = float(rng.uniform(0.0, 0.36))
        else:
            self.spindle_factor = float(rng.uniform(0.62, 1.0))

        # Initial front-rear polarity (spontaneously gently polarized at t=0)
        self.polarity_angle: float = float(rng.uniform(0.0, 2.0 * math.pi))
        self.polarity_mag: float = float(rng.uniform(0.55, 0.82))

        # Per-cell intrinsic motility & organic shape personality
        self._base_crawl_speed: float = float(rng.uniform(1.5, 2.8))
        self._stim_crawl_speed: float = float(rng.uniform(6.6, 10.2))
        self._turn_responsiveness: float = float(rng.uniform(1.45, 2.35))
        self._heading_bias: float = float(rng.uniform(-0.18, 0.18))
        self._tail_bow: float = float(rng.uniform(-0.12, 0.12))
        self._spread_width_mult: float = float(rng.uniform(0.90, 1.15))

        # Static per-cell organic silhouette harmonics (in polarity-local phi)
        s_damp = 1.0 - 0.42 * self.spindle_factor
        self._org_a2: float = float(rng.uniform(0.03, 0.085) * s_damp)
        self._org_p2: float = float(rng.uniform(0.0, 2.0 * math.pi))
        self._org_a3: float = float(rng.uniform(0.04, 0.095) * s_damp)
        self._org_p3: float = float(rng.uniform(0.0, 2.0 * math.pi))
        self._org_a4: float = float(rng.uniform(0.02, 0.052) * s_damp)
        self._org_p4: float = float(rng.uniform(0.0, 2.0 * math.pi))
        self._shoulder_asym: float = float(rng.uniform(-0.09, 0.09) * s_damp)

        # World-anchored trailing focal adhesion offset (relative to self.center)
        p0 = np.array([math.cos(self.polarity_angle), math.sin(self.polarity_angle)], dtype=np.float64)
        init_tail_ang = self.polarity_angle + math.pi + float(rng.uniform(-0.24, 0.24))
        init_tail_len = self.base_r * float(
            rng.uniform(1.22, 1.56) + 0.26 * self.spindle_factor
        )
        self.tail_rel = np.array(
            [math.cos(init_tail_ang) * init_tail_len, math.sin(init_tail_ang) * init_tail_len],
            dtype=np.float64,
        )
        self.tail_releasing: bool = False
        self.tail_snap_progress: float = 0.0
        self.tail_detach_len: float = self.base_r * float(
            rng.uniform(1.82, 2.24) + 0.30 * self.spindle_factor
        )
        self.retraction_anchor_rel: np.ndarray = self.tail_rel.copy() * 1.15
        self.retraction_fiber_alpha: float = float(rng.uniform(0.18, 0.55))

        # Smooth initial velocity along polarity axis
        self.vel = p0 * self._base_crawl_speed

        # Continuous dynamic ruffling & remodeling oscillators (zero white-noise jitter)
        self.crawl_phase: float = float(rng.uniform(0.0, 2.0 * math.pi))
        self.ruffle_phases: np.ndarray = rng.uniform(0.0, 2.0 * math.pi, size=4).astype(np.float64)
        self._ruffle_omegas: np.ndarray = np.array(
            [
                rng.uniform(2.0, 3.0),
                -rng.uniform(3.2, 4.6),
                rng.uniform(4.8, 6.4),
                -rng.uniform(6.4, 8.2),
            ],
            dtype=np.float64,
        )
        self.turn_rate_ou: float = float(rng.uniform(-0.28, 0.28))

        # True spatially local PA-Rac1 activation field around 360-deg perimeter
        self.local_rac1: np.ndarray = np.zeros(N_ANG, dtype=np.float64)
        self._stim_input: np.ndarray = np.zeros(N_ANG, dtype=np.float64)
        self.protrusion_boost: float = 0.0
        self.stim_dir: np.ndarray = p0.copy()
        self.stim_strength: float = 0.0

        # Smooth contact-inhibition / neighbor deformation state
        self.contact_push: np.ndarray = np.zeros(2, dtype=np.float64)
        self.contact_indent: float = 0.0
        self.contact_dir: np.ndarray = np.zeros(2, dtype=np.float64)

        # Nucleus & nucleoli in cell-local (p, q) coordinates (rotate with polarity)
        s = self.spindle_factor
        self.nuc_semi_major_frac: float = float(rng.uniform(0.41, 0.49) * (1.0 + 0.14 * s))
        self.nuc_semi_minor_frac: float = float(rng.uniform(0.26, 0.32) * (1.0 - 0.26 * s))
        self.nuc_center_local = np.array(
            [float(rng.uniform(-0.10, 0.02)), float(rng.uniform(-0.04, 0.04))],
            dtype=np.float64,
        )
        self.nuc_tilt: float = float(rng.uniform(-0.12, 0.12))

        # 1 or 2 crisp compact dark nucleoli inside ovoid nucleus
        n_ncl = 2 if rng.random() < 0.65 else 1
        self.nucleoli_local: List[Tuple[float, float, float]] = []
        if n_ncl == 1:
            self.nucleoli_local.append(
                (float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.15, 0.15)), float(rng.uniform(0.19, 0.25)))
            )
        else:
            s_sign = 1.0 if rng.random() < 0.5 else -1.0
            self.nucleoli_local.append(
                (
                    float(rng.uniform(0.20, 0.42)) * s_sign,
                    float(rng.uniform(-0.18, 0.18)),
                    float(rng.uniform(0.16, 0.22)),
                )
            )
            self.nucleoli_local.append(
                (
                    -float(rng.uniform(0.18, 0.40)) * s_sign,
                    float(rng.uniform(-0.18, 0.18)),
                    float(rng.uniform(0.14, 0.20)),
                )
            )

        # Cell-anchored perinuclear organelles (crisp dark granules + bright refractile vesicles)
        n_gran = int(rng.randint(30, 46))
        gran = np.empty((n_gran, 4), dtype=np.float64)  # u, v, polarity(+1 bright/-1 dark), phase
        max_v = 0.46 - 0.16 * s
        for k in range(n_gran):
            if rng.random() < 0.66:
                ang_g = float(rng.normal(0.0, 1.0))
            else:
                ang_g = math.pi + float(rng.normal(0.0, 0.85))
            dist_g = float(rng.uniform(1.06, 1.65))
            u_g = self.nuc_center_local[0] + math.cos(ang_g) * dist_g * self.nuc_semi_major_frac
            v_g = self.nuc_center_local[1] + math.sin(ang_g) * dist_g * self.nuc_semi_minor_frac * (1.06 - 0.18 * s)
            u_g = float(np.clip(u_g, -0.78, 0.68))
            v_g = float(np.clip(v_g, -max_v, max_v))
            is_bright = 1.0 if rng.random() < 0.36 else -1.0
            gran[k] = (u_g, v_g, is_bright, float(rng.uniform(0.0, 2.0 * math.pi)))
        self.perinuclear_granules = gran

        # Delicate trailing retraction fibers
        self._retract_angles = rng.uniform(-0.38, 0.38, size=3).astype(np.float64)
        self._retract_lengths = rng.uniform(0.28, 0.72, size=3).astype(np.float64)
        self._retract_bend = rng.uniform(-0.20, 0.20, size=3).astype(np.float64)

        # Cache initial world-unit perimeter profile & sync legacy 24-vertex array
        self._curr_r: np.ndarray = np.full(N_ANG, self.base_r, dtype=np.float64)
        self._update_cached_radii()
        self._sync_legacy_radii()

    # ── Polar Contour Profile (Base Soma + Tail + Local PA-Rac1 Protrusion) ─

    def _compute_polar_radii(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute normalized (in units of ``base_r``) contour profiles around ``self.center``.

        Returns
        -------
        r_full : (N_ANG,) full plasma-membrane radius (soma + tail + local protrusion + ruffles)
        r_soma : (N_ANG,) thicker optical soma radius (excludes thin protruded lamellipodium)
        lam_act : (N_ANG,) local lamellipodial activity in [0, 1] (for ruffles & cortical actin)
        rac_eff : (N_ANG,) smoothed effective local PA-Rac1 activation in [0, 1]
        """
        R = max(self.base_r, 1e-6)
        s = self.spindle_factor

        phi = (_THETA - self.polarity_angle + math.pi) % (2.0 * math.pi) - math.pi
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        abs_phi = np.abs(phi)

        # 1) Natural moderately spread fibroblast soma (ellipse + subtle organic facets)
        a_maj = 1.00 + 0.16 * s
        b_min = (0.73 - 0.25 * s) * self._spread_width_mult
        r_ell = (a_maj * b_min) / np.sqrt((b_min * cos_phi) ** 2 + (a_maj * sin_phi) ** 2)

        front_w = np.clip(cos_phi, 0.0, 1.0)
        rear_w = np.clip(-cos_phi, 0.0, 1.0)

        # Subtle adherent anterior-posterior taper (NO exaggerated mushroom flare!)
        asym_fb = (
            1.0
            + 0.06 * (1.0 - 0.45 * s) * front_w
            - 0.09 * (1.0 - 0.30 * s) * (rear_w ** 1.5)
        )
        # Gentle shoulder breadth & slight concave posterior waist on spread fibroblasts
        shoulder = (
            0.055 * (1.0 - s) * np.exp(-((abs_phi - 0.68) / 0.38) ** 2)
            + self._shoulder_asym * np.sin(phi) * front_w
            - 0.065 * (1.0 - 0.40 * s) * np.exp(-((abs_phi - 2.02) / 0.40) ** 2)
        )
        organic = (
            1.0
            + self._org_a2 * np.cos(2.0 * phi + self._org_p2)
            + self._org_a3 * np.cos(3.0 * phi + self._org_p3)
            + self._org_a4 * np.cos(4.0 * phi + self._org_p4)
        )
        r_base = r_ell * asym_fb * organic + shoulder

        # 2) Tapered trailing uropod tail along self.tail_rel
        tail_len_u = float(np.linalg.norm(self.tail_rel)) / R
        if tail_len_u > 1e-4:
            tail_ang = math.atan2(float(self.tail_rel[1]), float(self.tail_rel[0]))
        else:
            tail_ang = self.polarity_angle + math.pi
            tail_len_u = 1.25

        d_tail = (_THETA - tail_ang + math.pi) % (2.0 * math.pi) - math.pi
        stretch_frac = float(np.clip((tail_len_u - 1.20) / 0.90, 0.0, 1.0))
        tail_sigma = (0.21 - 0.055 * stretch_frac) * (1.0 - 0.22 * s)
        # Dual-width envelope: broad graceful concave base tapering smoothly to a fine uropod tip
        tail_env = (
            0.66 * np.exp(-0.5 * (d_tail / tail_sigma) ** 2)
            + 0.34 * np.exp(-0.5 * (d_tail / (1.85 * tail_sigma)) ** 2)
        )

        # If PA-Rac1 illuminates the tail itself, rapidly dissolve tail into leading front
        tail_idx = int(round(((tail_ang % (2.0 * math.pi)) / (2.0 * math.pi)) * N_ANG)) % N_ANG
        tail_rac = float(self.local_rac1[tail_idx])
        r_at_tail = float(r_base[tail_idx])
        tail_add = max(0.0, tail_len_u - r_at_tail) * tail_env * (1.0 - 0.78 * tail_rac)
        r_body_base = r_base + tail_add

        # 3) True spatially local PA-Rac1 protrusion (ONLY where illuminated!)
        rac_smooth = _smooth_periodic(self.local_rac1, passes=2)
        rac_eff = np.power(np.clip(rac_smooth, 0.0, 1.0), 0.88)

        # Mild area-conservation damping under broad flood illumination
        mean_rac = float(np.mean(rac_eff))
        area_damp = 1.0 / (1.0 + 1.15 * max(0.0, mean_rac - 0.22))
        prot_gain = (0.33 + 0.05 * (1.0 - s)) * area_damp
        r_prot = prot_gain * rac_eff

        # Gentle opposite-side cortical retraction (Rac1-RhoA antagonism)
        r_retract = np.zeros(N_ANG, dtype=np.float64)
        if self.protrusion_boost > 0.04:
            dot_stim = _COS_TH * float(self.stim_dir[0]) + _SIN_TH * float(self.stim_dir[1])
            opp = np.clip(-dot_stim, 0.0, 1.0) ** 1.4
            r_retract = 0.065 * self.protrusion_boost * opp * (1.0 - rac_eff)

        # 4) Calm baseline micro-undulation + lively ruffling ONLY on stimulated protrusion
        ph = self.ruffle_phases
        wave = (
            0.46 * np.sin(3.0 * _THETA + ph[0])
            + 0.30 * np.sin(5.0 * _THETA + ph[1])
            + 0.16 * np.sin(8.0 * _THETA + ph[2])
            + 0.08 * np.sin(11.0 * _THETA + ph[3])
        )
        # Subtle breathing on natural front + active ruffling strictly on illuminated edge
        base_ruf_amp = 0.014 * (front_w ** 2) * (1.0 - 0.4 * s) + 0.005
        stim_ruf_amp = 0.042 * rac_eff * (1.0 - 0.25 * s)
        r_ruffle = (base_ruf_amp + stim_ruf_amp) * wave

        # 5) Soft neighbor contact indentation
        r_contact = np.zeros(N_ANG, dtype=np.float64)
        if self.contact_indent > 0.02:
            hit_align = np.clip(
                _COS_TH * float(self.contact_dir[0]) + _SIN_TH * float(self.contact_dir[1]),
                0.0,
                1.0,
            )
            r_contact = 0.18 * self.contact_indent * (hit_align ** 2)

        r_full = np.maximum(0.32, r_body_base + r_prot + r_ruffle - r_retract - r_contact)

        # Thicker optical soma excludes thin stimulated lamellipodium & modest front veil
        r_soma = np.minimum(
            r_full,
            np.maximum(
                0.30,
                r_body_base - r_retract - r_contact
                - (0.10 * (1.0 - 0.55 * s) * (front_w ** 3) + 0.14 * rac_eff),
            ),
        )

        # Local lamellipodial activity: modest at natural front, high ONLY at stimulated region
        lam_act = np.clip(
            rac_eff * 1.12 + 0.26 * (1.0 - 0.45 * s) * (front_w ** 3),
            0.0,
            1.0,
        )
        return r_full, r_soma, lam_act, rac_eff

    def _update_cached_radii(self) -> None:
        r_full, _, _, _ = self._compute_polar_radii()
        self._curr_r = r_full * self.base_r

    # ── True Spatially Local SLM Optogenetic Sensing (PA-Rac1) ──────────

    def stimulate(self, mask: np.ndarray, camera_offset: Tuple[float, float] = (0.0, 0.0)) -> None:
        """Sample SLM mask directly at each of the cell's 72 perimeter sectors.

        Only membrane sectors actually touched by illuminated SLM pixels
        activate PA-Rac1 and form localized protrusions.
        """
        if mask is None or not mask.any():
            return

        h, w = mask.shape[:2]
        ox, oy = float(camera_offset[0]), float(camera_offset[1])
        cx, cy = float(self.center[0]), float(self.center[1])
        r_rim = self._curr_r

        # Normalize mask intensity to [0, 1]
        m_max = float(mask.max())
        inv_scale = (1.0 / 255.0) if m_max > 1.0 else (1.0 / max(m_max, 1e-6))

        # Full-world periodic viewport check (avoids dropping stimulation on wrapped borders)
        wrap_world = (
            abs(ox) < 1e-3
            and abs(oy) < 1e-3
            and w == int(round(self.width))
            and h == int(round(self.height))
        )

        def _sample_ring(radii: np.ndarray) -> np.ndarray:
            vx = cx + radii * _COS_TH - ox
            vy = cy + radii * _SIN_TH - oy
            out = np.zeros(N_ANG, dtype=np.float64)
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

        # Sample right on membrane rim, immediate sub-cortical cortex, and 2px filopodial feeler
        v_rim = _sample_ring(r_rim)
        v_in = _sample_ring(0.78 * r_rim)
        v_out = _sample_ring(r_rim + 2.2)

        hit = np.maximum(v_rim, np.maximum(0.85 * v_in, 0.65 * v_out))
        if float(hit.max()) > 0.01:
            self._stim_input = np.maximum(self._stim_input, hit)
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
        # Clear single-step SLM input after all substeps complete
        self._stim_input.fill(0.0)
        self._update_cached_radii()
        self._sync_legacy_radii()

    def _step_sub(self, dt: float) -> None:
        rng = self._rng
        R = self.base_r

        # 1) Local PA-Rac1 reaction-diffusion on the 72-sector periodic membrane ring
        target = self._stim_input
        # Fast light activation (tau_on ~ 0.26 s), smooth dark reversion (tau_off ~ 0.62 s)
        k_on = 1.0 - math.exp(-dt / 0.26)
        k_off = 1.0 - math.exp(-dt / 0.62)
        rate = np.where(target > self.local_rac1, k_on, k_off)
        self.local_rac1 += (target - self.local_rac1) * rate

        # Local periodic angular diffusion (smooths protrusion edges without leaking globally)
        lap = np.roll(self.local_rac1, 1) + np.roll(self.local_rac1, -1) - 2.0 * self.local_rac1
        self.local_rac1 = np.clip(self.local_rac1 + (5.5 * dt) * lap, 0.0, 1.0)

        # Compute net directional protrusion vector from local PA-Rac1 distribution
        fx = float(np.mean(self.local_rac1 * _COS_TH))
        fy = float(np.mean(self.local_rac1 * _SIN_TH))
        vec_mag = math.hypot(fx, fy)
        peak_rac = float(self.local_rac1.max())

        # Directional boost (focused spot gives strong boost; uniform flood light gives near-0 drift)
        self.stim_strength = float(np.clip(vec_mag * 4.6, 0.0, 1.0))
        self.protrusion_boost += (self.stim_strength - self.protrusion_boost) * (
            1.0 - math.exp(-dt / 0.22)
        )
        self.is_stimulated = peak_rac > 0.10 or self.protrusion_boost > 0.08

        if vec_mag > 1e-4:
            self.stim_dir = np.array([fx / vec_mag, fy / vec_mag], dtype=np.float64)

        # 2) Spontaneous persistent turning (OU) + smooth re-polarization toward local Rac1
        ou_decay = math.exp(-dt / 2.4)
        self.turn_rate_ou = (
            self.turn_rate_ou * ou_decay
            + math.sqrt(max(0.0, 1.0 - ou_decay * ou_decay)) * 0.40 * float(rng.normal())
        )

        ou_bias = math.exp(-dt / 5.0)
        self._heading_bias = float(
            np.clip(
                self._heading_bias * ou_bias
                + math.sqrt(max(0.0, 1.0 - ou_bias * ou_bias)) * 0.14 * float(rng.normal()),
                -0.22,
                0.22,
            )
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
                self.polarity_angle + (omega_light + 0.25 * self.turn_rate_ou) * dt
            )
        else:
            self.polarity_angle = _wrap_angle(self.polarity_angle + self.turn_rate_ou * dt)

        # Gentle Contact Inhibition of Locomotion (CIL) steering around neighbors
        if self.contact_indent > 0.04:
            c_norm = float(np.linalg.norm(self.contact_push))
            if c_norm > 1e-6:
                away_ang = math.atan2(float(self.contact_push[1]), float(self.contact_push[0]))
                d_away = _wrap_angle(away_ang - self.polarity_angle)
                self.polarity_angle = _wrap_angle(
                    self.polarity_angle + 1.65 * self.contact_indent * math.sin(d_away) * dt
                )

        p = np.array([math.cos(self.polarity_angle), math.sin(self.polarity_angle)], dtype=np.float64)

        target_pol = float(
            np.clip(
                0.60 + 0.32 * self.protrusion_boost - 0.16 * abs(math.sin(dtheta_light)) * self.protrusion_boost,
                0.40,
                1.0,
            )
        )
        self.polarity_mag += (target_pol - self.polarity_mag) * (1.0 - math.exp(-dt / 0.55))

        # 3) Crawling propulsion: base autonomous polarity + direct local Rac1 traction force!
        tail_len = float(np.linalg.norm(self.tail_rel))
        stretch_ratio = float(np.clip((tail_len - 1.25 * R) / max(1.0, self.tail_detach_len - 1.25 * R), 0.0, 1.2))
        tension_drag = 1.0 - 0.28 * stretch_ratio
        snap_surge = 1.0 + 0.24 * self.tail_snap_progress
        crawl_pulse = 1.0 + 0.14 * math.sin(self.crawl_phase)

        # Direct traction along stim_dir lets the cell immediately glide toward its local protrusion
        stim_pull = self.stim_dir * (self._stim_crawl_speed * self.protrusion_boost)
        auto_crawl = p * (self._base_crawl_speed * (1.0 - 0.55 * self.protrusion_boost))
        target_vel = (auto_crawl + stim_pull) * tension_drag * snap_surge * crawl_pulse + self.contact_push * 11.0

        vel_blend = 1.0 - math.exp(-dt / 0.18)
        self.vel += (target_vel - self.vel) * vel_blend

        disp = self.vel * dt
        self.center[0] = (self.center[0] + disp[0]) % self.width
        self.center[1] = (self.center[1] + disp[1]) % self.height

        # 4) Tethered rear focal-adhesion stick-slip mechanics
        s = self.spindle_factor
        natural_tail_len = R * (1.18 + 0.30 * s)
        natural_tail = -p * natural_tail_len

        if not self.tail_releasing:
            self.tail_rel -= disp
            t_len = float(np.linalg.norm(self.tail_rel))
            if t_len > 1e-6:
                b_hat = self.tail_rel / t_len
                neg_p = -p
                dot_back = float(np.dot(b_hat, neg_p))
                if dot_back < 0.78:
                    align_rate = 1.25 if dot_back < 0.45 else 0.50
                    b_new = b_hat + (neg_p - b_hat) * (1.0 - math.exp(-align_rate * dt))
                    bn = float(np.linalg.norm(b_new))
                    if bn > 1e-6:
                        self.tail_rel = (b_new / bn) * t_len
                spd = float(np.linalg.norm(self.vel))
                if spd < 3.2:
                    self.tail_rel += (natural_tail - self.tail_rel) * (1.0 - math.exp(-0.24 * dt))

            t_len = float(np.linalg.norm(self.tail_rel))
            dot_front = float(np.dot(self.tail_rel, p))

            # If SLM light hits the tail directly, trigger smooth tail release & reversal
            tail_ang = math.atan2(float(self.tail_rel[1]), float(self.tail_rel[0])) if t_len > 1e-4 else (self.polarity_angle + math.pi)
            tail_idx = int(round(((tail_ang % (2.0 * math.pi)) / (2.0 * math.pi)) * N_ANG)) % N_ANG
            tail_lit = float(self.local_rac1[tail_idx]) > 0.35

            target_fiber = float(np.clip((t_len - 1.50 * R) / (0.60 * R), 0.10, 0.78))
            self.retraction_fiber_alpha += (target_fiber - self.retraction_fiber_alpha) * (
                1.0 - math.exp(-dt / 0.25)
            )
            if t_len > 1e-6:
                self.retraction_anchor_rel = self.tail_rel * (1.0 + 0.24 * self.retraction_fiber_alpha)

            if t_len >= self.tail_detach_len or dot_front > 0.10 * R or tail_lit:
                self.tail_releasing = True
                self.tail_snap_progress = 1.0
                self.retraction_anchor_rel = self.tail_rel.copy()
                self.retraction_fiber_alpha = 0.85 if not tail_lit else 0.25
        else:
            snap_blend = 1.0 - math.exp(-dt / 0.22)
            self.tail_rel += (natural_tail - self.tail_rel) * snap_blend
            self.tail_snap_progress *= math.exp(-dt / 0.36)
            self.retraction_anchor_rel -= disp
            self.retraction_fiber_alpha *= math.exp(-dt / 0.50)

            if float(np.linalg.norm(self.tail_rel - natural_tail)) < 0.24 * R:
                self.tail_releasing = False
                self.tail_detach_len = R * float(
                    rng.uniform(1.82, 2.24) + 0.30 * s
                )

        t_len = float(np.linalg.norm(self.tail_rel))
        if t_len < 0.90 * R:
            if t_len > 1e-6:
                self.tail_rel *= (0.90 * R) / t_len
            else:
                self.tail_rel = -p * (1.16 * R)
        elif t_len > 2.45 * R:
            self.tail_rel *= (2.45 * R) / t_len

        # 5) Advance continuous membrane ruffling oscillators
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
        """Soft elastic soma-to-soma collision with gentle contact deformation."""
        dvec = other.center - self.center
        dvec[0] -= self.width * round(dvec[0] / self.width)
        dvec[1] -= self.height * round(dvec[1] / self.height)
        dist = float(math.hypot(dvec[0], dvec[1]))
        if dist < 1e-6:
            return False

        r_sum = 1.20 * (self.base_r + other.base_r)
        if dist >= r_sum:
            return False

        n = dvec / dist
        overlap = r_sum - dist

        # Smooth elastic separation for core body overlap (keeps nuclei & somas distinct)
        core_sum = 0.98 * (self.base_r + other.base_r)
        if dist < core_sum:
            core_ov = core_sum - dist
            shift = 0.42 * core_ov * n
            self.center[0] = (self.center[0] - shift[0]) % self.width
            self.center[1] = (self.center[1] - shift[1]) % self.height
            other.center[0] = (other.center[0] + shift[0]) % other.width
            other.center[1] = (other.center[1] + shift[1]) % other.height

        strength = float(np.clip(overlap / (0.48 * self.base_r), 0.0, 1.0))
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
        # Sample every 3rd vertex from the 72-point world-angle contour
        self.r = self._curr_r[::3].copy()

    # ── Co-Registered Fibroblast Geometry Builder ───────────────────────

    def build_fibroblast_geometry(
        self,
        camera_offset: Tuple[float, float] = (0.0, 0.0),
        scale: float = 1.0,
        viewport_center: Tuple[float, float] = (256.0, 256.0),
        world_shift: Tuple[float, float] = (0.0, 0.0),
        mode: int = 0,
    ) -> Dict[str, object]:
        """Compute co-registered fibroblast anatomy in screen pixels.

        ``mode`` (0=phase, 1=DAPI, 2=membrane) skips unused channel-specific
        sub-features while guaranteeing 100% pixel co-registration.
        """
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

        R = self.base_r * scale
        s = self.spindle_factor

        cos_p = math.cos(self.polarity_angle)
        sin_p = math.sin(self.polarity_angle)
        p = np.array([cos_p, sin_p], dtype=np.float64)
        q = np.array([-sin_p, cos_p], dtype=np.float64)

        # Axis-aligned ovoid nucleus (guaranteed enclosed inside soma)
        b_min_r = R * (0.72 - 0.25 * s)
        ncent = C + (self.nuc_center_local[0] * R) * p + (self.nuc_center_local[1] * R) * q
        if self.protrusion_boost > 0.02:
            ncent = ncent - (0.035 * R * self.protrusion_boost) * self.stim_dir

        n_ang = self.polarity_angle + self.nuc_tilt
        np_hat = np.array([math.cos(n_ang), math.sin(n_ang)], dtype=np.float64)
        nq_hat = np.array([-math.sin(n_ang), math.cos(n_ang)], dtype=np.float64)

        n_maj = self.nuc_semi_major_frac * R
        n_min = min(self.nuc_semi_minor_frac * R, 0.58 * b_min_r)
        nucleus = (
            ncent[None, :]
            + (n_maj * _COS_NUC)[:, None] * np_hat[None, :]
            + (n_min * _SIN_NUC)[:, None] * nq_hat[None, :]
        )

        # Fast-return for DAPI mode (mode == 1)
        if mode == 1:
            nucleoli: List[Tuple[float, float, float]] = []
            for nu, nv_n, nrf in self.nucleoli_local:
                nx = float(ncent[0] + nu * n_maj * np_hat[0] + nv_n * n_min * nq_hat[0])
                ny = float(ncent[1] + nu * n_maj * np_hat[1] + nv_n * n_min * nq_hat[1])
                nucleoli.append((nx, ny, max(0.75, nrf * n_min)))
            return {
                "nucleus": nucleus,
                "ncent": ncent,
                "nucleoli": nucleoli,
            }

        # Compute full contour + soma thickness contour + local lamellipodial activity
        r_full_u, r_soma_u, lam_act, rac_eff = self._compute_polar_radii()
        r_full = r_full_u * R
        r_soma = r_soma_u * R

        body = np.empty((N_ANG, 2), dtype=np.float64)
        body[:, 0] = C[0] + r_full * _COS_TH
        body[:, 1] = C[1] + r_full * _SIN_TH

        # Extract active leading / stimulated membrane arcs (ONLY active edges get ruffles & actin!)
        lam_arcs = _extract_active_arcs(body, lam_act, threshold=0.24, min_len=3)

        # Retrograde ruffle wave arc strictly inside protruding lamellipodia
        ph = self.ruffle_phases
        r_ruf1 = r_full - np.maximum(0.08 * R, 0.42 * (r_full - r_soma)) - 0.02 * R * np.sin(4.0 * _THETA + ph[0])
        r_ruf1 = np.maximum(0.32 * R, r_ruf1)
        ruf1_ring = np.empty((N_ANG, 2), dtype=np.float64)
        ruf1_ring[:, 0] = C[0] + r_ruf1 * _COS_TH
        ruf1_ring[:, 1] = C[1] + r_ruf1 * _SIN_TH
        ruffle_arcs1 = _extract_active_arcs(ruf1_ring, rac_eff, threshold=0.22, min_len=3)

        # Delicate trailing retraction fibers behind uropod tail
        tail_vec = self.tail_rel * scale
        tail_len = float(np.linalg.norm(tail_vec))
        b = (tail_vec / tail_len) if tail_len > 1e-6 else (-p)
        b_left = np.array([b[1], -b[0]], dtype=np.float64)
        tail_tip = C + tail_vec

        retract_fibers: List[Tuple[np.ndarray, float]] = []
        if self.retraction_fiber_alpha > 0.08:
            anc = C + self.retraction_anchor_rel * scale
            to_anc = anc - tail_tip
            anc_dist = float(np.linalg.norm(to_anc))
            base_dir = to_anc / anc_dist if anc_dist > 1.5 * scale else b
            base_ang = math.atan2(float(base_dir[1]), float(base_dir[0]))
            n_fib = 2 if self.retraction_fiber_alpha < 0.65 else 3
            tip_w = 0.09 * R
            for fi in range(n_fib):
                fa = base_ang + float(self._retract_angles[fi])
                flen = min(max(anc_dist * 0.80, float(self._retract_lengths[fi]) * R), 0.90 * R)
                fdir = np.array([math.cos(fa), math.sin(fa)], dtype=np.float64)
                fperp = np.array([-fdir[1], fdir[0]], dtype=np.float64)
                start = tail_tip + (0.75 * tip_w * (fi - 0.5 * (n_fib - 1))) * b_left
                mid = start + fdir * (0.52 * flen) + fperp * (float(self._retract_bend[fi]) * flen)
                end = start + fdir * flen + fperp * (0.5 * float(self._retract_bend[fi]) * flen)
                retract_fibers.append(
                    (np.vstack([start, mid, end]), float(self.retraction_fiber_alpha * (0.68 if fi < 2 else 0.44)))
                )

        # ── Mode 2 (Membrane / Cortical Actin) Specific Features ────────
        if mode == 2:
            stress_curves: List[np.ndarray] = []
            w_lat = b_min_r * 0.72
            for sf_off in (-0.42, 0.42):
                sf_p0 = C + (0.78 * tail_len) * b + (sf_off * 0.25 * R) * b_left
                sf_ctrl = C + (0.04 * R) * p + (sf_off * w_lat) * q
                sf_p2 = C + (0.76 * R) * p + (sf_off * 0.80 * w_lat) * q
                curve = _SF_B0[:, None] * sf_p0 + _SF_B1[:, None] * sf_ctrl + _SF_B2[:, None] * sf_p2
                stress_curves.append(curve)

            golgi_pos = ncent + (n_maj + 0.14 * R) * p
            golgi_rad = max(1.3, 0.19 * R)

            return {
                "body": body,
                "lam_arcs": lam_arcs,
                "ruffle_arcs": ruffle_arcs1,
                "nucleus": nucleus,
                "ncent": ncent,
                "stress_curves": stress_curves,
                "retract_fibers": retract_fibers,
                "golgi": (float(golgi_pos[0]), float(golgi_pos[1]), float(golgi_rad)),
                "protrusion": float(self.protrusion_boost),
                "spindle": s,
            }

        # ── Mode 0 (Phase-Contrast) Specific Features ───────────────────
        soma = np.empty((N_ANG, 2), dtype=np.float64)
        soma[:, 0] = C[0] + r_soma * _COS_TH
        soma[:, 1] = C[1] + r_soma * _SIN_TH

        # Perinuclear optical dome
        d_maj = n_maj * 1.44
        d_min = min(n_min * 1.38, 0.84 * b_min_r)
        dome = (
            (ncent + 0.04 * R * p)[None, :]
            + (d_maj * _COS_NUC)[:, None] * np_hat[None, :]
            + (d_min * _SIN_NUC)[:, None] * nq_hat[None, :]
        )

        # Delicate radial actin micro-ribs ONLY inside actively protruding thin lamellipodia
        radial_ribs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        lam_thick_diff = r_full - r_soma
        for k in range(0, N_ANG, 3):
            if rac_eff[k] > 0.30 and lam_thick_diff[k] > 0.14 * R:
                r_in = r_soma[k] + 0.04 * R
                r_out = r_full[k] - 0.04 * R
                if r_out > r_in + 1.2 * scale:
                    radial_ribs.append(
                        (
                            (float(C[0] + r_in * _COS_TH[k]), float(C[1] + r_in * _SIN_TH[k])),
                            (float(C[0] + r_out * _COS_TH[k]), float(C[1] + r_out * _SIN_TH[k])),
                        )
                    )

        # Crisp nucleoli
        nucleoli_p: List[Tuple[float, float, float]] = []
        for nu, nv_n, nrf in self.nucleoli_local:
            nx = float(ncent[0] + nu * n_maj * np_hat[0] + nv_n * n_min * nq_hat[0])
            ny = float(ncent[1] + nu * n_maj * np_hat[1] + nv_n * n_min * nq_hat[1])
            nucleoli_p.append((nx, ny, max(0.75, nrf * n_min)))

        # Cell-anchored pinpoint perinuclear granules
        g = self.perinuclear_granules
        shimmer_u = 0.010 * np.sin(self.crawl_phase * 1.2 + g[:, 3])
        shimmer_v = 0.010 * np.cos(self.crawl_phase * 1.1 + g[:, 3] * 1.6)
        gu = (g[:, 0] + shimmer_u) * R
        gv = (g[:, 1] + shimmer_v) * R
        gx = C[0] + gu * p[0] + gv * q[0]
        gy = C[1] + gu * p[1] + gv * q[1]
        granules = np.column_stack([gx, gy, g[:, 2]])

        return {
            "body": body,
            "soma": soma,
            "dome": dome,
            "lam_arcs": lam_arcs,
            "ruffle_arcs": ruffle_arcs1,
            "radial_ribs": radial_ribs,
            "nucleus": nucleus,
            "ncent": ncent,
            "nucleoli": nucleoli_p,
            "granules": granules,
            "retract_fibers": retract_fibers,
            "spindle": s,
        }
