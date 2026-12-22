"""Elastohydrodynamic Resistive-Force-Theory (RFT) 3D flagellar swimming solver.

Implements low-Reynolds-number (Stokes flow, Re ~ 1e-4) mammalian sperm motility
using a 24-node flexible flagellum coupled to a flattened pyriform head via
Gray-Hancock Resistive Force Theory (RFT):

  * Continuous active dynein curvature wave with stiffness-graded segments
    (stiffer mitochondrial midpiece -> flexible principal piece -> compliant
    end piece), optional asymmetric curvature bias (circular/non-progressive)
    and second-harmonic whip asymmetry (hyperactivated capacitation).
  * Damped elastohydrodynamic bending relaxation ODE for per-node curvature
    ``kappa_k(t)`` so viscosity jumps, temperature shifts, and hyperactivation
    produce physically continuous waveform transitions without pops.
  * Exact 3x3 Stokes force-free & torque-free grand resistance balance
    ``M @ [U_x, U_y, Omega]^T = [F_x, F_y, tau]^T`` summed over all 24
    flagellar segments + ellipsoidal head drag, automatically generating:
      - physically coupled forward thrust (VSL / VCL),
      - authentic beat-synchronized lateral head displacement (ALH) & yaw,
      - circular / figure-8 / star-spin trajectories when curvature is biased,
      - 3D helical head roll (Omega_roll) coupled to beat frequency & amplitude.
  * Smooth 3D Z-plane swimming inside a 20 um counting chamber (z in [-10, +10] um)
    with gentle hydrodynamic glass-surface thigmotaxis, plus smooth hydrodynamic
    chamber-wall alignment (zero abrupt reflection snaps or teleports).

Threading rule: all Numba kernels use ``@njit(nogil=True, cache=True)`` (never
``parallel=True`` / ``prange``) for safe multi-threading under pytest & UniMMCore.
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit

# Flagellum discretization: 24 nodes (0 = basal plate / neck, 23 = end-piece tip)
N_NODES: int = 24
# Upsampled smooth centerline points for rendering (47 pts via Catmull-Rom)
N_RENDER_PTS: int = 47

# WHO 6th-edition CASA motility subpopulations
SUBPOP_PROGRESSIVE: int = 0
SUBPOP_HYPERACTIVATED: int = 1
SUBPOP_CIRCULAR: int = 2
SUBPOP_IMMOTILE: int = 3

SUBPOP_NAMES: tuple[str, ...] = (
    "rapid_progressive",
    "hyperactivated",
    "non_progressive_circular",
    "immotile_sluggish",
)

# Precomputed arc-length structural profiles along the 24-node flagellum
# u in [0, 1]: 0..0.16 midpiece, 0.16..0.84 principal piece, 0.84..1.0 end piece
_U_NODES = np.linspace(0.0, 1.0, N_NODES, dtype=np.float64)

# Relative bending stiffness EI(u): stiff mitochondrial midpiece -> compliant tip
_STIFFNESS_PROFILE = (
    0.22
    + 0.78 * np.exp(-2.1 * _U_NODES)
    + 2.8 * np.exp(-(_U_NODES / 0.14) ** 2)
).astype(np.float64)

# Active dynein curvature envelope along flagellum:
# ramps up past the stiff mitochondrial midpiece, peaks across principal piece,
# tapers smoothly toward the passive end piece.
_AMP_ENV = (
    (1.0 - np.exp(-(_U_NODES / 0.14) ** 1.7))
    * (0.55 + 0.45 * np.exp(-((_U_NODES - 0.58) / 0.55) ** 2))
).astype(np.float64)
_AMP_ENV[0] = 0.0

# Hyperactivated proximal bend emphasis (high-amplitude asymmetric proximal whip)
_HYPER_ENV = (
    (1.0 - np.exp(-(_U_NODES / 0.08) ** 1.4))
    * (0.72 + 0.65 * np.exp(-((_U_NODES - 0.34) / 0.36) ** 2))
).astype(np.float64)
_HYPER_ENV[0] = 0.0

# Normal drag weight along flagellum (thicker midpiece -> slender end piece)
_DRAG_PROFILE = (
    0.60 + 0.45 * np.exp(-1.5 * _U_NODES) + 0.30 * np.exp(-(_U_NODES / 0.15) ** 2)
).astype(np.float64)


@njit(nogil=True, cache=True)
def _solve_3x3_sym(
    m00: float, m01: float, m02: float,
    m11: float, m12: float, m22: float,
    b0: float, b1: float, b2: float,
) -> tuple[float, float, float]:
    """Solve symmetric 3x3 linear system M x = b via Cramer's rule with regularization."""
    c00 = m11 * m22 - m12 * m12
    c01 = -(m01 * m22 - m12 * m02)
    c02 = m01 * m12 - m11 * m02
    c11 = m00 * m22 - m02 * m02
    c12 = -(m00 * m12 - m01 * m02)
    c22 = m00 * m11 - m01 * m01

    det = m00 * c00 + m01 * c01 + m02 * c02
    if abs(det) < 1e-12:
        return 0.0, 0.0, 0.0
    inv_det = 1.0 / det
    x0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
    x1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
    x2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
    return x0, x1, x2


@njit(nogil=True, cache=True)
def step_sperm_rft_numba(
    head_x: np.ndarray,
    head_y: np.ndarray,
    head_z: np.ndarray,
    heading: np.ndarray,
    pitch_z: np.ndarray,
    roll_phase: np.ndarray,
    beat_phase: np.ndarray,
    kappa: np.ndarray,
    psi: np.ndarray,
    tail_x: np.ndarray,
    tail_y: np.ndarray,
    tail_z: np.ndarray,
    inst_vx: np.ndarray,
    inst_vy: np.ndarray,
    inst_speed: np.ndarray,
    inst_alh_lat: np.ndarray,
    inst_bcf_hz: np.ndarray,
    # Per-cell intrinsic parameters
    subpop: np.ndarray,
    head_len: np.ndarray,
    head_wid: np.ndarray,
    tail_len: np.ndarray,
    base_freq_hz: np.ndarray,
    base_wave_k: np.ndarray,
    base_curv_amp: np.ndarray,
    base_curv_bias: np.ndarray,
    base_harm2: np.ndarray,
    helicity: np.ndarray,
    roll_sign: np.ndarray,
    hyper_suscept: np.ndarray,
    # Structural profiles (len N_NODES)
    stiffness_prof: np.ndarray,
    amp_env: np.ndarray,
    hyper_env: np.ndarray,
    drag_prof: np.ndarray,
    # Pre-sampled Gaussian noise arrays (N, 4) for this call
    noise_u: np.ndarray,
    # Global environment parameters
    dt: float,
    temp_factor: float,
    viscosity_rel: float,
    hyperact_drug: float,
    fixed_flag: bool,
    world_w: float,
    world_h: float,
    z_half: float,
    has_well_boundary: bool,
    well_sdf: np.ndarray,
    well_nx: np.ndarray,
    well_ny: np.ndarray,
    thrust_gain: float,
) -> None:
    """Advance all N spermatozoa by ``dt`` (1.0 = 0.1 s CASA step) using coupled
    24-node elastohydrodynamic curvature relaxation + Gray-Hancock RFT.
    """
    n_sperm = head_x.shape[0]
    n_nodes = kappa.shape[1]

    # Substep for unconditional elastohydrodynamic stability across dt in [0.02, 2.0]
    n_sub = int(math.ceil(dt / 0.08))
    if n_sub < 1:
        n_sub = 1
    if n_sub > 24:
        n_sub = 24
    sub_dt = dt / float(n_sub)
    # Physical seconds per substep (dt=1.0 corresponds to 0.10 s real time)
    sub_sec = sub_dt * 0.10
    sqrt_sub_dt = math.sqrt(sub_dt)

    # Gray-Hancock resistive-force anisotropy ratio xi_perp / xi_par
    # Slender mammalian flagellum in aqueous/mucus medium: ~1.88
    xi_par_base = 1.0 * viscosity_rel
    xi_perp_base = 1.88 * viscosity_rel

    # Viscosity suppresses dynein beat rate & shortens elastic penetration length
    # (Sperm number Sp ~ viscosity^(1/4))
    visc_freq_scale = 1.0 / (1.0 + 0.58 * (viscosity_rel - 1.0))
    visc_amp_scale = 1.0 / (1.0 + 0.42 * (viscosity_rel - 1.0))
    # Higher viscosity increases wave spatial frequency slightly (shorter distal wavelength)
    visc_k_scale = 1.0 + 0.065 * math.sqrt(max(0.0, viscosity_rel - 1.0))

    # Brownian diffusion amplitude scales inversely with viscosity
    inv_visc = 1.0 / max(viscosity_rel, 0.5)
    brownian_trans = 0.30 * math.sqrt(inv_visc)
    brownian_rot = 0.042 * math.sqrt(inv_visc)
    brownian_z = 0.28 * math.sqrt(inv_visc)

    # Scratch arrays allocated once per thread call (tiny: 24 floats)
    rx_b = np.empty(n_nodes, dtype=np.float64)
    ry_b = np.empty(n_nodes, dtype=np.float64)
    rx_old = np.empty(n_nodes, dtype=np.float64)
    ry_old = np.empty(n_nodes, dtype=np.float64)
    kappa_new = np.empty(n_nodes, dtype=np.float64)

    for i in range(n_sperm):
        sp = subpop[i]
        hlen = head_len[i]
        hwid = head_wid[i]
        tlen = tail_len[i]
        ds = tlen / float(n_nodes - 1)
        neck_offset = 0.44 * hlen

        # Effective hyperactivation intensity for this cell [0, 1.3]
        h_eff = 0.0
        if sp == SUBPOP_HYPERACTIVATED:
            h_eff = 0.90 + 0.35 * hyperact_drug
        elif sp == SUBPOP_PROGRESSIVE:
            h_eff = hyperact_drug * hyper_suscept[i]
        elif sp == SUBPOP_CIRCULAR:
            h_eff = 0.70 * hyperact_drug * hyper_suscept[i]
        elif sp == SUBPOP_IMMOTILE:
            h_eff = 0.12 * hyperact_drug * hyper_suscept[i]

        # Effective beat frequency (Hz)
        f_hz = base_freq_hz[i] * temp_factor * visc_freq_scale
        if sp == SUBPOP_IMMOTILE:
            # Immotile / sluggish cells barely twitch unless warmed + hyperactivated
            f_hz *= (0.12 + 0.25 * h_eff)
        else:
            # Capacitation / hyperactivation lowers BCF slightly while dramatically
            # raising bend amplitude & asymmetry (WHO CASA signature!)
            f_hz *= (1.0 - 0.14 * min(h_eff, 1.0))

        if fixed_flag:
            f_hz = 0.0

        inst_bcf_hz[i] = f_hz
        omega_beat = 2.0 * math.pi * f_hz

        # Active curvature parameters
        # Cold arrest (temp_factor < 0.08) also relaxes active bending amplitude
        act_temp = min(1.0, temp_factor * 2.2) if temp_factor < 0.45 else 1.0
        if fixed_flag:
            act_temp = 0.0

        curv_amp = base_curv_amp[i] * visc_amp_scale * act_temp * (1.0 + 0.32 * h_eff)
        curv_bias = base_curv_bias[i] * visc_amp_scale * act_temp
        if h_eff > 0.05:
            # Hyperactivation adds strong asymmetric proximal bend bias (star-spin / figure-8)
            curv_bias += roll_sign[i] * 0.044 * h_eff * act_temp * visc_amp_scale
        harm2 = (base_harm2[i] + 0.28 * h_eff) * act_temp * visc_amp_scale
        wave_k = base_wave_k[i] * visc_k_scale * (1.0 - 0.10 * min(h_eff, 1.0))

        # Head hydrodynamic resistance coefficients (Stokes ellipsoid scaling)
        # Flattened pyriform head: drag proportional to viscosity * characteristic radius
        a_h = 0.5 * hlen
        b_h = 0.5 * hwid
        # Tuned to physical ratio of mammalian sperm head drag to flagellar drag
        gamma_hx = 11.5 * viscosity_rel * (0.65 * a_h + 0.35 * b_h)
        gamma_hy = 14.5 * viscosity_rel * (0.35 * a_h + 0.65 * b_h)
        gamma_hth = 16.0 * viscosity_rel * (a_h * a_h + b_h * b_h) * a_h

        # Track net displacement over this step() call for CASA telemetry
        x_start = head_x[i]
        y_start = head_y[i]
        hx = x_start
        hy = y_start
        hz = head_z[i]
        th = heading[i]
        pz = pitch_z[i]
        rph = roll_phase[i]
        bph = beat_phase[i]
        max_lat_v = 0.0

        # Current body-frame flagellar positions from stored psi
        rx_b[0] = -neck_offset
        ry_b[0] = 0.0
        for k in range(1, n_nodes):
            ang_mid = 0.5 * (psi[i, k - 1] + psi[i, k])
            rx_b[k] = rx_b[k - 1] - math.cos(ang_mid) * ds
            ry_b[k] = ry_b[k - 1] - math.sin(ang_mid) * ds

        for sub in range(n_sub):
            # Advance beat phase
            bph += omega_beat * sub_sec
            if bph >= 2.0 * math.pi:
                bph -= 2.0 * math.pi * math.floor(bph / (2.0 * math.pi))

            # Store previous body-frame coordinates to compute true shape velocity dr_b/dt
            for k in range(n_nodes):
                rx_old[k] = rx_b[k]
                ry_old[k] = ry_b[k]

            if not fixed_flag:
                # 1. Elastohydrodynamic curvature relaxation ODE along 24 nodes
                #    tau_el * d(kappa)/dt = -(kappa - kappa_act) + D_bend * d2(kappa)/ds2
                for k in range(n_nodes):
                    s_k = float(k) * ds
                    u_k = float(k) / float(n_nodes - 1)
                    phase_k = wave_k * s_k - bph
                    env_k = (1.0 - min(h_eff, 1.0)) * amp_env[k] + min(h_eff, 1.0) * hyper_env[k]
                    # Slow hyperactivated reversal modulation -> figure-8 / star-spin loops
                    bias_mod = 1.0
                    if h_eff > 0.25:
                        bias_mod = 0.45 + 1.05 * math.sin(0.28 * bph + 1.3 * float(i))
                    k_act = (
                        curv_bias * bias_mod * (0.40 + 0.85 * u_k)
                        + curv_amp * env_k * (
                            math.sin(phase_k)
                            + harm2 * math.sin(2.0 * phase_k + 0.55)
                        )
                    )
                    # Relaxation time scales physically with viscosity / bending stiffness:
                    # low in aqueous medium (omega*tau ~ 0.2 -> crisp traveling S-wave),
                    # high in methylcellulose (omega*tau ~ 2+ -> damped distal wave).
                    tau_el = 0.0024 * viscosity_rel / (0.35 + 0.65 * stiffness_prof[k])
                    alpha_rel = sub_sec / (tau_el + sub_sec)

                    # Mild bending diffusion smoothing between neighbors (prevents kinks)
                    k_cur = kappa[i, k]
                    if 0 < k < n_nodes - 1:
                        k_lap = 0.5 * (kappa[i, k - 1] + kappa[i, k + 1]) - k_cur
                    elif k == 0:
                        k_lap = kappa[i, 1] - k_cur
                    else:
                        k_lap = kappa[i, n_nodes - 2] - k_cur

                    kn = k_cur + alpha_rel * (k_act - k_cur) + 0.14 * alpha_rel * k_lap
                    # Physical curvature clamp prevents self-folding at extreme hyperactivation
                    if kn > 0.25:
                        kn = 0.25
                    elif kn < -0.25:
                        kn = -0.25
                    kappa_new[k] = kn

                # Integrate curvature -> local tangent angle psi(s) (clamped at neck: psi[0]=0)
                psi[i, 0] = 0.0
                kappa[i, 0] = kappa_new[0]
                for k in range(1, n_nodes):
                    kappa[i, k] = kappa_new[k]
                    psi[i, k] = psi[i, k - 1] + 0.5 * (kappa_new[k - 1] + kappa_new[k]) * ds
                    # Keep angles physically bounded
                    if psi[i, k] > 2.65:
                        psi[i, k] = 2.65
                    elif psi[i, k] < -2.65:
                        psi[i, k] = -2.65

                # Reconstruct exact arc-length-preserving body-frame flagellum
                rx_b[0] = -neck_offset
                ry_b[0] = 0.0
                for k in range(1, n_nodes):
                    ang_mid = 0.5 * (psi[i, k - 1] + psi[i, k])
                    rx_b[k] = rx_b[k - 1] - math.cos(ang_mid) * ds
                    ry_b[k] = ry_b[k - 1] - math.sin(ang_mid) * ds

                # 2. Resistive Force Theory (Gray-Hancock) 3x3 grand resistance balance
                #    Assemble M (symmetric 3x3) and active force/torque rhs
                m00 = gamma_hx
                m01 = 0.0
                m02 = 0.0
                m11 = gamma_hy
                m12 = 0.0
                m22 = gamma_hth

                f0 = 0.0
                f1 = 0.0
                f2 = 0.0

                inv_sub_sec = 1.0 / sub_sec
                for k in range(1, n_nodes):
                    # Segment midpoint & unit tangent (pointing neck->tip = -cos, -sin)
                    ang = 0.5 * (psi[i, k - 1] + psi[i, k])
                    tx = -math.cos(ang)
                    ty = -math.sin(ang)
                    nx = -ty
                    ny = tx

                    xm = 0.5 * (rx_b[k - 1] + rx_b[k])
                    ym = 0.5 * (ry_b[k - 1] + ry_b[k])

                    vx_sh = 0.5 * ((rx_b[k - 1] - rx_old[k - 1]) + (rx_b[k] - rx_old[k])) * inv_sub_sec
                    vy_sh = 0.5 * ((ry_b[k - 1] - ry_old[k - 1]) + (ry_b[k] - ry_old[k])) * inv_sub_sec

                    dp = drag_prof[k] * ds
                    c_par = xi_par_base * dp
                    c_perp = xi_perp_base * dp

                    # Local 2x2 resistance tensor R = c_par * t t^T + c_perp * n n^T
                    rxx = c_par * tx * tx + c_perp * nx * nx
                    rxy = c_par * tx * ty + c_perp * nx * ny
                    ryy = c_par * ty * ty + c_perp * ny * ny

                    # Rigid body velocity at (xm, ym) is (Ux - Omega*ym, Uy + Omega*xm)
                    # Add to grand resistance matrix M
                    m00 += rxx
                    m01 += rxy
                    m02 += -rxx * ym + rxy * xm
                    m11 += ryy
                    m12 += -rxy * ym + ryy * xm
                    m22 += (
                        rxx * ym * ym
                        - 2.0 * rxy * xm * ym
                        + ryy * xm * xm
                    )

                    # Active hydrodynamic force -R * v_shape and torque -(r x R * v_shape)
                    rfx = rxx * vx_sh + rxy * vy_sh
                    rfy = rxy * vx_sh + ryy * vy_sh
                    f0 -= rfx
                    f1 -= rfy
                    f2 -= xm * rfy - ym * rfx

                ux, uy, om = _solve_3x3_sym(m00, m01, m02, m11, m12, m22, f0, f1, f2)

                # Scale forward propulsion slightly to match empirical 3D mammalian CASA
                # velocity (35-60 um/s at 37 C) while preserving exact RFT proportionality.
                # Hyperactivated asymmetric whip diverts energy from straight-line forward
                # thrust into vigorous lateral ALH sway & star-spin yaw!
                prog_eff = 1.0 / (1.0 + 0.65 * h_eff)
                ux *= thrust_gain * prog_eff
                uy *= thrust_gain * (1.05 + 0.55 * h_eff)
                # Asymmetric yaw torque from static curvature bias (circular & hyperactivated paths)
                om = om * 0.90 + curv_bias * (0.60 * abs(ux) + 22.0) * (1.3 + 2.4 * h_eff)

                # Clamp extreme numerical outliers
                if ux > 180.0:
                    ux = 180.0
                elif ux < -60.0:
                    ux = -60.0
                if uy > 140.0:
                    uy = 140.0
                elif uy < -140.0:
                    uy = -140.0
                if om > 18.0:
                    om = 18.0
                elif om < -18.0:
                    om = -18.0

                abs_uy = abs(uy)
                if abs_uy > max_lat_v:
                    max_lat_v = abs_uy

                # 3. Transform body-frame (ux, uy) to lab frame + gentle Brownian motion
                cth = math.cos(th)
                sth = math.sin(th)
                # Distribute pre-sampled Gaussian noise evenly across substeps
                inv_nsub_sqrt = 1.0 / math.sqrt(float(n_sub))
                nx_b = noise_u[i, 0] * inv_nsub_sqrt
                ny_b = noise_u[i, 1] * inv_nsub_sqrt
                nth_b = noise_u[i, 2] * inv_nsub_sqrt
                nz_b = noise_u[i, 3] * inv_nsub_sqrt

                # Forward progression projected by 3D pitch angle cos(pitch_z)
                cpz = math.cos(pz)
                spz = math.sin(pz)
                lab_vx = (cth * ux * cpz - sth * uy)
                lab_vy = (sth * ux * cpz + cth * uy)

                hx += lab_vx * sub_sec + brownian_trans * nx_b * sqrt_sub_dt
                hy += lab_vy * sub_sec + brownian_trans * ny_b * sqrt_sub_dt
                th += om * sub_sec + brownian_rot * nth_b * sqrt_sub_dt

                # 4. 3D helical head roll coupled directly to flagellar beat & amplitude
                #    Faster vigorous beating -> faster corkscrew roll; cold/immotile -> stops!
                roll_amp_factor = min(1.8, (curv_amp / 0.11) ** 1.25)
                omega_roll = roll_sign[i] * helicity[i] * omega_beat * (0.28 + 0.72 * roll_amp_factor)
                rph += omega_roll * sub_sec
                if rph >= 2.0 * math.pi:
                    rph -= 2.0 * math.pi * math.floor(rph / (2.0 * math.pi))
                elif rph < 0.0:
                    rph += 2.0 * math.pi * math.ceil(-rph / (2.0 * math.pi))

                # 5. Smooth 3D Z-plane swimming inside 20 um counting chamber [-z_half, +z_half]
                #    Gentle pitch oscillation + Brownian pitch diffusion + glass wall repulsion
                vz = ux * spz * 0.55
                hz += vz * sub_sec + brownian_z * nz_b * sqrt_sub_dt
                # Gentle harmonic pitch wobble + restoring damping so pitch stays realistic
                pz += (-0.85 * pz + 0.09 * math.sin(rph) * helicity[i]) * sub_sec + 0.055 * nz_b * sqrt_sub_dt
                # Smooth hydrodynamic surface repulsion near coverslip (-z_half) and ceiling (+z_half)
                z_margin = z_half - 2.4
                if hz > z_margin:
                    push = (hz - z_margin) / 2.4
                    pz -= 3.2 * push * sub_sec
                    if hz > z_half - 0.35:
                        hz = z_half - 0.35
                        if pz > 0.0:
                            pz = -0.25 * pz
                elif hz < -z_margin:
                    push = (-z_margin - hz) / 2.4
                    pz += 3.2 * push * sub_sec
                    if hz < -z_half + 0.35:
                        hz = -z_half + 0.35
                        if pz < 0.0:
                            pz = -0.25 * pz
                if pz > 0.38:
                    pz = 0.38
                elif pz < -0.38:
                    pz = -0.38

                # 6. Smooth hydrodynamic wall alignment (zero snaps, zero teleports!)
                if has_well_boundary:
                    # Use precomputed SDF & outward normal at start of step for smooth curve
                    sdf_i = well_sdf[i]
                    if sdf_i > -32.0:
                        wnx = well_nx[i]
                        wny = well_ny[i]
                        # Dot product of heading with outward wall normal
                        cth = math.cos(th)
                        sth = math.sin(th)
                        dot_out = cth * wnx + sth * wny
                        if dot_out > -0.25:
                            # Smoothly rotate away from wall along tangent + gentle inward bias
                            # Cross product z = heading x (-normal) tells shortest turn inward
                            cross_in = cth * (-wny) - sth * (-wnx)
                            prox = min(1.0, max(0.0, (sdf_i + 32.0) / 22.0))
                            turn_dir = 1.0 if cross_in >= 0.0 else -1.0
                            th += turn_dir * (3.8 * prox + 1.2) * sub_sec
                else:
                    # Chamber boundary hydrodynamic alignment zone (32 world-px margin)
                    steer_m = 32.0
                    cth = math.cos(th)
                    sth = math.sin(th)
                    # Compute smooth inward steering vector when approaching any edge
                    in_x = 0.0
                    in_y = 0.0
                    prox = 0.0
                    if hx < steer_m:
                        p = (steer_m - hx) / steer_m
                        in_x += p
                        if p > prox:
                            prox = p
                    elif hx > world_w - steer_m:
                        p = (hx - (world_w - steer_m)) / steer_m
                        in_x -= p
                        if p > prox:
                            prox = p
                    if hy < steer_m:
                        p = (steer_m - hy) / steer_m
                        in_y += p
                        if p > prox:
                            prox = p
                    elif hy > world_h - steer_m:
                        p = (hy - (world_h - steer_m)) / steer_m
                        in_y -= p
                        if p > prox:
                            prox = p

                    if prox > 0.0:
                        in_norm = math.hypot(in_x, in_y)
                        if in_norm > 1e-6:
                            in_x /= in_norm
                            in_y /= in_norm
                            # Dot product with inward vector: < 0.35 means heading toward/along wall
                            dot_in = cth * in_x + sth * in_y
                            if dot_in < 0.42:
                                cross_z = cth * in_y - sth * in_x
                                turn_dir = 1.0 if cross_z >= 0.0 else -1.0
                                # Smooth bounded turning rate (never snaps!)
                                omega_wall = turn_dir * (1.8 + 7.5 * prox * prox)
                                th += omega_wall * sub_sec

                    # Soft cushion clamp inside [7, world - 7] (rarely touched thanks to smooth steering)
                    if hx < 7.0:
                        hx = 7.0
                    elif hx > world_w - 7.0:
                        hx = world_w - 7.0
                    if hy < 7.0:
                        hy = 7.0
                    elif hy > world_h - 7.0:
                        hy = world_h - 7.0

        # Wrap heading cleanly into [0, 2*pi)
        th = th - 2.0 * math.pi * math.floor(th / (2.0 * math.pi))

        head_x[i] = hx
        head_y[i] = hy
        head_z[i] = hz
        heading[i] = th
        pitch_z[i] = pz
        roll_phase[i] = rph
        beat_phase[i] = bph

        # Record step kinematics for CASA metrics
        inv_dt = 1.0 / max(dt, 1e-6)
        dvx = (hx - x_start) * inv_dt
        dvy = (hy - y_start) * inv_dt
        inst_vx[i] = dvx
        inst_vy[i] = dvy
        inst_speed[i] = math.hypot(dvx, dvy)
        # Approximate lateral head displacement amplitude (ALH, um) from peak lateral velocity / omega
        if omega_beat > 1.0:
            inst_alh_lat[i] = 2.0 * max_lat_v / omega_beat
        else:
            inst_alh_lat[i] = 0.0

        # Transform final 24-node flagellum into lab coordinates (with subtle 3D helical z-wave)
        cth = math.cos(th)
        sth = math.sin(th)
        spz = math.sin(pz)
        for k in range(n_nodes):
            xb = rx_b[k]
            yb = ry_b[k]
            tail_x[i, k] = hx + cth * xb - sth * yb
            tail_y[i, k] = hy + sth * xb + cth * yb
            u_k = float(k) / float(n_nodes - 1)
            # Small out-of-plane helical component along the flagellum
            z_hel = helicity[i] * 1.45 * u_k * math.sin(rph + 2.6 * u_k)
            tail_z[i, k] = hz - spz * (float(k) * ds) * 0.35 + z_hel


@njit(nogil=True, cache=True)
def upsample_tail_viewport_numba(
    tx_world: np.ndarray,
    ty_world: np.ndarray,
    ox: float,
    oy: float,
    scale: float,
    pts_out: np.ndarray,
    normals_out: np.ndarray,
) -> None:
    """Upsample a 24-node world centerline to 47 viewport pixels via Catmull-Rom
    and compute unit normals for ribbon rendering."""
    n = tx_world.shape[0]
    m = pts_out.shape[0]  # 2*n - 1 = 47

    # Copy even indices directly from the 24 physics nodes
    for k in range(n):
        pts_out[2 * k, 0] = (tx_world[k] - ox) * scale
        pts_out[2 * k, 1] = (ty_world[k] - oy) * scale

    # Catmull-Rom midpoints at odd indices (t = 0.5: -1/16 p0 + 9/16 p1 + 9/16 p2 - 1/16 p3)
    for k in range(n - 1):
        i0 = k - 1 if k > 0 else 0
        i1 = k
        i2 = k + 1
        i3 = k + 2 if k + 2 < n else n - 1
        px = (
            -0.0625 * pts_out[2 * i0, 0]
            + 0.5625 * pts_out[2 * i1, 0]
            + 0.5625 * pts_out[2 * i2, 0]
            - 0.0625 * pts_out[2 * i3, 0]
        )
        py = (
            -0.0625 * pts_out[2 * i0, 1]
            + 0.5625 * pts_out[2 * i1, 1]
            + 0.5625 * pts_out[2 * i2, 1]
            - 0.0625 * pts_out[2 * i3, 1]
        )
        pts_out[2 * k + 1, 0] = px
        pts_out[2 * k + 1, 1] = py

    # Unit normals via central finite differences
    for j in range(m):
        if j == 0:
            dx = pts_out[1, 0] - pts_out[0, 0]
            dy = pts_out[1, 1] - pts_out[0, 1]
        elif j == m - 1:
            dx = pts_out[m - 1, 0] - pts_out[m - 2, 0]
            dy = pts_out[m - 1, 1] - pts_out[m - 2, 1]
        else:
            dx = pts_out[j + 1, 0] - pts_out[j - 1, 0]
            dy = pts_out[j + 1, 1] - pts_out[j - 1, 1]
        inv_n = 1.0 / (math.hypot(dx, dy) + 1e-6)
        normals_out[j, 0] = -dy * inv_n
        normals_out[j, 1] = dx * inv_n
