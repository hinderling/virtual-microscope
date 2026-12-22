"""Anisotropic cardiac electrophysiology and 2D viscoelastic syncytium mechanics.

Solves a coupled reaction-diffusion + continuum active-stress PDE on a 2D mesh:
  1. Anisotropic Aliev-Panfilov cardiac action potential (u, v) propagating
     along the swirling myofibrillar fiber director field (Dxx, Dyy, Dxy).
  2. Spontaneous primary pacemaker, optional ectopic arrhythmic focus
     (active when arrhythmia_fraction > 0), and ChR2 optogenetic SLM pacing
     that depolarizes illuminated excitable cells and overdrive-captures
     the syncytium.
  3. Intracellular Ca2+ transient (ca) driving active sarcomeric tension (tension)
     via excitation-contraction coupling (ec_coupling; suppressed by blebbistatin
     while Ca2+ waves keep firing).
  4. 2D Kelvin-Voigt / Navier-Cauchy viscoelastic displacement field (ux, uy)
     driven by the divergence of anisotropic active contractile stress
     sigma_act = sigma0 * tension * (f x f), coupled across neighboring cells
     by shear/bulk elasticity and anchored to the dish by substrate springs.
  5. Local fiber-aligned axial mechanical strain (eps_par), which shortens
     sarcomere spacing during systole and slightly pre-stretches resting
     neighbors ahead of the incoming contraction wave.
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit


@njit(nogil=True, cache=True)
def step_cardiac_pde_and_mechanics(
    u: np.ndarray,
    v: np.ndarray,
    ca: np.ndarray,
    tension: np.ndarray,
    ux: np.ndarray,
    uy: np.ndarray,
    eps_par: np.ndarray,
    Dxx: np.ndarray,
    Dyy: np.ndarray,
    Dxy: np.ndarray,
    c_th: np.ndarray,
    s_th: np.ndarray,
    pm_mask: np.ndarray,
    ec_mask: np.ndarray,
    stim_mask: np.ndarray,
    has_stim: bool,
    ectopic_active: bool,
    n_sub: int,
    dt_tau: float,
    dt_sub_clock: float,
    pm_rate: float,
    ec_rate: float,
    pm_phase: float,
    ec_phase: float,
    du_mult: float,
    stim_strength: float,
    ec_coupling: float,
    ap_k: float,
    ap_a: float,
    ap_eps0: float,
    ap_mu1: float,
    ap_mu2: float,
) -> tuple[float, float, int, int, int]:
    """Advance coupled electrophysiology + Ca2+ + 2D continuum mechanics in-place.

    Returns (pm_phase, ec_phase, pm_fires, ec_fires, slm_fires).
    """
    M = u.shape[0]
    u_next = np.empty_like(u)
    v_next = np.empty_like(v)
    ux_next = np.empty_like(ux)
    uy_next = np.empty_like(uy)
    sxx = np.empty_like(u)
    syy = np.empty_like(u)
    sxy = np.empty_like(u)

    # Continuum elastic-contractile parameters (grid spacing dx = 1 cell = 8 um)
    # Clamped dish rim (u = 0 on outer border), viscoelastic coupling across ~2-3 cells
    mu_el = 0.36         # shear stiffness (elastic coupling between neighbors)
    lam_el = 0.18        # bulk / Lamé first parameter
    k_sub = 0.17         # substrate adhesion restoring spring (crisp diastolic return)
    sigma0 = 8.4         # active anisotropic contractile stress amplitude (um)

    pm_fires = 0
    ec_fires = 0
    slm_fires = 0

    for _ in range(n_sub):
        # 1. Spontaneous primary pacemaker firing
        pm_phase += dt_sub_clock * pm_rate
        if pm_phase >= 1.0:
            pm_phase -= math.floor(pm_phase)
            v_sum = 0.0
            cnt = 0
            for i in range(M):
                for j in range(M):
                    if pm_mask[i, j]:
                        v_sum += v[i, j]
                        cnt += 1
            if cnt > 0 and (v_sum / cnt) < 0.48:
                pm_fires += 1
                for i in range(M):
                    for j in range(M):
                        if pm_mask[i, j] and u[i, j] < 0.96:
                            u[i, j] = 0.96

        # 2. Optional ectopic arrhythmic focus firing
        if ectopic_active:
            ec_phase += dt_sub_clock * ec_rate
            if ec_phase >= 1.0:
                ec_phase -= math.floor(ec_phase)
                v_sum = 0.0
                cnt = 0
                for i in range(M):
                    for j in range(M):
                        if ec_mask[i, j]:
                            v_sum += v[i, j]
                            cnt += 1
                if cnt > 0 and (v_sum / cnt) < 0.48:
                    ec_fires += 1
                    for i in range(M):
                        for j in range(M):
                            if ec_mask[i, j] and u[i, j] < 0.96:
                                u[i, j] = 0.96

        # 3. Optogenetic ChR2 SLM optical pacing (depolarizes excitable ROI cells)
        if has_stim:
            any_fired = False
            for i in range(M):
                for j in range(M):
                    if stim_mask[i, j] and v[i, j] < 0.36 and u[i, j] < 0.85:
                        u_new = u[i, j] + 0.95 * dt_tau * stim_strength * (1.08 - u[i, j])
                        if u_new > 1.0:
                            u_new = 1.0
                        if u[i, j] < 0.45 and u_new >= 0.45:
                            any_fired = True
                        u[i, j] = u_new
            if any_fired:
                slm_fires += 1

        # 4. Anisotropic Aliev-Panfilov reaction-diffusion + Ca2+ + active tension
        for i in range(M):
            im = i - 1 if i > 0 else 0
            ip = i + 1 if i < M - 1 else M - 1
            for j in range(M):
                jm = j - 1 if j > 0 else 0
                jp = j + 1 if j < M - 1 else M - 1

                u0 = u[i, j]
                v0 = v[i, j]

                uxx = u[i, jp] + u[i, jm] - 2.0 * u0
                uyy = u[ip, j] + u[im, j] - 2.0 * u0
                uxy = 0.25 * (u[ip, jp] - u[ip, jm] - u[im, jp] + u[im, jm])
                diff = du_mult * (Dxx[i, j] * uxx + Dyy[i, j] * uyy + 2.0 * Dxy[i, j] * uxy)

                du = diff - ap_k * u0 * (u0 - ap_a) * (u0 - 1.0) - u0 * v0
                eps = ap_eps0 + ap_mu1 * v0 / (u0 + ap_mu2)
                dv = eps * (-v0 - ap_k * u0 * (u0 - ap_a - 1.0))

                un = u0 + dt_tau * du
                if un < 0.0:
                    un = 0.0
                elif un > 1.15:
                    un = 1.15
                vn = v0 + dt_tau * dv
                if vn < 0.0:
                    vn = 0.0
                elif vn > 4.0:
                    vn = 4.0
                u_next[i, j] = un
                v_next[i, j] = vn

                # Intracellular Ca2+ transient (brisk upstroke, clean diastolic decay)
                drive = un - 0.22
                if drive < 0.0:
                    drive = 0.0
                c0 = ca[i, j]
                cn = c0 + dt_tau * (0.92 * drive * (1.0 - c0) - 0.135 * c0)
                if cn < 0.0:
                    cn = 0.0
                elif cn > 1.0:
                    cn = 1.0
                ca[i, j] = cn

                # Excitation-contraction coupling -> active sarcomeric tension
                target_t = cn * ec_coupling
                if target_t > 1.35:
                    target_t = 1.35
                t0 = tension[i, j]
                diff_t = target_t - t0
                rate_t = 0.64 if diff_t > 0.0 else 0.30
                tn = t0 + dt_tau * rate_t * diff_t
                if tn < 0.0:
                    tn = 0.0
                elif tn > 1.35:
                    tn = 1.35
                tension[i, j] = tn

                # Anisotropic active stress tensor along fiber director f = (c_th, s_th)
                ct = c_th[i, j]
                st = s_th[i, j]
                mag = sigma0 * tn
                sxx[i, j] = mag * ct * ct
                syy[i, j] = mag * st * st
                sxy[i, j] = mag * ct * st

        # Swap u, v
        for i in range(M):
            for j in range(M):
                u[i, j] = u_next[i, j]
                v[i, j] = v_next[i, j]

        # 5. 2D Kelvin-Voigt / Navier-Cauchy viscoelastic displacement solver
        # Clamped boundary (i=0, i=M-1, j=0, j=M-1 stay anchored at 0)
        for j in range(M):
            ux_next[0, j] = 0.0
            uy_next[0, j] = 0.0
            ux_next[M - 1, j] = 0.0
            uy_next[M - 1, j] = 0.0
        for i in range(M):
            ux_next[i, 0] = 0.0
            uy_next[i, 0] = 0.0
            ux_next[i, M - 1] = 0.0
            uy_next[i, M - 1] = 0.0

        for i in range(1, M - 1):
            for j in range(1, M - 1):
                ux0 = ux[i, j]
                uy0 = uy[i, j]

                # Divergence of active contractile stress tensor: f_act = div(sigma_act)
                # Pulls surrounding tissue inward toward contracting myofibrils!
                fx = 0.5 * (sxx[i, j + 1] - sxx[i, j - 1]) + 0.5 * (sxy[i + 1, j] - sxy[i - 1, j])
                fy = 0.5 * (sxy[i, j + 1] - sxy[i, j - 1]) + 0.5 * (syy[i + 1, j] - syy[i - 1, j])

                # Elastic shear + bulk restoring forces
                ux_xx = ux[i, j + 1] + ux[i, j - 1] - 2.0 * ux0
                ux_yy = ux[i + 1, j] + ux[i - 1, j] - 2.0 * ux0
                uy_xx = uy[i, j + 1] + uy[i, j - 1] - 2.0 * uy0
                uy_yy = uy[i + 1, j] + uy[i - 1, j] - 2.0 * uy0
                ux_xy = 0.25 * (ux[i + 1, j + 1] - ux[i + 1, j - 1] - ux[i - 1, j + 1] + ux[i - 1, j - 1])
                uy_xy = 0.25 * (uy[i + 1, j + 1] - uy[i + 1, j - 1] - uy[i - 1, j + 1] + uy[i - 1, j - 1])

                el_x = (lam_el + 2.0 * mu_el) * ux_xx + mu_el * ux_yy + (lam_el + mu_el) * uy_xy
                el_y = mu_el * uy_xx + (lam_el + 2.0 * mu_el) * uy_yy + (lam_el + mu_el) * ux_xy

                nx_val = ux0 + dt_tau * (el_x - k_sub * ux0 + fx)
                ny_val = uy0 + dt_tau * (el_y - k_sub * uy0 + fy)

                # Isotropic radial safety clamp at physiological maximum displacement (~5.8 um)
                umag2 = nx_val * nx_val + ny_val * ny_val
                if umag2 > 33.64:  # 5.8^2
                    inv_m = 5.8 / math.sqrt(umag2)
                    nx_val *= inv_m
                    ny_val *= inv_m

                ux_next[i, j] = nx_val
                uy_next[i, j] = ny_val

        for i in range(M):
            for j in range(M):
                ux[i, j] = ux_next[i, j]
                uy[i, j] = uy_next[i, j]

    # 6. Compute local fiber-aligned continuum axial strain eps_par = f . grad(u) . f
    # (negative = systolic compression/shortening, positive = passive pre-stretch)
    inv_2dx = 1.0 / 16.0  # 2 * (512 / 64) = 16 um
    for i in range(M):
        im = i - 1 if i > 0 else 0
        ip = i + 1 if i < M - 1 else M - 1
        for j in range(M):
            jm = j - 1 if j > 0 else 0
            jp = j + 1 if j < M - 1 else M - 1
            dux_dx = (ux[i, jp] - ux[i, jm]) * inv_2dx
            dux_dy = (ux[ip, j] - ux[im, j]) * inv_2dx
            duy_dx = (uy[i, jp] - uy[i, jm]) * inv_2dx
            duy_dy = (uy[ip, j] - uy[im, j]) * inv_2dx
            ct = c_th[i, j]
            st = s_th[i, j]
            ep = ct * ct * dux_dx + st * st * duy_dy + ct * st * (dux_dy + duy_dx)
            if ep > 0.35:
                ep = 0.35
            elif ep < -0.35:
                ep = -0.35
            eps_par[i, j] = ep

    return pm_phase, ec_phase, pm_fires, ec_fires, slm_fires
