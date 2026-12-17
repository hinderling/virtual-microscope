"""wound_healing backend for virtual-microscope (DynamicVoronoiSim with wound).

Realistic epithelial monolayer scratch-wound assay (MDCK / HaCaT / HeLa):
  - Organic irregular scalloped wound margins derived directly from the
    live migrating Voronoi cell fronts (no static ruler-straight stripe).
  - Smooth bare tissue-culture polystyrene substrate with subtle flat-field
    shading and delicate parallel pipette micro-scratches along the wound
    axis (cached once per wound for fast per-frame rendering).
  - Organic multi-lobed lamellipodia and fine filopodial tips extending
    from true leading-edge cells into the bare gap, plus prominent
    organically modulated phase-contrast Becke halos along scalloped bays.
  - Sparse, realistic out-of-focus detached rounded/blebbing dead cells
    (phase-bright core + dark diffraction ring) and subtle cellular
    vesicles near the fresh tear margin.
  - Clean epifluorescence channels: DAPI (mode 1) shows crisp glowing
    chromatin-textured nuclei strictly on the confluent/migrating cell
    sheets flanking a dark cell-free wound gap (at most 2–3 ultra-faint
    pyknotic nuclear specks); membrane/E-cadherin (mode 2) shows crisp
    cell-cell junctions with a clean dark wound gap.
  - Lazy per-channel rendering and pyramid-blurred vectorized overlay for
    fast time-lapse acquisition.
"""

BACKEND_INFO = {
    "description": "Simulates a scratch-wound healing assay with migrating epithelial cells. Supports SLM, temperature, perfusion, and electrode for wound closure studies.",
    "channels": ["phase-contrast", "DAPI", "membrane"],
    "continuous": True,
    "extra_devices": ["SLM", "Temperature", "Perfusion", "Electrode"],
    "specimen": "Epithelial monolayer (scratch-wound assay)",
    "modality": "Phase-contrast + epifluorescence",
    "experiment_guide": (
        "Simulates a classic scratch-wound healing assay. Cells are seeded as a "
        "confluent monolayer, then a vertical scratch wound is created. Track "
        "wound closure over time with phase-contrast time-lapse. Use the "
        "Electrode device to apply an electric field for galvanotaxis. "
        "Temperature and perfusion control cell migration speed."
    ),
    "device_effects": {
        "SLM": "Optogenetic stimulation increases migration speed of illuminated cells",
        "Temperature": "Higher temperature increases migration speed",
        "Perfusion": "Drug mode can inhibit migration",
        "Electrode": "Applies directional electric field for galvanotaxis — cells migrate toward cathode",
    },
    "key_parameters": {
        "n_cells": "Cell count (default 100)",
        "wound_width": "Scratch width in pixels (default 120)",
        "migration_speed": "Base migration speed (default 2.0)",
    },
}

from pathlib import Path

import cv2
import numpy as np

from virtual_microscope._init_standard import load_cfg
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim


# ── Fast pyramid Gaussian blur ────────────────────────────────────────────

def _fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast pyramid Gaussian blur for 2D float32 arrays (~O(1) for large sigma)."""
    if sigma <= 0.3:
        return img
    if sigma < 2.2:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = max(2, 1 << int(np.log2(sigma / 1.4)))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# ── Static bare-substrate & pipette-scratch texture cache ─────────────────

def _build_static_wound_cache(sim, ov_s: int) -> dict:
    """Precompute static bare-plastic substrate, pipette micro-scratches,
    organic modulation fields, and wound envelope at overlay scale ``ov_s``.
    """
    h_ov = sim.height * ov_s
    w_ov = sim.width * ov_s
    region = sim.wound_region
    wound_mask = sim._wound_mask
    seed = int(getattr(sim, "seed", 0))
    rng = np.random.default_rng(seed + 51519)

    # Smooth wound envelope: generously dilated wound mask so we never
    # alter outer frame edges while cleanly covering the entire organic
    # jagged wound margin.
    wm_small = cv2.resize(
        wound_mask.astype(np.float32),
        (sim.width // 2, sim.height // 2),
        interpolation=cv2.INTER_AREA,
    )
    wm_dil = cv2.GaussianBlur(wm_small, (0, 0), 32.0)
    env_small = np.clip(wm_dil * 8.0, 0.0, 1.0)
    wound_env = cv2.resize(env_small, (w_ov, h_ov), interpolation=cv2.INTER_LINEAR)

    # Smooth low-frequency optical flat-field shading + subtle polystyrene grain
    n_low = rng.standard_normal((h_ov // 8, w_ov // 8)).astype(np.float32)
    shading = cv2.resize(
        cv2.GaussianBlur(n_low, (0, 0), 3.2),
        (w_ov, h_ov),
        interpolation=cv2.INTER_LINEAR,
    )
    shading = shading / max(float(shading.std()), 1e-5)

    n_med = rng.standard_normal((h_ov // 4, w_ov // 4)).astype(np.float32)
    med_field = cv2.resize(
        cv2.GaussianBlur(n_med, (0, 0), 1.8),
        (w_ov, h_ov),
        interpolation=cv2.INTER_LINEAR,
    )
    med_field = med_field / max(float(med_field.std()), 1e-5)

    n_fine = rng.standard_normal((h_ov // 2, w_ov // 2)).astype(np.float32)
    fine_grain = cv2.resize(
        cv2.GaussianBlur(n_fine, (0, 0), 0.7),
        (w_ov, h_ov),
        interpolation=cv2.INTER_LINEAR,
    )
    fine_grain = fine_grain / max(float(fine_grain.std()), 1e-5)

    # Delicate parallel pipette micro-scratches etched into tissue-culture
    # plastic along the scratch axis (rectangular scratch wounds only).
    scratch_field = np.zeros((h_ov, w_ov), dtype=np.float32)
    shape, center, size = region
    if shape == "rectangle":
        cx, cy = center
        ww, hh = size
        vertical = hh >= ww
        s_rng = np.random.default_rng(seed + 73731)
        n_grooves = int(s_rng.integers(5, 9))
        # Generate faint continuous parallel micro-grooves with a subtle
        # phase-contrast bright/dark dipole profile.
        bright_layer = np.zeros((h_ov, w_ov), dtype=np.float32)
        dark_layer = np.zeros((h_ov, w_ov), dtype=np.float32)
        base_tilt = float(s_rng.uniform(-0.028, 0.028))  # ~±1.6 deg pipette track
        for g in range(n_grooves):
            # Spread across the inner 80% of the scratch width
            frac = (g + 0.5) / n_grooves + float(s_rng.uniform(-0.06, 0.06))
            offset = (frac - 0.5) * (ww if vertical else hh) * 0.85
            tilt = base_tilt + float(s_rng.uniform(-0.008, 0.008))
            strength = float(s_rng.uniform(4.8, 9.2))
            if g in (n_grooves // 2, n_grooves // 2 - 1):
                strength *= 1.30  # 1-2 slightly clearer central tip grooves
            thick = max(1, int(round(0.75 * ov_s)))
            dipole_shift = max(1, int(round(0.95 * ov_s)))
            if vertical:
                x0 = (cx + offset - 0.5 * sim.height * tilt) * ov_s
                x1 = (cx + offset + 0.5 * sim.height * tilt) * ov_s
                cv2.line(
                    bright_layer,
                    (int(round(x0)), 0),
                    (int(round(x1)), h_ov - 1),
                    strength,
                    thickness=thick,
                    lineType=cv2.LINE_AA,
                )
                cv2.line(
                    dark_layer,
                    (int(round(x0 + dipole_shift)), 0),
                    (int(round(x1 + dipole_shift)), h_ov - 1),
                    strength * 0.85,
                    thickness=thick,
                    lineType=cv2.LINE_AA,
                )
            else:
                y0 = (cy + offset - 0.5 * sim.width * tilt) * ov_s
                y1 = (cy + offset + 0.5 * sim.width * tilt) * ov_s
                cv2.line(
                    bright_layer,
                    (0, int(round(y0))),
                    (w_ov - 1, int(round(y1))),
                    strength,
                    thickness=thick,
                    lineType=cv2.LINE_AA,
                )
                cv2.line(
                    dark_layer,
                    (0, int(round(y0 + dipole_shift))),
                    (w_ov - 1, int(round(y1 + dipole_shift))),
                    strength * 0.85,
                    thickness=thick,
                    lineType=cv2.LINE_AA,
                )
        # Gentle longitudinal modulation so grooves subtly vary along track
        mod_long = np.clip(0.72 + 0.35 * shading, 0.30, 1.20)
        scratch_field = _fast_blur(bright_layer - dark_layer, 0.75 * ov_s) * mod_long

    # Net bare-plastic delta over voronoi.py's neutral 130.0 background:
    # silky ~139–144 bare tissue-culture polystyrene + delicate scratches.
    plastic_delta = (
        10.5
        + 2.6 * shading
        + 1.0 * fine_grain
        + scratch_field
    ).astype(np.float32)

    # Organic modulation for free-edge Becke halo and actin texture
    halo_mod = np.clip(0.82 + 0.34 * med_field, 0.40, 1.38).astype(np.float32)
    lam_tex = (0.55 * med_field + 0.45 * fine_grain).astype(np.float32)

    return {
        "key": (id(wound_mask), region, ov_s),
        "wound_env": wound_env,
        "plastic_delta": plastic_delta,
        "halo_mod": halo_mod,
        "lam_tex": lam_tex,
    }


def _generate_sparse_debris(sim) -> list[dict]:
    """Generate a realistic, sparse population of detached dead cells and
    out-of-focus cellular fragments near the freshly scratched wound margins.

    Real phase-contrast scratch wounds have only a small handful (~8–15)
    of rounded refractile dead/blebbing cells and tiny vesicles in the bare
    gap — NOT hundreds of dense TV-static dots.
    """
    region = getattr(sim, "wound_region", None)
    if region is None:
        return []
    shape, center, size = region
    cx, cy = center
    rng = np.random.default_rng(int(getattr(sim, "seed", 0)) + 92927)
    items: list[dict] = []

    if shape == "rectangle":
        ww, hh = size
        vertical = hh >= ww
        # 5–7 bright refractile detached rounded/blebbing dead cells,
        # mostly hugging within 6–34 wpx of the torn margins.
        n_bright = int(rng.integers(5, 8))
        for k in range(n_bright):
            side = -1.0 if (k % 2 == 0) else 1.0
            if k < n_bright - 1:
                margin_in = float(rng.uniform(4.0, min(32.0, ww * 0.42)))
                if vertical:
                    x = cx + side * (ww * 0.5 - margin_in)
                    y = float(rng.uniform(max(14.0, cy - hh * 0.48), min(sim.height - 14.0, cy + hh * 0.48)))
                else:
                    y = cy + side * (hh * 0.5 - margin_in)
                    x = float(rng.uniform(max(14.0, cx - ww * 0.48), min(sim.width - 14.0, cx + ww * 0.48)))
            else:
                # 1 occasional floating refractile cell closer to mid-gap
                x = float(cx + rng.uniform(-ww * 0.25, ww * 0.25))
                y = float(rng.uniform(max(20.0, cy - hh * 0.45), min(sim.height - 20.0, cy + hh * 0.45)))
            items.append({
                "kind": "refractile",
                "x": x,
                "y": y,
                "r": float(rng.uniform(2.2, 4.0)),
                "bright": float(rng.uniform(68.0, 96.0)),
                "ring": float(rng.uniform(40.0, 56.0)),
                "bleb": bool(rng.random() < 0.35),
                "bleb_ang": float(rng.uniform(0.0, 2.0 * np.pi)),
                "has_dapi": bool(k < 2),  # at most 2 ultra-faint pyknotic specks
                "dapi_val": int(rng.integers(24, 44)),
                "drift": (float(rng.normal(0.0, 0.12)), float(rng.normal(0.0, 0.15))),
            })

        # 5–8 subtle small out-of-focus cellular fragments / vesicles
        n_ves = int(rng.integers(5, 9))
        for _ in range(n_ves):
            if vertical:
                x = float(cx + rng.uniform(-ww * 0.44, ww * 0.44))
                y = float(rng.uniform(max(12.0, cy - hh * 0.48), min(sim.height - 12.0, cy + hh * 0.48)))
            else:
                x = float(rng.uniform(max(12.0, cx - ww * 0.48), min(sim.width - 12.0, cx + ww * 0.48)))
                y = float(cy + rng.uniform(-hh * 0.44, hh * 0.44))
            items.append({
                "kind": "vesicle",
                "x": x,
                "y": y,
                "r": float(rng.uniform(1.0, 2.2)),
                "shade": float(rng.uniform(18.0, 34.0)),
                "has_dapi": False,
                "drift": (float(rng.normal(0.0, 0.10)), float(rng.normal(0.0, 0.12))),
            })
    elif shape == "circle":
        rad = float(size[0] if isinstance(size, tuple) else size)
        n_bright = int(rng.integers(3, 6))
        for k in range(n_bright):
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            rr = float(rng.uniform(0.35, 0.85) * rad)
            items.append({
                "kind": "refractile",
                "x": float(cx + rr * np.cos(ang)),
                "y": float(cy + rr * np.sin(ang)),
                "r": float(rng.uniform(2.2, 3.8)),
                "bright": float(rng.uniform(68.0, 96.0)),
                "ring": float(rng.uniform(40.0, 56.0)),
                "bleb": bool(rng.random() < 0.35),
                "bleb_ang": float(rng.uniform(0.0, 2.0 * np.pi)),
                "has_dapi": bool(k < 2),
                "dapi_val": int(rng.integers(24, 42)),
                "drift": (float(rng.normal(0.0, 0.10)), float(rng.normal(0.0, 0.10))),
            })
        n_ves = int(rng.integers(4, 7))
        for _ in range(n_ves):
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            rr = float(rng.uniform(0.15, 0.85) * rad)
            items.append({
                "kind": "vesicle",
                "x": float(cx + rr * np.cos(ang)),
                "y": float(cy + rr * np.sin(ang)),
                "r": float(rng.uniform(1.0, 2.0)),
                "shade": float(rng.uniform(18.0, 32.0)),
                "has_dapi": False,
                "drift": (float(rng.normal(0.0, 0.08)), float(rng.normal(0.0, 0.08))),
            })
    return items


# ── Organic leading-edge lamellipodia & filopodia ─────────────────────────

def _sample_bilinear(field: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinearly sample a 2D float32 array at continuous coordinates ``(xs, ys)``."""
    h, w = field.shape
    x = np.clip(xs, 0.0, float(w - 1))
    y = np.clip(ys, 0.0, float(h - 1))
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    v00 = field[y0, x0]
    v10 = field[y0, x1]
    v01 = field[y1, x0]
    v11 = field[y1, x1]
    return (
        v00 * (1.0 - fx) * (1.0 - fy)
        + v10 * fx * (1.0 - fy)
        + v01 * (1.0 - fx) * fy
        + v11 * fx * fy
    )


def _render_leading_edge_protrusions(
    sim,
    cell_u8: np.ndarray,
    bare_gap: np.ndarray,
    wound_env: np.ndarray,
    ov_s: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render organic ruffled lamellipodia, fine filopodial tips, and subtle
    polarized actin stress fibers for true free-edge cells bordering the wound.

    Uses continuous bilinear gap-exposure weights and time-filtered per-cell
    protrusion state driven by continuous ``sim._time`` so high-framerate
    (``dt=0.1``–``0.25``) and normal-framerate (``dt=1.0``) videos animate
    smoothly with zero popping or snapping.

    Returns ``(lam_mask, filo_mask, stress_field)`` as 2D float32 arrays at
    overlay scale ``ov_s``.
    """
    h_ov, w_ov = cell_u8.shape
    lam_u8 = np.zeros((h_ov, w_ov), dtype=np.uint8)
    filo_u8 = np.zeros((h_ov, w_ov), dtype=np.uint8)
    stress_u8 = np.zeros((h_ov, w_ov), dtype=np.uint8)

    # Smooth continuous gap-proximity field (0 inside sheet, ~0.5 on free edge, ~1 in gap)
    gap_prox = _fast_blur(bare_gap, 3.2 * ov_s)

    renderable = getattr(sim, "_renderable", None)
    seed = int(getattr(sim, "seed", 0))
    cur_time = float(getattr(sim, "_time", 0.0))
    created_time = float(getattr(sim, "_wound_created_time", cur_time))
    mig_time = max(0.0, cur_time - created_time)
    # Nascent spreading ruffles at t=0 -> fuller protruding leader fans as cells migrate
    mig_scale = 0.65 + 0.55 * min(1.0, mig_time / 18.0)

    # Smooth per-cell protrusion state dictionary
    lam_state = getattr(sim, "_wound_lam_state", None)
    if lam_state is None:
        lam_state = {}
        sim._wound_lam_state = lam_state
    last_time = getattr(sim, "_wound_lam_last_time", None)
    is_init = last_time is None
    if is_init:
        dt_elapsed = 0.0
        alpha_amp = 1.0
        alpha_geom = 1.0
        alpha_filo = 1.0
    else:
        dt_elapsed = max(0.0, cur_time - float(last_time))
        if dt_elapsed > 0.0:
            alpha_amp = float(1.0 - np.exp(-dt_elapsed / 2.2))
            alpha_geom = float(1.0 - np.exp(-dt_elapsed / 1.6))
            alpha_filo = float(1.0 - np.exp(-dt_elapsed / 2.6))
        else:
            alpha_amp = 0.0
            alpha_geom = 0.0
            alpha_filo = 0.0

    # Estimate typical cell radius for proportional lamellipodia sizing
    area_per_cell = (sim.width * sim.height) / max(1, sim.n_cells)
    cell_r_typ = float(np.sqrt(area_per_cell / np.pi))

    # Exposure arc-length smoothstep thresholds (world px)
    s_lo = 0.22 * cell_r_typ
    s_hi = 0.85 * cell_r_typ
    s_range = max(s_hi - s_lo, 1.0)

    # Base fan angle parameter (half-fan centered on outward normal)
    n_arc = 18
    u_param = np.linspace(-1.0, 1.0, n_arc, dtype=np.float32)
    bell = np.maximum(0.0, np.cos(0.5 * np.pi * u_param)) ** 1.15  # 0 at ends, 1 at apex

    n_polys = min(len(sim.render_polygons), sim.n_cells)
    seen_cells: set[int] = set()

    for i in range(n_polys):
        poly = sim.render_polygons[i]
        if len(poly) < 3:
            continue
        if renderable is not None and not renderable[i]:
            continue
        # Use continuous Voronoi seed center (not unweighted vertex mean cell_centroids,
        # which jumps when a short Voronoi edge appears/disappears).
        cx, cy = float(sim.centers[i, 0]), float(sim.centers[i, 1])
        icx = max(0, min(w_ov - 1, int(round(cx * ov_s))))
        icy = max(0, min(h_ov - 1, int(round(cy * ov_s))))
        if wound_env[icy, icx] < 0.05 and i not in lam_state:
            continue

        # Continuous bilinear gap-exposure weight per vertex, weighted by local
        # perimeter arc length so vertex-count changes never cause snapping.
        pts_ov = poly * ov_s
        g_vals = _sample_bilinear(gap_prox, pts_ov[:, 0], pts_ov[:, 1])
        w_raw = np.clip((g_vals - 0.14) / 0.36, 0.0, 1.0)
        w_v = w_raw * w_raw * (3.0 - 2.0 * w_raw)

        prev_p = np.roll(poly, 1, axis=0)
        next_p = np.roll(poly, -1, axis=0)
        ds = 0.5 * (
            np.linalg.norm(poly - prev_p, axis=1)
            + np.linalg.norm(next_p - poly, axis=1)
        )
        w = w_v * ds
        w_sum = float(w.sum())

        exp_t = float(np.clip((w_sum - s_lo) / s_range, 0.0, 1.0))
        target_amp = exp_t * exp_t * (3.0 - 2.0 * exp_t)

        # Compute continuous geometry targets whenever cell has measurable gap weight
        has_geom = False
        target_ux = 1.0
        target_uy = 0.0
        target_off_x = 0.0
        target_off_y = 0.0
        target_half_span = 4.5
        if w_sum > 1e-3:
            mid = (poly * w[:, None]).sum(axis=0) / w_sum
            dx_m = float(mid[0]) - cx
            dy_m = float(mid[1]) - cy
            dnorm = float(np.hypot(dx_m, dy_m))
            if dnorm >= 1.5:
                has_geom = True
                target_ux = dx_m / dnorm
                target_uy = dy_m / dnorm
                target_off_x = dx_m
                target_off_y = dy_m
                tx_t, ty_t = -target_uy, target_ux
                rel = poly - mid[None, :]
                proj_t = rel[:, 0] * tx_t + rel[:, 1] * ty_t
                var_t = float((w * proj_t * proj_t).sum() / w_sum)
                # 1.45 * std matches 0.42 * (max - min) for a uniform edge, smoothly
                span_raw = 1.45 * float(np.sqrt(max(var_t, 0.0)))
                target_half_span = max(4.5, min(cell_r_typ * 0.85, span_raw))
        if not has_geom:
            target_amp = 0.0

        # Update or initialize smooth per-cell protrusion state
        st = lam_state.get(i)
        target_filo_amp = target_amp * (0.45 + 0.55 * min(1.0, mig_time / 12.0))
        if st is None:
            if target_amp <= 0.005 or not has_geom:
                continue
            if is_init:
                init_amp = target_amp
                init_filo = target_filo_amp
            else:
                # Newly emerging free-edge cell grows smoothly from 0
                init_amp = alpha_amp * target_amp
                init_filo = alpha_filo * target_filo_amp
            st = {
                "amp": init_amp,
                "filo_amp": init_filo,
                "ux": target_ux,
                "uy": target_uy,
                "off_x": target_off_x,
                "off_y": target_off_y,
                "half_span": target_half_span,
            }
            lam_state[i] = st
        else:
            if dt_elapsed > 0.0:
                st["amp"] += alpha_amp * (target_amp - st["amp"])
                st["filo_amp"] += alpha_filo * (target_filo_amp - st["filo_amp"])
                if has_geom:
                    ux_new = st["ux"] + alpha_geom * (target_ux - st["ux"])
                    uy_new = st["uy"] + alpha_geom * (target_uy - st["uy"])
                    un = float(np.hypot(ux_new, uy_new))
                    if un > 1e-4:
                        st["ux"] = ux_new / un
                        st["uy"] = uy_new / un
                    st["off_x"] += alpha_geom * (target_off_x - st["off_x"])
                    st["off_y"] += alpha_geom * (target_off_y - st["off_y"])
                    st["half_span"] += alpha_geom * (target_half_span - st["half_span"])

        seen_cells.add(i)
        amp = float(st["amp"])
        if amp < 0.015:
            if target_amp <= 0.005:
                lam_state.pop(i, None)
            continue

        ux, uy = float(st["ux"]), float(st["uy"])
        tx, ty = -uy, ux  # tangent along wound margin

        # Deterministic per-cell protrusion phenotype (stable across steps)
        crng = np.random.default_rng(seed + i * 7907 + 313)

        # Subtle intracellular F-actin stress fibers aligned toward the wound
        n_fibers = int(crng.integers(2, 4))
        for _ in range(n_fibers):
            lat = float(crng.uniform(-0.35, 0.35)) * cell_r_typ
            rear = float(crng.uniform(-0.45, 0.05)) * cell_r_typ
            flen = float(crng.uniform(0.32, 0.62)) * cell_r_typ
            ang_jit = float(crng.normal(0.0, 0.14))
            s_val = int(round(int(crng.integers(140, 230)) * amp))
            if s_val < 4:
                continue
            ca, sa = float(np.cos(ang_jit)), float(np.sin(ang_jit))
            fx = ux * ca - uy * sa
            fy = ux * sa + uy * ca
            sx = cx + ux * rear + tx * lat
            sy = cy + uy * rear + ty * lat
            ex = sx + fx * flen
            ey = sy + fy * flen
            cv2.line(
                stress_u8,
                (int(round(sx * ov_s)), int(round(sy * ov_s))),
                (int(round(ex * ov_s)), int(round(ey * ov_s))),
                s_val,
                max(1, int(round(0.65 * ov_s))),
                cv2.LINE_AA,
            )

        # ~65% of free-edge cells extend an organic ruffled lamellipodium;
        # the remaining ~35% stay as crisp concave scalloped bays (as in
        # real MDCK scratch-wound microscopy!).
        if crng.random() > 0.65:
            continue

        half_span = float(st["half_span"]) * (0.45 + 0.55 * amp)

        is_leader = crng.random() < 0.30
        reach_base = (
            float(crng.uniform(0.45, 0.80)) if is_leader
            else float(crng.uniform(0.22, 0.46))
        ) * cell_r_typ * mig_scale
        reach_base = max(3.5, min(19.0, reach_base))

        # Smooth multi-lobed organic ruffle harmonics + gentle continuous motion
        h1 = float(crng.uniform(-0.22, 0.22))
        h2 = float(crng.uniform(-0.16, 0.16))
        p1 = float(crng.uniform(0.0, 2.0 * np.pi))
        p2 = float(crng.uniform(0.0, 2.0 * np.pi))
        skew = float(crng.uniform(-0.25, 0.25))

        p1_t = p1 + 0.14 * mig_time
        p2_t = p2 - 0.19 * mig_time
        breathe = 1.0 + 0.07 * float(np.sin(0.20 * mig_time + p1))
        reach = reach_base * amp * breathe

        # Anchor slightly inside cell body so fan merges seamlessly with cell edge
        anchor_x = cx + float(st["off_x"]) - ux * 2.2
        anchor_y = cy + float(st["off_y"]) - uy * 2.2

        # Outer ruffled arc + inner anchor arc
        lobe_mod = np.clip(
            1.0 + h1 * np.sin(np.pi * u_param + p1_t) + h2 * np.cos(2.0 * np.pi * u_param + p2_t),
            0.45, 1.45,
        )
        out_r = reach * bell * lobe_mod
        lat_u = (u_param + skew * (1.0 - u_param * u_param)) * half_span

        outer_x = anchor_x + tx * lat_u + ux * (out_r + 2.2)
        outer_y = anchor_y + ty * lat_u + uy * (out_r + 2.2)
        inner_x = anchor_x + tx * (u_param[::-1] * half_span * 0.90)
        inner_y = anchor_y + ty * (u_param[::-1] * half_span * 0.90)

        fan = np.column_stack([
            np.concatenate([outer_x, inner_x]),
            np.concatenate([outer_y, inner_y]),
        ])
        lam_val = int(round(255.0 * min(1.0, amp * 1.25)))
        if lam_val >= 2:
            poly_i32 = np.rint(fan * ov_s).astype(np.int32)
            if lam_val >= 253:
                cv2.fillPoly(lam_u8, [poly_i32], 255, lineType=cv2.LINE_AA)
            else:
                # Avoid overwriting a brighter neighboring fan
                tmp = np.zeros_like(lam_u8)
                cv2.fillPoly(tmp, [poly_i32], lam_val, lineType=cv2.LINE_AA)
                np.maximum(lam_u8, tmp, out=lam_u8)

        # Occasional delicate tapered filopodial tip / microspike on leader fans
        filo_amp = float(st["filo_amp"])
        if is_leader and crng.random() < 0.65:
            n_tips = int(crng.integers(1, 3))
            for _ in range(n_tips):
                k_pt = int(crng.integers(4, n_arc - 4))
                tip_ang = float(crng.normal(0.0, 0.35))
                flen_base = float(crng.uniform(3.5, 8.0))
                p_tip = float(crng.uniform(0.0, 2.0 * np.pi))
                flen = flen_base * mig_scale * filo_amp
                filo_val = int(round(210.0 * filo_amp))
                if filo_amp < 0.05 or flen < 0.8 or filo_val < 6:
                    continue
                bx, by = float(outer_x[k_pt]), float(outer_y[k_pt])
                tip_ang_t = tip_ang + 0.10 * float(np.sin(0.24 * mig_time + p_tip))
                ca, sa = float(np.cos(tip_ang_t)), float(np.sin(tip_ang_t))
                fx = ux * ca - uy * sa
                fy = ux * sa + uy * ca
                cv2.line(
                    filo_u8,
                    (int(round(bx * ov_s)), int(round(by * ov_s))),
                    (int(round((bx + fx * flen) * ov_s)), int(round((by + fy * flen) * ov_s))),
                    filo_val,
                    max(1, int(round(0.70 * ov_s))),
                    cv2.LINE_AA,
                )

    # Prune stale cells no longer renderable
    for stale_id in [cid for cid in lam_state if cid not in seen_cells]:
        lam_state.pop(stale_id, None)

    sim._wound_lam_last_time = cur_time

    lam_mask = _fast_blur(lam_u8.astype(np.float32) * (1.0 / 255.0), 0.70 * ov_s)
    lam_mask *= bare_gap  # strictly outside neighboring cells
    filo_mask = _fast_blur(filo_u8.astype(np.float32) * (1.0 / 255.0), 0.45 * ov_s)
    filo_mask *= bare_gap
    stress_field = _fast_blur(stress_u8.astype(np.float32) * (1.0 / 255.0), 0.55 * ov_s)
    stress_field *= (cell_u8.astype(np.float32) * (1.0 / 255.0))
    return lam_mask, filo_mask, stress_field


# ── Main per-channel wound realism overlay ────────────────────────────────

def _wound_realism_overlay(sim, base_img, mode):
    """Apply realistic scratch-wound microscopy optics to a full-res channel.

    - mode 0 (phase-contrast):
        Smooth bare tissue-culture plastic with faint parallel pipette
        micro-scratches, organic leading-edge lamellipodia & filopodia,
        prominent organically modulated phase-contrast Becke halo hugging
        the true scalloped cell borders, and sparse detached refractile
        dead-cell debris.
    - mode 1 (DAPI):
        Clean dark cell-free wound gap flanked by glowing nuclei, with at
        most 2 ultra-faint pyknotic nuclear debris specks in bare gap.
    - mode 2 (membrane / E-cadherin):
        Clean dark cell-free wound gap with organic cell-cell junctions.
    """
    region = getattr(sim, "wound_region", None)
    wound_mask = getattr(sim, "_wound_mask", None)
    if wound_mask is None or region is None:
        return base_img

    s = int(getattr(sim, "internal_scale", 1))
    h_i, w_i = base_img.shape[:2]

    # ---- Mode 2 (membrane): keep clean dark cell-free wound gap ----
    if mode == 2:
        return base_img

    # ---- Mode 1 (DAPI): clean dark gap + at most 2 ultra-faint pyknotic specks ----
    if mode == 1:
        debris = getattr(sim, "_wound_sparse_debris", None)
        if not debris:
            return base_img
        cur_time = float(getattr(sim, "_time", 0.0))
        created_time = float(getattr(sim, "_wound_created_time", cur_time))
        mig_time = max(0.0, cur_time - created_time)
        alive_centers = sim.centers[sim.alive[: sim.n_cells]]
        out = None
        for d in debris:
            if not d.get("has_dapi", False):
                continue
            dx, dy = d["drift"]
            px = d["x"] + dx * min(mig_time, 20.0)
            py = d["y"] + dy * min(mig_time, 20.0)
            # Smoothly fade out once migrating cells approach
            vis = 1.0
            if len(alive_centers) > 0:
                d2 = (alive_centers[:, 0] - px) ** 2 + (alive_centers[:, 1] - py) ** 2
                d_min = float(np.sqrt(d2.min()))
                vis = float(np.clip((d_min - 14.0) / 8.0, 0.0, 1.0))
                if vis < 0.05:
                    continue
            ix, iy = int(round(px * s)), int(round(py * s))
            ir = max(1, int(round(d["r"] * 0.45 * s)))
            if 0 <= ix < w_i and 0 <= iy < h_i:
                if out is None:
                    out = base_img.copy()
                val = int(round(int(d["dapi_val"]) * vis))
                col = (val, val, val) if out.ndim == 3 else val
                cv2.circle(out, (ix, iy), ir, col, -1, cv2.LINE_AA)
        return out if out is not None else base_img

    if mode != 0:
        return base_img

    # ---- Mode 0 (phase-contrast): fast vectorized overlay at world scale ----
    ov_s = 1
    h_ov = sim.height * ov_s
    w_ov = sim.width * ov_s

    cache = getattr(sim, "_wound_static_cache", None)
    cache_key = (id(wound_mask), region, ov_s)
    if cache is None or cache.get("key") != cache_key:
        cache = _build_static_wound_cache(sim, ov_s)
        sim._wound_static_cache = cache

    wound_env = cache["wound_env"]
    plastic_delta = cache["plastic_delta"]
    halo_mod = cache["halo_mod"]
    lam_tex = cache["lam_tex"]

    # 1. Exact organic cell-covered mask from live render_polygons
    renderable = getattr(sim, "_renderable", None)
    cell_u8 = np.zeros((h_ov, w_ov), dtype=np.uint8)
    vis_polys = [
        np.rint(poly * ov_s).astype(np.int32)
        for i, poly in enumerate(sim.render_polygons[: sim.n_cells])
        if len(poly) >= 3 and (renderable is None or renderable[i])
    ]
    if vis_polys:
        cv2.fillPoly(cell_u8, vis_polys, 255, lineType=cv2.LINE_AA)

    cell_mask = cell_u8.astype(np.float32) * (1.0 / 255.0)
    bare_gap = (1.0 - cell_mask) * wound_env

    # 2. Organic leading-edge lamellipodia, filopodia, and subtle stress fibers
    lam_mask, filo_mask, stress_field = _render_leading_edge_protrusions(
        sim, cell_u8, bare_gap, wound_env, ov_s,
    )

    # 3. Assemble smooth delta + lamellipodium-alpha fields at overlay scale.
    # Adding delta to base_img preserves voronoi.py's vignette, sensor noise,
    # and full-res cell interiors; alpha-blending lamellipodia cleanly melts
    # voronoi.py's free-edge Becke wall where a translucent lamellipodium
    # extends continuously out of the parent cell body.
    delta = np.zeros((h_ov, w_ov), dtype=np.float32)

    # 3a. Bare tissue-culture plastic + pipette micro-scratches (only where no cell/lamellipodium)
    bare_plastic = bare_gap * np.clip(1.0 - lam_mask * 1.15, 0.0, 1.0)
    delta += plastic_delta * bare_plastic

    # 3b. Translucent flat lamellipodial sheets & delicate filopodial tips
    has_lam = float(lam_mask.max()) > 0.01
    lam_alpha = np.zeros((h_ov, w_ov), dtype=np.float32)
    lam_target = np.zeros((h_ov, w_ov), dtype=np.float32)
    if has_lam:
        # Smooth feathered alpha so the lamellipodium merges organically into
        # its parent cell edge and fades softly onto bare plastic.
        lam_blur = _fast_blur(lam_mask, 1.25 * ov_s)
        lam_rim = np.maximum(lam_mask - lam_blur, 0.0) * 2.1
        lam_alpha = np.clip(lam_mask * 0.90, 0.0, 0.92)
        # Translucent sheet ~114–124 (darker than ~140 plastic, lighter than thick cell body)
        lam_target = np.clip(
            118.0 + 5.0 * lam_tex - 18.0 * lam_rim,
            78.0, 145.0,
        )
        # Soft outer phase-contrast halo around the tip of the lamellipodium
        lam_outer_halo = np.maximum(_fast_blur(lam_mask, 2.2 * ov_s) - lam_mask, 0.0) * bare_plastic
        delta += 34.0 * lam_outer_halo * halo_mod
    if float(filo_mask.max()) > 0.01:
        delta -= 18.0 * filo_mask

    # Subtle F-actin polarization streaks inside leading-edge cell bodies
    delta -= 6.5 * stress_field

    # 3c. Silky, organically modulated phase-contrast Becke halo hugging
    # the retracted concave cell bays (suppressed under protruding lamellipodia
    # so the lamellipodium blends seamlessly out of the cell body).
    halo_wide = _fast_blur(cell_mask, 2.7 * ov_s)
    halo_tight = _fast_blur(cell_mask, 0.75 * ov_s)
    becke = np.maximum(halo_wide - halo_tight, 0.0) * bare_plastic
    delta += 76.0 * becke * halo_mod

    # Subtle dark internal phase rim just inside non-lamellipodial free borders
    lam_near = _fast_blur(lam_mask, 1.8 * ov_s) if has_lam else 0.0
    bay_weight = np.clip(1.0 - 2.2 * lam_near, 0.0, 1.0)
    inner_rim = np.maximum(halo_tight - halo_wide, 0.0) * cell_mask * wound_env * bay_weight
    delta -= 24.0 * inner_rim

    # 3d. Sparse realistic detached dead cells & subtle out-of-focus vesicles
    debris = getattr(sim, "_wound_sparse_debris", None)
    if debris:
        cur_time = float(getattr(sim, "_time", 0.0))
        created_time = float(getattr(sim, "_wound_created_time", cur_time))
        mig_time = max(0.0, cur_time - created_time)
        deb_bright = np.zeros((h_ov, w_ov), dtype=np.float32)
        deb_dark = np.zeros((h_ov, w_ov), dtype=np.float32)

        for d in debris:
            dx, dy = d["drift"]
            px = d["x"] + dx * min(mig_time, 20.0)
            py = d["y"] + dy * min(mig_time, 20.0)
            ix, iy = int(round(px * ov_s)), int(round(py * ov_s))
            if not (0 <= ix < w_ov and 0 <= iy < h_ov):
                continue
            # Smoothly fade out as migrating cells cover that location
            vis = float(np.clip((bare_plastic[iy, ix] - 0.35) / 0.45, 0.0, 1.0))
            if vis < 0.02:
                continue
            if d["kind"] == "refractile":
                ir = max(2, int(round(d["r"] * ov_s)))
                br_val = float(d.get("bright", 82.0)) * vis
                rg_val = float(d.get("ring", 48.0)) * vis
                # Outer dark phase-diffraction ring + glowing bright refractile core
                cv2.circle(
                    deb_dark, (ix, iy),
                    ir + max(1, int(round(0.8 * ov_s))),
                    rg_val, max(1, int(round(1.15 * ov_s))), cv2.LINE_AA,
                )
                cv2.circle(
                    deb_bright, (ix, iy),
                    max(1, int(round(ir * 0.88))),
                    br_val, -1, cv2.LINE_AA,
                )
                if d.get("bleb", False):
                    ang = d["bleb_ang"]
                    bx = int(round((px + np.cos(ang) * d["r"] * 0.85) * ov_s))
                    by = int(round((py + np.sin(ang) * d["r"] * 0.85) * ov_s))
                    br = max(1, int(round(d["r"] * 0.52 * ov_s)))
                    cv2.circle(deb_dark, (bx, by), br + 1, rg_val * 0.8, max(1, ov_s), cv2.LINE_AA)
                    cv2.circle(deb_bright, (bx, by), br, br_val * 0.82, -1, cv2.LINE_AA)
            else:
                ir = max(1, int(round(d["r"] * ov_s)))
                cv2.circle(deb_dark, (ix, iy), ir, float(d["shade"]) * vis, -1, cv2.LINE_AA)

        # Out-of-focus optical softness for floating detached debris + faint outer halo
        deb_bright_s = _fast_blur(deb_bright, 0.90 * ov_s)
        deb_outer = 0.25 * _fast_blur(deb_bright, 2.4 * ov_s)
        deb_dark_s = _fast_blur(deb_dark, 0.85 * ov_s)
        delta += (deb_bright_s + deb_outer - deb_dark_s) * bare_plastic

    # 4. Fast uint8 SIMD compositing (avoids allocating full-res float32 arrays)
    is_3ch = base_img.ndim == 3
    gray_u8 = base_img[:, :, 0] if is_3ch else base_img

    # Blend translucent lamellipodia first (replaces base Becke wall seamlessly
    # while preserving fine camera noise via 10% base pass-through)
    if has_lam:
        # Compute lamellipodium residual directly against downsampled base_img
        # so the full-res blend is still a single fast uint8 add/subtract!
        base_ov = cv2.resize(gray_u8, (w_ov, h_ov), interpolation=cv2.INTER_AREA).astype(np.float32)
        delta += lam_alpha * (lam_target - base_ov)

    pos_ov = np.clip(delta, 0.0, 255.0).astype(np.uint8)
    neg_ov = np.clip(-delta, 0.0, 255.0).astype(np.uint8)
    if (h_ov, w_ov) != (h_i, w_i):
        pos_full = cv2.resize(pos_ov, (w_i, h_i), interpolation=cv2.INTER_LINEAR)
        neg_full = cv2.resize(neg_ov, (w_i, h_i), interpolation=cv2.INTER_LINEAR)
    else:
        pos_full = pos_ov
        neg_full = neg_ov

    out_u8 = cv2.subtract(cv2.add(gray_u8, pos_full), neg_full)
    return cv2.cvtColor(out_u8, cv2.COLOR_GRAY2BGR) if is_3ch else out_u8


# ── Render & wound-creation hooks ─────────────────────────────────────────

def _patch_render_for_wound(sim):
    """Wrap ``sim._render_for_mode`` for lazy per-channel rendering and
    realistic scratch-wound post-processing.
    """
    if getattr(sim, "_wound_render_patched", False):
        return
    base_render = sim._render_for_mode

    def patched(mode):
        # Fast lazy single-channel path when no multi-channel coupling is active
        simple_pipeline = (
            mode in (0, 1, 2)
            and not getattr(sim, "live_pipeline", False)
            and not getattr(sim, "crosstalk", None)
            and not getattr(sim, "_spectral_bleed_enabled", False)
            and not getattr(sim, "_transloc_enabled", False)
            and not getattr(sim, "_render_hooks", None)
            and not (mode == 1 and getattr(sim, "_nuc_z_layers", None) is not None)
        )

        if simple_pipeline:
            if mode == 0:
                if sim._bf_full is None:
                    sim._bf_full = sim._render_bf_full()
                img = sim._bf_full
            elif mode == 1:
                if sim._nuc_full is None:
                    sim._nuc_full = sim._render_nuc_full()
                img = sim._nuc_full
            else:
                if sim._mem_full is None:
                    sim._mem_full = sim._render_mem_full()
                img = sim._mem_full
        else:
            img = base_render(mode)

        keys = getattr(sim, "_wound_overlay_keys", None)
        if keys is None:
            keys = {}
            sim._wound_overlay_keys = keys
        ck = (sim.frame_count, id(img))
        if keys.get(mode) == ck:
            return img

        new_img = _wound_realism_overlay(sim, img, mode)
        if mode == 0:
            sim._bf_full = new_img
        elif mode == 1:
            sim._nuc_full = new_img
        elif mode == 2:
            sim._mem_full = new_img
        keys[mode] = (sim.frame_count, id(new_img))
        return new_img

    sim._render_for_mode = patched
    sim._wound_render_patched = True


def _patch_create_wound(sim):
    """Wrap ``sim.create_wound`` so every scratch wound replaces the dense
    uniform debris array with sparse realistic debris and resets caches.
    """
    if getattr(sim, "_wound_create_patched", False):
        return
    base_create_wound = sim.create_wound

    def wrapped_create_wound(*args, **kwargs):
        res = base_create_wound(*args, **kwargs)
        # Clear voronoi.py's dense ~120 pepper-dot debris; our overlay draws
        # sparse, realistic detached refractile dead cells and vesicles.
        sim._wound_debris = []
        sim._wound_sparse_debris = _generate_sparse_debris(sim)
        sim._wound_created_frame = int(getattr(sim, "frame_count", 0))
        sim._wound_created_time = float(getattr(sim, "_time", 0.0))
        sim._wound_lam_state = {}
        sim._wound_lam_last_time = None
        sim._wound_static_cache = None
        sim._wound_overlay_keys = {}
        # Recompute tessellation immediately so t=0 uses the exact phantom
        # cushion with zero jump on the first step().
        sim._recompute_tissue()
        sim._tx_geometry_version = getattr(sim, "_tx_geometry_version", 0) + 1
        sim._tx_fields_cache = None
        return res

    sim.create_wound = wrapped_create_wound
    sim._wound_create_patched = True


class WoundHealingSim(DynamicVoronoiSim):
    """DynamicVoronoiSim subclass for scratch-wound assays with modular rig support."""

    def _recompute_tissue(self):
        super()._recompute_tissue()
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None

    def on_mount(self, rig) -> None:
        """Auto-cut a centered scratch wound when mounted directly onto a MicroscopeRig."""
        if getattr(self, "wound_region", None) is None:
            kw = getattr(self, "_wound_init_kwargs", None) or {}
            wound_width = int(kw.get("wound_width", 120))
            for _ in range(5):
                self.step(dt=1.0)
            self._wound_init_state = {
                "centers": self.centers.copy(),
                "alive": self.alive.copy(),
            }
            self.create_wound(
                shape="rectangle",
                center=(self.width // 2, self.height // 2),
                size=(wound_width, self.height),
                jagged=0.5,
            )
            self._bf_full = None
            self._nuc_full = None
            self._mem_full = None
            self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
            self._tx_fields_cache = None

    def _augment_transmitted_fields_full(
        self,
        opd: np.ndarray,
        absorb: np.ndarray,
        scatter: np.ndarray,
        tx_scale: int,
    ) -> None:
        """Ensure clean flat coverslip substrate in the scratch wound gap,
        translucent organic leading-edge lamellipodia, and sparse refractile debris.
        """
        region = getattr(self, "wound_region", None)
        wound_mask = getattr(self, "_wound_mask", None)
        if region is None or wound_mask is None:
            return

        h, w = opd.shape
        s = float(tx_scale)
        ov_s = 1
        h_ov = self.height * ov_s
        w_ov = self.width * ov_s

        cache = getattr(self, "_wound_static_cache", None)
        cache_key = (id(wound_mask), region, ov_s)
        if cache is None or cache.get("key") != cache_key:
            cache = _build_static_wound_cache(self, ov_s)
            self._wound_static_cache = cache

        wound_env_ov = cache["wound_env"]

        renderable = getattr(self, "_renderable", None)
        cell_u8_ov = np.zeros((h_ov, w_ov), dtype=np.uint8)
        vis_polys_ov = [
            np.rint(poly * ov_s).astype(np.int32)
            for i, poly in enumerate(self.render_polygons[: self.n_cells])
            if len(poly) >= 3 and (renderable is None or renderable[i])
        ]
        if vis_polys_ov:
            cv2.fillPoly(cell_u8_ov, vis_polys_ov, 255, lineType=cv2.LINE_AA)

        cell_mask_ov = cell_u8_ov.astype(np.float32) * (1.0 / 255.0)
        bare_gap_ov = (1.0 - cell_mask_ov) * wound_env_ov

        lam_ov, filo_ov, _ = _render_leading_edge_protrusions(
            self, cell_u8_ov, bare_gap_ov, wound_env_ov, ov_s,
        )
        bare_plastic_ov = bare_gap_ov * np.clip(1.0 - lam_ov * 1.15, 0.0, 1.0)

        if (h_ov, w_ov) != (h, w):
            bare_plastic = cv2.resize(bare_plastic_ov, (w, h), interpolation=cv2.INTER_LINEAR)
            lam_mask = cv2.resize(lam_ov, (w, h), interpolation=cv2.INTER_LINEAR)
            filo_mask = cv2.resize(filo_ov, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            bare_plastic = bare_plastic_ov
            lam_mask = lam_ov
            filo_mask = filo_ov

        # 1. Clean flat glass coverslip / polystyrene baseline in bare wound gap:
        #    opd -> 0.0, absorb -> 0.01, scatter -> 0.01
        keep_cell = np.float32(1.0) - bare_plastic
        opd *= keep_cell
        absorb[:] = absorb * keep_cell + np.float32(0.01) * bare_plastic
        scatter[:] = scatter * keep_cell + np.float32(0.01) * bare_plastic

        # 2. Translucent leading-edge lamellipodial sheets & fine filopodial tips
        if float(lam_mask.max()) > 0.01:
            opd += np.float32(0.18) * lam_mask
            absorb += np.float32(0.022) * lam_mask
            scatter += np.float32(0.075) * lam_mask
        if float(filo_mask.max()) > 0.01:
            opd += np.float32(0.11) * filo_mask
            scatter += np.float32(0.12) * filo_mask

        # 3. Sparse detached rounded/refractile dead cells & vesicles in the bare gap
        debris = getattr(self, "_wound_sparse_debris", None)
        if debris:
            cur_time = float(getattr(self, "_time", 0.0))
            created_time = float(getattr(self, "_wound_created_time", cur_time))
            mig_time = max(0.0, cur_time - created_time)
            for d in debris:
                dx, dy = d["drift"]
                px = d["x"] + dx * min(mig_time, 20.0)
                py = d["y"] + dy * min(mig_time, 20.0)
                ix_ov = int(round(px * ov_s))
                iy_ov = int(round(py * ov_s))
                if not (0 <= ix_ov < w_ov and 0 <= iy_ov < h_ov):
                    continue
                vis = float(np.clip((bare_plastic_ov[iy_ov, ix_ov] - 0.35) / 0.45, 0.0, 1.0))
                if vis < 0.05:
                    continue
                cx = float(px) * s
                cy = float(py) * s
                r_px = max(1.5, float(d["r"]) * s)
                pad = int(np.ceil(r_px * 1.4)) + 2
                x0 = max(0, int(cx) - pad)
                y0 = max(0, int(cy) - pad)
                x1 = min(w, int(cx) + pad + 1)
                y1 = min(h, int(cy) + pad + 1)
                if x1 <= x0 or y1 <= y0:
                    continue
                yy, xx = np.ogrid[y0:y1, x0:x1]
                rn = np.hypot((xx - cx).astype(np.float32), (yy - cy).astype(np.float32)) / r_px
                inside = rn < 1.0
                if not np.any(inside):
                    continue
                sphere = np.zeros_like(rn, dtype=np.float32)
                sphere[inside] = np.sqrt(np.clip(1.0 - rn[inside] ** 2, 0.0, 1.0))
                if d["kind"] == "refractile":
                    ring = np.exp(-((rn - 0.92) / 0.16) ** 2).astype(np.float32)
                    opd[y0:y1, x0:x1] += np.float32(0.58 * vis) * sphere
                    absorb[y0:y1, x0:x1] += np.float32(0.10 * vis) * sphere
                    scatter[y0:y1, x0:x1] += np.float32(0.60 * vis) * ring + np.float32(0.25 * vis) * sphere
                else:
                    opd[y0:y1, x0:x1] += np.float32(0.22 * vis) * sphere
                    absorb[y0:y1, x0:x1] += np.float32(0.08 * vis) * sphere
                    scatter[y0:y1, x0:x1] += np.float32(0.35 * vis) * sphere


# ── Public factory & setup ────────────────────────────────────────────────

def create_sim(
    n_cells=100,
    seed=42,
    wound_width=120,
    migration_speed=2.0,
    width=512,
    height=512,
    internal_scale=4,
) -> WoundHealingSim:
    """Create a WoundHealingSim configured for realistic scratch-wound healing."""
    sim = WoundHealingSim(
        n_cells=n_cells,
        width=width,
        height=height,
        viewport_width=512,
        viewport_height=512,
        seed=seed,
        jitter=0.7,
        nucleus_fraction=0.3,
        internal_scale=internal_scale,
    )
    sim.migration_speed = migration_speed
    # Use the persistent, smoothly yielding wound phantom cushion instead of
    # drifting ghost seeds (which crush and explode leading-edge Voronoi cells).
    sim.exclude_ghosts_from_voronoi = True
    sim._wound_init_kwargs = {
        "wound_width": wound_width,
        "migration_speed": migration_speed,
    }
    sim._sample_fluorophores = [
        SampleFluorophore("dapi", 1, "DAPI", relative_brightness=1.45),
        SampleFluorophore("ecad", 2, "mScarlet3", relative_brightness=1.0),
    ]
    _patch_create_wound(sim)
    _patch_render_for_wound(sim)
    return sim


def setup_wound_healing(
    n_cells=100,
    seed=42,
    wound_width=120,
    migration_speed=2.0,
    **kwargs,
):
    """Programmatic setup — .cfg is single source of truth for devices/channels."""
    sim = create_sim(
        n_cells=n_cells,
        seed=seed,
        wound_width=wound_width,
        migration_speed=migration_speed,
    )
    core = load_cfg(sim, Path(__file__).parent / "wound_healing.cfg")

    sim._wound_init_params = {
        "n_cells": n_cells,
        "seed": seed,
        "wound_width": wound_width,
        "migration_speed": migration_speed,
    }

    sim.migration_speed = migration_speed
    # Pre-equilibrate tissue (without wound)
    for _ in range(5):
        sim.step(dt=1.0)

    # Snapshot post-equilibration / pre-wound state for Reset device
    sim._wound_init_state = {
        "centers": sim.centers.copy(),
        "alive": sim.alive.copy(),
    }

    # Cut the initial organic scratch wound
    sim.create_wound(
        shape="rectangle",
        center=(512 // 2, 512 // 2),
        size=(wound_width, 512),
        jagged=0.5,
    )
    sim._bf_full = None
    sim._nuc_full = None
    sim._mem_full = None

    def reset_sample(seed_override=None):
        snap = sim._wound_init_state
        sim.centers[:] = snap["centers"]
        sim.alive[:] = snap["alive"]
        if hasattr(sim, "_renderable"):
            sim._renderable[:] = True
        if hasattr(sim, "apoptosis_stage"):
            sim.apoptosis_stage[:] = 0
        sim._wound_mask = None
        sim.create_wound(
            shape="rectangle",
            center=(512 // 2, 512 // 2),
            size=(wound_width, 512),
            jagged=0.5,
        )
        sim._bf_full = None
        sim._nuc_full = None
        sim._mem_full = None

    sim.reset_sample = reset_sample
    _patch_render_for_wound(sim)
    return core, sim
