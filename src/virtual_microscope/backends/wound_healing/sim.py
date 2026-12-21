"""Wound healing scratch-assay simulation (WoundHealingSim + realism overlay).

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

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.sims.voronoi.tissue_dynamics import DynamicVoronoiSim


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
    # plastic along the scratch axis (rectangular scratch wounds only; laser
    # ablation leaves clean bare polystyrene with zero mechanical scratch tracks).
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
        scratch_field = fast_blur(bright_layer - dark_layer, 0.75 * ov_s) * mod_long

    # Net bare-plastic delta over voronoi.py's neutral 130.0 background:
    # calm mid-grey bare tissue-culture polystyrene + delicate scratches.
    plastic_delta = (
        5.0
        + 2.4 * shading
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
                "r": float(rng.uniform(1.8, 3.4)),
                "bright": float(rng.uniform(22.0, 38.0)),
                "ring": float(rng.uniform(28.0, 42.0)),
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
                "r": float(rng.uniform(1.8, 3.2)),
                "bright": float(rng.uniform(22.0, 38.0)),
                "ring": float(rng.uniform(28.0, 42.0)),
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


def _generate_laser_debris(
    sim,
    ablated_centers: list[tuple[float, float]],
    created_time: float,
) -> list[dict]:
    """Generate subtle transient laser-lysed cellular debris at ablated cell sites.

    Laser micro-ablation vaporizes targeted cells cleanly, leaving a small
    number of faint transient membrane vesicles and 1–3 tiny refractile lysed
    remnants that drift slightly and dissolve over ~18–26 time units or as
    migrating wound-edge cells advance over them.
    """
    if not ablated_centers:
        return []
    n_evt = len(getattr(sim, "_slm_ablation_events", []))
    rng = np.random.default_rng(int(getattr(sim, "seed", 0)) + 31337 + n_evt * 7919)
    items: list[dict] = []
    # Cap total debris so large SLM masks remain crisp and readable
    n_cells_ab = len(ablated_centers)
    stride = max(1, n_cells_ab // 9)
    chosen = ablated_centers[::stride][:9]
    for k, (ax, ay) in enumerate(chosen):
        if k < min(4, max(1, len(chosen) // 2)):
            items.append({
                "kind": "refractile",
                "x": float(ax + rng.normal(0.0, 3.0)),
                "y": float(ay + rng.normal(0.0, 3.0)),
                "r": float(rng.uniform(1.4, 2.5)),
                "bright": float(rng.uniform(20.0, 34.0)),
                "ring": float(rng.uniform(22.0, 34.0)),
                "bleb": bool(rng.random() < 0.40),
                "bleb_ang": float(rng.uniform(0.0, 2.0 * np.pi)),
                "has_dapi": bool(k < 2),
                "dapi_val": int(rng.integers(18, 34)),
                "drift": (float(rng.normal(0.0, 0.14)), float(rng.normal(0.0, 0.14))),
                "created_time": float(created_time),
                "lifetime": float(rng.uniform(16.0, 26.0)),
            })
        else:
            items.append({
                "kind": "vesicle",
                "x": float(ax + rng.normal(0.0, 4.0)),
                "y": float(ay + rng.normal(0.0, 4.0)),
                "r": float(rng.uniform(0.9, 1.8)),
                "shade": float(rng.uniform(15.0, 28.0)),
                "has_dapi": False,
                "drift": (float(rng.normal(0.0, 0.12)), float(rng.normal(0.0, 0.12))),
                "created_time": float(created_time),
                "lifetime": float(rng.uniform(14.0, 24.0)),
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
    gap_prox = fast_blur(bare_gap, 3.2 * ov_s)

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

        # ~84% of free-edge cells extend an organic ruffled lamellipodium;
        # the remaining ~16% stay as smooth concave scalloped bays (as in
        # real MDCK scratch-wound microscopy!).
        if crng.random() > 0.84:
            continue

        half_span = float(st["half_span"]) * (0.55 + 0.52 * amp)

        is_leader = crng.random() < 0.40
        reach_base = (
            float(crng.uniform(0.64, 1.12)) if is_leader
            else float(crng.uniform(0.30, 0.58))
        ) * cell_r_typ * mig_scale
        reach_base = max(4.2, min(26.0, reach_base))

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

    lam_mask = fast_blur(lam_u8.astype(np.float32) * (1.0 / 255.0), 0.70 * ov_s)
    lam_mask *= bare_gap  # strictly outside neighboring cells
    filo_mask = fast_blur(filo_u8.astype(np.float32) * (1.0 / 255.0), 0.45 * ov_s)
    filo_mask *= bare_gap
    stress_field = fast_blur(stress_u8.astype(np.float32) * (1.0 / 255.0), 0.55 * ov_s)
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
            d_age = max(0.0, cur_time - float(d.get("created_time", created_time)))
            d_life = d.get("lifetime")
            life_vis = 1.0 if not d_life else float(np.clip(1.0 - d_age / float(d_life), 0.0, 1.0))
            if life_vis < 0.04:
                continue
            px = d["x"] + dx * min(d_age, 20.0)
            py = d["y"] + dy * min(d_age, 20.0)
            # Smoothly fade out once migrating cells approach
            vis = life_vis
            if len(alive_centers) > 0:
                d2 = (alive_centers[:, 0] - px) ** 2 + (alive_centers[:, 1] - py) ** 2
                d_min = float(np.sqrt(d2.min()))
                vis *= float(np.clip((d_min - 14.0) / 8.0, 0.0, 1.0))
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
    delta = np.zeros((h_ov, w_ov), dtype=np.float32)

    # 3a. Bare tissue-culture plastic + pipette micro-scratches (only where no cell/lamellipodium)
    bare_plastic = bare_gap * np.clip(1.0 - lam_mask * 1.15, 0.0, 1.0)
    delta += plastic_delta * bare_plastic

    # 3b. Translucent flat lamellipodial sheets & delicate filopodial tips
    has_lam = float(lam_mask.max()) > 0.01
    lam_alpha = np.zeros((h_ov, w_ov), dtype=np.float32)
    lam_target = np.zeros((h_ov, w_ov), dtype=np.float32)
    if has_lam:
        lam_blur = fast_blur(lam_mask, 1.35 * ov_s)
        lam_rim = np.maximum(lam_mask - lam_blur, 0.0) * 1.8
        lam_alpha = np.clip(lam_mask * 0.90, 0.0, 0.92)
        lam_target = np.clip(
            114.0 + 4.5 * lam_tex - 11.0 * lam_rim,
            78.0, 138.0,
        )
        lam_outer_halo = np.maximum(fast_blur(lam_mask, 2.3 * ov_s) - lam_mask, 0.0) * bare_plastic
        delta += 28.0 * lam_outer_halo * halo_mod
    if float(filo_mask.max()) > 0.01:
        delta -= 18.0 * filo_mask

    # Subtle F-actin polarization streaks inside leading-edge cell bodies
    delta -= 7.5 * stress_field

    # 3c. Silky, organically modulated phase-contrast Becke halo hugging
    # the retracted concave cell bays (suppressed under protruding lamellipodia
    # so the lamellipodium blends seamlessly out of the cell body, and kept well
    # below clipping so edges never read as a harsh 255 white zigzag).
    lam_near = fast_blur(lam_mask, 1.9 * ov_s) if has_lam else 0.0
    bay_weight = np.clip(1.0 - 2.2 * lam_near, 0.0, 1.0)
    halo_wide = fast_blur(cell_mask, 2.8 * ov_s)
    halo_tight = fast_blur(cell_mask, 0.75 * ov_s)
    becke = np.maximum(halo_wide - halo_tight, 0.0) * bare_plastic
    delta += 48.0 * becke * halo_mod * (0.28 + 0.72 * bay_weight)

    # Subtle dark internal phase rim just inside non-lamellipodial free borders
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
            d_age = max(0.0, cur_time - float(d.get("created_time", created_time)))
            d_life = d.get("lifetime")
            life_vis = 1.0 if not d_life else float(np.clip(1.0 - d_age / float(d_life), 0.0, 1.0))
            if life_vis < 0.02:
                continue
            px = d["x"] + dx * min(d_age, 20.0)
            py = d["y"] + dy * min(d_age, 20.0)
            ix, iy = int(round(px * ov_s)), int(round(py * ov_s))
            if not (0 <= ix < w_ov and 0 <= iy < h_ov):
                continue
            vis = life_vis * float(np.clip((bare_plastic[iy, ix] - 0.35) / 0.45, 0.0, 1.0))
            if vis < 0.02:
                continue
            if d["kind"] == "refractile":
                ir = max(2, int(round(d["r"] * ov_s)))
                br_val = float(d.get("bright", 82.0)) * vis
                rg_val = float(d.get("ring", 48.0)) * vis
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

        deb_bright_s = fast_blur(deb_bright, 0.90 * ov_s)
        deb_outer = 0.25 * fast_blur(deb_bright, 2.4 * ov_s)
        deb_dark_s = fast_blur(deb_dark, 0.85 * ov_s)
        delta += (deb_bright_s + deb_outer - deb_dark_s) * bare_plastic

    # 4. Fast uint8 SIMD compositing (avoids allocating full-res float32 arrays)
    is_3ch = base_img.ndim == 3
    gray_u8 = base_img[:, :, 0] if is_3ch else base_img

    if has_lam:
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
        want_ws = sim._voronoi_work_scale()
        last_ws = getattr(sim, "_voronoi_last_ws", None)
        if last_ws is not None and last_ws != want_ws:
            sim._invalidate_render_cache()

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

    # Do not mirror-tile a scratch wound across a well; expand the continuous world instead
    wellplate_tiling: str | None = None
    wellplate_expand_world: int = 1024
    wellplate_step_dt: float = 0.5

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.exclude_ghosts_from_voronoi = True
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=1.45),
            SampleFluorophore("ecad", 2, "mScarlet3", relative_brightness=1.0),
        ]
        # SLM laser ablation state & repeatable closed-loop healing tracking
        self._target_confluent_cells: int = int(self.n_cells)
        self._slm_ablation_events: list[dict] = []
        self._last_slm_ablation_time: float | None = None
        self._last_slm_ablation_mask: np.ndarray | None = None
        self._last_slm_ablation_result: dict | None = None
        self._last_snap_raw_mask: np.ndarray | None = None
        self._laser_repop_accum: float = 0.0
        _patch_create_wound(self)
        _patch_render_for_wound(self)

    def _recompute_tissue(self):
        super()._recompute_tissue()
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None

    # ── SLM Laser Ablation (arbitrary shape, repeatable closed-loop) ──────

    def _map_slm_to_world_mask(self, mask: np.ndarray) -> np.ndarray:
        """Map a viewport-space or world-space SLM mask to `(height, width)` bool."""
        arr = np.asarray(mask)
        if arr.ndim == 3:
            arr = arr.any(axis=-1)
        m_bool = arr.astype(bool)

        fov_world = self._FOV_MAP.get(
            int(getattr(self, "current_objectiv", 10)),
            min(512, self.width),
        )
        # If mask matches viewport and objective zooms in (or world > viewport),
        # map viewport coordinates to world coordinates respecting camera_offset.
        is_viewport_shaped = m_bool.shape == (self.viewport_height, self.viewport_width)
        if is_viewport_shaped and (fov_world != self.width or self.width != self.viewport_width or self.height != self.viewport_height):
            cx = int(self.camera_offset[0]) + self.viewport_width // 2
            cy = int(self.camera_offset[1]) + self.viewport_height // 2
            mask_fov = cv2.resize(
                m_bool.astype(np.uint8),
                (fov_world, fov_world),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            world_mask = np.zeros((self.height, self.width), dtype=bool)
            half = fov_world // 2
            x0 = max(0, min(cx - half, self.width - fov_world))
            y0 = max(0, min(cy - half, self.height - fov_world))
            wx1 = min(self.width, x0 + fov_world)
            wy1 = min(self.height, y0 + fov_world)
            world_mask[y0:wy1, x0:wx1] = mask_fov[: wy1 - y0, : wx1 - x0]
            return world_mask

        if m_bool.shape != (self.height, self.width):
            return cv2.resize(
                m_bool.astype(np.uint8),
                (self.width, self.height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        return m_bool

    def ablate_mask(self, world_mask: np.ndarray, append: bool = True) -> dict:
        """Laser-ablate cells under a world-space boolean mask.

        Removes/lyses overlapping cells into subtle transient debris and opens
        a clean micro-wound of the exact illuminated shape. Surrounding cells
        immediately polarize and migrate inward to heal the wound. Can be
        invoked repeatedly in one continuous run (even after earlier wounds
        have completely healed).
        """
        wm = np.asarray(world_mask, dtype=bool)
        if wm.shape != (self.height, self.width):
            wm = cv2.resize(
                wm.astype(np.uint8),
                (self.width, self.height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        if not np.any(wm):
            return {
                "n_killed": 0,
                "n_alive": int(self.alive[: self.n_cells].sum()),
                "ablation_mask_area": 0,
                "ablated_centers": [],
            }

        had_open_wound = (
            append
            and self._wound_mask is not None
            and self.wound_region is not None
            and self._wound_phantoms is not None
            and len(self._wound_phantoms) > 0
        )
        res = self.create_wound_from_mask(wm, append=append)
        cur_time = float(getattr(self, "_time", 0.0))
        self._wound_debris = []

        # Spawn subtle transient laser-lysed cellular debris at ablated sites
        new_debris = _generate_laser_debris(
            self, res.get("ablated_centers", []), created_time=cur_time
        )
        if had_open_wound and getattr(self, "_wound_sparse_debris", None):
            self._wound_sparse_debris = list(self._wound_sparse_debris) + new_debris
        else:
            self._wound_sparse_debris = new_debris
            self._wound_created_frame = int(getattr(self, "frame_count", 0))
            self._wound_created_time = cur_time
            self._wound_lam_state = {}
            self._wound_lam_last_time = None

        self._wound_static_cache = None
        self._wound_overlay_keys = {}
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None

        ys_m, xs_m = np.nonzero(wm)
        event = {
            "time": cur_time,
            "n_killed": int(res["n_killed"]),
            "n_alive": int(res["n_alive"]),
            "mask_area": int(res["ablation_mask_area"]),
            "center": (float(xs_m.mean()), float(ys_m.mean())),
        }
        self._slm_ablation_events.append(event)
        self._last_slm_ablation_time = cur_time
        self._last_slm_ablation_mask = wm.copy()
        self._last_slm_ablation_result = res
        return res

    def _handle_mask(self, world_mask: np.ndarray) -> dict:
        """Bridge hook called by ``SimulationBridge.set_slm_mask`` on SLM updates.

        Triggered automatically when a user or agent calls
        ``core.setSLMImage("SLM", mask)`` or ``core.displaySLMImage("SLM")``.
        Fires a clean laser-ablation pulse (idempotent when ``setSLMImage`` is
        immediately followed by ``displaySLMImage`` at the same timestamp, yet
        re-triggerable later after stepping/healing!).
        """
        # Never treat the laser-ablation SLM mask as continuous optogenetic speedup
        self._stim_mask = None
        if world_mask is None:
            self._last_slm_ablation_mask = None
            return {"n_killed": 0, "n_alive": int(self.alive[: self.n_cells].sum())}

        wm = np.asarray(world_mask, dtype=bool)
        if wm.shape != (self.height, self.width):
            wm = cv2.resize(
                wm.astype(np.uint8),
                (self.width, self.height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        if not np.any(wm):
            self._last_slm_ablation_mask = None
            self._last_snap_raw_mask = None
            return {"n_killed": 0, "n_alive": int(self.alive[: self.n_cells].sum())}

        cur_time = float(getattr(self, "_time", 0.0))
        if (
            self._last_slm_ablation_time is not None
            and abs(cur_time - self._last_slm_ablation_time) < 1e-9
            and self._last_slm_ablation_mask is not None
            and self._last_slm_ablation_mask.shape == wm.shape
            and np.array_equal(self._last_slm_ablation_mask, wm)
        ):
            return self._last_slm_ablation_result or {
                "n_killed": 0,
                "n_alive": int(self.alive[: self.n_cells].sum()),
            }

        return self.ablate_mask(wm, append=True)

    def apply_slm_mask(self, mask: np.ndarray, append: bool = True) -> dict:
        """Apply a viewport-space or world-space SLM laser-ablation mask directly."""
        self._stim_mask = None
        if mask is None:
            self._last_slm_ablation_mask = None
            return {"n_killed": 0, "n_alive": int(self.alive[: self.n_cells].sum())}
        wm = self._map_slm_to_world_mask(mask)
        if not np.any(wm):
            self._last_slm_ablation_mask = None
            self._last_snap_raw_mask = None
            return {"n_killed": 0, "n_alive": int(self.alive[: self.n_cells].sum())}
        self._last_snap_raw_mask = np.asarray(mask, dtype=bool).copy()
        return self.ablate_mask(wm, append=append)

    def get_ablation_history(self) -> list[dict]:
        """Return list of recorded SLM laser-ablation events."""
        return list(self._slm_ablation_events)

    def snap_frame(self, mask=None, **kwargs):
        """Snap a camera frame without re-killing migrating cells under stale SLM masks."""
        if mask is not None:
            m_bool = np.asarray(mask, dtype=bool)
            if np.any(m_bool):
                same_raw = (
                    self._last_snap_raw_mask is not None
                    and self._last_snap_raw_mask.shape == m_bool.shape
                    and np.array_equal(self._last_snap_raw_mask, m_bool)
                )
                if not same_raw:
                    wm = self._map_slm_to_world_mask(m_bool)
                    same_world = (
                        self._last_slm_ablation_mask is not None
                        and self._last_slm_ablation_mask.shape == wm.shape
                        and np.array_equal(self._last_slm_ablation_mask, wm)
                    )
                    self._last_snap_raw_mask = m_bool.copy()
                    if not same_world:
                        self.ablate_mask(wm, append=True)
            else:
                self._last_snap_raw_mask = None
        else:
            self._last_snap_raw_mask = None
        self._stim_mask = None
        return super().snap_frame(mask=None, **kwargs)

    def _compensatory_repopulate(self, dt: float) -> None:
        """Gently replenish monolayer density after SLM laser ablations by recycling
        dead ghost slots in the intact flanking sheet so repeated ablations never
        deplete the monolayer.
        """
        if not self._slm_ablation_events or dt <= 0.0:
            return
        n = self.n_cells
        n_alive = int(self.alive[:n].sum())
        target = int(getattr(self, "_target_confluent_cells", n))
        deficit = target - n_alive
        if deficit <= 0:
            return
        ghosts = np.flatnonzero(~self.alive[:n] & ~self._renderable[:n])
        if len(ghosts) == 0:
            return

        # Replenish gently proportional to deficit (~1 cell per ~3-4 time units per 15 deficit)
        rate = min(0.85, 0.035 * deficit)
        self._laser_repop_accum += rate * dt
        n_spawn = min(int(self._laser_repop_accum), len(ghosts), deficit, 3)
        if n_spawn <= 0:
            return
        self._laser_repop_accum -= n_spawn

        alive_idx = np.flatnonzero(self.alive[:n])
        if len(alive_idx) == 0:
            return

        # Pick healthy parent cells outside the open wound mask
        wmask = self._wound_mask
        cand_parents = []
        for idx in alive_idx:
            px, py = float(self.centers[idx, 0]), float(self.centers[idx, 1])
            if not (18.0 <= px <= self.width - 18.0 and 18.0 <= py <= self.height - 18.0):
                continue
            if wmask is not None:
                ix = int(np.clip(round(px), 0, self.width - 1))
                iy = int(np.clip(round(py), 0, self.height - 1))
                if wmask[iy, ix]:
                    continue
            cand_parents.append(int(idx))
        if not cand_parents:
            cand_parents = [int(i) for i in alive_idx]

        expected_spacing = float(np.sqrt((self.width * self.height) / max(1, target)))
        offset_r = 0.28 * expected_spacing
        repopulated = False
        for k in range(n_spawn):
            parent = int(cand_parents[int(self.rng.integers(0, len(cand_parents)))])
            slot = int(ghosts[k])
            ang = float(self.rng.uniform(0.0, 2.0 * np.pi))
            nx = float(np.clip(self.centers[parent, 0] + offset_r * np.cos(ang), 12.0, self.width - 12.0))
            ny = float(np.clip(self.centers[parent, 1] + offset_r * np.sin(ang), 12.0, self.height - 12.0))
            if wmask is not None and wmask[int(round(ny)), int(round(nx))]:
                nx = float(np.clip(self.centers[parent, 0] - offset_r * np.cos(ang), 12.0, self.width - 12.0))
                ny = float(np.clip(self.centers[parent, 1] - offset_r * np.sin(ang), 12.0, self.height - 12.0))
            self.centers[slot, 0] = nx
            self.centers[slot, 1] = ny
            self.alive[slot] = True
            self._renderable[slot] = True
            if slot < len(self._ghost_weight):
                self._ghost_weight[slot] = 0.0
            if hasattr(self, "apoptosis_stage") and slot < len(self.apoptosis_stage):
                self.apoptosis_stage[slot] = 0
            if hasattr(self, "has_nucleus_marker") and slot < len(self.has_nucleus_marker):
                self.has_nucleus_marker[slot] = self.has_nucleus_marker[parent]
            if hasattr(self, "has_membrane_marker") and slot < len(self.has_membrane_marker):
                self.has_membrane_marker[slot] = self.has_membrane_marker[parent]
            repopulated = True

        if repopulated:
            self._recompute_tissue()

    def step(self, dt: float = 1.0):
        self._stim_mask = None
        super().step(dt=dt)
        self._compensatory_repopulate(dt)

    def step_autonomous(self, dt: float = 1.0):
        self._stim_mask = None
        super().step_autonomous(dt=dt)
        self._compensatory_repopulate(dt)

    def initialize_wound(self, wound_width: float = 120.0, equilibrate_steps: int = 5) -> None:
        """Pre-equilibrate the confluent monolayer, snapshot pre-wound state, and optionally cut a scratch."""
        for _ in range(max(0, int(equilibrate_steps))):
            self.step(dt=1.0)
        self._target_confluent_cells = int(self.alive[: self.n_cells].sum())
        self._wound_init_state = {
            "centers": self.centers.copy(),
            "alive": self.alive.copy(),
        }
        if wound_width and wound_width > 0:
            ww = min(float(wound_width), float(self.width) * 0.85)
            self.create_wound(
                shape="rectangle",
                center=(self.width // 2, self.height // 2),
                size=(ww, self.height),
                jagged=0.5,
            )
            self._bf_full = None
            self._nuc_full = None
            self._mem_full = None
            self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
            self._tx_fields_cache = None

    def reset_sample(self, seed_override=None) -> None:
        """Restore post-equilibration monolayer and re-cut the initial scratch wound (if configured)."""
        snap = getattr(self, "_wound_init_state", None)
        if snap is not None:
            n_snap = len(snap["centers"])
            if self.n_cells != n_snap:
                self.n_cells = n_snap
                self.centers = snap["centers"].copy()
                self.alive = snap["alive"].copy()
            else:
                self.centers[:] = snap["centers"]
                self.alive[:] = snap["alive"]
        if hasattr(self, "_renderable"):
            self._renderable[:] = True
        if hasattr(self, "apoptosis_stage"):
            self.apoptosis_stage[:] = 0
        self._wound_mask = None
        self.wound_region = None
        self._wound_phantoms = None
        self._wound_phantom_weights = None
        self._wound_sparse_debris = []
        self._slm_ablation_events = []
        self._last_slm_ablation_time = None
        self._last_slm_ablation_mask = None
        self._last_slm_ablation_result = None
        self._last_snap_raw_mask = None
        self._laser_repop_accum = 0.0
        kw = getattr(self, "_wound_init_kwargs", None) or {}
        confluent = bool(kw.get("confluent", False))
        wound_width = 0.0 if confluent else float(kw.get("wound_width", 120.0))
        if wound_width > 0:
            ww = min(wound_width, float(self.width) * 0.85)
            self.create_wound(
                shape="rectangle",
                center=(self.width // 2, self.height // 2),
                size=(ww, self.height),
                jagged=0.5,
            )
        else:
            self._recompute_tissue()
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._tx_geometry_version = getattr(self, "_tx_geometry_version", 0) + 1
        self._tx_fields_cache = None

    def on_mount(self, rig) -> None:
        """Auto-cut a centered scratch wound if mounted unwounded (unless configured confluent)."""
        kw = getattr(self, "_wound_init_kwargs", None) or {}
        if bool(kw.get("confluent", False)):
            return
        wound_width = float(kw.get("wound_width", 120.0))
        if wound_width > 0 and getattr(self, "wound_region", None) is None:
            self.initialize_wound(wound_width=wound_width, equilibrate_steps=5)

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
                d_age = max(0.0, cur_time - float(d.get("created_time", created_time)))
                d_life = d.get("lifetime")
                life_vis = 1.0 if not d_life else float(np.clip(1.0 - d_age / float(d_life), 0.0, 1.0))
                if life_vis < 0.05:
                    continue
                px = d["x"] + dx * min(d_age, 20.0)
                py = d["y"] + dy * min(d_age, 20.0)
                ix_ov = int(round(px * ov_s))
                iy_ov = int(round(py * ov_s))
                if not (0 <= ix_ov < w_ov and 0 <= iy_ov < h_ov):
                    continue
                vis = life_vis * float(np.clip((bare_plastic_ov[iy_ov, ix_ov] - 0.35) / 0.45, 0.0, 1.0))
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
