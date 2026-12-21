"""Fast viewport-space 3D optical renderer for Volvox carteri microscopy.

Renders three physically grounded microscopy channels directly at viewport
resolution (e.g. 512x512) using vectorized subpixel bilinear splatting,
depth-binned 3D Z-sectioning, and fast power-of-two pyramid Gaussian blur:

  - Mode 0 (Brightfield / DIC):
      Luminous, clean aqueous culture-medium background with subtle uneven
      Koehler illumination and sparse out-of-focus micro-debris; glassy
      translucent hollow gelatinous ECM spheroid with delicate refractive
      hyaline outer meniscus; ~300 3D-projected biflagellate somatic cells
      (razor-sharp dark pear-shaped equatorial cells with faint cytoplasmic
      bridges and delicate radial flagella + softly defocused front/back
      hemisphere cells); and dense, richly stippled internal daughter
      colonies (gonidia / juvenile spheroids) suspended at distinct 3D Z
      depths with true per-daughter Z-defocus and embryonic cell stippling.

  - Mode 1 (Chlorophyll Autofluorescence):
      Individual glowing cup-shaped somatic chloroplasts arrayed around the
      3D sphere with energy-conserving 3D PSF defocus (crisp bright
      equatorial ring of distinct cup-shaped dots + softly defocused dim
      front/back hemisphere spots) plus intensely glowing, granularly
      stippled internal daughter colonies and authentic widefield bloom.

  - Mode 2 (Pherophorin ECM / PhII:YFP):
      Delicate glowing outer ECM boundary shell with true 3D spherical
      limb-brightening and Z-sectioning, a crisp 3D spherical Voronoi
      honeycomb compartment lattice encasing every somatic cell, and
      nested glowing daughter-colony ECM envelopes.
"""

from __future__ import annotations

import cv2
import numpy as np


# ── Fast optical blur & camera hot-pixel cache ──────────────────────────

_HOT_SEED = 20260924
_HOT_FRACTION = 1.5e-4
_hot_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

# Depth-blur bin centers (viewport pixels). 7 finely spaced bins across the
# optical sweet spot [0..8.5 px] with linear inter-bin weight interpolation
# give C1-smooth Z-sectioning and silky 3D rolling with zero bin-popping.
_BLUR_BINS = np.array([0.0, 0.75, 1.55, 2.55, 3.85, 5.60, 8.60], dtype=np.float32)
_N_BINS = len(_BLUR_BINS)


def fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for float32 arrays via power-of-two pyramid."""
    if sigma <= 0.30:
        return img
    if sigma < 3.5:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(np.log2(sigma / 2.0))
    while k > 1 and (w // k < 8 or h // k < 8):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    sw, sh = max(4, w // k), max(4, h // k)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _bin_weights(sigmas: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map continuous blur sigmas to bracketing bin indices (b0, b1) and w1."""
    s = np.clip(sigmas, 0.0, float(_BLUR_BINS[-1]))
    b1 = np.searchsorted(_BLUR_BINS, s, side="right")
    b1 = np.clip(b1, 1, _N_BINS - 1)
    b0 = b1 - 1
    lo = _BLUR_BINS[b0]
    hi = _BLUR_BINS[b1]
    w1 = np.clip((s - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)
    return b0, b1, w1


def _soft_highlight_rolloff(arr: np.ndarray, knee: float = 230.0,
                            headroom: float = 24.0) -> np.ndarray:
    """Smooth sCMOS-like saturation knee so dense highlights retain texture."""
    over = np.maximum(arr - knee, 0.0)
    return np.where(arr > knee, knee + headroom * np.tanh(over / headroom), arr)


def _splat_bilinear(buf: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                    amps: np.ndarray) -> None:
    """Vectorized subpixel-exact bilinear impulse splat into float32 2D buffer."""
    if len(xs) == 0:
        return
    h, w = buf.shape
    ix = np.floor(xs).astype(np.int32)
    iy = np.floor(ys).astype(np.int32)
    valid = (ix >= 0) & (ix < w - 1) & (iy >= 0) & (iy < h - 1)
    if not np.any(valid):
        return
    ix = ix[valid]
    iy = iy[valid]
    fx = (xs[valid] - ix).astype(np.float32)
    fy = (ys[valid] - iy).astype(np.float32)
    a = amps[valid].astype(np.float32)
    wx0 = 1.0 - fx
    wy0 = 1.0 - fy
    np.add.at(buf, (iy, ix), a * wx0 * wy0)
    np.add.at(buf, (iy, ix + 1), a * fx * wy0)
    np.add.at(buf, (iy + 1, ix), a * wx0 * fy)
    np.add.at(buf, (iy + 1, ix + 1), a * fx * fy)


class VolvoxRenderer:
    """Stateless-per-frame viewport-space 3D renderer for VolvoxSim."""

    def __init__(self, seed: int = 42):
        self._seed = seed
        self._bg_cache: dict[tuple[int, int], np.ndarray] = {}

    @staticmethod
    def get_hot_pixels(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Return cached (flat_indices, amplitude_at_50ms) camera hot pixels."""
        if shape not in _hot_cache:
            rng = np.random.default_rng(_HOT_SEED + shape[0] * 31 + shape[1])
            n = max(1, int(_HOT_FRACTION * shape[0] * shape[1]))
            idx = rng.choice(shape[0] * shape[1], n, replace=False)
            amp = rng.uniform(10.0, 32.0, n).astype(np.float32)
            _hot_cache[shape] = (idx, amp)
        return _hot_cache[shape]

    def _koehler_bg(self, shape: tuple[int, int]) -> np.ndarray:
        """Clean luminous aqueous brightfield background with subtle Koehler shading."""
        if shape not in self._bg_cache:
            h, w = shape
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx - w * 0.46) / (w * 0.5)
            ny = (yy - h * 0.44) / (h * 0.5)
            r2 = nx * nx + ny * ny
            # Subtle Koehler radial illumination + gentle brightfield oblique shading
            bg = 230.0 - 9.0 * r2 - 5.0 * (nx * 0.65 + ny * 0.75)
            self._bg_cache[shape] = np.clip(bg, 188.0, 238.0).astype(np.float32)
        return self._bg_cache[shape]

    # ── Optical defocus helper ──────────────────────────────────────────

    @staticmethod
    def _defocus_sigma(abs_dz: np.ndarray | float, obj: int) -> np.ndarray | float:
        """Compute viewport-pixel Gaussian defocus sigma for axial distance |dz|.

        Sub-linear inside the colony's axial depth so polar front/back cells
        appear as distinct softly defocused spots (matching real widefield
        Volvox micrographs) while growing smoothly for large external Z sweeps.
        """
        half_dof = {10: 6.0, 20: 4.8, 40: 2.5, 100: 1.2}.get(obj, 4.8)
        slope = {10: 0.105, 20: 0.165, 40: 0.28, 100: 0.44}.get(obj, 0.165)
        defocus = np.maximum(0.0, np.asarray(abs_dz, dtype=np.float32) - half_dof)
        sig = slope * np.power(defocus, 0.78)
        return np.minimum(sig, float(_BLUR_BINS[-1]))

    @staticmethod
    def _world_to_vp(world_xy: np.ndarray, center_xy: tuple[float, float],
                     scale: float, shape: tuple[int, int]) -> np.ndarray:
        """Project world XY coordinates into viewport pixel coordinates."""
        h, w = shape
        out = np.empty((world_xy.shape[0], 2), dtype=np.float32)
        out[:, 0] = (world_xy[:, 0] - center_xy[0]) * scale + w * 0.5
        out[:, 1] = (world_xy[:, 1] - center_xy[1]) * scale + h * 0.5
        return out

    # ────────────────────────────────────────────────────────────────────
    # Mode 0: Brightfield / DIC
    # ────────────────────────────────────────────────────────────────────

    def render_brightfield(
        self,
        sim,
        somatic_world: np.ndarray,
        gonidia_world: np.ndarray,
        daughter_emb_world: list[np.ndarray],
        center_xy: tuple[float, float],
        scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Render translucent glassy Volvox brightfield/DIC frame (uint8 HxW)."""
        h, w = shape
        obj = sim.current_objectiv
        z_focus = float(sim.focal_plane - sim.tissue_z)
        canvas = self._koehler_bg(shape).copy()

        # ── 1. Sparse subtle aqueous micro-debris (out-of-focus specks) ──
        self._draw_aqueous_debris(canvas, sim, center_xy, scale, shape, z_focus, obj)

        # Colony viewport center & radius
        col_vp = self._world_to_vp(
            sim.colony_pos.reshape(1, 3), center_xy, scale, shape
        )[0]
        ccx, ccy = float(col_vp[0]), float(col_vp[1])
        r_world = float(sim.colony_radius)
        r_col = r_world * scale
        r_ecm = r_col * 1.055  # hyaline gelatinous sheath sits slightly outside somatic layer

        pad = int(np.ceil(max(24.0, r_ecm * 0.22 + 18.0)))
        x0 = max(0, int(np.floor(ccx - r_ecm)) - pad)
        x1 = min(w, int(np.ceil(ccx + r_ecm)) + pad)
        y0 = max(0, int(np.floor(ccy - r_ecm)) - pad)
        y1 = min(h, int(np.ceil(ccy + r_ecm)) + pad)
        if x0 >= x1 or y0 >= y1:
            return np.clip(canvas, 0.0, 255.0).astype(np.uint8)

        rcx, rcy = ccx - x0, ccy - y0

        # ── 2. Translucent hollow gelatinous ECM sphere ──────────────────
        dz_col = float(z_focus - sim.colony_pos[2])
        sigma_col = float(self._defocus_sigma(abs(dz_col), obj))
        self._draw_bf_ecm_sphere(
            canvas[y0:y1, x0:x1], rcx, rcy, r_ecm, r_world, dz_col, sigma_col, scale
        )

        # Project somatic cells into ROI coords
        som_vp = self._world_to_vp(somatic_world, center_xy, scale, shape)
        som_rx = som_vp[:, 0] - x0
        som_ry = som_vp[:, 1] - y0
        som_z = somatic_world[:, 2].astype(np.float32)
        som_dz = som_z - z_focus
        som_sig = self._defocus_sigma(np.abs(som_dz), obj)

        # Split somatic cells into back hemisphere vs equator+front hemisphere
        col_z = float(sim.colony_pos[2])
        back_mask = som_z < (col_z - 0.06 * r_world)
        front_mask = ~back_mask

        # ── 3. Pass A: Back-hemisphere somatic cells (behind daughters) ──
        self._render_bf_somatic_subset(
            canvas[y0:y1, x0:x1],
            sim,
            som_rx,
            som_ry,
            som_sig,
            back_mask,
            scale,
            draw_bridges=False,
            draw_flagella=False,
            ccx_roi=rcx,
            ccy_roi=rcy,
            r_col=r_col,
        )

        # ── 4. Pass B: Internal daughter colonies / gonidia (back-to-front) ──
        if sim.n_gonidia > 0:
            gon_vp = self._world_to_vp(gonidia_world, center_xy, scale, shape)
            z_order = np.argsort(gonidia_world[:, 2])  # back (-Z) to front (+Z)
            for idx in z_order:
                self._draw_bf_daughter(
                    canvas,
                    sim,
                    int(idx),
                    float(gon_vp[idx, 0]),
                    float(gon_vp[idx, 1]),
                    float(gonidia_world[idx, 2]),
                    daughter_emb_world[idx],
                    center_xy,
                    scale,
                    z_focus,
                    obj,
                )

        # ── 5. Pass C: Equatorial & front-hemisphere somatic cells + bridges + flagella ──
        self._render_bf_somatic_subset(
            canvas[y0:y1, x0:x1],
            sim,
            som_rx,
            som_ry,
            som_sig,
            front_mask,
            scale,
            draw_bridges=True,
            draw_flagella=(scale >= 1.5),
            ccx_roi=rcx,
            ccy_roi=rcy,
            r_col=r_col,
        )

        return np.clip(canvas, 0.0, 255.0).astype(np.uint8)

    def _draw_aqueous_debris(
        self,
        canvas: np.ndarray,
        sim,
        center_xy: tuple[float, float],
        scale: float,
        shape: tuple[int, int],
        z_focus: float,
        obj: int,
    ) -> None:
        """Render very faint, subtle water-borne micro-debris in culture medium."""
        h, w = shape
        n_f = len(sim._floater_xy)
        if n_f == 0:
            return
        vp = self._world_to_vp(sim._floater_xy, center_xy, scale, shape)
        for i in range(n_f):
            fx, fy = float(vp[i, 0]), float(vp[i, 1])
            fr = float(sim._floater_r[i]) * scale
            if fx < -20 or fx >= w + 20 or fy < -20 or fy >= h + 20:
                continue
            fz = float(sim._floater_z[i])
            sig = float(self._defocus_sigma(abs(fz - z_focus), obj)) + 0.8
            dark = float(sim._floater_dark[i])
            rad = max(3, int(np.ceil(fr * 1.6 + sig * 2.5)))
            x0 = max(0, int(fx) - rad)
            x1 = min(w, int(fx) + rad + 1)
            y0 = max(0, int(fy) - rad)
            y1 = min(h, int(fy) + rad + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            d = np.sqrt((xx - fx) ** 2 + (yy - fy) ** 2).astype(np.float32)
            eff_r = max(1.0, fr + sig * 0.55)
            atten = dark * (1.0 / (1.0 + 0.35 * sig))
            core = np.exp(-(d ** 2) / (2.0 * (eff_r * 0.55) ** 2))
            ring = np.exp(-((d - eff_r * 1.15) ** 2) / (2.0 * (max(0.9, eff_r * 0.35)) ** 2))
            canvas[y0:y1, x0:x1] += (-12.0 * core + 5.5 * ring) * atten

    def _draw_bf_ecm_sphere(
        self,
        roi: np.ndarray,
        rcx: float,
        rcy: float,
        r_ecm: float,
        r_world: float,
        dz_col: float,
        sigma_col: float,
        scale: float,
    ) -> None:
        """Render the glassy translucent hollow gelatinous ECM sphere in brightfield."""
        rh, rw = roi.shape
        yy, xx = np.ogrid[0:rh, 0:rw]
        dx = (xx - rcx).astype(np.float32)
        dy = (yy - rcy).astype(np.float32)
        dist = np.sqrt(dx * dx + dy * dy)
        r_norm = dist / max(r_ecm, 1.0)

        inside = r_norm < 1.0
        gel = np.zeros((rh, rw), dtype=np.float32)
        r_in_norm = 0.85
        rn = np.minimum(r_norm, 1.0)
        wall = np.zeros_like(dist)
        m_shell = inside & (rn >= r_in_norm)
        m_core = inside & (rn < r_in_norm)
        wall[m_shell] = np.sqrt(np.maximum(0.0, 1.0 - rn[m_shell] ** 2))
        wall[m_core] = (
            np.sqrt(np.maximum(0.0, 1.0 - rn[m_core] ** 2))
            - np.sqrt(np.maximum(0.0, r_in_norm ** 2 - rn[m_core] ** 2))
        )
        wmax = float(wall.max()) if wall.max() > 0 else 1.0
        wall /= wmax

        # Luminous glassy hollow interior: clean translucent hyaline sphere with subtle limb refraction
        gel[inside] = -(1.8 + 7.2 * wall[inside])

        # Subtle DIC directional 3D curvature relief
        dir_dot = (-dx * 0.707 - dy * 0.707) / max(r_ecm, 1.0)
        gel[inside] += 3.8 * dir_dot[inside] * (0.35 + 0.65 * rn[inside])

        # Crisp double-contoured hyaline boundary meniscus (matching Volvox brightfield micrograph)
        rim_w = max(0.70, 0.72 * scale)
        halo_w = max(1.15, 1.35 * scale)
        meniscus = (
            -46.0 * np.exp(-((dist - r_ecm) ** 2) / (2.0 * rim_w ** 2))
            + 19.0 * np.exp(-((dist - (r_ecm - 1.8 * rim_w)) ** 2) / (2.0 * halo_w ** 2))
            - 14.0 * np.exp(-((dist - (r_ecm - 3.6 * rim_w)) ** 2) / (2.0 * (rim_w * 1.1) ** 2))
            + 13.0 * np.exp(-((dist - (r_ecm + 2.0 * rim_w)) ** 2) / (2.0 * halo_w ** 2))
        )
        meniscus *= (1.0 - 0.22 * dir_dot)

        if sigma_col > 0.35:
            meniscus = fast_blur(meniscus, sigma_col * 1.15)
            gel = fast_blur(gel, min(sigma_col * 0.85, 10.0))

        # Subtle optical-section rim when Z slices off-equator (|dz| < R_ecm)
        r_ecm_world = r_world * 1.055
        if abs(dz_col) > 8.0 and abs(dz_col) < r_ecm_world * 0.93:
            r_sec = np.sqrt(max(0.0, r_ecm_world ** 2 - dz_col ** 2)) * scale
            sec_w = max(1.2, 1.45 * scale)
            sec_strength = 0.42 * (r_sec / max(r_ecm, 1.0))
            meniscus = meniscus + (
                -14.0 * sec_strength * np.exp(-((dist - r_sec) ** 2) / (2.0 * sec_w ** 2))
                + 6.0 * sec_strength * np.exp(-((dist - (r_sec + 1.8 * sec_w)) ** 2) / (2.0 * (sec_w * 1.3) ** 2))
            )

        roi += gel + meniscus

    def _render_bf_somatic_subset(
        self,
        roi: np.ndarray,
        sim,
        rx: np.ndarray,
        ry: np.ndarray,
        sigmas: np.ndarray,
        mask: np.ndarray,
        scale: float,
        draw_bridges: bool,
        draw_flagella: bool,
        ccx_roi: float,
        ccy_roi: float,
        r_col: float,
    ) -> None:
        """Vectorized depth-binned rendering of 3D somatic cells in brightfield."""
        rh, rw = roi.shape
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return

        # 1) Delicate gossamer cytoplasmic bridges linking neighboring in-focus cells
        if draw_bridges and len(sim._bridge_edges) > 0:
            a = sim._bridge_edges[:, 0]
            b = sim._bridge_edges[:, 1]
            near = mask[a] & mask[b] & (sigmas[a] < 1.9) & (sigmas[b] < 1.9)
            if np.any(near):
                bridge_buf = np.zeros((rh, rw), dtype=np.float32)
                for ia, ib in zip(a[near], b[near]):
                    avg_s = 0.5 * (float(sigmas[ia]) + float(sigmas[ib]))
                    val = 12.5 * max(0.25, 1.0 - avg_s / 2.2)
                    p0 = (int(round(rx[ia] * 16)), int(round(ry[ia] * 16)))
                    p1 = (int(round(rx[ib] * 16)), int(round(ry[ib] * 16)))
                    cv2.line(bridge_buf, p0, p1, val, 1, cv2.LINE_AA, shift=4)
                roi -= bridge_buf

        # 2) Delicate radial biflagella on sharp equatorial rim cells (>= 20x)
        if draw_flagella:
            flag_buf = np.zeros((rh, rw), dtype=np.float32)
            flag_len = 5.6 * scale
            for i in idxs:
                if sigmas[i] > 1.1:
                    continue
                dx_c = float(rx[i] - ccx_roi)
                dy_c = float(ry[i] - ccy_roi)
                d_c = float(np.hypot(dx_c, dy_c))
                if d_c < r_col * 0.85:
                    continue
                ux, uy = dx_c / (d_c + 1e-6), dy_c / (d_c + 1e-6)
                tx, ty = -uy, ux
                phase = float(sim.rotation_angle * 3.0 + i * 0.7)
                sway = 0.22 * np.sin(phase)
                val = 9.0 * max(0.3, 1.0 - float(sigmas[i]) / 1.3)
                for side in (-1.0, 1.0):
                    sx = float(rx[i] + ux * (1.4 * scale))
                    sy = float(ry[i] + uy * (1.4 * scale))
                    mx = sx + (ux * 0.60 + tx * (side * 0.22 + sway)) * flag_len
                    my = sy + (uy * 0.60 + ty * (side * 0.22 + sway)) * flag_len
                    ex = sx + (ux * 1.00 + tx * (side * 0.48 - sway * 0.7)) * flag_len
                    ey = sy + (uy * 1.00 + ty * (side * 0.48 - sway * 0.7)) * flag_len
                    cv2.line(
                        flag_buf,
                        (int(round(sx * 16)), int(round(sy * 16))),
                        (int(round(mx * 16)), int(round(my * 16))),
                        val, 1, cv2.LINE_AA, shift=4,
                    )
                    cv2.line(
                        flag_buf,
                        (int(round(mx * 16)), int(round(my * 16))),
                        (int(round(ex * 16)), int(round(ey * 16))),
                        val * 0.55, 1, cv2.LINE_AA, shift=4,
                    )
            roi -= flag_buf

        # 3) Vectorized depth-binned somatic cell bodies + refractive phase halos
        xs = rx[idxs]
        ys = ry[idxs]
        sigs = sigmas[idxs]
        b0, b1, w1 = _bin_weights(sigs)
        w0 = 1.0 - w1

        # Intrinsic somatic cell Gaussian width (viewport px) — crisp small refractile somatic cells
        sig_cell = max(0.62, 0.84 * scale)
        # Integrated flux needed so peak after GaussianBlur(sig_cell) ≈ 126 ADU
        flux_scale = float(2.0 * np.pi * sig_cell * sig_cell)
        # Depth attenuation: back-hemisphere cells (draw_bridges=False) gently veiled through ECM
        depth_atten = 0.78 if not draw_bridges else 1.0
        base_amp = (
            124.0
            * depth_atten
            * flux_scale
            * (0.80 + 0.24 * np.minimum(sim.somatic_brightness[idxs], 1.45))
            * sim._somatic_size[idxs]
        )
        # Eccentric chloroplast dark basal pole offset (for sharp bins)
        cdx = sim._chloro_dir_world[idxs, 0].astype(np.float32) * (sig_cell * 0.50)
        cdy = sim._chloro_dir_world[idxs, 1].astype(np.float32) * (sig_cell * 0.50)

        total_delta = np.zeros((rh, rw), dtype=np.float32)

        for b in range(_N_BINS):
            m0 = (b0 == b) & (w0 > 0.01)
            m1 = (b1 == b) & (w1 > 0.01)
            if not (np.any(m0) or np.any(m1)):
                continue

            sig_b = float(_BLUR_BINS[b])
            sig_tot = float(np.hypot(sig_cell, sig_b))

            # Gently preserve defocused contrast so front/back hemisphere cells
            # read as soft, delicate translucent spots (not heavy dark blotches)
            defocus_keep = 1.0 + 0.19 * (sig_b ** 0.90)

            imp = np.zeros((rh, rw), dtype=np.float32)
            for m, wt_arr in ((m0, w0), (m1, w1)):
                if not np.any(m):
                    continue
                wt = wt_arr[m]
                _splat_bilinear(imp, xs[m], ys[m], base_amp[m] * wt * defocus_keep)
                if b <= 1:
                    # Slight eccentric basal chloroplast darkening (cup-shaped body)
                    _splat_bilinear(
                        imp, xs[m] + cdx[m], ys[m] + cdy[m],
                        base_amp[m] * 0.26 * wt,
                    )

            ab = fast_blur(imp, sig_tot)
            # Crisp dark-olive absorption with realistic translucent ceiling
            ab_sat = 142.0 * (1.0 - np.exp(-ab / 142.0))

            # Crisp bright hyaline sheath / Becke phase halo around in-focus somatic cells
            if b <= 3:
                sig_halo = float(np.hypot(sig_cell * 2.15, sig_b))
                hb = fast_blur(imp, sig_halo)
                halo_gain = 0.48 * max(0.22, 1.0 - sig_b / 4.2)
                # Luminous bright hyaline ring around each somatic cell
                halo = np.maximum(0.0, hb * halo_gain - ab * 0.06)
                total_delta += halo - ab_sat
            else:
                total_delta -= ab_sat * 0.68

        roi += total_delta

    def _draw_bf_daughter(
        self,
        canvas: np.ndarray,
        sim,
        idx: int,
        gx: float,
        gy: float,
        gz: float,
        emb_world: np.ndarray,
        center_xy: tuple[float, float],
        scale: float,
        z_focus: float,
        obj: int,
    ) -> None:
        """Render a single dense, richly stippled daughter colony in brightfield."""
        h, w = canvas.shape
        jr_world = float(sim._gonidia_radius[idx])
        jr = max(4.0, jr_world * scale)
        # Daughter spheres show pronounced depth contrast when axially offset
        sig = float(self._defocus_sigma(abs(gz - z_focus), obj)) * 1.30

        pad = int(np.ceil(max(8.0, jr * 0.28 + sig * 3.0 + 4.0)))
        x0 = max(0, int(np.floor(gx - jr)) - pad)
        x1 = min(w, int(np.ceil(gx + jr)) + pad)
        y0 = max(0, int(np.floor(gy - jr)) - pad)
        y1 = min(h, int(np.ceil(gy + jr)) + pad)
        if x0 >= x1 or y0 >= y1:
            return

        ph, pw = y1 - y0, x1 - x0
        lcx, lcy = gx - x0, gy - y0

        yy, xx = np.ogrid[0:ph, 0:pw]
        dx = (xx - lcx).astype(np.float32)
        dy = (yy - lcy).astype(np.float32)
        dist = np.sqrt(dx * dx + dy * dy)
        rn = dist / max(jr, 1.0)
        inside = rn < 1.0

        # 1) Dense dark daughter spheroid body (darker limb, translucent core)
        body = np.zeros((ph, pw), dtype=np.float32)
        r_in = 0.78
        rn_c = np.minimum(rn, 1.0)
        thick = np.zeros_like(dist)
        m_sh = inside & (rn_c >= r_in)
        m_co = inside & (rn_c < r_in)
        thick[m_sh] = np.sqrt(np.maximum(0.0, 1.0 - rn_c[m_sh] ** 2))
        thick[m_co] = (
            np.sqrt(np.maximum(0.0, 1.0 - rn_c[m_co] ** 2))
            - np.sqrt(np.maximum(0.0, r_in ** 2 - rn_c[m_co] ** 2))
        )
        tmax = float(thick.max()) if thick.max() > 0 else 1.0
        thick /= tmax

        dens_mult = float(sim.gonidia_brightness[idx])
        dir_dot = (-dx * 0.707 - dy * 0.707) / max(jr, 1.0)
        # Lighter translucent hyaline interior inside daughter sphere (so crisp embryonic cells pop!)
        body[inside] = (
            -(14.0 + 38.0 * thick[inside]) * dens_mult
            + 14.0 * dir_dot[inside] * (0.35 + 0.65 * rn_c[inside])
        )

        # 2) Razor-crisp glassy hyaline capsule rim (thin dark refractive wall + luminous inner/outer Becke halo)
        rim_w = max(0.68, 0.68 * scale)
        halo_w = max(1.15, 1.25 * scale)
        rim = (
            -78.0 * np.exp(-((dist - jr) ** 2) / (2.0 * rim_w ** 2))
            + 28.0 * np.exp(-((dist - (jr + 1.80 * rim_w)) ** 2) / (2.0 * halo_w ** 2))
            + 20.0 * np.exp(-((dist - (jr - 1.75 * rim_w)) ** 2) / (2.0 * (halo_w * 0.85) ** 2))
        )
        rim *= (1.0 - 0.22 * dir_dot)

        # 3) Individually resolved crisp miniature embryonic somatic cells inside daughter sphere!
        emb_vp = self._world_to_vp(emb_world, center_xy, scale, (h, w))
        ex = emb_vp[:, 0] - x0
        ey = emb_vp[:, 1] - y0
        ez_rel = (emb_world[:, 2] - gz).astype(np.float32)

        sig_emb = max(0.48, 0.50 * scale)
        emb_flux = float(2.0 * np.pi * sig_emb * sig_emb)
        z_norm = ez_rel / max(jr_world, 1.0)
        # Split front/equatorial embryonic cells (sharp high-contrast) vs back cells (soft translucent)
        wt_front = (0.35 + 0.65 * np.clip((z_norm + 0.25) / 0.95, 0.0, 1.0)).astype(np.float32)
        emb_amps = 126.0 * emb_flux * wt_front * sim._daughter_emb_bright[idx]

        imp = np.zeros((ph, pw), dtype=np.float32)
        _splat_bilinear(imp, ex, ey, emb_amps)
        stipple = fast_blur(imp, sig_emb)
        stipple_sat = 144.0 * (1.0 - np.exp(-stipple / 144.0))
        # High-clarity interstitial hyaline gaps + luminous micro-halo around each embryonic cell
        stipple_bg = fast_blur(stipple_sat, max(1.4, sig_emb * 2.6))
        stipple_relief = np.where(inside, -1.16 * stipple_sat + 0.66 * stipple_bg, 0.0)

        patch = body + rim + stipple_relief

        # 4) True per-daughter 3D Z-defocus blur + subtle depth occlusion through parent sphere
        depth_veil = 1.0 - 0.18 * float(np.clip(-(gz - sim.colony_pos[2]) / max(sim.colony_radius, 1.0), 0.0, 1.0))
        patch *= depth_veil
        if sig > 0.30:
            patch = fast_blur(patch, sig)

        roi = canvas[y0:y1, x0:x1]
        neg = np.minimum(patch, 0.0)
        pos = np.maximum(patch, 0.0)
        atten_factor = np.exp(neg / 158.0)
        canvas[y0:y1, x0:x1] = np.clip(roi * atten_factor + pos, 14.0, 252.0)

    # ────────────────────────────────────────────────────────────────────
    # Mode 1: Chlorophyll Autofluorescence
    # ────────────────────────────────────────────────────────────────────

    def render_chlorophyll(
        self,
        sim,
        somatic_world: np.ndarray,
        gonidia_world: np.ndarray,
        daughter_emb_world: list[np.ndarray],
        center_xy: tuple[float, float],
        scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Render widefield chlorophyll autofluorescence (individual cups + stippled daughters)."""
        h, w = shape
        obj = sim.current_objectiv
        z_focus = float(sim.focal_plane - sim.tissue_z)
        acc = np.zeros((h, w), dtype=np.float32)

        col_vp = self._world_to_vp(
            sim.colony_pos.reshape(1, 3), center_xy, scale, shape
        )[0]
        ccx, ccy = float(col_vp[0]), float(col_vp[1])
        r_world = float(sim.colony_radius)
        r_col = r_world * scale

        pad = int(np.ceil(max(32.0, r_col * 0.28 + 24.0)))
        x0 = max(0, int(np.floor(ccx - r_col)) - pad)
        x1 = min(w, int(np.ceil(ccx + r_col)) + pad)
        y0 = max(0, int(np.floor(ccy - r_col)) - pad)
        y1 = min(h, int(np.ceil(ccy + r_col)) + pad)
        if x0 >= x1 or y0 >= y1:
            return np.zeros((h, w), dtype=np.uint8)

        rh, rw = y1 - y0, x1 - x0
        rcx, rcy = ccx - x0, ccy - y0
        roi = acc[y0:y1, x0:x1]

        # ── 1. Very delicate tangential chlorophyll limb-scatter veil ────
        dz_col = float(z_focus - sim.colony_pos[2])
        sigma_col = float(self._defocus_sigma(abs(dz_col), obj))
        yy, xx = np.ogrid[0:rh, 0:rw]
        dist = np.sqrt((xx - rcx) ** 2 + (yy - rcy) ** 2).astype(np.float32)
        rim_w = max(1.8, 2.1 * scale)
        limb_veil = 12.0 * np.exp(-((dist - r_col * 0.99) ** 2) / (2.0 * rim_w ** 2))
        if sigma_col > 0.35:
            limb_veil = fast_blur(limb_veil, sigma_col)
        roi += limb_veil

        # ── 2. Vectorized somatic cell cup-shaped chloroplasts (3D PSF!) ──
        som_vp = self._world_to_vp(somatic_world, center_xy, scale, shape)
        som_rx = som_vp[:, 0] - x0
        som_ry = som_vp[:, 1] - y0
        som_dz = np.abs(somatic_world[:, 2].astype(np.float32) - z_focus)
        som_sig = self._defocus_sigma(som_dz, obj)
        b0, b1, w1 = _bin_weights(som_sig)
        w0 = 1.0 - w1

        sig_cell = max(0.75, 1.02 * scale)
        flux_scale = float(2.0 * np.pi * sig_cell * sig_cell)
        base_amp = (
            195.0
            * flux_scale
            * sim.somatic_brightness
            * (0.85 + 0.15 * sim._somatic_size)
        )
        # Cup-shaped chloroplast dipole offset (bright cup apex + dim basal notch)
        cdx = sim._chloro_dir_world[:, 0].astype(np.float32) * (sig_cell * 0.52)
        cdy = sim._chloro_dir_world[:, 1].astype(np.float32) * (sig_cell * 0.52)

        for b in range(_N_BINS):
            m0 = (b0 == b) & (w0 > 0.01)
            m1 = (b1 == b) & (w1 > 0.01)
            if not (np.any(m0) or np.any(m1)):
                continue

            sig_b = float(_BLUR_BINS[b])
            sig_tot = float(np.hypot(sig_cell, sig_b))
            # Natural PSF dimming on out-of-focus hemisphere dots so the sharp
            # equatorial ring shines brightest while hemisphere dots stay distinct
            defocus_keep = 1.0 + 0.36 * (sig_b ** 1.0)

            imp = np.zeros((rh, rw), dtype=np.float32)
            for m, wt_arr in ((m0, w0), (m1, w1)):
                if not np.any(m):
                    continue
                wt = wt_arr[m]
                if b <= 1:
                    # Asymmetric cup-shaped crescent: bright shifted lobe + basal hollow
                    _splat_bilinear(imp, som_rx[m] + cdx[m], som_ry[m] + cdy[m],
                                    base_amp[m] * 0.88 * wt)
                    _splat_bilinear(imp, som_rx[m], som_ry[m],
                                    base_amp[m] * 0.34 * wt)
                    _splat_bilinear(imp, som_rx[m] - cdx[m] * 1.15, som_ry[m] - cdy[m] * 1.15,
                                    -base_amp[m] * 0.24 * wt)
                else:
                    _splat_bilinear(imp, som_rx[m], som_ry[m],
                                    base_amp[m] * wt * defocus_keep)

            blurred = fast_blur(imp, sig_tot)
            roi += np.maximum(blurred, 0.0)

        # ── 3. Internal daughter colonies (lushly stippled glowing spheroids!) ──
        if sim.n_gonidia > 0:
            gon_vp = self._world_to_vp(gonidia_world, center_xy, scale, shape)
            for idx in range(sim.n_gonidia):
                self._draw_chl_daughter(
                    acc,
                    sim,
                    idx,
                    float(gon_vp[idx, 0]),
                    float(gon_vp[idx, 1]),
                    float(gonidia_world[idx, 2]),
                    daughter_emb_world[idx],
                    center_xy,
                    scale,
                    z_focus,
                    obj,
                )

        # ── 4. Authentic widefield out-of-focus fluorescence bloom ─────────
        bloom_sig = max(3.5, 5.8 * scale)
        acc[y0:y1, x0:x1] += 0.11 * fast_blur(acc[y0:y1, x0:x1], bloom_sig)
        acc = _soft_highlight_rolloff(acc, knee=226.0, headroom=28.0)
        return np.clip(acc, 0.0, 255.0).astype(np.uint8)

    def _draw_chl_daughter(
        self,
        acc: np.ndarray,
        sim,
        idx: int,
        gx: float,
        gy: float,
        gz: float,
        emb_world: np.ndarray,
        center_xy: tuple[float, float],
        scale: float,
        z_focus: float,
        obj: int,
    ) -> None:
        """Render a single intensely glowing, richly stippled daughter colony in Chl."""
        h, w = acc.shape
        jr_world = float(sim._gonidia_radius[idx])
        jr = max(4.0, jr_world * scale)
        sig = float(self._defocus_sigma(abs(gz - z_focus), obj)) * 1.25

        pad = int(np.ceil(max(8.0, jr * 0.30 + sig * 3.0 + 6.0)))
        x0 = max(0, int(np.floor(gx - jr)) - pad)
        x1 = min(w, int(np.ceil(gx + jr)) + pad)
        y0 = max(0, int(np.floor(gy - jr)) - pad)
        y1 = min(h, int(np.ceil(gy + jr)) + pad)
        if x0 >= x1 or y0 >= y1:
            return

        ph, pw = y1 - y0, x1 - x0
        lcx, lcy = gx - x0, gy - y0

        yy, xx = np.ogrid[0:ph, 0:pw]
        dist = np.sqrt((xx - lcx) ** 2 + (yy - lcy) ** 2).astype(np.float32)
        inside = dist < jr * 1.03

        # Delicate limb-brightened chlorophyll shell base (NOT a flat saturated circle!)
        patch = np.zeros((ph, pw), dtype=np.float32)
        rim_sig = max(0.95, jr * 0.085)
        g_bright = float(sim.gonidia_brightness[idx])
        shell_glow = g_bright * (
            30.0 * np.exp(-((dist - jr * 0.95) ** 2) / (2.0 * rim_sig ** 2))
            + 9.0 * np.exp(-(dist ** 2) / (2.0 * (max(2.0, jr * 0.68)) ** 2))
        )
        patch[inside] = shell_glow[inside]

        # Vectorized dense glowing embryonic chloroplasts (crisp resolved stippling!)
        emb_vp = self._world_to_vp(emb_world, center_xy, scale, (h, w))
        ex = emb_vp[:, 0] - x0
        ey = emb_vp[:, 1] - y0
        ez_rel = np.abs(emb_world[:, 2] - gz).astype(np.float32)

        sig_emb = max(0.54, 0.55 * scale)
        emb_flux = float(2.0 * np.pi * sig_emb * sig_emb)
        z_norm = ez_rel / max(jr_world, 1.0)
        # Limb-brightened equatorial embryonic cells glow brightest
        wt = (0.68 + 0.52 * (1.0 - np.minimum(z_norm, 1.0))).astype(np.float32)
        emb_amps = 98.0 * emb_flux * g_bright * wt * sim._daughter_emb_bright[idx]

        imp = np.zeros((ph, pw), dtype=np.float32)
        _splat_bilinear(imp, ex, ey, emb_amps)
        patch += fast_blur(imp, sig_emb)

        # Preserve crisp granular contrast before defocus blur
        patch = _soft_highlight_rolloff(patch, knee=210.0, headroom=36.0)

        if sig > 0.30:
            # Natural widefield defocus softening (soft glow, zero flat blowout)
            patch = fast_blur(patch, sig) * (1.0 + 0.04 * min(sig, 4.0))

        acc[y0:y1, x0:x1] += patch

    # ────────────────────────────────────────────────────────────────────
    # Mode 2: Pherophorin ECM (PhII:YFP)
    # ────────────────────────────────────────────────────────────────────

    def render_pherophorin(
        self,
        sim,
        somatic_world: np.ndarray,
        gonidia_world: np.ndarray,
        voronoi_verts_world: np.ndarray,
        voronoi_mid_world: np.ndarray,
        center_xy: tuple[float, float],
        scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Render pherophorin ECM glycoprotein shell + crisp 3D Voronoi honeycomb lattice."""
        h, w = shape
        obj = sim.current_objectiv
        z_focus = float(sim.focal_plane - sim.tissue_z)
        acc = np.zeros((h, w), dtype=np.float32)

        col_vp = self._world_to_vp(
            sim.colony_pos.reshape(1, 3), center_xy, scale, shape
        )[0]
        ccx, ccy = float(col_vp[0]), float(col_vp[1])
        r_world = float(sim.colony_radius)
        r_ecm_world = r_world * 1.045
        r_ecm = r_ecm_world * scale

        pad = int(np.ceil(max(30.0, r_ecm * 0.28 + 20.0)))
        x0 = max(0, int(np.floor(ccx - r_ecm)) - pad)
        x1 = min(w, int(np.ceil(ccx + r_ecm)) + pad)
        y0 = max(0, int(np.floor(ccy - r_ecm)) - pad)
        y1 = min(h, int(np.ceil(ccy + r_ecm)) + pad)
        if x0 >= x1 or y0 >= y1:
            return np.zeros((h, w), dtype=np.uint8)

        rh, rw = y1 - y0, x1 - x0
        rcx, rcy = ccx - x0, ccy - y0
        roi = acc[y0:y1, x0:x1]

        # ── 1. Outer ECM boundary shell with true 3D limb-brightening & Z-sectioning ──
        dz_col = float(z_focus - sim.colony_pos[2])
        sigma_col = float(self._defocus_sigma(abs(dz_col), obj))
        yy, xx = np.ogrid[0:rh, 0:rw]
        dist = np.sqrt((xx - rcx) ** 2 + (yy - rcy) ** 2).astype(np.float32)
        rn = dist / max(r_ecm, 1.0)

        veil = np.zeros((rh, rw), dtype=np.float32)
        inside = rn < 1.0
        limb_path = 1.0 / np.sqrt(np.maximum(0.08, 1.0 - np.minimum(rn, 0.999) ** 2))
        veil[inside] = 5.5 * np.minimum(limb_path[inside], 3.8)

        rim_sig = max(1.05, 1.25 * scale)
        outer_rim = 132.0 * np.exp(-((dist - r_ecm) ** 2) / (2.0 * rim_sig ** 2))
        outer_rim += 26.0 * np.exp(-((dist - r_ecm * 1.01) ** 2) / (2.0 * (rim_sig * 2.5) ** 2))
        if sigma_col > 0.35:
            outer_rim = fast_blur(outer_rim, sigma_col)
            veil = fast_blur(veil, max(1.5, sigma_col * 0.7))
        else:
            veil = fast_blur(veil, max(1.2, 1.1 * scale))
        roi += veil + outer_rim

        # Crisp optical-section ring when Z slices off-equator (|dz| < R_ecm)
        if abs(dz_col) > 6.0 and abs(dz_col) < r_ecm_world * 0.95:
            r_sec = np.sqrt(max(0.0, r_ecm_world ** 2 - dz_col ** 2)) * scale
            sec_sig = max(1.05, 1.25 * scale)
            sec_w = 0.85 * (r_sec / max(r_ecm, 1.0))
            roi += 118.0 * sec_w * np.exp(-((dist - r_sec) ** 2) / (2.0 * sec_sig ** 2))

        # ── 2. Crisp 3D Spherical Voronoi Honeycomb Compartment Lattice ──
        if len(sim._voronoi_edges) > 0:
            v_vp = self._world_to_vp(voronoi_verts_world, center_xy, scale, shape)
            vx = v_vp[:, 0] - x0
            vy = v_vp[:, 1] - y0
            mid_z = voronoi_mid_world[:, 2].astype(np.float32)
            mid_dz = np.abs(mid_z - z_focus)
            # Authentic 3D optical sectioning on the gelatinous ECM compartment lattice:
            # crisp near the equatorial focal band, softly attenuating & blurring out of plane
            mid_sig = self._defocus_sigma(mid_dz, obj) * 0.88
            b0_arr, b1_arr, w1_arr = _bin_weights(mid_sig)

            mid_r_xy = np.hypot(
                voronoi_mid_world[:, 0] - sim.colony_pos[0],
                voronoi_mid_world[:, 1] - sim.colony_pos[1],
            )
            limb_wt = 0.62 + 0.68 * np.clip(mid_r_xy / max(r_world, 1.0), 0.0, 1.0)
            # Smooth continuous front-to-back optical depth attenuation (authentic 3D sectioning)
            hemi_z = (mid_z - np.float32(sim.colony_pos[2])) / np.float32(max(r_world * 0.28, 2.0))
            hemi_wt = np.float32(0.45) + np.float32(0.68) / (np.float32(1.0) + np.exp(-np.clip(hemi_z, -10.0, 10.0)))
            z_sec_wt = np.exp(-np.float32(0.5) * (mid_dz / np.float32(max(r_world * 0.65, 10.0))) ** 2)

            edge_bins = [None] * _N_BINS
            thickness = max(1, int(round(0.58 * scale)))
            edges = sim._voronoi_edges

            for e_idx in range(len(edges)):
                a, b_v = int(edges[e_idx, 0]), int(edges[e_idx, 1])
                x_a, y_a = float(vx[a]), float(vy[a])
                x_b, y_b = float(vx[b_v]), float(vy[b_v])
                if (max(x_a, x_b) < -8 or min(x_a, x_b) >= rw + 8
                        or max(y_a, y_b) < -8 or min(y_a, y_b) >= rh + 8):
                    continue
                p0 = (int(round(x_a * 16)), int(round(y_a * 16)))
                p1 = (int(round(x_b * 16)), int(round(y_b * 16)))
                base_val = (
                    92.0
                    * float(limb_wt[e_idx])
                    * float(hemi_wt[e_idx])
                    * float(0.45 + 0.55 * z_sec_wt[e_idx])
                    * float(sim._voronoi_edge_var[e_idx])
                )

                bn0 = int(b0_arr[e_idx])
                bn1 = int(b1_arr[e_idx])
                wt1 = float(w1_arr[e_idx])
                wt0 = 1.0 - wt1
                for bn, wt in ((bn0, wt0), (bn1, wt1)):
                    if wt < 0.02:
                        continue
                    if edge_bins[bn] is None:
                        edge_bins[bn] = np.zeros((rh, rw), dtype=np.float32)
                    # Compensate 1D line spread when blurred so honeycomb mesh stays luminous
                    sig_bn = float(_BLUR_BINS[bn])
                    spread_comp = 1.0 + 0.65 * sig_bn
                    cv2.line(
                        edge_bins[bn],
                        p0,
                        p1,
                        base_val * wt * spread_comp,
                        thickness,
                        cv2.LINE_AA,
                        shift=4,
                    )

            for bn in range(_N_BINS):
                if edge_bins[bn] is None:
                    continue
                roi += fast_blur(edge_bins[bn], float(_BLUR_BINS[bn]))

        # ── 3. Nested daughter-colony pherophorin ECM envelopes ──────────
        if sim.n_gonidia > 0:
            gon_vp = self._world_to_vp(gonidia_world, center_xy, scale, shape)
            for idx in range(sim.n_gonidia):
                gx, gy = float(gon_vp[idx, 0]), float(gon_vp[idx, 1])
                gz = float(gonidia_world[idx, 2])
                jr_world = float(sim._gonidia_radius[idx]) * 1.04
                jr = max(3.5, jr_world * scale)
                sig = float(self._defocus_sigma(abs(gz - z_focus), obj)) * 1.25

                dpad = int(np.ceil(max(6.0, jr * 0.25 + sig * 3.0 + 4.0)))
                dx0 = max(0, int(np.floor(gx - jr)) - dpad)
                dx1 = min(w, int(np.ceil(gx + jr)) + dpad)
                dy0 = max(0, int(np.floor(gy - jr)) - dpad)
                dy1 = min(h, int(np.ceil(gy + jr)) + dpad)
                if dx0 >= dx1 or dy0 >= dy1:
                    continue
                dyy, dxx = np.ogrid[dy0:dy1, dx0:dx1]
                dd = np.sqrt((dxx - gx) ** 2 + (dyy - gy) ** 2).astype(np.float32)
                drn = dd / max(jr, 1.0)
                d_sig = max(0.95, 0.95 * scale)
                g_bright = float(sim.gonidia_brightness[idx])
                d_patch = g_bright * (
                    104.0 * np.exp(-((dd - jr) ** 2) / (2.0 * d_sig ** 2))
                    + 11.0 * np.where(
                        drn < 1.0,
                        1.0 / np.sqrt(np.maximum(0.14, 1.0 - np.minimum(drn, 0.999) ** 2)),
                        0.0,
                    )
                )
                if sig > 0.30:
                    d_patch = fast_blur(d_patch, sig) * (1.0 + 0.16 * min(sig, 4.5))
                acc[dy0:dy1, dx0:dx1] += d_patch

        # ── 4. Widefield bloom & highlight knee ──────────────────────────
        bloom_sig = max(3.0, 5.0 * scale)
        acc[y0:y1, x0:x1] += 0.11 * fast_blur(acc[y0:y1, x0:x1], bloom_sig)
        acc = _soft_highlight_rolloff(acc, knee=226.0, headroom=28.0)
        return np.clip(acc, 0.0, 255.0).astype(np.uint8)

    # ────────────────────────────────────────────────────────────────────
    # Unified Transmitted Condenser Optics: Physical OpticalPathField
    # ────────────────────────────────────────────────────────────────────

    def render_transmitted_fields(
        self,
        sim,
        somatic_world: np.ndarray,
        gonidia_world: np.ndarray,
        daughter_emb_world: list[np.ndarray],
        center_xy: tuple[float, float],
        scale: float,
        shape: tuple[int, int],
    ):
        """Return viewport-space 3D physical OpticalPathField(opd, absorb, scatter, scale)
        of the rotating Volvox carteri colony for unified BF / Phase / DIC / Darkfield."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        h, w = shape
        obj = sim.current_objectiv
        z_focus = float(sim.focal_plane - sim.tissue_z)

        opd = np.zeros((h, w), dtype=np.float32)
        absorb = np.zeros((h, w), dtype=np.float32)
        scatter = np.zeros((h, w), dtype=np.float32)

        # ── 1. Sparse aqueous micro-debris floaters ──────────────────────
        n_f = len(sim._floater_xy)
        if n_f > 0:
            fvp = self._world_to_vp(sim._floater_xy, center_xy, scale, shape)
            for i in range(n_f):
                fx, fy = float(fvp[i, 0]), float(fvp[i, 1])
                fr = float(sim._floater_r[i]) * scale
                if fx < -20 or fx >= w + 20 or fy < -20 or fy >= h + 20:
                    continue
                fz = float(sim._floater_z[i])
                sig = float(self._defocus_sigma(abs(fz - z_focus), obj)) + 0.8
                dark = float(sim._floater_dark[i])
                rad = max(3, int(np.ceil(fr * 1.6 + sig * 2.5)))
                fx0, fx1 = max(0, int(fx) - rad), min(w, int(fx) + rad + 1)
                fy0, fy1 = max(0, int(fy) - rad), min(h, int(fy) + rad + 1)
                if fx0 >= fx1 or fy0 >= fy1:
                    continue
                yy_f, xx_f = np.ogrid[fy0:fy1, fx0:fx1]
                d_f = np.sqrt((xx_f - fx) ** 2 + (yy_f - fy) ** 2).astype(np.float32)
                eff_r = max(1.0, fr + sig * 0.55)
                atten = np.float32(dark / (1.0 + 0.35 * sig))
                core = np.exp(-(d_f ** 2) / (2.0 * (eff_r * 0.55) ** 2))
                opd[fy0:fy1, fx0:fx1] += core * (atten * np.float32(0.18))
                absorb[fy0:fy1, fx0:fx1] += core * (atten * np.float32(0.14))
                scatter[fy0:fy1, fx0:fx1] += core * (atten * np.float32(0.24))

        # Colony viewport bounding box
        col_vp = self._world_to_vp(
            sim.colony_pos.reshape(1, 3), center_xy, scale, shape
        )[0]
        ccx, ccy = float(col_vp[0]), float(col_vp[1])
        r_world = float(sim.colony_radius)
        r_col = r_world * scale
        r_ecm = r_col * 1.055

        pad = int(np.ceil(max(26.0, r_ecm * 0.25 + 18.0)))
        x0 = max(0, int(np.floor(ccx - r_ecm)) - pad)
        x1 = min(w, int(np.ceil(ccx + r_ecm)) + pad)
        y0 = max(0, int(np.floor(ccy - r_ecm)) - pad)
        y1 = min(h, int(np.ceil(ccy + r_ecm)) + pad)
        if x0 >= x1 or y0 >= y1:
            return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=float(scale))

        rh, rw = y1 - y0, x1 - x0
        rcx, rcy = ccx - x0, ccy - y0
        opd_roi = opd[y0:y1, x0:x1]
        abs_roi = absorb[y0:y1, x0:x1]
        sct_roi = scatter[y0:y1, x0:x1]

        # ── 2. Hollow gelatinous ECM sphere (smooth spherical shell OPD + refractive meniscus) ──
        dz_col = float(z_focus - sim.colony_pos[2])
        sigma_col = float(self._defocus_sigma(abs(dz_col), obj))
        yy, xx = np.ogrid[0:rh, 0:rw]
        dx = (xx - rcx).astype(np.float32)
        dy = (yy - rcy).astype(np.float32)
        dist = np.sqrt(dx * dx + dy * dy)
        r_norm = dist / max(r_ecm, 1.0)
        inside = r_norm < 1.0
        rn = np.minimum(r_norm, 1.0)

        r_in_norm = 0.85
        wall = np.zeros_like(dist)
        m_shell = inside & (rn >= r_in_norm)
        m_core = inside & (rn < r_in_norm)
        wall[m_shell] = np.sqrt(np.maximum(0.0, 1.0 - rn[m_shell] ** 2))
        wall[m_core] = (
            np.sqrt(np.maximum(0.0, 1.0 - rn[m_core] ** 2))
            - np.sqrt(np.maximum(0.0, r_in_norm ** 2 - rn[m_core] ** 2))
        )
        wmax = float(wall.max()) if wall.max() > 0 else 1.0
        wall /= wmax

        rim_w = max(0.95, 1.0 * scale)
        meniscus_ring = np.exp(-((dist - r_ecm) ** 2) / (2.0 * rim_w ** 2))

        ecm_opd = np.where(inside, np.float32(0.14) + np.float32(0.42) * wall, np.float32(0.0)) + np.float32(0.24) * meniscus_ring
        ecm_abs = np.where(inside, np.float32(0.04) + np.float32(0.11) * wall, np.float32(0.0)) + np.float32(0.24) * meniscus_ring
        ecm_sct = np.float32(0.32) * meniscus_ring + np.where(inside, np.float32(0.04) * wall, np.float32(0.0))

        # Off-equator optical-section ring when Z slices off-equator
        r_ecm_world = r_world * 1.055
        if abs(dz_col) > 8.0 and abs(dz_col) < r_ecm_world * 0.93:
            r_sec = np.sqrt(max(0.0, r_ecm_world ** 2 - dz_col ** 2)) * scale
            sec_w = max(1.2, 1.45 * scale)
            sec_strength = np.float32(0.45 * (r_sec / max(r_ecm, 1.0)))
            sec_ring = np.exp(-((dist - r_sec) ** 2) / (2.0 * sec_w ** 2)) * sec_strength
            ecm_opd += sec_ring * np.float32(0.22)
            ecm_abs += sec_ring * np.float32(0.18)
            ecm_sct += sec_ring * np.float32(0.22)

        if sigma_col > 0.35:
            ecm_opd = fast_blur(ecm_opd, min(sigma_col * 1.05, 10.0))
            ecm_abs = fast_blur(ecm_abs, min(sigma_col * 1.05, 10.0))
            ecm_sct = fast_blur(ecm_sct, min(sigma_col * 1.05, 10.0))

        opd_roi += ecm_opd
        abs_roi += ecm_abs
        sct_roi += ecm_sct

        # ── 3. Internal daughter colonies / gonidia (3D per-daughter Z-defocus + stippling) ──
        if sim.n_gonidia > 0:
            gon_vp = self._world_to_vp(gonidia_world, center_xy, scale, shape)
            z_order = np.argsort(gonidia_world[:, 2])
            for idx in z_order:
                idx = int(idx)
                gx = float(gon_vp[idx, 0])
                gy = float(gon_vp[idx, 1])
                gz = float(gonidia_world[idx, 2])
                jr_world = float(sim._gonidia_radius[idx])
                jr = max(4.0, jr_world * scale)
                sig = float(self._defocus_sigma(abs(gz - z_focus), obj)) * 1.30

                dpad = int(np.ceil(max(8.0, jr * 0.28 + sig * 3.0 + 4.0)))
                dx0 = max(0, int(np.floor(gx - jr)) - dpad)
                dx1 = min(w, int(np.ceil(gx + jr)) + dpad)
                dy0 = max(0, int(np.floor(gy - jr)) - dpad)
                dy1 = min(h, int(np.ceil(gy + jr)) + dpad)
                if dx0 >= dx1 or dy0 >= dy1:
                    continue

                ph, pw = dy1 - dy0, dx1 - dx0
                lcx, lcy = gx - dx0, gy - dy0
                dyy, dxx = np.ogrid[0:ph, 0:pw]
                dd = np.sqrt((dxx - lcx) ** 2 + (dyy - lcy) ** 2).astype(np.float32)
                drn = dd / max(jr, 1.0)
                d_inside = drn < 1.0
                drn_c = np.minimum(drn, 1.0)

                r_in = 0.78
                thick = np.zeros_like(dd)
                m_sh = d_inside & (drn_c >= r_in)
                m_co = d_inside & (drn_c < r_in)
                thick[m_sh] = np.sqrt(np.maximum(0.0, 1.0 - drn_c[m_sh] ** 2))
                thick[m_co] = (
                    np.sqrt(np.maximum(0.0, 1.0 - drn_c[m_co] ** 2))
                    - np.sqrt(np.maximum(0.0, r_in ** 2 - drn_c[m_co] ** 2))
                )
                tmax = float(thick.max()) if thick.max() > 0 else 1.0
                thick /= tmax

                dens_mult = np.float32(sim.gonidia_brightness[idx])
                d_rim_w = max(0.85, 0.85 * scale)
                d_rim = np.exp(-((dd - jr) ** 2) / (2.0 * d_rim_w ** 2))

                # Dense miniature embryonic somatic-cell stippling
                emb_world = daughter_emb_world[idx]
                emb_vp = self._world_to_vp(emb_world, center_xy, scale, (h, w))
                ex = emb_vp[:, 0] - dx0
                ey = emb_vp[:, 1] - dy0
                ez_rel = (emb_world[:, 2] - gz).astype(np.float32)
                sig_emb = max(0.54, 0.56 * scale)
                emb_flux = float(2.0 * np.pi * sig_emb * sig_emb)
                z_norm = ez_rel / max(jr_world, 1.0)
                wt = (0.45 + 0.55 * np.clip((z_norm + 0.35) / 1.05, 0.0, 1.0)).astype(np.float32)
                emb_amps = 1.0 * emb_flux * wt * sim._daughter_emb_bright[idx]

                imp = np.zeros((ph, pw), dtype=np.float32)
                _splat_bilinear(imp, ex, ey, emb_amps)
                stip = fast_blur(imp, sig_emb)
                stip_n = np.where(d_inside, np.float32(1.0) - np.exp(-stip * np.float32(0.85)), np.float32(0.0))

                d_opd = (
                    np.where(d_inside, (np.float32(0.32) + np.float32(0.46) * thick) * dens_mult, np.float32(0.0))
                    + np.float32(0.26) * d_rim
                    + np.float32(0.34) * stip_n
                )
                d_abs = (
                    np.where(d_inside, (np.float32(0.24) + np.float32(0.34) * thick) * dens_mult, np.float32(0.0))
                    + np.float32(0.36) * d_rim
                    + np.float32(0.42) * stip_n
                )
                d_sct = (
                    np.where(d_inside, np.float32(0.18) * thick * dens_mult, np.float32(0.0))
                    + np.float32(0.42) * d_rim
                    + np.float32(0.48) * stip_n
                )

                if sig > 0.30:
                    d_opd = fast_blur(d_opd, sig)
                    d_abs = fast_blur(d_abs, sig)
                    d_sct = fast_blur(d_sct, sig)

                opd[dy0:dy1, dx0:dx1] += d_opd
                absorb[dy0:dy1, dx0:dx1] += d_abs
                scatter[dy0:dy1, dx0:dx1] += d_sct

        # ── 4. ~300 Surface somatic cells (depth-binned 3D splatting + bridges + flagella rim) ──
        som_vp = self._world_to_vp(somatic_world, center_xy, scale, shape)
        som_rx = som_vp[:, 0] - x0
        som_ry = som_vp[:, 1] - y0
        som_z = somatic_world[:, 2].astype(np.float32)
        som_dz = som_z - z_focus
        som_sig = self._defocus_sigma(np.abs(som_dz), obj)

        # Delicate cytoplasmic bridges linking neighboring in-focus equatorial cells
        if len(sim._bridge_edges) > 0:
            a = sim._bridge_edges[:, 0]
            b = sim._bridge_edges[:, 1]
            near = (som_sig[a] < 1.9) & (som_sig[b] < 1.9)
            if np.any(near):
                bridge_buf = np.zeros((rh, rw), dtype=np.float32)
                for ia, ib in zip(a[near], b[near]):
                    avg_s = 0.5 * (float(som_sig[ia]) + float(som_sig[ib]))
                    val = max(0.25, 1.0 - avg_s / 2.2)
                    p0 = (int(round(som_rx[ia] * 16)), int(round(som_ry[ia] * 16)))
                    p1 = (int(round(som_rx[ib] * 16)), int(round(som_ry[ib] * 16)))
                    cv2.line(bridge_buf, p0, p1, val, 1, cv2.LINE_AA, shift=4)
                opd_roi += bridge_buf * np.float32(0.11)
                sct_roi += bridge_buf * np.float32(0.16)

        # Delicate surface flagella scatter rim on equatorial peripheral cells (all mags!)
        flag_buf = np.zeros((rh, rw), dtype=np.float32)
        flag_len = max(4.2, 5.6 * scale)
        for i in range(len(som_rx)):
            if som_sig[i] > 1.35:
                continue
            dx_c = float(som_rx[i] - rcx)
            dy_c = float(som_ry[i] - rcy)
            d_c = float(np.hypot(dx_c, dy_c))
            if d_c < r_col * 0.84:
                continue
            ux, uy = dx_c / (d_c + 1e-6), dy_c / (d_c + 1e-6)
            tx, ty = -uy, ux
            phase = float(sim.rotation_angle * 3.0 + i * 0.7)
            sway = 0.22 * np.sin(phase)
            val = max(0.30, 1.0 - float(som_sig[i]) / 1.5)
            for side in (-1.0, 1.0):
                sx = float(som_rx[i] + ux * (1.4 * scale))
                sy = float(som_ry[i] + uy * (1.4 * scale))
                mx = sx + (ux * 0.60 + tx * (side * 0.22 + sway)) * flag_len
                my = sy + (uy * 0.60 + ty * (side * 0.22 + sway)) * flag_len
                ex_f = sx + (ux * 1.00 + tx * (side * 0.48 - sway * 0.7)) * flag_len
                ey_f = sy + (uy * 1.00 + ty * (side * 0.48 - sway * 0.7)) * flag_len
                cv2.line(
                    flag_buf,
                    (int(round(sx * 16)), int(round(sy * 16))),
                    (int(round(mx * 16)), int(round(my * 16))),
                    val, 1, cv2.LINE_AA, shift=4,
                )
                cv2.line(
                    flag_buf,
                    (int(round(mx * 16)), int(round(my * 16))),
                    (int(round(ex_f * 16)), int(round(ey_f * 16))),
                    val * 0.55, 1, cv2.LINE_AA, shift=4,
                )
        opd_roi += flag_buf * np.float32(0.10)
        sct_roi += flag_buf * np.float32(0.38)
        abs_roi += flag_buf * np.float32(0.05)

        # Depth-binned somatic cell bodies (smooth C1 interpolation across 7 blur bins)
        b0, b1, w1 = _bin_weights(som_sig)
        w0 = 1.0 - w1
        sig_cell = max(0.72, 1.02 * scale)
        flux_scale = float(2.0 * np.pi * sig_cell * sig_cell)
        base_amp = (
            flux_scale
            * (0.80 + 0.24 * np.minimum(sim.somatic_brightness, 1.45))
            * sim._somatic_size
        )
        cdx = sim._chloro_dir_world[:, 0].astype(np.float32) * (sig_cell * 0.55)
        cdy = sim._chloro_dir_world[:, 1].astype(np.float32) * (sig_cell * 0.55)

        for b in range(_N_BINS):
            m0 = (b0 == b) & (w0 > 0.01)
            m1 = (b1 == b) & (w1 > 0.01)
            if not (np.any(m0) or np.any(m1)):
                continue
            sig_b = float(_BLUR_BINS[b])
            sig_tot = float(np.hypot(sig_cell, sig_b))
            defocus_keep = 1.0 + 0.24 * (sig_b ** 0.95)

            imp = np.zeros((rh, rw), dtype=np.float32)
            for m, wt_arr in ((m0, w0), (m1, w1)):
                if not np.any(m):
                    continue
                wt = wt_arr[m]
                _splat_bilinear(imp, som_rx[m], som_ry[m], base_amp[m] * wt * defocus_keep)
                if b <= 1:
                    _splat_bilinear(
                        imp, som_rx[m] + cdx[m], som_ry[m] + cdy[m],
                        base_amp[m] * 0.28 * wt,
                    )

            cell_f = fast_blur(imp, sig_tot)
            cell_sat = np.float32(1.0) - np.exp(-cell_f * np.float32(0.95))
            opd_roi += cell_sat * np.float32(0.68)
            abs_roi += cell_sat * np.float32(0.85)
            sct_roi += cell_sat * np.float32(0.72)

        return OpticalPathField(
            opd=opd,
            absorb=np.maximum(absorb, np.float32(0.0)),
            scatter=np.maximum(scatter, np.float32(0.0)),
            scale=float(scale),
        )
