"""Fast viewport-space optical renderer for the bacteria backend.

Renders E. coli rod-shaped bacilli directly into camera viewport coordinates
(H x W float32) at any objective magnification (10x, 20x, 40x, 100x), using:
  - Sub-pixel (1/8 px, shift=3) anti-aliased curved & septum-pinched capsules
  - Batched multi-shell optical-path thickness dome ``T`` with Zernike shade-off
  - Physically grounded phase-contrast halo from ``blur(T) - T``
  - World-anchored periodic agarose-pad texture & subtle stationary debris
  - Cytoplasmic GFP with clonal lognormal heterogeneity & widefield bloom
  - Bi-lobed / segregated DAPI nucleoids strictly excluding the cell poles
  - Fast pyramid Gaussian blur (constant cost for any blur radius)
"""

from __future__ import annotations

import cv2
import numpy as np


_TEX_WORLD_UM = 96.0      # periodic texture tile side in world units
_TEX_PX_PER_UM = 4.0      # native tile generation resolution
_SUBPIX_SHIFT = 3         # cv2 fixed-point sub-pixel shift (1/8 px precision)
_SUBPIX_MULT = 1 << _SUBPIX_SHIFT


def fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for 2D float32 arrays at any ``sigma``.

    Large kernels downsample by a power-of-two factor (INTER_AREA), blur at
    reduced resolution, and upsample back (INTER_LINEAR) so cost stays ~constant.
    """
    if sigma <= 0.25:
        return img
    if sigma < 4.0:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(np.log2(sigma / 2.0))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _paint_batched(canvas: np.ndarray, polys: list[np.ndarray],
                   values: list[int], n_bins: int = 24) -> None:
    """Fill polygons grouped by quantized uint8 intensity in batched cv2 calls."""
    if not polys:
        return
    arr = np.asarray(values, dtype=np.int32)
    step = max(1, 255 // n_bins)
    q = np.clip((arr // step) * step + step // 2, 1, 255)
    for lv in np.unique(q):
        group = [polys[i] for i in np.flatnonzero(q == lv)]
        cv2.fillPoly(canvas, group, int(lv), lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT)


def _rod_spine(
    cx: float,
    cy: float,
    half_len: float,
    half_wid: float,
    angle: float,
    sweep: float,
    pinch: float,
    n_septa: int,
    n_body: int,
):
    """Compute curved spine coordinates, local angles, normals, and pinch profile once."""
    r0 = max(0.55, float(half_wid))
    body_half = max(0.0, float(half_len) - r0)
    if body_half < 0.4:
        n_body = 2
        sweep = 0.0
    elif abs(sweep) < 0.02 and pinch <= 0.01 and n_septa == 0:
        n_body = 2

    u = np.linspace(-1.0, 1.0, n_body, dtype=np.float64)
    ang = angle + 0.5 * sweep * u

    if abs(sweep) > 1e-3 and body_half > 0.0:
        R = (2.0 * body_half) / sweep
        sx = R * (np.sin(ang) - np.sin(angle))
        sy = -R * (np.cos(ang) - np.cos(angle))
        sx -= 0.5 * (sx[0] + sx[-1])
        sy -= 0.5 * (sy[0] + sy[-1])
        sx += cx
        sy += cy
    else:
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        sx = cx + (u * body_half) * cos_a
        sy = cy + (u * body_half) * sin_a

    pinch_env = np.ones(n_body, dtype=np.float64)
    if pinch > 0.01 and body_half > 0.5:
        pinch_env *= 1.0 - pinch * np.exp(-((u / 0.22) ** 2))
    if n_septa > 0 and body_half > 2.0:
        for k in range(n_septa):
            u_s = -1.0 + 2.0 * (k + 1) / (n_septa + 1)
            pinch_env *= 1.0 - 0.18 * np.exp(-(((u - u_s) / (0.28 / n_septa)) ** 2))

    nx = -np.sin(ang)
    ny = np.cos(ang)
    return sx, sy, ang, nx, ny, pinch_env, r0, body_half


def _poly_from_spine(
    sx: np.ndarray,
    sy: np.ndarray,
    ang: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    pinch_env: np.ndarray,
    r0: float,
    w_scale: float,
    l_trim: float,
    cap_t_r: np.ndarray,
    cap_t_l: np.ndarray,
) -> np.ndarray:
    """Build sub-pixel int32 polygon from precomputed rod spine."""
    r = max(0.45, r0 * w_scale)
    if l_trim > 0.0 and len(sx) >= 2:
        # Gently pull the two ends inward along tangent for inner dome shells
        sx_e = sx.copy()
        sy_e = sy.copy()
        sx_e[0] += l_trim * np.cos(ang[0])
        sy_e[0] += l_trim * np.sin(ang[0])
        sx_e[-1] -= l_trim * np.cos(ang[-1])
        sy_e[-1] -= l_trim * np.sin(ang[-1])
    else:
        sx_e = sx
        sy_e = sy

    r_prof = r * pinch_env
    top_x = sx_e + nx * r_prof
    top_y = sy_e + ny * r_prof

    ang_r = ang[-1] + cap_t_r
    rcap_x = sx_e[-1] + r * np.cos(ang_r)
    rcap_y = sy_e[-1] + r * np.sin(ang_r)

    bot_x = (sx_e - nx * r_prof)[::-1]
    bot_y = (sy_e - ny * r_prof)[::-1]

    ang_l = ang[0] + cap_t_l
    lcap_x = sx_e[0] + r * np.cos(ang_l)
    lcap_y = sy_e[0] + r * np.sin(ang_l)

    px = np.concatenate([top_x, rcap_x, bot_x, lcap_x])
    py = np.concatenate([top_y, rcap_y, bot_y, lcap_y])
    pts = np.empty((len(px), 2), dtype=np.int32)
    pts[:, 0] = np.rint(px * _SUBPIX_MULT).astype(np.int32)
    pts[:, 1] = np.rint(py * _SUBPIX_MULT).astype(np.int32)
    return pts


def _simple_capsule_pts(
    cx: float,
    cy: float,
    half_len: float,
    half_wid: float,
    angle: float,
    cap_t_r: np.ndarray,
    cap_t_l: np.ndarray,
) -> np.ndarray:
    """Fast sub-pixel int32 polygon for a straight capsule (nucleoid lobes, etc.)."""
    r = max(0.50, float(half_wid))
    bh = max(0.0, float(half_len) - r)
    ca = np.cos(angle)
    sa = np.sin(angle)
    x0, y0 = cx - bh * ca, cy - bh * sa
    x1, y1 = cx + bh * ca, cy + bh * sa
    nx, ny = -sa * r, ca * r

    ang_r = angle + cap_t_r
    ang_l = angle + cap_t_l
    px = np.concatenate([
        [x0 + nx, x1 + nx],
        x1 + r * np.cos(ang_r),
        [x1 - nx, x0 - nx],
        x0 + r * np.cos(ang_l),
    ])
    py = np.concatenate([
        [y0 + ny, y1 + ny],
        y1 + r * np.sin(ang_r),
        [y1 - ny, y0 - ny],
        y0 + r * np.sin(ang_l),
    ])
    pts = np.empty((len(px), 2), dtype=np.int32)
    pts[:, 0] = np.rint(px * _SUBPIX_MULT).astype(np.int32)
    pts[:, 1] = np.rint(py * _SUBPIX_MULT).astype(np.int32)
    return pts


def _arc_point(
    cx: float,
    cy: float,
    half_len: float,
    half_wid: float,
    angle: float,
    sweep: float,
    frac: float,
) -> tuple[float, float, float]:
    """Return (x, y, local_angle) at fractional position ``frac`` in [-1, 1]
    along a curved rod's centerline."""
    body_half = max(0.0, half_len - half_wid)
    s_pos = frac * half_len
    if abs(sweep) > 1e-3 and body_half > 0.5:
        R = (2.0 * body_half) / sweep
        ang_local = angle + 0.5 * sweep * np.clip(s_pos / max(body_half, 1e-6), -1.1, 1.1)
        a_lo = angle - 0.5 * sweep
        a_hi = angle + 0.5 * sweep
        mx = 0.5 * R * (np.sin(a_lo) + np.sin(a_hi) - 2.0 * np.sin(angle))
        my = -0.5 * R * (np.cos(a_lo) + np.cos(a_hi) - 2.0 * np.cos(angle))
        px = cx + R * (np.sin(ang_local) - np.sin(angle)) - mx
        py = cy - R * (np.cos(ang_local) - np.cos(angle)) - my
        return float(px), float(py), float(ang_local)
    px = cx + s_pos * np.cos(angle)
    py = cy + s_pos * np.sin(angle)
    return float(px), float(py), float(angle)


class BacteriaRenderer:
    """Photorealistic viewport-space renderer for E. coli microscopy."""

    # Phase-contrast optical constants (authentic 100x agarose pad matching real E. coli)
    PHASE_BG = 144.0              # smooth medium neutral gray (~134-140 after vignette)
    PHASE_BODY_DARK = 96.0        # optical-path darkening at full T=1
    PHASE_SHADEOFF = 26.0         # Zernike interior shade-off (rim darker than center)
    PHASE_HALO_TIGHT = 195.0      # crisp narrow luminous halo hugging cell flanks & clefts
    PHASE_HALO_WIDE = 62.0        # gentle outer bright halo decay
    PHASE_TEX_AMP = 2.6           # subtle agarose pad organic shading
    PHASE_CYTO_TEX = 11.5         # mottled intracellular cytoplasmic phase texture

    # Fluorescence constants (clean velvety dark sCMOS baseline)
    GFP_BG = 4.0
    GFP_PEAK = 182.0
    GFP_GLOW = 0.18

    DAPI_BG = 2.4
    DAPI_CYTO_SILHOUETTE = 20.0   # faint cell outline revealing dark poles
    DAPI_PEAK = 218.0
    DAPI_GLOW = 0.15

    def __init__(self, seed: int = 42, world_size: int = 512):
        self._seed = int(seed)
        self._world_size = int(world_size)

        # Precompute semicircular cap angle arrays for fast polygon construction
        self._cap_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for n_cap in (4, 5, 6, 7):
            tr = np.linspace(0.5 * np.pi, -0.5 * np.pi, n_cap + 2, dtype=np.float64)[1:-1]
            tl = np.linspace(-0.5 * np.pi, -1.5 * np.pi, n_cap + 2, dtype=np.float64)[1:-1]
            self._cap_cache[n_cap] = (tr, tl)

        # Periodic world-space low-frequency agarose pad texture tile (Fourier filtered)
        rng = np.random.default_rng(self._seed + 9101)
        n = int(_TEX_WORLD_UM * _TEX_PX_PER_UM)
        k = np.fft.fftfreq(n)
        k2 = k[:, None] ** 2 + k[None, :] ** 2

        # Smooth agarose pad substrate shading (~2.2 um correlation length)
        sig_pad = 2.2 * _TEX_PX_PER_UM
        g_pad = np.exp(-2.0 * (np.pi * sig_pad) ** 2 * k2)
        pad = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * g_pad))
        self._pad_tile = ((pad - pad.mean()) / (pad.std() + 1e-6)).astype(np.float32)

        # Finer intracellular cytoplasmic micro-texture (~0.30 um correlation length)
        sig_cyto = 0.30 * _TEX_PX_PER_UM
        g_cyto = np.exp(-2.0 * (np.pi * sig_cyto) ** 2 * k2)
        cyto = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * g_cyto))
        self._cyto_tile = ((cyto - cyto.mean()) / (cyto.std() + 1e-6)).astype(np.float32)

        self._pad_cache: dict[float, np.ndarray] = {}
        self._cyto_cache: dict[float, np.ndarray] = {}

        # Stationary agarose-pad micro-debris specks (world coords, very subtle)
        deb_rng = np.random.default_rng(self._seed + 31337)
        n_deb = max(55, (world_size * world_size) // 4000)
        self._debris_x = deb_rng.uniform(0, world_size, n_deb).astype(np.float32)
        self._debris_y = deb_rng.uniform(0, world_size, n_deb).astype(np.float32)
        self._debris_r = deb_rng.uniform(0.16, 0.42, n_deb).astype(np.float32)
        signs = np.where(deb_rng.random(n_deb) < 0.72, -1.0, 1.0)
        self._debris_amp = (signs * deb_rng.uniform(7.0, 16.0, n_deb)).astype(np.float32)

    def _sample_tile(
        self,
        tile_src: np.ndarray,
        cache: dict[float, np.ndarray],
        ox: float,
        oy: float,
        scale: float,
        h: int,
        w: int,
    ) -> np.ndarray:
        """Sample a periodic world-space texture tile into viewport coords."""
        key = round(scale, 4)
        tile = cache.get(key)
        if tile is None:
            n = max(16, int(round(_TEX_WORLD_UM * scale)))
            interp = cv2.INTER_AREA if scale < _TEX_PX_PER_UM else cv2.INTER_LINEAR
            tile = cv2.resize(tile_src, (n, n), interpolation=interp)
            cache[key] = tile
        n = tile.shape[0]
        shift_x = int(round(ox * scale))
        shift_y = int(round(oy * scale))
        ix = (np.arange(w, dtype=np.int32) + shift_x) % n
        iy = (np.arange(h, dtype=np.int32) + shift_y) % n
        return tile[iy[:, None], ix[None, :]]

    @staticmethod
    def _visible_indices(sim, ox: float, oy: float, fov_w: float, fov_h: float) -> np.ndarray:
        """Return indices of cells whose bounding boxes intersect the viewport."""
        if len(sim.x) == 0:
            return np.empty(0, dtype=np.int32)
        max_cold = float(sim._cold_elongation.max()) if len(sim._cold_elongation) else 0.0
        margin = 8.0 + 4.0 * max_cold
        mask = (
            (sim.x >= ox - margin)
            & (sim.x <= ox + fov_w + margin)
            & (sim.y >= oy - margin)
            & (sim.y <= oy + fov_h + margin)
        )
        return np.flatnonzero(mask)

    def _cell_geom_viewport(self, sim, idx: int, ox: float, oy: float, scale: float):
        """Compute viewport-space rod parameters for cell ``idx``."""
        L_w, W_w = sim._cell_size_world(idx)
        cx = (float(sim.x[idx]) - ox) * scale
        cy = (float(sim.y[idx]) - oy) * scale
        hl = 0.5 * L_w * scale
        hw = 0.5 * W_w * scale
        angle = float(sim.theta[idx])

        cold_e = float(sim._cold_elongation[idx]) if idx < len(sim._cold_elongation) else 0.0
        if cold_e > 1.5:
            kappa = float(sim._filament_curvature[idx])
            sweep = float(np.clip(kappa * (1.0 + cold_e * 0.6), -0.65, 0.65))
            n_septa = int(min(8, max(1, int(cold_e))))
            n_body = int(np.clip(L_w * 1.4, 7, 17))
            pinch = 0.0
        else:
            base_curv = float(sim._cell_curvature[idx]) if idx < len(sim._cell_curvature) else 0.0
            sweep = base_curv * (L_w / 4.0)
            n_septa = 0
            div_prog = sim._division_progress(idx)
            if div_prog > 0.44:
                t = (div_prog - 0.44) / 0.56
                pinch = 0.44 * (t * t * (3.0 - 2.0 * t))
            else:
                pinch = 0.0
            n_body = 9 if (pinch > 0.01 or abs(sweep) > 0.03) else 2
        return cx, cy, hl, hw, angle, sweep, pinch, n_septa, n_body

    # ── Mode 0: Phase-Contrast ────────────────────────────────────────────

    def render_phase(
        self,
        sim,
        ox: float,
        oy: float,
        scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Render phase-contrast micrograph as float32 (H, W) in ~[0, 255]."""
        h, w = shape
        fov_w = w / scale
        fov_h = h / scale

        # 1. Smooth neutral-gray agarose pad + subtle low-frequency organic shading
        pad_tex = self._sample_tile(self._pad_tile, self._pad_cache, ox, oy, scale, h, w)
        img = np.full((h, w), self.PHASE_BG, dtype=np.float32)
        img += self.PHASE_TEX_AMP * pad_tex

        # 2. Subtle stationary substrate micro-debris (only if resolvable)
        if scale >= 1.5:
            dmask = (
                (self._debris_x >= ox - 2.0)
                & (self._debris_x <= ox + fov_w + 2.0)
                & (self._debris_y >= oy - 2.0)
                & (self._debris_y <= oy + fov_h + 2.0)
            )
            didx = np.flatnonzero(dmask)
            if len(didx) > 0:
                deb_pos = np.zeros((h, w), dtype=np.uint8)
                deb_neg = np.zeros((h, w), dtype=np.uint8)
                for di in didx:
                    dx = (float(self._debris_x[di]) - ox) * scale
                    dy = (float(self._debris_y[di]) - oy) * scale
                    dr = max(0.5, float(self._debris_r[di]) * scale)
                    amp = float(self._debris_amp[di])
                    pt = (int(round(dx * _SUBPIX_MULT)), int(round(dy * _SUBPIX_MULT)))
                    rad = max(1, int(round(dr * _SUBPIX_MULT)))
                    val = int(min(255, abs(amp) * 6.0))
                    target = deb_pos if amp > 0 else deb_neg
                    cv2.circle(target, pt, rad, val, -1, lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT)
                deb_field = (deb_pos.astype(np.float32) - deb_neg.astype(np.float32)) / 6.0
                deb_field = fast_blur(deb_field, max(0.6, 0.25 * scale))
                img += deb_field

        # 3. Antibiotic disks (if placed)
        for dcx_w, dcy_w, dr_w, _strength in sim._antibiotic_disks:
            dcx = (dcx_w - ox) * scale
            dcy = (dcy_w - oy) * scale
            dr = dr_w * scale
            if -dr <= dcx <= w + dr and -dr <= dcy <= h + dr:
                disk_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.circle(
                    disk_mask,
                    (int(round(dcx)), int(round(dcy))),
                    max(1, int(round(dr))),
                    255,
                    -1,
                    lineType=cv2.LINE_AA,
                )
                dm = fast_blur(disk_mask.astype(np.float32) / 255.0, max(1.0, 0.8 * scale))
                img = img * (1.0 - dm) + 215.0 * dm

        vis = self._visible_indices(sim, ox, oy, fov_w, fov_h)
        if len(vis) == 0:
            return img

        # 4. Batched optical-path thickness shells + per-cell density + shade-off + septa
        outer_polys: list[np.ndarray] = []
        outer_vals: list[int] = []
        mid_polys: list[np.ndarray] = []
        mid_vals: list[int] = []
        core_polys: list[np.ndarray] = []
        core_vals: list[int] = []
        ghost_polys: list[np.ndarray] = []
        septum = np.zeros((h, w), dtype=np.uint8)
        cell_rim = np.zeros((h, w), dtype=np.uint8)
        has_septum = False

        n_cap = 7 if scale >= 3.0 else 4
        cap_r, cap_l = self._cap_cache[n_cap]
        p_dens = getattr(sim, "_phase_density", None)

        for idx in vis:
            ii = int(idx)
            cx, cy, hl, hw, angle, sweep, pinch, n_septa, n_body = self._cell_geom_viewport(
                sim, ii, ox, oy, scale
            )
            sx, sy, ang, nx, ny, p_env, r0, _bh = _rod_spine(
                cx, cy, hl, hw, angle, sweep, pinch, n_septa, n_body
            )
            pts_o = _poly_from_spine(sx, sy, ang, nx, ny, p_env, r0, 1.0, 0.0, cap_r, cap_l)
            if not sim.alive[ii]:
                ghost_polys.append(pts_o)
                continue

            dens = float(p_dens[ii]) if (p_dens is not None and ii < len(p_dens)) else 1.0
            d_u8 = int(np.clip(round(dens * 212.0), 130, 255))

            outer_polys.append(pts_o)
            outer_vals.append(d_u8)
            if hw >= 1.1:
                mid_polys.append(
                    _poly_from_spine(sx, sy, ang, nx, ny, p_env, r0, 0.78, 0.16 * r0, cap_r, cap_l)
                )
                mid_vals.append(d_u8)
            if hw >= 1.6:
                core_polys.append(
                    _poly_from_spine(sx, sy, ang, nx, ny, p_env, r0, 0.50, 0.36 * r0, cap_r, cap_l)
                )
                core_vals.append(d_u8)

            div_prog = sim._division_progress(ii)
            if div_prog > 0.48 and hw >= 1.4:
                has_septum = True
                strength = min(1.0, (div_prog - 0.48) / 0.52)
                perp = angle + 0.5 * np.pi
                span = hw * (1.0 - 0.12 * pinch)
                p0 = (
                    int(round((cx - np.cos(perp) * span) * _SUBPIX_MULT)),
                    int(round((cy - np.sin(perp) * span) * _SUBPIX_MULT)),
                )
                p1 = (
                    int(round((cx + np.cos(perp) * span) * _SUBPIX_MULT)),
                    int(round((cy + np.sin(perp) * span) * _SUBPIX_MULT)),
                )
                thick = max(1, int(round(0.22 * scale * (0.65 + 0.55 * strength))))
                cv2.line(
                    septum, p0, p1, int(round(255 * strength)),
                    thick, lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT,
                )

            if n_septa > 0 and hw >= 1.3:
                has_septum = True
                for k in range(n_septa):
                    frac = -1.0 + 2.0 * (k + 1) / (n_septa + 1)
                    ax_, ay_, aa_ = _arc_point(cx, cy, hl, hw, angle, sweep, frac * 0.85)
                    perp = aa_ + 0.5 * np.pi
                    p0 = (
                        int(round((ax_ - np.cos(perp) * hw) * _SUBPIX_MULT)),
                        int(round((ay_ - np.sin(perp) * hw) * _SUBPIX_MULT)),
                    )
                    p1 = (
                        int(round((ax_ + np.cos(perp) * hw) * _SUBPIX_MULT)),
                        int(round((ay_ + np.sin(perp) * hw) * _SUBPIX_MULT)),
                    )
                    cv2.line(
                        septum, p0, p1, 180, max(1, int(round(0.18 * scale))),
                        lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT,
                    )

        T_outer = np.zeros((h, w), dtype=np.uint8)
        T_mid = np.zeros((h, w), dtype=np.uint8)
        T_core = np.zeros((h, w), dtype=np.uint8)
        if outer_polys:
            _paint_batched(T_outer, outer_polys, outer_vals, n_bins=18)
            # Crisp thin bright phase cleft along every rod boundary (separates touching palisades)
            cleft_th = max(1, int(round(0.16 * scale)))
            cv2.polylines(
                cell_rim, outer_polys, True, 255, thickness=cleft_th,
                lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT,
            )
        if mid_polys:
            _paint_batched(T_mid, mid_polys, mid_vals, n_bins=18)
        if core_polys:
            _paint_batched(T_core, core_polys, core_vals, n_bins=18)

        T = (
            0.52 * (T_outer.astype(np.float32) / 212.0)
            + 0.30 * (T_mid.astype(np.float32) / 212.0)
            + 0.18 * (T_core.astype(np.float32) / 212.0)
        )
        T = fast_blur(T, max(0.32, 0.13 * scale))

        sep_f = None
        if has_septum:
            sep_f = fast_blur(septum.astype(np.float32) / 255.0, max(0.32, 0.13 * scale))
            T = np.clip(T - 0.56 * sep_f * T, 0.0, 1.35)

        if ghost_polys:
            ghost = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(ghost, ghost_polys, 255, lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT)
            ghost_f = fast_blur(ghost.astype(np.float32) / 255.0, max(0.4, 0.18 * scale))
            T = np.maximum(T, 0.16 * ghost_f)

        # Shade-off (dark outer envelope, subtly lighter mottled interior)
        S = fast_blur(T_core.astype(np.float32) / 212.0, max(0.45, 0.22 * scale))
        if scale >= 2.0:
            cyto_tex = self._sample_tile(
                self._cyto_tile, self._cyto_cache, ox, oy, scale, h, w
            )
            interior_mod = self.PHASE_SHADEOFF * S + self.PHASE_CYTO_TEX * cyto_tex * np.minimum(T, 1.0)
        else:
            interior_mod = self.PHASE_SHADEOFF * S

        # 5. Zernike phase-contrast optical-path gradient halo: blur(T) - T
        # Plus crisp bright boundary cleft between closely packed palisade neighbors
        halo_tight = np.clip(fast_blur(T, 0.44 * scale) - T, 0.0, None)
        halo_wide = np.clip(fast_blur(T, 1.12 * scale) - T, 0.0, None)
        rim_f = fast_blur(cell_rim.astype(np.float32) / 255.0, max(0.32, 0.13 * scale))
        # Cleft brightens right along exterior/contact boundary without washing out cell core
        cleft_bright = rim_f * np.clip(1.05 - 0.85 * S, 0.0, 1.0)

        img += (
            -self.PHASE_BODY_DARK * T
            + interior_mod
            + self.PHASE_HALO_TIGHT * halo_tight
            + self.PHASE_HALO_WIDE * halo_wide
            + 26.0 * cleft_bright
        )
        if sep_f is not None:
            img += 24.0 * sep_f * np.clip(T * 1.4, 0.0, 1.0)
        return np.clip(img, 0.0, 255.0)

    def render_transmitted_fields(
        self,
        sim,
        ox: float,
        oy: float,
        scale: float,
        shape: tuple[int, int],
    ):
        """Return viewport-space ``OpticalPathField`` for unified condenser optics."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        h, w = shape
        fov_w = w / scale
        fov_h = h / scale

        # 1. Subtle agarose pad background OPD + micro-debris
        pad_tex = self._sample_tile(self._pad_tile, self._pad_cache, ox, oy, scale, h, w)
        opd = (0.015 * pad_tex).astype(np.float32)
        absorb = np.zeros((h, w), dtype=np.float32)
        scatter = np.zeros((h, w), dtype=np.float32)

        if scale >= 1.5:
            dmask = (
                (self._debris_x >= ox - 2.0)
                & (self._debris_x <= ox + fov_w + 2.0)
                & (self._debris_y >= oy - 2.0)
                & (self._debris_y <= oy + fov_h + 2.0)
            )
            didx = np.flatnonzero(dmask)
            if len(didx) > 0:
                deb_u8 = np.zeros((h, w), dtype=np.uint8)
                for di in didx:
                    dx = (float(self._debris_x[di]) - ox) * scale
                    dy = (float(self._debris_y[di]) - oy) * scale
                    dr = max(0.5, float(self._debris_r[di]) * scale)
                    pt = (int(round(dx * _SUBPIX_MULT)), int(round(dy * _SUBPIX_MULT)))
                    rad = max(1, int(round(dr * _SUBPIX_MULT)))
                    val = int(min(255, abs(float(self._debris_amp[di])) * 8.0))
                    cv2.circle(deb_u8, pt, rad, val, -1, lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT)
                deb_f = fast_blur(deb_u8.astype(np.float32) / 255.0, max(0.55, 0.24 * scale))
                opd += 0.14 * deb_f
                absorb += 0.04 * deb_f
                scatter += 0.22 * deb_f

        # 2. Antibiotic disks (if placed)
        for dcx_w, dcy_w, dr_w, _strength in sim._antibiotic_disks:
            dcx = (dcx_w - ox) * scale
            dcy = (dcy_w - oy) * scale
            dr = dr_w * scale
            if -dr <= dcx <= w + dr and -dr <= dcy <= h + dr:
                disk_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.circle(
                    disk_mask,
                    (int(round(dcx)), int(round(dcy))),
                    max(1, int(round(dr))),
                    255,
                    -1,
                    lineType=cv2.LINE_AA,
                )
                dm = fast_blur(disk_mask.astype(np.float32) / 255.0, max(1.0, 0.8 * scale))
                opd += 0.85 * dm
                absorb += 0.40 * dm
                scatter += 0.65 * dm

        vis = self._visible_indices(sim, ox, oy, fov_w, fov_h)
        if len(vis) == 0:
            return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=float(scale))

        # 3. Crisp rod-shaped E. coli bacilli OPD domes + division septa + cell-wall scatter
        outer_polys: list[np.ndarray] = []
        mid_polys: list[np.ndarray] = []
        core_polys: list[np.ndarray] = []
        ghost_polys: list[np.ndarray] = []
        septum = np.zeros((h, w), dtype=np.uint8)
        has_septum = False

        n_cap = 7 if scale >= 3.0 else 4
        cap_r, cap_l = self._cap_cache[n_cap]

        for idx in vis:
            ii = int(idx)
            cx, cy, hl, hw, angle, sweep, pinch, n_septa, n_body = self._cell_geom_viewport(
                sim, ii, ox, oy, scale
            )
            sx, sy, ang, nx, ny, p_env, r0, _bh = _rod_spine(
                cx, cy, hl, hw, angle, sweep, pinch, n_septa, n_body
            )
            pts_o = _poly_from_spine(sx, sy, ang, nx, ny, p_env, r0, 1.0, 0.0, cap_r, cap_l)
            if not sim.alive[ii]:
                ghost_polys.append(pts_o)
                continue

            outer_polys.append(pts_o)
            if hw >= 1.1:
                mid_polys.append(
                    _poly_from_spine(sx, sy, ang, nx, ny, p_env, r0, 0.78, 0.16 * r0, cap_r, cap_l)
                )
            if hw >= 1.6:
                core_polys.append(
                    _poly_from_spine(sx, sy, ang, nx, ny, p_env, r0, 0.50, 0.36 * r0, cap_r, cap_l)
                )

            div_prog = sim._division_progress(ii)
            if div_prog > 0.58 and hw >= 1.4:
                has_septum = True
                strength = min(1.0, (div_prog - 0.58) / 0.42)
                perp = angle + 0.5 * np.pi
                span = hw * (1.0 - 0.12 * pinch)
                p0 = (
                    int(round((cx - np.cos(perp) * span) * _SUBPIX_MULT)),
                    int(round((cy - np.sin(perp) * span) * _SUBPIX_MULT)),
                )
                p1 = (
                    int(round((cx + np.cos(perp) * span) * _SUBPIX_MULT)),
                    int(round((cy + np.sin(perp) * span) * _SUBPIX_MULT)),
                )
                thick = max(1, int(round(0.20 * scale * (0.6 + 0.5 * strength))))
                cv2.line(
                    septum, p0, p1, int(round(255 * strength)),
                    thick, lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT,
                )

            if n_septa > 0 and hw >= 1.3:
                has_septum = True
                for k in range(n_septa):
                    frac = -1.0 + 2.0 * (k + 1) / (n_septa + 1)
                    ax_, ay_, aa_ = _arc_point(cx, cy, hl, hw, angle, sweep, frac * 0.85)
                    perp = aa_ + 0.5 * np.pi
                    p0 = (
                        int(round((ax_ - np.cos(perp) * hw) * _SUBPIX_MULT)),
                        int(round((ay_ - np.sin(perp) * hw) * _SUBPIX_MULT)),
                    )
                    p1 = (
                        int(round((ax_ + np.cos(perp) * hw) * _SUBPIX_MULT)),
                        int(round((ay_ + np.sin(perp) * hw) * _SUBPIX_MULT)),
                    )
                    cv2.line(
                        septum, p0, p1, 180, max(1, int(round(0.18 * scale))),
                        lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT,
                    )

        T_outer = np.zeros((h, w), dtype=np.uint8)
        T_mid = np.zeros((h, w), dtype=np.uint8)
        T_core = np.zeros((h, w), dtype=np.uint8)
        wall_u8 = np.zeros((h, w), dtype=np.uint8)
        if outer_polys:
            cv2.fillPoly(T_outer, outer_polys, 255, lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT)
            wall_th = max(1, int(round(0.18 * scale)))
            cv2.polylines(
                wall_u8, outer_polys, True, 255, thickness=wall_th,
                lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT,
            )
        if mid_polys:
            cv2.fillPoly(T_mid, mid_polys, 255, lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT)
        if core_polys:
            cv2.fillPoly(T_core, core_polys, 255, lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT)

        T = (
            0.52 * (T_outer.astype(np.float32) / 255.0)
            + 0.30 * (T_mid.astype(np.float32) / 255.0)
            + 0.18 * (T_core.astype(np.float32) / 255.0)
        )
        T = fast_blur(T, max(0.32, 0.13 * scale))
        wall_f = fast_blur(wall_u8.astype(np.float32) / 255.0, max(0.32, 0.14 * scale))

        sep_f = None
        if has_septum:
            sep_f = fast_blur(septum.astype(np.float32) / 255.0, max(0.35, 0.14 * scale))
            T = np.clip(T - 0.45 * sep_f * T, 0.0, 1.0)

        if ghost_polys:
            ghost = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(ghost, ghost_polys, 255, lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT)
            ghost_f = fast_blur(ghost.astype(np.float32) / 255.0, max(0.4, 0.18 * scale))
            T = np.maximum(T, 0.18 * ghost_f)

        # Rod capsule OPD dome (~0.62–0.76) with subtle internal nucleoid/cytoplasmic modulation
        cell_opd = 0.68 * T + 0.08 * wall_f
        if scale >= 2.0:
            cyto_tex = self._sample_tile(
                self._cyto_tile, self._cyto_cache, ox, oy, scale, h, w
            )
            cell_opd = cell_opd + 0.055 * cyto_tex * T

        opd += cell_opd
        absorb += 0.042 * T + 0.025 * wall_f
        scatter += 0.54 * wall_f + 0.14 * T
        if sep_f is not None:
            scatter += 0.12 * sep_f * T

        return OpticalPathField(
            opd=opd,
            absorb=absorb,
            scatter=scatter,
            scale=float(scale),
        )

    # ── Mode 1: Cytoplasmic GFP ───────────────────────────────────────────

    def render_gfp(
        self,
        sim,
        ox: float,
        oy: float,
        scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Render cytoplasmic GFP widefield fluorescence as float32 (H, W)."""
        h, w = shape
        fov_w = w / scale
        fov_h = h / scale

        vis = self._visible_indices(sim, ox, oy, fov_w, fov_h)
        if len(vis) == 0:
            return np.full((h, w), self.GFP_BG, dtype=np.float32)

        has_expression = sim._gfp_induced or sim._gfp_basal_expression > 0
        n_cap = 7 if scale >= 3.0 else 4
        cap_r, cap_l = self._cap_cache[n_cap]

        outer_polys: list[np.ndarray] = []
        outer_vals: list[int] = []
        mid_polys: list[np.ndarray] = []
        mid_vals: list[int] = []
        core_polys: list[np.ndarray] = []
        core_vals: list[int] = []
        septum = np.zeros((h, w), dtype=np.uint8)
        has_septum = False

        for idx in vis:
            ii = int(idx)
            cell_f = float(sim._gfp_cell_factor[ii]) if ii < len(sim._gfp_cell_factor) else 1.0
            if not sim.alive[ii]:
                level = 0.14 * (float(sim.gfp_expression[ii]) if has_expression else 1.0)
            elif has_expression:
                level = float(sim.gfp_expression[ii]) * cell_f
            else:
                level = cell_f * 0.88

            if level <= 0.005:
                continue

            val_u8 = int(np.clip(round(level * 185.0), 1, 255))
            cx, cy, hl, hw, angle, sweep, pinch, n_septa, n_body = self._cell_geom_viewport(
                sim, ii, ox, oy, scale
            )
            sx, sy, ang, nx, ny, p_env, r0, _bh = _rod_spine(
                cx, cy, hl, hw, angle, sweep, pinch, n_septa, n_body
            )
            outer_polys.append(
                _poly_from_spine(sx, sy, ang, nx, ny, p_env, r0, 1.0, 0.0, cap_r, cap_l)
            )
            outer_vals.append(val_u8)

            if sim.alive[ii] and hw >= 1.1:
                mid_polys.append(
                    _poly_from_spine(sx, sy, ang, nx, ny, p_env, r0, 0.76, 0.16 * r0, cap_r, cap_l)
                )
                mid_vals.append(val_u8)
            if sim.alive[ii] and hw >= 1.6:
                core_polys.append(
                    _poly_from_spine(sx, sy, ang, nx, ny, p_env, r0, 0.48, 0.34 * r0, cap_r, cap_l)
                )
                core_vals.append(val_u8)

            div_prog = sim._division_progress(ii)
            if sim.alive[ii] and div_prog > 0.55 and hw >= 1.4:
                has_septum = True
                strength = min(1.0, (div_prog - 0.55) / 0.45)
                perp = angle + 0.5 * np.pi
                p0 = (
                    int(round((cx - np.cos(perp) * hw) * _SUBPIX_MULT)),
                    int(round((cy - np.sin(perp) * hw) * _SUBPIX_MULT)),
                )
                p1 = (
                    int(round((cx + np.cos(perp) * hw) * _SUBPIX_MULT)),
                    int(round((cy + np.sin(perp) * hw) * _SUBPIX_MULT)),
                )
                cv2.line(
                    septum, p0, p1, int(round(255 * strength)),
                    max(1, int(round(0.20 * scale))),
                    lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT,
                )

        sig_outer = np.zeros((h, w), dtype=np.uint8)
        sig_mid = np.zeros((h, w), dtype=np.uint8)
        sig_core = np.zeros((h, w), dtype=np.uint8)
        _paint_batched(sig_outer, outer_polys, outer_vals, n_bins=24)
        _paint_batched(sig_mid, mid_polys, mid_vals, n_bins=24)
        _paint_batched(sig_core, core_polys, core_vals, n_bins=24)

        sig = (
            0.54 * sig_outer.astype(np.float32)
            + 0.30 * sig_mid.astype(np.float32)
            + 0.16 * sig_core.astype(np.float32)
        ) * (self.GFP_PEAK / 185.0)

        if has_septum:
            sep_f = fast_blur(septum.astype(np.float32) / 255.0, max(0.35, 0.14 * scale))
            sig *= 1.0 - 0.55 * sep_f

        if scale >= 2.0:
            cyto_tex = self._sample_tile(
                self._cyto_tile, self._cyto_cache, ox, oy, scale, h, w
            )
            sig *= 1.0 + 0.16 * cyto_tex

        sig = fast_blur(sig, max(0.40, 0.16 * scale))
        if self.GFP_GLOW > 0.0:
            sig = sig + self.GFP_GLOW * fast_blur(sig, max(1.5, 2.4 * scale))

        return np.clip(self.GFP_BG + sig, 0.0, 255.0)

    # ── Mode 2: DAPI Nucleoids ────────────────────────────────────────────

    def render_dapi(
        self,
        sim,
        ox: float,
        oy: float,
        scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Render DAPI DNA fluorescence with bi-lobed pole-excluding nucleoids."""
        h, w = shape
        fov_w = w / scale
        fov_h = h / scale

        vis = self._visible_indices(sim, ox, oy, fov_w, fov_h)
        if len(vis) == 0:
            return np.full((h, w), self.DAPI_BG, dtype=np.float32)

        n_cap = 6 if scale >= 3.0 else 4
        cap_r, cap_l = self._cap_cache[n_cap]
        lobe_cap_r, lobe_cap_l = self._cap_cache[5]
        core_cap_r, core_cap_l = self._cap_cache[4]

        cyto_polys: list[np.ndarray] = []
        dead_polys: list[np.ndarray] = []
        nuc_o_polys: list[np.ndarray] = []
        nuc_o_vals: list[int] = []
        nuc_c_polys: list[np.ndarray] = []
        nuc_c_vals: list[int] = []

        for idx in vis:
            ii = int(idx)
            cx, cy, hl, hw, angle, sweep, pinch, n_septa, n_body = self._cell_geom_viewport(
                sim, ii, ox, oy, scale
            )
            sx, sy, ang, nx, ny, p_env, r0, _bh = _rod_spine(
                cx, cy, hl, hw, angle, sweep, pinch, n_septa, n_body
            )
            if not sim.alive[ii]:
                dead_polys.append(
                    _poly_from_spine(sx, sy, ang, nx, ny, p_env, r0 * 1.12, 1.0, 0.0, cap_r, cap_l)
                )
                continue

            cyto_polys.append(
                _poly_from_spine(sx, sy, ang, nx, ny, p_env, r0, 1.0, 0.0, cap_r, cap_l)
            )

            phi = sim._cell_phase(ii)
            dna_var = float(sim._dapi_cell_factor[ii]) if ii < len(sim._dapi_cell_factor) else 1.0
            dna_level = (0.82 + 0.30 * phi) * dna_var
            val_u8 = int(np.clip(round(dna_level * 185.0), 50, 255))
            core_u8 = int(np.clip(round(val_u8 * 1.15), 60, 255))

            cold_e = float(sim._cold_elongation[ii]) if ii < len(sim._cold_elongation) else 0.0
            if cold_e > 1.5:
                n_nuc = int(min(8, max(2, 2 + int(cold_e))))
                lobe_hl = max(1.0, hl * 0.56 / n_nuc)
                lobe_hw = max(0.8, hw * 0.72)
                for k in range(n_nuc):
                    frac = -0.78 + 1.56 * (k + 0.5) / n_nuc
                    lx, ly, la = _arc_point(cx, cy, hl, hw, angle, sweep, frac)
                    nuc_o_polys.append(
                        _simple_capsule_pts(lx, ly, lobe_hl, lobe_hw, la, lobe_cap_r, lobe_cap_l)
                    )
                    nuc_o_vals.append(val_u8)
                    nuc_c_polys.append(
                        _simple_capsule_pts(lx, ly, lobe_hl * 0.65, lobe_hw * 0.62, la, core_cap_r, core_cap_l)
                    )
                    nuc_c_vals.append(core_u8)
                continue

            # Bi-lobed / segregated bacterial nucleoids strictly excluding cell poles!
            # Outer edge of each lobe stays <= 0.74 * hl (leaving >= 26% dark pole caps).
            sep_frac = 0.16 + 0.33 * phi      # 0.16*hl (newborn peanut) -> 0.49*hl (segregated)
            lobe_hl = max(0.95, hl * (0.28 - 0.04 * phi))
            lobe_hw = max(0.85, hw * 0.74)
            jit = float(sim._dapi_lobe_jitter[ii]) if ii < len(sim._dapi_lobe_jitter) else 0.0

            for sign in (-1.0, 1.0):
                frac = sign * sep_frac + 0.025 * jit
                lx, ly, la = _arc_point(cx, cy, hl, hw, angle, sweep, frac)
                perp = la + 0.5 * np.pi
                tx = np.cos(perp) * hw * 0.08 * sign * jit
                ty = np.sin(perp) * hw * 0.08 * sign * jit

                nuc_o_polys.append(
                    _simple_capsule_pts(lx + tx, ly + ty, lobe_hl, lobe_hw, la, lobe_cap_r, lobe_cap_l)
                )
                nuc_o_vals.append(val_u8)

                if lobe_hw >= 1.0:
                    nuc_c_polys.append(
                        _simple_capsule_pts(
                            lx + tx, ly + ty, lobe_hl * 0.65, lobe_hw * 0.62,
                            la, core_cap_r, core_cap_l,
                        )
                    )
                    nuc_c_vals.append(core_u8)

        cyto = np.zeros((h, w), dtype=np.uint8)
        if dead_polys:
            cv2.fillPoly(cyto, dead_polys, 140, lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT)
        if cyto_polys:
            cv2.fillPoly(cyto, cyto_polys, 255, lineType=cv2.LINE_AA, shift=_SUBPIX_SHIFT)

        nuc_outer = np.zeros((h, w), dtype=np.uint8)
        nuc_core = np.zeros((h, w), dtype=np.uint8)
        _paint_batched(nuc_outer, nuc_o_polys, nuc_o_vals, n_bins=20)
        _paint_batched(nuc_core, nuc_c_polys, nuc_c_vals, n_bins=20)

        cyto_f = fast_blur(cyto.astype(np.float32) / 255.0, max(0.35, 0.15 * scale))
        nuc = (
            0.55 * nuc_outer.astype(np.float32)
            + 0.45 * nuc_core.astype(np.float32)
        ) * (self.DAPI_PEAK / 185.0)

        if scale >= 2.5:
            cyto_tex = self._sample_tile(
                self._cyto_tile, self._cyto_cache, ox, oy, scale, h, w
            )
            nuc *= 1.0 + 0.12 * cyto_tex

        nuc = fast_blur(nuc, max(0.45, 0.19 * scale))
        if self.DAPI_GLOW > 0.0:
            nuc = nuc + self.DAPI_GLOW * fast_blur(nuc, max(1.4, 2.2 * scale))

        img = self.DAPI_BG + self.DAPI_CYTO_SILHOUETTE * cyto_f + nuc
        return np.clip(img, 0.0, 255.0)

    # ── Mode 2 (alternate): Attractant heatmap ────────────────────────────

    def render_attractant(
        self,
        sim,
        ox: float,
        oy: float,
        scale: float,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Render attractant concentration heatmap + cell markers in viewport space."""
        h, w = shape
        field = sim._attractant
        if field.max() < 0.001:
            return np.zeros((h, w), dtype=np.float32)

        fov_w = w / scale
        fov_h = h / scale

        M = np.array(
            [[1.0 / scale, 0.0, ox], [0.0, 1.0 / scale, oy]],
            dtype=np.float32,
        )
        sampled = cv2.warpAffine(
            field, M, (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        img = (sampled / max(float(field.max()), 0.01) * 200.0).clip(0.0, 255.0)

        vis = self._visible_indices(sim, ox, oy, fov_w, fov_h)
        if len(vis) > 0:
            dots = np.zeros((h, w), dtype=np.uint8)
            rad = max(1, int(round(0.6 * scale * _SUBPIX_MULT)))
            for idx in vis:
                if not sim.alive[idx]:
                    continue
                cx = (float(sim.x[idx]) - ox) * scale
                cy = (float(sim.y[idx]) - oy) * scale
                cv2.circle(
                    dots,
                    (int(round(cx * _SUBPIX_MULT)), int(round(cy * _SUBPIX_MULT))),
                    rad,
                    255,
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=_SUBPIX_SHIFT,
                )
            img = np.maximum(img, dots.astype(np.float32))
        return img
