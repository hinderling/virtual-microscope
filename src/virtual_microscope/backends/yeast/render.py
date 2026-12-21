"""Fast viewport-space optical renderer for budding yeast (S. cerevisiae).

Renders only visible cells directly into camera pixels (world -> viewport px
with objective magnification folded into ``scale``), using:

  - Fast power-of-two pyramid Gaussian blur (constant cost for any sigma)
  - Cached periodic Fourier-filtered texture tiles (world-anchored pad and
    cytoplasm granularity that move rigidly with XY pan and cells)
  - Sub-pixel (1/16 px, shift=4) smooth ovoid mother + teardrop bud contours
    drawn individually to avoid OpenCV even-odd XOR overlap artifacts
  - Physical phase-contrast halo from optical thickness gradient ``blur(T) - T``
  - Distinct translucent internal vacuoles with soft tonoplast borders and
    crisp dark refractile cell walls
  - Calcofluor-White 3D chitin cell walls with intense bud-neck septum rings
    and delicate annular bud scars on older mother walls
  - Cytoplasmic GFP with soft dark vacuolar exclusion voids matching the exact
    phase-contrast vacuole geometry
"""

from __future__ import annotations

import cv2
import numpy as np

# Precomputed unit-circle trig tables for smooth subpixel ellipse polygons
_N_PTS_HI = 40
_N_PTS_LO = 18
_ANG_HI = np.linspace(0.0, 2.0 * np.pi, _N_PTS_HI, endpoint=False, dtype=np.float32)
_COS_HI = np.cos(_ANG_HI)
_SIN_HI = np.sin(_ANG_HI)
_ANG_LO = np.linspace(0.0, 2.0 * np.pi, _N_PTS_LO, endpoint=False, dtype=np.float32)
_COS_LO = np.cos(_ANG_LO)
_SIN_LO = np.sin(_ANG_LO)

# Subpixel fixed-point shift for cv2 drawing (1/16 px resolution)
_SHIFT = 4
_SHIFT_MULT = float(1 << _SHIFT)

# Nested dome shells for 3D ellipsoidal optical thickness T = sqrt(1 - r^2)
_DOME_SCALES_HI = (1.00, 0.87, 0.72, 0.54, 0.34)
_DOME_LEVELS_HI = (0.36, 0.60, 0.78, 0.91, 1.00)
_DOME_SCALES_LO = (1.00, 0.72, 0.42)
_DOME_LEVELS_LO = (0.45, 0.78, 1.00)

# Periodic tile parameters (in world units ~ um)
_CYTO_TILE_UM = 48.0
_CYTO_TILE_N = 256
_PAD_TILE_UM = 256.0
_PAD_TILE_N = 256


def fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur of a float32 2D array for any sigma.

    Uses cv2.GaussianBlur directly for small sigma and a power-of-two
    pyramid downsample/upsample for large sigma so cost stays ~constant.
    """
    if sigma <= 0.25:
        return img
    if sigma < 3.5:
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


def ellipse_edge_radius(a: float, b: float, orientation: float, angle: float) -> float:
    """Distance from center to boundary of ellipse (semi-axes a, b) at angle."""
    d = angle - orientation
    cd = np.cos(d)
    sd = np.sin(d)
    denom = np.sqrt((b * cd) ** 2 + (a * sd) ** 2)
    return (a * b) / max(denom, 1e-6)


def bud_geometry(
    mx: float,
    my: float,
    mr: float,
    masp: float,
    mori: float,
    bud_angle: float,
    bud_size: float,
) -> tuple[float, float, float, float, float, float, float, float]:
    """Compute exact bud and bud-neck geometry attached seamlessly to mother.

    Returns
    -------
    (bx, by, bud_b, bud_asp, bud_ori, nx, ny, neck_half_w)
        All positions/sizes in world units.
    """
    a_m = mr * masp
    b_m = mr
    r_edge = ellipse_edge_radius(a_m, b_m, mori, bud_angle)

    # Smooth bud dimensions from tiny nascent pimple (bud_size ~ 0.02)
    # to full pre-scission daughter (bud_size ~ 0.82)
    bud_b = mr * bud_size * 0.92
    bud_asp = 1.04 + 0.16 * min(1.0, bud_size / 0.82)
    bud_a = bud_b * bud_asp
    bud_ori = bud_angle

    # Smooth attachment distance: tucked in wall when nascent, kissing at neck at M-phase
    prog = min(1.0, bud_size / 0.82)
    attach_frac = 0.46 + 0.44 * (prog ** 0.78)
    dist = r_edge + bud_a * attach_frac

    ca = np.cos(bud_angle)
    sa = np.sin(bud_angle)
    bx = mx + ca * dist
    by = my + sa * dist

    # Neck constriction sits right at the junction between mother wall and bud
    neck_r = r_edge + bud_a * (0.02 + 0.03 * prog)
    nx = mx + ca * neck_r
    ny = my + sa * neck_r

    # Constricted chitin-ring neck half-width (slender organic yeast waist)
    neck_half_w = min(mr * 0.35, max(0.28, bud_b * 0.48))
    return bx, by, bud_b, bud_asp, bud_ori, nx, ny, neck_half_w


def _ellipse_pts_float(
    cx: float,
    cy: float,
    a: float,
    b: float,
    ori: float,
    hi_res: bool = True,
    oval_taper: float = 0.0,
    wobble_amp: float = 0.0,
    wobble_phase: float = 0.0,
) -> np.ndarray:
    """Build a (N, 2) float32 polygon (in viewport px) for an organic ovoid."""
    ang = _ANG_HI if hi_res else _ANG_LO
    cs = _COS_HI if hi_res else _COS_LO
    sn = _SIN_HI if hi_res else _SIN_LO
    if wobble_amp != 0.0:
        wob = 1.0 + wobble_amp * (
            0.65 * np.cos(2.0 * ang + wobble_phase)
            + 0.35 * np.sin(3.0 * ang - wobble_phase)
        )
        lx = a * cs * wob
        ly_base = b * sn * wob
    else:
        lx = a * cs
        ly_base = b * sn
    if oval_taper != 0.0:
        ly = ly_base * (1.0 - oval_taper * cs)
    else:
        ly = ly_base
    co = float(np.cos(ori))
    so = float(np.sin(ori))
    pts = np.empty((len(cs), 2), dtype=np.float32)
    pts[:, 0] = cx + lx * co - ly * so
    pts[:, 1] = cy + lx * so + ly * co
    return pts


def _to_fixed(pts_f: np.ndarray) -> np.ndarray:
    """Convert float32 viewport-px polygon to int32 fixed-point (shift=4)."""
    return np.rint(pts_f * _SHIFT_MULT).astype(np.int32)


def _scaled_fixed(pts_f: np.ndarray, cx: float, cy: float, s: float) -> np.ndarray:
    """Scale float32 polygon about (cx, cy) by ``s`` and return int32 fixed-point."""
    c = np.array([cx, cy], dtype=np.float32)
    return np.rint((c + s * (pts_f - c)) * _SHIFT_MULT).astype(np.int32)


def _fill_polys_union(canvas: np.ndarray, polys: list[np.ndarray], color: int) -> None:
    """Fill each polygon individually so touching/overlapping cells never XOR out."""
    for p in polys:
        cv2.fillPoly(canvas, [p], color, lineType=cv2.LINE_AA, shift=_SHIFT)


def _fill_polys_values(
    canvas: np.ndarray,
    polys: list[np.ndarray],
    values: list[float],
) -> None:
    """Fill each polygon individually with its own scalar value in [0, 1]."""
    for p, v in zip(polys, values):
        c = int(np.clip(round(v * 255.0), 0, 255))
        if c > 0:
            cv2.fillPoly(canvas, [p], c, lineType=cv2.LINE_AA, shift=_SHIFT)


def _make_periodic_noise_tile(n: int, sigma_px: float, seed: int) -> np.ndarray:
    """Generate a seamless tileable band-limited Gaussian noise field (mean=0, std=1)."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n)
    k2 = k[:, None] ** 2 + k[None, :] ** 2
    filt = np.exp(-2.0 * (np.pi * sigma_px) ** 2 * k2)
    tile = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * filt))
    std = float(tile.std())
    if std > 1e-8:
        tile = (tile - float(tile.mean())) / std
    return tile.astype(np.float32)


class YeastRenderer:
    """Viewport-space renderer for phase-contrast, Calcofluor-White, and GFP."""

    def __init__(self, seed: int = 42):
        # Fine periodic cytoplasm granularity tile (~0.32 um organelle grain)
        cyto_sig = 0.32 * (_CYTO_TILE_N / _CYTO_TILE_UM)
        self._cyto_tile = _make_periodic_noise_tile(_CYTO_TILE_N, cyto_sig, seed + 1013)
        # Medium-scale wall chitin heterogeneity tile (~2.8 um)
        wall_sig = 2.8 * (_CYTO_TILE_N / _CYTO_TILE_UM)
        self._wall_mod_tile = _make_periodic_noise_tile(_CYTO_TILE_N, wall_sig, seed + 4057)
        # Subtle agarose-pad low-frequency background tile (~16 um correlation length)
        pad_sig = 16.0 * (_PAD_TILE_N / _PAD_TILE_UM)
        self._pad_tile = _make_periodic_noise_tile(_PAD_TILE_N, pad_sig, seed + 2027)
        # Fine pad micro-grain tile (~1.8 um)
        pad_fine_sig = 1.8 * (_PAD_TILE_N / _PAD_TILE_UM)
        self._pad_fine_tile = _make_periodic_noise_tile(_PAD_TILE_N, pad_fine_sig, seed + 3041)

        self._pad_cache: dict[tuple[int, int, float, float, float], np.ndarray] = {}

    def _sample_tile_world(
        self,
        tile: np.ndarray,
        tile_um: float,
        x0_world: float,
        y0_world: float,
        scale: float,
        h: int,
        w: int,
    ) -> np.ndarray:
        """Sample a periodic world-space tile into a (h, w) float32 viewport."""
        n = tile.shape[0]
        px_per_um = n / tile_um
        inv_scale = 1.0 / max(scale, 1e-6)
        wx = (x0_world + np.arange(w, dtype=np.float32) * inv_scale) * px_per_um
        wy = (y0_world + np.arange(h, dtype=np.float32) * inv_scale) * px_per_um
        ix = np.mod(np.rint(wx).astype(np.int32), n)
        iy = np.mod(np.rint(wy).astype(np.int32), n)
        return tile[iy[:, None], ix[None, :]]

    def _pad_background(
        self,
        x0_world: float,
        y0_world: float,
        scale: float,
        h: int,
        w: int,
    ) -> np.ndarray:
        """Cached neutral-gray agarose pad texture at the current stage position."""
        key = (h, w, round(x0_world, 2), round(y0_world, 2), round(scale, 4))
        bg = self._pad_cache.get(key)
        if bg is None:
            coarse = self._sample_tile_world(
                self._pad_tile, _PAD_TILE_UM, x0_world, y0_world, scale, h, w
            )
            fine = self._sample_tile_world(
                self._pad_fine_tile, _PAD_TILE_UM, x0_world, y0_world, scale, h, w
            )
            # Clean medium-neutral gray agarose pad (~152) matching real 100x phase-contrast
            # (gives ample headroom for crisp luminous bright outer phase halos ~210-228)
            bg = (152.0 + 1.8 * coarse + 0.65 * fine).astype(np.float32)
            if len(self._pad_cache) >= 4:
                self._pad_cache.clear()
            self._pad_cache[key] = bg
        return bg

    def _cyto_texture(
        self,
        x0_world: float,
        y0_world: float,
        scale: float,
        h: int,
        w: int,
    ) -> np.ndarray:
        """World-anchored fine cytoplasmic granularity field."""
        if scale < 1.5:
            return np.zeros((h, w), dtype=np.float32)
        tex = self._sample_tile_world(
            self._cyto_tile, _CYTO_TILE_UM, x0_world, y0_world, scale, h, w
        )
        if scale >= 4.0:
            tex = cv2.GaussianBlur(tex, (0, 0), 0.65)
        return tex

    def _visible_cells(self, sim, x0: float, y0: float, fov: float) -> np.ndarray:
        """Return indices of alive cells whose bounding box overlaps the FOV."""
        n = sim.n_cells
        if n == 0:
            return np.empty(0, dtype=np.int32)
        alive = sim.alive[:n]
        xs = sim.x[:n]
        ys = sim.y[:n]
        margin = 14.0
        vis = (
            alive
            & (xs >= x0 - margin)
            & (xs <= x0 + fov + margin)
            & (ys >= y0 - margin)
            & (ys <= y0 + fov + margin)
        )
        return np.flatnonzero(vis)

    def _collect_geometry(
        self, sim, indices: np.ndarray, x0: float, y0: float, scale: float
    ) -> dict:
        """Collect mother, bud, neck, vacuole, and scar geometry in viewport px."""
        hi_res = scale >= 2.0
        mothers = []
        buds = []
        necks = []
        vacuoles = []
        droplets = []
        scars = []

        for i in indices:
            mx_w = float(sim.x[i])
            my_w = float(sim.y[i])
            mr_w = float(sim.radius[i])
            asp = float(sim._aspect_ratio[i]) if i < len(sim._aspect_ratio) else 1.18
            ori = float(sim._orientation[i]) if i < len(sim._orientation) else 0.0
            pc = float(sim._phase_contrast[i]) if i < len(sim._phase_contrast) else 0.85
            is_dead = bool(i < len(sim._dead_cells) and sim._dead_cells[i])
            gfp = float(sim.gfp_intensity[i]) if sim.gfp_expression else 0.0
            taper = float(sim._oval_taper[i]) if hasattr(sim, "_oval_taper") and i < len(sim._oval_taper) else 0.05
            wamp = float(sim._wobble_amp[i]) if hasattr(sim, "_wobble_amp") and i < len(sim._wobble_amp) else 0.02
            wph = float(sim._wobble_phase[i]) if hasattr(sim, "_wobble_phase") and i < len(sim._wobble_phase) else 0.0
            zoff = float(sim._z_offset[i]) if hasattr(sim, "_z_offset") and i < len(sim._z_offset) else 0.0

            mx = (mx_w - x0) * scale
            my = (my_w - y0) * scale
            a_px = mr_w * asp * scale
            b_px = mr_w * scale

            mothers.append((i, mx, my, a_px, b_px, ori, pc, is_dead, gfp, taper, wamp, wph, zoff))

            # Vacuoles inside mother
            if not is_dead and i < len(sim._vacuoles):
                co, so = float(np.cos(ori)), float(np.sin(ori))
                for vx, vy, vr in sim._vacuoles[i]:
                    wx = vx * mr_w * asp * co - vy * mr_w * so
                    wy = vx * mr_w * asp * so + vy * mr_w * co
                    vr_px = vr * mr_w * scale
                    if vr_px >= 0.7:
                        vacuoles.append((
                            mx + wx * scale,
                            my + wy * scale,
                            vr_px * (1.0 + 0.07 * (asp - 1.0)),
                            vr_px,
                            ori,
                            min(1.0, vr / 0.36),
                        ))

            # Cytoplasmic granules & refractile lipid droplets (resolved at >= 40x)
            if not is_dead and scale >= 3.0 and i < len(sim._lipid_droplets):
                co, so = float(np.cos(ori)), float(np.sin(ori))
                for g_idx, (dx, dy) in enumerate(sim._lipid_droplets[i]):
                    wx = dx * mr_w * asp * co - dy * mr_w * so
                    wy = dx * mr_w * asp * so + dy * mr_w * co
                    # Deterministic mix of dark dense granules (~70%) and bright refractile lipid bodies (~30%)
                    h_g = (i * 11 + g_idx * 17) % 10
                    is_bright = h_g < 3
                    rad_scale = 0.78 + 0.55 * ((h_g * 37) % 10) / 9.0
                    droplets.append((mx + wx * scale, my + wy * scale, is_bright, rad_scale))

            # Bud scars on mother cell wall / poles (annular chitin craters)
            if i < len(sim._bud_scars):
                for s_idx, scar_ang in enumerate(sim._bud_scars[i]):
                    r_edge_w = ellipse_edge_radius(mr_w * asp, mr_w, ori, scar_ang)
                    # Prefer siting near outer wall rim / pole so crescent/ring craters read cleanly
                    h_val = (np.sin(scar_ang * 12.9898 + (i + 1) * 78.233 + s_idx * 37.719) * 43758.5453) % 1.0
                    radial_frac = 0.80 + 0.16 * float(h_val)
                    sx = mx + float(np.cos(scar_ang)) * r_edge_w * radial_frac * scale
                    sy = my + float(np.sin(scar_ang)) * r_edge_w * radial_frac * scale
                    foreshort = 0.50 + 0.38 * (1.0 - (radial_frac - 0.80) / 0.16)
                    scar_r_px = max(0.95, 0.43 * scale)
                    scars.append((sx, sy, scar_r_px, scar_r_px * foreshort, scar_ang + np.pi * 0.5))

            # Attached daughter bud
            bsize = float(sim.bud_size[i])
            if bsize > 0.01:
                bang = float(sim.bud_angle[i])
                bx_w, by_w, bb_w, basp, bori, nx_w, ny_w, nhw_w = bud_geometry(
                    mx_w, my_w, mr_w, asp, ori, bang, bsize
                )
                bx = (bx_w - x0) * scale
                by = (by_w - y0) * scale
                ba_px = bb_w * basp * scale
                bb_px = bb_w * scale
                nx = (nx_w - x0) * scale
                ny = (ny_w - y0) * scale
                nhw_px = nhw_w * scale

                buds.append((i, bx, by, ba_px, bb_px, bori, pc * 0.93, is_dead, gfp, bsize, wamp * 0.8, wph + 1.1, zoff))
                necks.append((nx, ny, bang, nhw_px, bsize, is_dead))

                # Mature buds (>0.52) inherit a small growing vacuole
                if not is_dead and bsize > 0.52:
                    v_prog = (bsize - 0.52) / 0.30
                    bvr_px = bb_px * (0.24 + 0.16 * min(1.0, v_prog))
                    if bvr_px >= 0.8:
                        vacuoles.append((
                            bx + float(np.cos(bori)) * bb_px * 0.06,
                            by + float(np.sin(bori)) * bb_px * 0.06,
                            bvr_px,
                            bvr_px * 0.92,
                            bori,
                            0.72 * min(1.0, v_prog),
                        ))

        return {
            "hi_res": hi_res,
            "mothers": mothers,
            "buds": buds,
            "necks": necks,
            "vacuoles": vacuoles,
            "droplets": droplets,
            "scars": scars,
        }

    # ── Channel 0: Phase-Contrast ────────────────────────────────────────

    def render_phase_contrast(
        self, sim, x0: float, y0: float, fov: float, h: int, w: int
    ) -> np.ndarray:
        """Render agarose-pad phase-contrast viewport (float32, nominal 0..255)."""
        scale = w / float(fov)
        img = self._pad_background(x0, y0, scale, h, w).copy()

        indices = self._visible_cells(sim, x0, y0, fov)
        if len(indices) == 0:
            return img

        geom = self._collect_geometry(sim, indices, x0, y0, scale)
        hi_res = geom["hi_res"]
        dome_scales = _DOME_SCALES_HI if hi_res else _DOME_SCALES_LO
        dome_levels = _DOME_LEVELS_HI if hi_res else _DOME_LEVELS_LO

        dome_u8 = np.zeros((h, w), dtype=np.uint8)
        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        dead_u8 = np.zeros((h, w), dtype=np.uint8)
        wall_u8 = np.zeros((h, w), dtype=np.uint8)
        inner_rim_u8 = np.zeros((h, w), dtype=np.uint8)
        pc_u8 = np.zeros((h, w), dtype=np.uint8)
        soft_mask_u8 = np.zeros((h, w), dtype=np.uint8)

        live_outer: list[np.ndarray] = []
        live_inset: list[np.ndarray] = []
        live_inner_rim: list[np.ndarray] = []
        tiny_bud_inset: list[np.ndarray] = []
        live_pcs: list[float] = []
        soft_polys: list[np.ndarray] = []
        dead_polys: list[np.ndarray] = []
        shell_polys: list[list[np.ndarray]] = [[] for _ in dome_scales]

        # Build organic mother + bud polygons once (scaled smoothly for dome & inset wall)
        for (_, mx, my, a_px, b_px, ori, pc, is_dead, _, taper, wamp, wph, zoff) in geom["mothers"]:
            pts_f = _ellipse_pts_float(mx, my, a_px, b_px, ori, hi_res, taper, wamp, wph)
            outer = _to_fixed(pts_f)
            if is_dead:
                dead_polys.append(outer)
                continue
            live_outer.append(outer)
            live_inset.append(_scaled_fixed(pts_f, mx, my, 0.95))
            live_inner_rim.append(_scaled_fixed(pts_f, mx, my, 0.87))
            live_pcs.append(float(np.clip(pc, 0.40, 1.0)))
            if abs(zoff) > 0.24:
                soft_polys.append(outer)
            shell_polys[0].append(outer)
            for s_idx in range(1, len(dome_scales)):
                shell_polys[s_idx].append(_scaled_fixed(pts_f, mx, my, dome_scales[s_idx]))

        for (_, bx, by, ba_px, bb_px, bori, pc, is_dead, _, bsize, wamp, wph, zoff) in geom["buds"]:
            if bb_px < 0.45:
                continue
            pts_f = _ellipse_pts_float(bx, by, ba_px, bb_px, bori, hi_res, 0.08, wamp, wph)
            outer = _to_fixed(pts_f)
            if is_dead:
                dead_polys.append(outer)
                continue
            live_outer.append(outer)
            if bsize < 0.25:
                tiny_bud_inset.append(_scaled_fixed(pts_f, bx, by, 0.95))
            else:
                live_inset.append(_scaled_fixed(pts_f, bx, by, 0.94))
                live_inner_rim.append(_scaled_fixed(pts_f, bx, by, 0.86))
            live_pcs.append(float(np.clip(pc, 0.40, 1.0)))
            if abs(zoff) > 0.24:
                soft_polys.append(outer)
            shell_polys[0].append(outer)
            for s_idx in range(1, len(dome_scales)):
                shell_polys[s_idx].append(_scaled_fixed(pts_f, bx, by, dome_scales[s_idx]))

        # Subtle organic neck bridge connecting mother & bud so buds emerge smoothly
        for (nx, ny, bang, nhw_px, bsize, is_dead) in geom["necks"]:
            if is_dead or nhw_px < 0.65:
                continue
            ca, sa = float(np.cos(bang)), float(np.sin(bang))
            pa, pb = -sa * nhw_px * 0.72, ca * nhw_px * 0.72
            ax_len = max(0.7, min(nhw_px * 0.62, 0.34 * scale))
            n_quad = np.array([
                [nx - ca * ax_len - pa, ny - sa * ax_len - pb],
                [nx + ca * ax_len - pa, ny + sa * ax_len - pb],
                [nx + ca * ax_len + pa, ny + sa * ax_len + pb],
                [nx - ca * ax_len + pa, ny - sa * ax_len + pb],
            ], dtype=np.float32)
            n_fixed = _to_fixed(n_quad)
            cv2.fillPoly(mask_u8, [n_fixed], 255, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(dome_u8, [n_fixed], 140, lineType=cv2.LINE_AA, shift=_SHIFT)

        if live_outer:
            # Fill each cell individually (union semantics — zero XOR holes at contacts!)
            _fill_polys_union(mask_u8, live_outer, 255)
            _fill_polys_values(pc_u8, live_outer, live_pcs)
            for sc_polys, lv in zip(shell_polys, dome_levels):
                _fill_polys_union(dome_u8, sc_polys, int(round(lv * 255.0)))

            # Refined dark-gray refractile cell wall rim drawn slightly inset
            wall_thick = max(1, int(round(0.21 * scale)))
            if live_inset:
                cv2.polylines(
                    wall_u8,
                    live_inset,
                    True,
                    255,
                    thickness=wall_thick,
                    lineType=cv2.LINE_AA,
                    shift=_SHIFT,
                )
            if live_inner_rim and scale >= 3.0:
                cv2.polylines(
                    inner_rim_u8,
                    live_inner_rim,
                    True,
                    255,
                    thickness=max(1, int(round(0.16 * scale))),
                    lineType=cv2.LINE_AA,
                    shift=_SHIFT,
                )
            if tiny_bud_inset:
                cv2.polylines(
                    wall_u8,
                    tiny_bud_inset,
                    True,
                    215,
                    thickness=max(1, int(round(0.15 * scale))),
                    lineType=cv2.LINE_AA,
                    shift=_SHIFT,
                )

        # Delicate dark refractile pinch at active bud necks
        neck_thick = max(1, int(round(0.18 * scale)))
        for (nx, ny, bang, nhw_px, bsize, is_dead) in geom["necks"]:
            if is_dead or nhw_px < 0.7:
                continue
            px_v = -float(np.sin(bang)) * nhw_px * 0.84
            py_v = float(np.cos(bang)) * nhw_px * 0.84
            p1 = (int(round((nx - px_v) * _SHIFT_MULT)), int(round((ny - py_v) * _SHIFT_MULT)))
            p2 = (int(round((nx + px_v) * _SHIFT_MULT)), int(round((ny + py_v) * _SHIFT_MULT)))
            cv2.line(wall_u8, p1, p2, 200, thickness=neck_thick, lineType=cv2.LINE_AA, shift=_SHIFT)

        # Dead ghost cells (low phase contrast, faint rim)
        if dead_polys:
            _fill_polys_union(dead_u8, dead_polys, 255)
            dead_f = fast_blur(dead_u8.astype(np.float32) / 255.0, max(0.4, 0.25 * scale))
            img -= 10.0 * dead_f
            dead_rim = np.zeros((h, w), dtype=np.uint8)
            cv2.polylines(
                dead_rim, dead_polys, True, 255, max(1, int(round(0.18 * scale))),
                lineType=cv2.LINE_AA, shift=_SHIFT,
            )
            img -= 14.0 * fast_blur(dead_rim.astype(np.float32) / 255.0, max(0.35, 0.20 * scale))

        if not live_outer:
            return img

        mask_f = mask_u8.astype(np.float32) / 255.0
        pc_f = pc_u8.astype(np.float32) / 255.0
        T = fast_blur(dome_u8.astype(np.float32) / 255.0, max(0.5, 0.34 * scale)) * mask_f
        wall_f = fast_blur(wall_u8.astype(np.float32) / 255.0, max(0.38, 0.16 * scale)) * np.clip(
            fast_blur(mask_f, max(0.35, 0.14 * scale)) * 1.15, 0.0, 1.0
        )
        inner_rim_f = (
            fast_blur(inner_rim_u8.astype(np.float32) / 255.0, max(0.45, 0.22 * scale)) * mask_f
            if scale >= 3.0
            else 0.0
        )

        # 2. Delicate, narrow phase-contrast diffraction halo: blur(T_eff) - T_eff
        # Soft outer glow (~+30..40 ADU) that brightens naturally in narrow
        # cell-cell clefts without ever turning into cartoon thick white borders!
        T_eff = 0.68 * mask_f + 0.32 * T
        halo_sigma = max(0.72, 0.56 * scale)
        grad = fast_blur(T_eff, halo_sigma) - T_eff
        bright_halo = np.clip(grad, 0.0, None) * (1.0 - 0.86 * mask_f)
        grad_wide = np.clip(fast_blur(T_eff, max(1.4, 1.20 * scale)) - T_eff, 0.0, None) * (1.0 - 0.88 * mask_f)
        inner_shade = np.clip(-grad, 0.0, None) * mask_f

        # 3. Crisp, translucent pale-gray internal vacuoles with delicate tonoplast rim
        #    (matching 100x oil-immersion phase-contrast S. cerevisiae micrographs!)
        vac_f = np.zeros((h, w), dtype=np.float32)
        vac_rim_f = np.zeros((h, w), dtype=np.float32)
        if geom["vacuoles"]:
            vac_u8 = np.zeros((h, w), dtype=np.uint8)
            vac_core_u8 = np.zeros((h, w), dtype=np.uint8)
            vac_edge_u8 = np.zeros((h, w), dtype=np.uint8)
            v_outer_polys = []
            v_core_polys = []
            v_vals = []
            for (vx, vy, va_px, vb_px, vori, vstrength) in geom["vacuoles"]:
                vpts_f = _ellipse_pts_float(vx, vy, va_px, vb_px, vori, hi_res)
                v_outer_polys.append(_to_fixed(vpts_f))
                v_core_polys.append(_scaled_fixed(vpts_f, vx, vy, 0.78))
                v_vals.append(vstrength)
            _fill_polys_values(vac_u8, v_outer_polys, v_vals)
            _fill_polys_values(vac_core_u8, v_core_polys, v_vals)
            cv2.polylines(
                vac_edge_u8,
                v_outer_polys,
                True,
                255,
                thickness=max(1, int(round(0.15 * scale))),
                lineType=cv2.LINE_AA,
                shift=_SHIFT,
            )
            # Crisp diffraction-limited tonoplast transition (never over-blurred!)
            v_outer = fast_blur(vac_u8.astype(np.float32) / 255.0, max(0.45, 0.14 * scale))
            v_inner = fast_blur(vac_core_u8.astype(np.float32) / 255.0, max(0.55, 0.20 * scale))
            vac_f = (0.62 * v_outer + 0.38 * v_inner) * mask_f
            vac_rim_f = fast_blur(vac_edge_u8.astype(np.float32) / 255.0, max(0.42, 0.13 * scale)) * mask_f

        # 4. World-anchored fine pearly cytoplasmic granularity
        tex = self._cyto_texture(x0, y0, scale, h, w)
        cyto_region = mask_f * (1.0 - 0.85 * np.clip(vac_f, 0.0, 1.0))

        # Combine optical phase-contrast fields:
        #   - Agarose pad ~152 (medium neutral gray)
        #   - Crisp luminous outer phase-bright halo ~205-226
        #   - Dark refractile cell wall ~68-92 with delicate bright inner diffraction fringe
        #   - Granular pearly-gray cytoplasm ~106-126
        #   - Distinct translucent circular/ovoid vacuole ~144-160 with crisp tonoplast border
        img += (
            -42.0 * mask_f * (0.68 + 0.32 * pc_f)
            + 12.0 * (T ** 1.25) * mask_f
            - 10.5 * inner_shade
            - 58.0 * wall_f
            + 17.0 * inner_rim_f
            + 175.0 * bright_halo
            + 36.0 * grad_wide
            + 46.0 * vac_f
            - 14.5 * vac_rim_f
            + 10.2 * tex * cyto_region
        )

        # 5. Crisp dark cytoplasmic granules & bright refractile lipid droplets at >= 40x
        if geom["droplets"] and scale >= 3.0:
            bright_g_u8 = np.zeros((h, w), dtype=np.uint8)
            dark_g_u8 = np.zeros((h, w), dtype=np.uint8)
            for (lx, ly, is_bright, r_sc) in geom["droplets"]:
                pt = (int(round(lx * _SHIFT_MULT)), int(round(ly * _SHIFT_MULT)))
                dr_px = max(1, int(round(0.18 * r_sc * scale * _SHIFT_MULT)))
                if is_bright:
                    cv2.circle(bright_g_u8, pt, dr_px, 255, -1, lineType=cv2.LINE_AA, shift=_SHIFT)
                else:
                    cv2.circle(dark_g_u8, pt, dr_px, 255, -1, lineType=cv2.LINE_AA, shift=_SHIFT)
            sig_g = max(0.32, 0.11 * scale)
            bright_g = fast_blur(bright_g_u8.astype(np.float32) / 255.0, sig_g) * cyto_region
            dark_g = fast_blur(dark_g_u8.astype(np.float32) / 255.0, sig_g) * cyto_region
            # Subtle bright halo around dense dark granules + crisp lipid droplet gleam
            dark_halo = np.clip(fast_blur(dark_g, max(0.7, 0.28 * scale)) - dark_g, 0.0, None) * cyto_region
            img += 48.0 * bright_g - 42.0 * dark_g + 26.0 * dark_halo

        # 6. Subtle per-cell micro-Z focus variation (authentic 100x oil-immersion DoF)
        if soft_polys and scale >= 4.0:
            _fill_polys_union(soft_mask_u8, soft_polys, 255)
            soft_w = fast_blur(soft_mask_u8.astype(np.float32) / 255.0, max(1.0, 0.45 * scale))
            soft_img = fast_blur(img, max(0.85, 0.22 * scale))
            img = img * (1.0 - 0.65 * soft_w) + soft_img * (0.65 * soft_w)

        return np.clip(img, 0.0, 255.0)

    def render_transmitted_fields(
        self, sim, x0: float, y0: float, fov: float, h: int, w: int
    ):
        """Return viewport-space ``OpticalPathField`` for unified condenser optics."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        scale = w / float(fov)
        coarse = self._sample_tile_world(
            self._pad_tile, _PAD_TILE_UM, x0, y0, scale, h, w
        )
        fine = self._sample_tile_world(
            self._pad_fine_tile, _PAD_TILE_UM, x0, y0, scale, h, w
        )
        opd = (0.010 * coarse + 0.004 * fine).astype(np.float32)
        absorb = np.zeros((h, w), dtype=np.float32)
        scatter = np.zeros((h, w), dtype=np.float32)

        indices = self._visible_cells(sim, x0, y0, fov)
        if len(indices) == 0:
            return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=float(scale))

        geom = self._collect_geometry(sim, indices, x0, y0, scale)
        hi_res = geom["hi_res"]
        dome_scales = _DOME_SCALES_HI if hi_res else _DOME_SCALES_LO
        dome_levels = _DOME_LEVELS_HI if hi_res else _DOME_LEVELS_LO

        dome_u8 = np.zeros((h, w), dtype=np.uint8)
        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        dead_u8 = np.zeros((h, w), dtype=np.uint8)
        wall_u8 = np.zeros((h, w), dtype=np.uint8)
        neck_u8 = np.zeros((h, w), dtype=np.uint8)
        pc_u8 = np.zeros((h, w), dtype=np.uint8)

        live_outer: list[np.ndarray] = []
        live_inset: list[np.ndarray] = []
        tiny_bud_inset: list[np.ndarray] = []
        live_pcs: list[float] = []
        dead_polys: list[np.ndarray] = []
        shell_polys: list[list[np.ndarray]] = [[] for _ in dome_scales]

        for (_, mx, my, a_px, b_px, ori, pc, is_dead, _, taper, wamp, wph, _zoff) in geom["mothers"]:
            pts_f = _ellipse_pts_float(mx, my, a_px, b_px, ori, hi_res, taper, wamp, wph)
            outer = _to_fixed(pts_f)
            if is_dead:
                dead_polys.append(outer)
                continue
            live_outer.append(outer)
            live_inset.append(_scaled_fixed(pts_f, mx, my, 0.94))
            live_pcs.append(float(np.clip(pc, 0.40, 1.0)))
            shell_polys[0].append(outer)
            for s_idx in range(1, len(dome_scales)):
                shell_polys[s_idx].append(_scaled_fixed(pts_f, mx, my, dome_scales[s_idx]))

        for (_, bx, by, ba_px, bb_px, bori, pc, is_dead, _, bsize, wamp, wph, _zoff) in geom["buds"]:
            if bb_px < 0.45:
                continue
            pts_f = _ellipse_pts_float(bx, by, ba_px, bb_px, bori, hi_res, 0.08, wamp, wph)
            outer = _to_fixed(pts_f)
            if is_dead:
                dead_polys.append(outer)
                continue
            live_outer.append(outer)
            if bsize < 0.25:
                tiny_bud_inset.append(_scaled_fixed(pts_f, bx, by, 0.95))
            else:
                live_inset.append(_scaled_fixed(pts_f, bx, by, 0.94))
            live_pcs.append(float(np.clip(pc, 0.40, 1.0)))
            shell_polys[0].append(outer)
            for s_idx in range(1, len(dome_scales)):
                shell_polys[s_idx].append(_scaled_fixed(pts_f, bx, by, dome_scales[s_idx]))

        # Bud-neck bridge & dense chitin constriction
        neck_thick = max(1, int(round(0.20 * scale)))
        for (nx, ny, bang, nhw_px, _bsize, is_dead) in geom["necks"]:
            if is_dead or nhw_px < 0.65:
                continue
            ca, sa = float(np.cos(bang)), float(np.sin(bang))
            pa, pb = -sa * nhw_px * 0.72, ca * nhw_px * 0.72
            ax_len = max(0.7, min(nhw_px * 0.62, 0.34 * scale))
            n_quad = np.array([
                [nx - ca * ax_len - pa, ny - sa * ax_len - pb],
                [nx + ca * ax_len - pa, ny + sa * ax_len - pb],
                [nx + ca * ax_len + pa, ny + sa * ax_len + pb],
                [nx - ca * ax_len + pa, ny - sa * ax_len + pb],
            ], dtype=np.float32)
            n_fixed = _to_fixed(n_quad)
            cv2.fillPoly(mask_u8, [n_fixed], 255, lineType=cv2.LINE_AA, shift=_SHIFT)
            cv2.fillPoly(dome_u8, [n_fixed], 150, lineType=cv2.LINE_AA, shift=_SHIFT)
            px_v = -sa * nhw_px * 0.88
            py_v = ca * nhw_px * 0.88
            p1 = (int(round((nx - px_v) * _SHIFT_MULT)), int(round((ny - py_v) * _SHIFT_MULT)))
            p2 = (int(round((nx + px_v) * _SHIFT_MULT)), int(round((ny + py_v) * _SHIFT_MULT)))
            cv2.line(neck_u8, p1, p2, 255, thickness=neck_thick, lineType=cv2.LINE_AA, shift=_SHIFT)

        if dead_polys:
            _fill_polys_union(dead_u8, dead_polys, 255)
            dead_f = fast_blur(dead_u8.astype(np.float32) / 255.0, max(0.4, 0.25 * scale))
            dead_rim = np.zeros((h, w), dtype=np.uint8)
            cv2.polylines(
                dead_rim, dead_polys, True, 255, max(1, int(round(0.18 * scale))),
                lineType=cv2.LINE_AA, shift=_SHIFT,
            )
            dead_rim_f = fast_blur(dead_rim.astype(np.float32) / 255.0, max(0.35, 0.20 * scale))
            opd += 0.16 * dead_f + 0.12 * dead_rim_f
            absorb += 0.02 * dead_f + 0.03 * dead_rim_f
            scatter += 0.22 * dead_rim_f

        if not live_outer:
            return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=float(scale))

        _fill_polys_union(mask_u8, live_outer, 255)
        _fill_polys_values(pc_u8, live_outer, live_pcs)
        for sc_polys, lv in zip(shell_polys, dome_levels):
            _fill_polys_union(dome_u8, sc_polys, int(round(lv * 255.0)))

        wall_thick = max(1, int(round(0.22 * scale)))
        if live_inset:
            cv2.polylines(
                wall_u8, live_inset, True, 255, thickness=wall_thick,
                lineType=cv2.LINE_AA, shift=_SHIFT,
            )
        if tiny_bud_inset:
            cv2.polylines(
                wall_u8, tiny_bud_inset, True, 215, thickness=max(1, int(round(0.16 * scale))),
                lineType=cv2.LINE_AA, shift=_SHIFT,
            )

        mask_f = mask_u8.astype(np.float32) / 255.0
        pc_f = pc_u8.astype(np.float32) / 255.0
        T = fast_blur(dome_u8.astype(np.float32) / 255.0, max(0.48, 0.30 * scale)) * mask_f
        wall_f = fast_blur(wall_u8.astype(np.float32) / 255.0, max(0.36, 0.15 * scale)) * np.clip(
            fast_blur(mask_f, max(0.35, 0.14 * scale)) * 1.15, 0.0, 1.0
        )
        neck_f = fast_blur(neck_u8.astype(np.float32) / 255.0, max(0.35, 0.15 * scale))

        # Lower-OPD internal vacuole pockets + faint tonoplast rim
        vac_f = np.zeros((h, w), dtype=np.float32)
        vac_rim_f = np.zeros((h, w), dtype=np.float32)
        if geom["vacuoles"]:
            vac_u8 = np.zeros((h, w), dtype=np.uint8)
            vac_core_u8 = np.zeros((h, w), dtype=np.uint8)
            vac_edge_u8 = np.zeros((h, w), dtype=np.uint8)
            v_outer_polys = []
            v_core_polys = []
            v_vals = []
            for (vx, vy, va_px, vb_px, vori, vstrength) in geom["vacuoles"]:
                vpts_f = _ellipse_pts_float(vx, vy, va_px, vb_px, vori, hi_res)
                v_outer_polys.append(_to_fixed(vpts_f))
                v_core_polys.append(_scaled_fixed(vpts_f, vx, vy, 0.68))
                v_vals.append(vstrength)
            _fill_polys_values(vac_u8, v_outer_polys, v_vals)
            _fill_polys_values(vac_core_u8, v_core_polys, v_vals)
            cv2.polylines(
                vac_edge_u8, v_outer_polys, True, 255,
                thickness=max(1, int(round(0.14 * scale))),
                lineType=cv2.LINE_AA, shift=_SHIFT,
            )
            v_outer = fast_blur(vac_u8.astype(np.float32) / 255.0, max(0.50, 0.30 * scale))
            v_inner = fast_blur(vac_core_u8.astype(np.float32) / 255.0, max(0.60, 0.38 * scale))
            vac_f = (0.58 * v_outer + 0.42 * v_inner) * mask_f
            vac_rim_f = fast_blur(vac_edge_u8.astype(np.float32) / 255.0, max(0.45, 0.25 * scale)) * mask_f

        tex = self._cyto_texture(x0, y0, scale, h, w)
        cyto_region = mask_f * (1.0 - 0.80 * np.clip(vac_f, 0.0, 1.0))

        # Ellipsoidal yeast OPD dome + elevated thick chitin cell wall (~0.90–1.10) + dense bud neck
        opd += (
            0.52 * mask_f * (0.72 + 0.28 * pc_f)
            + 0.32 * T
            + 0.30 * wall_f
            + 0.24 * neck_f
            - 0.30 * vac_f
            + 0.06 * vac_rim_f
            + 0.055 * tex * cyto_region
        )
        absorb += 0.045 * mask_f + 0.075 * wall_f + 0.06 * neck_f
        scatter += 0.68 * wall_f + 0.55 * neck_f + 0.14 * cyto_region + 0.22 * vac_rim_f

        # Subtle refractive cytoplasmic granules / lipid droplets
        if geom["droplets"] and scale >= 3.0:
            gran_u8 = np.zeros((h, w), dtype=np.uint8)
            for (lx, ly, is_bright, r_sc) in geom["droplets"]:
                pt = (int(round(lx * _SHIFT_MULT)), int(round(ly * _SHIFT_MULT)))
                dr_g = max(1, int(round(0.17 * r_sc * scale * _SHIFT_MULT)))
                cv2.circle(
                    gran_u8, pt, dr_g, 255 if is_bright else 185, -1,
                    lineType=cv2.LINE_AA, shift=_SHIFT,
                )
            gran_f = fast_blur(gran_u8.astype(np.float32) / 255.0, max(0.32, 0.11 * scale)) * cyto_region
            opd += 0.22 * gran_f
            scatter += 0.64 * gran_f

        return OpticalPathField(
            opd=opd,
            absorb=absorb,
            scatter=scatter,
            scale=float(scale),
        )

    # ── Channel 1: Calcofluor-White (Cell Wall + Septum Rings + Bud Scars) ──

    def render_calcofluor(
        self, sim, x0: float, y0: float, fov: float, h: int, w: int
    ) -> np.ndarray:
        """Render Calcofluor-White chitin fluorescence viewport (float32)."""
        scale = w / float(fov)
        sig = np.zeros((h, w), dtype=np.float32)

        indices = self._visible_cells(sim, x0, y0, fov)
        if len(indices) == 0:
            return sig

        geom = self._collect_geometry(sim, indices, x0, y0, scale)
        hi_res = geom["hi_res"]

        wall_u8 = np.zeros((h, w), dtype=np.uint8)
        bud_wall_u8 = np.zeros((h, w), dtype=np.uint8)
        shell_u8 = np.zeros((h, w), dtype=np.uint8)
        dead_fill_u8 = np.zeros((h, w), dtype=np.uint8)
        septum_u8 = np.zeros((h, w), dtype=np.uint8)
        scar_ring_u8 = np.zeros((h, w), dtype=np.uint8)

        # Crisp, slender diffraction-limited chitin walls (nascent buds thinner)
        wall_thick = max(1, int(round(0.18 * scale)))
        bud_wall_thick = max(1, int(round(0.13 * scale)))

        mother_polys = []
        mother_vals = []
        dead_polys = []
        for (i, mx, my, a_px, b_px, ori, _, is_dead, _, taper, wamp, wph, _zoff) in geom["mothers"]:
            poly = _to_fixed(_ellipse_pts_float(mx, my, a_px, b_px, ori, hi_res, taper, wamp, wph))
            if is_dead:
                dead_polys.append(poly)
            else:
                mother_polys.append(poly)
                jit = 0.80 + 0.34 * ((np.sin((i + 1) * 91.7) * 43758.5) % 1.0)
                mother_vals.append(jit)

        if mother_polys:
            _fill_polys_union(shell_u8, mother_polys, 255)
            q = np.clip(np.rint(np.asarray(mother_vals) * 16), 1, 20).astype(np.int32)
            for k in np.unique(q):
                group = [mother_polys[j] for j in np.flatnonzero(q == k)]
                val = int(np.clip(round(k * 235.0 / 20.0), 65, 240))
                cv2.polylines(
                    wall_u8, group, True, val, thickness=wall_thick,
                    lineType=cv2.LINE_AA, shift=_SHIFT,
                )

        if dead_polys:
            _fill_polys_union(dead_fill_u8, dead_polys, 130)
            cv2.polylines(
                wall_u8, dead_polys, True, 210, thickness=wall_thick,
                lineType=cv2.LINE_AA, shift=_SHIFT,
            )

        # Attached bud walls (thinner, softer nascent chitin wall — matches real CFW!)
        live_buds = []
        dead_buds = []
        for (_, bx, by, ba_px, bb_px, bori, _, is_dead, _, bsize, wamp, wph, _zoff) in geom["buds"]:
            if bb_px < 0.45:
                continue
            poly = _to_fixed(_ellipse_pts_float(bx, by, ba_px, bb_px, bori, hi_res, 0.08, wamp, wph))
            if is_dead:
                dead_buds.append(poly)
            else:
                live_buds.append((poly, bsize))
        if live_buds:
            bud_polys_only = [p for p, _ in live_buds]
            _fill_polys_union(shell_u8, bud_polys_only, 160)
            for poly, bsize in live_buds:
                val = int(np.clip(round(135.0 + 58.0 * min(1.0, bsize / 0.78)), 110, 198))
                cv2.polylines(
                    bud_wall_u8, [poly], True, val, thickness=bud_wall_thick,
                    lineType=cv2.LINE_AA, shift=_SHIFT,
                )
        if dead_buds:
            _fill_polys_union(dead_fill_u8, dead_buds, 105)
            cv2.polylines(
                bud_wall_u8, dead_buds, True, 190, thickness=bud_wall_thick,
                lineType=cv2.LINE_AA, shift=_SHIFT,
            )

        # Refined luminous bud-neck chitin/septin collars (slender double-lipped
        # ring across the constricted waist — never a chunky flat brick!)
        for (nx, ny, bang, nhw_px, bsize, is_dead) in geom["necks"]:
            s_frac = min(1.0, 0.50 + 0.65 * (bsize / 0.55))
            sept_thick = max(1, int(round(0.17 * scale * (0.78 + 0.25 * s_frac))))
            ca, sa = float(np.cos(bang)), float(np.sin(bang))
            px_v = -sa * max(0.65, nhw_px * 0.90)
            py_v = ca * max(0.65, nhw_px * 0.90)

            if bsize >= 0.30 and scale >= 3.5:
                # Double-lipped mother/daughter septin-chitin collar
                lip = 0.105 * scale
                for side in (-1.0, 1.0):
                    cx_l = nx + ca * lip * side
                    cy_l = ny + sa * lip * side
                    p1 = (int(round((cx_l - px_v) * _SHIFT_MULT)), int(round((cy_l - py_v) * _SHIFT_MULT)))
                    p2 = (int(round((cx_l + px_v) * _SHIFT_MULT)), int(round((cy_l + py_v) * _SHIFT_MULT)))
                    cv2.line(septum_u8, p1, p2, 245, thickness=sept_thick, lineType=cv2.LINE_AA, shift=_SHIFT)
            else:
                p1 = (int(round((nx - px_v) * _SHIFT_MULT)), int(round((ny - py_v) * _SHIFT_MULT)))
                p2 = (int(round((nx + px_v) * _SHIFT_MULT)), int(round((ny + py_v) * _SHIFT_MULT)))
                cv2.line(septum_u8, p1, p2, 245, thickness=sept_thick, lineType=cv2.LINE_AA, shift=_SHIFT)

        # Crisp hollow annular / crescent bud scars on older mother walls
        scar_thick = max(1, int(round(0.14 * scale)))
        for (sx, sy, sa_px, sb_px, sori) in geom["scars"]:
            if sa_px < 1.35:
                cv2.circle(
                    scar_ring_u8,
                    (int(round(sx * _SHIFT_MULT)), int(round(sy * _SHIFT_MULT))),
                    max(1, int(round(max(0.85, sa_px * 0.85) * _SHIFT_MULT))),
                    220,
                    thickness=max(1, scar_thick),
                    lineType=cv2.LINE_AA,
                    shift=_SHIFT,
                )
            else:
                spoly = _to_fixed(_ellipse_pts_float(sx, sy, sa_px, sb_px, sori, hi_res=False))
                cv2.polylines(
                    scar_ring_u8, [spoly], True, 240, thickness=scar_thick,
                    lineType=cv2.LINE_AA, shift=_SHIFT,
                )

        # Compose with crisp 100x oil-immersion diffraction PSF + natural chitin non-uniformity:
        psf_wall = max(0.42, 0.16 * scale)
        psf_feat = max(0.38, 0.14 * scale)

        shell_f = fast_blur(shell_u8.astype(np.float32) / 255.0, max(0.6, 0.30 * scale)) * 10.5
        wall_f = fast_blur(wall_u8.astype(np.float32), psf_wall) * 1.12
        bud_f = fast_blur(bud_wall_u8.astype(np.float32), psf_wall) * 0.90
        dead_f = fast_blur(dead_fill_u8.astype(np.float32), max(0.6, 0.28 * scale)) * 0.58
        scar_f = fast_blur(scar_ring_u8.astype(np.float32), psf_feat) * 1.25
        sept_core = fast_blur(septum_u8.astype(np.float32), max(0.42, 0.16 * scale)) * 1.85
        sept_halo = fast_blur(septum_u8.astype(np.float32), max(1.0, 0.52 * scale)) * 0.72

        walls_combined = np.maximum(wall_f, bud_f)
        # Subtle organic spatial chitin heterogeneity along walls (non-uniform intensity)
        if scale >= 2.0:
            wmod = self._sample_tile_world(
                self._wall_mod_tile, _CYTO_TILE_UM, x0, y0, scale, h, w
            )
            walls_combined *= np.clip(1.0 + 0.16 * wmod, 0.70, 1.30)

        sig = shell_f + walls_combined + dead_f + 0.88 * scar_f + sept_core + sept_halo

        if scale >= 2.5:
            tex = self._cyto_texture(x0, y0, scale, h, w)
            sig *= 1.0 + 0.04 * tex

        # Restrained widefield epifluorescence glow (keeps dark background crisp)
        glow_near = fast_blur(sig, max(1.1, 0.62 * scale))
        glow_far = fast_blur(sig, max(2.6, 1.75 * scale))
        sig = sig + 0.15 * glow_near + 0.045 * glow_far

        return np.clip(sig, 0.0, 255.0)

    # ── Channel 2: Cytoplasmic GFP with Vacuolar Exclusion ───────────────

    def render_gfp(
        self, sim, x0: float, y0: float, fov: float, h: int, w: int
    ) -> np.ndarray:
        """Render cytoplasmic GFP fluorescence viewport (float32)."""
        scale = w / float(fov)
        sig = np.zeros((h, w), dtype=np.float32)
        if not sim.gfp_expression:
            return sig

        indices = self._visible_cells(sim, x0, y0, fov)
        if len(indices) == 0:
            return sig

        geom = self._collect_geometry(sim, indices, x0, y0, scale)
        hi_res = geom["hi_res"]
        dome_scales = _DOME_SCALES_HI if hi_res else _DOME_SCALES_LO
        dome_levels = _DOME_LEVELS_HI if hi_res else _DOME_LEVELS_LO

        expr_u8 = np.zeros((h, w), dtype=np.uint8)
        dome_u8 = np.zeros((h, w), dtype=np.uint8)

        all_outer: list[np.ndarray] = []
        all_exprs: list[float] = []
        shell_polys: list[list[np.ndarray]] = [[] for _ in dome_scales]

        # Confine cytosolic GFP cleanly INSIDE the plasma membrane / chitin cell wall (0.95x)
        for (_, mx, my, a_px, b_px, ori, _, _, gfp, taper, wamp, wph, _zoff) in geom["mothers"]:
            if gfp <= 0.5:
                continue
            pts_f = _ellipse_pts_float(mx, my, a_px * 0.95, b_px * 0.95, ori, hi_res, taper, wamp, wph)
            outer = _to_fixed(pts_f)
            all_outer.append(outer)
            all_exprs.append(float(np.clip(gfp / 255.0, 0.0, 1.0)))
            shell_polys[0].append(outer)
            for s_idx in range(1, len(dome_scales)):
                shell_polys[s_idx].append(_scaled_fixed(pts_f, mx, my, dome_scales[s_idx]))

        for (_, bx, by, ba_px, bb_px, bori, _, _, gfp, bsize, wamp, wph, _zoff) in geom["buds"]:
            if gfp <= 0.5 or bb_px < 0.45:
                continue
            pts_f = _ellipse_pts_float(bx, by, ba_px * 0.95, bb_px * 0.95, bori, hi_res, 0.08, wamp, wph)
            outer = _to_fixed(pts_f)
            all_outer.append(outer)
            bud_gfp = gfp * (0.76 + 0.20 * min(1.0, bsize / 0.78))
            all_exprs.append(float(np.clip(bud_gfp / 255.0, 0.0, 1.0)))
            shell_polys[0].append(outer)
            for s_idx in range(1, len(dome_scales)):
                shell_polys[s_idx].append(_scaled_fixed(pts_f, bx, by, dome_scales[s_idx]))

        if not all_outer:
            return sig

        # Paint individually (union semantics — zero XOR holes at contacts!)
        _fill_polys_values(expr_u8, all_outer, all_exprs)
        for sc_polys, lv in zip(shell_polys, dome_levels):
            _fill_polys_union(dome_u8, sc_polys, int(round(lv * 255.0)))

        expr_f = expr_u8.astype(np.float32)
        dome_f = fast_blur(dome_u8.astype(np.float32) / 255.0, max(0.45, 0.30 * scale))
        cyto_profile = np.where(expr_f > 0.5, 0.40 + 0.62 * (dome_f ** 0.68), 0.0)
        sig = expr_f * cyto_profile

        # Crisp dark VACUOLAR EXCLUSION VOIDS (classic cytosolic GFP microscopy signature!)
        if geom["vacuoles"]:
            vac_u8 = np.zeros((h, w), dtype=np.uint8)
            v_polys = []
            v_vals = []
            for (vx, vy, va_px, vb_px, vori, vstrength) in geom["vacuoles"]:
                v_polys.append(_to_fixed(_ellipse_pts_float(vx, vy, va_px, vb_px, vori, hi_res)))
                v_vals.append(vstrength)
            _fill_polys_values(vac_u8, v_polys, v_vals)
            # Clean optical transition from out-of-focus cytosol above/below the vacuole
            vac_excl = fast_blur(vac_u8.astype(np.float32) / 255.0, max(0.50, 0.24 * scale))
            sig *= 1.0 - 0.72 * np.clip(vac_excl, 0.0, 1.0)

        # Subtle cytoplasmic organelle speckle (world-anchored)
        if scale >= 1.8:
            tex = self._cyto_texture(x0, y0, scale, h, w)
            sig *= 1.0 + 0.14 * tex

        # Soft highlight roll-off above 205 ADU so bright mothers stay rich emerald
        over = sig > 205.0
        if np.any(over):
            sig[over] = 205.0 + 42.0 * np.tanh((sig[over] - 205.0) / 55.0)

        # Crisp 100x oil-immersion PSF + very restrained out-of-focus glow
        sig = fast_blur(sig, max(0.42, 0.16 * scale))
        glow_near = fast_blur(sig, max(1.1, 0.62 * scale))
        glow_far = fast_blur(sig, max(2.8, 1.85 * scale))
        sig = sig + 0.085 * glow_near + 0.03 * glow_far

        return np.clip(sig, 0.0, 255.0)
