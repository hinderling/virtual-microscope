"""Fast viewport-space optical renderer for the bacteria backend.

Renders E. coli rod-shaped bacilli directly into camera viewport coordinates
(H x W float32) at any objective magnification (10x, 20x, 40x, 100x), using:
  - Exact anti-aliased curved & septum-pinched capsules (see ``raster.py``)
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

from virtual_microscope.backends.bacteria import raster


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

        # Intracellular texture (~0.30 µm correlation length). Two independent tiles are
        # mixed with a slowly turning phase per cell: granules churn, nothing slides.
        n_c = 512
        k = np.fft.fftfreq(n_c)
        g_cyto = np.exp(-2.0 * (np.pi * 0.30 * _TEX_PX_PER_UM) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
        tiles = []
        for _ in range(2):
            cyto = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n_c, n_c))) * g_cyto))
            tiles.append(((cyto - cyto.mean()) / (cyto.std() + 1e-6)).astype(np.float32))
        self._cyto_tiles = tuple(tiles)

        self._pad_cache: dict[float, np.ndarray] = {}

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
        margin = 2.0 + 0.5 * sim._cell_lengths(slice(None))
        mask = (
            (sim.x >= ox - margin)
            & (sim.x <= ox + fov_w + margin)
            & (sim.y >= oy - margin)
            & (sim.y <= oy + fov_h + margin)
        )
        return np.flatnonzero(mask)

    def _rasterize(self, sim, vis, ox, oy, scale, shape, body, rim, texture, nuclei=False):
        """Paint the visible cells with per-cell brightness ``body`` and outline ``rim``."""
        phase = sim._cell_phases(vis)
        length = sim._cell_lengths(vis)
        cold = sim._cold_elongation[vis]
        # Constriction of the last 40 % of the cycle, ending as two complete poles
        t = np.clip((phase - 0.60) / 0.40, 0.0, 1.0)
        pinch = t * t * (3.0 - 2.0 * t)
        geom = np.empty((len(vis), 8))
        geom[:, raster.CX] = (sim.x[vis] - ox) * scale
        geom[:, raster.CY] = (sim.y[vis] - oy) * scale
        geom[:, raster.ANGLE] = sim.theta[vis]
        geom[:, raster.HALF_LEN] = 0.5 * length * scale
        geom[:, raster.HALF_WID] = np.maximum(0.55, 0.5 * sim._cell_widths(vis) * scale)
        geom[:, raster.BEND] = sim._cell_bends(vis, length)
        geom[:, raster.PINCH] = pinch
        # The cross wall is visible until the daughters' own poles have replaced it
        geom[:, raster.SEPTUM] = np.clip((phase - 0.78) / 0.12, 0.0, 1.0) * (1.0 - pinch) * 2.0
        val = np.empty((len(vis), 9))
        val[:, raster.V_BODY] = body
        val[:, raster.V_RIM] = rim
        val[:, raster.V_TEX_SHIFT] = sim._texture_shift[vis]
        val[:, raster.V_TEX_PHASE] = sim._texture_phase[vis] + 0.35 * sim._time
        # Concentration of DNA, constant over the cycle: replication keeps up with growth
        val[:, raster.V_DNA] = 0.97 * sim._dapi_cell_factor[vis] * (1.0 - sim._ghost[vis])
        # One nucleoid splits into two that settle at the future cell centres
        val[:, raster.V_NUC_SEP] = 0.16 + 0.34 * phase
        val[:, raster.V_NUC_LEN] = 0.28 - 0.06 * phase
        # Lobes lie slightly askew in mid-cycle and line up again before division
        val[:, raster.V_NUC_SKEW] = sim._dapi_lobe_jitter[vis] * np.sin(np.pi * phase)
        val[:, raster.V_COLD] = cold
        return raster.rasterize(
            geom, val, scale, shape,
            rim_px=max(1.0, 0.16 * scale), septum_px=max(1.0, 0.24 * scale),
            tiles=self._cyto_tiles if texture else None, tile_per_um=_TEX_PX_PER_UM,
            nuclei=nuclei,
        )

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

        # 4. Optical thickness of all rods, brighter septa, and pale remnants of lysed cells
        ghost = sim._ghost[vis]
        dens = sim._phase_density[vis] * (1.0 - ghost) + 0.16 * ghost
        # Detached cells ride above the focal plane and lose contrast
        dens = dens * (1.0 - 0.45 * sim._lift[vis])
        cells = self._rasterize(sim, vis, ox, oy, scale, (h, w), body=dens,
                                rim=(1.0 - 0.85 * ghost) * (1.0 - 0.6 * sim._lift[vis]),
                                texture=scale >= 2.0)
        T = fast_blur(cells["body"], max(0.32, 0.13 * scale))
        sep_f = None
        if scale >= 2.0:
            sep_f = fast_blur(cells["septum"], max(0.32, 0.13 * scale))
            T = np.clip(T - 0.56 * sep_f * T, 0.0, 1.35)

        # Shade-off (dark outer envelope, subtly lighter mottled interior)
        S = fast_blur(cells["core"], max(0.45, 0.22 * scale))
        if scale >= 2.0:
            interior_mod = self.PHASE_SHADEOFF * S + self.PHASE_CYTO_TEX * cells["tex"] * np.minimum(T, 1.0)
        else:
            interior_mod = self.PHASE_SHADEOFF * S

        # 5. Zernike phase-contrast optical-path gradient halo: blur(T) - T
        # Plus crisp bright boundary cleft between closely packed palisade neighbors
        halo_tight = np.clip(fast_blur(T, 0.44 * scale) - T, 0.0, None)
        halo_wide = np.clip(fast_blur(T, 1.12 * scale) - T, 0.0, None)
        rim_f = fast_blur(cells["rim"], max(0.32, 0.13 * scale))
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

        # 3. Rod-shaped cells: optical path dome, division septa and cell-wall scatter
        ghost = sim._ghost[vis]
        cells = self._rasterize(sim, vis, ox, oy, scale, (h, w), body=1.0 - 0.82 * ghost,
                                rim=1.0 - 0.85 * ghost, texture=scale >= 2.0)
        T = fast_blur(cells["body"], max(0.32, 0.13 * scale))
        wall_f = fast_blur(cells["rim"], max(0.32, 0.14 * scale))
        sep_f = None
        if scale >= 2.0:
            sep_f = fast_blur(cells["septum"], max(0.35, 0.14 * scale))
            T = np.clip(T - 0.45 * sep_f * T, 0.0, 1.0)

        # Rod capsule OPD dome (~0.62–0.76) with subtle internal nucleoid/cytoplasmic modulation
        cell_opd = 0.68 * T + 0.08 * wall_f
        if scale >= 2.0:
            cell_opd = cell_opd + 0.055 * cells["tex"] * T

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

        cell_f = sim._gfp_cell_factor[vis]
        if sim._gfp_induced or sim._gfp_basal_expression > 0:
            level = sim.gfp_expression[vis] * cell_f
        else:
            level = 0.88 * cell_f
        # A lysed cell loses its cytoplasmic protein
        level = level * (1.0 - 0.86 * sim._ghost[vis])
        cells = self._rasterize(sim, vis, ox, oy, scale, (h, w), body=level, rim=0.0,
                                texture=scale >= 2.0)
        sig = self.GFP_PEAK * cells["body"]
        if scale >= 2.0:
            sig *= 1.0 - 0.55 * fast_blur(cells["septum"], max(0.35, 0.14 * scale))
            sig *= 1.0 + 0.16 * cells["tex"]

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

        ghost = sim._ghost[vis]
        cells = self._rasterize(sim, vis, ox, oy, scale, (h, w), body=1.0 - 0.45 * ghost,
                                rim=0.0, texture=scale >= 2.5, nuclei=True)
        # Dim cytoplasm shows the outline and the dark poles
        cyto_f = fast_blur(np.minimum(cells["body"] / 0.52, 1.0), max(0.35, 0.15 * scale))
        nuc = self.DAPI_PEAK * cells["nuc"]
        if scale >= 2.5:
            nuc *= 1.0 + 0.12 * cells["tex"]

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
