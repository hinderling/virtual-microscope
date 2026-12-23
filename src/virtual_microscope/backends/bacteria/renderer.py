"""Turns the state of the sample into camera pictures.

One description of every cell (axis, radius, septum, nucleoid, granules, height above the
glass) is projected into thin sheets (``raster.py``) that are imaged by the wave optics of
``optics.py``. Phase contrast, GFP and DAPI therefore always show the same cells, and the
focus knob moves the focal plane through the sample.

Dirt comes in three kinds, as on a real microscope: specks stuck to the glass move with
the stage, particles in the medium drift at their own height, and dust on the optics stays
put in the picture whatever the stage does.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.backends.bacteria import raster
from virtual_microscope.backends.bacteria.optics import Lens, sheet_heights

_TILE_PER_UM = 4.0          # resolution of the cytoplasm texture
_MARGIN = 32                # px rendered beyond the picture: halos reach in from outside
FOCUS_HEIGHT = 0.5          # µm above the glass, middle of an attached cell


def fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a 2D float32 array at a cost that hardly depends on ``sigma``."""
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


def _filtered_noise(n: int, rng, transfer) -> np.ndarray:
    """Periodic noise tile with unit variance; ``transfer(k)`` for k in cycles per pixel."""
    f = np.fft.fftfreq(n)
    k = np.hypot(f[:, None], f[None, :])
    t = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * transfer(k)))
    t -= t.mean()
    return (t / (t.std() + 1e-9)).astype(np.float32)


class BacteriaRenderer:
    """Camera pictures (float32, about 0..255, without noise) of a ``BacteriaSim``."""

    PHASE_BG = 128.0        # grey level of empty medium
    GFP_BG = 5.0
    GFP_GAIN = 215.0        # per µm of cytoplasm at expression level 1
    DAPI_BG = 3.5
    DAPI_GAIN = 250.0
    _DAPI_CYTOPLASM = 0.055  # unbound dye and RNA: faint cell outline

    def __init__(self, seed: int = 42, world_size: int = 512):
        self._seed = int(seed)
        self._world_size = float(world_size)
        rng = np.random.default_rng(self._seed + 9101)
        # Granular cytoplasm, ~0.25 µm. Two tiles are mixed with a slowly turning phase per
        # cell: granules churn, nothing slides.
        def grain(k):
            return np.exp(-2.0 * (np.pi * 0.17 * _TILE_PER_UM * k) ** 2)
        self._cyto = tuple(_filtered_noise(512, rng, grain) for _ in range(2))
        self._lenses: dict[tuple, Lens] = {}
        self._glass: dict[float, np.ndarray] = {}
        self._dust_cache: dict[tuple, tuple] = {}
        self._make_specks(np.random.default_rng(self._seed + 31337))

    # ── dirt ──

    def _make_specks(self, rng) -> None:
        """Small deposits on the glass: single grains and a few irregular clumps."""
        area = (self._world_size + 40.0) ** 2
        n = int(area / 210.0)
        x = rng.uniform(-20, self._world_size + 20, n)
        y = rng.uniform(-20, self._world_size + 20, n)
        r = np.clip(rng.lognormal(np.log(0.17), 0.35, n), 0.08, 0.5)
        a = 1.5 * r * rng.uniform(0.15, 1.1, n) * np.where(rng.random(n) < 0.85, 1.0, -0.8)
        parts = [np.stack([x, y, r, a], 1)]
        for _ in range(int(area / 3000.0)):
            m = int(rng.integers(3, 12))
            walk = np.cumsum(rng.normal(0.0, 0.27, (m, 2)), axis=0)
            q = np.empty((m, 4))
            q[:, :2] = walk + rng.uniform(-20, self._world_size + 20, 2)
            q[:, 2] = np.clip(rng.lognormal(np.log(0.24), 0.4, m), 0.1, 0.7)
            q[:, 3] = q[:, 2] * rng.uniform(0.5, 1.6, m)
            parts.append(q)
        s = np.concatenate(parts)
        self._speck = s
        self._speck_z = np.clip(0.5 * s[:, 2], 0.05, 0.4)
        self._speck_squash = rng.uniform(0.45, 1.0, len(s))
        self._speck_angle = rng.uniform(0.0, np.pi, len(s))
        self._speck_glow = np.where(rng.random(len(s)) < 0.10, rng.uniform(0.05, 0.35, len(s)), 0.0)

    def _glass_texture(self, ox, oy, scale, shape) -> np.ndarray:
        """Faint unevenness of glass and medium, fixed to the sample (µm of cytoplasm)."""
        key = round(scale, 4)
        if key not in self._glass:
            rng = np.random.default_rng(self._seed + 77 + int(100 * key))

            def spectrum(k):
                um = k * scale                  # cycles per µm
                broad = 1.0 / (1.0 + (um / 0.05) ** 2) * 0.35
                fine = np.exp(-((um / 1.5) ** 2)) * (um > 0) * 0.35 * min(1.0, scale / 8.0)
                return (broad + fine) * np.exp(-((um / 3.0) ** 4))
            self._glass[key] = 0.020 * _filtered_noise(1024, rng, spectrum)
        tile = self._glass[key]
        n = tile.shape[0]
        h, w = shape
        sx, sy = (ox * scale) % n, (oy * scale) % n
        ix, iy = int(sx), int(sy)
        # bilinear sample at a fixed sub-pixel offset, as a small convolution
        fx, fy = sx - ix, sy - iy
        t = np.take(np.take(tile, np.arange(iy, iy + h + 1), axis=0, mode="wrap"),
                    np.arange(ix, ix + w + 1), axis=1, mode="wrap")
        k = np.outer([1.0 - fy, fy], [1.0 - fx, fx]).astype(np.float32)
        return cv2.filter2D(t, -1, k, anchor=(0, 0))[:h, :w]

    def _dust(self, shape) -> tuple[np.ndarray, np.ndarray]:
        """Transmission of dusty optics and unevenness of the lamp, fixed in the picture."""
        key = tuple(shape)
        if key not in self._dust_cache:
            h, w = shape
            rng = np.random.default_rng(self._seed + 555)
            y, x = np.mgrid[0:h, 0:w].astype(np.float32)
            y, x = y / h, x / w
            d = np.ones((h, w), np.float32)
            for _ in range(int(rng.integers(5, 9))):
                # out-of-focus grain: a soft disc with a brighter edge
                r = rng.uniform(0.012, 0.045)
                q = np.hypot(x - rng.uniform(0, 1), (y - rng.uniform(0, 1)) * rng.uniform(0.8, 1.2)) / r
                d += rng.uniform(0.008, 0.026) * (
                    0.8 * np.exp(-((q - 1.15) / 0.22) ** 2) - np.exp(-(q / 0.85) ** 4))
            for _ in range(3):
                # soft shadow of a fibre far from the image plane
                a, b, c = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0, np.pi)
                u = (x - a) * np.cos(c) + (y - b) * np.sin(c)
                v = -(x - a) * np.sin(c) + (y - b) * np.cos(c) + 1.5 * u * u * rng.uniform(-1, 1)
                d -= rng.uniform(0.006, 0.014) * np.exp(-(v / 0.009) ** 2 - (u / 0.09) ** 4)
            lamp = np.zeros((h, w), np.float32)
            for _ in range(4):
                kx, ky, p = rng.normal(0, 2.4), rng.normal(0, 2.4), rng.uniform(0, 6.28)
                lamp += rng.uniform(0.010, 0.022) * np.sin(kx * x + ky * y + p)
            # readout columns of the camera differ by a hair
            d *= 1.0 + 0.0012 * rng.standard_normal((1, w)).astype(np.float32)
            self._dust_cache[key] = (d * (1.0 + lamp), 1.0 + 1.6 * lamp)
        return self._dust_cache[key]

    # ── geometry of the visible cells ──

    @staticmethod
    def _visible(sim, ox, oy, fov_w, fov_h) -> np.ndarray:
        if len(sim.x) == 0:
            return np.empty(0, dtype=np.int64)
        m = 2.0 + 0.55 * sim._cell_lengths(slice(None))
        return np.flatnonzero((sim.x >= ox - m) & (sim.x <= ox + fov_w + m)
                              & (sim.y >= oy - m) & (sim.y <= oy + fov_h + m))

    def _describe(self, sim, vis, what):
        """Axis curves, per-cell table and nucleoid lobes of cells ``vis``."""
        phase = sim._cell_phases(vis)
        axes = np.empty((len(vis), (sim._nodes.shape[1] - 1) * raster.FINE + 1, 4))
        raster.smooth_axes(np.ascontiguousarray(sim._nodes[vis]), axes)
        ghost = sim._ghost[vis]
        g = np.zeros((len(vis), raster.N_COLUMNS))
        g[:, raster.G_RADIUS] = 0.5 * sim._cell_widths(vis)
        g[:, raster.G_AXIS] = axes[:, -1, 3]
        # Constriction of the last 35 % of the cycle, ending as two complete poles
        t = np.clip((phase - 0.65) / 0.35, 0.0, 1.0)
        g[:, raster.G_PINCH] = t * t * (3.0 - 2.0 * t)
        g[:, raster.G_TEX_SHIFT] = sim._texture_shift[vis]
        g[:, raster.G_TEX_PHASE] = sim._texture_phase[vis] + 0.45 * sim._time
        g[:, raster.G_WOBBLE] = sim._wobble[vis]
        dna = sim._dapi_cell_factor[vis]
        g[:, raster.G_LOBE_LEN] = sim._lobe_len[vis] * (1.0 + 0.5 * ghost)
        g[:, raster.G_LOBE_WID] = 0.68 * g[:, raster.G_RADIUS]
        g[:, raster.G_ROUGH] = 1.0
        half = 0.5 * g[:, raster.G_AXIS]
        g[:, raster.G_INC_U] = sim._inclusion_pole[vis] * (half - 0.05)
        g[:, raster.G_INC_V] = 0.12 * np.sin(sim._wobble[vis] + 0.21 * sim._time)
        g[:, raster.G_INC_R] = 0.21
        g[:, raster.G_INC_AMP] = 1.3 * sim._inclusion[vis] * (1.0 - ghost)
        if what == raster.PHASE:
            # A lysed cell keeps its wall but loses nearly all of its contents
            g[:, raster.G_LEVEL] = sim._phase_density[vis] * (1.0 - 0.80 * ghost)
            g[:, raster.G_MOTTLE] = 0.085 + 0.32 * ghost
            g[:, raster.G_DNA] = 1.0 - ghost
        elif what == raster.CYTOPLASM:
            g[:, raster.G_LEVEL] = sim._gfp_levels(vis) * (1.0 - 0.93 * ghost)
            g[:, raster.G_MOTTLE] = 0.085 + 0.2 * ghost
            g[:, raster.G_DNA] = 1.0 - ghost
        else:
            g[:, raster.G_LEVEL] = self._DAPI_CYTOPLASM * (1.0 - 0.7 * ghost)
            g[:, raster.G_DNA] = dna * (1.0 - 0.75 * ghost)
        return axes, g, np.ascontiguousarray(sim._lobes[vis])

    def _lens(self, scale: float, shape) -> Lens:
        mag = 100 if scale > 5.6 else 40 if scale > 2.8 else 20 if scale > 1.4 else 10
        key = (mag, tuple(shape), round(scale, 4))
        if key not in self._lenses:
            if len(self._lenses) > 5:
                self._lenses.pop(next(iter(self._lenses)))
            self._lenses[key] = Lens(mag, shape, scale)
        return self._lenses[key]

    def _sheets(self, sim, what, ox, oy, scale, shape, dirt=True):
        """Thickness (or dye) of the sample cut into sheets around the focal plane."""
        h, w = shape
        lens = self._lens(scale, shape)
        z = lens.heights
        focus = FOCUS_HEIGHT + float(sim.focal_plane - sim.tissue_z)
        # Samples per pixel: enough for a rod that is only one pixel wide
        ss = 1 if scale > 5.6 else 2 if scale > 1.4 else 3
        vis = self._visible(sim, ox, oy, w / scale, h / scale)
        axes, geom, lobes = self._describe(sim, vis, what)
        axes[:, :, 2] -= focus
        used = np.zeros(len(z), np.uint8)
        raster.used_sheets(axes, np.ones(len(vis)), z, used)
        grains = self._grains(sim, what, ox, oy, w / scale, h / scale, focus) if dirt else None
        if grains is not None and len(grains[0]):
            for zz in np.unique(np.searchsorted(z, grains[2])):
                used[max(min(zz, len(z) - 1), 0)] = 1
                used[max(min(zz, len(z) - 1) - 1, 0)] = 1
        glass = None
        if dirt and what == raster.PHASE:
            glass = int(np.argmin(np.abs(z + focus)))
            used[glass] = 1
        which = np.flatnonzero(used)
        slot = np.zeros(len(z), np.int64)
        slot[which] = np.arange(len(which))
        sheets = np.zeros((max(len(which), 1), h, w), np.float32)
        if len(vis):
            raster.paint(sheets, slot, z, axes, geom, lobes, float(ox), float(oy), float(scale), ss,
                         what, self._cyto[0], self._cyto[1], _TILE_PER_UM)
        if grains is not None and len(grains[0]):
            raster.paint_grains(sheets, slot, z, *grains, float(ox), float(oy), float(scale), max(ss, 2))
        if glass is not None:
            sheets[slot[glass]] += self._glass_texture(ox, oy, scale, shape)
        return lens, sheets, which

    def _grains(self, sim, what, ox, oy, fw, fh, focus):
        """Specks on the glass and particles in the medium that are in view."""
        s = self._speck
        i = np.flatnonzero((s[:, 0] > ox - 1) & (s[:, 0] < ox + fw + 1)
                           & (s[:, 1] > oy - 1) & (s[:, 1] < oy + fh + 1))
        f = sim._particles
        j = np.flatnonzero((f["x"] > ox - 3) & (f["x"] < ox + fw + 3)
                           & (f["y"] > oy - 3) & (f["y"] < oy + fh + 3))
        if what == raster.PHASE:
            a, b = s[i, 3], f["amount"][j] * f["fresh"][j]
        else:
            a = self._speck_glow[i] * s[i, 2]
            b = f["glow"][j] * f["amount"][j] * f["fresh"][j]
        keep_i, keep_j = a != 0.0, b != 0.0
        i, j, a, b = i[keep_i], j[keep_j], a[keep_i], b[keep_j]
        c, cx, cy, cz, cr, amount = self._blisters(sim, what, ox, oy, fw, fh)
        return (np.r_[s[i, 0], f["x"][j], cx], np.r_[s[i, 1], f["y"][j], cy],
                np.r_[self._speck_z[i], f["z"][j], cz] - focus,
                np.r_[s[i, 2], f["r"][j], cr], np.r_[self._speck_squash[i], f["squash"][j], np.ones(len(c))],
                np.r_[self._speck_angle[i], f["angle"][j], np.zeros(len(c))], np.r_[a, b, amount])

    @staticmethod
    def _blisters(sim, what, ox, oy, fw, fh):
        """Membrane bulging out of the torn wall of cells that are about to burst."""
        c = np.flatnonzero((sim._bulge > 0.03) & (sim.x > ox - 5) & (sim.x < ox + fw + 5)
                           & (sim.y > oy - 5) & (sim.y < oy + fh + 5))
        r = sim._bulge[c]
        # beside the axis, on the side given by a trait of the cell, near the middle
        k = sim._nodes.shape[1] // 2
        at, t = sim._nodes[c, k], sim._nodes[c, k + 1, :2] - sim._nodes[c, k - 1, :2]
        t = t / (np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-9)
        off = np.where(sim._spin[c] > 0, 1.0, -1.0)
        off = off * (0.5 * sim._cell_widths(c) - 0.1 * r)
        fill = 1.15 * r * (1.0 - 0.75 * sim._ghost[c])
        if what == raster.CYTOPLASM:
            fill = fill * sim._gfp_levels(c)
        elif what == raster.DNA:
            fill = fill * 0.08
        return c, at[:, 0] - t[:, 1] * off, at[:, 1] + t[:, 0] * off, at[:, 2], r, fill

    @staticmethod
    def _padded(ox, oy, scale, shape):
        h, w = shape
        m = _MARGIN
        return ox - m / scale, oy - m / scale, (h + 2 * m, w + 2 * m), (slice(m, m + h), slice(m, m + w))

    # ── channels ──

    def render_phase(self, sim, ox, oy, scale, shape) -> np.ndarray:
        """Zernike phase contrast."""
        px, py, big, cut = self._padded(ox, oy, scale, shape)
        lens, sheets, which = self._sheets(sim, raster.PHASE, px, py, scale, big)
        img = lens.phase_image(sheets, which)[cut] * self.PHASE_BG
        img *= self._dust(shape)[0]
        self._draw_disks(sim, img, ox, oy, scale, 14.0)
        return self._shoulder(img)

    @staticmethod
    def _shoulder(img):
        """The brightest glare is compressed instead of clipped, as in a camera's response."""
        over = np.maximum(img - 205.0, 0.0)
        return np.minimum(img, 205.0) + 42.0 * (1.0 - np.exp(-over / 42.0))

    def render_gfp(self, sim, ox, oy, scale, shape) -> np.ndarray:
        """Cytoplasmic GFP, widefield."""
        px, py, big, cut = self._padded(ox, oy, scale, shape)
        lens, sheets, which = self._sheets(sim, raster.CYTOPLASM, px, py, scale, big)
        img = lens.fluorescence_image(sheets, which, 0.51)[cut]
        return np.clip((self.GFP_BG + self.GFP_GAIN * img) * self._dust(shape)[1], 0.0, 255.0)

    def render_dapi(self, sim, ox, oy, scale, shape) -> np.ndarray:
        """DAPI: nucleoids, and very faintly the rest of the cell."""
        px, py, big, cut = self._padded(ox, oy, scale, shape)
        lens, sheets, which = self._sheets(sim, raster.DNA, px, py, scale, big)
        img = lens.fluorescence_image(sheets, which, 0.46)[cut]
        return np.clip((self.DAPI_BG + self.DAPI_GAIN * img) * self._dust(shape)[1], 0.0, 255.0)

    def _draw_disks(self, sim, img, ox, oy, scale, value) -> None:
        """Paper disks soaked with antibiotic: opaque, fibrous, lying above the focal plane."""
        h, w = img.shape
        for cx, cy, r, _ in sim._antibiotic_disks:
            x, y = (cx - ox) * scale, (cy - oy) * scale
            rad = r * scale
            if x + rad < -40 or y + rad < -40 or x - rad > w + 40 or y - rad > h + 40:
                continue
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            a = np.arctan2(yy - y, xx - x)
            rough = sum(np.sin(k * a + 1.7 * k * k) / k ** 0.7 for k in (3, 5, 8, 13, 21, 34)) * 0.45
            d = (rad - np.hypot(xx - x, yy - y)) / scale + rough      # µm inside the edge
            cover = 1.0 / (1.0 + np.exp(np.clip(-d / 0.8, -30.0, 30.0)))
            img += cover * (value - img)

    def render_transmitted_fields(self, sim, ox, oy, scale, shape):
        """Optical path of the sample for the rig's own condenser optics."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        _, sheets, which = self._sheets(sim, raster.PHASE, ox, oy, scale, shape)
        t = np.zeros(shape, np.float32)
        z = sheet_heights(self._lens(scale, shape).mag)
        focus = float(sim.focal_plane - sim.tissue_z)
        for sheet, j in zip(sheets, which):
            # heights above the attached layer; the engine defocuses the whole field itself
            t += fast_blur(sheet, 0.35 * abs(z[j] + focus) * scale)
        wall = np.abs(cv2.Laplacian(t, cv2.CV_32F)) if scale > 1.4 else np.zeros_like(t)
        wall = fast_blur(wall, 0.12 * scale)
        cover = np.zeros(shape, np.float32)
        self._draw_disks(sim, cover, ox, oy, scale, 1.0)
        cover = np.clip(cover, 0.0, 1.2)
        return OpticalPathField(
            opd=0.72 * t + 0.85 * cover,
            absorb=0.045 * np.maximum(t, 0.0) + 1.6 * cover,
            scatter=0.16 * np.maximum(t, 0.0) + np.minimum(0.8 * wall, 0.6) + 0.6 * cover,
            scale=float(scale),
        )

    def render_attractant(self, sim, ox, oy, scale, shape) -> np.ndarray:
        """Map of the attractant with the cells as dots."""
        h, w = shape
        field = sim._attractant
        if field.max() < 0.001:
            return np.zeros((h, w), dtype=np.float32)
        m = np.array([[1.0 / scale, 0.0, ox], [0.0, 1.0 / scale, oy]], dtype=np.float32)
        img = cv2.warpAffine(field, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        img = (img / max(float(field.max()), 0.01) * 200.0).clip(0.0, 255.0)
        vis = self._visible(sim, ox, oy, w / scale, h / scale)
        dots = np.zeros((h, w), dtype=np.uint8)
        for i in vis[sim.alive[vis]]:
            at = (int(round((sim.x[i] - ox) * scale * 8)), int(round((sim.y[i] - oy) * scale * 8)))
            cv2.circle(dots, at, max(1, int(round(4.8 * scale))), 255, -1, cv2.LINE_AA, 3)
        return np.maximum(img, dots.astype(np.float32))
