"""Viewport renderer for the budding-yeast chamber: phase contrast, Calcofluor-White, GFP.

Only what is in view is computed, directly at camera resolution. ``raster`` measures the
light paths through the cells, ``optics`` images them. This module adds everything around
the cells: the glass they sit on, dirt in the chamber (moves with the stage), dust on the
camera window and uneven illumination (do not move), and cells drifting past out of focus.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.pipeline.image_utils import fast_blur

from . import raster
from .optics import SPRITE_PX, SPRITE_Z, PhaseContrast, add_ghost, ghost_stack

FOCUS = 2.4          # height above the glass that is sharp when the Z stage reads 0 (um)
PAD = 32             # extra border so halos and blur are right at the edge of the field
Z_GLASS = 0.3
Z_LAYERS = (1.4, 2.1, 2.9, 3.9, 5.2, 7.2)
SUB = {10: 3, 20: 2}                                   # samples per pixel at low magnification
NA = {10: 0.30, 20: 0.50, 40: 0.75, 100: 1.30}
# fluorescence: blur radii (um) of the layers light is sorted into by its distance from focus
BLUR = {10: (0.0, 1.5, 4.0), 20: (0.0, 0.9, 3.0), 40: (0.0, 0.45, 1.2, 3.2),
        100: (0.0, 0.30, 0.85, 2.4)}
CHURN = 24           # slices of the periodic cytoplasm texture


def _band_noise(shape, sigmas, rng) -> np.ndarray:
    """Seamlessly periodic, band-limited noise with zero mean and unit variance."""
    f = np.fft.fftn(rng.standard_normal(shape))
    for ax, s in enumerate(sigmas):
        k = np.fft.fftfreq(shape[ax])
        g = np.exp(-2.0 * (np.pi * s * k) ** 2)
        f *= g.reshape([-1 if i == ax else 1 for i in range(len(shape))])
    t = np.fft.ifftn(f).real
    return ((t - t.mean()) / t.std()).astype(np.float32)


class YeastRenderer:
    """Renders the three channels from a :class:`~.colony.Colony`."""

    def __init__(self, seed: int = 42, size: float = 512.0):
        rng = np.random.default_rng(seed + 1013)
        # cytoplasm granularity that boils in place instead of sliding along with the cell
        self._churn = _band_noise((CHURN, 128, 128), (1.5, 1.25, 1.25), rng)
        self._chitin = _band_noise((64, 64), (1.6, 1.6), rng)
        fine = _band_noise((512, 512), (1.1, 1.1), rng)
        broad = _band_noise((512, 512), (9.0, 9.0), rng)
        self._glass = (0.8 * fine + 0.6 * broad).astype(np.float32)
        self._seed = seed
        self._size = float(size)
        self._dirt = self._make_dirt(rng, float(size))
        self._optics: dict = {}
        self._ghosts: dict[int, np.ndarray] = {}
        self._dust: dict = {}
        self._static: tuple = (None, None, None)
        self._buf: dict = {}
        self._cells: tuple = (None,)

    # ── things that are not cells ──

    @staticmethod
    def _make_dirt(rng, size: float) -> np.ndarray:
        """Particles stuck to the glass: (x, y, radius, phase, opacity, glow) per blob.

        Mostly specks at the limit of resolution, a few crumbs of precipitate or cell wall
        made of several blobs, and one or two short fibres.
        """
        area = (size / 512.0) ** 2
        rows = []
        for _ in range(int(420 * area)):
            r = float(np.clip(rng.lognormal(-1.75, 0.45), 0.08, 0.7))
            rows.append((*rng.uniform(-20, size + 20, 2), r, rng.uniform(0.25, 1.1) * r / 0.2 * 0.5,
                         0.10 * rng.random(), rng.random() ** 6))
        for _ in range(int(26 * area)):
            x, y = rng.uniform(-20, size + 20, 2)
            a, spread = rng.uniform(0, np.pi), rng.uniform(0.3, 1.3)
            for _ in range(int(rng.integers(3, 11))):
                u, v = rng.normal(0, spread), rng.normal(0, 0.45 * spread)
                rows.append((x + u * np.cos(a) - v * np.sin(a), y + u * np.sin(a) + v * np.cos(a),
                             rng.uniform(0.16, 0.6), rng.uniform(-0.35, 0.9), 0.35 * rng.random(),
                             0.5 * rng.random() ** 2))
        for _ in range(max(1, int(round(2 * area)))):
            x, y = rng.uniform(0, size, 2)
            a, bend = rng.uniform(0, 2 * np.pi), rng.normal(0, 0.02)
            for _ in range(int(rng.integers(50, 140))):
                x, y = x + 0.35 * np.cos(a), y + 0.35 * np.sin(a)
                a += bend + rng.normal(0, 0.03)
                bend = 0.98 * bend + rng.normal(0, 0.004)
                rows.append((x, y, 0.24, 0.42, 0.05, 0.12))
        return np.asarray(rows, dtype=np.float64)

    def _dust_map(self, mag: int, h: int, w: int) -> np.ndarray:
        """Uneven illumination and dust on lenses / camera window, fixed to the camera."""
        key = (mag, h, w)
        if key not in self._dust:
            rng = np.random.default_rng(self._seed + 77)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            u, v = xx / w - 0.5, yy / h - 0.5
            m = 1.0 + 0.055 * u - 0.035 * v + 0.05 * u * v - 0.07 * ((u - 0.08) ** 2 + (v + 0.05) ** 2) * 4
            blob = cv2.resize(_band_noise((16, 16), (1.6, 1.6), rng), (w, h), interpolation=cv2.INTER_CUBIC)
            m = m + 0.010 * blob
            for _ in range(7):                    # defocused dust: soft discs with a rim
                cx, cy = rng.uniform(0, w), rng.uniform(0, h)
                r, a = rng.uniform(9, 26), rng.uniform(0.006, 0.022)
                d = np.hypot(xx - cx, (yy - cy) * rng.uniform(0.92, 1.08))
                disc = 1.0 / (1.0 + np.exp(np.minimum((d - r) / 1.8, 50.0)))
                m = m - a * disc * (0.55 + 0.45 * (d / r) ** 2) + 0.4 * a * np.exp(-((d - r - 2) / 2.2) ** 2)
            for _ in range(4):                    # grains near the sensor: small and crisp
                cx, cy = rng.uniform(0, w), rng.uniform(0, h)
                r = rng.uniform(1.0, 2.2)
                m = m - rng.uniform(0.03, 0.08) * np.exp(-((xx - cx) ** 2 + 1.4 * (yy - cy) ** 2) / (2 * r * r))
            self._dust[key] = m.astype(np.float32)
        return self._dust[key]

    # ── what is in view ──

    def _view(self, sim, x0: float, y0: float, fov: float, h: int, w: int, zf: float) -> dict:
        """Cells in the padded field with cached geometry and pixel ownership."""
        s = w / float(fov)
        H, W = h + 2 * PAD, w + 2 * PAD
        bx, by = x0 - PAD / s, y0 - PAD / s
        col, S = sim.colony, sim.colony.S
        key = (sim._stamp, x0, y0, fov, h, w, round(zf, 4), id(sim))
        if self._cells[0] == key:
            return self._cells[1]
        n = col.n
        x, y = S.pos[:n, 0, 0], S.pos[:n, 0, 1]
        reach = 10.0
        near = ((x > bx - reach) & (x < bx + W / s + reach) & (y > by - reach) & (y < by + H / s + reach))
        up = S.pos[:n, 0, 2] - S.r[:n, 0]
        dz = S.pos[:n, 0, 2] - zf
        t = np.clip((np.abs(dz) - 1.9) / 1.7, 0.0, 1.0)
        aloft = np.where(S.fly[:n] > 0, t * t * (3 - 2 * t), 0.0)
        fade = np.clip((44.0 - up) / 14.0, 0.0, 1.0)
        idx = np.flatnonzero(near)
        v = {"s": s, "H": H, "W": W, "bx": bx, "by": by, "idx": idx, "m": len(idx),
             "sharp": 1.0 - aloft[idx], "ghost": (aloft * fade)[idx], "fade": fade[idx], "zf": zf,
             "sub": SUB.get(int(sim.current_objectiv), 1)}
        geo = np.zeros((len(idx), raster.NGEO))
        raster.geometry(S, idx, len(idx), col.T, geo)
        b = self._buf.get((H, W))
        if b is None:
            b = self._buf[(H, W)] = dict(
                q1=np.zeros((H, W), np.float32), q2=np.zeros((H, W), np.float32),
                id1=np.full((H, W), -1, np.int32), id2=np.full((H, W), -1, np.int32),
                tmp=np.zeros((H, W), np.float32), share=np.zeros((H, W), np.float32))
        else:
            b["q1"][:] = b["q2"][:] = 0.0
            b["id1"][:] = b["id2"][:] = -1
        raster.owners(geo, len(idx), bx, by, s, b["q1"], b["q2"], b["id1"], b["id2"])
        v["geo"], v["buf"] = geo, b
        self._cells = (key, v)
        return v

    def _texture(self, sim) -> np.ndarray:
        """Current slice through the periodic (time, y, x) cytoplasm noise."""
        p = sim.colony.churn % CHURN
        k = int(p)
        f = (p - k) * 0.5 * np.pi
        return np.cos(f) * self._churn[k] + np.sin(f) * self._churn[(k + 1) % CHURN]

    def _glass_wave(self, v: dict) -> tuple[np.ndarray, np.ndarray]:
        """Scattered wave and phase of the coated glass and the dirt on it (cached per view)."""
        key = (round(v["bx"], 4), round(v["by"], 4), v["s"], v["H"], v["W"])
        if self._static[0] != key:
            H, W, s = v["H"], v["W"], v["s"]
            ppu = 4.0 if s >= 4 else (2.0 if s >= 2 else 1.0)      # texture pixels per um
            ix = (v["bx"] + np.arange(W) / s) * ppu
            iy = (v["by"] + np.arange(H) / s) * ppu
            mx, my = np.meshgrid((ix % 512).astype(np.float32), (iy % 512).astype(np.float32))
            tile = np.pad(self._glass, ((0, 2), (0, 2)), mode="wrap")
            phase = (0.020 if s > 1.5 else 0.011) * cv2.remap(tile, mx, my, cv2.INTER_LINEAR)
            absorb = np.zeros((H, W), np.float32)
            d = self._dirt
            x, y = (d[:, 0] - v["bx"]) * s, (d[:, 1] - v["by"]) * s
            for k in np.flatnonzero((x > -20) & (y > -20) & (x < W + 20) & (y < H + 20)):
                r2 = (d[k, 2] * s) ** 2 + 0.35 ** 2
                a = (d[k, 2] * s) ** 2 / r2
                R = int(3.0 * np.sqrt(r2)) + 2
                x0, x1 = max(0, int(x[k]) - R), min(W, int(x[k]) + R + 1)
                y0, y1 = max(0, int(y[k]) - R), min(H, int(y[k]) + R + 1)
                if x1 <= x0 or y1 <= y0:
                    continue
                gx = np.exp(-(np.arange(x0, x1) + 0.5 - x[k]) ** 2 / (2 * r2))
                gy = np.exp(-(np.arange(y0, y1) + 0.5 - y[k]) ** 2 / (2 * r2))
                g = (gy[:, None] * gx[None]).astype(np.float32) * a
                phase[y0:y1, x0:x1] += d[k, 3] * g
                absorb[y0:y1, x0:x1] += d[k, 4] * g
            wave = (np.exp(1j * phase - absorb) - 1.0).astype(np.complex64)
            self._static = (key, wave, phase)
        return self._static[1], self._static[2]

    # ── channel 0: phase contrast ──

    def _layers(self, sim, v: dict) -> tuple[np.ndarray, np.ndarray, list[float]]:
        """Scattered waves per z-level (glass first), plain phase map, level heights."""
        S = sim.colony.S
        idx = v["idx"][v["sharp"] > 0.0]
        z = S.pos[idx, 0, 2]
        lo, hi = (float(z.min()), float(z.max())) if len(z) else (FOCUS, FOCUS)
        b1 = S.pos[idx, 1, 2][S.r[idx, 1] > 0.0]
        if len(b1):
            lo, hi = min(lo, float(b1.min())), max(hi, float(b1.max()))
        if v["s"] < 1.5:                                  # depth of field covers the layer
            lev = [FOCUS]
        elif v["s"] < 3.0:
            lev = [1.6, 3.4]
        else:
            lev = list(Z_LAYERS)
        if hi > lev[-1] + 0.4:
            lev += [q for q in (v["zf"] - 1.5, v["zf"] + 1.5, v["zf"] + 4.0) if q > lev[-1] + 0.5]
        a = max(0, sum(q <= lo for q in lev) - 1)
        e = min(len(lev), len(lev) - sum(q >= hi for q in lev) + 1)
        lev = lev[a:max(e, a + 1)]
        H, W = v["H"], v["W"]
        field = np.zeros((len(lev), H, W), np.complex64)
        wave, phase = self._glass_wave(v)
        opd = phase.copy()
        b = v["buf"]
        raster.phase_map(S, v["idx"], v["m"], v["geo"], v["sharp"], v["bx"], v["by"], v["s"], v["sub"],
                         sim.colony.T, self._texture(sim), b["q1"], b["q2"], b["id1"], b["id2"],
                         b["tmp"], b["share"], np.asarray(lev), field, opd)
        return field, opd, lev

    def render_phase_contrast(self, sim, x0, y0, fov, h, w, zf: float = FOCUS) -> np.ndarray:
        """Phase-contrast picture; empty medium has the value 1 before illumination."""
        v = self._view(sim, x0, y0, fov, h, w, zf)
        mag = int(sim.current_objectiv)
        field, _, lev = self._layers(sim, v)
        far = abs(zf - FOCUS) > 1.6          # wide rings of light need more illumination points
        key = (mag, v["W"], v["s"], far)
        pc = self._optics.get(key)
        if pc is None:
            pc = (PhaseContrast(mag, v["W"], v["s"], points=30, max_grid=v["W"] // 2) if far
                  else PhaseContrast(mag, v["W"], v["s"]))
            self._optics[key] = pc
        glass = self._glass_wave(v)[0]
        img = pc.image(np.concatenate([glass[None], field]), [zf - Z_GLASS] + [zf - q for q in lev])
        img = img[PAD:-PAD, PAD:-PAD].copy()
        self._add_ghosts(sim, v, img, mag, zf)
        return img * self._dust_map(mag, h, w)

    def _add_ghosts(self, sim, v, img, mag, zf) -> None:
        S = sim.colony.S
        on = np.flatnonzero(v["ghost"] > 0.0)
        specks = sim.drifting_specks()
        if not len(on) and not len(specks):
            return
        if mag not in self._ghosts:
            self._ghosts[mag] = ghost_stack(mag)
        st, s = self._ghosts[mag], v["s"]
        ox, oy = v["bx"] + PAD / s, v["by"] + PAD / s
        # they are blurred anyway: draw them on a coarser grid and enlarge
        h, w = img.shape
        f = max(1, int(s / SPRITE_PX))
        s /= f
        veil = np.ones((h // f, w // f), np.float32)
        for k in on:
            i = v["idx"][k]
            for L in range(2):
                r = S.r[i, L]
                if r > 0.3:
                    x, y, z = S.pos[i, L]
                    add_ghost(veil, st, SPRITE_Z, (x - ox) * s, (y - oy) * s, s * r / 2.5,
                              abs(z - zf) * (2.5 / max(r, 1.2)), float(v["ghost"][k]) * min(1.0, r / 2.0))
        for x, y, z, a in specks:                     # fine particles carried by the medium
            if -30 < (x - ox) * s < veil.shape[1] + 30 and -30 < (y - oy) * s < veil.shape[0] + 30:
                add_ghost(veil, st, SPRITE_Z, (x - ox) * s, (y - oy) * s, 0.34 * s,
                          3.0 + abs(z - zf) * 2.0, a)
        img *= veil if f == 1 else cv2.resize(veil, (w, h), interpolation=cv2.INTER_CUBIC)

    def optical_fields(self, sim, x0, y0, fov, h, w):
        """(phase in rad, absorbance, scatter) for the rig's shared transmitted-light optics."""
        v = self._view(sim, x0, y0, fov, h, w, FOCUS)
        opd = self._layers(sim, v)[1][PAD:-PAD, PAD:-PAD]
        glass = self._static[1][PAD:-PAD, PAD:-PAD]
        return opd * 0.55, 0.05 * opd + 0.6 * np.maximum(-glass.real, 0.0), 0.12 * opd

    # ── fluorescence ──

    def _focus_layers(self, v: dict, mag: int) -> tuple[np.ndarray, np.ndarray, float]:
        sig = np.asarray(BLUR.get(mag, BLUR[100]))
        cone = np.tan(np.arcsin(min(NA.get(mag, 1.3) / 1.42, 0.95)))
        return np.zeros((len(sig), v["H"], v["W"]), np.float32), sig, 0.36 * cone

    @staticmethod
    def _merge(layers, sig, s, mag) -> np.ndarray:
        """Blur every layer by its distance from focus plus the diffraction limit, and add."""
        psf = 0.21 * 0.5 / NA.get(mag, 1.3) * s
        out = None
        for a, b in zip(layers, sig):
            if a.any():
                c = fast_blur(a, float(np.hypot(psf, b * s)))
                out = c if out is None else out + c
        if out is None:
            return np.zeros(layers.shape[1:], np.float32)[PAD:-PAD, PAD:-PAD]
        # light scattered in the chamber and the objective: a faint veil around bright cells
        out = 0.955 * out + 0.045 * fast_blur(out, 6.0 * s) + 0.03 * fast_blur(out, 22.0)
        return out[PAD:-PAD, PAD:-PAD]

    def render_calcofluor(self, sim, x0, y0, fov, h, w, zf: float = FOCUS) -> np.ndarray:
        v = self._view(sim, x0, y0, fov, h, w, zf)
        mag = int(sim.current_objectiv)
        layers, sig, cone = self._focus_layers(v, mag)
        b = v["buf"]
        raster.wall_light(sim.colony.S, v["idx"], v["m"], v["geo"], v["fade"], v["bx"], v["by"], v["s"],
                          v["sub"], sim.colony.T, zf, cone, sig, self._chitin,
                          b["q1"], b["q2"], b["id1"], b["id2"], layers)
        self._glow(v, layers, 26.0, zf, cone, sig)
        return 1.2 + self._merge(layers, sig, v["s"], mag)

    def render_gfp(self, sim, x0, y0, fov, h, w, zf: float = FOCUS) -> np.ndarray:
        v = self._view(sim, x0, y0, fov, h, w, zf)
        mag = int(sim.current_objectiv)
        layers, sig, cone = self._focus_layers(v, mag)
        if sim.gfp_expression:
            b = v["buf"]
            raster.cytosol_light(sim.colony.S, v["idx"], v["m"], v["geo"], v["fade"], v["bx"], v["by"],
                                 v["s"], v["sub"], sim.colony.T, zf, cone, sig, self._texture(sim),
                                 b["q1"], b["q2"], b["id1"], b["id2"], layers)
        self._glow(v, layers, 16.0, zf, cone, sig)
        return 2.6 + np.maximum(self._merge(layers, sig, v["s"], mag), 0.0)

    def _glow(self, v, layers, gain, zf, cone, sig) -> None:
        """A few of the dirt particles take up dye or are autofluorescent."""
        d, s = self._dirt, v["s"]
        x, y = (d[:, 0] - v["bx"]) * s, (d[:, 1] - v["by"]) * s
        on = np.flatnonzero((d[:, 5] > 0.05) & (x > 1) & (y > 1) & (x < v["W"] - 2) & (y < v["H"] - 2))
        j = int(np.argmin(np.abs(sig - abs(zf - Z_GLASS) * cone)))
        for k in on:
            q = float(gain * d[k, 5] * (d[k, 2] * s) ** 2 * 3.0)
            ix, iy = int(x[k] - 0.5), int(y[k] - 0.5)
            fx, fy = x[k] - 0.5 - ix, y[k] - 0.5 - iy
            layers[j, iy:iy + 2, ix:ix + 2] += q * np.outer((1 - fy, fy), (1 - fx, fx)).astype(np.float32)
