"""From the state of the culture to light: one ``View`` per field of view and moment."""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.backends.fucci import mechanics as mc
from virtual_microscope.backends.fucci import raster as rs
from virtual_microscope.backends.fucci.culture import Culture, ramp
from virtual_microscope.backends.fucci.litter import Litter
from virtual_microscope.backends.fucci.texture import Textures
from virtual_microscope.pipeline.image_utils import fast_blur

F32 = np.float32
# Resolution (um, in focus) and blur per um of defocus, by pixels per um
PSF_UM = {1: 0.50, 2: 0.36, 4: 0.23, 8: 0.16}
DEFOCUS = {1: 0.13, 2: 0.24, 4: 0.42, 8: 0.58}


class View:
    """Everything the channels have in common for one field of view."""

    def __init__(self, cult: Culture, tex: Textures, litter: Litter, ox, oy, sc, h, w, focus=0.0):
        self.c, self.tex, self.litter = cult, tex, litter
        self.sc, self.h, self.w = float(sc), int(h), int(w)
        self.ox, self.oy = float(ox), float(oy)
        near = min(PSF_UM, key=lambda q: abs(math.log(q / self.sc)))
        self.psf, self.k = PSF_UM[near], DEFOCUS[near]
        self.box = (self.ox, self.oy, self.sc, cult.W, cult.H)
        self.focus = float(focus)
        self._optics = None
        self._haze = None

    def canvas(self) -> np.ndarray:
        return np.zeros((self.h, self.w), F32)

    def soft(self, z) -> np.ndarray:
        """Blur (um) of something at height ``z`` above the middle of the nuclei."""
        return np.sqrt(self.psf ** 2 + (self.k * (np.asarray(z, float) - self.focus)) ** 2)

    def _seen(self, x, y, reach) -> np.ndarray:
        c = self.c
        dx = (np.asarray(x) - self.ox + reach) % c.W - reach
        dy = (np.asarray(y) - self.oy + reach) % c.H - reach
        return (dx < self.w / self.sc + reach) & (dy < self.h / self.sc + reach)

    # ── Nuclei ────────────────────────────────────────────────────────────

    def nuclei(self, buf, level, show, grain, hole, rim, dome) -> None:
        c = self.c
        n = c.n
        soft = self.soft(c.z)
        blur = self.k * np.abs(c.z - self.focus)
        r2 = c.narea / math.pi
        amp = level * show * c.nuc_scale ** -1.2 * r2 / (r2 + 1.6 * blur ** 2)
        idx = np.flatnonzero((amp[:n] > 1e-3) & self._seen(c.wx[:n], c.wy[:n], 24.0 + 1.4 * soft[:n]))
        ta, tb, share = self.tex.chromatin(math.hypot(self.psf * 0.6, self.k * self.focus))
        fine = 1.0 / (1.0 + (blur / 0.6) ** 2)
        rs.draw_nuclei(buf, *self.box, idx, c.wx, c.wy, c.ang, c.nr, amp, soft, grain * c.contrast * fine, ta, tb, share,
                       c.tex, c.spots, c.nz, hole, rim, dome)

    def h2b(self) -> np.ndarray:
        """Chromatin: interphase nuclei, chromosomes, remains of dead cells."""
        c, buf = self.c, self.canvas()
        # The same amount of histone in a smaller nucleus is brighter
        dense = c.amp_dna * (c.dna / 2.0) * (165.0 / np.maximum(c.narea, 40.0)) ** 0.8
        # Chromatin gathers into threads before the envelope opens
        thread = 1.0 + 1.6 * ramp(0.0, 0.12, c.u) * (1.0 - ramp(0.25, 0.40, c.u))
        self.nuclei(buf, dense, c.vis, 0.17 * thread, 0.36, 0.08, 0.45)
        self.chromosomes(buf, 2.9 * c.amp_dna, 0.0)
        self.remains(buf, 2.1 * self.c.corpses.dna)
        return buf

    def chromosomes(self, buf, amp, eat) -> None:
        c = self.c
        mit = np.flatnonzero(c.alive & (c.condensed > 0.002))
        mit = mit[self._seen(c.x[mit], c.y[mit], 30.0)]
        if len(mit):
            fade = 1.0 - ramp(0.27, 0.42, c.dead)
            rn = np.sqrt(c.narea / math.pi)
            rs.draw_chromosomes(buf, *self.box, mit, c.x, c.y, c.wx, c.wy, c.ang, rn, c.u, c.condensed * fade, c.poles, c.ax_c,
                                c.ax_s, c.tilt, c.size, c.chrom, np.broadcast_to(np.asarray(amp, float), c.x.shape).copy(),
                                c.clock, self.soft(c.z), eat)

    def reporter(self, level, grain, hole) -> np.ndarray:
        """Cdt1 or Geminin: soluble, so it fills the nucleus evenly and the whole cell in mitosis."""
        c, buf = self.c, self.canvas()
        dense = level * (190.0 / np.maximum(c.narea, 60.0)) ** 0.35
        self.nuclei(buf, dense, c.shell, grain, hole, 0.0, 0.55)
        loose = np.where(c.alive & (c.phase == 3), level * c.open, 0.0)
        idx = np.flatnonzero(loose > 2e-3)
        if len(idx):
            soft = self.soft(c.z + 1.2)
            rs.fill_round(buf, *self.box, idx, c.x, c.y, c.Rb, c.sep, c.ax_c, c.ax_s, c.e1 * (1 - c.rnd), c.e2 * (1 - c.rnd),
                          self._lobes(), 0.82 * loose, soft)
            self.chromosomes(buf, np.ones(c.cap), 0.62)
        return buf

    def _lobes(self) -> np.ndarray:
        c = self.c
        gain = np.array([0.075, 0.075, 0.05, 0.05, 0.032, 0.032])
        # Cells with room around them reach out with a few broad lobes
        reach = (1.0 + 0.8 * (1.0 - ramp(0.02, 0.16, c.press))) * (1.0 - 0.72 * c.rnd)
        return c.w[:, mc.W_LOBE:mc.W_LOBE + 6] * gain * reach[:, None]

    def remains(self, buf, amp) -> None:
        """Condensed chromatin of dying cells: one ball or several unequal ones."""
        d = self.c.corpses
        on = np.flatnonzero(d.on & (d.p > 0.26))
        if not len(on):
            return
        x, y, r, a, s, st, tu = self.pieces(on, amp)
        self._balls(buf, x, y, r, a, s, st, tu, 0.5, rough=0.06)

    def _balls(self, buf, x, y, r, amp, soft, stretch, turn, hollow, rough=0.0) -> None:
        tile = self.tex.chromatin(0.0)[0]
        rs.draw_balls(buf, *self.box, x, y, r, amp, soft, stretch, turn, hollow, tile, rough)

    def pieces(self, on, amp):
        d, f = self.c.corpses, self.c.corpses.frag[on]
        p = d.p[on][:, None]
        apart = ramp(0.28 + f[:, :, 5], 0.62 + f[:, :, 5], p)
        nr = d.nr0[on][:, None] * 0.66
        ang = f[:, :, 0] + d.spin[on][:, None] * 12.0 * p
        dist = f[:, :, 1] * (0.40 * nr + apart * 0.42 * d.r0[on][:, None])
        x, y = d.x[on][:, None] + dist * np.cos(ang), d.y[on][:, None] + dist * np.sin(ang)
        r = f[:, :, 2] * nr * (1.25 - 0.22 * apart)
        show = ramp(0.27, 0.42, p) * (1.0 - ramp(1.5, 2.4, p))
        a = np.broadcast_to(np.asarray(amp, float), (self.c.corpses.CAP,))[on][:, None] * f[:, :, 3] * show
        z = d.z[on][:, None] + 2.0 + 1.5 * np.sin(2.0 * ang)
        ok = (r > 0.05).ravel()
        flat = [np.broadcast_to(v, r.shape).ravel()[ok] for v in (x, y, r, a, self.soft(z), f[:, :, 4], ang * 1.7)]
        return flat

    def sytox(self) -> np.ndarray:
        """SYTOX enters only cells whose membrane leaks."""
        c, buf = self.c, self.canvas()
        d = c.corpses
        amp = 2.4 * d.uptake * ramp(0.24, 0.50, d.p)
        self.remains(buf, amp)
        return buf

    def litter_light(self, buf, dna: float, dirt: float, fibre: float) -> None:
        """Crumbs in the medium: some still hold DNA, all shine a little by themselves, lint most of all."""
        q = self.litter
        x, y, z = q.where()
        amp = dna * q.glow * (q.glow > 0.2) + dirt * (0.4 + q.glow)
        self._balls(buf, x, y, q.r, amp, np.minimum(self.soft(z), 14.0), q.stretch, q.turn, 0.6)
        if fibre > 0.0:
            rs.draw_strand(buf, *self.box, q.fx, q.fy, q.fz, fibre, 0.9, self.k, self.focus)

    # ── Cell bodies ───────────────────────────────────────────────────────

    def bodies(self, shrink: int = 1) -> tuple:
        """Who owns which pixel: ``(rows, depth, gap, own)``; a dividing cell fills two rows."""
        c, n = self.c, self.c.n
        two = np.flatnonzero((c.phase[:n] == 3) & (c.sep[:n] > 0.05) & c.alive[:n])
        one = np.flatnonzero(c.here[:n] > 0.02)
        cell = np.concatenate([one, two])
        side = np.concatenate([np.where((c.phase[one] == 3) & (c.sep[one] > 0.05), -1.0, 0.0), np.ones(len(two))])
        x, y = c.x[cell] + side * c.sep[cell] * c.ax_c[cell], c.y[cell] + side * c.sep[cell] * c.ax_s[cell]
        R = c.Rb[cell] * np.sqrt(c.here[cell])
        flat = 1.0 - c.rnd[cell]
        # The second lobe already has the shape of the sister
        shape = np.where((side > 0) & (c.twin[cell] >= 0), c.twin[cell], cell)
        fade = ramp(0.02, 0.35, c.here[cell])            # what is left of a dying cell thins out
        lob = self._lobes()[shape] * (1.0 - 0.6 * c.rnd[cell])[:, None]
        nuc = shape
        seen = self._seen(x, y, 1.62 * R + 2.0)
        rows = {"cell": cell, "x": x, "y": y, "R": R, "e1": c.e1[cell] * flat, "e2": c.e2[cell] * flat, "lob": lob,
                "gain": 1.0 + 7.0 * c.rnd[cell], "pinch": c.pinch[cell], "rnd": c.rnd[cell] * fade, "off": c.tex[shape],
                "wob": 0.20 + (0.40 + 0.55 * ramp(0.02, 0.16, c.press[cell])) * flat, "nx": (c.wx[nuc] - x + 0.5 * c.W) % c.W - 0.5 * c.W,
                "ny": (c.wy[nuc] - y + 0.5 * c.H) % c.H - 0.5 * c.H, "rn": np.sqrt(np.maximum(c.narea[nuc], 60.0) / math.pi),
                "tone": fade * (0.80 + 0.40 * ((c.id[cell] * 0.618) % 1.0))}
        rows = {q: v[seen] for q, v in rows.items()}
        h, w = self.h // shrink, self.w // shrink
        depth, gap, own = np.empty((h, w), F32), np.empty((h, w), F32), np.empty((h, w), np.int32)
        rs.paint_bodies(depth, gap, own, self.ox, self.oy, self.sc / shrink, self.c.W, self.c.H, rows["x"], rows["y"], rows["R"],
                        rows["e1"], rows["e2"], rows["lob"], rows["gain"], rows["cell"], rows["pinch"], rows["wob"],
                        self.tex.wobble(), rows["off"], rows["nx"], rows["ny"], rows["rn"], 1.0 - rows["rnd"])
        return rows, depth, gap, own

    def cytosol(self, spots: bool = False) -> np.ndarray:
        """Faint glow of the cell bodies (autofluorescence), coarse because it is out of focus anyway.

        ``spots``: lysosomes, in which the acid-proof red protein collects.
        """
        if self._haze is None:
            rows, depth, gap, own = self.bodies(4)
            k = np.maximum(own, 0)
            e = np.minimum(depth, gap)
            body = np.where((own >= 0) & (depth > 0), (0.35 + 0.65 * (1.0 - np.exp(-e / 5.0))) * (rows["tone"][k] + 0.8 * rows["rnd"][k])
                            if len(rows["x"]) else 0.0, 0.0).astype(F32)
            self._haze = cv2.resize(cv2.GaussianBlur(body, (0, 0), 0.4 + 0.22 * self.sc), (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        out = self._haze
        if spots:
            out = out.copy()
            self._lysosomes(out)
        return out

    def _lysosomes(self, buf) -> None:
        c = self.c
        k = np.flatnonzero(c.alive & (c.corpse < 0) & self._seen(c.wx, c.wy, 24.0))
        if not len(k):
            return
        many = 7
        a0 = c.chrom[k, :many, 6] + 0.35 * c.w[k][:, mc.W_NUCLEOLI:mc.W_NUCLEOLI + many]
        rn = np.sqrt(c.narea[k] / math.pi)[:, None]
        d = rn * (1.12 + 0.55 * c.chrom[k, :many, 1] + 0.10 * c.w[k][:, mc.W_OFF:mc.W_OFF + 1])
        # They crowd on one side of the nucleus, around the centrosome
        a = c.ang[k][:, None] + 0.45 * (a0 - math.pi)
        x, y = (c.wx[k][:, None] + d * np.cos(a)).ravel(), (c.wy[k][:, None] + d * np.sin(a)).ravel()
        bright = np.clip(c.chrom[k, :many, 5] - 0.5, 0, 1) ** 2 * 11.0 * c.amp_red[k][:, None] * (1.0 - c.rnd[k])[:, None]
        r = np.full(x.shape, 0.42)
        self._balls(buf, x, y, r, bright.ravel(), np.repeat(self.soft(c.z[k] - 0.5), many), 0 * x, 0 * x, 0.3)

    def nucleus_labels(self) -> np.ndarray:
        """Identity of the nucleus (or of its chromosomes or fragments) in every pixel."""
        c = self.c
        labels, best = np.zeros((self.h, self.w), np.int32), np.full((self.h, self.w), -1e9)
        one = np.ones(c.cap)
        none = np.zeros(c.cap)
        for k in np.flatnonzero((c.alive | c.unborn) & (self._seen(c.wx, c.wy, 26.0) | self._seen(c.x, c.y, 26.0))):
            buf = self.canvas()
            owner = k
            if c.vis[k] > 0.5:
                ta, tb, share = self.tex.chromatin(0.5)
                rs.draw_nuclei(buf, *self.box, np.array([k]), c.wx, c.wy, c.ang, c.nr, one, 0.2 * one, none, ta, tb, share, c.tex,
                               c.spots, c.nz, 0.0, 0.0, 0.0)
            elif c.alive[k] and c.condensed[k] > 0.3:
                rs.draw_chromosomes(buf, *self.box, np.array([k]), c.x, c.y, c.wx, c.wy, c.ang, np.sqrt(c.narea / math.pi), c.u, one,
                                    c.poles, c.ax_c, c.ax_s, c.tilt, c.size, c.chrom, 1.3 * one, c.clock, self.soft(0 * c.z), 0.0)
            elif c.corpse[k] >= 0:
                x, y, r, a, s, st, tu = self.pieces(np.array([c.corpse[k]]), 1.0)
                self._balls(buf, x, y, r, 0 * r + 1.3, 0 * s + 0.1, st, tu, 0.0)
            on = (buf > 0.5) & (c.z[k] > best)
            labels[on], best[on] = c.id[owner], c.z[k]
        return labels

    def path(self) -> tuple[np.ndarray, np.ndarray]:
        """Optical thickness of everything in the light path, and the glare of round bodies."""
        if self._optics is not None:
            return self._optics
        c = self.c
        # Close up, outlines are smooth at the scale of a pixel: half the resolution is enough
        half = 2 if self.sc >= 3.5 else 1
        rows, depth, gap, own = self.bodies(half)
        h, w = depth.shape
        opd, glow = np.empty((h, w), F32), np.empty((h, w), F32)
        clouds, organelles = self.tex.cytoplasm()
        away = self.k * abs(self.focus)
        rs.cell_optics(opd, glow, depth, gap, own, self.ox, self.oy, self.sc / half, c.W, c.H, rows["x"], rows["y"], rows["R"],
                       rows["rnd"], rows["nx"], rows["ny"], rows["rn"], rows["off"], rows["tone"], clouds, organelles, self.tex.wobble())
        if half > 1:
            opd = cv2.resize(opd, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            glow = cv2.resize(glow, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        n = c.n
        idx = np.flatnonzero((c.vis[:n] > 1e-3) & self._seen(c.wx[:n], c.wy[:n], 26.0))
        ta, tb, share = self.tex.chromatin(max(self.psf * 0.6, 0.3))
        rs.nucleus_optics(opd, *self.box, idx, c.wx, c.wy, c.ang, c.nr, c.vis * c.here * (1.0 - 0.8 * c.rnd),
                          np.full(c.cap, 0.8 * self.psf), ta, ta.shape[0] / 64.0, c.tex, c.spots, c.nz)
        dark = self.canvas()
        self.chromosomes(dark, np.full(c.cap, 0.30), 0.0)
        glow -= dark
        self._litter_optics(opd, glow)
        if away > 0.12:
            opd, glow = fast_blur(opd, away * self.sc), fast_blur(glow, away * self.sc)
        self._optics = opd, glow
        return self._optics

    def _litter_optics(self, opd, glow) -> None:
        """Dying cells with their blebs, crumbs, lint."""
        d = self.c.corpses
        on = np.flatnonzero(d.on)
        if len(on):
            p, b = d.p[on][:, None], d.bleb[on]
            fade = 1.0 - ramp(1.5, 2.4, p)
            t = self.c.clock
            # Blebs shoot out and are pulled back; late ones stay as separate bodies
            beat = 0.5 + 0.5 * np.sin(b[:, :, 2] * t + b[:, :, 3])
            late = ramp(0.45, 0.8, p)
            out = ramp(b[:, :, 5], b[:, :, 5] + 0.12, p) * (beat * (1.0 - late) + late)
            core = d.r0[on][:, None] * (0.60 - 0.16 * ramp(0.0, 0.7, p))
            core = np.minimum(core, 9.0)
            dist = core * (0.15 + 0.85 * b[:, :, 4]) * (0.72 + 0.28 * out + 0.22 * late)
            x, y = d.x[on][:, None] + dist * np.cos(b[:, :, 0]), d.y[on][:, None] + dist * np.sin(b[:, :, 0])
            r = core * b[:, :, 1] * (0.35 + 0.75 * out)
            body = ramp(0.06, 0.40, p) * fade
            xs = np.concatenate([d.x[on], x.ravel()])
            ys = np.concatenate([d.y[on], y.ravel()])
            rs_ = np.concatenate([core[:, 0] * 0.86, r.ravel()])
            am = np.concatenate([body[:, 0] * 0.80, (0.62 * out * fade).ravel()])
            z = d.z[on][:, None] + 2.0
            zs = np.concatenate([z[:, 0], np.broadcast_to(z, x.shape).ravel()])
            blur = np.minimum(0.6 * self.soft(zs), 3.5)
            st = np.concatenate([0.12 * np.sin(on * 1.0), np.zeros(x.size)])
            tu = np.concatenate([on * 1.0, np.zeros(x.size)])
            self._balls(glow, xs, ys, rs_, 0.8 * am, blur, st, tu, 0.7, rough=0.07)
            self._balls(opd, xs, ys, rs_ * 1.12, 0.75 * am, blur, st, tu, 0.7)
            # Condensed chromatin is dark inside the bright body
            seen = np.flatnonzero(d.on & (d.p > 0.26))
            if len(seen):
                bx, by, br, ba, bs, bt, bu = self.pieces(seen, 0.42)
                neg = self.canvas()
                self._balls(neg, bx, by, br, ba, bs, bt, bu, 0.5)
                glow -= neg
        q = self.litter
        x, y, z = q.where()
        s = self.k * np.abs(z - self.focus)
        s = np.minimum(np.hypot(0.7 * self.psf, s), 9.0)
        self._balls(glow, x, y, q.r, np.full(len(x), 0.62), s, q.stretch, q.turn, 1.0)
        self._balls(opd, x, y, q.r * 1.25, np.full(len(x), 0.55), s, q.stretch, q.turn, 1.0)
        rs.draw_strand(opd, *self.box, q.fx, q.fy, q.fz, 0.55, 1.1, self.k, self.focus)

    def phase(self) -> np.ndarray:
        """Zernike phase contrast in grey levels: thick is dark, edges carry a halo, round cells glare."""
        opd, glow = self.path()
        s = self.sc
        opd = cv2.GaussianBlur(opd, (0, 0), 0.5 * self.psf * s + 0.2)
        around = 0.55 * fast_blur(opd, 2.8 * s) + 0.35 * fast_blur(opd, 11.0 * s)
        wet = np.maximum(glow, 0.0)
        halo = 0.65 * fast_blur(wet, 1.7 * s) + 0.35 * fast_blur(wet, 5.0 * s)
        img = F32(128.0) - F32(235.0) * (opd - around) + F32(190.0) * glow + F32(170.0) * np.maximum(halo - wet * F32(0.9), 0.0)
        return F32(16.0) + F32(222.0) * _shoulder((img - F32(16.0)) / F32(222.0))


def _shoulder(x: np.ndarray) -> np.ndarray:
    """Linear in the middle, soft towards black and white."""
    y = x - F32(0.5)
    return F32(0.5) + y / np.sqrt(F32(1.0) + (y * F32(1.75)) ** 2)
