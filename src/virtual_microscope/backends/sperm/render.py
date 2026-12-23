"""Camera images of the preparation: negative phase contrast, Hoechst/DAPI, and optical path.

One state drives all channels.  Each visible structure is sampled into points that carry the
optical path (or the DNA) of a small volume; :mod:`.optics` supplies what the objective makes of
such a point at its depth.  See there for why nothing is painted or blurred by hand.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.sperm import physics as ph
from virtual_microscope.backends.sperm import specimen as sp
from virtual_microscope.backends.sperm.optics import blur_index, kernels, splat, splat_blurred, z_index

# Contrast per um^3 of dense material (condensed chromatin, axoneme), background = 1.
_DENSITY = 1.75
# Sampling per magnification: head points, tail points.
_SAMPLES = {10: (40, 60), 20: (130, 110), 40: (420, 170), 100: (900, 240)}
# Depth levels are dithered from point to point.  The sequence must not resonate with the golden
# angle of the head sampling, or the levels sort into star-shaped sectors.
_DITH = 0.7548776662466927
_FAR_Z = 3.0      # um from focus beyond which fringes are broad


@njit(cache=True, nogil=True, inline="always")
def _step(a: float, b: float, x: float) -> float:
    t = (x - a) / (b - a)
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return t * t * (3.0 - 2.0 * t)


@njit(cache=True, nogil=True)
def _tail_mass(s: float, length: float, bead: float) -> float:
    """Dense cross-section (um^2) of the flagellum at arc length ``s`` (um)."""
    mid = 0.205 * length                       # mitochondrial sheath
    end = length - 4.5                         # the thin end piece starts here
    t = s / length
    principal = 0.265 - 0.175 * t
    a = 1.0 / (1.0 + math.exp((s - mid) / 0.16))
    sheath = 0.50 * (1.0 + 0.05 * math.sin(9.0 * s + bead) + 0.05 * math.sin(3.7 * s + 2.0 * bead))
    area = principal + (sheath - principal) * a
    if s < 0.7:
        area *= 0.55 + 0.45 * (s / 0.7)        # slender neck
    if s > end:
        area *= max(0.0, 1.0 - 0.75 * (s - end) / 1.2) if s < end + 1.2 else 0.25
        if s > length - 1.0:
            area *= max(0.0, length - s)
    return area


@njit(cache=True, nogil=True)
def draw_sperm(img, low, low_div, table, radius, near, S, P, M, pts, vel, disc,
               n_tail, ox, oy, scale, period, focus, near_z, far_z, shutter, dna: bool) -> None:
    """Add all sperm in view.  ``dna`` draws the stained nucleus instead of the optical path."""
    h, w = img.shape
    n_disc = disc.shape[0]
    m = np.empty((3, 3))
    margin = 14.0
    fw, fh = w / scale, h / scale
    for i in range(S.shape[0]):
        cx, cy = S[i, ph.SX] - ox, S[i, ph.SY] - oy
        if period > 0.0:
            # The slide is periodic far outside the view: take the copy nearest to the image centre.
            cx -= period * round((cx - 0.5 * fw) / period)
            cy -= period * round((cy - 0.5 * fh) / period)
        reach = P[i, ph.PTL] + P[i, ph.PHL] + margin
        if cx < -reach or cy < -reach or cx > fw + reach or cy > fh + reach:
            continue
        sx, sy = cx - S[i, ph.SX], cy - S[i, ph.SY]
        ph.rotation(S[i, ph.STH], S[i, ph.SPI], S[i, ph.SRO], m)

        # ── Head: a flat paddle of condensed chromatin under a thin acrosomal cap ──
        hl, hw = 0.5 * P[i, ph.PHL], 0.5 * P[i, ph.PHW]
        if (cx > -hl - margin and cy > -hl - margin and cx < fw + hl + margin
                and cy < fh + hl + margin and M[i, sp.MHEAD] > 0.0):
            hv = math.hypot(vel[i, 1, 0], vel[i, 1, 1]) * shutter * 0.29
            # Points overlap (no lattice); seen from the side the 0.9 um thickness adds its own width.
            tilt = math.sqrt(max(1.0 - m[2, 2] * m[2, 2], 0.0))
            area = math.pi * hl * hw / n_disc
            round_off = 0.45 * area + hv * hv
            twin = M[i, sp.MTWIN] == 1.0            # two heads on one midpiece
            for copy in range(2 if twin else 1):
                lean = (0.42 if copy == 0 else -0.55) if twin else 0.0
                shift = (0.75 if copy == 0 else -0.80) * hw if twin else 0.0
                ct, st = math.cos(lean), math.sin(lean)
                for q in range(n_disc):
                    a, b = disc[q, 0], disc[q, 1]
                    rho2 = a * a + b * b
                    ang = math.atan2(b, a)
                    lump = 1.0 + rho2 * (M[i, sp.MC2] * math.cos(2.0 * ang + M[i, sp.MP2])
                                         + M[i, sp.MC3] * math.cos(3.0 * ang + M[i, sp.MP3]))
                    back = min(a, 0.0) ** 2
                    u = hl * a * lump
                    # Outline: a blunt oval, drawn in towards the implantation of the tail.
                    blunt = math.sqrt(1.0 + (0.50 if a > 0.0 else 0.22) * a * a)
                    narrow = 1.0 + M[i, sp.MTAPER] * a - M[i, sp.MBASE] * back
                    v = hw * (b * narrow * blunt * lump + M[i, sp.MSKEW] * (a * a - 0.4))
                    thick = 0.92 * (1.0 - rho2) ** 0.30 if rho2 < 1.0 else 0.0
                    if dna:
                        # DNA fills almost the whole head; only the very rim and the cap tip lack it.
                        mass = thick * (1.0 - _step(0.80, 0.98, rho2)) * M[i, sp.MDAPI]
                        mass *= 1.0 - 0.30 * _step(0.35, 0.85, a)
                        mass *= 1.0 + 0.10 * math.sin(5.1 * a + 3.0 * b + M[i, sp.MP2])
                    else:
                        cap = _step(0.02, 0.16, a)
                        mass = thick * (1.08 + (M[i, sp.MACRO] - 1.08) * cap)
                        # Apical ridge, and the faint line where the cap ends.
                        mass *= 1.0 + 0.38 * _step(0.62, 0.90, rho2) * _step(0.25, 0.7, a)
                        mass *= 1.0 - 0.13 * math.exp(-((a - 0.06 + 0.12 * b * b + 0.03 * math.sin(4.0 * b + M[i, sp.MP3])) / 0.085) ** 2)
                    for va, vb, vr in ((sp.MV1A, sp.MV1B, sp.MV1R), (sp.MV2A, sp.MV2B, sp.MV2R)):
                        r = M[i, vr]
                        if r > 0.0:
                            d2 = (a - M[i, va]) ** 2 + (b - M[i, vb]) ** 2
                            mass *= 1.0 - 0.55 * math.exp(-d2 / (r * r))
                    u, v = ct * u - st * v, st * u + ct * v + shift
                    x = cx + m[0, 0] * u + m[0, 1] * v
                    y = cy + m[1, 0] * u + m[1, 1] * v
                    z = S[i, ph.SZ] + m[2, 0] * u + m[2, 1] * v - focus
                    if not near_z <= abs(z) < far_z:
                        continue
                    dith = (q * _DITH) % 1.0
                    iz = z_index(z, dith)
                    # In profile the head is a wedge: about 1 um thick behind, thin at the cap.
                    side = tilt * (0.27 - 0.09 * a)
                    splat_blurred(img, low, low_div, x * scale - 0.5, y * scale - 0.5,
                                  mass * area * M[i, sp.MHEAD] * (1.0 if dna else _DENSITY),
                                  math.sqrt(round_off + side * side), table[iz], radius[iz], near[iz])
        if dna or M[i, sp.MTAIL] <= 0.0:
            continue

        # ── Flagellum: Catmull-Rom through the 24 nodes ──
        length = P[i, ph.PTL]
        step = length / n_tail
        base = ph.N_HEAD_PTS
        double = M[i, sp.MTWIN] == 2.0
        for q in range(2 * n_tail if double else n_tail):
            second = q >= n_tail
            s = ((q - n_tail if second else q) + 0.5) * step
            f = s / length * (ph.N_NODES - 1)
            k = int(f)
            t = f - k
            k0 = ph.N_HEAD_PTS + (k - 1 if k > 0 else 0)
            k1 = ph.N_HEAD_PTS + k
            k2 = k1 + 1
            k3 = min(k2 + 1, ph.N_PTS - 1)
            t2, t3 = t * t, t * t * t
            c0 = 0.5 * (-t3 + 2.0 * t2 - t)
            c1 = 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0)
            c2 = 0.5 * (-3.0 * t3 + 4.0 * t2 + t)
            c3 = 0.5 * (t3 - t2)
            x = c0 * pts[i, k0, 0] + c1 * pts[i, k1, 0] + c2 * pts[i, k2, 0] + c3 * pts[i, k3, 0] + sx
            y = c0 * pts[i, k0, 1] + c1 * pts[i, k1, 1] + c2 * pts[i, k2, 1] + c3 * pts[i, k3, 1] + sy
            z = c0 * pts[i, k0, 2] + c1 * pts[i, k1, 2] + c2 * pts[i, k2, 2] + c3 * pts[i, k3, 2]
            if second:
                # The spare flagellum of a two-tailed cell: shorter waves, about in antiphase.
                dx, dy, dz = x - pts[i, base, 0] - sx, y - pts[i, base, 1] - sy, z - pts[i, base, 2]
                side = -1.72 * (dx * m[0, 1] + dy * m[1, 1] + dz * m[2, 1]) - 0.10 * s
                x, y, z = x + side * m[0, 1], y + side * m[1, 1], z + side * m[2, 1]
            z -= focus
            if not near_z <= abs(z) < far_z:
                continue
            if x < -margin or y < -margin or x > fw + margin or y > fh + margin:
                continue
            # Motion blur: only the sweep across the filament smears it.
            dx, dy = pts[i, k2, 0] - pts[i, k1, 0], pts[i, k2, 1] - pts[i, k1, 1]
            norm = math.hypot(dx, dy) + 1e-6
            vx = (1.0 - t) * vel[i, k1, 0] + t * vel[i, k2, 0]
            vy = (1.0 - t) * vel[i, k1, 1] + t * vel[i, k2, 1]
            sweep = abs(vx * dy - vy * dx) / norm * shutter * 0.29
            wide = 0.30 if s < 0.205 * length else 0.20
            dith = (q * _DITH) % 1.0
            iz = z_index(z, dith)
            splat_blurred(img, low, low_div, x * scale - 0.5, y * scale - 0.5,
                          _tail_mass(s, length, M[i, sp.MBEAD]) * step * _DENSITY * M[i, sp.MTAIL],
                          math.hypot(wide, sweep), table[iz], radius[iz], near[iz])

        # ── Residual cytoplasm: a soft bead sitting on the midpiece ──
        if M[i, sp.MDROP] >= 0.0:
            f = M[i, sp.MDROP] * (ph.N_NODES - 1)
            k = ph.N_HEAD_PTS + int(f)
            t = f - int(f)
            rad = M[i, sp.MDROPR]
            bx = pts[i, k, 0] + t * (pts[i, k + 1, 0] - pts[i, k, 0]) + sx
            by = pts[i, k, 1] + t * (pts[i, k + 1, 1] - pts[i, k, 1]) + sy
            bz = pts[i, k, 2] + t * (pts[i, k + 1, 2] - pts[i, k, 2]) - focus
            if not near_z <= abs(bz) < far_z:
                continue
            for q in range(24):
                a, r = q * 2.399963, rad * math.sqrt((q + 0.5) / 24.0)
                x = bx + r * (m[0, 0] * math.cos(a) * 1.25 + m[0, 1] * (math.sin(a) + 0.35))
                y = by + r * (m[1, 0] * math.cos(a) * 1.25 + m[1, 1] * (math.sin(a) + 0.35))
                t = 2.0 * math.sqrt(max(rad * rad - r * r, 0.01))
                dith = (q * _DITH) % 1.0
                iz, ib = z_index(bz, dith), blur_index(0.30)
                splat(img, low, low_div, x * scale - 0.5, y * scale - 0.5,
                      0.36 * t * math.pi * rad * rad / 24.0,
                      table[iz, ib], radius[iz, ib], near[iz, ib])


@njit(cache=True, nogil=True)
def draw_bodies(img, low, low_div, table, radius, near, B, dent, cloud, start, time,
                ox, oy, scale, period, focus, near_z, far_z, dna: bool) -> None:
    """Leukocytes (dented by whatever pushes them, granules jiggling), clumps and flocs."""
    h, w = img.shape
    fw, fh = w / scale, h / scale
    nd = ph.N_DENT
    for b in range(B.shape[0]):
        cx, cy = B[b, ph.BX] - ox, B[b, ph.BY] - oy
        if period > 0.0:
            cx -= period * round((cx - 0.5 * fw) / period)
            cy -= period * round((cy - 0.5 * fh) / period)
        rad = B[b, ph.BR]
        reach = rad + 14.0
        if cx < -reach or cy < -reach or cx > fw + reach or cy > fh + reach:
            continue
        ca, sa = math.cos(B[b, ph.BTH]), math.sin(B[b, ph.BTH])
        soft = B[b, ph.BKIND] == ph.BODY_ROUND_CELL
        phase = B[b, ph.BPH]
        for q in range(start[b], start[b + 1]):
            mass = cloud[q, sp.CDNA] if dna else cloud[q, sp.CMASS]
            if mass == 0.0:
                continue
            u, v, z = cloud[q, sp.CX], cloud[q, sp.CY], B[b, ph.BZ] + cloud[q, sp.CZ] - focus
            if not near_z <= abs(z) < far_z:
                continue
            if soft:
                # The outline breathes slowly and gives way under contact.
                rr = math.sqrt(u * u + v * v) / rad
                ang = math.atan2(v, u)
                f = (ang / 6.283185307179586 * nd) % nd
                k = int(f)
                d = dent[b, k % nd] + (f - k) * (dent[b, (k + 1) % nd] - dent[b, k % nd])
                wave = (0.040 * math.sin(2.0 * ang + phase + 0.55 * time)
                        + 0.032 * math.sin(3.0 * ang + 2.0 * phase - 0.41 * time)
                        + 0.018 * math.sin(5.0 * ang - phase + 0.83 * time))
                grow = 1.0 + (wave - d / rad) * rr * rr
                u *= grow
                v *= grow
            wob = cloud[q, sp.CWOB]
            if wob > 0.0:
                fr, p0 = cloud[q, sp.CFRQ], cloud[q, sp.CPHA]
                u += wob * (math.sin(fr * time + p0) + 0.6 * math.sin(2.37 * fr * time + 2.0 * p0)) * 0.7
                v += wob * (math.cos(1.13 * fr * time + 1.7 * p0) + 0.6 * math.sin(1.91 * fr * time + p0)) * 0.7
            x = cx + ca * u - sa * v
            y = cy + sa * u + ca * v
            dith = (q * _DITH) % 1.0
            iz = z_index(z, dith)
            ib = blur_index(cloud[q, sp.CSIG])
            splat(img, low, low_div, x * scale - 0.5, y * scale - 0.5, mass,
                  table[iz, ib], radius[iz, ib], near[iz, ib])


@njit(cache=True, nogil=True)
def draw_particles(img, low, low_div, table, radius, near, Q, ox, oy, scale, period, focus,
                   near_z, far_z) -> None:
    """Suspended granules, refractile droplets and vesicles."""
    h, w = img.shape
    fw, fh = w / scale, h / scale
    for q in range(Q.shape[0]):
        x, y = Q[q, ph.QX] - ox, Q[q, ph.QY] - oy
        if period > 0.0:
            x -= period * round((x - 0.5 * fw) / period)
            y -= period * round((y - 0.5 * fh) / period)
        if x < -12.0 or y < -12.0 or x > fw + 12.0 or y > fh + 12.0:
            continue
        z = Q[q, ph.QZ] - focus
        if not near_z <= abs(z) < far_z:
            continue
        r = Q[q, ph.QR]
        kind = Q[q, ph.QKIND]
        iz = z_index(z, (q * _DITH) % 1.0)
        if kind == 2.0:
            # Vesicle: thin membrane around cytoplasm.
            ib = blur_index(0.16)
            for a in range(26):
                t = a * 0.241660973
                splat(img, low, low_div, (x + r * math.cos(t)) * scale - 0.5,
                      (y + r * math.sin(t)) * scale - 0.5, 0.040 * r,
                      table[iz, ib], radius[iz, ib], near[iz, ib])
            ib = blur_index(0.5 * r)
            splat(img, low, low_div, x * scale - 0.5, y * scale - 0.5, 0.22 * r * r,
                  table[iz, ib], radius[iz, ib], near[iz, ib])
        else:
            ib = blur_index(0.45 * r)
            splat(img, low, low_div, x * scale - 0.5, y * scale - 0.5,
                  (0.8 if kind == 1.0 else 1.1) * 4.19 * r * r * r,
                  table[iz, ib], radius[iz, ib], near[iz, ib])


class SpermRenderer:
    """Turns the state of a :class:`SpermSim` into camera frames (float32, 0-255)."""

    PHASE_BG = 55.0      # dark-medium grey of negative phase contrast
    DAPI_BG = 5.0       # free dye and stray light
    _GAIN = {10: 2.5, 20: 2.4, 40: 2.5, 100: 2.7}

    def __init__(self, seed: int = 42):
        self._rng = np.random.default_rng(int(seed) + 918273)
        self._discs = {k: np.column_stack(sp._disc(v[0])) for k, v in _SAMPLES.items()}
        self._optics_dirt: dict[tuple[int, int], np.ndarray] = {}
        self._dirt_seed = int(seed) + 4711

    # ── What belongs to the microscope, not to the sample ────────────────

    def _illumination(self, shape: tuple[int, int]) -> np.ndarray:
        """Uneven illumination and dust on the camera side: fixed when the stage moves."""
        cached = self._optics_dirt.get(shape)
        if cached is not None:
            return cached
        h, w = shape
        rng = np.random.default_rng(self._dirt_seed)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn, yn = xx / w - 0.5, yy / h - 0.5
        cx, cy = rng.uniform(-0.16, 0.16, 2)
        field = 1.06 - 0.62 * ((xn - cx) ** 2 + 1.15 * (yn - cy) ** 2)
        a = rng.uniform(0, 2 * np.pi)
        field += 0.11 * (xn * np.cos(a) + yn * np.sin(a))
        coarse = cv2.resize(rng.standard_normal((5, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        field += 0.016 * coarse
        # Dust far from the image plane: soft shadows with a pale rim.
        for _ in range(int(rng.integers(6, 11))):
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            r, depth = rng.uniform(5.0, 19.0) * w / 512.0, rng.uniform(0.025, 0.075)
            sq = rng.uniform(0.75, 1.0)
            t = rng.uniform(0, np.pi)
            u = (xx - x) * np.cos(t) + (yy - y) * np.sin(t)
            v = (-(xx - x) * np.sin(t) + (yy - y) * np.cos(t)) / sq
            d = np.hypot(u, v) / r
            field -= depth * (1.0 / (1.0 + np.exp(np.minimum((d - 1.0) * 6.0, 40.0))) - 0.55 * np.exp(-((d - 1.05) / 0.17) ** 2)
                              - 0.35 * np.exp(-(d / 0.35) ** 2))
        self._optics_dirt[shape] = field.astype(np.float32)
        return self._optics_dirt[shape]

    # ── Accumulation ─────────────────────────────────────────────────────

    def _accumulate(self, sim, kind: str, origin, scale: float, shape, shutter: float):
        obj = min(_SAMPLES, key=lambda k: abs(math.log(k / (10.0 * max(scale, 0.1)))))
        # At high magnification whatever is far out of focus has only broad fringes: it is drawn on
        # half the pixels, which costs a quarter.
        if scale < 3.0:
            return (*self._splat_all(sim, kind, obj, origin, scale, shape, shutter, 0.0, 1e9), obj)
        half = ((shape[0] + 1) // 2 + 1, (shape[1] + 1) // 2 + 1)
        img, low, div = self._splat_all(sim, kind, obj, origin, scale, shape, shutter, 0.0, _FAR_Z)
        far, far_low, _ = self._splat_all(sim, kind, obj, origin, 0.5 * scale, half, shutter, _FAR_Z, 1e9, div // 2)
        img += cv2.warpAffine(far, np.float32([[0.5, 0.0, -0.25], [0.0, 0.5, -0.25]]), (shape[1], shape[0]),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        low += far_low[:low.shape[0], :low.shape[1]]
        return img, low, div, obj

    def _splat_all(self, sim, kind: str, obj: int, origin, scale: float, shape, shutter: float,
                   near_z: float, far_z: float, div: int = 0):
        """Everything whose distance from the focal plane is within ``near_z .. far_z``."""
        ks = kernels(kind, obj, scale)
        img = np.zeros(shape, dtype=np.float32)
        div = div or max(2, int(round(2.0 * scale)))
        low = np.zeros((shape[0] // div + 1, shape[1] // div + 1), dtype=np.float32)
        dna = kind == "fluo"
        view = (float(origin[0]), float(origin[1]), float(scale), sim._period, float(sim.focal_plane),
                near_z, far_z)
        optics = (img, low, div, ks.table, ks.radius_px, ks.near_sum)
        t = float(sim._env[ph.ETIME])
        draw_bodies(*optics, sim._bodies, sim._dent, sim._cloud, sim._cloud_start, t, *view, dna)
        if not dna:
            draw_particles(*optics, sim._particles, *view)
        draw_sperm(*optics, sim._S, sim._P, sim._M, sim._pts, sim._vel, self._discs[obj],
                   _SAMPLES[obj][1], *view, float(shutter), dna)
        return img, low, div

    # ── Channels ─────────────────────────────────────────────────────────

    def render_phase_contrast(self, sim, origin, scale: float, shape, shutter: float = 0.005) -> np.ndarray:
        """Negative phase contrast: dense things bright, dark halo, grey field."""
        c, low, div, obj = self._accumulate(sim, "phase", origin, scale, shape, shutter)
        # The wide halo: light the phase ring leaks out of large objects.
        halo = cv2.GaussianBlur(low, (0, 0), 4.6 * scale / div)
        halo *= np.float32((scale / div) ** 2 * 0.85)
        big = cv2.resize(halo, (halo.shape[1] * div, halo.shape[0] * div), interpolation=cv2.INTER_LINEAR)
        c -= big[:shape[0], :shape[1]]
        c *= np.float32(self._GAIN[obj])
        # Bright side saturates slowly, dark side cannot go below no light.
        out = np.where(c > 0.0, 3.3 * (1.0 - np.exp(-np.maximum(c, 0.0) / 3.3)),
                       -0.72 * (1.0 - np.exp(np.minimum(c, 0.0) / 0.72)))
        return (self.PHASE_BG * self._illumination(shape) * (1.0 + out)).astype(np.float32)

    def render_dapi(self, sim, origin, scale: float, shape, shutter: float = 0.005) -> np.ndarray:
        """Hoechst-stained DNA: total light per nucleus is constant, so edge-on heads are brighter."""
        c, _, _, _ = self._accumulate(sim, "fluo", origin, scale, shape, shutter)
        sig = c * np.float32(390.0)
        # Shoulder before full well, and a little haze from everything out of focus.
        sig = 420.0 * (1.0 - np.exp(-sig / 420.0))
        ill = self._illumination(shape)
        return ((self.DAPI_BG + sig) * (0.35 + 0.65 * ill)).astype(np.float32)

    def render_transmitted_fields(self, sim, origin, scale: float, shape):
        """Optical path, absorption and scatter for the rig's own condenser optics."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        c, _, _, _ = self._accumulate(sim, "opd", origin, scale, shape, 0.005)
        opd = 1.5 * (1.0 - np.exp(-c * 0.42 / 1.5))
        return OpticalPathField(
            opd=opd.astype(np.float32),
            absorb=(0.13 * opd).astype(np.float32),
            scatter=(0.62 * opd).astype(np.float32),
            scale=float(scale),
        )
