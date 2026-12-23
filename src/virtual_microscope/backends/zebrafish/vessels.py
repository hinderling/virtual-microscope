"""The blood vessels: one closed network that carries the blood cells and is painted as flk1:GFP.

Head, side view (tail to the right). The basilar artery runs along the floor of the
hindbrain. From it a regular series of central arteries rises, arches over and drops into
the primordial hindbrain channel, a vein further out on either side; neighbouring arches
are joined by short links. The midbrain is served by a few wider loops that drain into the
dorsal veins. Trunk: every muscle border has a left and a right segmental vessel between
aorta or vein and the paired dorsal vessel; no two of them take the same course.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit

from virtual_microscope.backends.zebrafish.anatomy import EYE, H, S, W, X0, Y0, Curves, chevron
from virtual_microscope.backends.zebrafish.textures import catmull_rom, sstep, tex, tube_distance

# gfp atlas channels: three depth planes, autofluorescence, then (segmental id, height) for the near and the far side
G_NEAR, G_MID, G_FAR, G_AUTO, ISV_ID, ISV_F = range(6)
Z_SIDE = 26.0        # um: depth of the side planes; a vessel in between is shared by two planes
STEP = 0.7           # spacing of the points along a vessel, world units


@dataclass
class Vessel:
    """One blood vessel: centre line with radius, depth, brightness and place in the circuit."""

    name: str
    pts: np.ndarray          # (n, 3) x, y, radius; evenly spaced
    zs: np.ndarray           # (n,) depth along the vessel, um
    speed: float             # mean flow, world units / s (0 = no blood cells)
    pulse: float             # 0 steady ... 1 strongly pulsatile
    amp: float = 0.8         # GFP brightness (0 = flow lane only, not painted)
    isv: int = -1
    next: tuple = ()         # names of downstream vessels
    weight: float = 1.0      # share of the flow entering from upstream
    source: tuple = ()       # (parent vessel, chance that a cell passing the mouth turns in)
    fade: tuple = (0.0, 0.0) # dimming of the two ends where they pass over a vessel in another plane
    span: tuple = (0.0, 1.0) # segmental vessels: height covered, from 0 (aorta) to 1 (dorsal vessel)

    @property
    def z(self) -> float:
        return float(self.zs.mean())


# ── Courses ──────────────────────────────────────────────────────────────────

def _drift(rng, n: int, wave: float) -> np.ndarray:
    """Smooth random curve of unit size with bumps about ``wave`` world units long."""
    sig = wave / (2.6 * STEP)
    pad = int(3 * sig) + 1
    a = cv2.GaussianBlur(rng.standard_normal((1, n + 2 * pad)).astype(np.float32), (0, 0), sig)[0, pad:pad + n]
    return a.astype(np.float64) * np.sqrt(2.0 * np.sqrt(np.pi) * sig)


def _relax(p: np.ndarray, sig: float) -> np.ndarray:
    """Round off every bend tighter than about ``sig`` world units; both ends stay where they are."""
    m = min(len(p) - 1, int(4 * sig / STEP) + 1)
    q = np.vstack([2 * p[0] - p[m:0:-1], p, 2 * p[-1] - p[-2:-m - 2:-1]]).astype(np.float32)
    return cv2.GaussianBlur(q, (1, 0), 0.01, sigmaY=sig / STEP)[m:m + len(p)].astype(np.float64)


def _even(p: np.ndarray) -> np.ndarray:
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
    s = np.linspace(0.0, d[-1], max(6, int(np.ceil(d[-1] / STEP)) + 1))
    return np.column_stack([np.interp(s, d, p[:, k]) for k in range(p.shape[1])])


def course(rng, ctrl, sway=0.5, wave=11.0, calibre=0.16, soft=1.6) -> np.ndarray:
    """Soft tube through control points: no corners, slow sideways sway, calibre that changes along the way."""
    p = _even(catmull_rom(np.asarray(ctrl, float), 10))
    p = _even(_relax(p, soft))
    n = len(p)
    s = np.arange(n) * STEP
    hold = np.clip(np.minimum(s, s[::-1]) / 6.0, 0.0, 1.0)
    hold = hold * hold * (3 - 2 * hold)
    d = np.gradient(p[:, :2], axis=0)
    d /= np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9
    off = sway * hold * _drift(rng, n, wave)
    p[:, 0] -= d[:, 1] * off
    p[:, 1] += d[:, 0] * off
    p[:, 2] *= (1.0 + calibre * _drift(rng, n, 9.0)).clip(0.62, 1.5)
    return _even(_relax(p, 0.8) if sway else p)


# ── Network ──────────────────────────────────────────────────────────────────

class _Network:
    """Collects vessels and answers where one already painted runs, so that the next can start on it."""

    def __init__(self, rng, c: Curves, som: np.ndarray):
        self.rng, self.c, self.som = rng, c, som
        self.out: list[Vessel] = []
        self.by_name: dict[str, Vessel] = {}

    def add(self, name, ctrl, z=0.0, speed=0.0, pulse=0.2, amp=0.7, nxt=(), weight=1.0, source=(), isv=-1, fade=(0.0, 0.0), span=(0.0, 1.0), flip=False, **shape):
        """``z`` is one depth or a list of depths spread evenly along the vessel. ``flip`` reverses the flow."""
        p = course(self.rng, ctrl, **shape)
        zz = np.atleast_1d(np.asarray(z, float))
        zs = np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, len(zz)), zz) if len(zz) > 1 else np.full(len(p), zz[0])
        if flip:
            p, zs, fade, span = p[::-1], zs[::-1], fade[::-1], span[::-1]
        v = Vessel(name, p, zs, speed, pulse, amp, isv, tuple(nxt), weight, source, tuple(fade), tuple(span))
        self.out.append(v)
        self.by_name[name] = v
        return v

    def on(self, name, f) -> np.ndarray:
        """(x, y) at fraction ``f`` of a vessel."""
        p = self.by_name[name].pts
        return p[int(round(f * (len(p) - 1))), :2]

    def depth(self, name, f) -> float:
        z = self.by_name[name].zs
        return float(z[int(round(f * (len(z) - 1)))])

    def link(self, a, fa, b, fb, r, bow=0.0, amp=0.4, **kw):
        """Short connection between two vessels that leaves and arrives at a wide angle."""
        p, q = self.on(a, fa), self.on(b, fb)
        n = np.array([-(q - p)[1], (q - p)[0]])
        return self.add(f"{a}-{b}{len(self.out)}", [[*p, 1.15 * r], [*(p + 0.33 * (q - p) + bow * n), 0.9 * r], [*(p + 0.70 * (q - p) + 0.8 * bow * n), 0.9 * r], [*q, 1.15 * r]],
                        z=(self.depth(a, fa), self.depth(b, fb)), amp=amp, sway=0.3, **kw)


def _trunk(g: _Network):
    """Aorta and vein. The tail end of the artery bends round into the vein."""
    rng, c = g.rng, g.c
    x = np.linspace(236, 820, 74)
    art = np.column_stack([x, c.at("aorta", x), np.interp(x, [236, 560, 820], [2.5, 2.2, 1.35])])
    tail_y = c.at("vein", 820)
    loop = [[832, c.at("aorta", 832) + 0.3, 1.2], [839, c.at("aorta", 836) + 1.7, 1.15], [834, tail_y + 0.4, 1.3], [820, tail_y, 1.6]]
    root = [[203, 246.0, 1.2], [214, 246.6, 1.5], [225, 247.0, 2.0]]
    g.add("aorta", np.vstack([root, art, loop]), 4.0, 62.0, 0.85, 1.0, ("vein",), sway=0.25, wave=30, calibre=0.05, soft=1.0, fade=(1.0, 0))
    x = np.linspace(820, 259, 74)
    ven = np.column_stack([x, c.at("vein", x), np.interp(x, [259, 560, 640, 820], [3.1, 2.8, 2.5, 1.6])])
    g.add("vein", np.vstack([ven, [[252.5, c.at("vein", 252) + 1.6, 3.15], [248.4, 263.5, 3.25]]]), 0.0, 40.0, 0.28, 0.72, ("ccv",), sway=0.30, wave=24, calibre=0.10, soft=1.0)
    # Duct over the front of the yolk back to the atrium
    g.add("ccv", [[248.4, 263.5, 3.25], [247, 270, 3.6], [249.5, 278, 4.0], [253.5, 288, 3.8], [252, 296, 3.5], [249, 301, 3.2]], 10.0, 34.0, 0.35, 0.56, ("heart",), calibre=0.09)
    g.add("heart", [[249, 301, 2.8], [232, 301, 2.8], [220, 306, 2.4], [208, 309, 2.4], [203, 299, 1.9], [199, 291, 1.5]], 16.0, 0.0, 1.0, 0.0,
          ("arch3", "arch4", "arch5", "arch6"), sway=0.0, calibre=0.0)


def _gills_and_jaw(g: _Network):
    # Gill arch arteries into the paired roots of the aorta; the front one feeds the head
    ends = ((206, 246.2), (212, 246.5), (220, 246.8), (229, 247.2))
    for k, share in zip(range(4), (1.2, 1.0, 1.0, 0.8)):
        x = 186 + 9.5 * k
        g.add(f"arch{3 + k}", [[199, 291, 1.4], [x - 4, 287 - 1.3 * k, 1.05], [x + 5, 276, 1.0], [x + 9, 262, 0.95], [x + 12 - 2.4 * k, 251, 1.1], [*ends[k], 1.3]],
              20.0 - 7 * k, 44.0, 0.9, g.rng.uniform(0.44, 0.66), ("ica",) if k == 0 else ("aorta",), share, sway=0.7, fade=(0.3, 0.5))
    g.add("jaw", [[*g.on("arch3", 0.24), 0.8], [170, 288, 0.7], [150, 283.5, 0.6], [132, 278, 0.55], [118, 271, 0.5], [114, 264.5, 0.45], [123, 262.5, 0.5], [140, 267, 0.6], [160, 266, 0.7], [174, 257, 0.8]],
          12.0, 14.0, 0.4, 0.34, ("phs",), source=("arch3", 0.12), sway=1.1, calibre=0.24, soft=3.0)
    g.add("fin", [[250, 262, 0.8], [262, 257, 0.65], [280, 250, 0.55], [297, 247.5, 0.5], [303, 252, 0.45], [292, 260, 0.5], [272, 266, 0.6], [259, 268.5, 0.65], [249, 268, 0.7]], 40.0, amp=0.26, sway=0.7, calibre=0.22)


def _brain(g: _Network):
    """Basilar artery, hindbrain channels, central arteries, midbrain loops and dorsal veins, left and right."""
    rng, c = g.rng, g.c
    n = lambda s: rng.normal(0, s)
    g.add("ica", [[206, 246.2, 1.4], [194, 247.5, 1.3], [181, 250, 1.2], [169, 246, 1.15], [163.5, 235, 1.1], [161.5, 224, 1.05], [156.5, 214.5, 1.0]], 6.0, 36.0, 0.7, 0.62, ("pcs",), sway=0.6)
    # around the front of the eye and back below it
    g.add("pcs", [[156.5, 214.5, 1.0], [148.5, 210, 0.9], [138, 208.5, 0.9], [126, 212, 0.8], [117.5, 221, 0.75], [116.5, 234, 0.7], [122, 248, 0.75], [134, 259, 0.85], [150, 265.5, 1.0], [168, 260, 1.3]],
          22.0, 26.0, 0.4, 0.48, ("phs",), sway=1.3, wave=16, calibre=0.2)
    # Basilar artery on the brain floor, last bit curving down into the vein behind the ear
    g.add("bca", [[*g.on("ica", 0.80), 0.9], [164.5, 222.5, 1.0], [172, 220.5, 1.1], [184, 223.5, 1.1], [198, 226.5, 1.15], [212, 228.5, 1.1], [226, 229, 1.0], [240, 228.5, 0.9], [251, 230, 0.8], [258, 235, 0.75], [260.5, 243, 0.8], [258, c.at("vein", 258) - 1.5, 0.9]],
          (6, 1, 0, 0, 0, 0, 0, 6, 2), 30.0, 0.5, 0.60, ("vein",), source=("ica", 0.5), sway=0.5, wave=20, fade=(0.5, 0.8))
    g.add("phs", [[168, 260, 1.4], [178, 252.5, 1.6], [190, 243.5, 1.6], [204, 239.5, 1.6], [220, 239, 1.7], [236, 241.5, 2.0], [244, 246, 2.2], [247.5, 253, 2.4], [248, 260.5, 2.6]], 14.0, 32.0, 0.25, 0.50, ("ccv",), sway=0.6, wave=18, fade=(0, 1.0))
    for side, tag in ((1.0, ""), (-1.0, "f")):
        near = side > 0
        shift = 0.0 if near else rng.uniform(-3.0, -1.5)       # the far half shows up displaced
        dim = 1.0 if near else 0.72
        lift = 0.0 if near else 1.5
        g.add("phbc" + tag, [[191.5 + shift, 231.5, 1.15], [201 + shift, 233.5 + lift, 1.2], [213 + shift, 235 + lift, 1.25], [226 + shift, 236.5 + lift, 1.3], [237 + shift, 241.5 + lift, 1.5]],
              side * 15.0, 28.0 if near else 0.0, 0.25, 0.52 * dim, ("phs",), sway=0.8, wave=18, fade=(0, 0.4))
        # Central arteries: one arch per hindbrain segment
        xs = 188.0 + 8.6 * np.arange(7) + shift + rng.normal(0, 1.3, 7)
        for k, xb in enumerate(xs):
            fb = np.clip((xb - 161.0) / 100.0, 0.02, 0.86)
            base = g.on("bca", fb * 0.9)
            foot = g.on("phbc" + tag, np.clip((xb + 5.0 - 191.5 - shift) / 46.0, 0.03, 0.95) if k else 0.06)
            top = np.interp(xb, [188, 215, 242], [203.0, 204.0, 209.5]) + n(1.9)
            r, sgn = rng.uniform(0.44, 0.72), (1.0 if foot[0] >= base[0] else -1.0)
            # both legs bulge outwards, so that even a narrow arch has a round top
            wide = max(rng.uniform(0.8, 3.0), 1.9 - 0.5 * abs(foot[0] - base[0]))
            up, dn = base[0] - sgn * wide + n(0.4), foot[0] + sgn * wide + n(0.4)
            g.add(f"cta{tag}{k}", [[*base, 1.15 * r], [0.5 * (base[0] + up) + n(0.4), base[1] - 8.0, r], [up, 0.42 * base[1] + 0.58 * top, 0.95 * r],
                                   [0.80 * up + 0.20 * dn, top + 0.6 + n(0.5), 0.9 * r], [0.20 * up + 0.80 * dn, top + 0.6 + n(0.7), 0.9 * r],
                                   [dn, 0.58 * top + 0.42 * foot[1], 0.95 * r], [0.5 * (foot[0] + dn) + n(0.4), foot[1] - 8.0, r], [*foot, 1.2 * r]],
                  (0, side * 5, side * 11, side * 16, side * 18, side * 18, side * 16, side * 15), (19.0 if k in (1, 3, 5) else 0.0) if near else 0.0, 0.3, rng.uniform(0.30, 0.56) * dim, ("phbc",), source=("bca", 0.25),
                  sway=0.7, wave=11, calibre=0.22, soft=1.5, fade=(0.3, 0.3))
        # Links between neighbours, at uneven heights; now and then one is missing
        for k in range(6):
            if rng.random() < 0.80:
                g.link(f"cta{tag}{k}", rng.uniform(0.56, 0.74), f"cta{tag}{k + 1}", rng.uniform(0.24, 0.44), rng.uniform(0.40, 0.58), rng.uniform(-0.28, 0.28), rng.uniform(0.24, 0.46) * dim)
        # Dorsal veins: one over the midbrain, one down the mid- and hindbrain border
        g.add("dlv" + tag, [[*g.on("pcs", 0.27), 0.6], [131.5 + shift, 204.5, 0.7], [147 + shift, 196.5, 0.85], [166 + shift, 192.5, 0.95], [186 + shift, 192.5, 1.1], [206 + shift, 194.5, 1.1], [226 + shift, 198.5, 0.95], [242, 203.5, 0.85], [254, 210.5, 0.85]],
              side * 8.0, amp=(0.52 if near else 0.0), sway=0.9, wave=20, calibre=0.18)
        g.add("mcev" + tag, [[*g.on("dlv", 0.46), 1.1], [193 + shift + n(0.8), 201, 1.1], [190.5 + shift + n(0.8), 211, 1.15], [187.5 + shift, 221, 1.15], [187.8 + shift, 227.5, 1.15], [191.5 + shift, 231.5, 1.15]],
              side * np.array([8.0, 18.0, 22.0, 19.0, 16.0, 15.0]), amp=0.54 * dim, sway=0.8, wave=14)
        # Midbrain: few, wide loops from the brain floor to the veins
        r = lambda: rng.uniform(0.50, 0.78)
        amp = lambda: rng.uniform(0.32, 0.52) * dim
        z3 = side * np.array([3.0, 14.0, 15.0, 9.0])
        g.add("mida" + tag, [[*g.on("pcs", 0.06), 0.8], [157.5 + shift + n(1.5), 207, r()], [159 + shift + n(1.5), 201, r()], [*g.on("dlv", 0.27 + n(0.02)), 0.8]], z3, amp=amp(), fade=(0.6, 0.2), sway=0.9, wave=13, calibre=0.2, soft=2.4)
        g.add("midb" + tag, [[*g.on("bca", 0.17), 0.8], [175.5 + shift + n(1.2), 212, r()], [171.5 + shift + n(1.5), 203.5, r()], [*g.on("dlv", 0.40 + n(0.02)), 0.8]], z3, amp=amp(), sway=1.1, wave=13, calibre=0.2, soft=2.4)
        g.link("midb" + tag, 0.55, "mcev" + tag, 0.40 + n(0.05), r() * 0.9, rng.uniform(0.06, 0.20) * rng.choice([-1, 1]), amp())
        g.add("midc" + tag, [[*g.on("mida" + tag, 0.52), 0.7], [150 + shift, 206.5 + n(1.2), r()], [140 + shift, 204 + n(1.2), r()], [*g.on("dlv", 0.10), 0.65]], z3[::-1], amp=amp(), sway=0.9, wave=13, calibre=0.2, soft=2.4)
        g.link("mida" + tag, 0.66, "midb" + tag, 0.42, r() * 0.8, rng.uniform(-0.25, 0.25), amp() * 0.85)
    for f0, f1 in ((0.20, 0.74), (0.36, 0.66)):           # floor of the mouth
        g.link("jaw", f0 + n(0.03), "jaw", f1 + n(0.03), rng.uniform(0.38, 0.5), rng.uniform(-0.2, 0.2), rng.uniform(0.2, 0.3))
    # One blind sprout: this network is still growing
    p = g.on("cta4", 0.5)
    g.add("sprout", [[*p, 0.5], [p[0] + 1.5, p[1] - 3.0, 0.4], [p[0] + 3.6, p[1] - 5.0, 0.22]], g.depth("cta4", 0.5), amp=0.34, sway=0.1)


def _eye(g: _Network):
    """Superficial ring and hyaloid vessels: a loose, lopsided net over the eyeball, not a wheel."""
    rng = g.rng
    ex, ey, rx, ry = EYE
    g.add("eye", [[*g.on("ica", 0.80), 0.7], [166.5, 227.5, 0.7], [172.5, 233, 0.7], [174, 243, 0.65], [171.5, 251, 0.7], [170, 259, 0.9]], 28.0, 16.0, 0.3, 0.34, ("phs",), source=("ica", 0.18), sway=0.6)
    ph = rng.uniform(0, 6.28, 4)
    cx, cy = ex + rng.uniform(-2.0, 2.0), ey + rng.uniform(-1.5, 1.5)

    def ring(th):
        r = 0.43 * (1.0 + 0.24 * np.cos(th + ph[0]) + 0.17 * np.cos(2 * th + ph[1]) + 0.09 * np.cos(3 * th + ph[2]))
        return np.array([cx + rx * r * np.cos(th), cy + ry * r * np.sin(th)])

    # the inner ring in unequal arcs of different width and brightness
    cuts = np.sort(rng.uniform(0, 6.28) + np.cumsum(rng.uniform(1.3, 2.3, 4)))
    for i in range(4):
        t0, t1 = cuts[i], (cuts[i + 1] if i < 3 else cuts[0] + 2 * np.pi)
        if t1 - t0 < 0.4:
            continue
        r = rng.uniform(0.42, 0.72)
        g.add(f"ring{i}", [[*ring(t), r] for t in np.linspace(t0, t1, max(4, int(4 * (t1 - t0))))], 22.0, amp=rng.uniform(0.20, 0.42), sway=0.7, wave=12, calibre=0.25, soft=2.0)
    # the rim: over the top from the front vein to the carotid, below it the front vein itself
    th = np.linspace(-2.95, -0.52, 8)
    line = [[ex + 1.04 * rx * np.cos(t), ey + 1.03 * ry * np.sin(t) + rng.normal(0, 0.5), rng.uniform(0.4, 0.6)] for t in th[1:-1]]
    g.add("rim", [[*g.on("pcs", 0.40), 0.6], *line, [*g.on("ica", 0.86), 0.65]], (22, 20, 20, 16), amp=rng.uniform(0.24, 0.36), sway=0.8, wave=14, calibre=0.24)
    around = np.vstack([g.by_name["rim"].pts[:, :2], g.by_name["pcs"].pts[:, :2], g.by_name["eye"].pts[:, :2]])

    def rim(th):
        """Nearest vessel in that direction, just outside the eyeball."""
        away = np.abs(np.angle(np.exp(1j * (np.arctan2((around[:, 1] - ey) / ry, (around[:, 0] - ex) / rx) - th))))
        return around[int(np.argmin(away))]

    # three large feeding vessels at uneven angles, each bending on its way to the rim, two of them forked
    for i, t in enumerate((-1.75 + rng.normal(0, 0.22), 2.95 + rng.normal(0, 0.25), 0.95 + rng.normal(0, 0.25))):
        bend, r = rng.choice([-1, 1]) * rng.uniform(0.22, 0.55), rng.uniform(0.55, 0.8)
        at = lambda f, b=0.0: [ex + rx * f * np.cos(t + b), ey + ry * f * np.sin(t + b)]
        g.add(f"radial{i}", [[*ring(t), r], [*at(0.60, 0.5 * bend), 0.95 * r], [*at(0.80, bend), r], [*rim(t + 1.1 * bend), 1.1 * r]], (22, 28, 30, 24), amp=rng.uniform(0.28, 0.42), sway=0.7, wave=12)
        if i != 1:
            f = rng.uniform(0.35, 0.6)
            p = g.on(f"radial{i}", f)
            g.add(f"eyefork{i}", [[*p, 0.55], [*at(0.80, bend - np.sign(bend) * 0.45), 0.5], [*rim(t + bend - np.sign(bend) * 0.85), 0.55]], 28.0, amp=rng.uniform(0.20, 0.32), sway=0.5, wave=10)
    # deep hyaloid branches cup the lens from behind
    for i in range(3):
        t = rng.uniform(0, 6.28)
        g.add(f"hyaloid{i}", [[*ring(t), 0.5], *([cx + 0.24 * rx * np.cos(t + b), cy + 0.24 * ry * np.sin(t + b), 0.42] for b in (0.7, 1.7)), [*ring(t + rng.uniform(2.2, 2.9)), 0.45]], (18, 6, 18), amp=rng.uniform(0.16, 0.28), sway=0.6, wave=10)


def _segmentals(g: _Network) -> int:
    """Paired segmental vessels and the two dorsal vessels they feed. Returns the number of segmental slots."""
    rng, c = g.rng, g.c
    for far in (False, True):
        x = np.r_[np.arange(272, 836, 9.0), 836.0]
        y = c.at("dlav", x) + (1.6 if far else 0.0) + np.interp(x, np.arange(250, 850, 17.0), rng.normal(0, 0.75, len(np.arange(250, 850, 17.0))))
        line = np.vstack([[[*g.on("dlv", 1.0), 0.85], [261, c.at("dlav", 261) - 1.6, 0.85]], np.column_stack([x, y, np.interp(x, [258, 836], [0.88, 0.6])])])
        turn = [[842, 0.5 * (y[-1] + c.at("vein", 836)), 0.65], [834, c.at("vein", 828) - 0.6, 0.75], [824, c.at("vein", 820), 0.85]]
        g.add("dlavf" if far else "dlav", np.vstack([line, turn]), (-8,) + (-22,) * 24 if far else (8,) + (21,) * 24, 0.0 if far else 12.0, 0.25, 0.34 if far else 0.56, ("vein",), sway=0.45, wave=12, calibre=0.24, soft=1.4, fade=(0, 0.6))
    dlav = {False: g.by_name["dlav"].pts, True: g.by_name["dlavf"].pts}
    n_isv, borders = 0, g.som[(g.som > 252) & (g.som < 822)]
    for j, xs in enumerate(borders):
        size = np.interp(xs, [252, 822], [1.0, 0.55])
        for far in (False, True):
            dx = (-3.0 + rng.normal(0, 2.4) if far else rng.normal(0, 1.1)) * size
            arterial = rng.random() < 0.5
            slot = 2 * j + int(far)
            line = dlav[far]
            up, down = c.at("axis", xs) - c.at("dorsal", xs), c.at("belly", xs) - c.at("axis", xs)
            # an artery leaves the roof of the aorta; a vein runs past the aorta down to the cardinal vein
            y0 = c.at("aorta", xs) - 1.7 * size if arterial else c.at("vein", xs) - 0.8 * size
            head = line[int(np.argmin(np.abs(line[:, 0] - (xs + dx + chevron(-up * 0.8, up, down)))[: len(line) - 30]))]
            bend, lean, r = rng.uniform(0.62, 1.12), rng.normal(0, 1.5) * size, rng.uniform(0.52, 0.98) * (0.55 + 0.45 * size)
            ctrl = []
            for f in np.linspace(0, 1, 7):
                y = y0 + (head[1] - y0) * f
                x = xs + dx + bend * chevron(y - c.at("axis", xs), up, down) + lean * np.sin(np.pi * f)
                w = np.clip((f - 0.72) / 0.28, 0, 1)
                ctrl.append([x + (head[0] - x) * w * w * (3 - 2 * w), y, r * (1.18 if f in (0.0, 1.0) else 1.0)])
            amp = rng.uniform(0.24, 0.40) if far else rng.uniform(0.46, 0.78)
            z = -Z_SIDE if far else Z_SIDE
            v = g.add(f"isv{j}{'f' if far else 'n'}", ctrl, z, rng.uniform(13, 22), 0.45, amp, ("dlav",) if arterial else ("vein",), 0.10,
                      ("aorta", 0.035) if arterial else ("dlav", 0.35), slot, fade=(0.75, 0.0),
                      flip=not arterial, sway=0.8 * size, wave=10, calibre=0.2, soft=1.8)
            n_isv = max(n_isv, slot + 1)
            # Half of them fork just below the dorsal vessel
            if rng.random() < 0.5:
                f = rng.uniform(0.70, 0.86)
                p = v.pts[int((f if arterial else 1 - f) * (len(v.pts) - 1))]
                to = line[int(np.argmin(np.abs(line[:, 0] - (p[0] + rng.choice([-1, 1]) * rng.uniform(4.0, 8.5) * size))))]
                g.add(f"fork{slot}", [[p[0], p[1], 0.8 * r], [0.45 * p[0] + 0.55 * to[0], 0.62 * p[1] + 0.38 * to[1], 0.65 * r], [to[0], to[1], 0.85 * r]], z, amp=0.85 * amp, isv=slot, fade=(0.6, 0.0),
                      span=(f, 1.0), sway=0.2, soft=1.4)
    # Here and there the dorsal vessel is doubled
    for i in range(9):
        far = rng.random() < 0.4
        line = dlav[far]
        k, m = int(rng.integers(8, len(line) - 90)), int(rng.integers(12, 30))
        a, b, h = line[k], line[k + m], rng.choice([-1.0, 1.0]) * rng.uniform(1.6, 2.8)
        g.add(f"loop{i}", [[a[0], a[1], 0.6], [a[0] + 0.25 * (b[0] - a[0]), a[1] + 0.8 * h, 0.5], [a[0] + 0.7 * (b[0] - a[0]), b[1] + h, 0.5], [b[0], b[1], 0.6]], -22.0 if far else 21.0, amp=0.26 if far else 0.42, sway=0.2, soft=1.3)
    return n_isv


def _tail_plexus(g: _Network):
    """A braided net below the vein that is still being pruned."""
    rng, c = g.rng, g.c
    nodes, x = [], 574.0
    while x < 762:
        gap = c.at("belly", x) - c.at("vein", x)
        nodes.append([[x + rng.normal(0, 1.2), c.at("vein", x) + gap * f + rng.normal(0, 0.3 + 0.9 * f)] for f in (0.0, 0.52, 0.95)])
        x += rng.uniform(7.5, 12.5)
    for k in range(3):                  # it runs out at either end
        for node in (nodes[k], nodes[-1 - k]):
            for row in (1, 2):
                node[row][1] = node[0][1] + (node[row][1] - node[0][1]) * (0.25 + 0.25 * k)
    wide = lambda: rng.uniform(0.55, 1.10)
    channel = [[g.by_name["vein"].pts[:, :2]], [], []]
    for row in (1, 2):                  # two uneven channels run along it, here and there interrupted
        run = []
        for k, node in enumerate(nodes):
            run.append([*node[row], wide()])
            if k == len(nodes) - 1 or (len(run) > 3 and rng.random() < 0.18):
                run = [[*nodes[k - len(run) + 1][row - 1], 0.9]] + run + [[*nodes[min(k + 1, len(nodes) - 1)][row - 1], 0.9]]
                channel[row].append(g.add(f"cvp{len(g.out)}", run, amp=0.6, sway=0.5, calibre=0.2, soft=1.9).pts[:, :2])
                run = []
    channel = [np.vstack(q) for q in channel]
    meet = lambda row, p: channel[row][int(np.argmin(np.hypot(*(channel[row] - p).T)))]
    for a, b in zip(nodes[:-1], nodes[1:]):          # and are tied to each other and to the vein
        for i, k in ((0, 1), (1, 2), (2, 1), (1, 0)):
            if rng.random() < 0.45:
                (px, py), (qx, qy), r = meet(i, a[i]), meet(k, b[k]), wide()
                g.add(f"cvp{len(g.out)}", [[px, py, 1.2 * r], [0.7 * px + 0.3 * qx, 0.5 * (py + qy) + rng.normal(0, 0.6), 0.8 * r], [0.3 * px + 0.7 * qx, 0.35 * py + 0.65 * qy, 0.8 * r], [qx, qy, 1.2 * r]],
                      amp=0.6, sway=0.0, calibre=0.0, soft=0.8)
    # Flow channels through that net: each runs forward along a row, then rises into the vein
    for q, (row, last) in enumerate(((1, 2), (1, 9), (2, 5), (2, 11))):
        first = min(len(nodes) - 1, last + int(rng.integers(5, 9)))
        path = [[*nodes[first][0], 0.9]] + [[*nodes[i][row], 1.0] for i in range(first - 1, last, -1)] + [[*nodes[last][1], 1.0], [*nodes[last - 1][0], 0.9]]
        g.add(f"cvp_lane{q}", path, 0.0, 15.0, 0.2, 0.0, ("vein",), 0.05, ("vein", 0.05), sway=0.0, calibre=0.0)


def _yolk_basket(g: _Network):
    """Subintestinal vessels: a few compartments of very different size draped over the yolk."""
    rng, c = g.rng, g.c
    hang = lambda x: np.sin(np.pi * np.clip((x - 256) / 206, 0, 1)) ** 0.75
    xs = 268.0 + np.cumsum(np.r_[0.0, rng.uniform(17, 38, 6)] * 176.0 / 165.0)
    upper = [[254, 280.5, 1.0]] + [[x, 283.0 + 3.4 * hang(x) + rng.normal(0, 2.0), rng.uniform(0.65, 1.0)] for x in np.arange(268, 462, 15.0)]
    # fed by an artery that leaves the aorta behind the swim bladder and crosses the gut
    feed = [[478, c.at("aorta", 478) + 1.4, 0.9], [481, 254, 0.8], [479, 264, 0.75], [472, 274, 0.75], [466, 281, 0.8]]
    g.add("siv", feed + upper[::-1], (6, 14, 24, 24, 22, 16), 11.0, 0.2, 0.46, ("ccv",), 0.2, ("aorta", 0.03), sway=1.3, wave=15, calibre=0.24, soft=2.2, fade=(0.6, 0.3))
    # lower edge: scallops that hang between the points where the cross vessels arrive
    low = [[xs[0], 286.0, 0.8]]
    depth = [283 + (24 + rng.normal(0, 4.5)) * hang(x) for x in xs]
    for i in range(len(xs) - 1):
        low.append([xs[i] + 0.5 * (xs[i + 1] - xs[i]), 0.5 * (depth[i] + depth[i + 1]) + rng.uniform(1.0, 4.0) * hang(xs[i]), rng.uniform(0.6, 0.95)])
        low.append([xs[i + 1], depth[i + 1], rng.uniform(0.65, 0.95)])
    low[-1][1] = 285.5
    g.add("siv2", low[::-1], 24.0, 9.0, 0.2, 0.44, ("siv",), 0.1, ("siv", 0.30), sway=1.0, wave=15, calibre=0.24, soft=2.4)
    siv, edge = g.by_name["siv"].pts, g.by_name["siv2"].pts
    pick = lambda p, x: p[int(np.argmin(np.abs(p[:, 0] - x) + 1e3 * (p[:, 1] < 278)))]
    for i, x in enumerate(xs[1:-1]):
        if rng.random() < 0.15:
            continue
        a, b = pick(siv, x + rng.uniform(-11, 11)), pick(edge, x + rng.normal(0, 2.0))
        r, side = rng.uniform(0.42, 0.72), rng.choice([-1, 1]) * rng.uniform(3, 9)
        v = g.add(f"cross{i}", [[a[0], a[1], 1.2 * r], [a[0] + 0.3 * (b[0] - a[0]) + 0.6 * side, a[1] + 0.32 * (b[1] - a[1]), r], [a[0] + 0.7 * (b[0] - a[0]) - 0.25 * side, a[1] + 0.68 * (b[1] - a[1]), r], [b[0], b[1], 1.2 * r]],
                  26.0, amp=rng.uniform(0.26, 0.46), sway=0.8, wave=11, calibre=0.24, soft=2.2)
        if rng.random() < 0.45:
            p, q = v.pts[len(v.pts) // 2], pick(edge, x + rng.choice([-1, 1]) * rng.uniform(8, 13))
            g.add(f"twig{i}", [[p[0], p[1], 0.5], [0.5 * (p[0] + q[0]), 0.6 * p[1] + 0.4 * q[1], 0.42], [q[0], q[1], 0.5]], 26.0, amp=rng.uniform(0.2, 0.34), sway=0.4, soft=2.0)
    # the basket on the far side of the yolk is only a shadow
    g.add("sivf", [[262, 286, 0.7], [290, 296 + rng.normal(0, 2), 0.7], [325, 303 + rng.normal(0, 2), 0.7], [365, 299 + rng.normal(0, 2), 0.7], [405, 291, 0.65], [440, 286, 0.6]], -26.0, amp=0.16, sway=1.2, wave=18)


def make_vessels(rng: np.random.Generator, c: Curves, som: np.ndarray) -> tuple[list[Vessel], int]:
    """Closed circuit: heart - gill arches - aorta - tail loop, segmentals and head - veins - heart."""
    g = _Network(rng, c, som)
    _trunk(g)
    _gills_and_jaw(g)
    _brain(g)
    _eye(g)
    n_isv = _segmentals(g)
    _tail_plexus(g)
    _yolk_basket(g)
    return g.out, n_isv


# ── Painting ─────────────────────────────────────────────────────────────────

ONE_TUBE = {"aorta": "vein", "vein": "ccv", "dlv": "dlav", "ica": "pcs"}     # end to end: painted without a seam
WALL = 0.42          # thickness of the glowing wall, world units (about 2 um)


@njit(cache=True, nogil=True, error_model="numpy")
def _paint_vessel(planes, q, along, rad, zs, amps, seed, length, fade0, fade1, isv, span0, span1, ids, fine, cloud, x0, y0, x1, y1):
    """Hollow endothelial tube, shared between the depth planes it lies in.

    Where vessels of one plane meet, the brighter wall wins instead of adding up, so a
    junction is no brighter than its branches. Large vessels show a dim lumen between two
    bright lines; capillaries are thinner than their walls and look solid.
    """
    n = rad.shape[0]
    for iy in range(y0, y1):
        for ix in range(x0, x1):
            d = q[iy, ix]
            if d < 1.0:
                a = along[iy, ix]
                k = min(int(a * (n - 1)), n - 2)
                t = a * (n - 1) - k
                r = rad[k] * (1 - t) + rad[k + 1] * t
                z = zs[k] * (1 - t) + zs[k + 1] * t
                amp = amps[k] * (1 - t) + amps[k + 1] * t
                reach = 2.2 + 1.2 * r
                inner = max(0.0, 1.0 - WALL / r)
                shell = np.sqrt(1.0 - d * d)
                if d < inner:
                    shell -= 0.93 * np.sqrt(inner * inner - d * d)
                s = a * length
                # some cells make more GFP than their neighbours
                tone = 1.0 + 0.30 / max(1.0, r) * tex(cloud, s * 1.2 + seed * 57.0, seed * 31.0) + 0.13 * tex(cloud, ix * 1.1 + seed * 91.0, iy * 1.1) + 0.06 * tex(fine, ix * 0.8, iy * 0.8)
                val = amp * shell * r ** 0.45 * max(tone, 0.35)
                val *= (1.0 - fade0 * sstep(reach, 0.3 * reach, s)) * (1.0 - fade1 * sstep(reach, 0.3 * reach, length - s))
                side = min(1.0, abs(z) / 26.0)
                p = 0 if z > 0.0 else 2
                if isv >= 0:
                    val = max(val - 0.9 * planes[1, iy, ix], 0.2 * val)      # in front of a trunk vessel it adds little
                    if val > planes[p, iy, ix] and ids[p, iy, ix] >= 0.0:
                        ids[p, iy, ix] = isv + 1
                        ids[p + 1, iy, ix] = span0 + (span1 - span0) * a
                elif side > 0.5 and val > 0.05:
                    ids[p, iy, ix] = -1.0                 # stays when a segmental next to it is missing
                planes[p, iy, ix] = max(planes[p, iy, ix], val * side)
                planes[1, iy, ix] = max(planes[1, iy, ix], val * (1.0 - side))
            q[iy, ix] = 1e9


@njit(cache=True, nogil=True, error_model="numpy")
def _paint_nucleus(planes, x, y, z, ca, sa, long, wide, amp):
    """The cell body around a nucleus: a long lens-shaped swelling that bulges out of the wall."""
    side = min(1.0, abs(z) / 26.0)
    p = 0 if z > 0.0 else 2
    e = int((long + 0.6) * S)
    jx, jy = int((x - X0) * S), int((y - Y0) * S)
    for iy in range(max(0, jy - e), min(planes.shape[1], jy + e + 1)):
        for ix in range(max(0, jx - e), min(planes.shape[2], jx + e + 1)):
            dx, dy = X0 + ix / S - x, Y0 + iy / S - y
            u, v = (dx * ca + dy * sa) / long, (-dx * sa + dy * ca) / wide
            f = 1.0 - u * u - v * v
            if f > 0.0:
                f = amp * f * (0.4 + 0.6 * f)
                for m, part in ((p, side), (1, 1.0 - side)):      # crowded nuclei saturate
                    planes[m, iy, ix] += f * part * max(0.0, 1.0 - planes[m, iy, ix] / 1.3)


def paint_network(p, vessels, seed_rng) -> tuple[np.ndarray, np.ndarray]:
    """Paint all vessels -> (near, mid, far) planes and the (id, height) maps of near and far segmentals."""
    t = p.t
    planes, ids = np.zeros((3, H, W), np.float32), np.zeros((4, H, W), np.float32)
    # The plexus is one connected cavity with pillars of tissue in it, so its tubes are merged first
    lo, hi, plexus = [W, H], [0, 0], [v for v in vessels if v.name.startswith("cvp") and v.amp > 0.0]
    for v in plexus:
        b = tube_distance(p._q, p._along, np.ascontiguousarray(v.pts), X0, Y0, S)
        lo, hi = [min(lo[0], b[0]), min(lo[1], b[1])], [max(hi[0], b[2]), max(hi[1], b[3])]
    if plexus:
        _paint_vessel(planes, p._q, p._along, np.full(2, 1.0), np.zeros(2), np.full(2, 0.58), 1.0, 1.0, 0.0, 0.0, -1, 0.0, 1.0, ids, t["fine"], t["cloud"], *lo, *hi)
    by_name = {v.name: v for v in vessels}
    for k, v in enumerate(vessels):
        if v.amp <= 0.0 or v.name in ONE_TUBE.values() or v.name.startswith("cvp"):
            continue
        pts, zs, amps, fade = v.pts, v.zs, np.full(len(v.pts), v.amp), v.fade
        w = v
        while w.name in ONE_TUBE:
            w = by_name[ONE_TUBE[w.name]]
            pts, zs, fade = np.vstack([pts, w.pts[1:]]), np.r_[zs, w.zs[1:]], (fade[0], w.fade[1])
            amps = np.r_[amps, np.full(len(w.pts) - 1, w.amp)]
        if w is not v:
            pts[:, 2], zs, amps = (cv2.blur(q, (1, k)).ravel() for q, k in ((pts[:, 2], 15), (zs, 15), (amps, 61)))
        pts = np.ascontiguousarray(pts)
        length = float(np.hypot(*np.diff(pts[:, :2], axis=0).T).sum())
        box = tube_distance(p._q, p._along, pts, X0, Y0, S)
        _paint_vessel(planes, p._q, p._along, pts[:, 2].copy(), np.ascontiguousarray(zs), amps, float(k + 1), length, *map(float, fade), v.isv, *map(float, v.span),
                      ids, t["fine"], t["cloud"], *box)
        # nuclei at irregular intervals; wide vessels are paved with more of them
        s = seed_rng.gamma(2.0, 3.5)
        gap = 13.0 / max(1.0, pts[:, 2].mean() ** 0.8)
        while s < length - 1.5:
            i = min(int(s / length * (len(pts) - 1)), len(pts) - 2)
            d = pts[i + 1, :2] - pts[i, :2]
            d /= np.hypot(*d) + 1e-9
            r = pts[i, 2]
            off = seed_rng.choice([-1, 1]) * r * (0.62 if r < 1.2 else seed_rng.uniform(0.0, 0.92))
            _paint_nucleus(planes, pts[i, 0] - d[1] * off, pts[i, 1] + d[0] * off, float(zs[i]), d[0], d[1],
                           seed_rng.uniform(1.5, 2.8), seed_rng.uniform(0.50, 0.80), amps[i] * seed_rng.uniform(0.25, 0.70) * (1.25 if r < 1.2 else 0.8))
            s += 2.0 + seed_rng.gamma(2.2, gap / 2.2)
    # A margin around each segmental, so that a retracting vessel leaves nothing behind
    k3 = np.ones((3, 3), np.uint8)
    for q in (0, 2):
        for _ in range(3):
            wide, empty = cv2.dilate(np.maximum(ids[q], 0), k3), ids[q] == 0
            ids[q + 1] = np.where(empty, cv2.dilate(ids[q + 1], k3), ids[q + 1])
            ids[q] = np.where(empty, wide, ids[q])
        ids[q] = np.maximum(ids[q], 0)
    return planes, ids
