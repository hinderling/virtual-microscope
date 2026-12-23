"""Cell debris: lysate of laser-ablated cells and dead cells torn loose by a scratch.

Every particle is a small body with an optical path, a height above the coverslip and a
finite life.  Out of the focal plane it becomes wider, softer and fainter while its
integrated optical path is conserved, so rising debris dissolves into soft discs.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from virtual_microscope.backends.cleavage_furrow.tissue import _outline

MAX_ACTIVE_LASER_DEBRIS = 480
FADE_POWER = 1.25          # opacity = (1 - age / lifetime) ** FADE_POWER
DEFOCUS_PX = 0.62          # blur radius (world px) per um of defocus
CHROMATIN_GAIN = 1.7       # decondensed DNA of lysed nuclei binds DAPI strongly
GLINT = 2.3               # refracted light at the centre of an intact dead cell
LEAK_TAU = 75.0            # steps in which dead cells lose their contents and refractility
DETACH_RATE = 1.8 / 90.0   # loss of dead cells that still stick to the plastic (per step)

# kind: (peak optical path, profile power, rim, absorption, scatter); a low power is a flat
# sheet, 0.5 a sphere, 2 a soft body.  Intact dead cells are refractile: on top of this they get
# a highlight ``GLINT`` that fades as their membrane leaks.
_OPTICS = {
    "ghost": (0.13, 0.40, 0.11, 0.03, 0.10),       # empty hull with a crumpled margin and some contents
    "bleb": (0.85, 0.50, 0.00, 0.08, 0.60),
    "granule": (0.42, 0.60, 0.00, 0.12, 0.40),
    "dead": (0.95, 0.55, 0.00, 0.02, 0.10),        # intact, rounded
    "leaky": (0.34, 0.45, 0.06, 0.05, 0.12),       # membrane broken: dull and granular
    "shred": (0.40, 0.35, 0.18, 0.08, 0.45),
    "grain": (0.34, 0.60, 0.00, 0.10, 0.12),
    "flake": (0.07, 0.30, 0.07, 0.02, 0.05),       # scrap of a membrane or of the matrix
    "strand": (0.00, 1.00, 0.00, 0.00, 0.00),      # rolled-up strip of the sheet: only its lumps
}


def _base(source, kind, x, y, r, rng, **extra) -> dict:
    form = rng.normal(0.0, 1.0, 8) * np.repeat([0.10, 0.07, 0.05, 0.04], 2)
    item = {
        "source": source, "kind": kind, "x": float(x), "y": float(y), "x0": float(x), "y0": float(y),
        "vx": 0.0, "vy": 0.0, "drift_bias": (0.0, 0.0), "z_float": 0.5, "vz": 0.25,
        "rot": float(rng.uniform(0.0, 2.0 * math.pi)), "vrot": float(rng.uniform(-0.07, 0.07)),
        "r": float(r), "form": form, "jitter_sigma": 0.35, "has_dapi": False, "age": 0.0,
        "lifetime": 34.0, "alpha": 1.0, "dense": float(rng.uniform(0.75, 1.2)),
    }
    item.update(extra)
    return item


def _lumps(rng, intact: bool) -> np.ndarray:
    """Blebs and contents of a dead cell.

    Columns: angle, distance and size (relative to the radius), optical path, highlight.
    """
    n = int(rng.integers(12, 30))
    grains = np.column_stack([
        rng.uniform(0.0, 2.0 * math.pi, n), 0.88 * np.sqrt(rng.uniform(0.0, 1.0, n)),
        np.clip(rng.lognormal(math.log(0.075), 0.55, n), 0.03, 0.34), rng.uniform(-0.12, 0.34, n), rng.uniform(0.0, 0.12, n)])
    m = int(rng.integers(1, 6)) if intact else int(rng.integers(0, 3))
    side = rng.uniform(0.0, 2.0 * math.pi)              # blebs prefer one side
    blebs = np.column_stack([
        side + rng.normal(0.0, 1.1, m), rng.uniform(0.75, 1.10, m), rng.uniform(0.20, 0.52, m),
        rng.uniform(0.25, 0.60, m), rng.uniform(0.15, 0.60, m)])
    return np.vstack([grains, blebs])


def _clot(rng) -> np.ndarray:
    """Lumps of unequal size stuck together."""
    m = int(rng.integers(1, 6))
    return np.column_stack([
        rng.uniform(0.0, 2.0 * math.pi, m), rng.uniform(0.6, 2.2, m), rng.uniform(0.25, 0.95, m),
        rng.uniform(0.15, 0.55, m), rng.uniform(0.0, 0.25, m)])


def _strip(rng) -> np.ndarray:
    """A curled strand, thicker in some places than in others."""
    m = 34
    u = np.linspace(-1.0, 1.0, m)
    bend = rng.normal(0.0, 1.3) * u + rng.normal(0.0, 1.0) * np.sin(2.6 * u + rng.uniform(0.0, 6.28)) + 0.4 * np.sin(7.0 * u + rng.uniform(0.0, 6.28))
    x, y = np.cumsum(np.cos(bend)), np.cumsum(np.sin(bend))
    x, y = (x - x.mean()) * 2.0 / m, (y - y.mean()) * 2.0 / m
    thick = 0.055 * rng.uniform(0.7, 1.5) * (1.0 - 0.75 * u * u) * np.exp(0.5 * np.sin(5.0 * u + rng.uniform(0.0, 6.28)))
    return np.column_stack([np.arctan2(y, x), np.hypot(x, y), thick + 0.015, 0.30 * (0.6 + 0.4 * np.sin(9.0 * u + rng.uniform(0.0, 6.28))),
                            np.full(m, 0.05)])


def corpse(slot: int, x: float, y: float, r_cell: float, created_time: float, rng) -> dict:
    """A dying cell that is being squeezed out of the sheet; it follows cell ``slot`` until it is free."""
    return _base(
        "shed", "dead", x, y, r_cell * rng.uniform(0.34, 0.46), rng, host=int(slot), alpha=0.0, lumps=_lumps(rng, True),
        form=rng.normal(0.0, 1.0, 8) * np.repeat([0.055, 0.030, 0.016, 0.010], 2), intact=float(rng.uniform(0.8, 1.0)),
        leak=float(rng.lognormal(0.0, 0.5)) / LEAK_TAU, z_float=1.2, vz=float(rng.uniform(0.3, 0.6)),
        lifetime=float(rng.uniform(45.0, 70.0)), jitter_sigma=0.22, created_time=float(created_time),
        has_dapi=True, dapi_val=float(rng.uniform(90.0, 140.0)), drift_bias=tuple(rng.normal(0.0, 0.28, 2)))


def lysate(
    centers: list[tuple[float, float]], mask: np.ndarray, event_id: int, created_time: float, seed: int,
) -> list[dict]:
    """Membrane ghosts, blebs, granules and chromatin released by laser-lysed cells."""
    if not centers:
        return []
    rng = np.random.default_rng(int(seed) + 31337 + event_id * 7919)
    h, w = mask.shape
    mid = np.mean(centers, axis=0)
    ang, mag = rng.uniform(0.0, 2.0 * math.pi), rng.uniform(0.24, 0.42)
    flow = (float(mag * math.cos(ang)), float(mag * math.sin(ang)))     # convection of the medium
    dense = len(centers) > 28
    if len(centers) > 48:
        centers = [centers[int(i)] for i in np.linspace(0, len(centers) - 1, 48).round()]
    lit = np.column_stack(np.nonzero(mask)[::-1]).astype(float)

    def _place(ax, ay, spread):
        for _ in range(6):
            x = float(np.clip(ax + rng.normal(0.0, spread), 1.0, w - 2.0))
            y = float(np.clip(ay + rng.normal(0.0, spread), 1.0, h - 2.0))
            if mask[int(round(y)), int(round(x))]:
                return x, y
        # Cells at the rim may be centred outside the beam: use the nearest illuminated spot
        k = int(np.argmin((lit[:, 0] - ax) ** 2 + (lit[:, 1] - ay) ** 2))
        return float(lit[k, 0]), float(lit[k, 1])

    def _add(kind, x, y, r, z, vz, kick, jitter, life, **extra):
        d = np.array([x, y]) - mid
        u = d / max(float(np.hypot(*d)), 1.0)
        rec = kick * rng.uniform(0.24, 0.72)
        v = u * rec + 0.72 * np.array(flow) + rng.normal(0.0, 0.34, 2)
        return _base(
            "laser", kind, x, y, r, rng, event_id=event_id, created_time=float(created_time), drift_bias=flow,
            vx=float(v[0]), vy=float(v[1]), z_float=float(rng.uniform(*z)), vz=float(rng.uniform(*vz)),
            jitter_sigma=float(rng.uniform(*jitter)), lifetime=float(rng.uniform(*life)), **extra)

    items = []
    for ax, ay in centers:
        for k in range(1 if dense or rng.random() > 0.42 else 2):
            x, y = _place(ax, ay, 3.4 if k == 0 else 7.2)
            r = rng.uniform(5.4, 10.6) if k == 0 else rng.uniform(4.0, 6.6)
            m = int(rng.integers(7, 16))
            rest = np.column_stack([
                rng.uniform(0.0, 6.28, m), 0.9 * np.sqrt(rng.uniform(0.0, 1.0, m)), rng.uniform(0.05, 0.20, m) * rng.uniform(0.5, 1.6),
                rng.uniform(0.10, 0.50, m), rng.uniform(0.0, 0.2, m)])
            items.append(_add("ghost", x, y, r, (0.2, 0.78), (0.19, 0.32), 0.9, (0.24, 0.38), (28.0, 41.0), lumps=rest,
                              form=rng.normal(0.0, 1.0, 8) * np.repeat([0.11, 0.06, 0.05, 0.035], 2)))
        for _ in range(1 if dense else int(rng.integers(1, 4))):
            x, y = _place(ax, ay, 7.0)
            items.append(_add("bleb", x, y, rng.uniform(1.6, 3.8), (0.28, 0.96), (0.23, 0.37), 1.2, (0.32, 0.48), (31.0, 44.0)))
        cx, cy = _place(ax, ay, 5.8)
        for _ in range(2 if dense else int(rng.integers(3, 7))):
            x, y = _place(cx, cy, 4.8)
            items.append(_add("granule", x, y, rng.uniform(0.8, 2.0), (0.24, 0.88), (0.20, 0.35), 1.1, (0.36, 0.54), (24.0, 36.0)))
        for _ in range(1 if dense or rng.random() > 0.45 else 2):
            x, y = _place(ax, ay, 4.5)
            blobs = [(float(rng.normal(0.0, 2.0)), float(rng.normal(0.0, 2.0)), float(rng.uniform(0.48, 0.92)))
                     for _ in range(int(rng.integers(2, 4)))]
            items.append(_add("chromatin", x, y, rng.uniform(2.0, 4.0), (0.25, 0.9), (0.22, 0.37), 1.0, (0.30, 0.46),
                              (23.0, 34.0), sub_blobs=blobs, has_dapi=True, dapi_val=float(rng.uniform(68.0, 118.0))))
    return items


def scrapings(sites: np.ndarray, r_cell: float, created_time: float, seed: int) -> list[dict]:
    """Rounded dead cells and shreds that rinsing left in a scratch, near the given torn-out ``sites``."""
    rng = np.random.default_rng(int(seed) + 92927)
    items = []
    n = len(sites)
    if n == 0:
        return items
    for k in rng.permutation(n)[: max(2, int(round(0.13 * n)))]:
        x, y = sites[k] + rng.normal(0.0, 0.35 * r_cell, 2)
        for q in range(int(rng.choice([1, 1, 1, 1, 1, 2, 3]))):       # dead cells often clump
            r = r_cell * float(np.clip(rng.lognormal(-1.22, 0.30), 0.15, 0.52))
            intact = bool(rng.random() < 0.6)
            items.append(_base(
                "scratch", "dead" if intact else "leaky", x, y, r, rng, stuck=True,
                form=rng.normal(0.0, 1.0, 8) * np.repeat([0.055, 0.030, 0.016, 0.010], 2),
                intact=float(rng.uniform(0.45, 1.0)) if intact else 0.0, leak=float(rng.lognormal(0.0, 0.5)) / LEAK_TAU,
                z_float=float(rng.choice([rng.uniform(0.2, 1.6), rng.uniform(1.6, 6.0)])),
                vz=float(rng.uniform(0.15, 0.3)), lifetime=float(rng.uniform(40.0, 70.0)), jitter_sigma=0.3,
                created_time=float(created_time), has_dapi=bool(q == 0 and rng.random() < 0.6),
                dapi_val=float(rng.uniform(60.0, 130.0)), dense=float(rng.uniform(0.75, 1.15)), lumps=_lumps(rng, intact)))
            a = rng.uniform(0.0, 2.0 * math.pi)
            gap = rng.uniform(1.0, 2.4) * r
            x, y = x + gap * math.cos(a), y + gap * math.sin(a)
    # Fragments of every size: many grains, some pale flakes, clots and twisted strips of the sheet
    for k in rng.integers(0, n, int(1.2 * n)):
        x, y = sites[k] + rng.normal(0.0, 0.75 * r_cell, 2)
        kind = str(rng.choice(["grain", "flake", "shred", "strand"], p=[0.73, 0.03, 0.17, 0.07]))
        r = {"grain": 0.030 * rng.lognormal(0.0, 0.45), "flake": rng.uniform(0.09, 0.27),
             "shred": rng.uniform(0.05, 0.12), "strand": rng.uniform(0.25, 0.75)}[kind]
        extra = {"shred": lambda: _clot(rng), "strand": lambda: _strip(rng)}.get(kind)
        rough = {"flake": 1.2, "strand": 0.0}.get(kind, 1.0)
        items.append(_base(
            "scratch", kind, x, y, r_cell * r, rng, stuck=True,
            form=rng.normal(0.0, 1.0, 8) * np.repeat([0.12, 0.06, 0.05, 0.04], 2) * rough,
            z_float=float(rng.uniform(-0.4, 1.4)), lifetime=float(rng.uniform(25.0, 60.0)), jitter_sigma=0.25,
            created_time=float(created_time), **({"lumps": extra()} if extra else {})))
    return items


def step(items: list[dict], dt: float, rng: np.random.Generator, width: float, height: float) -> list[dict]:
    """Lift, drift, Brownian motion and fading; returns the surviving particles."""
    if dt <= 0.0:
        return items
    root = math.sqrt(dt)
    damp = math.exp(-0.18 * dt)
    kept = []
    for d in items:
        if "leak" in d:         # crawled under and pushed about, dead cells leak faster
            d["intact"] *= math.exp(-dt * d["leak"] * (1.0 if d.get("stuck") else 2.0))
        if d.get("host", -1) >= 0:      # still part of the sheet, moved along by its owner
            kept.append(d)
            continue
        if d.get("stuck"):
            # Tethered to the plastic: it only sways about its attachment
            a = math.exp(-dt / 12.0)
            q = 0.25 * math.sqrt(1.0 - a * a)
            d["x"] = d["x0"] + a * (d["x"] - d["x0"]) + q * float(rng.standard_normal())
            d["y"] = d["y0"] + a * (d["y"] - d["y0"]) + q * float(rng.standard_normal())
            if rng.random() < DETACH_RATE * dt:
                d["stuck"] = False
            kept.append(d)
            continue
        age = d["age"] + dt
        alpha = max(0.0, 1.0 - age / d["lifetime"]) ** FADE_POWER
        if alpha < 0.012:
            continue
        ease = 1.0 if d["source"] == "laser" else min(1.0, age / 6.0)
        d["z_float"] = max(0.15, d["z_float"] + ease * d["vz"] * dt + max(-0.02 * dt, 0.03 * root * float(rng.standard_normal())))
        s = d["jitter_sigma"]
        bx, by = d["drift_bias"]
        d["vx"] = d["vx"] * damp + bx * (1.0 - damp) + 0.34 * s * root * float(rng.standard_normal())
        d["vy"] = d["vy"] * damp + by * (1.0 - damp) + 0.34 * s * root * float(rng.standard_normal())
        d["x"] += d["vx"] * dt
        d["y"] += d["vy"] * dt
        if not (-24.0 < d["x"] < width + 24.0 and -24.0 < d["y"] < height + 24.0):
            continue
        d["rot"] += d["vrot"] * dt
        d["age"], d["alpha"] = age, alpha
        kept.append(d)
    return kept


# ── Rendering ────────────────────────────────────────────────────────────────

@njit(cache=True, fastmath=True)
def _stamp(out, cx, cy, a, c, s, form, wide, power, amp):
    """Add irregular blobs ``amp * (1 - rho^2) ** power`` to the layers of ``out``."""
    H, W = out.shape[1:]
    for k in range(cx.shape[0]):
        big = a[k] * wide[k] * 1.45
        x0, x1 = max(0, int(cx[k] - big)), min(W, int(cx[k] + big) + 2)
        y0, y1 = max(0, int(cy[k] - big)), min(H, int(cy[k] + big) + 2)
        inv = 1.0 / (a[k] * wide[k])
        for y in range(y0, y1):
            dy = y + 0.5 - cy[k]
            for x in range(x0, x1):
                dx = x + 0.5 - cx[k]
                d = math.sqrt(dx * dx + dy * dy) + 1e-6
                ux = (dx * c[k] + dy * s[k]) / d
                uy = (-dx * s[k] + dy * c[k]) / d
                q = d * inv / max(1.0 + _outline(ux, uy, form, k), 0.35)
                if q < 1.0:
                    z = (1.0 - q * q) ** power[k]
                    for m in range(out.shape[0]):
                        out[m, y, x] += amp[k, m] * z


def _blobs(cx, cy, a, rot, form, blur, power, amp, out) -> None:
    """Stamp bodies of radius ``a`` (output px) blurred by ``blur`` px."""
    cx, cy, a, rot, blur, power = (np.asarray(v, float) for v in (cx, cy, a, rot, blur, power))
    a_px = np.maximum(a, 0.6)
    wide = np.sqrt(1.0 + (1.7 * np.hypot(blur, 0.5) / a_px) ** 2)
    soft = np.clip(1.6 * blur / a_px, 0.0, 1.8)
    # Defocus conserves the integrated optical path: a cap (1 - q^2)^p holds 1 / (p + 1)
    gain = (a / a_px) ** 2 / wide ** 2 * (power + soft + 1.0) / (power + 1.0)
    amp = np.asarray(amp, float).reshape(len(a), -1) * gain[:, None]
    _stamp(out, cx, cy, a_px, np.cos(rot), np.sin(rot), np.ascontiguousarray(form, float), wide, power + soft, amp)


def add_debris(items: list[dict], out: np.ndarray, ox: float, oy: float, scale: float, focus: float = 0.0) -> None:
    """Add optical path, absorption and scatter of all particles to ``out`` (3 x H x W)."""
    rows = []
    for d in items:
        spec = _OPTICS.get(d["kind"])
        if spec is None:
            continue
        intact = d.get("intact", 0.0)
        if "leak" in d:
            spec = [a + intact * (b - a) for a, b in zip(_OPTICS["leaky"], _OPTICS["dead"])]
        opd, power, rim, absorb, scat = spec
        w = d["alpha"] * d["dense"]
        blur = DEFOCUS_PX * max(0.0, abs(d["z_float"] - focus) - 0.6) * scale
        base = ((d["x"] - ox) * scale, (d["y"] - oy) * scale, d["r"] * scale, d["rot"], blur)
        rows.append((*base, power, d["form"], w * opd, w * absorb, w * scat))
        if opd == 0.0:
            rows.pop()
        if rim > 0.0:      # crumpled margin: a slightly smaller, inverted sheet on a thicker one
            rows.append((*base[:2], 1.08 * base[2], *base[3:], power, d["form"], w * rim, 0.0, w * rim))
            rows.append((*base[:2], 0.86 * base[2], *base[3:], power, d["form"], -w * rim, 0.0, -w * rim))
        if intact > 0.0:   # the cell acts as a small ball lens
            rows.append((base[0] - 0.10 * base[2], base[1] - 0.06 * base[2], 0.92 * base[2], *base[3:], 1.5, d["form"],
                         0.0, 0.0, w * GLINT * intact))
        for t, far, size, amp, glint in d.get("lumps", ()):
            t = t + d["rot"]
            rows.append((base[0] + far * base[2] * math.cos(t), base[1] + far * base[2] * math.sin(t),
                         size * base[2], t, blur, 0.7, d["form"], amp * w, 0.02 * w, (0.05 + glint * (0.2 + intact)) * w))
    if rows:
        cx, cy, a, rot, blur, power, form, o, b, s = zip(*rows)
        _blobs(cx, cy, a, rot, np.array(form), blur, power, np.column_stack([o, b, s]), out)


def add_debris_dna(items: list[dict], out: np.ndarray, ox: float, oy: float, scale: float, focus: float = 0.0) -> None:
    """Add DAPI signal of chromatin fragments and pyknotic nuclei to ``out`` (1 x H x W)."""
    rows = []
    for d in items:
        if not d["has_dapi"]:
            continue
        blur = DEFOCUS_PX * max(0.0, abs(d["z_float"] - focus) - 0.6) * scale
        c, s = math.cos(d["rot"]), math.sin(d["rot"])
        for bx, by, g in d.get("sub_blobs") or [(0.0, 0.0, 1.0)]:
            r = d["r"] * (0.62 if d["kind"] == "chromatin" else 0.5)
            rows.append(((d["x"] + bx * c - by * s - ox) * scale, (d["y"] + bx * s + by * c - oy) * scale,
                         r * scale, d["rot"], blur, 0.6, d["form"], CHROMATIN_GAIN * d["alpha"] * g * d["dapi_val"]))
    if rows:
        cx, cy, a, rot, blur, power, form, v = zip(*rows)
        _blobs(cx, cy, a, rot, np.array(form), blur, power, np.array(v), out)


def _render_laser_debris_phase(
    laser_items: list[dict], h: int, w: int, scale: float, bare: np.ndarray | None = None,
) -> np.ndarray:
    """Optical path (rad) of floating laser debris on the world grid, optionally weighted by ``bare``."""
    out = np.zeros((3, h, w), np.float32)
    add_debris(laser_items, out, 0.0, 0.0, float(scale))
    return out[0] if bare is None else out[0] * bare
