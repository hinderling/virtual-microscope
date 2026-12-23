"""Ray-traced optics of a 96-well microplate photographed from above.

A photograph of a microplate is mostly refraction: the dark ring in every well is light that the
climbing meniscus bends into the wall, the coloured halo around a well is dye seen through the
polystyrene, and outer wells look different from inner ones because the camera sees their walls.
Drawing those as rings never looks right, so the plate is modelled as a solid (moulded profile with
rounded edges), filled with liquid that has a curved surface, and every camera pixel is followed
through it.

Tracing is done once per view ("bake").  For each pixel it stores how much light arrives without
passing liquid, how much passes liquid and how long the path in the liquid is.  Changing colours
then only needs Beer-Lambert per pixel (see ``photo.py``), which is fast enough for live viewing.

Coordinates are millimetres in the plate frame: origin at the plate centre, x towards column 12,
y towards row H, z up from the light pad.  Well dimensions follow a common flat-bottom plate.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit

PITCH = 9.0
PLATE_W, PLATE_H = 127.76, 85.48
Z_RIM = 14.75       # top of the raised ring around each well
Z_DECK = 14.25      # top of the flat deck between the wells
Z_DECK_LOW = 13.05  # underside of the deck
Z_FLOOR = 3.70      # inside floor of a well
Z_BASE = 2.55       # underside of the well floor
R_TOP, R_FLOOR = 3.43, 3.20      # inner radius at the rim and at the floor (moulding draft)
Z_START = 15.4      # rays start here, just above everything solid

# Resolution of the 2-D distance tables (mm per sample)
_DH = 0.02
_NR, _NZ = 340, 800
_ND = 420

N_PLASTIC = 1.59
AIR, PLASTIC, LIQUID = 0, 1, 2


# ── Moulded shape ────────────────────────────────────────────────────────────


def _signed_distance(solid: np.ndarray, rounding: float) -> np.ndarray:
    """Signed distance (mm, negative inside) of a rasterised profile, with moulded round edges."""
    pad = 40
    m = np.pad(solid.astype(np.uint8), pad, mode="edge")
    out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) - cv2.distanceTransform(m, cv2.DIST_L2, 5)
    out = cv2.GaussianBlur(out, (0, 0), rounding / _DH)
    return (out[pad:-pad, pad:-pad] * _DH).astype(np.float32)


_TABLES: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None


def distance_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Profiles of the solid: around one well (radius, z), upper body and skirt (inset, z)."""
    global _TABLES
    if _TABLES is None:
        z = (np.arange(_NZ, dtype=np.float32) * _DH)[None, :]
        r = (np.arange(_NR, dtype=np.float32) * _DH)[:, None]
        h = np.clip((z - Z_FLOOR) / (Z_RIM - Z_FLOOR), 0.0, 1.0)
        r_in = R_FLOOR + (R_TOP - R_FLOOR) * h
        r_out = 4.06 + 0.20 * h
        cup = (r <= r_out) & (z >= Z_BASE) & (z <= Z_RIM) & ((r >= r_in) | (z <= Z_FLOOR))
        # the floor stands on a low ring, as moulded plates do, so it cannot be scratched
        cup |= (r >= 3.55) & (r <= r_out) & (z >= Z_BASE - 0.35) & (z <= Z_FLOOR)
        deck = (r >= r_in) & (z >= Z_DECK_LOW) & (z <= Z_DECK)
        well = _signed_distance(cup | deck, 0.10)

        d = (np.arange(_ND, dtype=np.float32) * _DH)[:, None]
        lean = 0.55 * (z / Z_DECK)
        body = (d >= 2.1 + lean) & (d <= 3.35 + lean) & (z >= 0.9) & (z <= Z_DECK)
        body |= (d >= 2.1 + lean) & (z >= Z_DECK_LOW) & (z <= Z_DECK)
        skirt = (d >= 0.0) & (d <= 1.25) & (z <= 3.4)
        skirt |= (d >= 0.0) & (d <= 5.4) & (z >= 2.3) & (z <= 3.4)
        # d = 0 is the outline: shift by half a millimetre so the outside is in the table
        _TABLES = (well, _signed_distance(body, 0.14), _signed_distance(_shift(skirt), 0.12))
    return _TABLES


_D0 = 1.0  # the skirt table starts this far outside the outline (mm)


def _shift(m: np.ndarray) -> np.ndarray:
    k = int(round(_D0 / _DH))
    out = np.zeros_like(m)
    out[k:] = m[:-k]
    return out


@njit(cache=True, nogil=True, fastmath=True)
def _lookup(tab, a, z):
    """Bilinear distance lookup; beyond the table the distance keeps growing."""
    extra = 0.0
    u = a / _DH
    v = z / _DH
    nu = tab.shape[0] - 1.001
    nv = tab.shape[1] - 1.001
    if u < 0.0:
        extra -= u * _DH
        u = 0.0
    elif u > nu:
        u = nu
    if v < 0.0:
        extra -= v * _DH
        v = 0.0
    elif v > nv:
        extra += (v - nv) * _DH
        v = nv
    i = int(u)
    j = int(v)
    fu = u - i
    fv = v - j
    s = (tab[i, j] * (1 - fu) + tab[i + 1, j] * fu) * (1 - fv) + (
        tab[i, j + 1] * (1 - fu) + tab[i + 1, j + 1] * fu
    ) * fv
    # beyond the table: a safe lower bound of the distance
    return np.sqrt(s * s + extra * extra) if extra > 0.0 and s > 0.0 else s + extra


@njit(cache=True, nogil=True, fastmath=True)
def _inset(x, y, corner, chamfer):
    """Distance inwards from the plate outline (rounded rectangle, cut corners at A1 and H1)."""
    hx = PLATE_W * 0.5
    hy = PLATE_H * 0.5
    ax = abs(x) - (hx - corner)
    ay = abs(y) - (hy - corner)
    out = np.sqrt(max(ax, 0.0) ** 2 + max(ay, 0.0) ** 2) + min(max(ax, ay), 0.0) - corner
    if chamfer > 0.0 and x < 0.0:
        cut = ((hx - abs(x)) + (hy - abs(y)) - chamfer) * 0.70710678
        out = max(out, -cut)
    return -out


@njit(cache=True, nogil=True, fastmath=True)
def _solid(x, y, z, tw, tb, ts):
    """Signed distance to the plastic of the whole plate."""
    if abs(x) < 6 * PITCH and abs(y) < 4 * PITCH:
        lx = x + 6 * PITCH
        ly = y + 4 * PITCH
        lx -= PITCH * (int(lx / PITCH) + 0.5)
        ly -= PITCH * (int(ly / PITCH) + 0.5)
        return _lookup(tw, np.sqrt(lx * lx + ly * ly), z)
    d_body = _inset(x, y, 3.6, 6.5)
    # the skirt's ledge runs up to the body, also where the body has its cut corners
    skirt = max(_lookup(ts, _inset(x, y, 3.2, 0.0) + _D0, z), d_body - 3.0)
    return min(_lookup(tb, d_body, z), skirt)


@njit(cache=True, nogil=True, fastmath=True)
def _bilinear(img, u, v):
    h, w = img.shape
    if u < 0.0:
        u = 0.0
    elif u > w - 1.001:
        u = w - 1.001
    if v < 0.0:
        v = 0.0
    elif v > h - 1.001:
        v = h - 1.001
    i = int(v)
    j = int(u)
    fv = v - i
    fu = u - j
    return (img[i, j] * (1 - fu) + img[i, j + 1] * fu) * (1 - fv) + (
        img[i + 1, j] * (1 - fu) + img[i + 1, j + 1] * fu
    ) * fv


# ── Liquid ───────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def surface_height(lx, ly, s):
    """Height of the liquid surface at a position in the well.

    ``s`` = (z at the centre, climb at the wall, tilt x, tilt y, and two uneven-wetting waves).
    """
    u2 = (lx * lx + ly * ly) / (R_TOP * R_TOP)
    if u2 > 1.15:
        u2 = 1.15
    u6 = u2 * u2 * u2
    z = s[0] + s[2] * lx + s[3] * ly + s[1] * (0.6 * u2 + 0.4 * u6)
    q = 1.0 / (lx * lx + ly * ly + 1e-6)
    c2 = (lx * lx - ly * ly) * q
    s2 = 2 * lx * ly * q
    return z + u6 * (s[4] * c2 + s[5] * s2 + s[6] * lx * (4 * lx * lx * q - 3) * 0.29)


@njit(cache=True, nogil=True, fastmath=True)
def _cell(x, y):
    """Column and row of the nearest well (a ray may leave the array within a step)."""
    cx = int((x + 6 * PITCH) / PITCH)
    cy = int((y + 4 * PITCH) / PITCH)
    return min(max(cx, 0), 11), min(max(cy, 0), 7)


@njit(cache=True, nogil=True, fastmath=True)
def _surface_at(x, y, surf):
    """Liquid height at a plate position (inside the well array)."""
    cx, cy = _cell(x, y)
    return surface_height(
        x + 6 * PITCH - PITCH * (cx + 0.5), y + 4 * PITCH - PITCH * (cy + 0.5), surf[cy * 12 + cx]
    )


def fill_surface(volume_ul: float, climb: float, tilt=(0.0, 0.0), waves=(0.0, 0.0, 0.0)) -> list:
    """Surface parameters for a well holding ``volume_ul`` with a meniscus climbing ``climb`` mm."""
    area = np.pi * (0.5 * (R_FLOOR + R_TOP)) ** 2
    return [Z_FLOOR + volume_ul / area - 0.4 * climb, climb, tilt[0], tilt[1], *waves]


# ── Light ────────────────────────────────────────────────────────────────────


@njit(cache=True, nogil=True, fastmath=True)
def _room(dx, dy, dz, lamps):
    """Light coming from the room above in direction (dx, dy, dz): dim walls and ceiling lamps."""
    if dz <= 0.02:
        return 0.02
    a = dx / dz
    b = dy / dz
    val = 0.05 + 0.05 * dz
    for k in range(lamps.shape[0]):
        cx, cy, hx, hy, ang, power = lamps[k]
        c = np.cos(ang)
        s = np.sin(ang)
        u = abs(c * (a - cx) + s * (b - cy)) - hx
        v = abs(-s * (a - cx) + c * (b - cy)) - hy
        d = max(u, v)
        val += power / (1.0 + np.exp(min(d / 0.018, 40.0)))
    return val


@njit(cache=True, nogil=True, fastmath=True)
def _fresnel(ci, n1, n2):
    """Unpolarised reflectance and cosine of the refracted ray (-1 for total reflection)."""
    e = n1 / n2
    k = 1.0 - e * e * (1.0 - ci * ci)
    if k <= 0.0:
        return 1.0, -1.0
    ct = np.sqrt(k)
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)
    return 0.5 * (rs * rs + rp * rp), ct


# ── Tracing ──────────────────────────────────────────────────────────────────

# Channels of a bake: light without liquid, light through liquid, path in liquid (mm),
# mirrored room light, where the ray crosses the liquid (x, y) and the well floor (x, y)
BAKE_CHANNELS = 8


@njit(cache=True, nogil=True, fastmath=True)
def _trace(ox, oy, oz, dx, dy, dz, tw, tb, ts, surf, wet, n_liq, bump, ink, pad, lamps, opaque, out):
    """Follow one ray; writes (weight, liquid path, mirror, mx, my, fx, fy, well, ink_r, g, b)."""
    x, y, z = ox, oy, oz
    weight = 1.0
    mirror = 0.0
    path = 0.0
    well = -1
    mx = my = fx = fy = 0.0
    ir = ig = ib = 1.0
    medium = AIR
    seen_surface = False
    light = -1.0
    events = 0
    bs = bump.shape[1] / PLATE_W
    sd = _solid(x, y, z, tw, tb, ts)
    before = 0.0   # distance to the nearest surface one step ago
    step = 1.0
    for _ in range(160):
        inside = abs(x) < 6 * PITCH and abs(y) < 4 * PITCH
        # Rays run almost parallel to the well walls: going by distance alone would creep.  The
        # closing speed of the last step tells how far the surface really is along the ray.
        near = abs(sd)
        lx = ly = 0.0
        if inside:
            cx, cy = _cell(x, y)
            lx = x + 6 * PITCH - PITCH * (cx + 0.5)
            ly = y + 4 * PITCH - PITCH * (cy + 0.5)
            iw = cy * 12 + cx
            if medium != PLASTIC and wet[iw] and lx * lx + ly * ly < 12.6:
                near = min(near, abs(z - surface_height(lx, ly, surf[iw])))
        if before > near:
            # aim just behind the surface; crossing it is detected below and located exactly
            closing = min(1.0, max(0.25, 1.1 * (before - near) / step))
            step = min(near / closing, max(near, 1.2 if medium != PLASTIC else 0.7)) + 0.004
        else:
            # moving away from the nearest surface: nothing in the mould is thinner than 0.3 mm
            step = max(1.7 * near, 0.28)
        before = near
        if inside:
            # never step over the border to the next well: its walls are not in this distance
            if dx > 1e-6:
                step = min(step, (4.5 - lx) / dx + 2e-3)
            elif dx < -1e-6:
                step = min(step, (-4.5 - lx) / dx + 2e-3)
            if dy > 1e-6:
                step = min(step, (4.5 - ly) / dy + 2e-3)
            elif dy < -1e-6:
                step = min(step, (-4.5 - ly) / dy + 2e-3)
        else:
            # beside the wells the distance only knows the rim of the plate: enter the array gently
            step = min(step, max(0.0, abs(x) - 6 * PITCH, abs(y) - 4 * PITCH) + 0.15)
        nx_, ny_, nz_ = x + dx * step, y + dy * step, z + dz * step

        # which medium is there?
        sd2 = _solid(nx_, ny_, nz_, tw, tb, ts)
        m2 = AIR
        if sd2 < 0.0:
            m2 = PLASTIC
        elif abs(nx_) < 6 * PITCH and abs(ny_) < 4 * PITCH and Z_FLOOR - 0.2 < nz_ < Z_RIM:
            c2, r2 = _cell(nx_, ny_)
            ax = nx_ + 6 * PITCH - PITCH * (c2 + 0.5)
            ay = ny_ + 4 * PITCH - PITCH * (r2 + 0.5)
            i2 = r2 * 12 + c2
            if wet[i2] and ax * ax + ay * ay < 12.6 and nz_ < surface_height(ax, ay, surf[i2]):
                m2 = LIQUID

        if m2 == medium:
            x, y, z, sd = nx_, ny_, nz_, sd2
            if medium == LIQUID:
                path += step
        else:
            # locate the interface: both functions are close to linear over one step
            to_solid = medium == PLASTIC or m2 == PLASTIC
            lo = 0.0
            hi = step
            if to_solid:
                flo, fhi = sd, sd2
            else:
                flo = z - _surface_at(x, y, surf)
                fhi = nz_ - _surface_at(nx_, ny_, surf)
            for _b in range(3):
                f = flo / (flo - fhi) if flo != fhi else 0.5
                mid = lo + (hi - lo) * min(0.95, max(0.05, f))
                px, py, pz = x + dx * mid, y + dy * mid, z + dz * mid
                fm = _solid(px, py, pz, tw, tb, ts) if to_solid else pz - _surface_at(px, py, surf)
                if (fm < 0.0) == (flo < 0.0):
                    lo, flo = mid, fm
                else:
                    hi, fhi = mid, fm
                if abs(fm) < 0.002:
                    break
            if (flo < 0.0) != (fhi < 0.0):
                hi = lo + (hi - lo) * flo / (flo - fhi)
            if medium == LIQUID:
                path += hi
            px, py, pz = x + dx * hi, y + dy * hi, z + dz * hi

            # surface normal, pointing against the ray
            e = 0.05
            if to_solid:
                if abs(px) < 6 * PITCH and abs(py) < 4 * PITCH:
                    lx = px + 6 * PITCH - PITCH * (int((px + 6 * PITCH) / PITCH) + 0.5)
                    ly = py + 4 * PITCH - PITCH * (int((py + 4 * PITCH) / PITCH) + 0.5)
                    r = np.sqrt(lx * lx + ly * ly) + 1e-9
                    gr = _lookup(tw, r + e, pz) - _lookup(tw, max(r - e, 0.0), pz)
                    gx = gr * lx / r
                    gy = gr * ly / r
                    gz = _lookup(tw, r, pz + e) - _lookup(tw, r, pz - e)
                else:
                    gx = _solid(px + e, py, pz, tw, tb, ts) - _solid(px - e, py, pz, tw, tb, ts)
                    gy = _solid(px, py + e, pz, tw, tb, ts) - _solid(px, py - e, pz, tw, tb, ts)
                    gz = _solid(px, py, pz + e, tw, tb, ts) - _solid(px, py, pz - e, tw, tb, ts)
                if pz > Z_DECK - 0.12 and gz > 0.0:
                    # lettering, droplets, scratches on the top face
                    u = (px + PLATE_W * 0.5) * bs
                    v = (py + PLATE_H * 0.5) * bs
                    k = gz * bs * 0.5
                    gx -= k * (_bilinear(bump, u + 1, v) - _bilinear(bump, u - 1, v))
                    gy -= k * (_bilinear(bump, u, v + 1) - _bilinear(bump, u, v - 1))
                    if m2 == PLASTIC:
                        ir *= _bilinear(ink[0], u, v)
                        ig *= _bilinear(ink[1], u, v)
                        ib *= _bilinear(ink[2], u, v)
            else:
                cx, cy = _cell(px, py)
                lx = px + 6 * PITCH - PITCH * (cx + 0.5)
                ly = py + 4 * PITCH - PITCH * (cy + 0.5)
                s = surf[cy * 12 + cx]
                gx = -(surface_height(lx + e, ly, s) - surface_height(lx - e, ly, s))
                gy = -(surface_height(lx, ly + e, s) - surface_height(lx, ly - e, s))
                gz = 2 * e
            gn = 1.0 / np.sqrt(gx * gx + gy * gy + gz * gz + 1e-18)
            gx *= gn
            gy *= gn
            gz *= gn
            ci = -(gx * dx + gy * dy + gz * dz)
            if ci < 0.0:
                gx, gy, gz, ci = -gx, -gy, -gz, -ci

            if m2 == LIQUID and well < 0:
                cx, cy = _cell(px, py)
                well = cy * 12 + cx
                mx, my = px, py
            if medium == LIQUID and m2 == PLASTIC and pz < Z_FLOOR + 0.3:
                fx, fy = px, py

            n1 = 1.0 if medium == AIR else (N_PLASTIC if medium == PLASTIC else n_liq)
            n2 = 1.0 if m2 == AIR else (N_PLASTIC if m2 == PLASTIC else n_liq)
            refl, ct = _fresnel(ci, n1, n2)
            if medium == AIR and events < 2 and (not seen_surface):
                # what the outer face mirrors: the lamps in the room
                qx, qy, qz = dx + 2 * ci * gx, dy + 2 * ci * gy, dz + 2 * ci * gz
                if qz > 0.05:
                    clear = 1.0
                    if well >= 0 or pz < Z_DECK - 1.0:
                        up = (Z_RIM - pz) / qz
                        hx = px + qx * up
                        hy = py + qy * up
                        hx = hx + 6 * PITCH - PITCH * (int((px + 6 * PITCH) / PITCH) + 0.5)
                        hy = hy + 4 * PITCH - PITCH * (int((py + 4 * PITCH) / PITCH) + 0.5)
                        if hx * hx + hy * hy > R_TOP * R_TOP:
                            clear = 0.25
                    mirror += weight * refl * clear * _room(qx, qy, qz, lamps)
                seen_surface = m2 == LIQUID

            if opaque and m2 == PLASTIC:
                # black or white plate: the ray ends on the plastic
                out[0], out[1], out[2] = weight * (1.0 - refl), path, mirror
                out[3], out[4], out[5], out[6], out[7] = mx, my, fx, fy, well
                out[8], out[9], out[10] = ir, ig, ib
                out[11], out[12], out[13] = px, py, pz
                out[14], out[15], out[16] = gx, gy, gz
                return

            if refl > 0.5:
                # total reflection, or a ray that grazes the wall: follow the brighter branch
                weight *= refl
                dx += 2 * ci * gx
                dy += 2 * ci * gy
                dz += 2 * ci * gz
                # stay on the near side of the interface
                x = px + gx * 0.008
                y = py + gy * 0.008
                z = pz + gz * 0.008
            else:
                k = n1 / n2
                f = k * ci - ct
                dx = k * dx + f * gx
                dy = k * dy + f * gy
                dz = k * dz + f * gz
                weight *= 1.0 - refl
                medium = m2
                x = px - gx * 0.008
                y = py - gy * 0.008
                z = pz - gz * 0.008
            sd = _solid(x, y, z, tw, tb, ts)
            before = 0.0
            events += 1
            if events > 9 or weight < 0.02:
                break
        if medium == AIR:
            if z <= 0.0 or (abs(x) > PLATE_W * 0.5 + 1.2) or (abs(y) > PLATE_H * 0.5 + 1.2):
                if dz < -0.02:
                    t = -z / dz
                    u = x + dx * t
                    v = y + dy * t
                    ps = pad.shape[1] / 240.0
                    light = _bilinear(pad, (u + 120.0) * ps, (v + 90.0) * ps)
                    # the pad ends somewhere: rays that leave almost flat miss it
                    far = max(abs(u) - 118.0, abs(v) - 88.0)
                    if far > 0.0:
                        light *= max(0.0, 1.0 - far / 60.0)
                else:
                    light = 0.04
                break
            if z > Z_START + 0.3:
                light = _room(dx, dy, dz, lamps)
                break
    if light < 0.0:
        light = 0.30   # light that keeps bouncing inside the plastic comes out as a faint glow
    out[0], out[1], out[2] = weight * light, path, mirror
    out[3], out[4], out[5], out[6], out[7] = mx, my, fx, fy, well
    out[8], out[9], out[10] = ir, ig, ib
    out[11], out[12], out[13] = x, y, -1.0
    out[14], out[15], out[16] = 0.0, 0.0, 1.0


@njit(cache=True, nogil=True, fastmath=True)
def _shade_opaque(o, albedo, lamps):
    """Room light on matte moulded plastic: soft light from above, darker down in the well."""
    px, py, pz, gx, gy, gz = o[11], o[12], o[13], o[14], o[15], o[16]
    if pz < 0.0:
        return 0.25      # the holder beside the plate, in the same dim light
    lit = 0.0
    for k in range(lamps.shape[0]):
        a, b = lamps[k, 0], lamps[k, 1]
        n = 1.0 / np.sqrt(a * a + b * b + 1.0)
        c = (gx * a + gy * b + gz) * n
        if c > 0.0:
            # rough gloss of moulded polystyrene: broad highlight around the mirror direction
            hx, hy, hz = a * n, b * n, n + 1.0
            hn = 1.0 / np.sqrt(hx * hx + hy * hy + hz * hz)
            hc = max(0.0, (gx * hx + gy * hy + gz * hz) * hn)
            lit += lamps[k, 5] * 0.06 * (albedo * c + 0.10 * hc**24)
    sky = 0.5 + 0.5 * gz
    open_ = 1.0
    if pz < Z_DECK - 0.4 and abs(px) < 6 * PITCH and abs(py) < 4 * PITCH:
        d = (Z_RIM - pz) / R_TOP
        open_ = 1.0 / (1.0 + 1.3 * d * d)
        lit *= open_
    return lit + albedo * 0.30 * sky * open_


@njit(cache=True, nogil=True, fastmath=True)
def _bake_rows(
    y0, y1, w, cam, tw, tb, ts, surf, wet, n_liq, bump, ink, pad, lamps, opaque, albedo, spp,
    only_wells, acc, rgb, owner, rough,
):
    """Sum the light of up to ``spp`` rays per pixel (smooth places are finished after two)."""
    ppmm, ca, sa, ox, oy, ex, ey, ez, zfocus, aperture, hh = cam
    o = np.zeros(17)
    for i in range(y0, y1):
        for j in range(w):
            a = np.zeros(BAKE_CHANNELS)
            tr = tg = tb_ = 0.0
            cnt = 0
            own = -1
            seed = (i * 73856093) ^ (j * 19349663)
            h1 = ((seed * 1103515245 + 12345) & 0x7FFFFFFF) / 2147483648.0
            h2 = ((seed * 22695477 + 1) & 0x7FFFFFFF) / 2147483648.0
            last_w = last_l = -1.0
            other = 0.0
            sq = 0.0
            for k in range(spp):
                pu = j + (h1 + k * 0.7548776662466927) % 1.0 - 0.5 * w
                pv = i + (h2 + k * 0.5698402909980532) % 1.0 - hh
                bx = pu / ppmm + ox
                by = pv / ppmm + oy
                tx = ca * bx + sa * by
                ty = -sa * bx + ca * by
                if only_wells and (abs(tx) > 55.5 or abs(ty) > 37.5):
                    break   # only the wells change with the filling
                b1 = (h2 + k * 0.7548776662466927 + 0.37) % 1.0
                b2 = (h1 + k * 0.5698402909980532 + 0.61) % 1.0
                q = aperture * np.sqrt(b1)
                cx = ex + q * np.cos(6.2831853 * b2)
                cy = ey + q * np.sin(6.2831853 * b2)
                dx, dy, dz = tx - cx, ty - cy, zfocus - ez
                n = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
                dx *= n
                dy *= n
                dz *= n
                t = (Z_START - ez) / dz
                _trace(cx + dx * t, cy + dy * t, Z_START, dx, dy, dz, tw, tb, ts, surf, wet, n_liq,
                       bump, ink, pad, lamps, opaque, o)
                cnt += 1
                iw = int(o[7])
                a[3] += o[2]
                tr += o[8]
                tg += o[9]
                tb_ += o[10]
                if opaque:
                    light = o[0] * _shade_opaque(o, albedo, lamps)
                    a[0] += light
                    if iw >= 0:
                        own = iw
                        a[1] += 1.0
                        a[2] += o[1]
                        a[4] += o[3]
                        a[5] += o[4]
                    elif o[13] > 0.0 and abs(o[11]) < 54.0 and abs(o[12]) < 36.0:
                        # dry wall above the liquid: lit by what glows below it
                        lx = o[11] + 54.0 - 9.0 * (int((o[11] + 54.0) / 9.0) + 0.5)
                        ly = o[12] + 36.0 - 9.0 * (int((o[12] + 36.0) / 9.0) + 0.5)
                        if lx * lx + ly * ly < 13.7 and o[13] < Z_RIM - 0.05:
                            own = int((o[12] + 36.0) / 9.0) * 12 + int((o[11] + 54.0) / 9.0)
                            d = max(0.0, o[13] - surf[own, 0] - 0.6 * surf[own, 1]) / R_TOP
                            a[6] += 0.5 / (1.0 + 2.2 * d * d)
                elif iw >= 0 and o[1] > 0.02:
                    light = o[0]
                    if own >= 0 and iw != own:
                        # the wall shows two wells at once: the brighter one gives the colour, the
                        # other one counts as half absorbed
                        if a[1] >= light:
                            other += 0.5 * light
                            continue
                        other += 0.5 * a[1]
                        a[1] = a[2] = a[4] = a[5] = a[6] = a[7] = 0.0
                    own = iw
                    a[1] += light
                    a[2] += light * o[1]
                    a[4] += light * o[3]
                    a[5] += light * o[4]
                    seen = o[5] != 0.0 or o[6] != 0.0
                    a[6] += light * (o[5] if seen else o[3])
                    a[7] += light * (o[6] if seen else o[4])
                else:
                    light = o[0]
                    a[0] += light
                sq += light * light
                if k == 1 and not opaque and abs(light - last_w) < 0.02 and abs(o[1] - last_l) < 0.25:
                    break
                last_w, last_l = light, o[1]
            owner[i, j] = own
            if cnt == 0:
                continue
            c = 1.0 / cnt
            a[0] += other
            mean = (a[0] + (0.0 if opaque else a[1])) * c
            rough[i, j] = np.sqrt(max(0.0, sq * c - mean * mean) * c)
            for q_ in range(BAKE_CHANNELS):
                acc[i, j, q_] = a[q_] * c
            rgb[i, j, 0] = tr * c
            rgb[i, j, 1] = tg * c
            rgb[i, j, 2] = tb_ * c


@dataclass
class View:
    """Where the camera stands and how it is framed (all lengths in mm)."""

    width: int = 1024
    height: int = 768
    px_per_mm: float = 6.9
    centre: tuple[float, float] = (0.0, 0.0)   # bench position in the middle of the frame
    turn: float = 0.0                          # plate rotation on the pad (radians)
    eye: tuple[float, float, float] = (4.0, 6.0, 330.0)
    softness: float = 0.55                     # lens blur (pixels)
    aperture: float = 2.2

    def packed(self) -> np.ndarray:
        # the eye stands above the centre of the frame, in the frame of the (turned) plate
        c, s = np.cos(self.turn), np.sin(self.turn)
        bx, by = self.centre[0] + self.eye[0], self.centre[1] + self.eye[1]
        return np.array([
            self.px_per_mm, c, s, self.centre[0], self.centre[1],
            c * bx + s * by, -s * bx + c * by, self.eye[2],
            11.0, self.aperture, 0.5 * self.height,
        ])

    def to_pixels(self, x, y, z=Z_DECK):
        """Image position of a point given in plate coordinates."""
        p = self.packed()
        f = (p[7] - 11.0) / (p[7] - z)
        x = p[5] + (np.asarray(x) - p[5]) * f
        y = p[6] + (np.asarray(y) - p[6]) * f
        bx = p[1] * x - p[2] * y
        by = p[2] * x + p[1] * y
        return ((bx - p[3]) * p[0] + 0.5 * self.width, (by - p[4]) * p[0] + 0.5 * self.height)


def _share_along_edges(view: View, acc, noisy):
    """Smooth noisy pixels around the rims (along the circle) and along the sides of the plate."""
    h, w = noisy.shape
    k = view.px_per_mm
    parts = (slice(0, 4), slice(4, 8))
    # nothing better is known inside the wells and in the corners: share with all neighbours
    out = np.concatenate([
        acc[..., q] + (cv2.GaussianBlur(acc[..., q], (0, 0), 1.35) - acc[..., q]) * noisy[..., None]
        for q in parts], axis=2)
    # sides of the plate
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x0, y0 = view.to_pixels(0.0, 0.0)
    dx, dy = PLATE_W / 2 - np.abs(xx - x0) / k, PLATE_H / 2 - np.abs(yy - y0) / k
    n = int(1.6 * k) | 1
    for size, across, along in (((n, 1), dy, dx), ((1, n), dx, dy)):
        weight = noisy * np.clip((4.3 - across) / 0.3, 0, 1) * np.clip((along - 6.5) / 3.0, 0, 1)
        for part in parts:
            soft = cv2.blur(acc[..., part], size)
            out[..., part] += (soft - out[..., part]) * weight[..., None]
    # rims of the wells: unroll every ring, average along it, roll it back
    reach = 4.75 * k
    size = (int(np.ceil(reach)), 128)
    half = int(np.ceil(reach)) + 2
    kernel = cv2.getGaussianKernel(17, 4.0).astype(np.float32)
    grid = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    for r in range(8):
        for c in range(12):
            cx, cy = view.to_pixels((c - 5.5) * PITCH, (r - 3.5) * PITCH, Z_RIM)
            ix, iy = int(round(cx)), int(round(cy))
            if ix - half < 0 or iy - half < 0 or ix + half >= w or iy + half >= h:
                continue
            box = (slice(iy - half, iy + half + 1), slice(ix - half, ix + half + 1))
            px, py = grid[1] + ix - cx, grid[0] + iy - cy
            rho = np.hypot(px, py)
            phi = np.mod(np.arctan2(py, px), 2 * np.pi) * size[1] / (2 * np.pi) + 16
            ring = np.clip((rho / k - 3.30) / 0.15, 0, 1) * np.clip((4.65 - rho / k) / 0.15, 0, 1)
            weight = (noisy[box] * ring)[..., None]
            for part in parts:
                patch = np.ascontiguousarray(acc[box][..., part])
                polar = cv2.warpPolar(patch, size, (float(cx - ix + half), float(cy - iy + half)),
                                      reach, cv2.WARP_POLAR_LINEAR | cv2.INTER_LINEAR)
                polar = np.concatenate([polar[-16:], polar, polar[:16]])
                polar = cv2.filter2D(polar, -1, kernel)
                soft = cv2.remap(polar, (rho * size[0] / reach).astype(np.float32),
                                 phi.astype(np.float32), cv2.INTER_LINEAR)
                out[box][..., part] += (soft - out[box][..., part]) * weight
    return out


def bake(view: View, surf, wet, n_liq, bump, ink, pad, lamps, *, opaque=False, albedo=0.0,
         spp=6, only_wells=False):
    """Trace the whole frame. Returns (layer, transmission of ink on the plate, owning well).

    Layer channels for a clear plate: light that met no liquid, light through liquid, mean path in
    liquid (mm), mirrored room light, where the light entered the liquid (x, y) and where it met the
    floor (x, y).  For an opaque plate: shading of the plastic, share of the pixel covered by liquid,
    path, mirrored room light, entry (x, y) and how strongly the wall is lit by the liquid below.
    """
    tw, tb, ts = distance_tables()
    h, w = view.height, view.width
    acc = np.zeros((h, w, BAKE_CHANNELS), np.float32)
    rgb = np.ones((h, w, 3), np.float32)
    owner = np.full((h, w), -1, np.int16)
    rough = np.zeros((h, w), np.float32)
    cam = view.packed()
    surf = np.ascontiguousarray(surf, dtype=np.float64)
    wet = np.ascontiguousarray(wet, dtype=np.uint8)
    lamps = np.ascontiguousarray(lamps, dtype=np.float64)

    def rows(y0):
        _bake_rows(y0, min(h, y0 + 16), w, cam, tw, tb, ts, surf, wet, float(n_liq), bump, ink, pad,
                   lamps, opaque, float(albedo), int(spp), only_wells, acc, rgb, owner, rough)

    starts = range(0, h, 16)
    workers = max(1, min(4, (os.cpu_count() or 2) // 2))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(rows, starts))

    # Rims and walls act as tiny lenses that a few rays per pixel cannot resolve.  Along a rim or
    # an edge the picture hardly changes, so noisy pixels share their rays along that direction.
    noisy = np.clip(cv2.GaussianBlur(rough, (0, 0), 1.5) / 0.05, 0.0, 1.0)
    acc = _share_along_edges(view, acc, noisy)

    # The lens and sensor soften the picture by a fraction of a pixel.  Blurring the light sums
    # (not their ratios) does exactly that.
    acc = np.concatenate([cv2.GaussianBlur(a, (0, 0), view.softness)
                          for a in (acc[..., :4], acc[..., 4:])], axis=2)
    rgb = cv2.GaussianBlur(rgb, (0, 0), view.softness)
    lit = np.maximum(acc[..., 1], 1e-4)
    for k in (2, 4, 5) if opaque else (2, 4, 5, 6, 7):
        acc[..., k] /= lit
    # pixels that only received liquid light through the blur belong to the neighbouring well
    grow = cv2.dilate((owner + 1).astype(np.uint16), np.ones((3, 3), np.uint8)).astype(np.int16) - 1
    owner = np.where(owner >= 0, owner, grow).astype(np.int16)
    return acc, rgb, owner
