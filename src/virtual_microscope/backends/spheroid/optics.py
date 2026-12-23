"""Optical sectioning of the spheroid: raster kernels and focal-stack composition.

How an image is built
---------------------
The tissue is cut by a handful of planes: one through the focus at full resolution and
others above and below it, ever coarser because defocus blurs them anyway.  Each plane is
an additively weighted, individually stretched Voronoi section of the cells, warped by a
slowly evolving 3D noise so that no contact is a straight line.

Edges are softened *analytically*: from the tilt of a membrane against the optical axis
follows how far it smears within the depth of focus.  Upright walls stay crisp and dark,
oblique ones fade into a soft transition from one cell to the next -- the look of a real
optical section, at the price of a single plane.

On the way to the objective light crosses the tissue below the focal plane.  ``path`` is
that distance per pixel; it dims the image, and scattering mixes the sharp image with a
blurred copy of itself.  The far side of the spheroid is therefore dim and soft.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit

BIG = 60.0
SISTER_PENALTY = 7.0     # pushes the contact of nascent sisters out of existence
NVOL = 64                # edge length of the periodic noise volumes


# ── Noise volumes ────────────────────────────────────────────────────────────

def make_noise(seed: int, sigmas: tuple[float, ...]) -> np.ndarray:
    """Periodic band-limited noise volumes, unit variance, shape (N, N, N, len(sigmas))."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(NVOL)
    fr = np.fft.rfftfreq(NVOL)
    k2 = f[:, None, None] ** 2 + f[None, :, None] ** 2 + fr[None, None, :] ** 2
    out = np.empty((NVOL, NVOL, NVOL, len(sigmas)), np.float32)
    for c, s in enumerate(sigmas):
        spec = np.fft.rfftn(rng.standard_normal((NVOL, NVOL, NVOL)).astype(np.float32))
        # band-pass: no power at the scale of the whole tile
        spec = spec * (np.exp(-2.0 * (np.pi * s) ** 2 * k2) - np.exp(-2.0 * (np.pi * 3.2 * s) ** 2 * k2))
        v = np.fft.irfftn(spec, s=(NVOL,) * 3, axes=(0, 1, 2))
        out[..., c] = v / v.std()
    return out


@njit(cache=True, nogil=True, inline="always")
def _tri(vol, c, x, y, z):
    """Trilinear lookup of channel ``c`` in a periodic volume."""
    x += 4096.0
    y += 4096.0
    z += 4096.0
    i, j, k = int(x), int(y), int(z)
    fx, fy, fz = x - i, y - j, z - k
    m = NVOL - 1
    i0, j0, k0 = i & m, j & m, k & m
    i1, j1, k1 = (i + 1) & m, (j + 1) & m, (k + 1) & m
    a = vol[k0, j0, i0, c] * (1 - fx) + vol[k0, j0, i1, c] * fx
    b = vol[k0, j1, i0, c] * (1 - fx) + vol[k0, j1, i1, c] * fx
    d = vol[k1, j0, i0, c] * (1 - fx) + vol[k1, j0, i1, c] * fx
    e = vol[k1, j1, i0, c] * (1 - fx) + vol[k1, j1, i1, c] * fx
    a += (b - a) * fy
    d += (e - d) * fy
    return a + (d - a) * fz


@njit(cache=True, nogil=True, inline="always")
def _cdf(x):
    """Cheap smooth stand-in for the Gaussian cumulative distribution."""
    if x <= -2.2:
        return 0.0
    if x >= 2.2:
        return 1.0
    u = x * (1.0 / 4.4) + 0.5
    return u * u * (3.0 - 2.0 * u)


@njit(cache=True, nogil=True)
def warp_field(out, x0, y0, step, z, R, t, vol, amp_c, amp_f):
    """Displacement (um) that bends all contacts, plus one channel of bleb noise."""
    h, w = out.shape[:2]
    s1, s2, s3 = 0.30, 0.78, 0.62           # voxels per um: waves of ~17, 6 and 4 um
    for v in range(h):
        y = y0 + v * step
        for u in range(w):
            x = x0 + u * step
            bx = R[0, 0] * x + R[1, 0] * y + R[2, 0] * z
            by = R[0, 1] * x + R[1, 1] * y + R[2, 1] * z
            bz = R[0, 2] * x + R[1, 2] * y + R[2, 2] * z
            for c in range(3):
                out[v, u, c] = (amp_c * _tri(vol, c, bx * s1 + 0.021 * t, by * s1, bz * s1 + 11.0 * c)
                                + amp_f * _tri(vol, c, bx * s2, by * s2 - 0.045 * t, bz * s2 + 7.0 * c))
            out[v, u, 3] = _tri(vol, 3, bx * s3 + 0.10 * t, by * s3 - 0.06 * t, bz * s3 + 0.08 * t)


@njit(cache=True, nogil=True, fastmath=True)
def raster_section(f1, f2, i1, i2, x0, y0, px, z, pos, M, rad, zone, bleb, alpha, sis, link, warp, slack):
    """Nearest and second nearest cell of every pixel of one plane.

    ``px`` is the pixel size in um; ``warp`` has the same shape as the plane.
    """
    h, w = f1.shape
    f1[:] = BIG
    f2[:] = BIG
    i1[:] = -1
    i2[:] = -1
    for c in range(pos.shape[0]):
        cx, cy, dz0 = pos[c, 0], pos[c, 1], z - pos[c, 2]
        rr = rad[c]
        if alpha[c] < 0.004:
            continue
        # Half extents of the ellipsoid q' M q < zone^2, from the diagonal of the inverse of M;
        # a little more along the axis, where the depth of focus smears the caps
        a, b, e = M[c, 0], M[c, 1], M[c, 2]
        o, p, q = M[c, 3], M[c, 4], M[c, 5]
        i00, i11, i22 = b * e - q * q, a * e - p * p, a * b - o * o
        det = a * i00 - o * (o * e - q * p) + p * (o * q - b * p)
        Z = zone[c] * math.sqrt(i22 / det) + slack
        if dz0 > Z or dz0 < -Z:
            continue
        L = zone[c] * math.sqrt(max(i00, i11) / det) * math.sqrt(1.0 - (dz0 / Z) ** 2) + 0.3
        L2 = L * L
        u0 = max(0, int((cx - L - x0) / px))
        u1 = min(w, int((cx + L - x0) / px) + 2)
        v0 = max(0, int((cy - L - y0) / px))
        v1 = min(h, int((cy + L - y0) / px) + 2)
        m0, m1, m2, m3, m4, m5 = M[c, 0], M[c, 1], M[c, 2], 2 * M[c, 3], 2 * M[c, 4], 2 * M[c, 5]
        bl, sc = bleb[c], sis[c]
        pen = SISTER_PENALTY * (1.0 - link[c])
        for v in range(v0, v1):
            qy0 = y0 + v * px - cy
            # Only the chord of this row inside the zone
            chord = L2 - qy0 * qy0
            if chord <= 0.0:
                continue
            chord = math.sqrt(chord)
            ua = max(u0, int((cx - chord - x0) / px))
            ub = min(u1, int((cx + chord - x0) / px) + 1)
            for u in range(ua, ub):
                qx = x0 + u * px - cx + warp[v, u, 0]
                qy = qy0 + warp[v, u, 1]
                qz = dz0 + warp[v, u, 2]
                m = m0 * qx * qx + m1 * qy * qy + m2 * qz * qz + m3 * qx * qy + m4 * qx * qz + m5 * qy * qz
                d = math.sqrt(max(m, 0.0)) - rr
                if bl > 0.0:
                    d -= bl * warp[v, u, 3]
                a = f1[v, u]
                if d < a:
                    if i1[v, u] == sc and sc >= 0:
                        a += pen
                    # the previous winner may still lose against the previous runner-up
                    if a < f2[v, u]:
                        f2[v, u] = a
                        i2[v, u] = i1[v, u]
                    f1[v, u] = d
                    i1[v, u] = c
                else:
                    if i1[v, u] == sc and sc >= 0:
                        d += pen
                    if d < f2[v, u]:
                        f2[v, u] = d
                        i2[v, u] = c


@njit(cache=True, nogil=True, inline="always")
def _grad(qx, qy, qz, M, c):
    gx = M[c, 0] * qx + M[c, 3] * qy + M[c, 4] * qz
    gy = M[c, 3] * qx + M[c, 1] * qy + M[c, 5] * qz
    gz = M[c, 4] * qx + M[c, 5] * qy + M[c, 2] * qz
    n = 1.0 / math.sqrt(gx * gx + gy * gy + gz * gz + 1e-6)
    return gx * n, gy * n, gz * n


@njit(cache=True, nogil=True, fastmath=True)
def shade(cal, phase, dark, f1, f2, i1, i2, x0, y0, px, z, pos, M, reach, R, warp, t, sxy, sz, tex,
          bright, dens, grain, alpha, toff, noff, nrad, nucv, plate, axis, sep, want, level):
    """Turn a section into calcein signal (want=1) or refractive index and absorption (want=0).

    calcein: brightness of the cytosol, vesicles as voids, nucleus slightly brighter
    phase:   optical density relative to the medium;  dark: absorbing / scattering detail
    """
    h, w = f1.shape
    tm = 0.30                                        # half width of the gap between two cells
    for v in range(h):
        y = y0 + v * px
        for u in range(w):
            a = i1[v, u]
            if a < 0:
                continue
            x = x0 + u * px
            wx, wy, wz = warp[v, u, 0], warp[v, u, 1], warp[v, u, 2]
            qx, qy, qz = x - pos[a, 0] + wx, y - pos[a, 1] + wy, z - pos[a, 2] + wz
            gx, gy, gz = _grad(qx, qy, qz, M, a)
            d1, d2 = f1[v, u], f2[v, u]
            g2 = gx * gx + gy * gy
            se = math.sqrt(g2 * sxy * sxy + gz * gz * sz * sz) + 1e-3
            b = i2[v, u]
            mix, mem, other, e = 0.0, 0.0, 0.0, 2.3 if b < 0 else 0.5 * min(d2 - d1, 7.0)
            if b >= 0 and d2 - d1 < 4.6:
                e = 0.5 * (d2 - d1)
                # rounded saddle where two cells meet the medium
                k = 1.8 - (d2 - d1)
                if k > 0.0:
                    d1 -= k * k / 7.2
                    d2 -= k * k / 7.2
                hx, hy, hz = _grad(x - pos[b, 0] + wx, y - pos[b, 1] + wy, z - pos[b, 2] + wz, M, b)
                # How much of the neighbour is in focus here: it shows where this cell ends
                other = _cdf((reach[b] - d2) / (math.sqrt((hx * hx + hy * hy) * sxy * sxy + hz * hz * sz * sz) + 1e-3)) * alpha[b]
                hx, hy, hz = 0.5 * (hx - gx), 0.5 * (hy - gy), 0.5 * (hz - gz)
                s2 = (hx * hx + hy * hy) * sxy * sxy + hz * hz * sz * sz
                sg = math.sqrt(s2) + 1e-3
                mix = _cdf(-e / sg)
                q = e * e / (tm * tm + s2)
                if q < 9.0:
                    q = 1.0 + 0.25 * q
                    mem = other * tm / math.sqrt(tm * tm + s2) / (q * q)
            cov = _cdf((reach[a] - d1) / se) * alpha[a]
            if cov + other <= 0.002:
                continue
            # Weights of the two cells; symmetric, so nothing changes across the bisector
            wa = cov * (1.0 - mix * other)
            wb = other * (1.0 - (1.0 - mix) * cov)
            # What is inside this cell fades towards the contact, where the neighbour takes over
            own = 1.0 - 2.0 * mix
            # Cell-fixed frame; two copies of the texture creep through each other, so it churns
            bx = R[0, 0] * qx + R[1, 0] * qy + R[2, 0] * qz
            by = R[0, 1] * qx + R[1, 1] * qy + R[2, 1] * qz
            bz = R[0, 2] * qx + R[1, 2] * qy + R[2, 2] * qz
            ox, oy, oz = toff[a, 0], toff[a, 1], toff[a, 2]
            t1 = 0.0 if level == 0 else _tri(tex, 0, bx * 1.65 + ox + 0.090 * t, by * 1.65 + oy, bz * 1.65 + oz)
            t2 = _tri(tex, 1, bx * 0.62 + oy, by * 0.62 + oz - 0.040 * t, bz * 0.62 + ox + 0.02 * t)
            # Nucleus: an ellipsoid, softened like everything else
            nuc = 0.0
            if level > 0 and nucv[a] > 0.0:
                nx, ny, nz = qx - noff[a, 0], qy - noff[a, 1], qz - noff[a, 2]
                rn = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-3
                sn = math.sqrt((nx * nx + ny * ny) * sxy * sxy + nz * nz * sz * sz) / rn + 0.25
                nuc = _cdf((nrad[a] - rn + 0.35 * t2) / sn) * nucv[a]
            t0, nucleolus = 0.0, 0.0
            if level == 2:
                # Organelles near the resolution limit, only worth it at high magnification
                t0 = _tri(tex, 2, bx * 3.6 + oz - 0.16 * t, by * 3.6 + ox + 0.11 * t, bz * 3.6 + oy)
                if nuc > 0.02:
                    w1 = 0.45 * nrad[a]
                    ax_, ay_, az_ = nx - w1 * math.sin(ox + 0.011 * t), ny - w1 * math.sin(oy - 0.009 * t), nz - w1 * math.sin(oz)
                    bx_, by_, bz_ = nx + w1 * math.sin(oy + 1.0), ny + w1 * math.sin(oz + 0.010 * t), nz + w1 * math.sin(ox)
                    r1 = math.sqrt(ax_ * ax_ + ay_ * ay_ + az_ * az_)
                    r2 = math.sqrt(bx_ * bx_ + by_ * by_ + bz_ * bz_)
                    nucleolus = nuc * max(_cdf((0.95 + 0.2 * t1 - r1) / (0.35 + 0.4 * sz)),
                                          0.8 * _cdf((0.70 + 0.2 * t1 - r2) / (0.35 + 0.4 * sz)))
            chrom = 0.0
            if plate[a] > 0.0:
                # Condensed chromosomes: one plate, or two that move apart
                l = qx * axis[a, 0] + qy * axis[a, 1] + qz * axis[a, 2]
                rho2 = qx * qx + qy * qy + qz * qz - l * l
                l -= sep[a]
                chrom = plate[a] * _cdf((1.15 + 0.35 * t1 - abs(l)) / (0.35 + 0.3 * sz)) \
                    * _cdf((3.9 + 0.5 * t2 - math.sqrt(max(rho2, 0.0))) / (0.6 + 0.4 * sz))
            if want == 1:
                ves = (0.42 * _cdf((t1 - 1.15) * 2.2) + 0.40 * _cdf((t0 - 1.25) * 2.0)) * (1.0 - nuc)
                lens = min(e, reach[a] - d1, 3.0) * (1.0 / 3.0)
                s = 0.20 * lens * (2.0 - lens) + 0.13 * t2 + 0.07 * t1 + 0.05 * t0 * (1.0 - nuc) \
                    - ves + 0.21 * nuc - 0.18 * nucleolus - 0.62 * chrom
                s = bright[a] * max(0.85 + own * (s - 0.05), 0.0)
                cal[v, u] = (s * wa + 0.85 * bright[b] * wb) * (1.0 - 0.72 * mem * cov)
            else:
                g = grain[a]
                body = 1.0 - 0.75 * nuc
                n = dens[a] * (1.0 + own * (0.14 * g * t2 + (0.17 * t1 + 0.20 * t0) * g * body
                                            - 0.17 * nuc + 0.42 * nucleolus + 0.5 * chrom))
                # Every cell is a small lens: thickest in its middle
                lens = min(e, reach[a] - d1, 3.6) * (1.0 / 3.6)
                phase[v, u] = n * wa + dens[b] * wb + (0.60 * lens * (2.0 - lens) - (0.07 + 0.16 * warp[v, u, 3]) * mem) * cov
                spots = 0.6 * _cdf((t1 - 1.0) * 1.8) + 0.9 * _cdf((t0 - 1.1) * 1.6)
                # The sign of the line along a contact depends on how the membranes lie: it comes and goes
                line = mem * (0.048 + 0.085 * warp[v, u, 3])
                dark[v, u] = (own * (0.20 * g * spots * body + 0.08 * chrom + 0.05 * nucleolus + 0.02 * g) + line) * cov


@njit(cache=True, nogil=True, fastmath=True)
def splat_nuclei(img, x0, y0, px, cx, cy, amp, sig, rad, frag, fsize, spread, seedoff, tex, t, smax):
    """Dead nuclei: condensed lumps that break into fragments; ``sig`` is the blur (um)."""
    h, w = img.shape
    for c in range(cx.shape[0]):
        if amp[c] <= 0.002:
            continue
        s, r, sp = sig[c], rad[c], spread[c]
        if amp[c] * r * r < 0.5 * (r * r + 1.3 * s * s):      # lost in the background
            continue
        # With growing blur the fragments merge into one soft spot, and the texture disappears
        apart = min(max(3.4 - 2.0 * s / r, 0.0), 1.0)
        nk = 4 if apart > 0.0 else 1
        rough = min(max(2.0 - 2.0 * s / smax, 0.0), 1.0) if smax > 0.0 else 0.0
        L = r * (1.6 + 0.8 * sp) + 2.3 * s + px
        u0 = max(0, int((cx[c] - L - x0) / px))
        u1 = min(w, int((cx[c] + L - x0) / px) + 2)
        v0 = max(0, int((cy[c] - L - y0) / px))
        v1 = min(h, int((cy[c] + L - y0) / px) + 2)
        if u0 >= u1 or v0 >= v1:
            continue
        o = seedoff[c]
        for v in range(v0, v1):
            y = y0 + v * px - cy[c]
            for u in range(u0, u1):
                x = x0 + u * px - cx[c]
                n1 = 0.0
                if rough > 0.0:
                    n1 = rough * _tri(tex, 1, x * 0.55 + o, y * 0.55 + 2.0 * o, 0.7 * o + 0.012 * t)
                best = 0.0
                for k in range(nk):
                    # fragments start inside one body and move apart while they shrink
                    rk = r * (1.0 - 0.6 * sp * (1.0 - fsize[c, k])) if k == 0 else r * (0.72 - sp * (0.72 - 0.72 * fsize[c, k]))
                    off = r * (0.05 + 0.20 * sp) if k == 0 else r * (0.22 + 0.50 * sp)
                    fx = frag[c, k, 0] * off
                    fy = frag[c, k, 1] * off
                    # lumps are oval, each with its own orientation
                    ox, oy = x - fx, y - fy
                    d2 = ox * ox + oy * oy + 0.45 * (ox * frag[c, k, 1] + oy * frag[c, k, 2]) ** 2
                    re = rk * (1.0 + 0.20 * n1)
                    m = re + 2.2 * s
                    if d2 >= m * m:
                        continue
                    d = math.sqrt(d2)
                    p = _cdf((re - d) / (s + 0.12))
                    p *= 0.62 + 0.38 * math.sqrt(max(0.0, 1.0 - d2 / (m * m)))
                    p *= rk * rk / (rk * rk + 1.3 * s * s)
                    if k > 0:
                        p *= apart
                    if p > best:
                        best = p
                if best > 0.0:
                    if rough > 0.0:
                        best *= 1.0 + 0.23 * rough * _tri(tex, 0, x * 1.7 + 3.0 * o, y * 1.7 + o, o + 0.02 * t) + 0.08 * n1
                    img[v, u] += amp[c] * best


@njit(cache=True, nogil=True, fastmath=True)
def splat_bodies(img, x0, y0, px, cx, cy, r, amp, sig, seedoff, rough, tex, t):
    """Loose cells and fragments in fluorescence: soft irregular balls."""
    h, w = img.shape
    for c in range(cx.shape[0]):
        if amp[c] <= 0.002:
            continue
        s = sig[c]
        L = 1.35 * r[c] + 2.3 * s + px
        u0 = max(0, int((cx[c] - L - x0) / px))
        u1 = min(w, int((cx[c] + L - x0) / px) + 2)
        v0 = max(0, int((cy[c] - L - y0) / px))
        v1 = min(h, int((cy[c] + L - y0) / px) + 2)
        o = seedoff[c]
        f = 2.2 / max(r[c], 0.6)
        g = amp[c] * r[c] * r[c] / (r[c] * r[c] + 1.4 * s * s)
        for v in range(v0, v1):
            y = y0 + v * px - cy[c]
            for u in range(u0, u1):
                x = x0 + u * px - cx[c]
                d2 = x * x + y * y
                if d2 > L * L:
                    continue
                n = _tri(tex, 1, x * f + o, y * f + 1.7 * o, 0.05 * t + o)
                re = r[c] * (1.0 + rough[c] * n)
                m = re + 2.2 * s
                p = _cdf((re - math.sqrt(d2)) / (s + 0.15))
                img[v, u] += g * p * (0.55 + 0.45 * math.sqrt(max(0.0, 1.0 - d2 / (m * m)))) * (1.0 + 0.12 * n)


@njit(cache=True, nogil=True, fastmath=True)
def splat_refractile(img, x0, y0, px, cx, cy, dz, r, amp, absb, seedoff, rough, tex, t, tan, sxy):
    """Loose bodies in transmitted light (log intensity).

    In focus a small ball shows a dark outline and a bright middle.  Away from the focus it
    becomes a ring that widens and pales; bright and dark swap sides with the sign of ``dz``.
    """
    h, w = img.shape
    for c in range(cx.shape[0]):
        if amp[c] <= 0.002:
            continue
        a = dz[c]
        far = abs(a)
        rc = r[c]
        s = math.sqrt(sxy * sxy + (0.42 * tan * far) ** 2)
        ring = math.sqrt(rc * rc + (0.55 * tan * far) ** 2)
        wd = 0.10 * rc + 0.9 * s
        g = amp[c] * rc / (rc + 0.9 * tan * far + 0.02 * tan * far * far + 0.5 * sxy)
        ab = absb[c] * rc * rc / (rc * rc + 2.0 * s * s)
        if g < 0.004 and ab < 0.004:
            continue
        L = 1.5 * ring + 3.6 * wd
        u0 = max(0, int((cx[c] - L - x0) / px))
        u1 = min(w, int((cx[c] + L - x0) / px) + 2)
        v0 = max(0, int((cy[c] - L - y0) / px))
        v1 = min(h, int((cy[c] + L - y0) / px) + 2)
        if u0 >= u1 or v0 >= v1:
            continue
        side = a / (far + 3.0)                    # -1 .. 1, continuous through the focus
        o = seedoff[c]
        f = 2.0 / max(rc, 0.7)
        det = 1.0 / (1.0 + (tan * far / (0.35 * rc + 0.3)) ** 2)      # internal detail fades first
        iw = 1.0 / wd
        # Rarely a perfect ball: oval, lumpy, with a granular inside once it has died
        stretch = 1.6 * rough[c] * rc / ring
        ca, sa = math.cos(5.0 * o), math.sin(5.0 * o)
        gr = 0.6 + 5.0 * rough[c]
        for v in range(v0, v1):
            y = y0 + v * px - cy[c]
            for u in range(u0, u1):
                x = x0 + u * px - cx[c]
                d2 = x * x + y * y
                if d2 > L * L:
                    continue
                n = _tri(tex, 1, x * f + o, y * f + 1.7 * o, 0.05 * t + o)
                along = (ca * x + sa * y) ** 2
                e = (math.sqrt(d2 + stretch * (along - 0.5 * d2)) - ring * (1.0 + rough[c] * n)) * iw
                lit = 1.0 + 0.30 * (0.8 * x - 0.6 * y) / L + 0.8 * rough[c] * n     # the lamp is never centred perfectly
                q = e * e
                rim = 1.0 / (1.0 + 0.5 * q * (1.0 + 0.5 * q))
                q = (e - 2.2) ** 2
                halo = 1.0 / (1.0 + 0.4 * q * (1.0 + 0.4 * q))
                core = _cdf(-e - 0.8)
                val = -(0.66 - 0.30 * side) * rim * lit + (0.24 + 0.16 * side) * halo * (2.0 - lit) + (0.20 - 0.40 * side) * core
                if det > 0.05:
                    grains = max(0.0, _tri(tex, 0, x * 1.9 + o, y * 1.9 - o, o + 0.04 * t) - 0.2)
                    val += det * core * gr * (0.22 * n - 0.34 * grains)
                img[v, u] += g * val - ab * _cdf(-e)


@njit(cache=True, nogil=True, fastmath=True)
def project(tau, path, height, x0, y0, px, z0, pos, r, mu, share, spread):
    """Sums along the axis on a coarse grid: optical depth, um of tissue below the focus, um in total.

    Every cell adds its own volume, so the maps change smoothly when cells move, leave or dissolve.
    """
    h, w = tau.shape
    for c in range(pos.shape[0]):
        if share[c] <= 0.0:
            continue
        R = r[c] * 1.18
        S = R + spread
        u0 = max(0, int((pos[c, 0] - S - x0) / px))
        u1 = min(w, int((pos[c, 0] + S - x0) / px) + 2)
        v0 = max(0, int((pos[c, 1] - S - y0) / px))
        v1 = min(h, int((pos[c, 1] + S - y0) / px) + 2)
        # conserve the cell's volume on the widened footprint
        length = share[c] * 4.0 / 3.0 * math.pi * R ** 3 / (math.pi * S * S * 0.5)
        below = min(max(0.5 + (z0 - pos[c, 2]) / (2.0 * R), 0.0), 1.0)
        for v in range(v0, v1):
            dy = y0 + v * px - pos[c, 1]
            for u in range(u0, u1):
                dx = x0 + u * px - pos[c, 0]
                q = 1.0 - (dx * dx + dy * dy) / (S * S)
                if q > 0.0:
                    tau[v, u] += mu[c] * length * q
                    path[v, u] += below * length * q
                    height[v, u] += length * q


@njit(cache=True, nogil=True, fastmath=True)
def sheet_transmission(mu, px, left, right):
    """Light sheet entering from both sides: every absorbing cell casts a faint stripe."""
    h, w = mu.shape
    out = np.empty((h, w), np.float32)
    for v in range(h):
        s = 0.0
        for u in range(w):
            s += mu[v, u] * px
            out[v, u] = left * math.exp(-s)
        s = 0.0
        for u in range(w - 1, -1, -1):
            s += mu[v, u] * px
            out[v, u] += right * math.exp(-s)
    return out


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return img if sigma < 0.25 else cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


class Plane:
    """One optical section: the part of a pixel grid that holds tissue."""

    __slots__ = ("grid", "u0", "v0", "x0", "y0", "px", "z", "h", "w", "f1", "f2", "i1", "i2", "warp", "sxy", "sz")

    @property
    def shape(self):
        return self.h, self.w

    @property
    def slice(self):
        return slice(self.v0, self.v0 + self.h), slice(self.u0, self.u0 + self.w)

    def paste(self, field: np.ndarray) -> np.ndarray:
        """Put a field of this section into its full grid."""
        if (self.h, self.w) == self.grid.shape:
            return field
        out = np.zeros(self.grid.shape, np.float32)
        out[self.slice] = field
        return out


class SectionRenderer:
    """Cuts and shades planes of the current specimen.  Holds no biological state."""

    def __init__(self, seed: int):
        self.warp_vol = make_noise(seed * 7 + 1, (2.6, 2.6, 2.6, 2.0))
        self.tex_vol = make_noise(seed * 7 + 2, (1.45, 1.9, 1.35))

    def cut(self, c: dict, grid, z: float, sxy: float, sz: float, margin: float = 0.0) -> Plane | None:
        """Section the cells ``c`` (see ``SpheroidSim._specimen``) on ``grid`` at height ``z``."""
        px, lo, hi = grid.px, c["lo"], c["hi"]
        u0 = max(0, int((lo[0] - margin - grid.x0) / px))
        v0 = max(0, int((lo[1] - margin - grid.y0) / px))
        u1 = min(grid.w, int((hi[0] + margin - grid.x0) / px) + 1)
        v1 = min(grid.h, int((hi[1] + margin - grid.y0) / px) + 1)
        w, h = u1 - u0, v1 - v0
        if w < 4 or h < 4:
            return None
        p = Plane()
        p.grid, p.u0, p.v0, p.w, p.h, p.px, p.z = grid, u0, v0, w, h, px, z
        p.x0, p.y0 = grid.x0 + u0 * px, grid.y0 + v0 * px
        p.sxy, p.sz = sxy, sz
        # The bending of the contacts varies over several um: compute it coarsely, interpolate
        step = 1.3 if px < 0.7 else max(1.5 * px, 2.2)
        gw, gh = int((w - 1) * px / step) + 2, int((h - 1) * px / step) + 2
        g = np.empty((gh, gw, 4), np.float32)
        warp_field(g, p.x0, p.y0, step, z, c["R"], c["t"], self.warp_vol, 1.05, 0.60)
        m = np.array([[px / step, 0, 0], [0, px / step, 0]], np.float32)
        p.warp = cv2.warpAffine(g, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
        p.f1, p.f2 = np.empty((h, w), np.float32), np.empty((h, w), np.float32)
        p.i1, p.i2 = np.empty((h, w), np.int32), np.empty((h, w), np.int32)
        raster_section(p.f1, p.f2, p.i1, p.i2, p.x0, p.y0, px, z, c["pos"], c["M"], c["rad"], c["zone"], c["bleb"],
                       c["alpha"], c["sis"], c["link"], p.warp, 1.6 * sz)
        return p

    def shade(self, c: dict, p: Plane, fluorescence: bool):
        """Calcein brightness, or (refractive index, absorption), of a section."""
        out = np.zeros((p.h, p.w), np.float32)
        dark = out if fluorescence else np.zeros((p.h, p.w), np.float32)
        shade(out, out, dark, p.f1, p.f2, p.i1, p.i2, p.x0, p.y0, p.px, p.z, c["pos"], c["M"], c["reach"],
              c["R"], p.warp, c["t"], p.sxy, p.sz, self.tex_vol, c["cal"], c["dens"], c["grain"], c["alpha"],
              c["toff"], c["noff"], c["nrad"], c["nucv"], c["plate"], c["axis"], c["sep"], 1 if fluorescence else 0,
              2 if p.px < 0.4 else 1 if p.px < 0.7 else 0)
        return out if fluorescence else (out, dark)
