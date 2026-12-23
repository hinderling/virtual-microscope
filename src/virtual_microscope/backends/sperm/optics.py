"""Image formation for thin, transparent swimmers: point kernels instead of painted shapes.

A sperm cell is a weak phase object, so its phase-contrast image is *linear* in the optical path
it adds.  Every structure (flagellum, head, granule, leukocyte) is therefore drawn as a cloud of
small phase-mass points, and each point adds the microscope's own response at its own depth.
Everything a painted sprite has to fake then comes for free: fringes and rings of cells that swim
out of focus, a tail that is sharp where it crosses the focal plane and soft elsewhere, the dark
halo, tails that add up where they cross, and the white flash of a head seen edge-on (the same
mass projected onto a narrower strip).

The kernels are computed once per objective from the optics:

* negative phase contrast: annular condenser + attenuating, phase-shifting ring in the back focal
  plane (weak-object transfer function, exact defocus phase),
* epifluorescence: incoherent defocused pupil,
* plain optical path (for the rig's own brightfield / DIC / darkfield engine): Gaussian.

``KernelSet.table[iz, ib, iq]`` is indexed by depth, object size / motion blur and squared radius.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

# Depth levels: asinh-spaced, 0.025 um steps in focus, coarse far away.
N_Z = 225
_Z_SCALE = 0.9
Z_MAX = 20.0
_Z_STEP = math.asinh(Z_MAX / _Z_SCALE) / (N_Z // 2)

# Gaussian size of the object point (um): finite structure size and motion blur share this axis.
_BLUR_0 = 0.14
_BLUR_RATIO = 1.42
N_BLUR = 10
BLUR_UM = np.concatenate([[0.0], _BLUR_0 * _BLUR_RATIO ** np.arange(N_BLUR - 1)])
N_Q = 384

# (NA, wavelength) per magnification.  100x is kept below an oil lens so that a beating tail
# (several um tall) does not vanish completely.
_PHASE_NA = {10: 0.28, 20: 0.45, 40: 0.65, 100: 0.95}
_FLUO_NA = {10: 0.30, 20: 0.50, 40: 0.75, 100: 1.05}
_N_MEDIUM = 1.337


def _j0(x: np.ndarray) -> np.ndarray:
    """Bessel J0 (Abramowitz & Stegun 9.4.1 / 9.4.3), avoids a SciPy import."""
    ax = np.abs(x)
    y = (np.minimum(ax, 3.0) / 3.0) ** 2
    small = 1.0 + y * (-2.2499997 + y * (1.2656208 + y * (-0.3163866 + y * (
        0.0444479 + y * (-0.0039444 + y * 0.0002100)))))
    z = 3.0 / np.maximum(ax, 3.0)
    f0 = 0.79788456 + z * (-0.00000077 + z * (-0.00552740 + z * (-0.00009512 + z * (
        0.00137237 + z * (-0.00072805 + z * 0.00013558)))))
    t0 = ax - 0.78539816 + z * (-0.04166397 + z * (-0.00003954 + z * (0.00262573 + z * (
        -0.00054125 + z * (-0.00029333 + z * 0.00013558)))))
    return np.where(ax < 3.0, small, f0 * np.cos(t0) / np.sqrt(np.maximum(ax, 3.0)))


def z_levels() -> np.ndarray:
    """Defocus (um) of every depth level; positive = object above the focal plane."""
    return _Z_SCALE * np.sinh((np.arange(N_Z) - N_Z // 2) * _Z_STEP)


class KernelSet:
    """Radial point responses for one objective and one contrast mode."""

    __slots__ = ("table", "radius_px", "near_sum", "scale")

    def __init__(self, table, radius_px, near_sum, scale):
        self.table = table          # float32 (N_Z, N_BLUR, N_Q), sampled uniformly in r^2
        self.radius_px = radius_px  # float32 (N_Z, N_BLUR)
        self.near_sum = near_sum    # float32 (N_Z, N_BLUR): integral, balanced by the wide halo
        self.scale = scale


def _phase_transfer(na: float, lam: float, freqs: np.ndarray, zs: np.ndarray) -> np.ndarray:
    """Weak-phase transfer function T(z, f) of negative phase contrast."""
    ring, src_half, conj_half, amp = 0.52 * na, 0.055 * na, 0.10 * na, 0.48
    theta = (np.arange(40) + 0.5) * np.pi / 40.0
    rho = ring + src_half * np.array([-0.67, 0.0, 0.67])
    px = (rho[:, None] * np.cos(theta)).ravel()
    py = (rho[:, None] * np.sin(theta)).ravel()

    def pupil(qx, qy):
        q = np.hypot(qx, qy)
        inside = q < na
        on_ring = np.abs(q - ring) < conj_half
        w = np.sqrt(np.maximum(_N_MEDIUM ** 2 - q ** 2, 0.0)) - _N_MEDIUM
        # Residual spherical aberration of a water film under a coverslip: this is what makes
        # cells above and below the focal plane look different.
        sph = 0.16 * (q / na) ** 4
        return np.where(on_ring, amp * 1j, 1.0) * np.exp(2j * np.pi * sph) * inside, w

    p0, w0 = pupil(px, py)
    fl = freqs[:, None] * lam
    pp, wp = pupil(px + fl, py + 0.0 * fl)
    pm, wm = pupil(px - fl, py + 0.0 * fl)
    out = np.empty((len(zs), len(freqs)))
    for i, z in enumerate(zs):
        k = 2.0 * np.pi / lam * z
        a = np.conj(p0) * pp * np.exp(1j * k * (wp - w0))
        b = p0 * np.conj(pm) * np.exp(-1j * k * (wm - w0))
        out[i] = np.real(1j * (a - b)).mean(axis=1)
    return out / amp ** 2 * amp  # contrast relative to the attenuated background, unit order 1


def _build(kind: str, objective: int, scale: float) -> KernelSet:
    zs = z_levels()
    na = (_PHASE_NA if kind == "phase" else _FLUO_NA).get(objective, 0.45)
    lam = 0.55 if kind == "phase" else 0.46
    spread = na / math.sqrt(_N_MEDIUM ** 2 - na ** 2)

    base = {"phase": 2.6, "fluo": 2.2, "opd": 1.4}[kind] * (0.45 / na) ** 0.5
    radius = base + spread * np.abs(zs)[:, None] * (1.45 if kind == "phase" else 1.15) + 2.2 * BLUR_UM[None, :]
    radius = np.minimum(np.maximum(radius, 2.6 / scale), 15.0)

    nf = 180
    fmax = na / lam * (1.6 if kind == "phase" else 2.0)
    fmax = min(fmax, 3.2)
    freqs = (np.arange(nf) + 0.5) * fmax / nf
    df = fmax / nf
    pix = 1.0 / scale
    # Camera pixels integrate over their area.
    pixel_mtf = np.exp(-0.5 * (2.0 * np.pi * freqs * pix * 0.30) ** 2)

    if kind == "phase":
        transfer = _phase_transfer(na, lam, freqs, zs)
        # The lamp is not monochromatic and the ring has a soft edge: fringes wash out with depth.
        transfer = transfer * np.exp(-2.0 * (np.pi * np.outer(0.11 * na * np.abs(zs), freqs)) ** 2)
    elif kind == "fluo":
        # Incoherent OTF from the defocused pupil: PSF on a fine radial grid, then Hankel transform.
        rho = (np.arange(96) + 0.5) / 96.0 * na
        r = (np.arange(260) + 0.5) * 0.06
        bess = _j0(2.0 * np.pi / lam * np.outer(r, rho)) * rho
        w = np.sqrt(_N_MEDIUM ** 2 - rho ** 2)
        transfer = np.empty((len(zs), nf))
        hank = _j0(2.0 * np.pi * np.outer(freqs, r)) * r
        for i, z in enumerate(zs):
            # einsum, not BLAS: Accelerate can read past small double arrays.
            re = np.einsum("ij,j->i", bess, np.cos(2 * np.pi / lam * z * w))
            im = np.einsum("ij,j->i", bess, np.sin(2 * np.pi / lam * z * w))
            psf = re ** 2 + im ** 2
            otf = np.einsum("ij,j->i", hank, psf)
            transfer[i] = otf / max(float((psf * r).sum()), 1e-12)
    else:
        sig = np.hypot(0.21 * lam / na * 1.3, 0.42 * spread * np.abs(zs))
        transfer = np.exp(-2.0 * (np.pi * np.outer(sig, freqs)) ** 2)

    table = np.empty((N_Z, len(BLUR_UM), N_Q), dtype=np.float32)
    near = np.empty((N_Z, len(BLUR_UM)), dtype=np.float32)
    rel = np.arange(N_Q) / (N_Q - 1.0)          # r^2 / R^2
    taper = np.clip((1.0 - np.sqrt(rel)) / 0.30, 0.0, 1.0)
    taper = taper * taper * (3.0 - 2.0 * taper)
    # Hankel transform of all depths at once on one radial grid, then resample per kernel.
    r_grid = np.linspace(0.0, float(radius.max()), 420)
    hankel = _j0(2.0 * np.pi * np.outer(r_grid, freqs)) * (freqs * pixel_mtf * 2.0 * np.pi * df)[None, :]
    for ib, blur in enumerate(BLUR_UM):
        profiles = np.einsum(
            "rf,zf->zr", hankel, transfer * np.exp(-2.0 * (np.pi * freqs * blur) ** 2)[None, :])
        for iz in range(N_Z):
            rad = radius[iz, ib]
            k = np.interp(rad * np.sqrt(rel), r_grid, profiles[iz]) * taper
            table[iz, ib] = k
            near[iz, ib] = np.pi * rad ** 2 * float(k.mean())
    return KernelSet(table, (radius * scale).astype(np.float32), near, float(scale))


_CACHE: dict[tuple[str, int, float], KernelSet] = {}


def kernels(kind: str, objective: int, scale: float) -> KernelSet:
    """Cached kernels for ``kind`` in {'phase', 'fluo', 'opd'}; units 1/um^2."""
    key = (kind, int(objective), round(float(scale), 4))
    if key not in _CACHE:
        _CACHE[key] = _build(*key)
    return _CACHE[key]


@njit(cache=True, nogil=True, inline="always")
def z_index(z: float, dither: float = 0.5) -> int:
    """Depth level for a defocus ``z`` (um).

    ``dither`` in [0, 1) is a fixed number per sample point.  Neighbouring samples round up or
    down differently, so a whole structure moves through the levels without visible steps.
    """
    i = int(math.floor(math.asinh(z / _Z_SCALE) / _Z_STEP + dither)) + N_Z // 2
    return 0 if i < 0 else (N_Z - 1 if i > N_Z - 1 else i)


@njit(cache=True, nogil=True, inline="always")
def _blur_level(sigma: float) -> float:
    if sigma < _BLUR_0:
        return sigma / _BLUR_0
    return min(1.0 + math.log(sigma / _BLUR_0) / math.log(_BLUR_RATIO), N_BLUR - 1.0)


@njit(cache=True, nogil=True, inline="always")
def blur_index(sigma: float) -> int:
    """Nearest size level for a Gaussian sigma (um); for things whose size never changes."""
    return int(_blur_level(sigma) + 0.5)


@njit(cache=True, nogil=True, fastmath=True)
def splat(img, low, low_div, x, y, mass, row, radius, near):
    """Add one point of ``mass`` at pixel (x, y); ``low`` collects the wide-halo source."""
    h, w = img.shape
    x0 = int(math.ceil(x - radius))
    x1 = int(math.floor(x + radius))
    y0 = int(math.ceil(y - radius))
    y1 = int(math.floor(y + radius))
    if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
        return
    lx = int((x + 0.5) / low_div)
    ly = int((y + 0.5) / low_div)
    if 0 <= lx < low.shape[1] and 0 <= ly < low.shape[0]:
        low[ly, lx] += mass * near
    x0 = max(x0, 0)
    y0 = max(y0, 0)
    x1 = min(x1, w - 1)
    y1 = min(y1, h - 1)
    r2 = np.float32(radius * radius)
    inv = np.float32((row.shape[0] - 1) / (radius * radius))
    m = np.float32(mass)
    top = row.shape[0] - 2
    for j in range(y0, y1 + 1):
        dy2 = np.float32((j - y) * (j - y))
        for i in range(x0, x1 + 1):
            dx = np.float32(i - x)
            q = dx * dx + dy2
            if q < r2:
                t = q * inv
                k = int(t)
                if k > top:
                    k = top
                f = t - np.float32(k)
                img[j, i] += m * (row[k] + f * (row[k + 1] - row[k]))


@njit(cache=True, nogil=True)
def splat_blurred(img, low, low_div, x, y, mass, sigma, table, radius, near):
    """:func:`splat` for a point of changing size (motion blur, a head seen from the side).

    The mass is shared between the two neighbouring size levels, so the size changes without steps
    and without giving neighbouring points visibly different kernels.
    """
    f = _blur_level(sigma)
    i = min(int(f), N_BLUR - 2)
    f -= i
    if f < 0.98:
        splat(img, low, low_div, x, y, mass * (1.0 - f), table[i], radius[i], near[i])
    if f > 0.02:
        splat(img, low, low_div, x, y, mass * f, table[i + 1], radius[i + 1], near[i + 1])
