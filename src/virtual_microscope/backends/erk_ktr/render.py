"""Cell renderer: fast, photorealistic viewport-direct microscopy rendering.

Cells are mapped straight from world coordinates into camera pixels
(magnification and binning folded into one ``scale``), so rendering cost scales
with *visible* cells and camera pixels rather than total slide size.

Optical & Biological Model
--------------------------
* **Cortical-tension morphology**: 32-vertex focal-adhesion polygons with sharp
  adhesion cusps, concave catenary tension arcs, delicate clustered lamellar
  micro-ruffles, trailing retraction fibres, and occasional rounded-up
  phase-bright refractile cells.
* **3D cell height dome** ``T``: continuous radial/boundary height profile
  thickest at the perinuclear mound and tapering smoothly down to softly
  feathered translucent peripheral lamellipodia.
* **Slope-driven Zernike phase contrast** (mode 0): bright halos sit strictly
  OUTSIDE steep concave tension margins and genuinely phase-bright rounded
  cells (near-zero halo on flat lamellipodia), crisp dark nuclear envelope rim,
  irregular varied nucleoli, mottled nucleoplasm, continuous cytoskeletal/
  vesicular cytoplasmic texture (no stenciled collar), and asymmetric
  perinuclear clusters mixing dark granules with refractile vesicles.
* **H2B-miRFP670** (mode 1): unclipped ovoid nuclei with fine high-frequency
  heterochromatin texture, bright perinucleolar heterochromatin rims, crisp
  dark H2B-excluded nucleolar voids, and polyclonal expression diversity.
* **optoFGFR-mVenus** (mode 2): razor-thin additive plasma-membrane contours
  (bright double-intensity junctional seams at cell-cell contacts), delicate
  clustered marginal micro-ruffles, a cohesive lacy/reticular polarized
  juxtanuclear Golgi cloud, and sub-micron diffraction-limited endocytic
  vesicles (no chunky confetti blobs).
* **ERK-KTR-mScarlet3** (mode 4): unclipped kinase translocation reporter
  following the 3D cell height dome — resting cells show textured ovoid nuclei
  with organically varied nucleolar exclusion voids inside dim spread
  cytoplasm; active cells show clean dark ovoid nuclear voids surrounded by
  bright cytoplasm with fine ER/cytoskeletal negative-stain micro-texture
  tapering smoothly into softly feathered thin lamellipodia.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.backends.erk_ktr.optics import blur
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

# Upsample 32 vertices -> 96 points with cusp-preserving interpolation
_SMOOTH_PTS = 96
_ANG_F = np.linspace(0.0, 2 * np.pi, _SMOOTH_PTS, endpoint=False)
_COS_F, _SIN_F = np.cos(_ANG_F), np.sin(_ANG_F)

# Smooth 6-level 3D cell height dome (perinuclear mound -> thin translucent lamellipodia)
_T_SCALES = (1.0, 0.84, 0.68, 0.54, 0.42, 0.30)
_T_LEVELS = (0.08, 0.21, 0.41, 0.65, 0.86, 1.00)

_EXPR_MAX = 1.75
_TEX_UM = 192.0
_TEX_PX_PER_UM = 4.0

_W_LIN_CACHE: dict[tuple[int, int], np.ndarray] = {}
_W_CR_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _linear_matrix(nv: int, npts: int) -> np.ndarray:
    """(nv, npts) periodic linear weights — preserves sharp focal-adhesion cusps."""
    key = (nv, npts)
    W = _W_LIN_CACHE.get(key)
    if W is None:
        t = np.arange(npts) * nv / npts
        i0 = np.floor(t).astype(int) % nv
        fr = t - np.floor(t)
        W = np.zeros((nv, npts), dtype=np.float64)
        idx = np.arange(npts)
        W[i0, idx] += 1.0 - fr
        W[(i0 + 1) % nv, idx] += fr
        _W_LIN_CACHE[key] = W
    return W


def _catmull_matrix(nv: int, npts: int) -> np.ndarray:
    """(nv, npts) periodic Catmull-Rom weights — used for smooth ovoid nuclei."""
    key = (nv, npts)
    W = _W_CR_CACHE.get(key)
    if W is None:
        t_all = np.arange(npts) * nv / npts
        i1 = np.floor(t_all).astype(int) % nv
        u = t_all - np.floor(t_all)
        u2 = u * u
        u3 = u2 * u
        w0 = -0.5 * u3 + u2 - 0.5 * u
        w1 = 1.5 * u3 - 2.5 * u2 + 1.0
        w2 = -1.5 * u3 + 2.0 * u2 + 0.5 * u
        w3 = 0.5 * u3 - 0.5 * u2
        W = np.zeros((nv, npts), dtype=np.float64)
        idx = np.arange(npts)
        W[(i1 - 1) % nv, idx] += w0
        W[i1, idx] += w1
        W[(i1 + 1) % nv, idx] += w2
        W[(i1 + 2) % nv, idx] += w3
        _W_CR_CACHE[key] = W
    return W


def _smooth_pts(center: np.ndarray, angles: np.ndarray, radii: np.ndarray,
                scale: float = 1.0) -> np.ndarray:
    """Periodic upsampling of vertex radii -> float polygon in output px."""
    nv = len(radii)
    W = _linear_matrix(nv, _SMOOTH_PTS)
    r_f = (radii @ W) * scale
    pts = np.empty((_SMOOTH_PTS, 2), np.float64)
    pts[:, 0] = center[0] + _COS_F * r_f
    pts[:, 1] = center[1] + _SIN_F * r_f
    return pts


def _smooth_polygon(center, angles, radii, scale: float = 1.0) -> np.ndarray:
    """int32 version of :func:`_smooth_pts` (for cv2 drawing)."""
    return np.rint(_smooth_pts(center, angles, radii, scale)).astype(np.int32)


def _toward(pts: np.ndarray, anchor: np.ndarray, s: float) -> np.ndarray:
    """int32 polygon ``pts`` scaled by ``s`` toward ``anchor``."""
    return np.rint(anchor + s * (pts - anchor)).astype(np.int32)


def _nucleus(c, center_px: np.ndarray, scale: float):
    """Ovoid nucleus of cell ``c``: (centre px, float polygon px, mean radius px)."""
    lk = CellRenderer.look(c)
    base = float(c.base_r)
    axis = float(getattr(c, "major_axis", lk.nuc_angle))
    ca = np.cos(c.angles - axis)
    sa = np.sin(c.angles - axis)
    a_ax = np.sqrt(lk.nuc_aspect)
    b_ax = 1.0 / a_ax
    ell = 1.0 / np.sqrt((ca / a_ax) ** 2 + (sa / b_ax) ** 2)
    r_n = (lk.nuc_scale * base) * ell * (
        1.0 + 0.03 * np.cos(3.0 * (c.angles - axis) + lk.nuc_phase)
    )
    r_n = np.minimum(r_n, 0.76 * np.asarray(c.r))
    pos = center_px
    m = getattr(c, "motion", None)
    if m is not None:
        speed = float(np.hypot(m[0], m[1]))
        if speed > 1e-3:
            lag = 0.08 * base * min(1.0, speed / 1.5) * scale
            pos = center_px - (m / speed) * lag
    nv = len(r_n)
    W = _catmull_matrix(nv, _SMOOTH_PTS)
    rn_f = (r_n @ W) * scale
    pts = np.empty((_SMOOTH_PTS, 2), np.float64)
    pts[:, 0] = pos[0] + _COS_F * rn_f
    pts[:, 1] = pos[1] + _SIN_F * rn_f
    return pos, pts, float(r_n.mean()) * scale


def _nucleus_polygon(c, center_px: np.ndarray, scale: float) -> np.ndarray:
    """int32 nucleus outline (see :func:`_nucleus`)."""
    return np.rint(_nucleus(c, center_px, scale)[1]).astype(np.int32)


def _geometry(vis, looks, scale: float, npts: int, sim_time: float = 0.0):
    """Vectorized focal-adhesion cell bodies & smooth ovoid nuclei."""
    cells = [c for c, _ in vis]
    centers = np.array([p for _, p in vis], dtype=np.float64)
    r = np.array([c.r for c in cells], dtype=np.float64)
    nv = r.shape[1]
    base = np.array([float(c.base_r) for c in cells], dtype=np.float64)
    motion = np.array([getattr(c, "motion", np.zeros(2)) for c in cells], dtype=np.float64)
    angles_v = cells[0].angles

    ang = np.arange(npts) * 2.0 * np.pi / npts
    cs, sn = np.cos(ang), np.sin(ang)
    W_lin = _linear_matrix(nv, npts)
    W_cr = _catmull_matrix(nv, npts)

    rb_lin = np.maximum(r @ W_lin, 0.25 * base[:, None])
    rb_cr = np.maximum(r @ W_cr, 0.25 * base[:, None])
    rb_base = 0.80 * rb_lin + 0.20 * rb_cr
    rel_r = rb_base / np.maximum(base[:, None], 1e-6)
    ruffle_phases = np.array([lk.ruffle_phase for lk in looks], dtype=np.float64)[:, None]
    is_round = np.array([bool(getattr(c, "is_rounded", False)) for c in cells])[:, None]
    wing_w = np.where(is_round, 0.0, np.clip((rel_r - 0.88) / 0.52, 0.0, 1.0))
    # Smooth time-correlated lamellar breathing & peripheral micro-ruffling
    breath_phase1 = ruffle_phases + 0.52 * sim_time
    breath_phase2 = -1.9 * ruffle_phases + 0.34 * sim_time
    micro_wave = 1.0 + wing_w * (
        0.028 * np.sin(11.0 * ang[None, :] + breath_phase1)
        + 0.019 * np.cos(17.0 * ang[None, :] + breath_phase2)
    ) + np.where(is_round, 0.0, 0.012 * np.sin(3.0 * ang[None, :] + ruffle_phases + 0.28 * sim_time))
    rb = rb_base * micro_wave * scale

    bodies = np.empty((len(cells), npts, 2), dtype=np.float64)
    bodies[..., 0] = centers[:, :1] + rb * cs
    bodies[..., 1] = centers[:, 1:] + rb * sn

    # Ovoid nuclei aligned with cell major axis, clamped safely inside concave waists
    axes = np.array([float(getattr(c, "major_axis", lk.nuc_angle))
                     for c, lk in zip(cells, looks)], dtype=np.float64)
    aspects = np.array([lk.nuc_aspect for lk in looks], dtype=np.float64)
    nscales = np.array([lk.nuc_scale for lk in looks], dtype=np.float64)
    nphases = np.array([lk.nuc_phase for lk in looks], dtype=np.float64)

    rel_a = angles_v[None, :] - axes[:, None]
    ca = np.cos(rel_a)
    sa = np.sin(rel_a)
    a_ax = np.sqrt(aspects)[:, None]
    b_ax = 1.0 / a_ax
    ell = 1.0 / np.sqrt((ca / a_ax) ** 2 + (sa / b_ax) ** 2)
    r_n = (nscales * base)[:, None] * ell * (
        1.0 + 0.03 * np.cos(3.0 * rel_a + nphases[:, None])
    )
    r_n = np.minimum(r_n, 0.76 * r)

    speed = np.hypot(motion[:, 0], motion[:, 1])
    lag = 0.08 * base * np.minimum(1.0, speed / 1.5) * scale
    unit = motion / np.maximum(speed, 1e-9)[:, None]
    ncent = centers - np.where(speed[:, None] > 1e-3, unit * lag[:, None], 0.0)

    rn = np.maximum(r_n @ W_cr, 0.14 * base[:, None]) * scale
    nuclei = np.empty_like(bodies)
    nuclei[..., 0] = ncent[:, :1] + rn * cs
    nuclei[..., 1] = ncent[:, 1:] + rn * sn
    return bodies, nuclei, ncent, r_n.mean(axis=1) * scale, rel_r


def _scaled(pts: np.ndarray, anchors: np.ndarray, s: float) -> list:
    """(n, k, 2) outlines scaled by ``s`` toward per-outline anchors -> int32 polys."""
    if s == 1.0:
        return list(np.rint(pts).astype(np.int32))
    a = anchors[:, None, :]
    return list(np.rint(a + s * (pts - a)).astype(np.int32))


def _paint(canvas: np.ndarray, polys, values, bins: int = 32) -> None:
    """Fill each polygon with its own value in [0, 1] on a uint8 canvas."""
    if not polys:
        return
    q = np.clip(np.rint(np.asarray(values, float) * bins), 0, bins).astype(int)
    for k in np.unique(q):
        if k == 0:
            continue
        group = [polys[i] for i in np.flatnonzero(q == k)]
        cv2.fillPoly(canvas, group, int(round(k * 255 / bins)),
                     lineType=cv2.LINE_AA)


def _rounded_square(center_px, half_px: float, corner_px: float,
                    n_arc: int = 12) -> np.ndarray:
    """int32 polygon of a rounded square in output pixels."""
    cx, cy = center_px
    hx = half_px - corner_px
    pts = []
    for sx, sy, a0 in ((1, 1, 0.0), (-1, 1, np.pi / 2),
                       (-1, -1, np.pi), (1, -1, 3 * np.pi / 2)):
        ang = np.linspace(a0, a0 + np.pi / 2, n_arc)
        pts.append(np.stack([cx + sx * hx + corner_px * np.cos(ang),
                             cy + sy * hx + corner_px * np.sin(ang)], 1))
    return np.rint(np.concatenate(pts)).astype(np.int32)


class _Look:
    """Static per-cell appearance traits (polyclonal expression, irregular nucleoli,
    polarized lacy Golgi cloud, sub-micron endocytic vesicles, refractile droplets)."""

    __slots__ = (
        "expr", "nucleoli", "chromocenters", "tex_off", "tex_off2", "tex_off3",
        "golgi", "golgi_strands", "endosomes", "lipid_droplets",
        "nuc_aspect", "nuc_scale", "nuc_angle", "nuc_phase",
        "rounding", "granule_gain", "filo_seed", "ruffle_phase",
    )

    def __init__(self, seed: int):
        rng = np.random.RandomState((int(seed) * 7919 + 17) % (2 ** 32))
        # Realistic polyclonal expression variability (~3-4x in mVenus & KTR, ~2.5x in H2B)
        # kept cleanly below 255 saturation so internal textures NEVER clip!
        self.expr = {
            1: float(np.clip(np.exp(rng.normal(0.0, 0.28)), 0.56, 1.48)),  # miRFP (H2B)
            2: float(np.clip(np.exp(rng.normal(0.0, 0.44)), 0.32, 1.72)),  # mVenus (optoFGFR)
            4: float(np.clip(np.exp(rng.normal(0.0, 0.28)), 0.54, 1.45)),  # mScarlet (ERK-KTR)
        }
        self.nuc_aspect = float(rng.uniform(1.22, 1.56))
        self.nuc_scale = float(rng.uniform(0.35, 0.41))
        self.nuc_angle = float(rng.uniform(0.0, 2.0 * np.pi))
        self.nuc_phase = float(rng.uniform(0.0, 2.0 * np.pi))

        # 2–4 irregular, varied-size & varied-opacity nucleoli
        k = int(rng.choice([2, 2, 3, 3, 4]))
        placed: list[tuple[float, float, float, float, float, float]] = []
        for j in range(k):
            r_maj = rng.uniform(0.18, 0.25) if j == 0 else rng.uniform(0.10, 0.18)
            r_min = r_maj * rng.uniform(0.68, 0.94)
            tilt = float(rng.uniform(0.0, 180.0))
            opacity = float(rng.uniform(0.72, 1.0))
            for _ in range(24):
                ang = rng.uniform(0.0, 2.0 * np.pi)
                dist = rng.uniform(0.12, 0.55)
                px = dist * np.cos(ang)
                py = dist * np.sin(ang)
                if all(np.hypot(px - ox, py - oy) >= (r_maj + omaj + 0.13)
                       for ox, oy, omaj, _, _, _ in placed):
                    placed.append((float(px), float(py), float(r_maj),
                                   float(r_min), tilt, opacity))
                    break
        self.nucleoli = placed

        # 8–14 tiny heterochromatin chromocenter speckles inside nucleus
        n_cc = int(rng.randint(8, 15))
        self.chromocenters = [
            (
                float(rng.uniform(0.12, 0.74) * np.cos(a)),
                float(rng.uniform(0.12, 0.74) * np.sin(a)),
                float(rng.uniform(0.045, 0.085)),
                float(rng.uniform(0.45, 0.95)),
            )
            for a in rng.uniform(0.0, 2.0 * np.pi, size=n_cc)
        ]

        self.tex_off = rng.uniform(0.0, 0.5, size=2)
        self.tex_off2 = rng.uniform(0.0, 0.5, size=2)
        self.tex_off3 = rng.uniform(0.0, 0.5, size=2)

        # Polarized lacy/reticular Golgi ribbon cloud tightly hugging ONE pole of the nucleus
        # (short curved ribbons + dense fine cloud, NOT scattered chunky confetti!)
        self.golgi = float(rng.uniform(0.38, 0.48))
        n_strands = int(rng.randint(6, 11))
        self.golgi_strands = []
        for _ in range(n_strands):
            arc0 = float(rng.uniform(-0.62, 0.62))
            arc1 = arc0 + float(rng.uniform(-0.34, 0.34))
            rad0 = float(rng.uniform(0.38, 0.54))
            rad1 = rad0 + float(rng.uniform(-0.07, 0.09))
            amp = float(rng.uniform(0.45, 1.0))
            self.golgi_strands.append((arc0, rad0, arc1, rad1, amp))

        # 26–44 truly sub-micron diffraction-limited endocytic vesicles (size distribution:
        # mostly tiny 0.25-0.45 um pinpoints, biased near the Golgi pole)
        n_endo = int(rng.randint(26, 45))
        self.endosomes = []
        for _ in range(n_endo):
            a = float(rng.normal(0.0, 1.15) % (2.0 * np.pi))
            rad = float(rng.uniform(0.36, 0.96))
            # Sub-micron radius distribution (exponentially skewed toward tiny pinpoints)
            prad = float(np.clip(0.010 + rng.exponential(0.008), 0.010, 0.026))
            amp = float(rng.uniform(0.28, 0.85))
            self.endosomes.append((a, rad, prad, amp))

        # 18–32 perinuclear refractile lipid droplets & dense granules (phase contrast)
        n_lip = int(rng.randint(18, 33))
        self.lipid_droplets = []
        for _ in range(n_lip):
            a = float(rng.normal(0.0, 1.45) % (2.0 * np.pi))
            rad = float(rng.uniform(0.36, 0.88))
            prad = float(np.clip(0.014 + rng.exponential(0.011), 0.013, 0.036))
            is_bright = bool(rng.random() < 0.44)
            amp = float(rng.uniform(0.45, 1.0))
            self.lipid_droplets.append((a, rad, prad, is_bright, amp))

        self.rounding = float(rng.uniform(0.88, 1.14))
        self.granule_gain = float(rng.uniform(0.82, 1.32))
        self.filo_seed = int(rng.randint(0, 100000))
        self.ruffle_phase = float(rng.uniform(0.0, 2.0 * np.pi))


def _make_fft_tile(seed: int, n: int, sigma_px: float) -> np.ndarray:
    """Create a seamless periodic Gaussian-filtered noise tile (zero mean, unit std)."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n)
    g = np.exp(-2.0 * (np.pi * sigma_px) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    tile = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * g))
    return ((tile - tile.mean()) / max(float(tile.std()), 1e-6)).astype(np.float32)


def _make_fibrous_tile(seed: int, n: int) -> np.ndarray:
    """Create a subtle fine striated cytoskeletal/ER texture tile (zero mean, unit std)."""
    rng = np.random.default_rng(seed)
    kx = np.fft.fftfreq(n)[None, :]
    ky = np.fft.fftfreq(n)[:, None]
    # Fine anisotropic streaks (delicate cytoskeletal/ER texture) blended at two cross angles
    g1 = np.exp(-2.0 * (np.pi ** 2) * ((kx * 3.8) ** 2 + (ky * 0.9) ** 2))
    g2 = np.exp(-2.0 * (np.pi ** 2) * (((kx * 0.7 + ky * 0.7) * 3.2) ** 2 + ((-kx * 0.7 + ky * 0.7) * 0.95) ** 2))
    raw = rng.standard_normal((n, n))
    t = np.real(np.fft.ifft2(np.fft.fft2(raw) * (0.6 * g1 + 0.4 * g2)))
    return ((t - t.mean()) / max(float(t.std()), 1e-6)).astype(np.float32)


class CellRenderer:
    """Draws the wells and the cell population into a camera-sized image."""

    # Phase contrast (gray levels)
    PHASE_BG = 128
    PHASE_THICK = 27          # darkening across soma height
    PHASE_LAMELLA = 10        # translucent darkening of thin lamellipodial veil
    PHASE_EDGE_DARK = 9       # natural phase-dark rim along thin lamellipodia
    PHASE_NUC_LIGHT = 17      # smooth translucent nucleoplasm
    PHASE_NUCLEOLUS = 40      # sharp phase-dark nucleoli
    PHASE_GRANULE = 26        # fine perinuclear & cytoplasmic organelle texture
    PHASE_HALO = 280          # natural soft Zernike halo strictly outside steep rims
    HALO_UM = 1.65            # optical Zernike halo width
    PHASE_WALL, PHASE_WALL_EDGE = 88, 205
    WALL_EDGE_UM = 6.0
    WALL_BLUR_UM = 5.0

    # Fluorescence (gray levels at expression 1.0, exposure 50 ms) — calibrated
    # with headroom so high-expressing cells retain rich chromatin/nucleoplasmic
    # detail without flat 255 clipping!
    FLUO_BG = 5
    H2B = 112                 # unclipped H2B chromatin with sharp dark nucleolar voids
    MEMBRANE = 122
    # ERK-KTR (mode 4): visible resting cytosol + rich granular ERK-ON cytosol + soft PSF nuclear void
    KTR_CYTO_LO, KTR_CYTO_HI = 42, 128
    KTR_NUC_LO, KTR_NUC_HI = 29, 142
    LINE_UM = 0.65            # natural optical PSF plasma membrane width (um)

    def __init__(self, wells, well_half: float, corner_radius: float,
                 debris: np.ndarray | None = None):
        self.wells = np.asarray(wells, dtype=float)
        self.well_half = float(well_half)
        self.corner_radius = float(corner_radius)
        self.draw_walls = True
        self.debris = (np.zeros((0, 3)) if debris is None
                       else np.asarray(debris, float))
        self._debris_shapes = None
        self.last_visible: list = []
        self.fibres = (np.zeros((0, 2)), np.zeros(0, int), np.zeros(0))

        # Multi-scale seamless periodic tiles in world units
        n = int(_TEX_UM * _TEX_PX_PER_UM)
        self._tile_med = _make_fft_tile(4242, n, 1.05 * _TEX_PX_PER_UM)
        self._tile_fine = _make_fft_tile(9191, n, 0.42 * _TEX_PX_PER_UM)
        self._tile_micro = _make_fft_tile(13371, n, 0.19 * _TEX_PX_PER_UM)
        self._tile_fiber = _make_fibrous_tile(7777, n)
        self._tile_cache: dict[tuple[str, float], np.ndarray] = {}

    # ── appearance helpers ──────────────────────────────────────────────

    @staticmethod
    def look(c) -> _Look:
        """Lazily created static per-cell appearance traits."""
        lk = getattr(c, "_look", None)
        if lk is None:
            lk = _Look(getattr(c, "seed", 0))
            c._look = lk
        return lk

    def _get_tile(self, which: str, scale: float) -> np.ndarray:
        """Resample named texture tile to ``scale`` output px/um (cached)."""
        key = (which, round(scale, 4))
        tile = self._tile_cache.get(key)
        if tile is None:
            if which == "med":
                src = self._tile_med
            elif which == "fine":
                src = self._tile_fine
            elif which == "micro":
                src = self._tile_micro
            else:
                src = self._tile_fiber
            n = max(12, int(round(_TEX_UM * scale)))
            interp = (cv2.INTER_AREA if scale < _TEX_PX_PER_UM
                      else cv2.INTER_LINEAR)
            tile = cv2.resize(src, (n, n), interpolation=interp)
            std = float(tile.std())
            if std > 1e-4:
                tile = (tile / std).astype(np.float32)
            self._tile_cache[key] = tile
        return tile

    def _texture(self, shape, outlines, anchors, scale: float,
                 which: str = "med") -> np.ndarray:
        """World-anchored per-cell texture field (moves rigidly with each cell)."""
        h, w = shape
        tex = np.zeros((h, w), np.float32)
        tile = self._get_tile(which, scale)
        n = tile.shape[0]
        for c, pts, a in zip(self.last_visible, outlines, anchors):
            x0 = max(0, int(pts[:, 0].min()) - 1)
            y0 = max(0, int(pts[:, 1].min()) - 1)
            x1 = min(w, int(pts[:, 0].max()) + 2)
            y1 = min(h, int(pts[:, 1].max()) + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            lk = self.look(c)
            if which == "med":
                off = lk.tex_off
            elif which in ("fine", "fiber"):
                off = lk.tex_off2
            else:
                off = lk.tex_off3
            ox, oy = (off * n).astype(int)
            ix = (np.arange(x0, x1) - int(round(a[0])) + ox) % n
            iy = (np.arange(y0, y1) - int(round(a[1])) + oy) % n
            tex[y0:y1, x0:x1] = tile[iy[:, None], ix[None, :]]
        return tex

    # ── geometry & static features ──────────────────────────────────────

    def _visible(self, cells, origin, scale, shape):
        """Yield (cell, centre_px) for every cell touching the camera frame."""
        h, w = shape
        for c in cells:
            m = float(c.r.max()) * scale * 1.55 + 8 * scale + 2
            x = (c.center[0] - origin[0]) * scale
            y = (c.center[1] - origin[1]) * scale
            if -m <= x <= w + m and -m <= y <= h + m:
                yield c, np.array([x, y])

    def _draw_wells(self, img: np.ndarray, origin, scale: float) -> None:
        """Phase contrast: plastic outside wells, bright softened well edge (cached)."""
        key = (round(float(origin[0]), 3), round(float(origin[1]), 3),
               round(scale, 6), img.shape)
        cached = getattr(self, "_wall_cache", None)
        if cached is not None and cached[0] == key:
            img[:] = cached[1]
            return
        self._draw_wells_uncached(img, origin, scale)
        self._wall_cache = (key, img.copy())

    def _draw_wells_uncached(self, img: np.ndarray, origin, scale: float) -> None:
        h, w = img.shape
        if not getattr(self, "draw_walls", True):
            img[:] = self.PHASE_BG
            return
        img[:] = self.PHASE_WALL
        half_px = self.well_half * scale
        polys = []
        for cx, cy in self.wells:
            x, y = (cx - origin[0]) * scale, (cy - origin[1]) * scale
            if x + half_px < 0 or x - half_px > w or y + half_px < 0 or y - half_px > h:
                continue
            polys.append(_rounded_square((x, y), half_px,
                                         self.corner_radius * scale))
        if polys:
            cv2.fillPoly(img, polys, self.PHASE_BG, lineType=cv2.LINE_AA)
            cv2.polylines(img, polys, True, self.PHASE_WALL_EDGE,
                          max(1, int(round(self.WALL_EDGE_UM * scale))),
                          lineType=cv2.LINE_AA)
            img[:] = np.clip(blur(img.astype(np.float32),
                                  self.WALL_BLUR_UM * scale), 0, 255)

    def _fibre_canvas(self, cells, origin, scale, shape) -> np.ndarray:
        """Retraction fibres: thin membrane tethers trailing behind moving cells."""
        h, w = shape
        xy, idx, age = self.fibres
        canvas = np.zeros((h, w), np.uint8)
        if not len(xy):
            return canvas.astype(np.float32)
        ox, oy = origin
        width = max(1, int(round(0.36 * scale)))
        rem = max(1, int(round(0.60 * scale * 4)))
        for (ax, ay), i, a in zip(xy, idx, age):
            px, py = (ax - ox) * scale, (ay - oy) * scale
            if not (-40 * scale < px < w + 40 * scale
                    and -40 * scale < py < h + 40 * scale):
                continue
            c = cells[i]
            vx = c.center[0] + c.r * np.cos(c.angles)
            vy = c.center[1] + c.r * np.sin(c.angles)
            k = int(np.argmin((vx - ax) ** 2 + (vy - ay) ** 2))
            qx, qy = (vx[k] - ox) * scale, (vy[k] - oy) * scale
            val = int(round(255 * (1.0 - a)))
            p0 = (int(round(px * 4)), int(round(py * 4)))
            cv2.line(canvas, p0, (int(round(qx * 4)), int(round(qy * 4))),
                     val, width, lineType=cv2.LINE_AA, shift=2)
            cv2.circle(canvas, p0, rem, val, -1, lineType=cv2.LINE_AA, shift=2)
        return canvas.astype(np.float32) / 255.0

    def _microspikes_canvas(self, vis, looks, bodies, scale: float,
                            shape: tuple[int, int]) -> np.ndarray:
        """Delicate, short clustered lamellar micro-spikes/ruffles along free margins
        (plus a single fine retraction tether on rounded-up retracting cells).

        Avoids long stiff "antenna" needles poking out of every corner.
        """
        h, w = shape
        canvas = np.zeros((h, w), np.uint8)
        if not vis or scale < 0.75:
            return canvas.astype(np.float32)
        npts = bodies.shape[1]
        ang = np.arange(npts) * (2.0 * np.pi / npts)
        for (c, cen), lk, pts in zip(vis, looks, bodies):
            rad = np.hypot(pts[:, 0] - cen[0], pts[:, 1] - cen[1])
            is_round = bool(getattr(c, "is_rounded", False))
            if is_round:
                # 1-2 fine retraction tethers on rounding/mitotic cell
                axis = float(getattr(c, "major_axis", 0.0))
                a_t = axis + ((lk.filo_seed % 100) / 100.0 - 0.5) * 0.3
                k = int(round(((a_t % (2.0 * np.pi)) / (2.0 * np.pi)) * npts)) % npts
                p0 = pts[k]
                tlen = (9.0 + (lk.filo_seed % 11)) * scale
                p1 = (p0[0] + tlen * np.cos(a_t), p0[1] + tlen * np.sin(a_t))
                cv2.line(
                    canvas,
                    (int(round(p0[0] * 4)), int(round(p0[1] * 4))),
                    (int(round(p1[0] * 4)), int(round(p1[1] * 4))),
                    185,
                    1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
                continue

            # Fine clustered micro-ruffles along extended ruffling margins (0.9..2.5 um)
            step = max(2, npts // 32)
            for k in range(0, npts, step):
                if rad[k] < c.base_r * scale * 0.90:
                    continue
                hval = ((lk.filo_seed * 53 + k * 419) % 1000) / 1000.0
                if hval < 0.56:
                    continue
                flen = (0.9 + 1.8 * (hval - 0.56) / 0.44) * scale
                p0 = pts[k]
                # Slightly angled wispy micro-spike
                a_f = ang[k] + (hval - 0.78) * 0.85
                p1 = (p0[0] + flen * np.cos(a_f), p0[1] + flen * np.sin(a_f))
                cv2.line(
                    canvas,
                    (int(round(p0[0] * 4)), int(round(p0[1] * 4))),
                    (int(round(p1[0] * 4)), int(round(p1[1] * 4))),
                    int(round(75 + 95 * hval)),
                    1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
        return canvas.astype(np.float32) / 255.0

    # ── drawing ─────────────────────────────────────────────────────────

    def render(self, cells, mode: int, origin, scale: float,
               shape: tuple[int, int], sim_time: float = 0.0) -> np.ndarray:
        """Render ``cells`` into a ``shape`` (h, w) uint8 frame."""
        h, w = shape
        vis = list(self._visible(cells, origin, scale, shape))
        self.last_visible = [c for c, _ in vis]

        looks = [self.look(c) for c, _ in vis]
        if vis:
            npts = _SMOOTH_PTS if scale >= 0.8 else _SMOOTH_PTS // 2
            bodies, nuclei, ncent, nrad, rel_r = _geometry(
                vis, looks, scale, npts, sim_time=sim_time
            )
            body_i = _scaled(bodies, ncent, 1.0)
            nuc_i = _scaled(nuclei, ncent, 1.0)
        else:
            bodies = nuclei = np.zeros((0, 1, 2))
            ncent = np.zeros((0, 2))
            nrad = np.zeros(0)
            rel_r = np.zeros((0, 1))
            body_i, nuc_i = [], []

        use_tex = scale >= 0.6
        f = np.float32

        def expr(ch):
            return np.array([lk.expr[ch] for lk in looks], dtype=np.float64)

        def nucleus_fields(values, blur_um: float = 0.24):
            """Crisp ovoid nucleus mask + lens dome weighted by ``values``."""
            canvas = np.zeros((h, w), np.uint8)
            _paint(canvas, nuc_i, 0.86 * values, bins=48)
            _paint(canvas, _scaled(nuclei, ncent, 0.68), values, bins=48)
            return blur(canvas.astype(f) / 255.0, blur_um * scale)

        def nucleoli(blur_um: float = 0.22):
            """Organically irregular, varied-opacity nucleoli inside each ovoid nucleus."""
            canvas = np.zeros((h, w), np.uint8)
            for lk, a, nr in zip(looks, ncent, nrad):
                for dx_f, dy_f, rmaj_f, rmin_f, tilt, opac in lk.nucleoli:
                    ax_maj = rmaj_f * nr
                    ax_min = rmin_f * nr
                    if ax_maj < 0.65:
                        continue
                    cx = a[0] + dx_f * nr
                    cy = a[1] + dy_f * nr
                    val = int(round(opac * 255))
                    cv2.ellipse(
                        canvas,
                        (int(round(cx * 4)), int(round(cy * 4))),
                        (max(1, int(round(ax_maj * 4))), max(1, int(round(ax_min * 4)))),
                        tilt,
                        0.0,
                        360.0,
                        val,
                        -1,
                        lineType=cv2.LINE_AA,
                        shift=2,
                    )
                    if rmaj_f > 0.16 and ax_maj > 1.7:
                        rad_t = np.deg2rad(tilt)
                        sx = cx + 0.36 * ax_maj * np.cos(rad_t)
                        sy = cy + 0.36 * ax_maj * np.sin(rad_t)
                        cv2.circle(
                            canvas,
                            (int(round(sx * 4)), int(round(sy * 4))),
                            max(1, int(round(0.60 * ax_min * 4))),
                            int(round(opac * 215)),
                            -1,
                            lineType=cv2.LINE_AA,
                            shift=2,
                        )
            return blur(canvas.astype(f) / 255.0, blur_um * scale)

        def thickness():
            """Smooth 3D cell height dome T in [0, 1] and crisp binary cell mask."""
            canvas = np.zeros((h, w), np.uint8)
            for s_, lv in zip(_T_SCALES, _T_LEVELS):
                cv2.fillPoly(canvas, _scaled(bodies, ncent, s_),
                             int(round(lv * 255)), lineType=cv2.LINE_AA)
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, body_i, 255, lineType=cv2.LINE_AA)
            dome = blur(canvas.astype(f) / 255.0, 2.2 * scale)
            return dome * (mask.astype(f) / 255.0), mask

        # ── Mode 1: miRFP (unclipped H2B-miRFP670 chromatin + nucleolar voids) ─
        if mode == 1:
            if not vis:
                return np.full((h, w), self.FLUO_BG, np.uint8)
            ev = expr(1) / _EXPR_MAX
            nd = nucleus_fields(ev, blur_um=0.22) * _EXPR_MAX

            # Subtle nuclear lamina rim
            rim = np.zeros((h, w), np.uint8)
            _paint(rim, nuc_i, ev, bins=32)
            rim_f = rim.astype(f) / 255.0
            lamina = np.clip(rim_f - blur(rim_f, 0.85 * scale), 0.0, None) * _EXPR_MAX

            # Crisp fine heterochromatin chromocenter speckles
            cc = np.zeros((h, w), np.float32)
            for lk, a, nr, e1 in zip(looks, ncent, nrad, ev):
                e1_f = float(e1 * _EXPR_MAX)
                for dx_f, dy_f, rr_f, amp in lk.chromocenters:
                    rpx = rr_f * nr
                    if rpx < 0.40:
                        continue
                    cx = a[0] + dx_f * nr
                    cy = a[1] + dy_f * nr
                    cv2.circle(
                        cc,
                        (int(round(cx * 4)), int(round(cy * 4))),
                        max(1, int(round(rpx * 4))),
                        e1_f * amp,
                        -1,
                        lineType=cv2.LINE_AA,
                        shift=2,
                    )
            cc_f = blur(cc, 0.22 * scale)

            if use_tex:
                t_fine = self._texture(shape, nuclei, ncent, scale, "fine")
                t_micro = self._texture(shape, nuclei, ncent, scale, "micro")
                # Fine granular heterochromatin (no coarse mushy blobs!)
                chromatin = np.clip(
                    0.86 + 0.14 * t_fine + 0.20 * t_micro,
                    0.42,
                    1.38,
                )
            else:
                chromatin = 1.0

            nuc_void = nucleoli(blur_um=0.18)
            # Authentic perinucleolar heterochromatin ring right around each dark nucleolus!
            perinuc_het = np.clip(blur(nuc_void, 0.65 * scale) - nuc_void, 0.0, None) * 2.2 * nd
            sig = self.H2B * (
                nd * chromatin + 0.22 * lamina + 0.26 * cc_f * (nd > 0.05) + 0.35 * perinuc_het
            ) * (1.0 - 0.84 * nuc_void)
            return np.clip(self.FLUO_BG + sig, 0, 255).astype(np.uint8)

        # ── Mode 2: mVenus (optoFGFR membrane + lacy Golgi + sub-micron puncta) ─
        if mode == 2:
            if not vis:
                return np.full((h, w), self.FLUO_BG, np.uint8)
            e = expr(2) / _EXPR_MAX
            fill = np.zeros((h, w), np.uint8)
            _paint(fill, body_i, e, bins=48)
            fill_f = fill.astype(f) / 255.0 * _EXPR_MAX

            # Razor-thin ADDITIVE plasma-membrane contours -> touching cell-cell
            # junctions sum naturally into crisp double-intensity seams!
            rim_acc = np.zeros((h, w), np.float32)
            thick = max(1, int(round(self.LINE_UM * scale)))
            tmp_rim = np.zeros((h, w), np.uint8)
            for poly, ev in zip(body_i, e):
                x0 = max(0, int(poly[:, 0].min()) - 3)
                y0 = max(0, int(poly[:, 1].min()) - 3)
                x1 = min(w, int(poly[:, 0].max()) + 4)
                y1 = min(h, int(poly[:, 1].max()) + 4)
                if x1 <= x0 or y1 <= y0:
                    continue
                sub = tmp_rim[y0:y1, x0:x1]
                sub.fill(0)
                shifted = poly - np.array([x0, y0], dtype=np.int32)
                cv2.polylines(sub, [shifted], True, 255, thick, lineType=cv2.LINE_AA)
                rim_acc[y0:y1, x0:x1] += (sub.astype(f) / 255.0) * float(ev * _EXPR_MAX)
            # Boost contacting seams slightly (where two membranes overlap: rim_acc > single)
            # Soft optical PSF width avoids synthetic 1px neon vector outlines!
            rim_f = blur(rim_acc, 0.44 * scale)

            # Polarized lacy/reticular juxtanuclear Golgi cloud + sub-micron endocytic vesicles
            golgi_cloud = np.zeros((h, w), np.float32)
            golgi_lace = np.zeros((h, w), np.float32)
            puncta_c = np.zeros((h, w), np.float32)
            for c, lk, a, ev in zip(self.last_visible, looks, ncent, e):
                ev_f = float(ev * _EXPR_MAX)
                gd = getattr(c, "golgi_dir", None)
                g_ang = float(np.arctan2(gd[1], gd[0])) if gd is not None else 0.0
                base_px = c.base_r * scale

                # Soft polarized perinuclear Golgi halo crescent on ONE side of nucleus
                gcx = a[0] + lk.golgi * base_px * np.cos(g_ang)
                gcy = a[1] + lk.golgi * base_px * np.sin(g_ang)
                cv2.ellipse(
                    golgi_cloud,
                    (int(round(gcx * 4)), int(round(gcy * 4))),
                    (max(2, int(round(0.28 * base_px * 4))),
                     max(2, int(round(0.16 * base_px * 4)))),
                    float(np.rad2deg(g_ang + np.pi / 2.0)),
                    0.0,
                    360.0,
                    ev_f * 0.72,
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )

                # Fine lacy Golgi cisternae strands inside the polarized crescent
                for arc0, rad0, arc1, rad1, amp in lk.golgi_strands:
                    p0 = (a[0] + rad0 * base_px * np.cos(g_ang + arc0),
                          a[1] + rad0 * base_px * np.sin(g_ang + arc0))
                    p1 = (a[0] + rad1 * base_px * np.cos(g_ang + arc1),
                          a[1] + rad1 * base_px * np.sin(g_ang + arc1))
                    cv2.line(
                        golgi_lace,
                        (int(round(p0[0] * 4)), int(round(p0[1] * 4))),
                        (int(round(p1[0] * 4)), int(round(p1[1] * 4))),
                        ev_f * amp * 0.85,
                        max(1, int(round(0.45 * scale))),
                        lineType=cv2.LINE_AA,
                        shift=2,
                    )

                # Truly sub-micron diffraction-limited cytoplasmic endocytic vesicles
                act = float(getattr(c, "activity", 0.0))
                act_boost = 1.0 + 0.50 * act
                for ea, erad, prad, amp in lk.endosomes:
                    ang_e = g_ang + ea
                    vi = int(round(((ang_e % (2.0 * np.pi)) / (2.0 * np.pi)) * len(c.r))) % len(c.r)
                    r_use = min(erad * c.base_r, 0.88 * float(c.r[vi])) * scale
                    px = a[0] + r_use * np.cos(ang_e)
                    py = a[1] + r_use * np.sin(ang_e)
                    if not (-3 <= px < w + 3 and -3 <= py < h + 3):
                        continue
                    cv2.circle(
                        puncta_c,
                        (int(round(px * 4)), int(round(py * 4))),
                        max(1, int(round(prad * base_px * 4))),
                        ev_f * amp * act_boost * 0.85,
                        -1,
                        lineType=cv2.LINE_AA,
                        shift=2,
                    )

            golgi_cloud_f = blur(golgi_cloud, 1.35 * scale)
            golgi_lace_f = blur(golgi_lace, 0.38 * scale)
            puncta_f = blur(puncta_c, 0.30 * scale)

            T, _ = thickness()
            nm = np.minimum(nucleus_fields(np.ones(len(vis)), blur_um=0.28), 1.0)
            fib_f = self._fibre_canvas(cells, origin, scale, shape)
            spike_f = self._microspikes_canvas(vis, looks, bodies, scale, shape)

            if use_tex:
                b_centers = [p for _, p in vis]
                t_fine = self._texture(shape, bodies, b_centers, scale, "fine")
                t_micro = self._texture(shape, bodies, b_centers, scale, "micro")
                t_fiber = self._texture(shape, bodies, b_centers, scale, "fiber")
                sheet_tex = np.clip(1.0 + 0.14 * t_fiber + 0.16 * t_fine + 0.14 * t_micro, 0.45, 1.65)
                rim_mod = np.clip(0.88 + 0.18 * t_fine + 0.14 * t_micro, 0.50, 1.38)
                lace_tex = np.clip(0.60 + 0.55 * t_micro + 0.35 * t_fine, 0.20, 1.85)
            else:
                sheet_tex = rim_mod = lace_tex = 1.0

            sig = (
                0.36 * fill_f * (0.46 + 0.62 * T) * (1.0 - 0.34 * nm) * sheet_tex
                + 0.40 * rim_f * rim_mod
                + (0.50 * golgi_cloud_f * lace_tex + 0.56 * golgi_lace_f) * (1.0 - 0.80 * nm)
                + 0.48 * puncta_f * (1.0 - 0.78 * nm)
                + 0.32 * fib_f
                + 0.28 * spike_f
            )
            sig = sig + 0.14 * blur(sig, 1.8 * scale)
            return np.clip(self.FLUO_BG + self.MEMBRANE * sig, 0, 255).astype(np.uint8)

        # ── Mode 4: mScarlet (unclipped ERK-KTR 3D-dome translocation) ──
        if mode == 4:
            if not vis:
                return np.full((h, w), self.FLUO_BG, np.uint8)
            a = np.array([float(getattr(c, "ktr", getattr(c, "activity", 0.0)))
                          for c in self.last_visible], dtype=np.float64)
            e = expr(4)
            cyto_lv = e * (self.KTR_CYTO_LO + a * (self.KTR_CYTO_HI - self.KTR_CYTO_LO))
            nuc_lv = e * (self.KTR_NUC_HI - a * (self.KTR_NUC_HI - self.KTR_NUC_LO))
            vmax = 240.0

            T, mask = thickness()
            cyto = np.zeros((h, w), np.uint8)
            _paint(cyto, body_i, cyto_lv / vmax, bins=64)
            # Softly feathered thin lamellar rim (no harsh cookie-cutter cutoff!)
            cyto_f = blur(cyto.astype(f) * (vmax / 255.0), 0.32 * scale)

            # True 3D height dome: bright perinuclear mound tapering smoothly to
            # visible translucent peripheral lamellipodia (so ERK-OFF cells still show
            # a delicate warm cytoplasmic footprint instead of floating isolated nuclei!)
            height_dome = 0.28 + 0.72 * np.power(np.clip(T, 0.0, 1.0), 0.92)

            # Soft widefield optical ovoid nuclear exclusion mask (gentle PSF edge)
            nmask_sharp = np.zeros((h, w), np.uint8)
            cv2.fillPoly(nmask_sharp, nuc_i, 255, lineType=cv2.LINE_AA)
            nmask = blur(nmask_sharp.astype(f) / 255.0, 0.46 * scale)

            nd = np.zeros((h, w), np.uint8)
            _paint(nd, nuc_i, 0.86 * nuc_lv / vmax, bins=64)
            _paint(nd, _scaled(nuclei, ncent, 0.68), nuc_lv / vmax, bins=64)
            nd_f = blur(nd.astype(f) * (vmax / 255.0), 0.38 * scale)

            # Organically varied nucleolar exclusion voids
            nuc_void = nucleoli(blur_um=0.26)
            if use_tex:
                b_centers = [p for _, p in vis]
                t_fine = self._texture(shape, bodies, b_centers, scale, "fine")
                t_micro = self._texture(shape, bodies, b_centers, scale, "micro")
                t_fiber = self._texture(shape, bodies, b_centers, scale, "fiber")
                # Rich granular cytosolic / ER / organelle negative-stain micro-texture
                cyto_tex = np.clip(
                    1.0
                    + 0.11 * t_fiber
                    + 0.11 * t_fine
                    + 0.16 * t_micro
                    - 0.18 * np.clip(-t_micro - 0.75, 0.0, None),
                    0.50,
                    1.44,
                )
                nuc_tex = np.clip(0.94 + 0.12 * t_fine + 0.12 * t_micro, 0.66, 1.28)
            else:
                cyto_tex = nuc_tex = 1.0

            # Soft out-of-focus cytoplasmic bleed (~14%) over/under the nucleus prevents
            # unrealistic flat-black cookie-cutter nuclear holes while preserving high C/N contrast
            cyto_sig = cyto_f * height_dome * (1.0 - 0.86 * np.minimum(nmask, 1.0)) * cyto_tex
            nuc_sig = nd_f * (1.0 - 0.68 * nuc_void) * nuc_tex
            sig = cyto_sig + nuc_sig
            sig = sig * 0.90 + 0.15 * blur(sig, 1.65 * scale)
            return np.clip(self.FLUO_BG + sig, 0, 255).astype(np.uint8)

        # ── Mode 0: True Slope-Driven Zernike Phase Contrast ────────────
        base = np.empty((h, w), np.uint8)
        self._draw_wells(base, origin, scale)
        img = base.astype(f)
        halo_src = np.zeros((h, w), f)

        if len(self.debris):
            dbr = np.zeros((h, w), np.uint8)
            for x, y, r in self.debris:
                px, py = (x - origin[0]) * scale, (y - origin[1]) * scale
                rp = r * scale
                if -rp < px < w + rp and -rp < py < h + rp and rp >= 0.6:
                    cv2.circle(dbr, (int(round(px * 4)), int(round(py * 4))),
                               int(round(rp * 4)), 255, -1,
                               lineType=cv2.LINE_AA, shift=2)
            d = blur(dbr.astype(f) / 255.0, 0.3 * scale)
            img -= 34.0 * d
            halo_src += 0.95 * d

        if vis:
            T, mask = thickness()
            mask_f = mask.astype(f) / 255.0
            nm = np.minimum(nucleus_fields(np.ones(len(vis)), blur_um=0.22), 1.0)
            nuc_void = nucleoli(blur_um=0.18)
            fib_f = self._fibre_canvas(cells, origin, scale, shape)
            spike_f = self._microspikes_canvas(vis, looks, bodies, scale, shape)

            # Crisp phase-dark plasma-membrane rim (additive seam at cell-cell contacts)
            edge_acc = np.zeros((h, w), np.float32)
            ew = max(1, int(round(0.60 * scale)))
            tmp_e = np.zeros((h, w), np.uint8)
            for poly in body_i:
                x0 = max(0, int(poly[:, 0].min()) - 3)
                y0 = max(0, int(poly[:, 1].min()) - 3)
                x1 = min(w, int(poly[:, 0].max()) + 4)
                y1 = min(h, int(poly[:, 1].max()) + 4)
                if x1 <= x0 or y1 <= y0:
                    continue
                sub = tmp_e[y0:y1, x0:x1]
                sub.fill(0)
                cv2.polylines(sub, [poly - np.array([x0, y0], dtype=np.int32)], True, 255, ew, lineType=cv2.LINE_AA)
                edge_acc[y0:y1, x0:x1] += sub.astype(f) / 255.0
            edge_f = blur(edge_acc, 0.16 * scale)

            # Filled optical-path-length (OPL) step field for exterior-only Zernike halo
            opl = np.zeros((h, w), np.uint8)
            round_mask = np.zeros((h, w), np.uint8)
            for idx_c, (c, lk) in enumerate(zip(self.last_visible, looks)):
                is_round = bool(getattr(c, "is_rounded", False))
                rr = rel_r[idx_c]
                if is_round:
                    cv2.fillPoly(round_mask, [body_i[idx_c]], 255, lineType=cv2.LINE_AA)
                    cv2.fillPoly(opl, [body_i[idx_c]], 235, lineType=cv2.LINE_AA)
                else:
                    cap = 0.82
                    frac = np.minimum(1.0, cap / np.maximum(rr, 1e-4))
                    thick_pts = ncent[idx_c] + frac[:, None] * (bodies[idx_c] - ncent[idx_c])
                    val_opl = int(round(min(195, 138 * lk.rounding)))
                    cv2.fillPoly(opl, [np.rint(thick_pts).astype(np.int32)], val_opl,
                                 lineType=cv2.LINE_AA)
            opl_f = opl.astype(f) / 255.0
            round_f = blur(round_mask.astype(f) / 255.0, 0.35 * scale)
            flat_f = 1.0 - np.clip(round_f * 1.2, 0.0, 1.0)

            # Asymmetric perinuclear organelle clustering + discrete refractile vesicles
            ves_dark = np.zeros((h, w), np.float32)
            ves_bright = np.zeros((h, w), np.float32)
            peri_cloud = np.zeros((h, w), np.uint8)
            for c, lk, a in zip(self.last_visible, looks, ncent):
                gd = getattr(c, "golgi_dir", None)
                g_ang = float(np.arctan2(gd[1], gd[0])) if gd is not None else 0.0
                base_px = c.base_r * scale
                # Broad feathered asymmetric perinuclear cluster (no abrupt stenciled collar!)
                gc = a + (0.28 * base_px) * np.array([np.cos(g_ang), np.sin(g_ang)])
                cv2.circle(
                    peri_cloud,
                    (int(round(gc[0] * 4)), int(round(gc[1] * 4))),
                    max(2, int(round(0.76 * base_px * 4))),
                    int(round(min(1.0, 0.72 * lk.granule_gain) * 255)),
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
                for la, lrad, prad, is_b, amp in lk.lipid_droplets:
                    ang_l = g_ang + la
                    vi = int(round(((ang_l % (2.0 * np.pi)) / (2.0 * np.pi)) * len(c.r))) % len(c.r)
                    r_use = min(lrad * c.base_r, 0.86 * float(c.r[vi])) * scale
                    px = a[0] + r_use * np.cos(ang_l)
                    py = a[1] + r_use * np.sin(ang_l)
                    if not (-3 <= px < w + 3 and -3 <= py < h + 3):
                        continue
                    target = ves_bright if is_b else ves_dark
                    cv2.circle(
                        target,
                        (int(round(px * 4)), int(round(py * 4))),
                        max(1, int(round(prad * base_px * 4))),
                        amp,
                        -1,
                        lineType=cv2.LINE_AA,
                        shift=2,
                    )

            peri_f = blur(peri_cloud.astype(f) / 255.0, 2.8 * scale) * mask_f * (1.0 - nm)
            ves_dark_f = blur(ves_dark, 0.16 * scale) * mask_f * (1.0 - nm)
            ves_bright_f = blur(ves_bright, 0.16 * scale) * mask_f * (1.0 - nm)

            if use_tex:
                b_centers = [p for _, p in vis]
                t_fine = self._texture(shape, bodies, b_centers, scale, "fine")
                t_micro = self._texture(shape, bodies, b_centers, scale, "micro")
                t_fiber = self._texture(shape, bodies, b_centers, scale, "fiber")
                # Continuous cytoplasmic organelle & fine radiating cytoskeletal texture
                gran_w = (0.35 * T + 0.95 * peri_f) * (1.0 - nm)
                gran_dark = (
                    0.40 * np.clip(t_fine - 0.65, 0.0, None)
                    + 0.80 * np.clip(t_micro - 0.55, 0.0, None)
                ) * gran_w
                gran_bright = (
                    0.40 * np.clip(-t_fine - 1.0, 0.0, None)
                    + 0.80 * np.clip(-t_micro - 0.90, 0.0, None)
                ) * gran_w
                # Fine cytoskeletal & reticular grain all the way out to the lamellipodia!
                cyto_grain = (0.45 * t_fiber + 0.35 * t_fine + 0.35 * t_micro) * mask_f * (1.0 - 0.78 * nm)
                nuc_grain = (0.40 * t_fine + 0.35 * t_micro) * nm
            else:
                gran_dark = gran_bright = cyto_grain = nuc_grain = 0.0

            nuc_rim = np.clip(blur(nm, 0.50 * scale) - nm, 0.0, None) * 5.0

            # Flat spread cell contrast vs genuinely refractile/obscured rounded cell contrast!
            img += (
                -self.PHASE_LAMELLA * mask_f * flat_f
                - self.PHASE_THICK * np.power(np.clip(T, 0.0, 1.0), 1.15) * flat_f
                - self.PHASE_EDGE_DARK * edge_f * (1.0 - 0.45 * opl_f)
                + self.PHASE_NUC_LIGHT * nm * flat_f
                - 4.8 * nuc_grain * flat_f
                - self.PHASE_NUCLEOLUS * nuc_void * flat_f
                - 18.0 * nuc_rim * flat_f
                - self.PHASE_GRANULE * gran_dark
                + 18.0 * gran_bright
                - 30.0 * ves_dark_f
                + 38.0 * ves_bright_f
                - 6.2 * cyto_grain
                # Rounded-up refractile mitotic cell: softer phase-dense granular interior
                # surrounded by a smooth broad Zernike halo (NOT a harsh white vector circle!)
                + round_f * (20.0 * (0.45 + 0.55 * T) - 14.0 * edge_f + 10.0 * (cyto_grain if isinstance(cyto_grain, np.ndarray) else 0.0))
                - 15.0 * fib_f
                - 9.0 * spike_f
            )

            # Exterior-only Zernike halo: smooth realistic white glow outside steep edges
            ext_mask = 1.0 - 0.88 * blur(mask_f, 0.55 * scale)
            opl_halo = np.clip(blur(opl_f, self.HALO_UM * scale) - opl_f, 0.0, None) * ext_mask
            round_halo = np.clip(blur(round_f, 3.6 * scale) - 0.72 * round_f, 0.0, None) * ext_mask
            img += self.PHASE_HALO * (0.78 * opl_halo + 0.24 * round_halo)

            halo_src += 0.22 * fib_f

        if vis or len(self.debris):
            halo = blur(halo_src, self.HALO_UM * scale) - halo_src
            img += self.PHASE_HALO * np.clip(halo, 0.0, None)
        return np.clip(img, 0, 255).astype(np.uint8)

    def render_transmitted_fields(
        self,
        cells,
        origin,
        scale: float,
        shape: tuple[int, int],
        sim_time: float = 0.0,
    ) -> OpticalPathField:
        """Build physical viewport-space OpticalPathField(opd, absorb, scatter) for
        unified TransmittedOpticsEngine (Brightfield + TIE defocus, Phase, DIC, Darkfield)."""
        h, w = shape
        f = np.float32
        vis = list(self._visible(cells, origin, scale, shape))
        self.last_visible = [c for c, _ in vis]

        opd = np.zeros((h, w), dtype=f)
        absorb = np.zeros((h, w), dtype=f)
        scatter = np.zeros((h, w), dtype=f)

        # 1. Plastic well walls outside rounded-square wells (0 inside well floor)
        if getattr(self, "draw_walls", True):
            well_mask = np.zeros((h, w), dtype=np.uint8)
            half_px = self.well_half * scale
            polys = []
            for cx, cy in self.wells:
                x, y = (cx - origin[0]) * scale, (cy - origin[1]) * scale
                if x + half_px < 0 or x - half_px > w or y + half_px < 0 or y - half_px > h:
                    continue
                polys.append(_rounded_square((x, y), half_px, self.corner_radius * scale))
            if polys:
                cv2.fillPoly(well_mask, polys, 255, lineType=cv2.LINE_AA)
            outside = np.float32(1.0) - well_mask.astype(f) * np.float32(1.0 / 255.0)
            if float(outside.max()) > 1e-4:
                wall_soft = blur(outside, max(1.0, self.WALL_BLUR_UM * 0.5 * scale))
                opd += np.float32(0.95) * wall_soft
                absorb += np.float32(0.38) * wall_soft
                wall_rim = np.abs(outside - wall_soft)
                scatter += np.float32(0.85) * wall_rim

        # 2. Substrate debris particles
        if len(self.debris):
            dbr = np.zeros((h, w), np.uint8)
            for x, y, r in self.debris:
                px, py = (x - origin[0]) * scale, (y - origin[1]) * scale
                rp = r * scale
                if -rp < px < w + rp and -rp < py < h + rp and rp >= 0.6:
                    cv2.circle(
                        dbr,
                        (int(round(px * 4)), int(round(py * 4))),
                        int(round(rp * 4)),
                        255,
                        -1,
                        lineType=cv2.LINE_AA,
                        shift=2,
                    )
            if np.any(dbr):
                d = blur(dbr.astype(f) * np.float32(1.0 / 255.0), 0.3 * scale)
                opd += np.float32(0.85) * d
                absorb += np.float32(0.32) * d
                scatter += np.float32(1.15) * d

        if not vis:
            return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=float(scale))

        looks = [self.look(c) for c, _ in vis]
        npts = _SMOOTH_PTS if scale >= 0.8 else _SMOOTH_PTS // 2
        bodies, nuclei, ncent, nrad, _ = _geometry(vis, looks, scale, npts, sim_time=sim_time)
        body_i = _scaled(bodies, ncent, 1.0)
        nuc_i = _scaled(nuclei, ncent, 1.0)
        use_tex = scale >= 0.6

        # 3D cell height dome T and binary cell mask
        t_canvas = np.zeros((h, w), np.uint8)
        for s_, lv in zip(_T_SCALES, _T_LEVELS):
            cv2.fillPoly(t_canvas, _scaled(bodies, ncent, s_), int(round(lv * 255)), lineType=cv2.LINE_AA)
        mask_u8 = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask_u8, body_i, 255, lineType=cv2.LINE_AA)
        mask_f = mask_u8.astype(f) * np.float32(1.0 / 255.0)
        T = blur(t_canvas.astype(f) * np.float32(1.0 / 255.0), 2.2 * scale) * mask_f

        # Ovoid nuclei + nuclear envelope rim + irregular nucleoli
        nuc_u8 = np.zeros((h, w), np.uint8)
        ones = np.ones(len(vis), dtype=np.float64)
        _paint(nuc_u8, nuc_i, 0.86 * ones, bins=48)
        _paint(nuc_u8, _scaled(nuclei, ncent, 0.68), ones, bins=48)
        nm = np.minimum(blur(nuc_u8.astype(f) * np.float32(1.0 / 255.0), 0.22 * scale), np.float32(1.0))
        nuc_rim = np.clip(blur(nm, 0.50 * scale) - nm, np.float32(0.0), None) * np.float32(5.0)

        nl_u8 = np.zeros((h, w), np.uint8)
        for lk, a, nr in zip(looks, ncent, nrad):
            for dx_f, dy_f, rmaj_f, rmin_f, tilt, opac in lk.nucleoli:
                ax_maj = rmaj_f * nr
                ax_min = rmin_f * nr
                if ax_maj < 0.65:
                    continue
                cx = a[0] + dx_f * nr
                cy = a[1] + dy_f * nr
                cv2.ellipse(
                    nl_u8,
                    (int(round(cx * 4)), int(round(cy * 4))),
                    (max(1, int(round(ax_maj * 4))), max(1, int(round(ax_min * 4)))),
                    tilt,
                    0.0,
                    360.0,
                    int(round(opac * 255)),
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )
        nuc_void = blur(nl_u8.astype(f) * np.float32(1.0 / 255.0), 0.18 * scale)

        # Plasma membrane edge ridge (additive at cell-cell contacts)
        edge_acc = np.zeros((h, w), dtype=f)
        ew = max(1, int(round(0.60 * scale)))
        tmp_e = np.zeros((h, w), np.uint8)
        for poly in body_i:
            x0 = max(0, int(poly[:, 0].min()) - 3)
            y0 = max(0, int(poly[:, 1].min()) - 3)
            x1 = min(w, int(poly[:, 0].max()) + 4)
            y1 = min(h, int(poly[:, 1].max()) + 4)
            if x1 <= x0 or y1 <= y0:
                continue
            sub = tmp_e[y0:y1, x0:x1]
            sub.fill(0)
            cv2.polylines(sub, [poly - np.array([x0, y0], dtype=np.int32)], True, 255, ew, lineType=cv2.LINE_AA)
            edge_acc[y0:y1, x0:x1] += sub.astype(f) * np.float32(1.0 / 255.0)
        edge_f = blur(edge_acc, 0.16 * scale)

        # Rounded mitotic cells vs flat adherent cells
        round_mask = np.zeros((h, w), np.uint8)
        for idx_c, c in enumerate(self.last_visible):
            if bool(getattr(c, "is_rounded", False)):
                cv2.fillPoly(round_mask, [body_i[idx_c]], 255, lineType=cv2.LINE_AA)
        round_f = blur(round_mask.astype(f) * np.float32(1.0 / 255.0), 0.35 * scale)
        flat_f = np.float32(1.0) - np.clip(round_f * np.float32(1.2), np.float32(0.0), np.float32(1.0))

        # Perinuclear organelle cluster + discrete refractile lipid droplets / vesicles
        ves_dark = np.zeros((h, w), dtype=f)
        ves_bright = np.zeros((h, w), dtype=f)
        peri_cloud = np.zeros((h, w), np.uint8)
        for c, lk, a in zip(self.last_visible, looks, ncent):
            gd = getattr(c, "golgi_dir", None)
            g_ang = float(np.arctan2(gd[1], gd[0])) if gd is not None else 0.0
            base_px = c.base_r * scale
            gc = a + (0.28 * base_px) * np.array([np.cos(g_ang), np.sin(g_ang)])
            cv2.circle(
                peri_cloud,
                (int(round(gc[0] * 4)), int(round(gc[1] * 4))),
                max(2, int(round(0.76 * base_px * 4))),
                int(round(min(1.0, 0.72 * lk.granule_gain) * 255)),
                -1,
                lineType=cv2.LINE_AA,
                shift=2,
            )
            for la, lrad, prad, is_b, amp in lk.lipid_droplets:
                ang_l = g_ang + la
                vi = int(round(((ang_l % (2.0 * np.pi)) / (2.0 * np.pi)) * len(c.r))) % len(c.r)
                r_use = min(lrad * c.base_r, 0.86 * float(c.r[vi])) * scale
                px = a[0] + r_use * np.cos(ang_l)
                py = a[1] + r_use * np.sin(ang_l)
                if not (-3 <= px < w + 3 and -3 <= py < h + 3):
                    continue
                target = ves_bright if is_b else ves_dark
                cv2.circle(
                    target,
                    (int(round(px * 4)), int(round(py * 4))),
                    max(1, int(round(prad * base_px * 4))),
                    amp,
                    -1,
                    lineType=cv2.LINE_AA,
                    shift=2,
                )

        peri_f = blur(peri_cloud.astype(f) * np.float32(1.0 / 255.0), 2.8 * scale) * mask_f * (np.float32(1.0) - nm)
        ves_dark_f = blur(ves_dark, 0.16 * scale) * mask_f * (np.float32(1.0) - nm)
        ves_bright_f = blur(ves_bright, 0.16 * scale) * mask_f * (np.float32(1.0) - nm)
        fib_f = self._fibre_canvas(cells, origin, scale, shape)
        spike_f = self._microspikes_canvas(vis, looks, bodies, scale, shape)

        if use_tex:
            b_centers = [p for _, p in vis]
            t_fine = self._texture(shape, bodies, b_centers, scale, "fine")
            t_micro = self._texture(shape, bodies, b_centers, scale, "micro")
            t_fiber = self._texture(shape, bodies, b_centers, scale, "fiber")
            gran_w = (np.float32(0.35) * T + np.float32(0.95) * peri_f) * (np.float32(1.0) - nm)
            gran_dark = (
                np.float32(0.40) * np.clip(t_fine - np.float32(0.65), np.float32(0.0), None)
                + np.float32(0.80) * np.clip(t_micro - np.float32(0.55), np.float32(0.0), None)
            ) * gran_w
            cyto_grain = (
                np.float32(0.45) * t_fiber + np.float32(0.35) * t_fine + np.float32(0.35) * t_micro
            ) * mask_f * (np.float32(1.0) - np.float32(0.78) * nm)
            nuc_grain = (np.float32(0.40) * t_fine + np.float32(0.35) * t_micro) * nm
        else:
            gran_dark = cyto_grain = nuc_grain = np.float32(0.0)

        soma_dome = np.power(np.clip(T, np.float32(0.0), np.float32(1.0)), np.float32(1.15))

        # Physical optical path difference: thin lamellipodia -> thick soma dome ->
        # ovoid nucleus + nuclear rim + dense nucleoli + perinuclear granules + rounded mitotic domes
        opd += (
            np.float32(0.22) * mask_f * flat_f
            + np.float32(0.68) * soma_dome * flat_f
            + np.float32(0.14) * edge_f
            + np.float32(0.12) * nm * flat_f
            + np.float32(0.22) * nuc_rim * flat_f
            + np.float32(0.50) * nuc_void * flat_f
            + np.float32(0.06) * nuc_grain * flat_f
            + np.float32(0.16) * gran_dark
            + np.float32(0.26) * ves_dark_f
            + np.float32(0.34) * ves_bright_f
            + np.float32(0.07) * cyto_grain
            + round_f * np.float32(1.28) * (np.float32(0.45) + np.float32(0.55) * T)
            + np.float32(0.18) * fib_f
            + np.float32(0.10) * spike_f
        )
        absorb += (
            np.float32(0.07) * soma_dome * flat_f
            + np.float32(0.16) * nuc_void * flat_f
            + np.float32(0.14) * ves_dark_f
            + np.float32(0.08) * gran_dark
            + np.float32(0.16) * round_f
        )
        scatter += (
            np.float32(0.95) * ves_bright_f
            + np.float32(0.65) * ves_dark_f
            + np.float32(0.38) * peri_f
            + np.float32(0.36) * nuc_void * flat_f
            + np.float32(0.24) * edge_f
            + np.float32(0.32) * fib_f
            + np.float32(0.22) * spike_f
            + np.float32(0.68) * round_f
        )

        return OpticalPathField(
            opd=np.maximum(opd, np.float32(0.0)),
            absorb=np.maximum(absorb, np.float32(0.0)),
            scatter=np.maximum(scatter, np.float32(0.0)),
            scale=float(scale),
        )
