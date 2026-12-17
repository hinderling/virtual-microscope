"""Mitochondrial dynamics simulator.

A branching tubular mitochondrial reticulum inside a spread cultured
mammalian cell (COS-7 / HeLa / U2OS-like morphology), with fission/fusion
dynamics and membrane-potential drug responses.

World scale: 1 pixel = 0.1 µm (so 512 px = 51.2 µm).

At 10x: whole spread cell with perinuclear mitochondrial reticulum and
        radiating peripheral tubules
At 20x: half the cell, individual sinuous tubules and branch points resolve
At 40x/100x: detailed tubule junctions, cristae/focus modulation, and puncta

Channels:
  - BF / Phase-contrast (mode 0): spread cell with 3D thickness dome, phase
    halo, translucent oval/bean nucleus with dark nucleoli, granular
    perinuclear cytoplasm with refractile vesicles, and phase-dense filaments
  - Nucleus (mode 1): DAPI-stained chromatin-textured oval/bean nucleus with
    soft dim nucleolar voids and widefield glow
  - MitoTracker (mode 2): dense branching perinuclear mitochondrial reticulum
    radiating into sinuous peripheral tubules, widefield OOF haze, and
    faint cytoplasmic autofluorescence

Dynamics: fission (tubule splits), fusion (tubules merge), motility,
photobleaching, and CCCP/FCCP/oligomycin/rotenone depolarization.
"""

from __future__ import annotations

import math
import numpy as np
import cv2
from scipy.spatial import cKDTree

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


def _fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for float32 2D arrays at any sigma via pyramid."""
    if sigma <= 0.3:
        return img
    if sigma < 3.5:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(math.log2(sigma / 1.8))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _chaikin_smooth(pts: list[tuple[float, float]]) -> np.ndarray:
    """One-pass Chaikin corner-cutting smoothing keeping endpoints fixed."""
    arr = np.asarray(pts, dtype=np.float32)
    n = len(arr)
    if n < 3:
        return arr
    out = np.empty((2 * n, 2), dtype=np.float32)
    out[0] = arr[0]
    out[-1] = arr[-1]
    out[1:-1:2] = 0.75 * arr[:-1] + 0.25 * arr[1:]
    out[2:-1:2] = 0.25 * arr[:-1] + 0.75 * arr[1:]
    return out


def _periodic_noise(shape: tuple[int, int], sigma: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Zero-mean, unit-std tileable Gaussian-filtered noise in Fourier space."""
    h, w = shape
    ky = np.fft.fftfreq(h)
    kx = np.fft.fftfreq(w)
    g = np.exp(-2.0 * (np.pi * sigma) ** 2 * (ky[:, None] ** 2 + kx[None, :] ** 2))
    raw = rng.standard_normal((h, w))
    field = np.real(np.fft.ifft2(np.fft.fft2(raw) * g)).astype(np.float32)
    std = float(field.std())
    if std > 1e-6:
        field = (field - float(field.mean())) / std
    return field


class MitoSim(SimBase):
    """Virtual mitochondrial network inside a spread cultured mammalian cell."""

    continuous = True

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling: fluo gets the same min(0.02*exp, 2.0)
        cap as BF instead of the base class's unclamped 0.01*exp that silently
        capped fluo at grey 127 at default exposure=50."""
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_tubules: int = 80,
        fragmentation: float = 0.0,
        fission_rate: float = 0.03,
        fusion_rate: float = 0.03,
        seed: int = 42,
        fixed_dt: float = 5.0,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=2,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,           # DAPI
                ("TagGFP2(483/506)", "BLUE"): 2,       # MitoTracker Green FM (490/516 nm)
            },
        )

        self._seed = seed
        self._init_n_tubules = n_tubules
        self._init_fragmentation = fragmentation
        self._noise_rng = np.random.default_rng(seed + 6666)

        # Optical pipelines per channel.
        # Fluorescence channels use a fluorite-grade chromatic config (LCA +
        # mild axial-chromatic defocus). PSF sigmas match diffraction-limited
        # ~0.25 µm FWHM at 0.1 µm/px while preserving visible STED 0.25x gains.
        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }
        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.5, noise={"photon_scale": 34.0, "read_std": 1.1},
                vignette=0.09, rng_seed=seed + 400),
            1: OpticalPipeline(
                psf_sigma=1.05, noise={"photon_scale": 6.5, "read_std": 2.0},
                vignette=0.10, chromatic=chromatic_fl, rng_seed=seed + 401),
            2: OpticalPipeline(
                psf_sigma=1.0, noise={"photon_scale": 5.0, "read_std": 2.2},
                vignette=0.11, chromatic=chromatic_fl, rng_seed=seed + 402),
        }

        # Modality profiles (STED 0.25x narrows MitoTracker PSF sharply)
        self._register_modality_profiles({
            "widefield_scout": {
                "psf_sigma_mult": 1.0,
                "exposure_ceiling_ms": 200.0,
                "bleach_rate_mult": 0.3,
            },
            "confocal": {
                "psf_sigma_mult": 0.7,
                "exposure_ceiling_ms": 500.0,
                "bleach_rate_mult": 1.0,
            },
            "sted_burst": {
                "psf_sigma_mult": 0.25,
                "exposure_ceiling_ms": 50.0,
                "bleach_rate_mult": 8.0,
                "channels_allowed": ["TagGFP2(483/506)"],
            },
        })

        # Dynamics
        self.fission_rate = fission_rate
        self.fusion_rate = fusion_rate
        self._step_count = 0
        self._cleanup_accum = 0.0
        self._event_log = []

        # Membrane potential and drug response
        self._membrane_potential = 1.0
        self._base_fission_rate = fission_rate
        self._base_fusion_rate = fusion_rate
        self._drug_active = False
        self._drug_name = None
        self._drug_target_psi = 1.0
        self._drug_rate = 0.0
        self._drug_washing_out = False
        self._drug_profiles = {
            "cccp": {"target_psi": 0.05, "onset_rate": 0.12, "washout_rate": 0.04},
            "fccp": {"target_psi": 0.02, "onset_rate": 0.15, "washout_rate": 0.03},
            "oligomycin": {"target_psi": 0.6, "onset_rate": 0.06, "washout_rate": 0.05},
            "rotenone": {"target_psi": 0.3, "onset_rate": 0.08, "washout_rate": 0.03},
        }

        # Build organic spread cell + oval/bean nucleus geometry & distance fields
        self._build_cell_geometry(seed)

        # Generate mitochondrial network inside the organic cytoplasm
        self._tubules = []
        self._generate_network(n_tubules, fragmentation)

        # Lazy static/dynamic render caches
        self._dirty = True
        self._render_cache: dict[int, np.ndarray] = {}
        self._static_bf_base: np.ndarray | None = None
        self._static_tx_base: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._static_mito_fields: dict | None = None
        self._static_tex_w: dict | None = None

        # Modular rig optics declarations (TransmittedOpticsEngine + FPbase spectral mixing)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI"),
            SampleFluorophore("mitotracker", 2, "MitoTracker"),
        ]

    # ----------------------------------------------------------------
    # Organic cell & nucleus geometry
    # ----------------------------------------------------------------

    def _build_cell_geometry(self, seed: int):
        """Construct an organic spread mammalian cell (COS-7 / U2OS-like) with
        tapered focal-adhesion protrusions, taut concave stress-fiber arcs,
        delicate membrane ruffling, and an eccentric oval/bean-shaped nucleus.

        Precomputes world-resolution signed distance transforms and unit
        boundary-deflection gradients so ``_in_cytoplasm()``, tubule growth,
        and motility stay 100% consistent with the rendered cell morphology.
        """
        ws = self.width
        grng = np.random.default_rng(seed + 1337)

        # --- 1. Spread cell outline: focal-adhesion corners + sweeping concave arcs ---
        n_lobes = int(grng.integers(5, 8))
        base_angles = np.linspace(0.0, 2.0 * math.pi, n_lobes, endpoint=False)
        lobe_angles = np.sort(
            (base_angles + grng.uniform(-0.26, 0.26, n_lobes)
             + grng.uniform(0.0, 2.0 * math.pi)) % (2.0 * math.pi)
        )
        # Elongation along a natural diagonal cell axis
        cell_axis = float(grng.uniform(0.0, math.pi))
        elong = float(grng.uniform(1.18, 1.36))

        lobe_radii = np.empty(n_lobes, dtype=np.float64)
        for i, ang in enumerate(lobe_angles):
            axis_factor = 1.0 + (elong - 1.0) * (math.cos(ang - cell_axis) ** 2 - 0.5)
            lobe_radii[i] = ws * grng.uniform(0.38, 0.48) * axis_factor

        # Concave stress-fiber arc depth between adjacent adhesion tips:
        # mix of deep taut concave arcs (0.24-0.38) and broader fan-like
        # lamellipodial fronts (0.08-0.16) so the cell looks asymmetric & natural
        arc_dips = grng.uniform(0.20, 0.36, n_lobes)
        # Pick 1-2 sides as broader lamellipodial spread (shallower dip)
        n_broad = int(grng.integers(1, 3))
        for bi in grng.choice(n_lobes, size=n_broad, replace=False):
            arc_dips[bi] = float(grng.uniform(0.06, 0.14))
        arc_skew = grng.uniform(0.42, 0.58, n_lobes)

        n_poly = 300
        thetas = np.linspace(0.0, 2.0 * math.pi, n_poly, endpoint=False)
        radii = np.empty(n_poly, dtype=np.float64)

        ang_ext = np.concatenate([lobe_angles, [lobe_angles[0] + 2.0 * math.pi]])
        rad_ext = np.concatenate([lobe_radii, [lobe_radii[0]]])

        for j, th in enumerate(thetas):
            t_adj = th if th >= ang_ext[0] else th + 2.0 * math.pi
            idx = int(np.searchsorted(ang_ext, t_adj, side="right")) - 1
            idx = max(0, min(idx, n_lobes - 1))
            span = max(1e-6, ang_ext[idx + 1] - ang_ext[idx])
            u = (t_adj - ang_ext[idx]) / span
            r_lin = (1.0 - u) * rad_ext[idx] + u * rad_ext[idx + 1]
            # Power < 1 gives taut, sweeping U-shaped concave arcs and
            # realistically tapered focal-adhesion tips (not blunt starfish!)
            pk = arc_skew[idx]
            s_u = (u / pk) if u < pk else ((1.0 - u) / (1.0 - pk))
            dip = arc_dips[idx] * (math.sin(0.5 * math.pi * s_u) ** 0.78)
            radii[j] = r_lin * (1.0 - dip)

        # Light smoothing (small kernel) keeps tips gracefully tapered while
        # removing mathematical cusps
        k_rad = np.exp(-0.5 * (np.arange(-3, 4) / 1.15) ** 2)
        k_rad /= k_rad.sum()
        radii = np.convolve(np.pad(radii, 3, mode="wrap"), k_rad, mode="valid")

        # Fine organic lamellipodial micro-ruffles along perimeter
        p1, p2, p3, p4 = grng.uniform(0.0, 2.0 * math.pi, 4)
        radii *= (
            1.0
            + 0.018 * np.cos(4.0 * thetas + p1)
            + 0.011 * np.cos(11.0 * thetas + p2)
            + 0.007 * np.cos(19.0 * thetas + p3)
            + 0.005 * np.cos(31.0 * thetas + p4)
        )

        # Center slightly jittered around world center
        cx0 = ws * 0.5 + float(grng.uniform(-ws * 0.02, ws * 0.02))
        cy0 = ws * 0.5 + float(grng.uniform(-ws * 0.02, ws * 0.02))
        pts_x = cx0 + radii * np.cos(thetas)
        pts_y = cy0 + radii * np.sin(thetas)

        # Fit generously inside FOV while keeping a clean margin for phase halo
        margin_border = ws * 0.045
        scale_fit = 1.0
        for val_min, val_max, lim_lo, lim_hi in (
            (float(pts_x.min()), float(pts_x.max()), margin_border, ws - margin_border),
            (float(pts_y.min()), float(pts_y.max()), margin_border, ws - margin_border),
        ):
            if val_min < lim_lo:
                scale_fit = min(scale_fit, (cx0 - lim_lo) / max(cx0 - val_min, 1.0))
            if val_max > lim_hi:
                scale_fit = min(scale_fit, (lim_hi - cx0) / max(val_max - cx0, 1.0))
        # Recenter bbox cleanly around world center so spread cell fills FOV nicely
        radii *= scale_fit
        pts_x = cx0 + radii * np.cos(thetas)
        pts_y = cy0 + radii * np.sin(thetas)
        shift_x = ws * 0.5 - 0.5 * (float(pts_x.min()) + float(pts_x.max()))
        shift_y = ws * 0.5 - 0.5 * (float(pts_y.min()) + float(pts_y.max()))
        pts_x += shift_x
        pts_y += shift_y

        self._cell_poly_w = np.stack([pts_x, pts_y], axis=1).astype(np.float32)
        self._cell_cx = float(pts_x.mean())
        self._cell_cy = float(pts_y.mean())
        self._cell_radius = float(radii.mean())
        self._lobe_tips_w = np.stack([
            cx0 + shift_x + lobe_radii * scale_fit * np.cos(lobe_angles),
            cy0 + shift_y + lobe_radii * scale_fit * np.sin(lobe_angles),
        ], axis=1).astype(np.float32)

        # Rasterize cell mask at 2x world resolution then downsample for crisp AA
        cell_hi = np.zeros((ws * 2, ws * 2), dtype=np.uint8)
        cv2.fillPoly(
            cell_hi,
            [np.rint(self._cell_poly_w * 2.0).astype(np.int32)],
            255, lineType=cv2.LINE_AA,
        )
        self._cell_mask_w = cv2.resize(
            cell_hi, (ws, ws), interpolation=cv2.INTER_AREA
        ).astype(np.float32) / 255.0
        cell_bin = (self._cell_mask_w >= 0.5).astype(np.uint8)
        self._cell_dist_in = cv2.distanceTransform(cell_bin, cv2.DIST_L2, 5)

        # --- 2. Organic oval / gently bean-shaped eccentric nucleus ---
        self._mtoc_angle = float(grng.uniform(0.0, 2.0 * math.pi))
        nuc_shift = ws * float(grng.uniform(0.032, 0.060))
        ncx = self._cell_cx - nuc_shift * math.cos(self._mtoc_angle)
        ncy = self._cell_cy - nuc_shift * math.sin(self._mtoc_angle)

        nuc_a = ws * float(grng.uniform(0.116, 0.134))  # semi-major (~60-68 px)
        nuc_b = nuc_a * float(grng.uniform(0.68, 0.78))  # semi-minor (~43-51 px)
        nuc_angle = self._mtoc_angle + math.pi * 0.5 + float(grng.uniform(-0.28, 0.28))

        n_nuc = 128
        nt = np.linspace(0.0, 2.0 * math.pi, n_nuc, endpoint=False)
        lx = nuc_a * np.cos(nt)
        ly = nuc_b * np.sin(nt)
        # Gentle kidney-bean indentation facing the MTOC side
        d_ang = np.arctan2(np.sin(nt + math.pi * 0.5), np.cos(nt + math.pi * 0.5))
        bean_depth = float(grng.uniform(0.09, 0.16)) * nuc_b
        ly = ly + bean_depth * np.exp(-(d_ang / 0.62) ** 2)
        np1, np2 = grng.uniform(0.0, 2.0 * math.pi, 2)
        wobble = 1.0 + 0.022 * np.cos(2.0 * nt + np1) + 0.016 * np.cos(3.0 * nt + np2)
        lx *= wobble
        ly *= wobble

        ca, sa = math.cos(nuc_angle), math.sin(nuc_angle)
        nx = ncx + lx * ca - ly * sa
        ny = ncy + lx * sa + ly * ca

        # Guarantee comfortable cytoplasmic margin around the entire nucleus
        for _ in range(12):
            ix = np.clip(np.rint(nx).astype(int), 0, ws - 1)
            iy = np.clip(np.rint(ny).astype(int), 0, ws - 1)
            min_clear = float(self._cell_dist_in[iy, ix].min())
            if min_clear >= 26.0:
                break
            dx_s = (self._cell_cx - ncx) * 0.25
            dy_s = (self._cell_cy - ncy) * 0.25
            ncx += dx_s
            ncy += dy_s
            nx += dx_s
            ny += dy_s
            if min_clear < 18.0:
                nx = ncx + (nx - ncx) * 0.94
                ny = ncy + (ny - ncy) * 0.94
                nuc_a *= 0.94
                nuc_b *= 0.94

        self._nuc_poly_w = np.stack([nx, ny], axis=1).astype(np.float32)
        self._nuc_cx = float(nx.mean())
        self._nuc_cy = float(ny.mean())
        self._nuc_a = float(nuc_a)
        self._nuc_b = float(nuc_b)
        self._nuc_angle = float(nuc_angle)
        self._nuc_radius = float(0.5 * (nuc_a + nuc_b))

        # Rasterize nucleus mask & exact distance fields
        nuc_hi = np.zeros((ws * 2, ws * 2), dtype=np.uint8)
        cv2.fillPoly(
            nuc_hi,
            [np.rint(self._nuc_poly_w * 2.0).astype(np.int32)],
            255, lineType=cv2.LINE_AA,
        )
        self._nuc_mask_w = cv2.resize(
            nuc_hi, (ws, ws), interpolation=cv2.INTER_AREA
        ).astype(np.float32) / 255.0
        nuc_bin = (self._nuc_mask_w >= 0.5).astype(np.uint8)
        self._nuc_dist_in = cv2.distanceTransform(nuc_bin, cv2.DIST_L2, 5)
        self._nuc_dist_out = cv2.distanceTransform(1 - nuc_bin, cv2.DIST_L2, 5)

        # Unit gradients for smooth boundary deflection
        cgx = cv2.Sobel(self._cell_dist_in, cv2.CV_32F, 1, 0, ksize=3)
        cgy = cv2.Sobel(self._cell_dist_in, cv2.CV_32F, 0, 1, ksize=3)
        cnorm = np.hypot(cgx, cgy) + 1e-6
        self._cell_gx = cgx / cnorm
        self._cell_gy = cgy / cnorm

        ngx = cv2.Sobel(self._nuc_dist_out, cv2.CV_32F, 1, 0, ksize=3)
        ngy = cv2.Sobel(self._nuc_dist_out, cv2.CV_32F, 0, 1, ksize=3)
        nnorm = np.hypot(ngx, ngy) + 1e-6
        self._nuc_gx = ngx / nnorm
        self._nuc_gy = ngy / nnorm

        # --- 3. 1-3 irregular, varied-size nucleoli (NEVER symmetric twin bowling-ball circles!) ---
        n_nucleoli = int(grng.choice([1, 2, 2, 3]))
        self._nucleoli = []
        placed_n: list[tuple[float, float]] = []
        for ni in range(n_nucleoli):
            for _ in range(18):
                sx = float(grng.uniform(-0.46, 0.46))
                sy = float(grng.uniform(-0.38, 0.38))
                if sx * sx + sy * sy > 0.34:
                    continue
                if all(math.hypot(sx - ex, sy - ey) > 0.34 for ex, ey in placed_n):
                    placed_n.append((sx, sy))
                    break
            else:
                sx = float(grng.uniform(-0.35, 0.35))
                sy = float(grng.uniform(-0.28, 0.28))
            ox_l = sx * nuc_a
            oy_l = sy * nuc_b
            px = self._nuc_cx + ox_l * ca - oy_l * sa
            py = self._nuc_cy + ox_l * sa + oy_l * ca
            # Distinct size hierarchy: dominant + smaller secondary/tertiary
            if ni == 0:
                rx = float(grng.uniform(0.18, 0.25) * nuc_b)
            elif ni == 1:
                rx = float(grng.uniform(0.11, 0.17) * nuc_b)
            else:
                rx = float(grng.uniform(0.08, 0.13) * nuc_b)
            ry = float(rx * grng.uniform(0.68, 0.92))
            ix = int(np.clip(round(px), 0, ws - 1))
            iy = int(np.clip(round(py), 0, ws - 1))
            if self._nuc_dist_in[iy, ix] < rx + 4.5:
                px = self._nuc_cx + (px - self._nuc_cx) * 0.68
                py = self._nuc_cy + (py - self._nuc_cy) * 0.68
                rx = min(rx, max(3.5, float(self._nuc_dist_in[int(py), int(px)]) - 4.5))
                ry = rx * 0.80
            ang_deg = float(grng.uniform(0.0, 180.0))
            dens = float(grng.uniform(0.76, 1.0) if ni == 0 else grng.uniform(0.56, 0.88))
            self._nucleoli.append((px, py, rx, ry, ang_deg, dens))

        # 6-10 bright heterochromatin chromocenters for authentic DAPI mottling
        self._chromocenters = []
        for _ in range(int(grng.integers(6, 11))):
            sx = float(grng.uniform(-0.74, 0.74))
            sy = float(grng.uniform(-0.68, 0.68))
            if sx * sx + sy * sy < 0.78:
                ox_l = sx * nuc_a
                oy_l = sy * nuc_b
                px = self._nuc_cx + ox_l * ca - oy_l * sa
                py = self._nuc_cy + ox_l * sa + oy_l * ca
                cr = float(grng.uniform(2.5, 6.2))
                camp = float(grng.uniform(0.28, 0.62))
                self._chromocenters.append((px, py, cr, camp))

        # --- 4. Static perinuclear vesicles / granules & substrate debris ---
        self._phase_vesicles = []  # (x, y, r, bright_refractile, strength)
        cyto_ys, cyto_xs = np.where(
            (self._cell_dist_in > 10.0) & (self._nuc_dist_out > 2.5)
            & (self._nuc_dist_out < 78.0)
        )
        if len(cyto_xs) > 0:
            dists = self._nuc_dist_out[cyto_ys, cyto_xs]
            weights = np.exp(-dists / 26.0)
            cdf_v = np.cumsum(weights)
            cdf_v /= cdf_v[-1]
            # Fine dark cytoplasmic granules / lysosomes
            n_dark = int(grng.integers(95, 140))
            idx_d = np.clip(np.searchsorted(cdf_v, grng.random(n_dark)), 0, len(cyto_xs) - 1)
            for k in idx_d:
                self._phase_vesicles.append((
                    float(cyto_xs[k]) + float(grng.uniform(-0.5, 0.5)),
                    float(cyto_ys[k]) + float(grng.uniform(-0.5, 0.5)),
                    float(grng.uniform(0.65, 1.45)),
                    False,
                    float(grng.uniform(0.55, 1.0)),
                ))
            # Subtle phase-bright refractile lipid droplets / endosomes
            n_bright = int(grng.integers(12, 20))
            idx_b = np.clip(np.searchsorted(cdf_v, grng.random(n_bright)), 0, len(cyto_xs) - 1)
            for k in idx_b:
                self._phase_vesicles.append((
                    float(cyto_xs[k]) + float(grng.uniform(-0.5, 0.5)),
                    float(cyto_ys[k]) + float(grng.uniform(-0.5, 0.5)),
                    float(grng.uniform(0.85, 1.75)),
                    True,
                    float(grng.uniform(0.6, 1.0)),
                ))

        # Subtle out-of-focus substrate debris outside cell
        self._debris = []
        for _ in range(int(grng.integers(3, 7))):
            dx = float(grng.uniform(15, ws - 15))
            dy = float(grng.uniform(15, ws - 15))
            if self._cell_dist_in[int(dy), int(dx)] == 0:
                self._debris.append((dx, dy, float(grng.uniform(1.0, 2.4))))

    # ----------------------------------------------------------------
    # Cytoplasm queries & smooth organic boundary deflection
    # ----------------------------------------------------------------

    def _in_cytoplasm(self, x: float, y: float) -> bool:
        """Check if point (world coords) is inside organic cell and outside nucleus."""
        ix = int(round(x))
        iy = int(round(y))
        if ix < 1 or ix >= self.width - 1 or iy < 1 or iy >= self.height - 1:
            return False
        return bool(self._cell_dist_in[iy, ix] > 4.0
                    and self._nuc_dist_out[iy, ix] > 2.5)

    def _in_cytoplasm_loose(self, x: float, y: float) -> bool:
        """Cytoplasm test allowing tubules close to the nuclear envelope & cortex."""
        ix = int(round(x))
        iy = int(round(y))
        if ix < 1 or ix >= self.width - 1 or iy < 1 or iy >= self.height - 1:
            return False
        return bool(self._cell_dist_in[iy, ix] > 2.0
                    and self._nuc_dist_out[iy, ix] > 1.0)

    def _deflect_to_cytoplasm(self, x: float, y: float,
                              min_cell_margin: float = 4.0,
                              min_nuc_margin: float = 2.0) -> tuple[float, float, bool]:
        """Push (x, y) smoothly back inside organic cytoplasm if it crosses
        the cell cortex or nuclear envelope. Returns (x, y, deflected)."""
        ws = self.width
        x = float(np.clip(x, 2.0, ws - 3.0))
        y = float(np.clip(y, 2.0, ws - 3.0))
        ix, iy = int(round(x)), int(round(y))
        deflected = False

        dc = float(self._cell_dist_in[iy, ix])
        if dc < min_cell_margin:
            push = (min_cell_margin - dc) + 1.2
            gx = float(self._cell_gx[iy, ix])
            gy = float(self._cell_gy[iy, ix])
            if abs(gx) + abs(gy) < 0.1:
                dx, dy = self._cell_cx - x, self._cell_cy - y
                d = math.hypot(dx, dy) + 1e-6
                gx, gy = dx / d, dy / d
            x += gx * push
            y += gy * push
            deflected = True

        x = float(np.clip(x, 2.0, ws - 3.0))
        y = float(np.clip(y, 2.0, ws - 3.0))
        ix, iy = int(round(x)), int(round(y))

        dn = float(self._nuc_dist_out[iy, ix])
        if dn < min_nuc_margin:
            push = (min_nuc_margin - dn) + 1.2
            gx = float(self._nuc_gx[iy, ix])
            gy = float(self._nuc_gy[iy, ix])
            if abs(gx) + abs(gy) < 0.1:
                dx, dy = x - self._nuc_cx, y - self._nuc_cy
                d = math.hypot(dx, dy) + 1e-6
                gx, gy = dx / d, dy / d
            x += gx * push
            y += gy * push
            deflected = True

        return x, y, deflected

    # ----------------------------------------------------------------
    # Mitochondrial network generation (branching microtubule-guided web)
    # ----------------------------------------------------------------

    def _make_tubule_dict(self, points, width: float, brightness: float) -> dict:
        return {
            "points": points,
            "width": float(width),
            "brightness": float(brightness),
            "alive": True,
            "mod_phase": float(self.rng.uniform(0.0, 2.0 * math.pi)),
            "mod_freq": float(self.rng.uniform(0.55, 1.15)),
            "seed_id": int(self.rng.integers(0, 2**31 - 1)),
        }

    def _generate_network(self, n_tubules: int, fragmentation: float):
        """Generate a realistic branching COS-7/U2OS mitochondrial reticulum.

        Phase 0 (~26%): Dense perinuclear & MTOC reticulum interwoven around
                        the nuclear envelope (richest on the bean indentation).
        Phase 1 (~38%): Long undulating tubules radiating outward along
                        microtubule-like tracks all the way into the spread
                        lamellipodial lobes (NO curlicue loop-de-loops!).
        Phase 2 (~36%): Acute-angle anastomosing Y-branches & fine peripheral
                        twigs + scattered peripheral ovoids/puncta.
        """
        self._tubules = []

        peri_ys, peri_xs = np.where(
            (self._cell_dist_in > 5.0)
            & (self._nuc_dist_out >= 1.5)
            & (self._nuc_dist_out <= 38.0)
        )
        if len(peri_xs) > 0:
            ang_p = np.arctan2(peri_ys - self._nuc_cy, peri_xs - self._nuc_cx)
            d_mtoc = np.cos(ang_p - self._mtoc_angle)
            peri_w = np.exp(-self._nuc_dist_out[peri_ys, peri_xs] / 19.0) * (1.0 + 0.75 * np.clip(d_mtoc, -0.35, 1.0))
            peri_cdf = np.cumsum(peri_w)
            peri_cdf /= peri_cdf[-1]
        else:
            peri_cdf = None

        # Inner-to-mid cytoplasmic pool for launching radiating tubules evenly
        # across all angular sectors so every lamellipodial lobe fills naturally
        rad_ys, rad_xs = np.where(
            (self._cell_dist_in > 6.0) & (self._nuc_dist_out >= 3.0)
        )
        if len(rad_xs) > 0:
            rad_w = np.exp(-self._nuc_dist_out[rad_ys, rad_xs] / 52.0) + 0.16
            rad_cdf = np.cumsum(rad_w)
            rad_cdf /= rad_cdf[-1]
        else:
            rad_cdf = None

        n_perinuc = max(8, int(n_tubules * 0.25))
        for _ in range(n_perinuc):
            t = self._perinuclear_tubule(fragmentation, peri_xs, peri_ys, peri_cdf)
            if t is not None:
                self._tubules.append(t)

        n_seeds = max(12, int(n_tubules * 0.36))
        for k in range(n_seeds):
            # Stratified angular hint ensures every spread lobe gets filaments
            sector_ang = (2.0 * math.pi * k / max(1, n_seeds)) + float(self.rng.uniform(-0.22, 0.22))
            t = self._radiating_tubule(fragmentation, rad_xs, rad_ys, rad_cdf, sector_ang)
            if t is not None:
                self._tubules.append(t)

        # ~7% natural scattered peripheral ovoids / short rods (authentic COS-7 look)
        n_puncta = max(0, int(n_tubules * 0.07))
        for _ in range(n_puncta):
            if rad_cdf is None or len(rad_xs) == 0:
                break
            idx = min(int(np.searchsorted(rad_cdf, self.rng.random())), len(rad_xs) - 1)
            px = float(rad_xs[idx]) + float(self.rng.uniform(-0.5, 0.5))
            py = float(rad_ys[idx]) + float(self.rng.uniform(-0.5, 0.5))
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            plen = float(self.rng.uniform(2.5, 7.5))
            qx, qy, _ = self._deflect_to_cytoplasm(px + plen * math.cos(ang),
                                                   py + plen * math.sin(ang))
            self._tubules.append(self._make_tubule_dict(
                [(px, py), (qx, qy)],
                float(self.rng.uniform(1.0, 1.9)),
                float(self.rng.uniform(100.0, 185.0)),
            ))

        n_branches = max(0, n_tubules - len(self._tubules))
        for _ in range(n_branches):
            if not self._tubules:
                break
            b = self._branch_from_existing(fragmentation)
            if b is not None:
                self._tubules.append(b)

    def _perinuclear_tubule(self, fragmentation: float,
                            peri_xs, peri_ys, peri_cdf):
        """Generate an interwoven perinuclear tubule hugging the nuclear zone
        and occasionally radiating slightly outward into the inner reticulum."""
        if peri_cdf is None or len(peri_xs) == 0:
            return None
        idx = min(int(np.searchsorted(peri_cdf, self.rng.random())), len(peri_xs) - 1)
        x1 = float(peri_xs[idx]) + float(self.rng.uniform(-0.5, 0.5))
        y1 = float(peri_ys[idx]) + float(self.rng.uniform(-0.5, 0.5))

        if self.rng.random() < fragmentation:
            length = float(self.rng.uniform(5.0, 13.0))
        else:
            length = float(self.rng.uniform(22.0, 56.0))

        ix, iy = int(round(x1)), int(round(y1))
        radial_ang = math.atan2(float(self._nuc_gy[iy, ix]), float(self._nuc_gx[iy, ix]))
        sign = 1.0 if self.rng.random() < 0.5 else -1.0
        # Mix tangential wrapping and oblique outward weaving
        oblique = float(self.rng.uniform(-0.45, 0.45))
        direction = radial_ang + sign * (math.pi * 0.44 + oblique)

        step = 3.8
        n_points = max(3, int(round(length / step)))
        points = [(x1, y1)]
        x, y = x1, y1
        max_ring = float(self.rng.uniform(22.0, 48.0))

        for _ in range(1, n_points):
            ix = int(np.clip(round(x), 1, self.width - 2))
            iy = int(np.clip(round(y), 1, self.height - 2))
            dn = float(self._nuc_dist_out[iy, ix])
            local_rad = math.atan2(float(self._nuc_gy[iy, ix]), float(self._nuc_gx[iy, ix]))
            target_dir = local_rad + sign * math.pi * 0.48
            if dn > max_ring:
                target_dir = local_rad + sign * math.pi * 0.65
            ang_diff = math.atan2(math.sin(target_dir - direction), math.cos(target_dir - direction))
            # Ornstein-Uhlenbeck steering around target_dir (wavy, never curlicue!)
            direction += 0.28 * ang_diff + float(self.rng.normal(0.0, 0.26))

            x += step * math.cos(direction)
            y += step * math.sin(direction)
            x, y, deflected = self._deflect_to_cytoplasm(x, y, min_cell_margin=4.0, min_nuc_margin=1.5)
            if deflected and len(points) >= 3:
                if math.hypot(x - points[-1][0], y - points[-1][1]) < 1.2:
                    break
            points.append((x, y))

        width = float(np.clip(self.rng.lognormal(mean=0.32, sigma=0.22), 0.95, 2.2))
        if self.rng.random() < 0.08:
            brightness = float(self.rng.uniform(60.0, 100.0))
        else:
            brightness = float(self.rng.uniform(120.0, 195.0))

        return self._make_tubule_dict(points, width, brightness)

    def _radiating_tubule(self, fragmentation: float,
                          rad_xs, rad_ys, rad_cdf, sector_ang: float):
        """Generate a sinuous microtubule-guided tubule radiating outward from
        the perinuclear zone into the spread lamellipodial lobes."""
        # Start near the perinuclear zone along sector_ang (70%) or random cytoplasm (30%)
        x1 = y1 = None
        if self.rng.random() < 0.72:
            # Cast ray from nucleus along sector_ang to find inner cytoplasm start
            ca, sa = math.cos(sector_ang), math.sin(sector_ang)
            r_start = float(self._nuc_radius * 0.72)
            for dr in range(0, 120, 3):
                tx = self._nuc_cx + (r_start + dr) * ca
                ty = self._nuc_cy + (r_start + dr) * sa
                ix, iy = int(round(tx)), int(round(ty))
                if 2 <= ix < self.width - 2 and 2 <= iy < self.height - 2:
                    if self._nuc_dist_out[iy, ix] >= 3.5 and self._cell_dist_in[iy, ix] > 10.0:
                        # Offset slightly further outward along the ray
                        off = float(self.rng.uniform(0.0, 24.0))
                        cand_x = tx + off * ca
                        cand_y = ty + off * sa
                        if self._in_cytoplasm(cand_x, cand_y):
                            x1, y1 = cand_x, cand_y
                        else:
                            x1, y1 = tx, ty
                        break
        if x1 is None:
            if rad_cdf is None or len(rad_xs) == 0:
                return None
            idx = min(int(np.searchsorted(rad_cdf, self.rng.random())), len(rad_xs) - 1)
            x1 = float(rad_xs[idx]) + float(self.rng.uniform(-0.5, 0.5))
            y1 = float(rad_ys[idx]) + float(self.rng.uniform(-0.5, 0.5))

        # ~8% natural small peripheral ovoids/puncta even in healthy cells
        is_frag = (self.rng.random() < fragmentation) or (self.rng.random() < 0.08)
        if is_frag:
            length = float(self.rng.uniform(4.5, 13.0))
        else:
            length = float(self.rng.uniform(62.0, 185.0))

        # Persistent outward microtubule-track direction (slowly drifts, never loops!)
        track_dir = math.atan2(y1 - self._nuc_cy, x1 - self._nuc_cx) + float(self.rng.normal(0.0, 0.28))
        direction = track_dir + float(self.rng.normal(0.0, 0.25))

        step = 4.0
        n_points = max(2, int(round(length / step)))
        points = [(x1, y1)]
        x, y = x1, y1
        wiggle_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        wiggle_freq = float(self.rng.uniform(0.30, 0.56))
        wiggle_amp = float(self.rng.uniform(0.28, 0.52))

        for k in range(1, n_points):
            # Track slowly curves organically (curved microtubule tracks)
            track_dir += float(self.rng.normal(0.0, 0.085))
            # Desired local heading = gentle sinusoidal wave around track_dir
            desired = track_dir + wiggle_amp * math.sin(wiggle_phase + k * wiggle_freq)
            ang_diff = math.atan2(math.sin(desired - direction), math.cos(desired - direction))
            direction += 0.38 * ang_diff + float(self.rng.normal(0.0, 0.23))

            # Approaching the outer cell membrane: gently bend along cortex
            ix = int(np.clip(round(x), 1, self.width - 2))
            iy = int(np.clip(round(y), 1, self.height - 2))
            dc = float(self._cell_dist_in[iy, ix])
            if dc < 9.0:
                in_ang = math.atan2(float(self._cell_gy[iy, ix]), float(self._cell_gx[iy, ix]))
                t1 = in_ang + math.pi * 0.5
                t2 = in_ang - math.pi * 0.5
                d1 = abs(math.atan2(math.sin(t1 - direction), math.cos(t1 - direction)))
                d2 = abs(math.atan2(math.sin(t2 - direction), math.cos(t2 - direction)))
                tang = t1 if d1 < d2 else t2
                diff = math.atan2(math.sin(tang - direction), math.cos(tang - direction))
                direction += 0.45 * diff
                track_dir = direction

            x += step * math.cos(direction)
            y += step * math.sin(direction)
            x, y, deflected = self._deflect_to_cytoplasm(x, y, min_cell_margin=3.5, min_nuc_margin=2.0)
            if deflected and len(points) >= 4:
                # Terminate cleanly near cortex instead of bunching at the edge
                if dc < 5.5 or math.hypot(x - points[-1][0], y - points[-1][1]) < 1.3:
                    break
            points.append((x, y))

        width = float(np.clip(self.rng.lognormal(mean=0.25, sigma=0.24), 0.85, 2.1))
        if self.rng.random() < 0.14:
            brightness = float(self.rng.uniform(55.0, 95.0))
        else:
            brightness = float(self.rng.uniform(110.0, 190.0))

        return self._make_tubule_dict(points, width, brightness)

    def _branch_from_existing(self, fragmentation: float):
        """Sprout a forward-angled anastomosing Y-branch from an interior point
        of an existing tubule (creates realistic branching reticulum, not 90° spikes)."""
        alive = [t for t in self._tubules if t["alive"] and len(t["points"]) >= 4]
        if not alive:
            return None
        parent = alive[int(self.rng.integers(0, len(alive)))]
        pts = parent["points"]

        junc_idx = int(self.rng.integers(1, len(pts) - 1))
        jx, jy = pts[junc_idx]

        dx = pts[min(junc_idx + 1, len(pts) - 1)][0] - pts[max(0, junc_idx - 1)][0]
        dy = pts[min(junc_idx + 1, len(pts) - 1)][1] - pts[max(0, junc_idx - 1)][1]
        parent_angle = math.atan2(dy, dx)
        sign = 1.0 if self.rng.random() < 0.5 else -1.0
        # Realistic acute-to-oblique Y-branching (some lateral cross-bridges for lacy mesh!)
        if self.rng.random() < 0.25:
            branch_angle = parent_angle + sign * float(self.rng.uniform(1.05, 1.70))
        else:
            branch_angle = parent_angle + sign * float(self.rng.uniform(0.48, 1.15))

        if self.rng.random() < fragmentation:
            length = float(self.rng.uniform(4.5, 13.0))
        else:
            length = float(self.rng.uniform(20.0, 82.0))

        step = 3.8
        n_points = max(2, int(round(length / step)))
        points = [(jx, jy)]
        x, y = jx, jy
        # Gently align branch's track outward while preserving lateral anastomoses
        out_ang = math.atan2(jy - self._nuc_cy, jx - self._nuc_cx)
        d_out = math.atan2(math.sin(out_ang - branch_angle), math.cos(out_ang - branch_angle))
        track_dir = branch_angle + 0.18 * d_out
        direction = branch_angle
        wiggle_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        wiggle_freq = float(self.rng.uniform(0.32, 0.58))

        for k in range(1, n_points):
            track_dir += float(self.rng.normal(0.0, 0.095))
            desired = track_dir + 0.36 * math.sin(wiggle_phase + k * wiggle_freq)
            ang_diff = math.atan2(math.sin(desired - direction), math.cos(desired - direction))
            direction += 0.38 * ang_diff + float(self.rng.normal(0.0, 0.24))

            x += step * math.cos(direction)
            y += step * math.sin(direction)
            x, y, deflected = self._deflect_to_cytoplasm(x, y, min_cell_margin=3.5, min_nuc_margin=2.0)
            if deflected and len(points) >= 3:
                if math.hypot(x - points[-1][0], y - points[-1][1]) < 1.3:
                    break
            points.append((x, y))

        brightness = float(np.clip(parent["brightness"] * self.rng.uniform(0.80, 1.15), 50.0, 205.0))
        width = float(np.clip(parent["width"] * self.rng.uniform(0.82, 1.06), 0.85, 2.1))

        return self._make_tubule_dict(points, width, brightness)

    # ----------------------------------------------------------------
    # Dynamics — Membrane potential & drug response
    # ----------------------------------------------------------------

    def apply_drug(self, drug_name: str, onset_rate: float = None):
        """Apply a mitochondrial drug that depolarizes membrane potential.

        Drugs reduce Δψ, which dims MitoTracker and increases fission rate:
          - CCCP/FCCP: protonophore, rapid severe depolarization (Δψ → ~0)
          - oligomycin: ATP synthase inhibitor, partial depolarization (Δψ → 0.6)
          - rotenone: Complex I inhibitor, moderate depolarization (Δψ → 0.3)
        """
        name = drug_name.lower()
        if name not in self._drug_profiles:
            raise ValueError(f"Unknown drug: {drug_name}. "
                             f"Available: {list(self._drug_profiles.keys())}")
        profile = self._drug_profiles[name]
        self._drug_active = True
        self._drug_name = name
        self._drug_target_psi = profile["target_psi"]
        self._drug_rate = onset_rate if onset_rate is not None else profile["onset_rate"]
        self._drug_washing_out = False

    def remove_drug(self, washout_rate: float = None):
        """Remove drug — membrane potential recovers gradually."""
        if not self._drug_active:
            return
        self._drug_washing_out = True
        if washout_rate is not None:
            self._drug_rate = washout_rate
        else:
            profile = self._drug_profiles.get(self._drug_name, {})
            self._drug_rate = profile.get("washout_rate", 0.04)
        self._drug_target_psi = 1.0

    def _update_membrane_potential(self):
        """Update Δψ toward target and adjust fission/fusion rates."""
        if not self._drug_active:
            return

        diff = self._drug_target_psi - self._membrane_potential
        self._membrane_potential += diff * self._drug_rate

        if self._drug_washing_out and abs(self._membrane_potential - 1.0) < 0.01:
            self._membrane_potential = 1.0
            self._drug_active = False
            self._drug_name = None
            self._drug_washing_out = False
            self.fission_rate = self._base_fission_rate
            self.fusion_rate = self._base_fusion_rate
            return

        psi = self._membrane_potential
        self.fission_rate = self._base_fission_rate * (1.0 + 3.0 * (1.0 - psi))
        self.fusion_rate = self._base_fusion_rate * (0.2 + 0.8 * psi)

    def _temp_rate_factor(self) -> float:
        """Temperature-dependent rate factor (Q10 ~ 2.0, optimal 37°C)."""
        temp = self._get_temperature()
        if temp < 10:
            return 0.05
        factor = 2.0 ** ((temp - 37) / 10.0)
        if temp > 42:
            factor *= max(0.05, 1.0 - (temp - 42) * 0.3)
        return factor

    def _check_perfusion_drug(self):
        """Check Perfusion device state and toggle drug delivery accordingly."""
        if "Perfusion" not in self.state_devices:
            return
        perf = self.state_devices.get("Perfusion", {})
        label = perf.get("label", "Off") if isinstance(perf, dict) else "Off"
        if label == "Drug":
            if not self._drug_active:
                self.apply_drug("cccp")
        else:
            if self._drug_active and not self._drug_washing_out:
                self.remove_drug()

    def get_network_state(self) -> dict:
        """Return current mitochondrial network fragmentation state."""
        alive = [t for t in self._tubules if t["alive"]]
        n_frags = len(alive)
        lengths = [len(t["points"]) for t in alive] if alive else [0]
        total_nodes = sum(lengths)
        mean_len = float(np.mean(lengths)) if alive else 0.0
        frag_idx = n_frags / max(1, total_nodes / 5)
        return {
            "n_fragments": n_frags,
            "mean_length": round(mean_len, 2),
            "total_nodes": total_nodes,
            "fragmentation_index": round(frag_idx, 3),
            "membrane_potential": round(self._membrane_potential, 3),
            "drug_active": self._drug_active,
            "drug_name": self._drug_name,
        }

    def step(self, dt: float = 1.0):
        """Advance dynamics by one time step: motility, fission, fusion, bleach."""
        if self.fixed_dt > 0:
            dt = self.fixed_dt
        self._step_count += 1
        self._time += dt

        self._accumulate_z_drift(dt)
        temp_factor = self._temp_rate_factor()
        self._check_perfusion_drug()
        self._update_membrane_potential()

        alive = [t for t in self._tubules if t["alive"]]

        # Motility: coherent travelling-wave tubule undulation + subtle node jitter
        jitter_scale = 0.20 * temp_factor * dt
        wave_amp = 0.28 * temp_factor * min(dt, 3.0)
        sim_t = float(self._time)
        for t in alive:
            pts = t["points"]
            n_pts = len(pts)
            if n_pts == 0:
                continue
            dx = self.rng.normal(0.0, jitter_scale, n_pts)
            dy = self.rng.normal(0.0, jitter_scale, n_pts)
            ph = float(t.get("mod_phase", 0.0))
            fq = float(t.get("mod_freq", 0.75))
            for j in range(n_pts):
                ux, uy = 0.0, 0.0
                if n_pts >= 3:
                    p_prev = pts[max(0, j - 1)]
                    p_next = pts[min(n_pts - 1, j + 1)]
                    tx = p_next[0] - p_prev[0]
                    ty = p_next[1] - p_prev[1]
                    tn = math.hypot(tx, ty) + 1e-6
                    # Normal-direction smooth sinusoidal undulation along tubule
                    w_val = wave_amp * math.sin(0.55 * sim_t + j * fq * 0.9 + ph)
                    ux = (-ty / tn) * w_val
                    uy = (tx / tn) * w_val
                px = pts[j][0] + float(dx[j]) + ux
                py = pts[j][1] + float(dy[j]) + uy
                if self._in_cytoplasm_loose(px, py):
                    pts[j] = (px, py)

        # Fission: random tubule splits
        fiss_p = self.fission_rate * temp_factor * dt
        for t in alive:
            if len(t["points"]) < 4:
                continue
            if self.rng.random() < fiss_p:
                self._do_fission(t)

        # Fusion: nearby endpoints merge (spatial KD-tree accelerated)
        alive = [t for t in self._tubules if t["alive"]]
        self._try_fusion(alive, rate_scale=temp_factor * dt)

        # Periodic dead-tubule cleanup
        self._cleanup_accum += dt
        if self._cleanup_accum >= 20.0:
            self._cleanup_accum = 0.0
            self._tubules = [t for t in self._tubules if t["alive"]]

        # Photobleaching scaled by active modality profile (skipped in dark catch-up)
        if not getattr(self, "_in_catchup", False):
            profile = self._active_modality_profile()
            bleach_mult = float(profile.get("bleach_rate_mult", 1.0))
            if bleach_mult > 0:
                bleach_step = 0.005 * bleach_mult * dt
                survive = max(0.0, 1.0 - bleach_step)
                for t in self._tubules:
                    if not t["alive"]:
                        continue
                    base = t.get("_brightness_floor", max(18.0, t["brightness"] * 0.10))
                    t["_brightness_floor"] = base
                    t["brightness"] = base + (t["brightness"] - base) * survive

        self._dirty = True

    def fast_forward(self, lag: float) -> None:
        """Advance mitochondrial dynamics across ``lag`` in the dark without clock desync."""
        lag = float(lag)
        if lag <= 0.0:
            return
        prev_catchup = getattr(self, "_in_catchup", False)
        prev_fixed = self.fixed_dt
        self._in_catchup = True
        self.fixed_dt = 0.0
        try:
            n_steps = min(20, max(1, int(np.ceil(lag / 5.0))))
            phys_dt = min(lag / n_steps, 5.0)
            t_start = self._time
            for _ in range(n_steps):
                self.step(phys_dt)
            # Keep internal clock synchronized with global plate lag
            self._time = t_start + lag
        finally:
            self.fixed_dt = prev_fixed
            self._in_catchup = prev_catchup

    def _do_fission(self, tubule):
        """Split a tubule at a random interior point."""
        pts = tubule["points"]
        if len(pts) < 4:
            return
        split_idx = int(self.rng.integers(2, len(pts) - 1))
        tubule["alive"] = False

        if split_idx >= 2:
            f1 = self._make_tubule_dict(list(pts[:split_idx]),
                                        tubule["width"], tubule["brightness"])
            f1["mod_phase"] = tubule.get("mod_phase", f1["mod_phase"])
            f1["mod_freq"] = tubule.get("mod_freq", f1["mod_freq"])
            self._tubules.append(f1)
        if len(pts) - split_idx >= 2:
            f2 = self._make_tubule_dict(list(pts[split_idx:]),
                                        tubule["width"], tubule["brightness"])
            f2["mod_phase"] = tubule.get("mod_phase", f2["mod_phase"]) + split_idx * f2["mod_freq"]
            f2["mod_freq"] = tubule.get("mod_freq", f2["mod_freq"])
            self._tubules.append(f2)

        self._event_log.append((self._time, "fission", {
            "position": list(pts[split_idx]),
        }))

    def _try_fusion(self, alive_tubules, rate_scale: float = 1.0):
        """Try to fuse nearby tubule endpoints using a spatial KD-tree."""
        if len(alive_tubules) < 2:
            return

        endpoints = []
        coords = []
        for i, t in enumerate(alive_tubules):
            pts = t["points"]
            endpoints.append((i, 0))
            coords.append(pts[0])
            endpoints.append((i, -1))
            coords.append(pts[-1])

        ep_arr = np.asarray(coords, dtype=np.float32)
        tree = cKDTree(ep_arr)
        pairs = tree.query_pairs(12.0, output_type="ndarray")
        if len(pairs) == 0:
            return

        fuse_p = self.fusion_rate * rate_scale
        fused = set()

        for a, b in pairs:
            i_a, end_a = endpoints[int(a)]
            i_b, end_b = endpoints[int(b)]
            if i_a == i_b or i_a in fused or i_b in fused:
                continue
            if self.rng.random() < fuse_p:
                t_a = alive_tubules[i_a]
                t_b = alive_tubules[i_b]
                pts_a = list(t_a["points"])
                pts_b = list(t_b["points"])
                if end_a == 0:
                    pts_a = pts_a[::-1]
                if end_b == -1:
                    pts_b = pts_b[::-1]

                merged = self._make_tubule_dict(
                    pts_a + pts_b,
                    0.5 * (t_a["width"] + t_b["width"]),
                    0.5 * (t_a["brightness"] + t_b["brightness"]),
                )
                t_a["alive"] = False
                t_b["alive"] = False
                self._tubules.append(merged)
                fused.add(i_a)
                fused.add(i_b)

                x1, y1 = coords[int(a)]
                x2, y2 = coords[int(b)]
                self._event_log.append((self._time, "fusion", {
                    "position": [(x1 + x2) * 0.5, (y1 + y2) * 0.5],
                }))

    # ----------------------------------------------------------------
    # Cached static textures & optical fields
    # ----------------------------------------------------------------

    def _ensure_static_textures(self) -> dict:
        """Lazily build world-resolution periodic multi-scale texture fields
        and the 3D cell thickness dome (shared across BF, DAPI, Mito)."""
        if self._static_tex_w is not None:
            return self._static_tex_w

        ws = self.width
        trng = np.random.default_rng(self._seed + 7777)

        # Multi-scale periodic Fourier noise (tileable, zero-mean, unit-std)
        tex_fine = _periodic_noise((ws, ws), sigma=1.0, rng=trng)
        tex_med = _periodic_noise((ws, ws), sigma=2.8, rng=trng)
        tex_coarse = _periodic_noise((ws, ws), sigma=11.0, rng=trng)

        # 3D Optical Thickness Dome T (peaks in perinuclear mound, thins smoothly
        # across spread lamellipodia toward the undulating cortex)
        edge_ramp = np.clip(self._cell_dist_in / 34.0, 0.0, 1.0) ** 0.60
        peri_dome = np.exp(-((self._nuc_dist_out / 60.0) ** 1.7)).astype(np.float32)
        T_raw = self._cell_mask_w * (0.16 + 0.34 * edge_ramp + 0.50 * peri_dome)
        T = _fast_blur(T_raw, 3.2) * self._cell_mask_w

        # Soft nucleus dome (lens-shaped 3D nuclear thickness)
        max_nd = max(float(self._nuc_dist_in.max()), 1.0)
        nuc_dome_raw = np.clip(self._nuc_dist_in / max_nd, 0.0, 1.0) ** 0.36
        nuc_dome = _fast_blur(nuc_dome_raw.astype(np.float32), 1.3)
        nuc_soft = _fast_blur(self._nuc_mask_w, 0.9)

        # Soft irregular varied-density nucleoli mask (shared between BF and DAPI for exact registration!)
        nucleoli_hi = np.zeros((ws * 2, ws * 2), dtype=np.float32)
        for entry in self._nucleoli:
            px, py, rx, ry, ang_deg = entry[:5]
            dens = float(entry[5]) if len(entry) > 5 else 0.85
            cv2.ellipse(
                nucleoli_hi,
                (int(round(px * 2)), int(round(py * 2))),
                (max(2, int(round(rx * 2))), max(2, int(round(ry * 2)))),
                ang_deg, 0, 360, dens, -1, cv2.LINE_AA,
            )
        nucleoli_w = cv2.resize(nucleoli_hi, (ws, ws), interpolation=cv2.INTER_AREA)

        # Heterochromatin chromocenters map for rich mottled DAPI
        chromo_w = np.zeros((ws, ws), dtype=np.float32)
        for px, py, cr, camp in getattr(self, "_chromocenters", []):
            cv2.circle(
                chromo_w,
                (int(round(px)), int(round(py))),
                max(1, int(round(cr))),
                float(camp), -1, cv2.LINE_AA,
            )
        chromo_w = _fast_blur(chromo_w, 2.2)

        self._static_tex_w = {
            "fine": tex_fine,
            "med": tex_med,
            "coarse": tex_coarse,
            "T": T,
            "peri_dome": peri_dome,
            "nuc_dome": nuc_dome,
            "nuc_soft": nuc_soft,
            "nucleoli_w": nucleoli_w,
            "chromo_w": chromo_w,
        }
        return self._static_tex_w

    def _ensure_static_bf_base(self) -> np.ndarray:
        """Lazily build and cache the static phase-contrast cell base at
        internal resolution (everything except the moving mitochondria)."""
        if self._static_bf_base is not None:
            return self._static_bf_base

        s = self.internal_scale
        iw, ih = self._iw, self._ih
        ws = self.width
        st = self._ensure_static_textures()

        T = st["T"]
        peri_dome = st["peri_dome"]
        nuc_soft = st["nuc_soft"]
        nucleoli_w = st["nucleoli_w"]
        tex_fine = st["fine"]
        tex_med = st["med"]
        tex_coarse = st["coarse"]
        cell_mask = self._cell_mask_w

        # Build the smooth base optical field at world resolution (512x512)
        # with subtle fine coverslip medium grain (avoiding cloudy macro-blotches)
        bg_val = 148.0
        bf_w = np.full((ws, ws), bg_val, dtype=np.float32)
        bf_w += (1.0 - cell_mask) * (0.42 * tex_coarse + 0.52 * tex_med + 0.75 * tex_fine)

        # Subtle out-of-focus substrate debris specks (far from cell)
        debris_w = np.zeros((ws, ws), dtype=np.float32)
        for dx, dy, dr in self._debris:
            cv2.circle(debris_w, (int(round(dx)), int(round(dy))),
                       max(1, int(round(dr))), 1.0, -1, cv2.LINE_AA)
        if self._debris:
            debris_soft = _fast_blur(debris_w, 1.0)
            bf_w -= 16.0 * debris_soft
            debris_halo = np.clip(_fast_blur(debris_soft, 3.5) - debris_soft, 0.0, None)
            bf_w += 32.0 * debris_halo

        # 3D thickness darkening (thin translucent lamellipodia -> darker perinuclear mound)
        cyto_mask = cell_mask * (1.0 - nuc_soft)
        bf_w -= 22.0 * T

        # Subtle radial actin stress-fiber striations across thin spread lamellipodia
        fibers_w = np.zeros((ws, ws), dtype=np.float32)
        frng = np.random.default_rng(self._seed + 3141)
        for tip_x, tip_y in self._lobe_tips_w:
            ang_tip = math.atan2(tip_y - self._nuc_cy, tip_x - self._nuc_cx)
            for _ in range(6):
                a_j = ang_tip + float(frng.uniform(-0.28, 0.28))
                r0 = self._nuc_radius + float(frng.uniform(14.0, 38.0))
                r1 = math.hypot(tip_x - self._nuc_cx, tip_y - self._nuc_cy) * float(frng.uniform(0.75, 0.96))
                p0 = (int(round(self._nuc_cx + r0 * math.cos(a_j))),
                      int(round(self._nuc_cy + r0 * math.sin(a_j))))
                p1 = (int(round(self._nuc_cx + r1 * math.cos(a_j + float(frng.uniform(-0.07, 0.07))))),
                      int(round(self._nuc_cy + r1 * math.sin(a_j + float(frng.uniform(-0.07, 0.07))))))
                cv2.line(fibers_w, p0, p1, float(frng.uniform(0.35, 0.9)), 1, cv2.LINE_AA)
        fibers_w = _fast_blur(fibers_w, 1.1) * cyto_mask * np.clip(1.0 - peri_dome * 0.65, 0.15, 1.0)
        bf_w -= 5.0 * fibers_w

        # Softened natural phase-contrast halo: gentle organic glow around spread lamellipodia
        # (avoids overly crisp white cutout rim!)
        mask_soft = _fast_blur(cell_mask, 2.0)
        extra = 0.24 * mask_soft + 0.76 * T
        halo = _fast_blur(extra, 7.5) - extra
        bf_w += 42.0 * np.clip(halo, 0.0, None)
        bf_w -= 9.0 * np.clip(-halo, 0.0, None) * cell_mask

        # Delicate fine lamellipodial cortical ruffle (softly feathered into background)
        rim_band = np.exp(-((self._cell_dist_in - 2.0) / 2.6) ** 2).astype(np.float32) * mask_soft
        bf_w -= (2.4 + 2.2 * np.clip(tex_med, 0.0, 2.0)) * rim_band

        # Granular perinuclear cytoplasm (organelles, ER, vesicles) — smooth
        # translucent outer lamellipodia, rich granular perinuclear belt
        gran_weight = cyto_mask * (0.10 + 0.90 * (peri_dome ** 1.35))
        bf_w -= 12.0 * np.clip(tex_fine - 0.25, 0.0, None) * gran_weight
        bf_w += 2.4 * tex_med * cyto_mask * (0.25 + 0.75 * T)
        bf_w += 1.4 * tex_coarse * cyto_mask

        # Translucent oval/bean nucleus: slightly clearer/lighter than the
        # dense granular perinuclear belt, with delicate chromatin grain
        bf_w += 13.5 * nuc_soft
        bf_w += (3.6 * tex_fine + 2.2 * tex_med) * nuc_soft

        # Delicate nuclear envelope: soft thin dark boundary + faint outer phase fringe
        nuc_rim_out = np.clip(_fast_blur(nuc_soft, 2.0) - nuc_soft, 0.0, None)
        nuc_rim_in = np.clip(nuc_soft - _fast_blur(nuc_soft, 1.6), 0.0, None)
        bf_w -= 34.0 * nuc_rim_in
        bf_w += 15.0 * nuc_rim_out * (1.0 - nuc_soft)

        # Soft mottled dark-gray phase-dense nucleoli (realistic gray ~100-115, NOT black!)
        nuc_dark = _fast_blur(nucleoli_w, 2.0)
        bf_w -= (21.0 + 4.0 * tex_fine + 2.5 * tex_med) * nuc_dark
        nuc_halo = np.clip(_fast_blur(nuc_dark, 3.0) - nuc_dark, 0.0, None)
        bf_w += 12.0 * nuc_halo * nuc_soft

        # Subtle perinuclear vesicles & refractile droplets (optically softened
        # so they blend organically even at 40x/100x zoom!)
        ves_dark = np.zeros((ws * 2, ws * 2), dtype=np.float32)
        ves_bright = np.zeros((ws * 2, ws * 2), dtype=np.float32)
        ves_ring = np.zeros((ws * 2, ws * 2), dtype=np.float32)
        for vx, vy, vr, is_bright, strength in self._phase_vesicles:
            cx_2 = int(round(vx * 2.0))
            cy_2 = int(round(vy * 2.0))
            r_2 = max(1, int(round(vr * 2.0)))
            if is_bright:
                cv2.circle(ves_ring, (cx_2, cy_2), r_2 + 2, strength, -1, cv2.LINE_AA)
                cv2.circle(ves_bright, (cx_2, cy_2), max(1, int(round(r_2 * 0.72))),
                           strength, -1, cv2.LINE_AA)
            else:
                cv2.circle(ves_dark, (cx_2, cy_2), r_2, strength, -1, cv2.LINE_AA)
        ves_dark = _fast_blur(ves_dark, 1.1)
        ves_bright = _fast_blur(ves_bright, 0.9)
        ves_ring = np.clip(_fast_blur(ves_ring, 1.2) - ves_bright, 0.0, None)

        # Upsample base and blend optically soft vesicles & delicate nuclear envelope
        if s > 1:
            base = cv2.resize(bf_w, (iw, ih), interpolation=cv2.INTER_LINEAR)
            v_delta_2 = -21.0 * ves_dark - 18.0 * ves_ring + 44.0 * ves_bright
            base += cv2.resize(v_delta_2, (iw, ih), interpolation=cv2.INTER_LINEAR)
        else:
            v_delta = cv2.resize(
                -21.0 * ves_dark - 18.0 * ves_ring + 44.0 * ves_bright,
                (ws, ws), interpolation=cv2.INTER_AREA,
            )
            base = bf_w + v_delta

        # Delicate optically softened nuclear envelope at 2x world resolution
        env_2 = np.zeros((ws * 2, ws * 2), dtype=np.float32)
        nuc_poly_2 = np.rint(self._nuc_poly_w * 2.0).astype(np.int32)
        cv2.polylines(env_2, [nuc_poly_2], True, 1.0, 2, lineType=cv2.LINE_AA)
        env_2 = _fast_blur(env_2, 1.2)
        if s == 2:
            base -= 16.0 * env_2
        else:
            base -= 16.0 * cv2.resize(env_2, (iw, ih), interpolation=cv2.INTER_LINEAR)

        # Cache perinuclear phase visibility map for BF mitochondrial overlay
        self._bf_mito_weight_2 = cv2.resize(
            (0.32 + 0.68 * (peri_dome ** 0.9)) * cyto_mask,
            (ws * 2, ws * 2), interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)

        self._static_bf_base = base
        return base

    def _ensure_static_mito_fields(self) -> dict:
        """Lazily build and cache static MitoTracker background & OOF weight maps
        at world resolution (fast per-frame composition!)."""
        if self._static_mito_fields is not None:
            return self._static_mito_fields

        st = self._ensure_static_textures()

        cell_soft = _fast_blur(self._cell_mask_w, 1.1)
        nuc_soft = st["nuc_soft"]
        T = st["T"]
        peri_dome = st["peri_dome"]
        tex_fine = st["fine"]
        tex_med = st["med"]

        # Faint cytoplasmic autofluorescence + ultra-soft cortical whisper
        cyto_excl = cell_soft * (1.0 - 0.90 * nuc_soft)
        rim_whisper = _fast_blur(
            np.exp(-((self._cell_dist_in - 2.5) / 3.5) ** 2).astype(np.float32) * cell_soft,
            2.4,
        )
        bg_basal_w = cyto_excl * (2.8 + 2.4 * T + 0.7 * np.clip(tex_fine, 0.0, 2.5)) + 0.7 * rim_whisper
        bg_dye_w = cyto_excl * (2.6 + 9.0 * (peri_dome ** 1.4) + 1.4 * np.clip(tex_med, -0.5, 2.0))

        # 3D thickness weight for widefield out-of-focus haze:
        # thick perinuclear zone produces soft widefield bloom; flat thin
        # lamellipodia stay crisp with minimal OOF haze
        oof_w = np.clip(0.20 + 0.80 * (peri_dome ** 1.15) * cell_soft, 0.14, 1.0).astype(np.float32)

        self._static_mito_fields = {
            "bg_basal_w": bg_basal_w.astype(np.float32),
            "bg_dye_w": bg_dye_w.astype(np.float32),
            "oof_w": oof_w,
        }
        return self._static_mito_fields

    # ----------------------------------------------------------------
    # Rendering
    # ----------------------------------------------------------------

    def _render_bf_full(self) -> np.ndarray:
        """Render phase-contrast brightfield: cached static spread cell base
        plus dynamic phase-dense mitochondrial filaments."""
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        ws = self.width
        img = self._ensure_static_bf_base().copy()

        # Draw mitochondrial filaments at 2x world resolution (1024x1024),
        # softly blurred and weighted strongest in the thicker perinuclear belt
        m2_scale = 2.0
        mito_2 = np.zeros((ws * 2, ws * 2), dtype=np.float32)
        for t in self._tubules:
            if not t["alive"] or len(t["points"]) < 2:
                continue
            spts = _chaikin_smooth(t["points"]) * m2_scale
            pts_i = np.rint(spts).astype(np.int32)
            thick = max(1, int(round(t["width"] * 0.55 * m2_scale)))
            cv2.polylines(mito_2, [pts_i], False, 1.0, thick, lineType=cv2.LINE_AA)

        mito_2 = _fast_blur(mito_2, 1.1) * self._bf_mito_weight_2
        if s == 2:
            img -= 15.0 * mito_2
        else:
            img -= 15.0 * cv2.resize(mito_2, (iw, ih), interpolation=cv2.INTER_LINEAR)

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_nuc_full(self) -> np.ndarray:
        """Render DAPI channel: finely chromatin-textured 3D oval/bean nucleus
        with soft dim nucleolar voids, perinucleolar chromatin ring, and glow."""
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        st = self._ensure_static_textures()

        nuc_dome = st["nuc_dome"]
        nuc_soft = st["nuc_soft"]
        nucleoli_w = st["nucleoli_w"]
        tex_fine = st["fine"]
        tex_med = st["med"]
        tex_coarse = st["coarse"]

        # Fine heterochromatin condensations + discrete chromocenters + subtle lamina enrichment
        chromo = np.clip(tex_med - 0.55, 0.0, 2.2)
        chromo_foci = st.get("chromo_w", 0.0)
        lamina = np.exp(-((self._nuc_dist_in - 3.0) / 3.0) ** 2).astype(np.float32) * nuc_soft

        # Soft irregular dark nucleolar voids + delicate perinucleolar heterochromatin rim
        nuc_void = _fast_blur(nucleoli_w, 2.6)
        perinuc_ring = np.clip(_fast_blur(nuc_void, 4.4) - nuc_void, 0.0, None)

        # Rich mottled mammalian chromatin granularity
        chromatin = (
            0.84
            + 0.18 * tex_med
            + 0.12 * tex_fine
            + 0.07 * tex_coarse
            + 0.15 * chromo
            + 0.34 * chromo_foci
            + 0.10 * lamina
            + 0.28 * perinuc_ring
        )
        chromatin = np.clip(chromatin, 0.42, 1.44)
        sig_w = 158.0 * nuc_dome * chromatin * (1.0 - 0.56 * nuc_void)

        # Gentle widefield nuclear fluorescence halo + subtle non-zero sCMOS baseline
        sig_w = sig_w + 0.09 * _fast_blur(sig_w, 9.5) + 3.8

        if s > 1:
            img = cv2.resize(sig_w, (iw, ih), interpolation=cv2.INTER_LINEAR)
        else:
            img = sig_w

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_mito_full(self) -> np.ndarray:
        """Render MitoTracker channel: additive finely branching reticular
        network with smooth along-tubule modulation, thickness-weighted
        widefield OOF haze, and faint cytoplasmic autofluorescence."""
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        ws = self.width
        psi = float(self._membrane_potential)
        psi_scale = psi * psi
        swell = 1.0 + 0.45 * (1.0 - psi)

        fields = self._ensure_static_mito_fields()
        canvas = np.zeros((ih, iw), dtype=np.float32)

        # --- 1. Draw all alive tubules additively via tight per-tubule ROIs ---
        for t in self._tubules:
            if not t["alive"]:
                continue
            pts_w = t["points"]
            n_w = len(pts_w)
            if n_w == 0:
                continue

            brightness = t["brightness"] * psi_scale
            if brightness < 0.5:
                continue

            mx_w, my_w = pts_w[n_w // 2]
            d_nuc_w = math.hypot(mx_w - self._nuc_cx, my_w - self._nuc_cy)
            peri_frac = max(0.0, 1.0 - max(0.0, d_nuc_w - self._nuc_radius) / max(self._cell_radius, 1.0))
            peri_boost = 0.86 + 0.38 * peri_frac
            periph_thin = 0.82 + 0.24 * peri_frac
            raw_w = t["width"] * periph_thin * swell
            thick = max(1, int(round(self._sf(raw_w * 0.56))))

            total_len_w = 0.0
            for k in range(n_w - 1):
                total_len_w += math.hypot(pts_w[k + 1][0] - pts_w[k][0],
                                          pts_w[k + 1][1] - pts_w[k][1])

            if n_w <= 3 and total_len_w < 14.5:
                # Fragmented / peripheral punctum: heterogeneous soft ovoid
                px_i = int(round(sum(p[0] for p in pts_w) / n_w * s))
                py_i = int(round(sum(p[1] for p in pts_w) / n_w * s))
                prng = np.random.default_rng(t.get("seed_id", 1))
                size_j = float(prng.uniform(0.75, 1.35))
                axis_a = max(2, int(round(self._sf(raw_w * 1.12 * size_j))))
                axis_b = max(2, int(round(axis_a * float(prng.uniform(0.55, 0.95)))))
                if n_w >= 2:
                    ang_deg = math.degrees(math.atan2(pts_w[-1][1] - pts_w[0][1],
                                                      pts_w[-1][0] - pts_w[0][0]))
                else:
                    ang_deg = float(prng.uniform(0.0, 180.0))

                pad = axis_a + 3
                x0 = max(0, px_i - pad)
                y0 = max(0, py_i - pad)
                x1 = min(iw, px_i + pad + 1)
                y1 = min(ih, py_i + pad + 1)
                if x1 <= x0 or y1 <= y0:
                    continue
                roi = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
                p_val = float(min(220.0, brightness * peri_boost * float(prng.uniform(1.05, 1.35))))
                cv2.ellipse(roi, (px_i - x0, py_i - y0), (axis_a, axis_b),
                            ang_deg, 0, 360, p_val, -1, cv2.LINE_AA)
                canvas[y0:y1, x0:x1] += roi
                continue

            # Smooth sinuous curve via 1-pass Chaikin subdivision
            spts = _chaikin_smooth(pts_w) * s
            pts_i = np.rint(spts).astype(np.int32)
            n_seg = len(pts_i) - 1
            if n_seg <= 0:
                continue

            pad = thick + 3
            x0 = max(0, int(pts_i[:, 0].min()) - pad)
            y0 = max(0, int(pts_i[:, 1].min()) - pad)
            x1 = min(iw, int(pts_i[:, 0].max()) + pad + 1)
            y1 = min(ih, int(pts_i[:, 1].max()) + pad + 1)
            if x1 <= x0 or y1 <= y0:
                continue

            roi = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
            phase = t.get("mod_phase", 0.0)
            freq = t.get("mod_freq", 0.75)
            base_val = brightness * peri_boost * 0.90

            # Smooth temporally coherent cristae/Z-focus modulation along tubule
            lx = pts_i[:, 0] - x0
            ly = pts_i[:, 1] - y0
            for seg_i in range(n_seg):
                m1 = math.sin(phase + seg_i * freq)
                m2 = 0.50 * math.cos(phase * 1.7 + seg_i * freq * 0.41)
                mod = 0.94 + 0.24 * m1 + 0.14 * m2
                if seg_i == 0 or seg_i == n_seg - 1:
                    mod *= 0.78
                val = float(min(225.0, max(12.0, base_val * mod)))
                cv2.line(roi, (int(lx[seg_i]), int(ly[seg_i])),
                         (int(lx[seg_i + 1]), int(ly[seg_i + 1])),
                         val, thick, lineType=cv2.LINE_AA)

            canvas[y0:y1, x0:x1] += roi

        # --- 2. Reticular anastomosing bridges (additive thin connectors) ---
        self._render_network_junctions(canvas, psi_scale)

        # --- 3. Fast multi-scale optical PSF + thickness-weighted OOF haze ---
        # Compute mid + broad widefield haze + cyto background at world res (512x512)
        # for 16x fewer pixels, then add once to the sharp internal-res tubules!
        if s > 1:
            c_w = cv2.resize(canvas, (ws, ws), interpolation=cv2.INTER_AREA)
        else:
            c_w = canvas
        mid_w = _fast_blur(c_w, 3.0)
        broad_w = _fast_blur(c_w, 13.5)
        lowfreq_w = (
            3.2
            + fields["bg_basal_w"]
            + fields["bg_dye_w"] * psi_scale
            + (0.20 * mid_w + 0.34 * broad_w) * fields["oof_w"]
        )

        # Slight internal smoothing for crisp sub-pixel anti-aliasing at 40x/100x
        sharp = cv2.GaussianBlur(canvas, (7, 7), 0.36 * s)
        if s > 1:
            sharp += cv2.resize(lowfreq_w, (iw, ih), interpolation=cv2.INTER_LINEAR)
        else:
            sharp += lowfreq_w

        # Fast rational photographic highlight roll-off above 150 so peripheral
        # filaments stay luminous while bright perinuclear crossings glow warmly
        over = np.maximum(sharp - 150.0, 0.0)
        np.minimum(sharp, 150.0, out=sharp)
        sharp += (105.0 * over) / (115.0 + over)
        np.clip(sharp, 0, 255, out=sharp)
        return sharp.astype(np.uint8)

    def _render_network_junctions(self, canvas: np.ndarray, psi_scale: float):
        """Draw thin additive anastomosing connectors between nearby tubule
        endpoints and T-junctions to complete continuous reticular loops."""
        if psi_scale < 0.01:
            return
        iw, ih = self._iw, self._ih
        junction_radius = 9.0
        conn_thick = max(1, int(round(self._sf(0.85))))

        endpoints = []
        ep_coords = []
        for ti, t in enumerate(self._tubules):
            if not t["alive"] or len(t["points"]) < 2:
                continue
            pts = t["points"]
            endpoints.append((ti, t["brightness"]))
            ep_coords.append(pts[0])
            endpoints.append((ti, t["brightness"]))
            ep_coords.append(pts[-1])
        if len(endpoints) < 2:
            return

        ep_arr = np.asarray(ep_coords, dtype=np.float32)
        tree = cKDTree(ep_arr)
        pairs = tree.query_pairs(junction_radius, output_type="ndarray")

        def _add_line(xa, ya, xb, yb, val):
            p0x, p0y = self._s(xa), self._s(ya)
            p1x, p1y = self._s(xb), self._s(yb)
            pad = conn_thick + 2
            x0 = max(0, min(p0x, p1x) - pad)
            y0 = max(0, min(p0y, p1y) - pad)
            x1 = min(iw, max(p0x, p1x) + pad + 1)
            y1 = min(ih, max(p0y, p1y) + pad + 1)
            if x1 <= x0 or y1 <= y0:
                return
            roi = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
            cv2.line(roi, (p0x - x0, p0y - y0), (p1x - x0, p1y - y0),
                     float(val), conn_thick, lineType=cv2.LINE_AA)
            canvas[y0:y1, x0:x1] += roi

        for a, b in pairs:
            tia, ba = endpoints[int(a)]
            tib, bb = endpoints[int(b)]
            if tia == tib:
                continue
            xa, ya = ep_coords[int(a)]
            xb, yb = ep_coords[int(b)]
            _add_line(xa, ya, xb, yb, min(165.0, min(ba, bb) * psi_scale * 0.72))

        mid_info = []
        mid_coords = []
        for ti, t in enumerate(self._tubules):
            if not t["alive"] or len(t["points"]) < 4:
                continue
            for p in t["points"][1:-1]:
                mid_info.append((ti, t["brightness"]))
                mid_coords.append(p)
        if mid_coords:
            mid_tree = cKDTree(np.asarray(mid_coords, dtype=np.float32))
            dists, idxs = mid_tree.query(ep_arr, k=1)
            for k in range(len(endpoints)):
                d = float(dists[k])
                if not math.isfinite(d) or d > junction_radius:
                    continue
                eti, eb = endpoints[k]
                mti, mb = mid_info[int(idxs[k])]
                if eti == mti:
                    continue
                ex, ey = ep_coords[k]
                mx, my = mid_coords[int(idxs[k])]
                _add_line(ex, ey, mx, my, min(165.0, min(eb, mb) * psi_scale * 0.68))

    # ----------------------------------------------------------------
    # Modular rig optics hooks
    # ----------------------------------------------------------------

    def _ensure_static_tx_base(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Lazily build and cache static physical optical fields at 2x world resolution:
        adherent spread cell dome (opd ~ 0.35), prominent oval nucleus (opd ~ 0.65)
        with 1-3 irregular nucleoli, perinuclear vesicles/granules, and coverslip grain."""
        if self._static_tx_base is not None:
            return self._static_tx_base

        ws = self.width
        st = self._ensure_static_textures()
        T = st["T"]
        peri_dome = st["peri_dome"]
        nuc_dome = st["nuc_dome"]
        nuc_soft = st["nuc_soft"]
        nucleoli_w = st["nucleoli_w"]
        tex_fine = st["fine"]
        tex_med = st["med"]
        tex_coarse = st["coarse"]
        cell_mask = self._cell_mask_w
        cyto_mask = cell_mask * (1.0 - nuc_soft)
        mask_soft = _fast_blur(cell_mask, 1.6)

        # World-resolution static optical fields
        opd_w = (1.0 - cell_mask) * (0.008 * tex_med + 0.006 * tex_fine)
        abs_w = np.zeros((ws, ws), dtype=np.float32)
        scat_w = np.zeros((ws, ws), dtype=np.float32)

        # Coverslip debris
        if self._debris:
            debris_w = np.zeros((ws, ws), dtype=np.float32)
            for dx, dy, dr in self._debris:
                cv2.circle(
                    debris_w, (int(round(dx)), int(round(dy))),
                    max(1, int(round(dr))), 1.0, -1, cv2.LINE_AA,
                )
            debris_soft = _fast_blur(debris_w, 1.0)
            opd_w += 0.32 * debris_soft
            abs_w += 0.16 * debris_soft
            scat_w += 0.45 * debris_soft

        # Subtle radial actin stress-fiber striations across thin spread lamellipodia
        fibers_w = np.zeros((ws, ws), dtype=np.float32)
        frng = np.random.default_rng(self._seed + 3141)
        for tip_x, tip_y in self._lobe_tips_w:
            ang_tip = math.atan2(tip_y - self._nuc_cy, tip_x - self._nuc_cx)
            for _ in range(6):
                a_j = ang_tip + float(frng.uniform(-0.28, 0.28))
                r0 = self._nuc_radius + float(frng.uniform(14.0, 38.0))
                r1 = math.hypot(tip_x - self._nuc_cx, tip_y - self._nuc_cy) * float(frng.uniform(0.75, 0.96))
                p0 = (int(round(self._nuc_cx + r0 * math.cos(a_j))),
                      int(round(self._nuc_cy + r0 * math.sin(a_j))))
                p1 = (int(round(self._nuc_cx + r1 * math.cos(a_j + float(frng.uniform(-0.07, 0.07))))),
                      int(round(self._nuc_cy + r1 * math.sin(a_j + float(frng.uniform(-0.07, 0.07))))))
                cv2.line(fibers_w, p0, p1, float(frng.uniform(0.35, 0.9)), 1, cv2.LINE_AA)
        fibers_w = _fast_blur(fibers_w, 1.1) * cyto_mask * np.clip(1.0 - peri_dome * 0.65, 0.15, 1.0)

        # Delicate lamellipodial cortical ruffle
        rim_band = np.exp(-((self._cell_dist_in - 2.0) / 2.6) ** 2).astype(np.float32) * mask_soft

        # Adherent spread cell dome (opd ~ 0.10 periphery -> ~0.38 perinuclear dome)
        opd_w += 0.09 * mask_soft + 0.30 * T + 0.055 * fibers_w + 0.045 * rim_band
        abs_w += 0.035 * T + 0.025 * fibers_w + 0.025 * rim_band
        scat_w += 0.065 * fibers_w + 0.08 * rim_band

        # Granular perinuclear cytoplasm
        gran_weight = cyto_mask * (0.10 + 0.90 * (peri_dome ** 1.35))
        pos_gran = np.clip(tex_fine - 0.35, 0.0, None) * gran_weight
        opd_w += 0.12 * pos_gran + 0.026 * tex_med * cyto_mask * (0.25 + 0.75 * T) + 0.014 * tex_coarse * cyto_mask
        abs_w += 0.08 * pos_gran
        scat_w += 0.24 * pos_gran

        # Prominent oval/bean nucleus (opd ~ 0.65 total dome) + irregular nucleoli
        nuc_dark = _fast_blur(nucleoli_w, 1.8)
        opd_w += 0.28 * nuc_dome + (0.022 * tex_fine + 0.016 * tex_med) * nuc_soft + 0.30 * nuc_dark
        abs_w += 0.03 * nuc_dome + 0.22 * nuc_dark
        scat_w += 0.36 * nuc_dark

        # Upsample to 2x world resolution for crisp high-mag nuclear envelope & vesicles
        sz2 = (ws * 2, ws * 2)
        opd_2 = cv2.resize(opd_w.astype(np.float32), sz2, interpolation=cv2.INTER_LINEAR)
        abs_2 = cv2.resize(abs_w.astype(np.float32), sz2, interpolation=cv2.INTER_LINEAR)
        scat_2 = cv2.resize(scat_w.astype(np.float32), sz2, interpolation=cv2.INTER_LINEAR)

        # Crisp nuclear envelope ridge at 2x
        env_2 = np.zeros(sz2, dtype=np.float32)
        nuc_poly_2 = np.rint(self._nuc_poly_w * 2.0).astype(np.int32)
        cv2.polylines(env_2, [nuc_poly_2], True, 1.0, 2, lineType=cv2.LINE_AA)
        env_2 = _fast_blur(env_2, 1.1)
        opd_2 += 0.15 * env_2
        abs_2 += 0.11 * env_2
        scat_2 += 0.20 * env_2

        # Perinuclear vesicles & refractile droplets at 2x
        ves_dark = np.zeros(sz2, dtype=np.float32)
        ves_bright = np.zeros(sz2, dtype=np.float32)
        for vx, vy, vr, is_bright, strength in self._phase_vesicles:
            cx_2 = int(round(vx * 2.0))
            cy_2 = int(round(vy * 2.0))
            r_2 = max(1, int(round(vr * 2.0)))
            if is_bright:
                cv2.circle(ves_bright, (cx_2, cy_2), max(1, int(round(r_2 * 0.80))),
                           strength, -1, cv2.LINE_AA)
            else:
                cv2.circle(ves_dark, (cx_2, cy_2), r_2, strength, -1, cv2.LINE_AA)
        ves_dark = _fast_blur(ves_dark, 1.0)
        ves_bright = _fast_blur(ves_bright, 0.9)
        opd_2 += 0.18 * ves_dark + 0.28 * ves_bright
        abs_2 += 0.14 * ves_dark + 0.06 * ves_bright
        scat_2 += 0.34 * ves_dark + 0.52 * ves_bright

        np.clip(opd_2, 0.0, None, out=opd_2)
        np.clip(abs_2, 0.0, None, out=abs_2)
        np.clip(scat_2, 0.0, None, out=scat_2)

        mito_w_2 = cv2.resize(
            (0.35 + 0.65 * (peri_dome ** 0.85)) * cyto_mask,
            sz2, interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)

        self._static_tx_base = (opd_2, abs_2, scat_2, mito_w_2)
        return self._static_tx_base

    def _crop_tx_field(self, arr: np.ndarray, tx_scale: int) -> tuple[np.ndarray, float, float, float]:
        """Crop a 2x-world float32 physical field to viewport with _mirror_tile support."""
        ih, iw = arr.shape[:2]
        out_w, out_h = self.viewport_width, self.viewport_height
        obj = self.current_objectiv
        fov_world = float(self._FOV_MAP.get(obj, min(512, self.width)))
        fov_int = int(round(fov_world * tx_scale))

        cx_world = int(self.camera_offset[0] + self._drift_accumulator[0]) + out_w // 2
        cy_world = int(self.camera_offset[1] + self._drift_accumulator[1]) + out_h // 2
        cx_int = int(cx_world * tx_scale)
        cy_int = int(cy_world * tx_scale)
        half = fov_int // 2

        if getattr(self, "_mirror_tile", False):
            x0 = cx_int - half
            y0 = cy_int - half
            px = max(1, 2 * (iw - 1))
            py = max(1, 2 * (ih - 1))
            rx = (np.arange(x0, x0 + fov_int, dtype=np.int64)) % px
            ry = (np.arange(y0, y0 + fov_int, dtype=np.int64)) % py
            ix = np.where(rx < iw, rx, px - rx).astype(np.intp)
            iy = np.where(ry < ih, ry, py - ry).astype(np.intp)
            crop = arr[iy][:, ix].copy()
        else:
            x0 = max(0, min(cx_int - half, iw - fov_int))
            y0 = max(0, min(cy_int - half, ih - fov_int))
            crop = arr[y0:y0 + fov_int, x0:x0 + fov_int].copy()
            if crop.shape[0] < fov_int or crop.shape[1] < fov_int:
                padded = np.zeros((fov_int, fov_int), dtype=np.float32)
                padded[:crop.shape[0], :crop.shape[1]] = crop
                crop = padded

        if crop.shape[0] > out_h or crop.shape[1] > out_w:
            crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        elif crop.shape[0] < out_h or crop.shape[1] < out_w:
            crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        vp_scale = float(out_w) / float(max(fov_world, 1.0))
        x0_w = float(x0) / float(tx_scale)
        y0_w = float(y0) / float(tx_scale)
        return crop, vp_scale, x0_w, y0_w

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space physical OpticalPathField with live mitochondrial tubules."""
        opd_2, abs_2, scat_2, mito_w_2 = self._ensure_static_tx_base()
        opd, vp_scale, x0_w, y0_w = self._crop_tx_field(opd_2, 2)
        absorb, _, _, _ = self._crop_tx_field(abs_2, 2)
        scatter, _, _, _ = self._crop_tx_field(scat_2, 2)
        mito_w, _, _, _ = self._crop_tx_field(mito_w_2, 2)

        # Draw live mitochondrial tubule refractive ridges & scatter in viewport space
        out_h, out_w = opd.shape[:2]
        mito_vp = np.zeros((out_h, out_w), dtype=np.float32)
        swell = 1.0 + 0.35 * (1.0 - float(self._membrane_potential))
        for t in self._tubules:
            if not t["alive"] or len(t["points"]) < 2:
                continue
            spts = _chaikin_smooth(t["points"])
            spts[:, 0] = (spts[:, 0] - x0_w) * vp_scale
            spts[:, 1] = (spts[:, 1] - y0_w) * vp_scale
            if (spts[:, 0].max() < -4 or spts[:, 0].min() > out_w + 4
                    or spts[:, 1].max() < -4 or spts[:, 1].min() > out_h + 4):
                continue
            pts_i = np.rint(spts * 4.0).astype(np.int32)
            thick = max(1, int(round(t["width"] * 0.58 * swell * vp_scale)))
            cv2.polylines(mito_vp, [pts_i], False, 1.0, thick, lineType=cv2.LINE_AA, shift=2)

        mito_vp = _fast_blur(mito_vp, max(0.55, 0.70 * vp_scale)) * mito_w
        opd += np.float32(0.16) * mito_vp
        absorb += np.float32(0.085) * mito_vp
        scatter += np.float32(0.28) * mito_vp

        return OpticalPathField(opd=opd, absorb=absorb, scatter=scatter, scale=vp_scale)

    def _spectral_state_key(self) -> tuple:
        return super()._spectral_state_key() + (round(float(self._membrane_potential), 4),)

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without baked dark pedestal or noise."""
        if mode_id in (1, 2):
            saved_mode = self.mode
            try:
                self.mode = mode_id
                full = self._render_for_mode(mode_id)
                vp = self._crop_fov(full)
            finally:
                self.mode = saved_mode
            if vp.ndim == 3:
                vp = cv2.cvtColor(vp, cv2.COLOR_BGR2GRAY)
            floor = np.float32(3.8 if mode_id == 1 else 3.2)
            return np.maximum(vp.astype(np.float32) - floor, np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    # ----------------------------------------------------------------
    # SimulationBridge interface & fast render caching
    # ----------------------------------------------------------------

    def _get_pad_bg(self) -> int:
        """Background value for out-of-bounds padding in ``_crop_fov``."""
        return 148 if self.mode == 0 else 0

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Return full-resolution image for the active channel (with caching)."""
        if mode in self._extra_channels:
            return self._extra_channels[mode]["image"].copy()

        if self._dirty:
            # DAPI (mode 1) is static across dynamics steps; only invalidate BF & Mito
            self._render_cache.pop(0, None)
            self._render_cache.pop(2, None)
            self._dirty = False

        cached = self._render_cache.get(mode)
        if cached is not None:
            return cached

        if mode == 0:
            out = self._render_bf_full()
        elif mode == 1:
            out = self._render_nuc_full()
        elif mode == 2:
            out = self._render_mito_full()
        else:
            out = self._render_bf_full()

        self._render_cache[mode] = out
        return out

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Convert viewport to grayscale; handle both 2D and 3D inputs."""
        if viewport.ndim == 3:
            return cv2.cvtColor(viewport, cv2.COLOR_BGR2GRAY)
        return viewport

    # ----------------------------------------------------------------
    # Ground truth
    # ----------------------------------------------------------------

    def get_ground_truth(self) -> dict:
        """Return current mitochondrial network state."""
        alive = [t for t in self._tubules if t["alive"]]

        total_length = 0.0
        lengths = []
        for t in alive:
            tl = 0.0
            pts = t["points"]
            for i in range(len(pts) - 1):
                x1, y1 = pts[i]
                x2, y2 = pts[i + 1]
                tl += math.hypot(x2 - x1, y2 - y1)
            total_length += tl
            lengths.append(tl)

        short_count = sum(1 for t in alive if len(t["points"]) <= 3)
        frag_ratio = short_count / max(len(alive), 1)

        gt = {
            "n_tubules": len(alive),
            "total_network_length_px": round(total_length, 1),
            "mean_tubule_length_px": round(float(np.mean(lengths)) if lengths else 0, 1),
            "fragmentation_ratio": round(frag_ratio, 3),
            "n_fission_events": sum(1 for e in self._event_log if e[1] == "fission"),
            "n_fusion_events": sum(1 for e in self._event_log if e[1] == "fusion"),
            "event_log": self._event_log.copy(),
            "time": self._time,
            "membrane_potential": round(self._membrane_potential, 3),
        }
        if self._drug_active:
            gt["drug"] = {
                "name": self._drug_name,
                "membrane_potential": round(self._membrane_potential, 3),
                "fission_rate": round(self.fission_rate, 4),
                "fusion_rate": round(self.fusion_rate, 4),
                "washing_out": self._drug_washing_out,
            }
        return gt

    def add_channel(self, name, image, mode_id):
        self._extra_channels[mode_id] = {"name": name, "image": image}

    def reset(self, seed=None):
        super().reset(seed)
        if seed is not None:
            self._seed = seed
            self._noise_rng = np.random.default_rng(seed + 6666)
            self._build_cell_geometry(seed)
            self._static_bf_base = None
            self._static_tx_base = None
            self._static_mito_fields = None
            self._static_tex_w = None
            self._generate_network(self._init_n_tubules, self._init_fragmentation)
        self._step_count = 0
        self._cleanup_accum = 0.0
        self._event_log = []
        self._membrane_potential = 1.0
        self._drug_active = False
        self._drug_name = None
        self._drug_washing_out = False
        self.fission_rate = self._base_fission_rate
        self.fusion_rate = self._base_fusion_rate
        self._dirty = True
        self._render_cache.clear()
