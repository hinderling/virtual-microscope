"""
CalciumSim — Photorealistic epithelial monolayer GCaMP6f calcium-wave backend.

Simulates an excitable FitzHugh-Nagumo medium on a 128×128 PDE grid coupled to
an organic, disordered epithelial cobblestone monolayer (diffeomorphic warped
Voronoi tessellation with zero gaps) rendered with widefield phase-contrast,
GCaMP6f fluorescence, and E-cadherin junctional microscopy.

Channels:
  - mode 0: Phase-contrast brightfield (3D domes, cytoplasmic granules,
            translucent oval nuclei with 1–2 dark nucleoli, soft halos)
  - mode 1: GCaMP6f epifluorescence (heterogeneous basal expression, smooth
            propagating calcium waves with intracellular gradients, soft oval
            nuclear exclusion, narrow dark junctions, widefield bloom)
  - mode 2: E-cadherin immunofluorescence (PSF-softened organic junctions with
            tricellular enrichment and faint cytoplasmic autofluorescence)

Usage via SimulationBridge:
    sim = CalciumSim(grid_size=512, seed=42)
    bridge = SimulationBridge(sim)
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import Voronoi

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


# ── Fast pyramid blur & cached periodic Fourier noise tiles ───────────────

_NUC_VERTS = 24
_NUC_ANGLES = np.linspace(0.0, 2.0 * np.pi, _NUC_VERTS, endpoint=False)
_NUC_COS = np.cos(_NUC_ANGLES)
_NUC_SIN = np.sin(_NUC_ANGLES)

_TILE_WORLD_PX = 128
_TILE_CACHE: dict[int, dict[str, np.ndarray]] = {}


def _fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast pyramid Gaussian blur for 2D float32 arrays (~O(1) for large sigma)."""
    if sigma <= 0.25:
        return img
    if sigma < 2.2:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = max(2, 1 << int(np.log2(sigma / 1.4)))
    while k > 1 and (w % k or h % k):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _make_periodic_tile(n: int, sigma_px: float,
                        rng: np.random.Generator) -> np.ndarray:
    """Zero-mean unit-std periodic 2D Gaussian-filtered Fourier noise tile."""
    k = np.fft.fftfreq(n)
    g = np.exp(-2.0 * (np.pi * sigma_px) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2))
    raw = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * g))
    std = float(raw.std())
    if std > 1e-6:
        raw = (raw - float(raw.mean())) / std
    return raw.astype(np.float32)


def _get_texture_tiles(internal_scale: int) -> dict[str, np.ndarray]:
    """Return cached 2×2-tiled periodic Fourier noise fields for this scale."""
    s = max(1, int(internal_scale))
    cached = _TILE_CACHE.get(s)
    if cached is not None:
        return cached

    base_res = 2
    bn = _TILE_WORLD_PX * base_res  # 256
    rng = np.random.default_rng(717103)

    t_fine = _make_periodic_tile(bn, 0.85 * base_res, rng)
    t_med = _make_periodic_tile(bn, 2.8 * base_res, rng)
    t_er_c = _make_periodic_tile(bn, 1.7 * base_res, rng)
    t_er_f = _make_periodic_tile(bn, 0.65 * base_res, rng)
    t_er = 0.58 * t_er_c + 0.42 * t_er_f
    t_er = ((t_er - t_er.mean()) / max(float(t_er.std()), 1e-6)).astype(np.float32)
    t_mem = _make_periodic_tile(bn, 2.2 * base_res, rng)

    n = _TILE_WORLD_PX * s
    interp = cv2.INTER_AREA if s < base_res else cv2.INTER_LINEAR

    def _prep(tile: np.ndarray) -> np.ndarray:
        if tile.shape[0] != n:
            tile = cv2.resize(tile, (n, n), interpolation=interp)
        return np.tile(tile, (2, 2))

    cached = {
        "n": n,
        "cyto_fine": _prep(t_fine),
        "cyto_med": _prep(t_med),
        "er_mottle": _prep(t_er),
        "membrane": _prep(t_mem),
    }
    _TILE_CACHE[s] = cached
    return cached


def _tile_full(tile2x: np.ndarray, n: int, h: int, w: int,
               ox: int = 0, oy: int = 0) -> np.ndarray:
    """Tile a periodic noise tile cleanly across an (h, w) canvas."""
    base = tile2x[:n, :n]
    ox %= n
    oy %= n
    if ox or oy:
        base = np.roll(np.roll(base, oy, axis=0), ox, axis=1)
    ry = (h + n - 1) // n
    rx = (w + n - 1) // n
    return np.tile(base, (ry, rx))[:h, :w]


def _paint_quantized(canvas: np.ndarray, polys: list, values: np.ndarray,
                     bins: int = 24) -> None:
    """Fill polygons with per-polygon values in [0, 1] using batched cv2 calls."""
    if not polys:
        return
    q = np.clip(np.rint(np.asarray(values, dtype=np.float32) * bins), 0, bins).astype(np.int32)
    for k in np.unique(q):
        if k <= 0:
            continue
        group = [polys[idx] for idx in np.flatnonzero(q == k)]
        cv2.fillPoly(canvas, group, int(round(k * 255.0 / bins)), lineType=cv2.LINE_AA)


class CalciumSim(SimBase):
    """FitzHugh-Nagumo excitable medium on an organic epithelial monolayer.

    Simulated on a 128×128 internal PDE grid, rendered on an organic curved
    Voronoi cobblestone monolayer at 512×512 world resolution (×internal_scale
    for high-magnification detail).

    Channels:
      - mode 0: Brightfield — phase-contrast epithelial monolayer
      - mode 1: GCaMP6f — cytoplasmic calcium fluorescence wave
      - mode 2: E-cadherin — cell-cell adherens junctions
    """

    continuous = True
    wellplate_tiling: str | None = "mirror"
    wellplate_step_dt: float = 0.2

    # Internal simulation grid (coarse for speed)
    SIM_SIZE = 128

    def __init__(
        self,
        grid_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        seed: int = 42,
        fixed_dt: float = 0.0,
        n_sources: int = 0,
        n_cells: int = 200,
        noise_amplitude: float = 0.005,
        internal_scale: int = 4,
        Du: float = 5.0,
    ):
        super().__init__(
            width=grid_size, height=grid_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=True, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,      # GCaMP
                ("mScarlet3(569/592)", "GREEN"): 2,   # E-cadherin
            },
        )

        self._scale = grid_size / self.SIM_SIZE  # 4x for 512
        self.n_cells = int(n_cells)
        self._seed = int(seed)
        self._noise_rng = np.random.default_rng(self._seed + 7777)
        self._direct_viewport_flag = False

        # FitzHugh-Nagumo parameters (on coarse grid)
        self.Du = float(Du)     # diffusion → wave speed
        self.epsilon = 0.03     # recovery rate
        self.a = 0.5            # excitability threshold
        self.b = 0.8            # recovery coupling
        self.pde_dt = 0.005     # PDE timestep
        self.steps_per_snap = 1000  # PDE steps per dt=1.0 evolution

        self.noise_amplitude = float(noise_amplitude)

        # Inexcitable mask: set via set_inexcitable_mask(mask) after init
        self._inexcitable_mask = None

        # Preallocated PDE scratch buffers (zero inner-loop allocations)
        N = self.SIM_SIZE
        self._pad = np.empty((N + 2, N + 2), dtype=np.float64)
        self._lu_buf = np.empty((N, N), dtype=np.float64)
        self._tmp_buf = np.empty((N, N), dtype=np.float64)

        # Initialize fields (coarse grid)
        self.u = np.full((N, N), -1.0, dtype=np.float64)
        self.w = np.full((N, N), -0.6, dtype=np.float64)

        # Seed initial wave sources (on coarse grid)
        # n_sources < 0: use random count (2-4); n_sources == 0: no initial sources
        if n_sources < 0:
            n_sources = int(self.rng.integers(2, 5))
        for _ in range(n_sources):
            cx = int(self.rng.integers(20, N - 20))
            cy = int(self.rng.integers(20, N - 20))
            r = int(self.rng.integers(3, 7))
            Y, X = np.ogrid[:N, :N]
            mask = (X - cx) ** 2 + (Y - cy) ** 2 < r ** 2
            self.u[mask] = 1.5

        # Evolve briefly to get initial waves propagating
        self._evolve(500)

        # ── Organic epithelial cobblestone monolayer ──
        self._generate_cells(self.n_cells, grid_size)
        self._build_voronoi()

        # Cell PDE sampling coordinates (continuous for bilinear lookup + int fallback)
        self._cell_pde_xf = np.clip(self.centers[:, 0] / self._scale, 0.0, N - 1.001)
        self._cell_pde_yf = np.clip(self.centers[:, 1] / self._scale, 0.0, N - 1.001)
        self._cell_pde_x = np.clip(np.rint(self._cell_pde_xf).astype(int), 0, N - 1)
        self._cell_pde_y = np.clip(np.rint(self._cell_pde_yf).astype(int), 0, N - 1)

        # Per-cell lognormal basal GCaMP6f expression heterogeneity (~3-4x range)
        dye_raw = self.rng.lognormal(mean=-0.18, sigma=0.38, size=self.n_cells)
        self._dye_loading = np.clip(dye_raw, 0.28, 1.15).astype(np.float32)
        self._cell_response_amp = (0.78 + 0.28 * self.rng.random(self.n_cells)).astype(np.float32)
        self._response_threshold = self.rng.uniform(0.0, 0.14, self.n_cells).astype(np.float32)
        self._gcamp_state = np.zeros(self.n_cells, dtype=np.float32)
        self._cell_intensities = np.zeros(self.n_cells, dtype=np.float32)

        # Temporally persistent microdomain Ca²⁺ puffs: [x_w, y_w, r_w, amp, age, dur]
        self._puffs: list[list[float]] = []

        # Bake static high-res channel maps (phase-contrast, GCaMP structure, E-cadherin)
        self._ecad_full: np.ndarray | None = None
        self._ecad_1x: np.ndarray | None = None
        self._bake_static_maps()

        # Sync initial GCaMP state to initial PDE waves (smooth frame 0, no jump)
        self._sync_gcamp_to_pde()

        # Optogenetic stimulation (SLM)
        self._stim_mask = None        # float32 array in [0, 1] on SIM_SIZE grid
        self._stim_strength = 50.0    # supra-threshold stimulus
        self._inhibit_strength = 2.5  # sub-threshold clamp for wave blocking
        self._slm_mode = 0            # 0 = excite, 1 = inhibit

        # Pacemaker cells: spontaneous wave emission at intervals
        self._pacemaker_positions = []   # list of (cx, cy, radius) on coarse grid
        self._pacemaker_period = 150.0   # dt-units between firings (default)
        self._pacemaker_strength = 1.5   # stimulus intensity (supra-threshold)
        self._pacemaker_accum = 0.0      # accumulated dt for time-based firing
        self._pacemaker_next = None      # jittered next-fire threshold
        self._pacemaker_configs = []

        # Optical pipelines per channel
        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }

        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.45, noise={"photon_scale": 10.0, "read_std": 1.6},
                vignette=0.10, illumination_unevenness=0.04,
                rng_seed=self._seed + 300),
            1: OpticalPipeline(
                psf_sigma=0.70, noise={"photon_scale": 6.5, "read_std": 1.8},
                vignette=0.09, chromatic=chromatic_fl,
                rng_seed=self._seed + 301),
            2: OpticalPipeline(
                psf_sigma=0.55, noise={"photon_scale": 7.0, "read_std": 1.8},
                vignette=0.08, chromatic=chromatic_fl,
                rng_seed=self._seed + 302),
        }

        # Modality-switching profiles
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
            "lattice_lightsheet": {
                "psf_sigma_mult": 0.6,
                "exposure_ceiling_ms": 100.0,
                "bleach_rate_mult": 0.5,
            },
        })

        # Default pacemakers: ensure tissue always has activity
        self.add_pacemakers(n=3, period=150)

        # Modular rig optics declarations (TransmittedOpticsEngine + FPbase spectral mixing)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 148.0
        self._sample_fluorophores = [
            SampleFluorophore("gcamp", 1, "GCaMP6f"),
            SampleFluorophore("ecad", 2, "mScarlet3"),
        ]

    # ── Exposure & fast optical pipeline ──

    def _apply_exposure(self, viewport: np.ndarray, exposure: float,
                        intensity: float) -> np.ndarray:
        """Linear (exposure / 50) * intensity scaling; intensity=0 is pure dark."""
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        if scale == 0.0:
            return np.zeros_like(viewport)
        if abs(scale - 1.0) < 1e-6:
            return viewport
        return (viewport.astype(np.float32) * scale).clip(0.0, 255.0).astype(np.uint8)

    def _apply_pipeline(self, viewport: np.ndarray,
                        exposure: float) -> np.ndarray:
        """Run full SimBase optical pipeline with fast float32 sCMOS shot+read noise."""
        pipe = self._pipeline.get(self.mode)
        if pipe is None:
            return viewport
        saved_noise = pipe.noise_cfg
        use_fast_noise = (
            bool(saved_noise)
            and saved_noise.get("photon_scale", 0) > 0
            and saved_noise.get("dark_current", 0) <= 0
            and saved_noise.get("banding_std", 0) <= 0
            and not pipe.camera_cfg
            and pipe.debris_cfg is None
        )
        if not use_fast_noise:
            return super()._apply_pipeline(viewport, exposure)

        try:
            pipe.noise_cfg = {}
            out = super()._apply_pipeline(viewport, exposure)
        finally:
            pipe.noise_cfg = saved_noise

        # If modality channel-lockout zeroed the frame, preserve zero frame
        if not np.any(out):
            return out

        f = out.astype(np.float32)
        ps = float(saved_noise.get("photon_scale", 6.0))
        rs = float(saved_noise.get("read_std", 1.8))
        pedestal = 2.0 if self.mode in (1, 2) else 0.0
        var = np.maximum(f, 0.0) / ps + rs * rs
        noise = pipe.rng.standard_normal(f.shape, dtype=np.float32)
        return np.clip(f + pedestal + noise * np.sqrt(var), 0.0, 255.0).astype(np.uint8)

    # ── Fast FitzHugh-Nagumo PDE evolution ──

    def _laplacian(self, Z: np.ndarray) -> np.ndarray:
        """Discrete Laplacian with no-flux boundary conditions (in-place buffer)."""
        pad = self._pad
        lu = self._lu_buf
        pad[1:-1, 1:-1] = Z
        pad[0, 1:-1] = Z[0]
        pad[-1, 1:-1] = Z[-1]
        pad[:, 0] = pad[:, 1]
        pad[:, -1] = pad[:, -2]
        np.add(pad[:-2, 1:-1], pad[2:, 1:-1], out=lu)
        lu += pad[1:-1, :-2]
        lu += pad[1:-1, 2:]
        lu -= 4.0 * Z
        return lu

    def _evolve(self, n_steps: int):
        """Evolve the FitzHugh-Nagumo system on the coarse grid with noise."""
        u, w = self.u, self.w
        tmp = self._tmp_buf
        Du, eps, a, b = self.Du, self.epsilon, self.a, self.b
        dt = self.pde_dt
        dt_eps = dt * eps
        noise_amp = self.noise_amplitude
        inex = self._inexcitable_mask

        # Batch Wiener noise every 10 substeps with exact sqrt(k*dt) variance
        noise_stride = 10 if n_steps >= 10 else max(1, n_steps)
        noise_scale = noise_amp * np.sqrt(dt * noise_stride)
        noise_rng = self._noise_rng

        for step_i in range(n_steps):
            lu = self._laplacian(u)
            # tmp = Du * lu + u - u^3 / 3 - w
            np.multiply(u, u, out=tmp)
            tmp *= (-1.0 / 3.0)
            tmp += 1.0
            tmp *= u
            tmp += Du * lu
            tmp -= w
            u += dt * tmp

            # w += dt * eps * (u + a - b * w)
            np.multiply(w, -b, out=tmp)
            tmp += u
            tmp += a
            w += dt_eps * tmp

            if noise_amp > 0 and ((step_i + 1) % noise_stride == 0):
                u += noise_scale * noise_rng.standard_normal(u.shape, dtype=np.float32)

            if inex is not None:
                u[inex] = -1.0
                w[inex] = -0.6

            np.clip(u, -2.5, 2.5, out=u)
            np.clip(w, -2.0, 2.0, out=w)

        self.u, self.w = u, w

    def _evolve_with_stim(self, n_steps: int):
        """Evolve with SLM stimulation: inject or suppress current where mask is active."""
        u, w = self.u, self.w
        tmp = self._tmp_buf
        Du, eps, a, b = self.Du, self.epsilon, self.a, self.b
        dt = self.pde_dt
        dt_eps = dt * eps
        mask_arr = self._stim_mask
        inex = self._inexcitable_mask

        if self._slm_mode == 0:
            stim = mask_arr.astype(np.float64) * self._stim_strength
            for _ in range(n_steps):
                lu = self._laplacian(u)
                np.multiply(u, u, out=tmp)
                tmp *= (-1.0 / 3.0)
                tmp += 1.0
                tmp *= u
                tmp += Du * lu
                tmp -= w
                tmp += stim
                u += dt * tmp

                np.multiply(w, -b, out=tmp)
                tmp += u
                tmp += a
                w += dt_eps * tmp

                if inex is not None:
                    u[inex] = -1.0
                    w[inex] = -0.6

                np.clip(u, -2.5, 2.5, out=u)
                np.clip(w, -2.0, 2.0, out=w)
        else:
            mask_bool = mask_arr > 0.0
            for _ in range(n_steps):
                lu = self._laplacian(u)
                np.multiply(u, u, out=tmp)
                tmp *= (-1.0 / 3.0)
                tmp += 1.0
                tmp *= u
                tmp += Du * lu
                tmp -= w
                u += dt * tmp

                np.multiply(w, -b, out=tmp)
                tmp += u
                tmp += a
                w += dt_eps * tmp

                u[mask_bool] = -1.0
                w[mask_bool] = -0.6
                if inex is not None:
                    u[inex] = -1.0
                    w[inex] = -0.6
                np.clip(u, -2.5, 2.5, out=u)
                np.clip(w, -2.0, 2.0, out=w)

        self.u, self.w = u, w

    def set_inexcitable_mask(self, mask: np.ndarray):
        """Set regions that cannot propagate calcium waves (physical barriers)."""
        self._inexcitable_mask = mask.astype(bool)
        self.u[self._inexcitable_mask] = -1.0
        self.w[self._inexcitable_mask] = -0.6

    def add_pacemakers(self, n: int = 3, period: float = 150.0,
                       strength: float = 1.5):
        """Add spontaneous pacemaker cells for homeostatic wave emission."""
        self._pacemaker_period = float(period)
        self._pacemaker_strength = float(strength)
        self._pacemaker_positions = []
        self._pacemaker_configs = []
        self._pacemaker_next = None
        N = self.SIM_SIZE
        for _ in range(n):
            cx = int(self.rng.integers(15, N - 15))
            cy = int(self.rng.integers(15, N - 15))
            r = int(self.rng.integers(3, 6))
            self._pacemaker_positions.append((cx, cy, r))

    def add_pacemaker(self, cx: int, cy: int, radius: int = 5,
                      period: float = 10.0, strength: float = 2.0):
        """Add a single pacemaker with its own period and strength."""
        self._pacemaker_positions.append((cx, cy, radius))
        self._pacemaker_configs.append({
            "period": float(period),
            "strength": float(strength),
            "accum": 0.0,
        })

    # ── Organic cobblestone monolayer geometry ──

    def _generate_cells(self, n_cells: int, grid_size: int):
        """Generate disordered organic epithelial cell centers (zero grid artifacts)."""
        area_per_cell = (grid_size * grid_size) / max(1, n_cells)
        spacing = float(np.sqrt(area_per_cell / 0.8660254))
        self.cell_radius = float(np.sqrt(area_per_cell / np.pi))

        # Randomly rotated hexagonal seed lattice eliminates horizontal/vertical rows
        theta = float(self.rng.uniform(0.0, np.pi / 3.0))
        ct, st = np.cos(theta), np.sin(theta)
        half_diag = grid_size * 0.85
        cx0 = grid_size * 0.5 + float(self.rng.uniform(-0.5, 0.5) * spacing)
        cy0 = grid_size * 0.5 + float(self.rng.uniform(-0.5, 0.5) * spacing)

        nx = int(np.ceil(2.0 * half_diag / spacing)) + 2
        ny = int(np.ceil(2.0 * half_diag / (spacing * 0.8660254))) + 2
        pts = []
        for row in range(-ny // 2, ny // 2 + 1):
            y_hex = row * spacing * 0.8660254
            x_off = 0.5 * spacing if (row & 1) else 0.0
            for col in range(-nx // 2, nx // 2 + 1):
                x_hex = col * spacing + x_off
                rx = cx0 + x_hex * ct - y_hex * st
                ry = cy0 + x_hex * st + y_hex * ct
                if -0.25 * spacing <= rx <= grid_size + 0.25 * spacing and \
                   -0.25 * spacing <= ry <= grid_size + 0.25 * spacing:
                    pts.append([rx, ry])

        centers = np.asarray(pts, dtype=np.float64)
        # Strong organic disorder (~0.28 * spacing Gaussian)
        centers += self.rng.normal(0.0, spacing * 0.28, centers.shape)

        margin = max(4.0, spacing * 0.14)
        in_box = (
            (centers[:, 0] >= margin) & (centers[:, 0] <= grid_size - margin) &
            (centers[:, 1] >= margin) & (centers[:, 1] <= grid_size - margin)
        )
        centers = centers[in_box]

        if len(centers) > n_cells:
            idx = self.rng.choice(len(centers), n_cells, replace=False)
            centers = centers[idx]
        elif len(centers) < n_cells:
            extra = n_cells - len(centers)
            new_pts = self.rng.uniform(
                [margin, margin], [grid_size - margin, grid_size - margin], (extra, 2),
            )
            centers = np.vstack([centers, new_pts])

        # Gentle pairwise repulsion (3 steps) removes degenerate tiny slivers
        # while retaining rich biological size & shape heterogeneity
        min_d = 0.54 * spacing
        for _ in range(3):
            diff = centers[:, None, :] - centers[None, :, :]
            dist2 = (diff ** 2).sum(axis=2)
            np.fill_diagonal(dist2, 1e12)
            close = dist2 < (min_d * min_d)
            if not np.any(close):
                break
            dist = np.sqrt(np.where(close, dist2, 1.0))
            push = np.where(close, (min_d - dist) / np.maximum(dist, 1e-4) * 0.35, 0.0)
            disp = (diff * push[:, :, None]).sum(axis=1)
            centers = np.clip(centers + disp, margin, grid_size - margin)

        # Single gentle partial Lloyd relaxation (weight=0.28) for natural Lewis-law packing
        vor0 = self._mirrored_voronoi(centers, grid_size)
        for i in range(len(centers)):
            reg = vor0.regions[vor0.point_region[i]]
            if -1 not in reg and len(reg) >= 3:
                verts = np.clip(vor0.vertices[reg], 0.0, grid_size - 1.0)
                centroid = verts.mean(axis=0)
                centers[i] = centers[i] * 0.72 + centroid * 0.28

        self.centers = np.clip(centers, margin, grid_size - margin)
        self.n_cells = len(self.centers)

    @staticmethod
    def _mirrored_voronoi(pts: np.ndarray, grid_size: float) -> Voronoi:
        """Compute Voronoi with mirrored boundaries for clean bounded cells."""
        mirror = [
            np.column_stack([-pts[:, 0], pts[:, 1]]),
            np.column_stack([2.0 * grid_size - pts[:, 0], pts[:, 1]]),
            np.column_stack([pts[:, 0], -pts[:, 1]]),
            np.column_stack([pts[:, 0], 2.0 * grid_size - pts[:, 1]]),
        ]
        return Voronoi(np.vstack([pts] + mirror))

    def _init_warp_field(self):
        """Build a fold-free 2D diffeomorphic warp field for organic curved borders."""
        area_per_cell = (self.width * self.height) / max(1, self.n_cells)
        spacing = float(np.sqrt(area_per_cell / 0.8660254))
        self._warp_margin = max(6.0, min(18.0, spacing * 0.32))

        wrng = np.random.default_rng(self._seed + 31337)
        scale_specs = [
            (0.90 * spacing, min(2.8, 0.040 * spacing)),
            (0.48 * spacing, min(1.4, 0.018 * spacing)),
            (0.26 * spacing, min(0.65, 0.007 * spacing)),
        ]
        kx_l, ky_l, px_l, py_l, ax_l, ay_l = [], [], [], [], [], []
        for wl, amp in scale_specs:
            k_mag = 2.0 * np.pi / max(6.0, wl)
            base_ang = float(wrng.uniform(0.0, np.pi))
            for d_ang in (0.0, 0.5 * np.pi + float(wrng.uniform(-0.25, 0.25))):
                ang = base_ang + d_ang
                kx_l.append(k_mag * np.cos(ang))
                ky_l.append(k_mag * np.sin(ang))
                px_l.append(float(wrng.uniform(0.0, 2.0 * np.pi)))
                py_l.append(float(wrng.uniform(0.0, 2.0 * np.pi)))
                ax_l.append(amp)
                ay_l.append(amp)
        self._warp_kx = np.asarray(kx_l, dtype=np.float64)
        self._warp_ky = np.asarray(ky_l, dtype=np.float64)
        self._warp_px = np.asarray(px_l, dtype=np.float64)
        self._warp_py = np.asarray(py_l, dtype=np.float64)
        self._warp_ax = np.asarray(ax_l, dtype=np.float64)
        self._warp_ay = np.asarray(ay_l, dtype=np.float64)

    def _warp_points(self, pts: np.ndarray) -> np.ndarray:
        """Apply smooth organic diffeomorphic displacement to an (M, 2) array."""
        pts = np.asarray(pts, dtype=np.float64)
        if len(pts) == 0:
            return pts
        x = pts[:, 0]
        y = pts[:, 1]
        m = self._warp_margin
        tx = np.minimum(np.clip(x / m, 0.0, 1.0), np.clip((self.width - 1.0 - x) / m, 0.0, 1.0))
        ty = np.minimum(np.clip(y / m, 0.0, 1.0), np.clip((self.height - 1.0 - y) / m, 0.0, 1.0))
        taper = tx * ty

        phase = x[:, None] * self._warp_kx[None, :] + y[:, None] * self._warp_ky[None, :]
        dx = np.sin(phase + self._warp_px[None, :]) @ self._warp_ax
        dy = np.sin(phase + self._warp_py[None, :]) @ self._warp_ay

        out = np.empty_like(pts)
        out[:, 0] = np.clip(x + dx * taper, 0.0, self.width - 1.0)
        out[:, 1] = np.clip(y + dy * taper, 0.0, self.height - 1.0)
        return out

    def _subdivide_and_warp_segment(self, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
        """Subdivide edge (v1, v2) symmetrically and apply shared organic warp."""
        edge = v2 - v1
        edge_len = float(np.hypot(edge[0], edge[1]))
        n_sub = max(3, min(10, int(np.ceil(edge_len / 4.5))))
        t = np.linspace(0.0, 1.0, n_sub + 1)[:, None]
        return self._warp_points(v1[None, :] + t * edge[None, :])

    def _build_voronoi(self):
        """Build exact Voronoi tessellation, diffeomorphic warped polygons,
        rasterized cell labels, and realistic oval nucleus geometry."""
        s = self.internal_scale
        h_i, w_i = self._ih, self._iw
        n = self.n_cells

        self._init_warp_field()
        self.vor = self._mirrored_voronoi(self.centers, float(self.width))

        self.cell_polygons: list[np.ndarray] = []
        self.render_polygons: list[np.ndarray] = []
        self.cell_areas = np.zeros(n, dtype=np.float32)
        self.cell_centroids = np.zeros((n, 2), dtype=np.float32)
        self._cell_major_angle = np.zeros(n, dtype=np.float32)
        self._cell_min_wall_dist = np.zeros(n, dtype=np.float32)

        for i in range(n):
            reg = self.vor.regions[self.vor.point_region[i]]
            if -1 not in reg and len(reg) >= 3:
                verts = self.vor.vertices[reg].copy()
                verts[:, 0] = np.clip(verts[:, 0], 0.0, self.width - 1.0)
                verts[:, 1] = np.clip(verts[:, 1], 0.0, self.height - 1.0)
                # Ensure CCW order for consistent rendering
                c_tmp = verts.mean(axis=0)
                ang = np.arctan2(verts[:, 1] - c_tmp[1], verts[:, 0] - c_tmp[0])
                verts = verts[np.argsort(ang)]
            else:
                cx, cy = self.centers[i]
                r = max(6.0, self.cell_radius * 0.8)
                a6 = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
                verts = np.column_stack([cx + r * np.cos(a6), cy + r * np.sin(a6)])

            self.cell_polygons.append(verts)

            # Subdivide edges symmetrically and apply diffeomorphic warp (zero gaps!)
            segs = []
            nv = len(verts)
            for j in range(nv):
                v1 = verts[j]
                v2 = verts[(j + 1) % nv]
                edge = v2 - v1
                edge_len = float(np.hypot(edge[0], edge[1]))
                n_sub = max(2, min(10, int(np.ceil(edge_len / 4.5))))
                t = np.linspace(0.0, 1.0, n_sub, endpoint=False)[:, None]
                segs.append(v1[None, :] + t * edge[None, :])
            warped = self._warp_points(np.vstack(segs))
            self.render_polygons.append(warped)

            # Area, centroid, principal axis, and inscribed radius of warped polygon
            wx, wy = warped[:, 0], warped[:, 1]
            area = 0.5 * abs(
                float(np.sum(wx[:-1] * wy[1:] - wx[1:] * wy[:-1]) + wx[-1] * wy[0] - wx[0] * wy[-1])
            )
            self.cell_areas[i] = max(area, 16.0)
            cx_w = float(wx.mean())
            cy_w = float(wy.mean())
            self.cell_centroids[i] = (cx_w, cy_w)

            # Principal orientation from vertex covariance (nuclei align softly with cell shape)
            dx = wx - cx_w
            dy = wy - cy_w
            cxx = float(np.mean(dx * dx))
            cyy = float(np.mean(dy * dy))
            cxy = float(np.mean(dx * dy))
            self._cell_major_angle[i] = 0.5 * np.arctan2(2.0 * cxy, cxx - cyy)
            self._cell_min_wall_dist[i] = float(np.sqrt(np.min(dx * dx + dy * dy)))

        # Update centers to actual warped cell centroids
        self.centers = self.cell_centroids.astype(np.float64)
        self.cell_radius = float(np.sqrt(float(self.cell_areas.mean()) / np.pi))

        # Rasterize exact gap-free cell label map at internal resolution
        self._render_polys_i = [
            np.rint(p * s).astype(np.int32) for p in self.render_polygons
        ]
        labels = np.full((h_i, w_i), -1, dtype=np.int32)
        for i, pts_i in enumerate(self._render_polys_i):
            cv2.fillPoly(labels, [pts_i], int(i), lineType=cv2.LINE_8)

        # Fill any 1-px rasterization border gaps from adjacent cells (guaranteed zero -1s)
        for _ in range(4):
            missing = labels < 0
            if not np.any(missing):
                break
            for shift_axis, shift_dir in ((1, 1), (1, -1), (0, 1), (0, -1)):
                nbr = np.roll(labels, shift_dir, axis=shift_axis)
                fill = missing & (nbr >= 0)
                if np.any(fill):
                    labels[fill] = nbr[fill]
                    missing = labels < 0
        if np.any(labels < 0):
            labels[labels < 0] = 0
        self._cell_labels = labels

        # World-resolution (1x) label map for ultra-fast 10x rendering
        if s > 1:
            self._cell_labels_1x = labels[s // 2::s, s // 2::s].copy()
        else:
            self._cell_labels_1x = labels

        # Boundary mask (compat attribute)
        shifted_r = np.roll(labels, 1, axis=1)
        shifted_d = np.roll(labels, 1, axis=0)
        self._boundary_mask = (labels != shifted_r) | (labels != shifted_d)

        # Per-cell morphology (organic oval nuclei aligned loosely to cell axes + 1-2 nucleoli)
        morph_rng = np.random.default_rng(self._seed + 8181)
        r_eq = np.sqrt(self.cell_areas / np.pi)
        # Nucleus spans ~37-44% of cell equivalent radius, safely inscribed inside cell wall
        r_nuc = np.minimum(
            r_eq * morph_rng.uniform(0.37, 0.44, n),
            np.maximum(4.2, self._cell_min_wall_dist * 0.68),
        ).astype(np.float32)
        self._nuc_radii = r_nuc
        self._nuc_aspect = morph_rng.uniform(1.14, 1.48, n).astype(np.float32)
        self._nuc_orient = (
            self._cell_major_angle + morph_rng.normal(0.0, 0.50, n)
        ).astype(np.float32)
        off_frac = morph_rng.uniform(0.04, 0.20, n).astype(np.float32)
        off_ang = morph_rng.uniform(0.0, 2.0 * np.pi, n).astype(np.float32)
        # Keep offset safely inside cell
        max_off = np.maximum(0.0, self._cell_min_wall_dist - r_nuc * np.sqrt(self._nuc_aspect) - 1.5)
        off_dist = np.minimum(off_frac * r_nuc, max_off)
        self._nuc_centers = np.column_stack([
            self.cell_centroids[:, 0] + off_dist * np.cos(off_ang),
            self.cell_centroids[:, 1] + off_dist * np.sin(off_ang),
        ]).astype(np.float32)

        # Organic nuclear boundary wobble (2nd + 3rd angular harmonics) & per-cell texture offsets
        self._nuc_harmonics = np.column_stack([
            morph_rng.uniform(0.018, 0.055, n),
            morph_rng.uniform(0.0, 2.0 * np.pi, n),
            morph_rng.uniform(0.010, 0.034, n),
            morph_rng.uniform(0.0, 2.0 * np.pi, n),
        ]).astype(np.float32)
        self._cell_tex_off = morph_rng.uniform(0.0, 1.0, (n, 2)).astype(np.float32)
        self._cell_golgi_angle = morph_rng.uniform(0.0, 2.0 * np.pi, n).astype(np.float32)

        # 1-3 irregular varied-size nucleoli per nucleus (avoid twin bowling-ball circles)
        self._cell_nucleoli: list[list[tuple[float, float, float]]] = []
        self._cell_nucleoli_meta: list[list[tuple[float, float, float]]] = []
        for i in range(n):
            n_nu = int(morph_rng.choice([1, 1, 2, 2, 2, 3]))
            base_a = float(morph_rng.uniform(0.0, 2.0 * np.pi))
            nucs = []
            metas = []
            for k in range(n_nu):
                ang_k = base_a + k * (2.0 * np.pi / max(1, n_nu)) + float(morph_rng.uniform(-0.55, 0.55))
                if k == 0:
                    dist_f = float(morph_rng.uniform(0.08, 0.36))
                    rad_f = float(morph_rng.uniform(0.15, 0.23))
                    dens = float(morph_rng.uniform(0.75, 1.0))
                elif k == 1:
                    dist_f = float(morph_rng.uniform(0.22, 0.48))
                    rad_f = float(morph_rng.uniform(0.09, 0.16))
                    dens = float(morph_rng.uniform(0.58, 0.88))
                else:
                    dist_f = float(morph_rng.uniform(0.24, 0.52))
                    rad_f = float(morph_rng.uniform(0.07, 0.12))
                    dens = float(morph_rng.uniform(0.50, 0.80))
                nucs.append((ang_k, dist_f, rad_f))
                metas.append((float(morph_rng.uniform(1.08, 1.48)), float(morph_rng.uniform(0.0, 180.0)), dens))
            self._cell_nucleoli.append(nucs)
            self._cell_nucleoli_meta.append(metas)

        # Per-cell optical shade & nuclear exclusion heterogeneity
        self._bf_cell_shade = morph_rng.uniform(106.0, 126.0, n).astype(np.float32)
        self._nuc_excl_strength = morph_rng.uniform(0.50, 0.62, n).astype(np.float32)

    def _sample_cell_texture(self, tile2x: np.ndarray, tile_n: int,
                             polys_list: list, anchors: np.ndarray) -> np.ndarray:
        """Anchor periodic Fourier noise tile per cell via fast contiguous bbox slices."""
        h, w = self._ih, self._iw
        tex = np.zeros((h, w), dtype=np.float32)
        for idx, (pts, anc) in enumerate(zip(polys_list, anchors)):
            if len(pts) < 3:
                continue
            x0 = max(0, int(pts[:, 0].min()) - 1)
            y0 = max(0, int(pts[:, 1].min()) - 1)
            x1 = min(w, int(pts[:, 0].max()) + 2)
            y1 = min(h, int(pts[:, 1].max()) + 2)
            bw, bh = x1 - x0, y1 - y0
            if bw <= 0 or bh <= 0:
                continue
            ox_cell = int(self._cell_tex_off[idx, 0] * tile_n)
            oy_cell = int(self._cell_tex_off[idx, 1] * tile_n)
            ox = (x0 - int(round(float(anc[0]))) + ox_cell) % tile_n
            oy = (y0 - int(round(float(anc[1]))) + oy_cell) % tile_n
            if bw <= tile_n and bh <= tile_n:
                tex[y0:y1, x0:x1] = tile2x[oy:oy + bh, ox:ox + bw]
            else:
                ix = (np.arange(bw) + ox) % tile_n
                iy = (np.arange(bh) + oy) % tile_n
                tex[y0:y1, x0:x1] = tile2x[:tile_n, :tile_n][iy[:, None], ix[None, :]]
        return tex

    def _bake_static_maps(self):
        """Precompute cached static geometry, phase-contrast monolayer, and
        GCaMP cytoplasmic structure maps at full internal resolution + 1x."""
        s = float(self.internal_scale)
        h, w = self._ih, self._iw
        n = self.n_cells
        tiles = _get_texture_tiles(self.internal_scale)
        tile_n = tiles["n"]
        polys_i = self._render_polys_i
        anchors = (self.cell_centroids * s).astype(np.float32)

        # ── 1. 3D optical thickness dome T (3 concentric scaled layers) ──
        dome_u8 = np.zeros((h, w), dtype=np.uint8)
        for sc, lv in ((1.0, 95), (0.72, 180), (0.45, 255)):
            if sc == 1.0:
                cv2.fillPoly(dome_u8, polys_i, lv, lineType=cv2.LINE_AA)
            else:
                scaled = [
                    np.rint(anc[None, :] + sc * (p.astype(np.float32) - anc[None, :])).astype(np.int32)
                    for p, anc in zip(polys_i, anchors)
                ]
                cv2.fillPoly(dome_u8, scaled, lv, lineType=cv2.LINE_AA)
        T = _fast_blur(dome_u8.astype(np.float32) * (1.0 / 255.0), 2.4 * s)
        self._dome_full = T

        # ── 2. Organic oval nuclei + crisp dark nucleoli (shared across channels!) ──
        ncx = self._nuc_centers[:, 0] * s
        ncy = self._nuc_centers[:, 1] * s
        r_i = np.maximum(2.5 * s, self._nuc_radii * s)
        asp = self._nuc_aspect
        sqrt_asp = np.sqrt(asp)
        ori = self._nuc_orient

        harm = self._nuc_harmonics
        wobble = (
            1.0
            + harm[:, 0:1] * np.cos(2.0 * _NUC_ANGLES[None, :] + harm[:, 1:2])
            + harm[:, 2:3] * np.cos(3.0 * _NUC_ANGLES[None, :] + harm[:, 3:4])
        )
        lx = (r_i * sqrt_asp)[:, None] * wobble * _NUC_COS[None, :]
        ly = (r_i / sqrt_asp)[:, None] * wobble * _NUC_SIN[None, :]
        co = np.cos(ori)[:, None]
        so = np.sin(ori)[:, None]

        nuc_polys_f = np.empty((n, _NUC_VERTS, 2), dtype=np.float32)
        nuc_polys_f[..., 0] = ncx[:, None] + lx * co - ly * so
        nuc_polys_f[..., 1] = ncy[:, None] + lx * so + ly * co
        nuc_centers_i = np.column_stack([ncx, ncy]).astype(np.float32)

        nuc_polys_i = [np.rint(p).astype(np.int32) for p in nuc_polys_f]
        inner_nuc_i = [
            np.rint(c[None, :] + 0.62 * (p - c[None, :])).astype(np.int32)
            for p, c in zip(nuc_polys_f, nuc_centers_i)
        ]
        nm_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(nm_u8, nuc_polys_i, 200, lineType=cv2.LINE_AA)
        cv2.fillPoly(nm_u8, inner_nuc_i, 255, lineType=cv2.LINE_AA)
        nm = _fast_blur(nm_u8.astype(np.float32) * (1.0 / 255.0), 0.70 * s)
        np.minimum(nm, 1.0, out=nm)
        self._nuc_mask = nm

        # Nucleoli (1-3 irregular varied-size dark spots inside each nucleus)
        nucleoli_u8 = np.zeros((h, w), dtype=np.uint8)
        meta_all = getattr(self, "_cell_nucleoli_meta", [])
        for i in range(n):
            ri = float(r_i[i])
            sa = float(sqrt_asp[i])
            ci_x, ci_y = float(ncx[i]), float(ncy[i])
            co_i, so_i = float(np.cos(ori[i])), float(np.sin(ori[i]))
            meta_i = meta_all[i] if i < len(meta_all) else None
            for k_n, (ang_k, dist_f, rad_f) in enumerate(self._cell_nucleoli[i]):
                nr = rad_f * ri
                if nr < 0.6:
                    continue
                px_l = dist_f * ri * sa * np.cos(ang_k)
                py_l = dist_f * (ri / sa) * np.sin(ang_k)
                px = ci_x + px_l * co_i - py_l * so_i
                py = ci_y + px_l * so_i + py_l * co_i
                e_asp, e_deg, dens = meta_i[k_n] if (meta_i is not None and k_n < len(meta_i)) else (1.2, 20.0 * k_n, 0.85)
                ax_maj = max(1, int(round(nr * np.sqrt(e_asp) * 4.0)))
                ax_min = max(1, int(round((nr / np.sqrt(e_asp)) * 4.0)))
                val = int(np.clip(round(dens * 255.0), 60, 255))
                cv2.ellipse(
                    nucleoli_u8,
                    (int(round(px * 4.0)), int(round(py * 4.0))),
                    (ax_maj, ax_min),
                    float(e_deg), 0.0, 360.0,
                    val, -1, lineType=cv2.LINE_AA, shift=2,
                )
        nucleoli = _fast_blur(nucleoli_u8.astype(np.float32) * (1.0 / 255.0), 0.44 * s)
        self._nucleoli_mask = nucleoli

        # ── 3. Per-cell anchored Fourier textures ──
        cyto_fine = self._sample_cell_texture(tiles["cyto_fine"], tile_n, polys_i, anchors)
        cyto_med = self._sample_cell_texture(tiles["cyto_med"], tile_n, polys_i, anchors)
        er_mottle = self._sample_cell_texture(tiles["er_mottle"], tile_n, polys_i, anchors)
        mem_mod = _tile_full(tiles["membrane"], tile_n, h, w, ox=self._seed * 19, oy=self._seed * 23)
        self._cyto_med_cache = cyto_med
        self._mem_mod_cache = mem_mod

        # ── 4. Organic cell-cell junction seam & soft phase halo ──
        junc_halo_u8 = np.zeros((h, w), dtype=np.uint8)
        junc_seam_u8 = np.zeros((h, w), dtype=np.uint8)
        halo_t = max(2, int(round(1.30 * s)))
        seam_t = max(1, int(round(0.62 * s)))
        cv2.polylines(junc_halo_u8, polys_i, True, 255, thickness=halo_t, lineType=cv2.LINE_AA)
        cv2.polylines(junc_seam_u8, polys_i, True, 255, thickness=seam_t, lineType=cv2.LINE_AA)

        # Suppress artificial borders along clipped outer canvas frame
        b = max(2, int(round(1.25 * s)))
        for jc in (junc_halo_u8, junc_seam_u8):
            jc[:b, :] = 0
            jc[-b:, :] = 0
            jc[:, :b] = 0
            jc[:, -b:] = 0

        j_mod = np.clip(0.72 + 0.40 * mem_mod, 0.38, 1.38)
        halo_field = _fast_blur(junc_halo_u8.astype(np.float32) * (1.0 / 255.0), 1.25 * s) * j_mod
        seam_field = _fast_blur(junc_seam_u8.astype(np.float32) * (1.0 / 255.0), 0.40 * s)
        self._halo_field = halo_field
        self._seam_field = seam_field

        # ── 5. Bake static Phase-Contrast monolayer (mode 0) ──
        bf = self._bf_cell_shade[self._cell_labels].astype(np.float32)
        # 3D optical-path dome darkening near cell core
        bf -= 13.5 * T
        # Cytoplasmic organelle granularity (subtle, organic)
        bf += 4.8 * cyto_med + 4.4 * cyto_fine

        # Perinuclear organelle ring (dark phase-dense granules + tiny bright refractile vesicles)
        peri_u8 = np.zeros((h, w), dtype=np.uint8)
        peri_polys_i = [
            np.rint(c[None, :] + 1.85 * (p - c[None, :])).astype(np.int32)
            for p, c in zip(nuc_polys_f, nuc_centers_i)
        ]
        cv2.fillPoly(peri_u8, peri_polys_i, 255, lineType=cv2.LINE_AA)
        peri_ring = _fast_blur(peri_u8.astype(np.float32) * (1.0 / 255.0), 1.5 * s)
        peri_ring *= np.clip(1.0 - nm * 1.35, 0.0, 1.0)
        bf -= 26.0 * np.clip(cyto_fine - 0.80, 0.0, None) * peri_ring
        bf += 28.0 * np.clip(-cyto_fine - 1.40, 0.0, None) * peri_ring

        # Translucent lighter oval nuclei + thin dark nuclear envelope rim + crisp dark nucleoli
        bf += (28.0 + 4.0 * cyto_med) * nm
        nuc_env = _fast_blur(nm, 0.95 * s) - nm
        np.clip(nuc_env, 0.0, None, out=nuc_env)
        bf -= 48.0 * nuc_env
        bf -= 58.0 * nucleoli * np.clip(nm * 1.6, 0.0, 1.0)

        # Physical optical-path phase halo blur(T) - T + delicate luminous junctional fringe & fine seam
        opt_halo = _fast_blur(T, 1.9 * s) - T
        bf += 58.0 * np.clip(opt_halo, 0.0, None)
        bf += 72.0 * halo_field
        bf -= 34.0 * seam_field * np.clip(0.80 + 0.25 * mem_mod, 0.55, 1.25)

        # Gentle overall optical softness
        bf = _fast_blur(bf, 0.32 * s)
        self._bf_base_full = np.clip(bf, 18.0, 245.0).astype(np.float32)

        # ── 5b. Bake physical transmitted optical fields (OPD, absorb, scatter) ──
        # Same geometry as legacy phase-contrast: cell domes, organic junctions,
        # raised oval nuclei + envelope, irregular nucleoli, perinuclear granules.
        cell_opl = np.clip(
            0.30 + (self._bf_cell_shade[self._cell_labels] - 120.0) * 0.0045,
            0.18, 0.46,
        ).astype(np.float32)
        nm_gate = np.clip(nm * 1.6, 0.0, 1.0)
        pos_gran = np.clip(cyto_fine - 0.80, 0.0, None) * peri_ring
        neg_gran = np.clip(-cyto_fine - 1.40, 0.0, None) * peri_ring
        seam_mod = np.clip(0.80 + 0.25 * mem_mod, 0.55, 1.25)

        tx_opd = (
            cell_opl
            + 0.44 * T
            - 0.27 * halo_field
            + 0.036 * cyto_med
            + 0.016 * cyto_fine
            + 0.12 * pos_gran
            - 0.10 * neg_gran
            + (0.14 + 0.020 * cyto_med) * nm
            + 0.14 * nuc_env
            + 0.34 * nucleoli * nm_gate
        ).astype(np.float32)
        np.clip(tx_opd, 0.0, None, out=tx_opd)

        tx_abs = (
            0.025
            + 0.072 * T
            + 0.072 * seam_field * seam_mod
            + 0.10 * pos_gran
            + 0.095 * nuc_env
            + 0.23 * nucleoli * nm_gate
        ).astype(np.float32)
        np.clip(tx_abs, 0.0, None, out=tx_abs)

        tx_scat = (
            0.16 * seam_field * j_mod
            + 0.22 * pos_gran
            + 0.28 * neg_gran
            + 0.16 * nuc_env
            + 0.36 * nucleoli * nm_gate
        ).astype(np.float32)
        np.clip(tx_scat, 0.0, None, out=tx_scat)

        self._tx_opd_full = tx_opd
        self._tx_abs_full = tx_abs
        self._tx_scat_full = tx_scat

        # ── 6. Bake static GCaMP6f cytoplasmic structure map (mode 1) ──
        # Full polygonal cytoplasm peaking in thicker perinuclear dome, tapering toward membrane
        cyto_profile = 0.62 + 0.44 * T
        # Soft translucent oval nuclear exclusion (NOT stark uniform black pinholes!)
        nuc_factor = 1.0 - self._nuc_excl_strength[self._cell_labels] * nm
        nuc_factor *= (1.0 - 0.08 * nucleoli * np.clip(nm * 1.5, 0.0, 1.0))
        # Crisp narrow dark intercellular junction seam
        junc_factor = 1.0 - 0.80 * np.clip(seam_field * 1.30, 0.0, 1.0)
        # Fine cytoplasmic / ER reticular mottling
        er_factor = np.clip(1.0 + 0.16 * er_mottle + 0.08 * cyto_med, 0.66, 1.34)

        gcamp_struct = (cyto_profile * nuc_factor * junc_factor * er_factor).astype(np.float32)
        self._gcamp_struct_full = gcamp_struct

        # Heterogeneous basal GCaMP6f fluorescence (~14-42 ADU)
        basal_per_cell = (12.0 + 26.0 * self._dye_loading).astype(np.float32)
        self._gcamp_basal_full = (basal_per_cell[self._cell_labels] * gcamp_struct).astype(np.float32)

        # Pre-downsample static maps to 1x world resolution (INTER_AREA preserves 4x AA!)
        if self.internal_scale > 1:
            sz1 = (self.width, self.height)
            self._bf_base_1x = cv2.resize(self._bf_base_full, sz1, interpolation=cv2.INTER_AREA)
            self._halo_1x = cv2.resize(self._halo_field, sz1, interpolation=cv2.INTER_AREA)
            self._gcamp_struct_1x = cv2.resize(self._gcamp_struct_full, sz1, interpolation=cv2.INTER_AREA)
            self._gcamp_basal_1x = cv2.resize(self._gcamp_basal_full, sz1, interpolation=cv2.INTER_AREA)
            self._tx_opd_1x = cv2.resize(self._tx_opd_full, sz1, interpolation=cv2.INTER_AREA)
            self._tx_abs_1x = cv2.resize(self._tx_abs_full, sz1, interpolation=cv2.INTER_AREA)
            self._tx_scat_1x = cv2.resize(self._tx_scat_full, sz1, interpolation=cv2.INTER_AREA)
        else:
            self._bf_base_1x = self._bf_base_full
            self._halo_1x = self._halo_field
            self._gcamp_struct_1x = self._gcamp_struct_full
            self._gcamp_basal_1x = self._gcamp_basal_full
            self._tx_opd_1x = self._tx_opd_full
            self._tx_abs_1x = self._tx_abs_full
            self._tx_scat_1x = self._tx_scat_full

    def _ensure_ecad_cached(self):
        """Lazily build and cache static E-cadherin junctional fluorescence maps."""
        if self._ecad_full is not None:
            return
        s = float(self.internal_scale)
        h, w = self._ih, self._iw
        n = self.n_cells
        polys_i = self._render_polys_i
        lt = max(2, int(round(0.95 * s)))

        # Near-black epifluorescence baseline + faint mottled cytoplasmic/Golgi autofluorescence
        img = np.full((h, w), 3.5, dtype=np.float32)
        cyto_auto = np.clip(
            (9.0 + 11.0 * self._dye_loading[self._cell_labels])
            * np.clip(1.0 + 0.25 * self._cyto_med_cache, 0.55, 1.45)
            * (1.0 - 0.35 * self._nuc_mask),
            2.0, 24.0,
        )
        img += cyto_auto

        # Faint perinuclear Golgi biosynthetic E-cadherin pool
        golgi_u8 = np.zeros((h, w), dtype=np.uint8)
        for i in range(n):
            ncx, ncy = float(self._nuc_centers[i, 0]), float(self._nuc_centers[i, 1])
            nr = max(3.0, float(self._nuc_radii[i]))
            ga = float(self._cell_golgi_angle[i])
            gx = (ncx + np.cos(ga) * nr * 1.15) * s
            gy = (ncy + np.sin(ga) * nr * 1.15) * s
            gr = max(1, int(round(nr * 0.42 * s)))
            val = int(round(np.clip(self._dye_loading[i], 0.0, 1.15) * 145))
            if 0 <= gx < w and 0 <= gy < h:
                cv2.circle(golgi_u8, (int(round(gx)), int(round(gy))), gr, val, -1, cv2.LINE_AA)
        img += 0.085 * _fast_blur(golgi_u8.astype(np.float32), 2.0 * s)

        # Glowing organic shared cell-cell junctions (warped Voronoi ridges)
        junc_u8 = np.zeros((h, w), dtype=np.uint8)
        for i, pts_i in enumerate(polys_i):
            inten = int(np.clip(115.0 + 55.0 * self._dye_loading[i], 0, 255))
            cv2.polylines(junc_u8, [pts_i], True, inten, thickness=max(2, lt), lineType=cv2.LINE_AA)

        # Identify tricellular vertices & enhance shared interior ridges
        vert_degree: dict[int, int] = {}
        ridge_rng = np.random.default_rng(self._seed + 4242)
        for ridge_idx, (p1, p2) in enumerate(self.vor.ridge_points):
            if p1 >= n or p2 >= n:
                continue
            v_idx = self.vor.ridge_vertices[ridge_idx]
            if -1 in v_idx:
                continue
            for vi in v_idx:
                vert_degree[vi] = vert_degree.get(vi, 0) + 1
            v1 = np.clip(self.vor.vertices[v_idx[0]], [0, 0], [self.width - 1, self.height - 1])
            v2 = np.clip(self.vor.vertices[v_idx[1]], [0, 0], [self.width - 1, self.height - 1])
            avg_dye = 0.5 * (float(self._dye_loading[p1]) + float(self._dye_loading[p2]))
            bright = min(255, int((135.0 + 75.0 * avg_dye) * float(ridge_rng.uniform(0.82, 1.18))))
            r_thick = max(2, int(round(lt * float(ridge_rng.uniform(0.78, 1.28)))))
            curved = self._subdivide_and_warp_segment(v1, v2)
            pts_seg = np.rint(curved * s).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(junc_u8, [pts_seg], False, bright, thickness=r_thick, lineType=cv2.LINE_AA)

        # Subtle tricellular junction enrichment (~1.3x brightness soft foci)
        tricell_verts = [vi for vi, deg in vert_degree.items() if deg >= 3]
        tri_glow = 0.0
        if tricell_verts:
            tri_arr = np.array(
                [np.clip(self.vor.vertices[vi], [0, 0], [self.width - 1, self.height - 1])
                 for vi in tricell_verts],
                dtype=np.float64,
            )
            tri_warped = self._warp_points(tri_arr)
            tri_u8 = np.zeros((h, w), dtype=np.uint8)
            vr = max(2, int(round(1.30 * s)))
            for vx, vy in tri_warped:
                if 0 <= vx < self.width and 0 <= vy < self.height:
                    cv2.circle(tri_u8, (int(round(vx * s)), int(round(vy * s))), vr, 255, -1, cv2.LINE_AA)
            tri_glow = _fast_blur(tri_u8.astype(np.float32) * (1.0 / 255.0), 1.05 * s)

        # Suppress artificial outer canvas border lines
        b = max(2, int(round(1.20 * s)))
        junc_u8[:b, :] = 0
        junc_u8[-b:, :] = 0
        junc_u8[:, :b] = 0
        junc_u8[:, -b:] = 0

        # Organic beaded micro-cluster modulation + PSF softening + widefield bloom
        j_mod = np.clip(0.82 + 0.34 * self._mem_mod_cache, 0.50, 1.38)
        junc_f = junc_u8.astype(np.float32) * j_mod + 62.0 * tri_glow
        junc_soft = 1.16 * _fast_blur(junc_f, 0.52 * s)
        junc_bloom = 0.22 * _fast_blur(junc_f, 4.0 * s)

        img += junc_soft + junc_bloom
        self._ecad_full = np.clip(img, 0.0, 255.0).astype(np.uint8)
        if self.internal_scale > 1:
            self._ecad_1x = cv2.resize(
                self._ecad_full, (self.width, self.height), interpolation=cv2.INTER_AREA,
            )
        else:
            self._ecad_1x = self._ecad_full

    # ── GCaMP6f kinetics & smooth microdomain puffs ──

    def _sample_pde_at_cells(self, field: np.ndarray) -> np.ndarray:
        """Bilinearly sample a coarse PDE field at each cell centroid."""
        xf = self._cell_pde_xf
        yf = self._cell_pde_yf
        x0 = xf.astype(np.int32)
        y0 = yf.astype(np.int32)
        fx = xf - x0
        fy = yf - y0
        x1 = np.minimum(x0 + 1, self.SIM_SIZE - 1)
        y1 = np.minimum(y0 + 1, self.SIM_SIZE - 1)
        v00 = field[y0, x0]
        v10 = field[y0, x1]
        v01 = field[y1, x0]
        v11 = field[y1, x1]
        return (
            v00 * (1.0 - fx) * (1.0 - fy)
            + v10 * fx * (1.0 - fy)
            + v01 * (1.0 - fx) * fy
            + v11 * fx * fy
        ).astype(np.float32)

    def _gcamp_target_from_pde(self) -> np.ndarray:
        """Compute steady-state GCaMP6f Hill target per cell from current PDE u."""
        u_vals = self._sample_pde_at_cells(self.u)
        ca = np.clip((u_vals + 1.0) / 2.5, 0.0, 1.0)
        ca = np.where(ca < self._response_threshold, 0.0, ca)
        kd, n_hill = 0.32, 2.8
        ca_n = ca ** n_hill
        gcamp_target = ca_n / (kd ** n_hill + ca_n)
        return (gcamp_target * self._dye_loading * self._cell_response_amp).astype(np.float32)

    def _sync_gcamp_to_pde(self):
        """Initialize GCaMP state directly to current PDE equilibrium."""
        self._gcamp_state = self._gcamp_target_from_pde()
        self._cell_intensities = np.clip(self._gcamp_state, 0.0, 1.0)

    def _advance_gcamp(self, dt: float):
        """Advance GCaMP6f indicator kinetics smoothly using exact exponential integration."""
        if dt <= 0.0:
            self._cell_intensities = np.clip(self._gcamp_state, 0.0, 1.0)
            return
        gcamp_target = self._gcamp_target_from_pde()
        # GCaMP6f kinetics: fast rise (~100 ms), smooth decay (~550 ms)
        tau_on = 0.10
        tau_off = 0.55
        alpha_on = float(1.0 - np.exp(-dt / tau_on))
        alpha_off = float(1.0 - np.exp(-dt / tau_off))
        alpha = np.where(gcamp_target > self._gcamp_state, alpha_on, alpha_off)
        self._gcamp_state += (gcamp_target - self._gcamp_state) * alpha
        self._cell_intensities = np.clip(self._gcamp_state, 0.0, 1.0)

    def _advance_puffs(self, dt: float):
        """Advance smooth temporally persistent subcellular Ca²⁺ microdomain puffs."""
        if dt <= 0.0:
            return
        alive = []
        for puff in self._puffs:
            puff[4] += dt
            if puff[4] < puff[5]:
                alive.append(puff)
        self._puffs = alive

        # Spawn occasional subtle ER Ca²⁺ puffs smoothly (zero single-frame flicker)
        expected = 0.008 * self.n_cells * dt
        n_new = int(self._noise_rng.poisson(min(expected, 6.0)))
        for _ in range(n_new):
            if len(self._puffs) >= 16:
                break
            ci = int(self._noise_rng.integers(0, self.n_cells))
            cx_w, cy_w = float(self.centers[ci, 0]), float(self.centers[ci, 1])
            ang = float(self._noise_rng.uniform(0.0, 2.0 * np.pi))
            dist = float(self._noise_rng.uniform(0.28, 0.72) * self.cell_radius)
            px = float(np.clip(cx_w + np.cos(ang) * dist, 4.0, self.width - 4.0))
            py = float(np.clip(cy_w + np.sin(ang) * dist, 4.0, self.height - 4.0))
            rad = float(self._noise_rng.uniform(2.5, 4.2))
            amp = float(self._noise_rng.uniform(18.0, 34.0))
            dur = float(self._noise_rng.uniform(0.7, 1.4))
            self._puffs.append([px, py, rad, amp, 0.0, dur])

    def _update_intensities(self):
        """Refresh cell intensities view without mutating GCaMP kinetics."""
        self._cell_intensities = np.clip(self._gcamp_state, 0.0, 1.0)

    def _fire_pacemakers(self):
        """Inject current at pacemaker locations (all fire simultaneously)."""
        N = self.SIM_SIZE
        Y, X = np.ogrid[:N, :N]
        for cx, cy, r in self._pacemaker_positions:
            mask = (X - cx) ** 2 + (Y - cy) ** 2 < r ** 2
            self.u[mask] = np.maximum(self.u[mask], self._pacemaker_strength)

    def _fire_pacemaker_individual(self, idx: int):
        """Fire a single pacemaker by index."""
        N = self.SIM_SIZE
        Y, X = np.ogrid[:N, :N]
        cx, cy, r = self._pacemaker_positions[idx]
        cfg = self._pacemaker_configs[idx]
        mask = (X - cx) ** 2 + (Y - cy) ** 2 < r ** 2
        self.u[mask] = np.maximum(self.u[mask], cfg["strength"])

    def _temp_rate_factor(self) -> float:
        """Temperature-dependent rate scaling for calcium dynamics (Q10 ≈ 2.0)."""
        temp = self._get_temperature()
        if temp < 10:
            return 0.05
        factor = 2.0 ** ((temp - 37.0) / 10.0)
        if temp > 42:
            factor *= max(0.05, 1.0 - (temp - 42.0) * 0.3)
        return factor

    def step(self, dt: float = 1.0):
        """Advance simulation smoothly, scaling PDE steps proportional to dt."""
        self._accumulate_z_drift(dt)

        temp_factor = self._temp_rate_factor()
        n_steps = max(1, round(dt * self.steps_per_snap * temp_factor))

        self._advance_pacemakers(dt)

        if self._stim_mask is not None and np.any(self._stim_mask):
            self._evolve_with_stim(n_steps)
        else:
            self._evolve(n_steps)
        self._time += n_steps * self.pde_dt

        self._advance_gcamp(dt * temp_factor)
        self._advance_puffs(dt)

    def _advance_pacemakers(self, dt: float):
        """Fire pacemakers based on accumulated time with biological period jitter."""
        if not self._pacemaker_positions:
            return

        if self._pacemaker_configs:
            for i, cfg in enumerate(self._pacemaker_configs):
                cfg["accum"] += dt
                if "next" not in cfg:
                    cfg["next"] = cfg["period"] * float(self._noise_rng.lognormal(0, 0.20))
                while cfg["accum"] >= cfg["next"]:
                    cfg["accum"] -= cfg["next"]
                    self._fire_pacemaker_individual(i)
                    cfg["next"] = cfg["period"] * float(self._noise_rng.lognormal(0, 0.20))
        else:
            self._pacemaker_accum += dt
            if not hasattr(self, "_pacemaker_next") or self._pacemaker_next is None:
                self._pacemaker_next = self._pacemaker_period * float(
                    self._noise_rng.lognormal(0, 0.20))
            while self._pacemaker_accum >= self._pacemaker_next:
                self._pacemaker_accum -= self._pacemaker_next
                self._fire_pacemakers()
                self._pacemaker_next = self._pacemaker_period * float(
                    self._noise_rng.lognormal(0, 0.20))

    def fast_forward(self, dt: float) -> None:
        """Bounded-cost catch-up for stationary excitable calcium wave regimes.

        Caps PDE integration to at most 600 substeps (~60 ms) distributed across
        6 chunks with pacemaker ticks so waves decorrelate cleanly without UI stalls.
        """
        dt = float(dt)
        if dt <= 0.0:
            return
        self._accumulate_z_drift(dt)
        temp_factor = self._temp_rate_factor()
        desired = max(1, round(dt * self.steps_per_snap * temp_factor))
        budget = min(desired, 600)

        # Advance pacemaker phase cleanly without firing thousands of times
        if self._pacemaker_positions:
            if self._pacemaker_configs:
                for i, cfg in enumerate(self._pacemaker_configs):
                    period = max(float(cfg.get("period", 1.0)), 1e-3)
                    cfg["accum"] = (cfg["accum"] + dt) % period
                    cfg["next"] = period * float(self._noise_rng.lognormal(0, 0.20))
            else:
                period = max(float(self._pacemaker_period), 1e-3)
                self._pacemaker_accum = (self._pacemaker_accum + dt) % period
                self._pacemaker_next = period * float(self._noise_rng.lognormal(0, 0.20))

        n_chunks = 6 if budget >= 60 else 1
        base_chunk = budget // n_chunks
        rem = budget % n_chunks
        eff_dt_chunk = min(dt, 6.0) / n_chunks
        for c in range(n_chunks):
            steps_c = base_chunk + (1 if c < rem else 0)
            if c == 0 and self._pacemaker_positions and dt >= 1.0:
                self._fire_pacemakers()
            if steps_c > 0:
                if self._stim_mask is not None and np.any(self._stim_mask):
                    self._evolve_with_stim(steps_c)
                else:
                    self._evolve(steps_c)
            self._advance_gcamp(eff_dt_chunk * temp_factor)
            self._advance_puffs(eff_dt_chunk)

        self._time += dt * temp_factor * self.steps_per_snap * self.pde_dt

    def step_autonomous(self, dt: float = 1.0):
        """Advance PDE WITH continuous SLM optogenetic effects."""
        if "SLM-Mode" in self.state_devices:
            mode_dev = self.state_devices["SLM-Mode"]
            label = mode_dev.get("Label", mode_dev.get("label", "excite"))
            self._slm_mode = 1 if label == "inhibit" else 0

        temp_factor = self._temp_rate_factor()
        n_steps = max(1, round(dt * self.steps_per_snap * temp_factor))

        self._advance_pacemakers(dt)

        if self._stim_mask is not None and np.any(self._stim_mask):
            self._evolve_with_stim(n_steps)
        else:
            self._evolve(n_steps)
        self._time += n_steps * self.pde_dt

        self._advance_gcamp(dt * temp_factor)
        self._advance_puffs(dt)

    # ── Fast viewport-aware rendering & full-world compatibility hooks ──

    def _fov_crop_bounds(self) -> tuple[int, int, int, int]:
        """Return (x0_int, y0_int, fov_int, fov_world) matching SimBase._crop_fov."""
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        out_w, out_h = self.viewport_width, self.viewport_height
        fov_world = self._FOV_MAP.get(self.current_objectiv, min(512, self.width))
        fov_int = fov_world * s

        cx_world = float(self.camera_offset[0] + self._drift_accumulator[0]) + out_w * 0.5
        cy_world = float(self.camera_offset[1] + self._drift_accumulator[1]) + out_h * 0.5
        cx_int = int(round(cx_world * s))
        cy_int = int(round(cy_world * s))

        half = fov_int // 2
        if getattr(self, "_mirror_tile", False):
            return cx_int - half, cy_int - half, fov_int, fov_world
        x0 = max(0, min(cx_int - half, max(0, iw - fov_int)))
        y0 = max(0, min(cy_int - half, max(0, ih - fov_int)))
        return x0, y0, fov_int, fov_world

    @staticmethod
    def _mirror_slice(arr: np.ndarray, x0: int, y0: int, fov_int: int) -> np.ndarray:
        """Extract a (fov_int, fov_int) mirror-reflected slice from ``arr``."""
        ih, iw = arr.shape[:2]
        px = max(1, 2 * (iw - 1))
        py = max(1, 2 * (ih - 1))
        rx = np.arange(x0, x0 + fov_int, dtype=np.int64) % px
        ry = np.arange(y0, y0 + fov_int, dtype=np.int64) % py
        ix = np.where(rx < iw, rx, px - rx).astype(np.intp)
        iy = np.where(ry < ih, ry, py - ry).astype(np.intp)
        return arr[iy][:, ix]

    @staticmethod
    def _mirror_remap(
        arr: np.ndarray, x0_f: float, y0_f: float, scale_f: float,
        out_w: int, out_h: int, interp: int = cv2.INTER_LINEAR,
    ) -> np.ndarray:
        """Sample ``arr`` across arbitrary float coordinates with mirror reflection."""
        ah, aw = arr.shape[:2]
        px = max(1.0, 2.0 * (aw - 1))
        py = max(1.0, 2.0 * (ah - 1))
        xs = (np.arange(out_w, dtype=np.float32) * np.float32(scale_f) + np.float32(x0_f)) % np.float32(px)
        ys = (np.arange(out_h, dtype=np.float32) * np.float32(scale_f) + np.float32(y0_f)) % np.float32(py)
        xs = np.where(xs < aw, xs, np.float32(px) - xs).astype(np.float32)
        ys = np.where(ys < ah, ys, np.float32(py) - ys).astype(np.float32)
        map_x = np.broadcast_to(xs[None, :], (out_h, out_w))
        map_y = np.broadcast_to(ys[:, None], (out_h, out_w))
        return cv2.remap(arr, map_x, map_y, interpolation=interp, borderMode=cv2.BORDER_REFLECT_101)

    def _compute_recovery_per_cell(self) -> np.ndarray:
        """Compute per-cell recovery wake dimming in [0, 1] behind passing waves."""
        w_vals = self._sample_pde_at_cells(self.w)
        u_vals = self._sample_pde_at_cells(self.u)
        return np.clip((w_vals - 0.05) * (0.55 - np.clip(u_vals, -2.0, 2.0)) * 1.4, 0.0, 1.0)

    def _compute_coarse_gcamp_wave(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute smooth spatial Hill wave field and broad widefield bloom at SIM_SIZE.

        Computing the broad out-of-focus bloom on the 128×128 world grid is
        O(1) (~0.08 ms) AND guarantees seamless illumination across XY pan edges
        at high magnification (20x/40x/100x).
        """
        ca_coarse = np.clip((self.u.astype(np.float32) + 1.0) / 2.5, 0.0, 1.0)
        kd, n_hill = 0.32, 2.8
        ca_n = ca_coarse ** n_hill
        gcamp_coarse = ca_n / (kd ** n_hill + ca_n)

        # Broad widefield bloom (~13 world px = 3.25 coarse px) from active signal
        bloom_sigma_coarse = max(1.2, 13.5 / self._scale)
        bloom_coarse = cv2.GaussianBlur(gcamp_coarse, (0, 0), bloom_sigma_coarse)
        return gcamp_coarse, bloom_coarse

    def _add_puffs_to_viewport(self, img_f: np.ndarray,
                               x0_w: float, y0_w: float, fov_w: float) -> None:
        """Add smooth temporally persistent microdomain Ca²⁺ puffs onto viewport."""
        if not self._puffs:
            return
        vh, vw = img_f.shape[:2]
        px_per_w = vw / max(1.0, fov_w)
        for px_w, py_w, r_w, amp, age, dur in self._puffs:
            phase = age / max(dur, 1e-4)
            env = float(np.sin(np.pi * np.clip(phase, 0.0, 1.0)) ** 2)
            a = amp * env
            if a < 1.0:
                continue
            sx = (px_w - x0_w) * px_per_w
            sy = (py_w - y0_w) * px_per_w
            sr = max(1.5, r_w * px_per_w)
            rad = int(np.ceil(sr * 2.6))
            ix0 = max(0, int(np.floor(sx)) - rad)
            ix1 = min(vw, int(np.ceil(sx)) + rad + 1)
            iy0 = max(0, int(np.floor(sy)) - rad)
            iy1 = min(vh, int(np.ceil(sy)) + rad + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            yy = np.arange(iy0, iy1, dtype=np.float32)[:, None] - sy
            xx = np.arange(ix0, ix1, dtype=np.float32)[None, :] - sx
            g = np.exp(-0.5 * (xx * xx + yy * yy) / (sr * sr))
            img_f[iy0:iy1, ix0:ix1] += a * g

    def _render_bf_viewport(self) -> np.ndarray:
        """Fast viewport render for Mode 0 (phase-contrast epithelial monolayer)."""
        x0, y0, fov_int, fov_world = self._fov_crop_bounds()
        out_w, out_h = self.viewport_width, self.viewport_height
        s = self.internal_scale
        self._update_intensities()

        use_1x = (
            fov_world == self.width
            and x0 == 0 and y0 == 0
            and out_w == self.width and out_h == self.height
        )
        if use_1x:
            bf = self._bf_base_1x.copy()
            px_ca = self._cell_intensities[self._cell_labels_1x]
            # Subtle physiological contraction-coupled phase shift during Ca²⁺ transients
            bf -= 5.5 * px_ca
            bf += 7.0 * self._halo_1x * px_ca
            return np.clip(bf, 0.0, 255.0).astype(np.uint8)

        if getattr(self, "_mirror_tile", False) and (
            x0 < 0 or y0 < 0 or x0 + fov_int > self._iw or y0 + fov_int > self._ih
        ):
            bf_crop = self._mirror_slice(self._bf_base_full, x0, y0, fov_int).copy()
            lbl_crop = self._mirror_slice(self._cell_labels, x0, y0, fov_int)
            halo_crop = self._mirror_slice(self._halo_field, x0, y0, fov_int)
        else:
            x1 = min(self._iw, x0 + fov_int)
            y1 = min(self._ih, y0 + fov_int)
            bf_crop = self._bf_base_full[y0:y1, x0:x1].copy()
            lbl_crop = self._cell_labels[y0:y1, x0:x1]
            halo_crop = self._halo_field[y0:y1, x0:x1]
        px_ca = self._cell_intensities[lbl_crop]
        bf_crop -= 5.5 * px_ca
        bf_crop += 7.0 * halo_crop * px_ca

        crop_u8 = np.clip(bf_crop, 0.0, 255.0).astype(np.uint8)
        if crop_u8.shape[0] < fov_int or crop_u8.shape[1] < fov_int:
            padded = np.full((fov_int, fov_int), self._get_pad_bg(), dtype=np.uint8)
            padded[:crop_u8.shape[0], :crop_u8.shape[1]] = crop_u8
            crop_u8 = padded
        if crop_u8.shape[0] > out_h:
            return cv2.resize(crop_u8, (out_w, out_h), interpolation=cv2.INTER_AREA)
        if crop_u8.shape[0] < out_h:
            return cv2.resize(crop_u8, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return crop_u8

    def _render_gcamp_viewport(self) -> np.ndarray:
        """Fast photorealistic viewport render for Mode 1 (GCaMP6f calcium wave)."""
        x0, y0, fov_int, fov_world = self._fov_crop_bounds()
        out_w, out_h = self.viewport_width, self.viewport_height
        s = self.internal_scale
        self._update_intensities()

        x0_w = x0 / float(s)
        y0_w = y0 / float(s)
        gcamp_coarse, bloom_coarse = self._compute_coarse_gcamp_wave()
        rec_per_cell = self._compute_recovery_per_cell()

        # Cell-level combined dye * response weight for smooth intracellular wave front
        cell_weight = self._dye_loading * self._cell_response_amp

        use_1x = (
            fov_world == self.width
            and x0 == 0 and y0 == 0
            and out_w == self.width and out_h == self.height
        )
        if use_1x:
            labels = self._cell_labels_1x
            struct = self._gcamp_struct_1x
            basal = self._gcamp_basal_1x
            gcamp_spatial = cv2.resize(
                gcamp_coarse, (out_w, out_h), interpolation=cv2.INTER_CUBIC,
            )
            np.clip(gcamp_spatial, 0.0, 1.0, out=gcamp_spatial)
            bloom_broad = cv2.resize(
                bloom_coarse, (out_w, out_h), interpolation=cv2.INTER_LINEAR,
            )
            px_per_w = 1.0
        else:
            # Slice static maps at native internal resolution, resizing to viewport for speed
            is_mirror_oob = getattr(self, "_mirror_tile", False) and (
                x0 < 0 or y0 < 0 or x0 + fov_int > self._iw or y0 + fov_int > self._ih
            )
            if is_mirror_oob:
                lbl_raw = self._mirror_slice(self._cell_labels, x0, y0, fov_int)
                struct_raw = self._mirror_slice(self._gcamp_struct_full, x0, y0, fov_int)
                basal_raw = self._mirror_slice(self._gcamp_basal_full, x0, y0, fov_int)
            else:
                x1 = min(self._iw, x0 + fov_int)
                y1 = min(self._ih, y0 + fov_int)
                lbl_raw = self._cell_labels[y0:y1, x0:x1]
                struct_raw = self._gcamp_struct_full[y0:y1, x0:x1]
                basal_raw = self._gcamp_basal_full[y0:y1, x0:x1]

            if lbl_raw.shape[0] < fov_int or lbl_raw.shape[1] < fov_int:
                def _pad(arr, val):
                    p = np.full((fov_int, fov_int), val, dtype=arr.dtype)
                    p[:arr.shape[0], :arr.shape[1]] = arr
                    return p
                lbl_raw = _pad(lbl_raw, 0)
                struct_raw = _pad(struct_raw, 0.0)
                basal_raw = _pad(basal_raw, 0.0)

            if fov_int != out_w or fov_int != out_h:
                interp = cv2.INTER_AREA if fov_int > out_w else cv2.INTER_LINEAR
                labels = cv2.resize(
                    lbl_raw.astype(np.float32), (out_w, out_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.int32)
                struct = cv2.resize(struct_raw, (out_w, out_h), interpolation=interp)
                basal = cv2.resize(basal_raw, (out_w, out_h), interpolation=interp)
            else:
                labels = lbl_raw
                struct = struct_raw
                basal = basal_raw

            # Sample exact sub-window of coarse PDE & bloom fields
            px_per_w = out_w / float(fov_world)
            scale_c = (fov_world / self._scale) / float(out_w)
            if is_mirror_oob:
                gcamp_spatial = self._mirror_remap(
                    gcamp_coarse, x0_w / self._scale, y0_w / self._scale,
                    scale_c, out_w, out_h, cv2.INTER_CUBIC,
                )
                np.clip(gcamp_spatial, 0.0, 1.0, out=gcamp_spatial)
                bloom_broad = self._mirror_remap(
                    bloom_coarse, x0_w / self._scale, y0_w / self._scale,
                    scale_c, out_w, out_h, cv2.INTER_LINEAR,
                )
            else:
                M = np.array([
                    [scale_c, 0.0, x0_w / self._scale],
                    [0.0, scale_c, y0_w / self._scale],
                ], dtype=np.float32)
                gcamp_spatial = cv2.warpAffine(
                    gcamp_coarse, M, (out_w, out_h),
                    flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                np.clip(gcamp_spatial, 0.0, 1.0, out=gcamp_spatial)
                bloom_broad = cv2.warpAffine(
                    bloom_coarse, M, (out_w, out_h),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )

        # Blend 55% per-cell GCaMP6f kinetics + 45% smooth intracellular spatial wavefront
        per_cell = self._cell_intensities[labels]
        smooth_sig = gcamp_spatial * cell_weight[labels]
        blended = 0.55 * per_cell + 0.45 * smooth_sig

        # Recovery wake dimming behind passing wave
        rec_field = rec_per_cell[labels]

        # Compose clean intracellular GCaMP6f fluorescence
        img_f = basal + (182.0 * blended - 14.0 * rec_field) * struct
        np.maximum(img_f, 3.0, out=img_f)

        # Subtle temporally persistent ER Ca²⁺ puffs
        self._add_puffs_to_viewport(img_f, x0_w, y0_w, float(fov_world))

        # Two-scale widefield optical bloom (near glow + broad out-of-focus haze)
        near_sigma = max(1.5, 3.6 * px_per_w)
        near_bloom = _fast_blur(img_f, near_sigma)
        img_f = img_f * 0.83 + near_bloom * 0.21 + bloom_broad * 32.0

        return np.clip(img_f, 0.0, 255.0).astype(np.uint8)

    def _render_ecad_viewport(self) -> np.ndarray:
        """Fast cached viewport render for Mode 2 (E-cadherin junctions)."""
        self._ensure_ecad_cached()
        x0, y0, fov_int, fov_world = self._fov_crop_bounds()
        out_w, out_h = self.viewport_width, self.viewport_height

        if (fov_world == self.width and x0 == 0 and y0 == 0
                and out_w == self.width and out_h == self.height):
            return self._ecad_1x.copy()

        if getattr(self, "_mirror_tile", False) and (
            x0 < 0 or y0 < 0 or x0 + fov_int > self._iw or y0 + fov_int > self._ih
        ):
            crop = self._mirror_slice(self._ecad_full, x0, y0, fov_int).copy()
        else:
            x1 = min(self._iw, x0 + fov_int)
            y1 = min(self._ih, y0 + fov_int)
            crop = self._ecad_full[y0:y1, x0:x1].copy()
        if crop.shape[0] < fov_int or crop.shape[1] < fov_int:
            padded = np.zeros((fov_int, fov_int), dtype=np.uint8)
            padded[:crop.shape[0], :crop.shape[1]] = crop
            crop = padded
        if crop.shape[0] > out_h:
            return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        if crop.shape[0] < out_h:
            return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return crop

    # ── Full-resolution render methods (backward-compatibility API) ──

    def _upscale_pde(self, field: np.ndarray) -> np.ndarray:
        """Upscale a coarse PDE field to internal resolution."""
        return cv2.resize(
            field.astype(np.float32),
            (self._iw, self._ih),
            interpolation=cv2.INTER_CUBIC,
        )

    def _render_bf_full(self) -> np.ndarray:
        """Full internal-resolution phase-contrast BGR image."""
        self._update_intensities()
        px_ca = self._cell_intensities[self._cell_labels]
        body = self._bf_base_full - 5.5 * px_ca + 7.0 * self._halo_field * px_ca
        u8 = np.clip(body, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)

    def _render_nuc_full(self) -> np.ndarray:
        """Full internal-resolution GCaMP6f BGR image."""
        self._update_intensities()
        gcamp_coarse, bloom_coarse = self._compute_coarse_gcamp_wave()
        gcamp_up = cv2.resize(gcamp_coarse, (self._iw, self._ih), interpolation=cv2.INTER_CUBIC)
        np.clip(gcamp_up, 0.0, 1.0, out=gcamp_up)
        bloom_up = cv2.resize(bloom_coarse, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)

        per_cell = self._cell_intensities[self._cell_labels]
        cell_weight = (self._dye_loading * self._cell_response_amp)[self._cell_labels]
        blended = 0.55 * per_cell + 0.45 * gcamp_up * cell_weight
        rec_field = self._compute_recovery_per_cell()[self._cell_labels]

        img_f = self._gcamp_basal_full + (182.0 * blended - 14.0 * rec_field) * self._gcamp_struct_full
        np.maximum(img_f, 3.0, out=img_f)
        near_bloom = _fast_blur(img_f, 3.6 * self.internal_scale)
        img_f = img_f * 0.83 + near_bloom * 0.21 + bloom_up * 32.0
        u8 = np.clip(img_f, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)

    def _render_mem_full(self) -> np.ndarray:
        """Full internal-resolution E-cadherin BGR image."""
        self._ensure_ecad_cached()
        return cv2.cvtColor(self._ecad_full, cv2.COLOR_GRAY2BGR)

    # ── Modular Rig Optics Hooks ──

    def _crop_tx_field(self, arr_full: np.ndarray, x0: int, y0: int,
                       fov_int: int, out_w: int, out_h: int) -> np.ndarray:
        """Crop a full internal-resolution float32 physical field with _mirror_tile support."""
        if getattr(self, "_mirror_tile", False) and (
            x0 < 0 or y0 < 0 or x0 + fov_int > self._iw or y0 + fov_int > self._ih
        ):
            crop = self._mirror_slice(arr_full, x0, y0, fov_int).copy()
        else:
            x1 = min(self._iw, x0 + fov_int)
            y1 = min(self._ih, y0 + fov_int)
            crop = arr_full[y0:y1, x0:x1].copy()
        if crop.shape[0] < fov_int or crop.shape[1] < fov_int:
            padded = np.zeros((fov_int, fov_int), dtype=np.float32)
            padded[:crop.shape[0], :crop.shape[1]] = crop
            crop = padded
        if crop.shape[0] > out_h or crop.shape[1] > out_w:
            return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
        if crop.shape[0] < out_h or crop.shape[1] < out_w:
            return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return crop

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space physical OpticalPathField for unified condenser optics."""
        x0, y0, fov_int, fov_world = self._fov_crop_bounds()
        out_w, out_h = self.viewport_width, self.viewport_height
        vp_scale = float(out_w) / float(max(fov_world, 1))
        self._update_intensities()

        use_1x = (
            fov_world == self.width
            and x0 == 0 and y0 == 0
            and out_w == self.width and out_h == self.height
        )
        if use_1x:
            opd = self._tx_opd_1x.copy()
            absorb = self._tx_abs_1x.copy()
            scatter = self._tx_scat_1x.copy()
            px_ca = self._cell_intensities[self._cell_labels_1x]
            opd += np.float32(0.055) * px_ca
        else:
            opd = self._crop_tx_field(self._tx_opd_full, x0, y0, fov_int, out_w, out_h)
            absorb = self._crop_tx_field(self._tx_abs_full, x0, y0, fov_int, out_w, out_h)
            scatter = self._crop_tx_field(self._tx_scat_full, x0, y0, fov_int, out_w, out_h)
            if getattr(self, "_mirror_tile", False) and (
                x0 < 0 or y0 < 0 or x0 + fov_int > self._iw or y0 + fov_int > self._ih
            ):
                lbl_crop = self._mirror_slice(self._cell_labels, x0, y0, fov_int)
            else:
                x1 = min(self._iw, x0 + fov_int)
                y1 = min(self._ih, y0 + fov_int)
                lbl_crop = self._cell_labels[y0:y1, x0:x1]
            if lbl_crop.shape[0] != out_h or lbl_crop.shape[1] != out_w:
                lbl_crop = cv2.resize(
                    lbl_crop.astype(np.float32), (out_w, out_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(np.int32)
            opd += np.float32(0.055) * self._cell_intensities[lbl_crop]

        return OpticalPathField(
            opd=opd,
            absorb=absorb,
            scatter=scatter,
            scale=vp_scale,
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without baked dark pedestal or noise."""
        if mode_id == 1:
            vp = self._render_gcamp_viewport().astype(np.float32)
            return np.maximum(vp - np.float32(3.0), np.float32(0.0))
        if mode_id == 2:
            vp = self._render_ecad_viewport().astype(np.float32)
            return np.maximum(vp - np.float32(3.5), np.float32(0.0))
        return super()._render_raw_fluo_channel(mode_id)

    # ── SimBase Template Hooks ──

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render clean viewport-space image for the active channel."""
        if mode in self._extra_channels:
            self._direct_viewport_flag = False
            return self._extra_channels[mode]["image"]

        self._direct_viewport_flag = True
        if mode == 1:
            return self._render_gcamp_viewport()
        elif mode == 2:
            return self._render_ecad_viewport()
        return self._render_bf_viewport()

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Bypass redundant full-world crop when _render_for_mode rendered viewport directly."""
        if (self._direct_viewport_flag
                and full.shape[0] == self.viewport_height
                and full.shape[1] == self.viewport_width):
            return full
        return super()._crop_fov(full)

    def _handle_mask(self, mask: np.ndarray) -> None:
        """Read SLM-Mode device and downsample mask to coarse PDE grid."""
        if "SLM-Mode" in self.state_devices:
            mode_dev = self.state_devices["SLM-Mode"]
            label = mode_dev.get("Label", mode_dev.get("label", "excite"))
            self._slm_mode = 1 if label == "inhibit" else 0

        if np.any(mask):
            arr = mask.astype(np.float32)
            if arr.max() > 1.5:
                arr = arr / 255.0
            arr = np.clip(arr, 0.0, 1.0)
            coarse = cv2.resize(
                arr, (self.SIM_SIZE, self.SIM_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )
            self._stim_mask = coarse
        else:
            self._stim_mask = None

    def reset(self, seed: int = None):
        super().reset(seed)
        N = self.SIM_SIZE
        self.u = np.full((N, N), -1.0, dtype=np.float64)
        self.w = np.full((N, N), -0.6, dtype=np.float64)
        if hasattr(self, "_gcamp_state"):
            self._gcamp_state[:] = 0.0
            self._cell_intensities[:] = 0.0
        if hasattr(self, "_puffs"):
            self._puffs.clear()
        self._snap_count = 0
        self._time = 0.0

    def reset_sample(self, seed: int = None):
        """ResetDevice hook — return field to rest without touching pacemakers."""
        self.u[:] = -1.0
        self.w[:] = -0.6
        if hasattr(self, "_gcamp_state"):
            self._gcamp_state[:] = 0.0
            self._cell_intensities[:] = 0.0
        if hasattr(self, "_puffs"):
            self._puffs.clear()
        if self._pacemaker_configs:
            for cfg in self._pacemaker_configs:
                cfg["accum"] = 0.0
                cfg.pop("next", None)
        else:
            self._pacemaker_accum = 0.0
            self._pacemaker_next = None
        self._time = 0.0

    # ── Ground truth helpers ──

    def get_wave_coverage(self, threshold: float = 0.0) -> float:
        """Fraction of field with active calcium signal (u > threshold)."""
        return round(float((self.u > threshold).mean()), 4)

    def get_wave_front(self, threshold: float = 0.5) -> list:
        """Get positions of wavefront pixels (leading edge of active region)."""
        active = self.u > threshold
        from scipy.ndimage import binary_erosion
        interior = binary_erosion(active)
        front = active & ~interior
        fy, fx = np.nonzero(front)
        scale = self._scale
        return [(round(float(x * scale), 1), round(float(y * scale), 1))
                for x, y in zip(fx, fy)]

    def get_ground_truth(self) -> dict:
        front = self.get_wave_front()
        return {
            "wave_coverage": self.get_wave_coverage(),
            "mean_u": round(float(self.u.mean()), 4),
            "max_u": round(float(self.u.max()), 4),
            "grid_size": self.width,
            "sim_size": self.SIM_SIZE,
            "time": round(self._time, 2),
            "slm_mode": "inhibit" if self._slm_mode == 1 else "excite",
            "n_wavefront_pixels": len(front),
        }
