"""Fast photorealistic viewport-space renderer for CelegansSim.

Synthesizes physically motivated C. elegans microscopy directly at viewport
resolution (512x512 native at 10x/20x/40x/100x) using continuous curvilinear
body coordinates (u, vn) evaluated only inside the worm's tight bounding box:

  - Mode 0 (Nomarski DIC):
      Smooth neutral-gray NGM agar background with delicate micro-grain and
      faint OP50 lawn sheen. Translucent 3D cylindrical nematode sculpted via
      directional optical-path-difference gradient d(OPD)/d(shear): bilobed
      anterior pharynx (procorpus, metacorpus, isthmus, spherical terminal
      bulb with refractive grinder), translucent granular intestine with fine
      gut granules, midbody uterus containing 4 crisp translucent oval
      developing embryos, rounded anterior nose, and fine whip-like tail.
  - Mode 1 (myo-2::GFP pharynx):
      Crisp glowing bilobed pharyngeal musculature with dark unlabelled
      central lumen and grinder notch in the spherical terminal bulb, plus
      delicate punctate autofluorescent lipofuscin gut granules co-localized
      with the DIC intestine, soft widefield PSF bloom, and sCMOS noise.
  - Mode 2 (myo-3::mCherry body-wall muscle):
      Dorsal and ventral longitudinal body-wall muscle strips composed of
      elongated interlocking diamond/spindle mononucleate muscle cells with
      subtle oblique inter-cell clefts, longitudinal-oblique sarcomeric
      myofibril striations, and a clear dark unlabelled central cavity.
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.pipeline.image_utils import vignette_map


# ── Fast optical helpers ─────────────────────────────────────────────────


def fast_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur using power-of-two downsampling for large sigmas."""
    if sigma <= 0.3:
        return img
    if sigma < 4.0:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(np.log2(sigma / 2.0))
    while k > 1 and (w // k < 8 or h // k < 8):
        k >>= 1
    if k <= 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    sw, sh = max(4, w // k), max(4, h // k)
    small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _smoothstep(edge0: np.ndarray | float, edge1: np.ndarray | float,
                x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / np.maximum(np.abs(edge1 - edge0), 1e-6)
                * np.sign(edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smax(a: np.ndarray, b: np.ndarray, k: float = 0.06) -> np.ndarray:
    """Smooth maximum (soft union) of two float32 arrays."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * h + a * (1.0 - h) + k * h * (1.0 - h)


def radius_profile_norm(u: np.ndarray) -> np.ndarray:
    """Normalized half-width profile R(u) / (worm_width / 2) for u in [0, 1].

    Adult C. elegans hermaphrodite silhouette:
      - Gently rounded anterior nose tip (blunt hemispherical cap at u=0)
      - Smooth cylindrical/fusiform midbody (fullest near uterus u~0.48)
      - Gradual posterior taper transitioning into a delicate whip-like tail
    """
    u = np.clip(u, 0.0, 1.0)
    r = np.ones_like(u, dtype=np.float32)

    # Anterior rounded nose & gentle head expansion (u in [0, 0.22])
    head = u < 0.22
    if np.any(head):
        th = u[head] / 0.22
        # Rounded nose cap: steep rise near u=0 so anterior tip is blunt/rounded
        cap = np.sqrt(np.clip(th / 0.055, 0.0, 1.0))
        taper = 0.36 + 0.62 * np.sin(0.5 * np.pi * np.power(th, 0.85))
        r[head] = cap * taper

    # Gently fusiform midbody around uterus/vulva (u in [0.22, 0.68])
    mid = (u >= 0.22) & (u < 0.68)
    if np.any(mid):
        tm = (u[mid] - 0.22) / 0.46
        r[mid] = 0.98 + 0.08 * np.sin(np.pi * tm)

    # Posterior taper + delicate whip-like tail spike (u in [0.68, 1.0])
    tail = u >= 0.68
    if np.any(tail):
        tt = (u[tail] - 0.68) / 0.32
        r_body = 0.98 * np.power(np.clip(1.0 - tt, 0.0, 1.0), 1.38)
        spike_mask = tt > 0.56
        if np.any(spike_mask):
            ts = (tt[spike_mask] - 0.56) / 0.44
            r_body[spike_mask] *= (1.0 - 0.38 * (ts ** 1.15))
        r[tail] = r_body

    return np.clip(r, 0.0, 1.10).astype(np.float32)


def pharynx_radius_norm(u: np.ndarray) -> np.ndarray:
    """Bilobed C. elegans pharynx half-width as fraction of local body radius.

    Constructed as a smooth union of true anatomical lobes (no pointy artifacts):
      - Procorpus (anterior muscular cylinder): 0.020 - 0.105
      - Metacorpus (oval median bulb):          centered at u=0.114 (peak ~0.57)
      - Isthmus (narrow slender neck):          0.125 - 0.180 (min  ~0.20)
      - Terminal bulb (true spherical bulb):    centered at u=0.197 (peak ~0.72)
    """
    u = np.asarray(u, dtype=np.float32)
    r = np.zeros_like(u, dtype=np.float32)
    mask = (u >= 0.012) & (u <= 0.226)
    if not np.any(mask):
        return r

    um = u[mask]

    # 1. Procorpus: slender rounded anterior muscular tube
    r_pc = (
        0.34
        * np.sqrt(np.clip((um - 0.012) / 0.018, 0.0, 1.0))
        * _smoothstep(0.116, 0.094, um)
    )

    # 2. Metacorpus (oval median bulb): true elliptical profile centered at u=0.114
    dm = (um - 0.114) / 0.024
    r_mc = 0.57 * np.sqrt(np.clip(1.0 - dm * dm, 0.0, 1.0))

    # 3. Isthmus: narrow muscular neck connecting median and terminal bulbs
    r_is = 0.20 * _smoothstep(0.118, 0.136, um) * _smoothstep(0.194, 0.178, um)

    # 4. Terminal bulb: true plump spherical/pear-shaped posterior bulb at u=0.197
    dt = (um - 0.197) / 0.0245
    r_tb = 0.72 * np.sqrt(np.clip(1.0 - dt * dt, 0.0, 1.0))

    # Smooth union preserves crisp circular contours at both bulbs
    r_val = _smax(r_pc, r_mc, k=0.045)
    r_val = _smax(r_val, r_is, k=0.035)
    r_val = _smax(r_val, r_tb, k=0.040)

    r[mask] = np.clip(r_val, 0.0, 0.78)
    return r


def _make_periodic_noise(rng: np.random.Generator, size: int,
                         sigma_px: float) -> np.ndarray:
    """Create a seamless periodic Gaussian-filtered 2D float32 noise tile."""
    raw = rng.standard_normal((size, size), dtype=np.float32)
    if sigma_px <= 0.2:
        return raw
    fy = np.fft.fftfreq(size)[:, None].astype(np.float32)
    fx = np.fft.rfftfreq(size)[None, :].astype(np.float32)
    r2 = fx * fx + fy * fy
    filt = np.exp(-2.0 * (np.pi ** 2) * (sigma_px ** 2) * r2)
    spec = np.fft.rfft2(raw) * filt
    out = np.fft.irfft2(spec, s=(size, size)).astype(np.float32)
    std = float(out.std())
    if std > 1e-6:
        out *= (1.0 / std)
    return out


class CelegansRenderer:
    """Stateful fast viewport-space renderer with cached tiles and body atlases."""

    BG_MEAN = 142.0
    ATLAS_U = 512
    ATLAS_V = 64

    def __init__(self, seed: int = 42):
        self._seed = int(seed)
        rng = np.random.default_rng(self._seed + 31415)

        # ── Seamless 512x512 NGM agar DIC & physical optical field tiles ──
        self._tile_size = 512
        (
            self._agar_tile,
            self._agar_opd_tile,
            self._agar_abs_tile,
            self._agar_scat_tile,
        ) = self._build_agar_tiles(rng)

        # ── Deterministic embryos in midbody uterus (progressive stages) ──
        # 4 crisp translucent oval developing embryos packed end-to-end (u in 0.43..0.64)
        base_u = np.array([0.442, 0.502, 0.562, 0.620], dtype=np.float32)
        base_v = np.array([-0.05, 0.06, -0.05, 0.05], dtype=np.float32)
        stages = [2, 4, 12, 20]  # 2-cell, 4-cell, morula, comma/multicellular
        self._embryos = []
        for k in range(len(base_u)):
            eu = float(base_u[k] + rng.uniform(-0.004, 0.004))
            ev = float(base_v[k] + rng.uniform(-0.022, 0.022))
            au = float(rng.uniform(0.0275, 0.0305))
            bv = float(rng.uniform(0.41, 0.46))
            tilt = float(rng.uniform(-0.14, 0.14))
            self._embryos.append((eu, ev, au, bv, tilt, stages[k]))

        # ── Precomputed body-space anatomical atlases (ATLAS_V x ATLAS_U) ──
        self._gut_opd_atlas, self._gfp_gut_atlas, self._gut_absorb_atlas = (
            self._build_body_atlases(rng)
        )
        # Precomputed pan-neuronal GFP soma/commissure/nerve-ring atlas
        self._neuron_atlas = self._build_neuron_atlas(rng)

        # ── Per-cell body-wall muscle expression heterogeneity ──
        self._n_muscle_cells = 16
        self._muscle_expr_d = np.clip(
            rng.normal(1.0, 0.16, self._n_muscle_cells + 4), 0.66, 1.32
        ).astype(np.float32)
        self._muscle_expr_v = np.clip(
            rng.normal(1.0, 0.16, self._n_muscle_cells + 4), 0.66, 1.32
        ).astype(np.float32)
        self._muscle_expr_d2 = np.clip(
            rng.normal(0.95, 0.15, self._n_muscle_cells + 4), 0.64, 1.26
        ).astype(np.float32)
        self._muscle_expr_v2 = np.clip(
            rng.normal(0.95, 0.15, self._n_muscle_cells + 4), 0.64, 1.26
        ).astype(np.float32)

        # ── Fast sensor-noise pool ──
        self._noise_pool = rng.standard_normal((512, 512), dtype=np.float32)
        self._frame_rng = np.random.default_rng(self._seed + 9001)

    def reset_rng(self, seed: int | None = None):
        if seed is not None:
            self._seed = int(seed)
        self._frame_rng = np.random.default_rng(self._seed + 9001)

    def _build_agar_tiles(
        self, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Synthesize seamless NGM agar DIC tile + cached physical (OPD, absorb, scatter) tiles."""
        sz = self._tile_size
        # Broad smooth translucent OP50 bacterial lawn patches (gentle organic mottling)
        lawn_macro = _make_periodic_noise(rng, sz, sigma_px=48.0)
        lawn_patch = np.clip((lawn_macro + 0.35) * 0.65, 0.0, 1.0)
        lawn_opd = (
            lawn_patch * 1.45
            + _make_periodic_noise(rng, sz, sigma_px=14.0) * (0.42 + 0.58 * lawn_patch) * 0.55
            + _make_periodic_noise(rng, sz, sigma_px=4.2) * (0.35 + 0.65 * lawn_patch) * 0.32
        )
        # Convert OP50 lawn thickness relief to subtle Nomarski DIC shear contrast
        gx_l = cv2.Sobel(lawn_opd.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy_l = cv2.Sobel(lawn_opd.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3) * 0.125
        lawn_dic = (gx_l + gy_l) * 22.0

        # Delicate agar micro-grain + faint OP50 optical absorption
        micro = _make_periodic_noise(rng, sz, sigma_px=1.05) * 0.72
        tile = np.full((sz, sz), self.BG_MEAN, dtype=np.float32)
        tile += lawn_dic - lawn_patch * 3.4 + micro

        # Subtle out-of-focus microscopic agar / OP50 specks with tiny DIC dipoles
        opd_specks = np.zeros((sz, sz), dtype=np.float32)
        for _ in range(14):
            sx = int(rng.integers(4, sz - 4))
            sy = int(rng.integers(4, sz - 4))
            sr = int(rng.integers(1, 3))
            amp = float(rng.uniform(1.6, 4.2))
            cv2.circle(opd_specks, (sx, sy), sr, amp, -1, cv2.LINE_AA)
        opd_specks = cv2.GaussianBlur(opd_specks, (0, 0), 1.3)
        gx = cv2.Sobel(opd_specks, cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy = cv2.Sobel(opd_specks, cv2.CV_32F, 0, 1, ksize=3) * 0.125
        tile += (gx + gy) * 1.45

        dic_tile = np.clip(tile, 20.0, 240.0).astype(np.float32)

        # Physical NGM agar / OP50 lawn OPD, absorption, and scatter tiles (zero per-frame FFTs!)
        opd_tile = (
            (lawn_opd - float(lawn_opd.mean())) * 0.044
            + micro * 0.0045
            + opd_specks * 0.014
        ).astype(np.float32)
        abs_tile = np.clip(lawn_patch * 0.032 + opd_specks * 0.008, 0.0, 0.25).astype(np.float32)
        scat_tile = np.clip(opd_specks * 0.035 + lawn_patch * 0.015, 0.0, 0.35).astype(np.float32)
        return dic_tile, opd_tile, abs_tile, scat_tile

    def _build_agar_tile(self, rng: np.random.Generator) -> np.ndarray:
        """Synthesize realistic NGM agar DIC background with subtle OP50 bacterial lawn patches."""
        return self._build_agar_tiles(rng)[0]

    def _build_body_atlases(
        self, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build deterministic body-space atlases (ATLAS_V x ATLAS_U)."""
        H, W = self.ATLAS_V, self.ATLAS_U
        uu = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
        vv = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]

        gut_opd = np.zeros((H, W), dtype=np.float32)
        gfp_gut = np.zeros((H, W), dtype=np.float32)
        gut_abs = np.zeros((H, W), dtype=np.float32)

        # Embryo mask in atlas coords + progressive blastomere detail inside eggshells
        embryo_mask = np.zeros((H, W), dtype=np.float32)
        embryo_rim = np.zeros((H, W), dtype=np.float32)
        for eu, ev, au, bv, tilt, stage in self._embryos:
            du = (uu - eu) / au
            dv = (vv - ev) / bv
            ct, st = np.cos(tilt), np.sin(tilt)
            xr = du * ct - dv * st
            yr = du * st + dv * ct
            d2 = xr * xr + yr * yr
            emask_i = np.clip((1.02 - d2) / 0.18, 0.0, 1.0)
            embryo_mask = np.maximum(embryo_mask, emask_i)
            embryo_rim = np.maximum(
                embryo_rim, np.exp(-0.5 * ((np.sqrt(np.maximum(d2, 0.0)) - 0.96) / 0.085) ** 2)
            )
            # Progressive developmental stage internal blastomeres (in local egg coords)
            if stage == 2:
                # 2-cell stage: slightly asymmetric AB (anterior) & P1 (posterior) blastomeres
                for bx, by, br in [(-0.36, 0.02, 0.50), (0.40, -0.02, 0.44)]:
                    bd2 = ((xr - bx) / br) ** 2 + ((yr - by) / (br * 1.15)) ** 2
                    gut_opd += 0.12 * np.sqrt(np.clip(1.0 - bd2, 0.0, 1.0)) * emask_i
            elif stage == 4:
                # 4-cell diamond stage (ABa, ABp, EMS, P2)
                for bx, by, br in [(-0.44, 0.0, 0.38), (0.02, -0.34, 0.36), (0.04, 0.34, 0.36), (0.46, 0.0, 0.35)]:
                    bd2 = ((xr - bx) / br) ** 2 + ((yr - by) / br) ** 2
                    gut_opd += 0.10 * np.sqrt(np.clip(1.0 - bd2, 0.0, 1.0)) * emask_i
            else:
                # Multicellular morula / early comma stage: packed tiny refractive blastomeres
                n_bl = stage
                for _ in range(n_bl):
                    bx = float(rng.uniform(-0.62, 0.62))
                    by = float(rng.uniform(-0.55, 0.55))
                    if bx * bx + by * by > 0.72:
                        continue
                    br = float(rng.uniform(0.18, 0.28))
                    bd2 = ((xr - bx) / br) ** 2 + ((yr - by) / br) ** 2
                    gut_opd += 0.075 * np.exp(-0.8 * bd2) * emask_i

        # Intestinal envelope (u in [0.222, 0.87], |vn| < 0.76)
        gut_u_win = (
            _smoothstep(0.216, 0.244, uu) * _smoothstep(0.895, 0.825, uu)
        )
        lumen_v = 0.08 * np.sin(2.0 * np.pi * uu * 4.0 + 0.5)
        gut_v_win = _smoothstep(0.78, 0.48, np.abs(vv - lumen_v * 0.4))
        gut_env = gut_u_win * gut_v_win * (1.0 - 0.92 * embryo_mask)

        # Fine sandy cytoplasmic micro-granularity inside intestine (matches DIC reference)
        fine_noise = rng.standard_normal((H, W), dtype=np.float32)
        fine_noise = cv2.GaussianBlur(fine_noise, (0, 0), 0.58)
        fine_noise /= max(1e-5, float(fine_noise.std()))
        gut_opd += fine_noise * 0.072 * gut_env

        # Subtle delicate blastomere micro-granularity inside embryos
        blast_noise = rng.standard_normal((H, W), dtype=np.float32)
        blast_noise = cv2.GaussianBlur(blast_noise, (0, 0), 1.1)
        blast_noise /= max(1e-5, float(blast_noise.std()))
        gut_opd += blast_noise * 0.026 * embryo_mask

        # Subtle intestinal lumen groove along gut midline + paired wall folds
        lumen_groove = np.exp(-0.5 * ((vv - lumen_v) / 0.075) ** 2)
        lumen_wall = np.exp(-0.5 * ((np.abs(vv - lumen_v) - 0.14) / 0.055) ** 2)
        gut_opd += (-0.068 * lumen_groove + 0.036 * lumen_wall) * gut_u_win * (1.0 - embryo_mask)

        # Reflexed translucent gonad arms flanking uterus (germ-line nuclei rows)
        for g_u0, g_u1, g_v in [(0.26, 0.415, 0.34), (0.655, 0.795, -0.30)]:
            n_germ = 16
            for gk in range(n_germ):
                gu_g = g_u0 + (g_u1 - g_u0) * (gk + 0.5) / n_germ + float(rng.uniform(-0.003, 0.003))
                gv_g = g_v + float(rng.uniform(-0.14, 0.14))
                gd2 = ((uu - gu_g) / 0.0068) ** 2 + ((vv - gv_g) / 0.12) ** 2
                gut_opd += 0.068 * np.exp(-0.7 * gd2) * (1.0 - embryo_mask)

        # Subtle transverse intestinal cell-pair junctions (~10 rings)
        cell_junc = np.exp(-0.5 * (np.sin(np.pi * (uu - 0.22) / 0.062) / 0.13) ** 2)
        gut_opd -= 0.028 * cell_junc * gut_env

        # Very delicate diffuse intestinal autofluorescence in GFP (~5-8 ADU)
        # Embryos cast a subtle faint dark silhouette in autofluorescence just like real C. elegans
        gfp_gut += 6.5 * gut_env + 3.2 * embryo_rim * gut_u_win

        # Co-localized dense fine refractive & autofluorescent gut granules (LROs)
        n_granules = 920
        g_u = rng.uniform(0.225, 0.855, n_granules)
        g_v = np.clip(rng.normal(0.0, 0.36, n_granules), -0.72, 0.72)
        n_clumps = 44
        clump_u = rng.uniform(0.235, 0.835, n_clumps)
        clump_v = rng.uniform(-0.36, 0.36, n_clumps)
        for k in range(n_granules):
            if k < n_granules // 2:
                ci = k % n_clumps
                gu = float(np.clip(clump_u[ci] + rng.normal(0.0, 0.012), 0.224, 0.86))
                gv = float(np.clip(clump_v[ci] + rng.normal(0.0, 0.14), -0.70, 0.70))
            else:
                gu, gv = float(g_u[k]), float(g_v[k])

            ix = int(round(gu * (W - 1)))
            iy = int(round((gv * 0.5 + 0.5) * (H - 1)))
            if embryo_mask[iy, ix] > 0.22:
                continue

            # Ultra-fine crisp refractive birefringent gut granules (sandy DIC texture)
            ry = float(rng.uniform(0.55, 1.18))
            rx = ry * 1.48
            x0, x1 = max(0, int(ix - 3 * rx)), min(W, int(ix + 3 * rx) + 1)
            y0, y1 = max(0, int(iy - 3 * ry)), min(H, int(iy + 3 * ry) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            dx = (np.arange(x0, x1, dtype=np.float32) - ix) / rx
            dy = (np.arange(y0, y1, dtype=np.float32) - iy) / ry
            g_blob = np.exp(-0.5 * (dx[None, :] ** 2 + dy[:, None] ** 2))

            sign = 1.0 if rng.random() < 0.72 else -0.70
            opd_amp = float(rng.uniform(0.085, 0.22)) * sign
            gut_opd[y0:y1, x0:x1] += g_blob * opd_amp
            if sign > 0:
                gut_abs[y0:y1, x0:x1] += g_blob * float(rng.uniform(0.032, 0.095))

            # ~32% of granules emit fine delicate lipofuscin autofluorescence in GFP
            if rng.random() < 0.32:
                gfp_amp = float(rng.uniform(16.0, 48.0))
                gfp_gut[y0:y1, x0:x1] += g_blob * gfp_amp

        # Delicate somatic cytoplasmic micro-texture for DIC
        soma_noise = rng.standard_normal((H, W), dtype=np.float32)
        soma_noise = cv2.GaussianBlur(soma_noise, (0, 0), 0.85)
        soma_noise /= max(1e-5, float(soma_noise.std()))
        soma_mask = _smoothstep(0.92, 0.68, np.abs(vv)) * (1.0 - gut_env) * (1.0 - embryo_mask)
        gut_opd += soma_noise * 0.028 * soma_mask

        gfp_gut = np.clip(gfp_gut, 0.0, 82.0)
        gut_abs = np.clip(gut_abs, 0.0, 0.44)

        return gut_opd, gfp_gut, gut_abs

    def _build_neuron_atlas(self, rng: np.random.Generator) -> np.ndarray:
        """Build deterministic body-space pan-neuronal GFP atlas (ATLAS_V x ATLAS_U):
        nerve-ring soma cluster + amphid sensory dendrites + ventral nerve cord +
        circumferential commissures + faint dorsal cord + tail ganglion neurons."""
        H, W = self.ATLAS_V, self.ATLAS_U
        uu = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
        vv = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
        neu = np.zeros((H, W), dtype=np.float32)

        def _add_soma(u0: float, v0: float, ru: float, rv: float, amp: float):
            d2 = ((uu - u0) / ru) ** 2 + ((vv - v0) / rv) ** 2
            neu[:] = np.maximum(neu, np.float32(amp) * np.exp(-np.float32(0.5) * (d2 ** np.float32(1.35))))

        # 1. Anterior amphid sensory dendrites reaching from nerve ring to nose tip
        dend_u = _smoothstep(0.008, 0.025, uu) * _smoothstep(0.185, 0.155, uu)
        for v_off, amp_d in [(-0.26, 78.0), (0.24, 72.0), (-0.08, 52.0), (0.10, 48.0)]:
            wob = 0.05 * np.sin(uu * 48.0 + v_off * 12.0)
            line_d = np.exp(-0.5 * ((vv - (v_off + wob)) / 0.048) ** 2) * dend_u
            neu[:] = np.maximum(neu, np.float32(amp_d) * line_d)
        # Pair of crisp anterior amphid/labial sensory neuron somata near u~0.09-0.11
        _add_soma(0.088, -0.18, 0.009, 0.14, 175.0)
        _add_soma(0.105, 0.22, 0.008, 0.13, 155.0)

        # 2. Bright glowing nerve-ring soma cluster in the head (u ~ 0.148..0.212)
        # Dense ganglionic cluster of ~20 bright oval somata + nerve-ring neuropil band
        ring_band = np.exp(-0.5 * (((uu - 0.168) / 0.011) ** 2)) * _smoothstep(0.78, 0.45, np.abs(vv))
        neu[:] = np.maximum(neu, np.float32(115.0) * ring_band)
        for _ in range(22):
            su = float(rng.uniform(0.146, 0.214))
            sv = float(rng.uniform(-0.56, 0.56))
            ru = float(rng.uniform(0.0065, 0.0115))
            rv = float(rng.uniform(0.10, 0.18))
            amp = float(rng.uniform(155.0, 245.0))
            _add_soma(su, sv, ru, rv, amp)

        # 3. Delicate bright Ventral Nerve Cord (VNC) from nerve ring -> tail ganglion
        vnc_v = -0.68 + 0.04 * np.sin(uu * 24.0 + 0.8)
        vnc_u = _smoothstep(0.175, 0.205, uu) * _smoothstep(0.955, 0.895, uu)
        vnc_line = np.exp(-0.5 * ((vv - vnc_v) / 0.052) ** 2) * vnc_u
        vnc_mod = 0.78 + 0.30 * np.sin(uu * 95.0 + 1.2)
        neu[:] = np.maximum(neu, np.float32(168.0) * vnc_line * vnc_mod)

        # Beaded ventral motor-neuron somata along VNC
        for su in np.linspace(0.24, 0.85, 18):
            su_j = float(su + rng.uniform(-0.010, 0.010))
            sv_j = float(-0.68 + 0.04 * np.sin(su_j * 24.0 + 0.8) + rng.uniform(-0.04, 0.04))
            _add_soma(su_j, sv_j, 0.0055, 0.085, float(rng.uniform(150.0, 215.0)))

        # 4. Very faint Dorsal Nerve Cord (DNC)
        dnc_v = 0.72 + 0.03 * np.sin(uu * 18.0)
        dnc_u = _smoothstep(0.19, 0.24, uu) * _smoothstep(0.90, 0.82, uu)
        dnc_line = np.exp(-0.5 * ((vv - dnc_v) / 0.045) ** 2) * dnc_u
        neu[:] = np.maximum(neu, np.float32(48.0) * dnc_line)

        # 5. Delicate circumferential commissures arcing from VNC -> DNC across body
        n_comm = 10
        comm_us = np.linspace(0.28, 0.80, n_comm) + rng.uniform(-0.022, 0.022, n_comm)
        for cu in comm_us:
            bow = float(rng.uniform(-0.022, 0.022))
            u_arc = float(cu) + bow * np.sin(np.pi * (vv + 0.7) / 1.45) + 0.006 * vv
            in_v = _smoothstep(-0.74, -0.64, vv) * _smoothstep(0.76, 0.66, vv)
            c_line = np.exp(-0.5 * ((uu - u_arc) / 0.0018) ** 2) * in_v
            neu[:] = np.maximum(neu, np.float32(rng.uniform(34.0, 56.0)) * c_line)

        # 6. Tail ganglion neurons (pre-anal / lumbar ganglia at u ~ 0.84..0.93) + tail neurite
        for tu, tv, amp in [
            (0.848, -0.24, 215.0),
            (0.868, 0.16, 235.0),
            (0.888, -0.06, 195.0),
            (0.914, 0.04, 155.0),
        ]:
            _add_soma(tu, tv, 0.0095, 0.18, amp)
        tail_neur = (
            np.exp(-0.5 * (vv / 0.06) ** 2)
            * _smoothstep(0.87, 0.90, uu)
            * _smoothstep(0.985, 0.935, uu)
        )
        neu[:] = np.maximum(neu, np.float32(95.0) * tail_neur)

        return np.clip(neu, 0.0, 255.0).astype(np.float32)

    def _sample_tile(self, tile: np.ndarray, x0: float, y0: float, scale: float,
                     out_w: int, out_h: int) -> np.ndarray:
        """Sample any seamless periodic 512x512 tile at exact viewport coordinates."""
        sz = self._tile_size
        if abs(scale - 1.0) < 1e-4:
            ix0 = int(round(x0)) % sz
            iy0 = int(round(y0)) % sz
            if out_w == sz and out_h == sz:
                return np.roll(tile, (-iy0, -ix0), axis=(0, 1))
            ys = (np.arange(out_h) + iy0) % sz
            xs = (np.arange(out_w) + ix0) % sz
            return tile[np.ix_(ys, xs)].copy()

        vx = np.arange(out_w, dtype=np.float32)
        vy = np.arange(out_h, dtype=np.float32)
        map_x = np.broadcast_to(((x0 + vx / scale) % sz)[None, :], (out_h, out_w))
        map_y = np.broadcast_to(((y0 + vy / scale) % sz)[:, None], (out_h, out_w))
        return cv2.remap(
            tile,
            np.ascontiguousarray(map_x),
            np.ascontiguousarray(map_y),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )

    def _sample_agar_bg(self, x0: float, y0: float, scale: float,
                        out_w: int, out_h: int) -> np.ndarray:
        """Sample the seamless NGM agar background at exact viewport coordinates."""
        return self._sample_tile(self._agar_tile, x0, y0, scale, out_w, out_h)

    def _compute_viewport_transform(
        self,
        width: int,
        height: int,
        viewport_width: int,
        viewport_height: int,
        camera_offset: np.ndarray,
        drift: np.ndarray,
        objective: int,
        fov_map: dict,
    ) -> tuple[float, float, float, int]:
        """Match SimBase._crop_fov geometry exactly."""
        fov_world = fov_map.get(objective, min(512, width))
        cx_world = float(camera_offset[0] + drift[0]) + viewport_width * 0.5
        cy_world = float(camera_offset[1] + drift[1]) + viewport_height * 0.5
        half = fov_world * 0.5
        x0 = max(0.0, min(cx_world - half, float(width - fov_world)))
        y0 = max(0.0, min(cy_world - half, float(height - fov_world)))
        scale = float(viewport_width) / float(fov_world)
        return x0, y0, scale, fov_world

    def _project_worm_bbox(
        self,
        body_world: np.ndarray,
        worm_width: float,
        x0: float,
        y0: float,
        scale: float,
        out_w: int,
        out_h: int,
        pad_px: float = 4.0,
    ):
        """Project active pixels inside the worm's tight viewport bounding box
        into continuous curvilinear body coordinates (u, v, vn, R_vp).
        """
        pts = np.empty_like(body_world, dtype=np.float32)
        pts[:, 0] = (body_world[:, 0] - x0) * scale
        pts[:, 1] = (body_world[:, 1] - y0) * scale

        n = len(pts)
        if n < 2:
            return None

        half_w_vp = (worm_width * 0.5) * scale
        margin = half_w_vp * 1.15 + pad_px + 3.0

        bx0 = int(np.floor(pts[:, 0].min() - margin))
        by0 = int(np.floor(pts[:, 1].min() - margin))
        bx1 = int(np.ceil(pts[:, 0].max() + margin)) + 1
        by1 = int(np.ceil(pts[:, 1].max() + margin)) + 1

        bx0 = max(0, bx0)
        by0 = max(0, by0)
        bx1 = min(out_w, bx1)
        by1 = min(out_h, by1)
        if bx1 <= bx0 + 1 or by1 <= by0 + 1:
            return None

        bw = bx1 - bx0
        bh = by1 - by0

        p_loc = pts.copy()
        p_loc[:, 0] -= bx0
        p_loc[:, 1] -= by0

        seg = p_loc[1:] - p_loc[:-1]
        seg_len2 = np.maximum(np.sum(seg * seg, axis=1), 1e-6)
        seg_len = np.sqrt(seg_len2)
        cum = np.concatenate([[0.0], np.cumsum(seg_len)]).astype(np.float32)
        total_len = max(float(cum[-1]), 1e-4)
        u_vert = cum / total_len

        tang = np.zeros_like(p_loc)
        tang[0] = p_loc[1] - p_loc[0]
        tang[-1] = p_loc[-1] - p_loc[-2]
        tang[1:-1] = p_loc[2:] - p_loc[:-2]
        t_norm = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
        tang /= t_norm
        norm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

        r_vert = radius_profile_norm(u_vert) * half_w_vp + pad_px
        left = p_loc + norm * r_vert[:, None]
        right = p_loc - norm * r_vert[:, None]
        poly = np.vstack([left, right[::-1]]).astype(np.int32)

        roi_mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(roi_mask, [poly], 255)
        cv2.circle(roi_mask, (int(round(p_loc[0, 0])), int(round(p_loc[0, 1]))),
                   max(2, int(np.ceil(pad_px + 2.5))), 255, -1)
        cv2.circle(roi_mask, (int(round(p_loc[-1, 0])), int(round(p_loc[-1, 1]))),
                   max(2, int(np.ceil(pad_px + 1.5))), 255, -1)

        py, px = np.nonzero(roi_mask)
        if py.size == 0:
            return None

        px_f = px.astype(np.float32)
        py_f = py.astype(np.float32)

        # Two-stage exact continuous projection onto centerline segments
        n_seg = n - 1
        stride = max(1, n // 18)
        coarse_idx = np.arange(0, n, stride, dtype=np.int32)
        c_pts = p_loc[coarse_idx]
        d2_c = (
            (px_f[:, None] - c_pts[None, :, 0]) ** 2
            + (py_f[:, None] - c_pts[None, :, 1]) ** 2
        )
        best_c = coarse_idx[np.argmin(d2_c, axis=1)]

        half_win = stride + 1
        offsets = np.arange(-half_win, half_win + 1, dtype=np.int32)
        cand_seg = np.clip(best_c[:, None] + offsets[None, :], 0, n_seg - 1)

        A = p_loc[cand_seg]
        AB = seg[cand_seg]
        inv_l2 = (1.0 / seg_len2)[cand_seg]

        ap_x = px_f[:, None] - A[:, :, 0]
        ap_y = py_f[:, None] - A[:, :, 1]
        t_cand = np.clip((ap_x * AB[:, :, 0] + ap_y * AB[:, :, 1]) * inv_l2, 0.0, 1.0)

        dx_cand = ap_x - t_cand * AB[:, :, 0]
        dy_cand = ap_y - t_cand * AB[:, :, 1]
        d2_cand = dx_cand * dx_cand + dy_cand * dy_cand

        best_w = np.argmin(d2_cand, axis=1)
        row_idx = np.arange(px_f.size)
        s_idx = cand_seg[row_idx, best_w]
        t_best = t_cand[row_idx, best_w]
        dx_best = dx_cand[row_idx, best_w]
        dy_best = dy_cand[row_idx, best_w]

        u = u_vert[s_idx] + t_best * (u_vert[s_idx + 1] - u_vert[s_idx])

        nx = norm[s_idx, 0] * (1.0 - t_best) + norm[s_idx + 1, 0] * t_best
        ny = norm[s_idx, 1] * (1.0 - t_best) + norm[s_idx + 1, 1] * t_best
        n_inv = 1.0 / np.maximum(np.hypot(nx, ny), 1e-6)
        nx *= n_inv
        ny *= n_inv

        dist = np.hypot(dx_best, dy_best)
        signed_lat = dx_best * nx + dy_best * ny
        v = np.where(signed_lat >= 0.0, dist, -dist)

        R_vp = radius_profile_norm(u) * half_w_vp
        vn = v / np.maximum(R_vp, 0.35)

        return {
            "bbox": (bx0, by0, bx1, by1, bw, bh),
            "px": px,
            "py": py,
            "u": u,
            "v": v,
            "vn": vn,
            "R_vp": R_vp,
            "scale": scale,
            "half_w_vp": half_w_vp,
        }

    def _sample_atlas(self, atlas: np.ndarray, u: np.ndarray,
                      vn: np.ndarray) -> np.ndarray:
        """Fast vectorized bilinear lookup into a (ATLAS_V x ATLAS_U) body atlas."""
        H, W = atlas.shape
        fx = np.clip(u * (W - 1), 0.0, W - 1.001)
        fy = np.clip((vn * 0.5 + 0.5) * (H - 1), 0.0, H - 1.001)
        x0 = fx.astype(np.int32)
        y0 = fy.astype(np.int32)
        tx = fx - x0
        ty = fy - y0
        v00 = atlas[y0, x0]
        v01 = atlas[y0, x0 + 1]
        v10 = atlas[y0 + 1, x0]
        v11 = atlas[y0 + 1, x0 + 1]
        return (
            (v00 * (1.0 - tx) + v01 * tx) * (1.0 - ty)
            + (v10 * (1.0 - tx) + v11 * tx) * ty
        )

    def _paste_with_roi_bloom(
        self,
        roi: np.ndarray,
        bbox: tuple[int, int, int, int, int, int],
        out_w: int,
        out_h: int,
        sigma_near: float,
        w_near: float,
        sigma_far: float,
        w_far: float,
    ) -> np.ndarray:
        """Paste ROI onto a clean canvas and compute widefield bloom ONLY in
        a tight padded sub-window around the worm (3x faster than full-frame blur)."""
        bx0, by0, bx1, by1, _bw, _bh = bbox
        canvas = np.zeros((out_h, out_w), dtype=np.float32)
        canvas[by0:by1, bx0:bx1] = roi

        pad = int(np.ceil(sigma_far * 3.0)) + 2
        px0 = max(0, bx0 - pad)
        py0 = max(0, by0 - pad)
        px1 = min(out_w, bx1 + pad)
        py1 = min(out_h, by1 + pad)

        sub = canvas[py0:py1, px0:px1]
        glow_n = fast_blur(sub, sigma_near)
        glow_f = fast_blur(sub, sigma_far)
        canvas[py0:py1, px0:px1] = np.clip(sub + w_near * glow_n + w_far * glow_f, 0.0, 255.0)
        return canvas

    # ── Physical Optical Path Fields (Unified Transmitted Optics) ────────

    def _compute_worm_optical_fields(
        self, proj: dict, pump_open: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute per-pixel anatomical (opd, absorb, scatter) inside the worm ROI."""
        u, vn, R_vp = proj["u"], proj["vn"], proj["R_vp"]
        half_w_vp = proj["half_w_vp"]
        po = float(np.clip(pump_open, 0.0, 1.0))

        abs_vn = np.abs(vn)
        aa = 0.85 / np.maximum(R_vp, 1.0)
        inside = _smoothstep(1.0 + aa, 1.0 - aa, abs_vn)
        tail_vis = np.clip(R_vp / 0.42, 0.0, 1.0)
        inside *= tail_vis

        # ── 1. Cylindrical translucent 3D body OPD dome + glassy double-layer cuticle ──
        dome = np.sqrt(np.clip(1.0 - np.minimum(abs_vn, 1.0) ** 2, 0.0, 1.0))
        cuticle = (
            0.19 * np.exp(-0.5 * ((abs_vn - 0.945) / 0.042) ** 2)
            - 0.06 * np.exp(-0.5 * ((abs_vn - 0.86) / 0.045) ** 2)
        )
        annul = 0.016 * np.sin(2.0 * np.pi * u * 180.0) * (abs_vn ** 2)

        r_rel = R_vp / max(half_w_vp, 1.0)
        opd_pix = (1.16 * dome + cuticle + annul) * (0.28 + 0.72 * r_rel) * inside
        absorb_pix = (0.04 * np.exp(-0.5 * ((abs_vn - 0.95) / 0.045) ** 2)) * inside
        scatter_pix = (np.maximum(cuticle, 0.0) * 3.8 + 0.08 * dome) * inside

        # ── 2. Bilobed Anterior Pharynx (muscular striations + pumping metacorpus & grinder) ──
        r_ph = pharynx_radius_norm(u)
        in_ph = (r_ph > 0.02) & (abs_vn < r_ph + 0.12)
        if np.any(in_ph):
            u_p = u[in_ph]
            vn_p = vn[in_ph]
            r_p = r_ph[in_ph]
            rn_p = np.abs(vn_p) / np.maximum(r_p, 1e-4)
            ph_mask = _smoothstep(1.08, 0.88, rn_p)
            ph_dome = np.sqrt(np.clip(1.0 - np.minimum(rn_p, 1.0) ** 2, 0.0, 1.0))
            ph_rim = 0.065 * np.exp(-0.5 * ((rn_p - 0.93) / 0.072) ** 2)

            # Fine radial pharyngeal muscle myofibril striations (authentic DIC texture)
            ph_stria = (
                0.042 * np.sin(2.0 * np.pi * u_p * 260.0)
                * _smoothstep(0.14, 0.32, rn_p) * ph_mask
            )

            # Central pharyngeal lumen groove — opens wider during pharyngeal pump!
            lumen_u = _smoothstep(0.012, 0.025, u_p) * _smoothstep(0.194, 0.175, u_p)
            meta_env = np.exp(-0.5 * ((u_p - 0.114) / 0.022) ** 2)
            lumen_w = 0.055 + 0.075 * po * (0.45 + 0.55 * meta_env)
            lumen_depth = 0.17 + 0.14 * po * meta_env
            lumen = -lumen_depth * np.exp(-0.5 * (vn_p / lumen_w) ** 2) * lumen_u

            # Metacorpus central transverse valve crease (u ~ 0.114)
            meta_valve = -(0.16 + 0.09 * po) * np.exp(
                -0.5 * (((u_p - 0.114) / 0.0042) ** 2 + (vn_p / (0.28 + 0.10 * po)) ** 2)
            )

            # Terminal bulb refractive 3-cusp Y/V grinder (u ~ 0.197) — flicks posteriorly on pump!
            g_u0 = 0.197 + 0.0032 * po
            du_g = (u_p - g_u0) / 0.0072
            dv_g = vn_p / 0.24
            d2_g = du_g * du_g + dv_g * dv_g
            grinder_cup = -0.48 * np.exp(-0.5 * d2_g)
            grinder_cusp = 0.30 * np.exp(-0.5 * (d2_g / 0.22))
            # Distinct chevron V-arms of the cuticular grinder
            v_arm = np.exp(-0.5 * (((du_g - 0.55 * np.abs(dv_g) + 0.2) / 0.32) ** 2 + (dv_g / 0.95) ** 2))
            grinder_teeth = -0.22 * v_arm

            opd_pix[in_ph] += (
                (0.42 * ph_dome + ph_rim) * ph_mask
                + ph_stria
                + lumen
                + meta_valve
                + grinder_cup
                + grinder_cusp
                + grinder_teeth
            ) * inside[in_ph]
            absorb_pix[in_ph] += (
                0.28 * np.exp(-0.5 * d2_g) + 0.12 * v_arm + 0.04 * ph_mask
            ) * inside[in_ph]
            scatter_pix[in_ph] += (
                1.05 * np.exp(-0.5 * d2_g) + 0.35 * ph_rim
            ) * inside[in_ph]

        # ── 3. Four Crisp Translucent Oval Developing Embryos in Midbody Uterus ──
        for eu, ev, au, bv, tilt, _stage in self._embryos:
            near_e = np.abs(u - eu) < (au * 1.45)
            if not np.any(near_e):
                continue
            du = (u[near_e] - eu) / au
            dv = (vn[near_e] - ev) / bv
            ct, st = np.cos(tilt), np.sin(tilt)
            xr = du * ct - dv * st
            yr = du * st + dv * ct
            d2 = xr * xr + yr * yr
            in_e = d2 < 1.25
            if not np.any(in_e):
                continue
            idx_e = np.nonzero(near_e)[0][in_e]
            d_e = np.sqrt(d2[in_e])
            e_mask = _smoothstep(1.05, 0.90, d_e)
            e_dome = np.sqrt(np.clip(1.0 - np.minimum(d_e, 1.0) ** 2, 0.0, 1.0))
            # Crisp glassy chitinous eggshell rim
            e_shell = 0.21 * np.exp(-0.5 * ((d_e - 0.95) / 0.048) ** 2)
            opd_pix[idx_e] += (0.50 * e_dome + e_shell) * inside[idx_e]
            absorb_pix[idx_e] += 0.07 * e_shell * inside[idx_e]
            scatter_pix[idx_e] += (2.4 * e_shell + 0.12 * e_dome) * inside[idx_e]

        # ── 4. Translucent Granular Intestine, Gonad & Blastomere Atlas ──
        gut_opd = self._sample_atlas(self._gut_opd_atlas, u, vn)
        gut_abs = self._sample_atlas(self._gut_absorb_atlas, u, vn)
        not_ph = 1.0 - _smoothstep(0.230, 0.208, u) * _smoothstep(0.85, 0.55, abs_vn)
        opd_pix += gut_opd * not_ph * inside
        absorb_pix += gut_abs * not_ph * inside
        scatter_pix += (
            np.clip(gut_opd, 0.0, None) * 2.1 + gut_abs * 1.65
        ) * not_ph * inside

        # Subtle ventral vulva invagination at u ~ 0.525
        vulva_d2 = ((u - 0.525) / 0.0075) ** 2 + ((vn + 0.91) / 0.13) ** 2
        opd_pix -= 0.18 * np.exp(-0.5 * vulva_d2) * inside

        return opd_pix, absorb_pix, scatter_pix

    def render_transmitted_fields(
        self,
        body_world: np.ndarray,
        worm_width: float,
        x0: float,
        y0: float,
        scale: float,
        out_w: int,
        out_h: int,
        trail_points: np.ndarray | None = None,
        pump_open: float = 0.0,
    ):
        """Return viewport-space ``OpticalPathField(opd, absorb, scatter, scale)``
        for unified rig-level BF / Phase / DIC / Darkfield synthesis."""
        from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

        opd = self._sample_tile(self._agar_opd_tile, x0, y0, scale, out_w, out_h)
        absorb = self._sample_tile(self._agar_abs_tile, x0, y0, scale, out_w, out_h)
        scatter = self._sample_tile(self._agar_scat_tile, x0, y0, scale, out_w, out_h)

        # Sinusoidal crawl groove in OP50 bacterial lawn (negative OPD indentation)
        if trail_points is not None and len(trail_points) >= 3:
            pts_vp = np.empty_like(trail_points, dtype=np.float32)
            pts_vp[:, 0] = (trail_points[:, 0] - x0) * scale
            pts_vp[:, 1] = (trail_points[:, 1] - y0) * scale
            in_vp = (
                (pts_vp[:, 0] >= -24.0) & (pts_vp[:, 0] < out_w + 24.0)
                & (pts_vp[:, 1] >= -24.0) & (pts_vp[:, 1] < out_h + 24.0)
            )
            if np.any(in_vp):
                track_opd = np.zeros((out_h, out_w), dtype=np.float32)
                n_t = len(pts_vp)
                rad_px = max(2, int(round(worm_width * 0.44 * scale)))
                for k in range(n_t - 1):
                    if not (in_vp[k] or in_vp[k + 1]):
                        continue
                    age_w = 0.22 + 0.78 * (k / max(n_t - 1, 1))
                    p0 = (int(round(pts_vp[k, 0])), int(round(pts_vp[k, 1])))
                    p1 = (int(round(pts_vp[k + 1, 0])), int(round(pts_vp[k + 1, 1])))
                    cv2.line(track_opd, p0, p1, float(age_w), rad_px, lineType=cv2.LINE_AA)
                track_opd = fast_blur(track_opd, max(1.4, 1.8 * np.sqrt(scale)))
                opd -= track_opd * np.float32(0.095)
                absorb += track_opd * np.float32(0.025)

        proj = self._project_worm_bbox(
            body_world, worm_width, x0, y0, scale, out_w, out_h,
            pad_px=max(4.0, 3.0 * scale),
        )
        if proj is not None:
            bx0, by0, bx1, by1, _bw, _bh = proj["bbox"]
            px, py = proj["px"], proj["py"]
            opd_pix, absorb_pix, scatter_pix = self._compute_worm_optical_fields(proj, pump_open=pump_open)
            opd[by0:by1, bx0:bx1][py, px] += opd_pix
            absorb[by0:by1, bx0:bx1][py, px] += absorb_pix
            scatter[by0:by1, bx0:bx1][py, px] += scatter_pix

        return OpticalPathField(
            opd=opd,
            absorb=absorb,
            scatter=scatter,
            scale=float(scale),
        )

    # ── Mode 0: Authentic Nomarski DIC ───────────────────────────────────

    def render_dic(
        self,
        body_world: np.ndarray,
        worm_width: float,
        x0: float,
        y0: float,
        scale: float,
        out_w: int,
        out_h: int,
        trail_points: np.ndarray | None = None,
        pump_open: float = 0.0,
    ) -> np.ndarray:
        """Render Nomarski DIC brightfield frame (float32, 0..255) with OP50 lawn & crawl tracks."""
        bg = self._sample_agar_bg(x0, y0, scale, out_w, out_h)

        # Faint sinusoidal crawl tracks trailing behind the worm in OP50 bacterial lawn
        if trail_points is not None and len(trail_points) >= 3:
            pts_vp = np.empty_like(trail_points, dtype=np.float32)
            pts_vp[:, 0] = (trail_points[:, 0] - x0) * scale
            pts_vp[:, 1] = (trail_points[:, 1] - y0) * scale
            in_vp = (
                (pts_vp[:, 0] >= -24.0) & (pts_vp[:, 0] < out_w + 24.0)
                & (pts_vp[:, 1] >= -24.0) & (pts_vp[:, 1] < out_h + 24.0)
            )
            if np.any(in_vp):
                track_opd = np.zeros((out_h, out_w), dtype=np.float32)
                n_t = len(pts_vp)
                rad_px = max(2, int(round(worm_width * 0.44 * scale)))
                # Draw tapered fading sinusoidal groove from oldest (0) -> newest (n_t-1)
                for k in range(n_t - 1):
                    if not (in_vp[k] or in_vp[k + 1]):
                        continue
                    age_w = 0.22 + 0.78 * (k / max(n_t - 1, 1))
                    p0 = (int(round(pts_vp[k, 0])), int(round(pts_vp[k, 1])))
                    p1 = (int(round(pts_vp[k + 1, 0])), int(round(pts_vp[k + 1, 1])))
                    cv2.line(track_opd, p0, p1, float(age_w), rad_px, lineType=cv2.LINE_AA)
                track_opd = fast_blur(track_opd, max(1.4, 1.8 * np.sqrt(scale)))
                gx_t = cv2.Sobel(track_opd, cv2.CV_32F, 1, 0, ksize=3) * 0.125
                gy_t = cv2.Sobel(track_opd, cv2.CV_32F, 0, 1, ksize=3) * 0.125
                track_dic = (gx_t + gy_t) * (40.0 * np.sqrt(scale))
                bg = np.clip(bg - track_dic - track_opd * 2.4, 0.0, 255.0)

        proj = self._project_worm_bbox(
            body_world, worm_width, x0, y0, scale, out_w, out_h,
            pad_px=max(4.0, 3.0 * scale),
        )
        if proj is None:
            return bg

        bx0, by0, bx1, by1, bw, bh = proj["bbox"]
        px, py = proj["px"], proj["py"]
        opd_pix, absorb_pix, _ = self._compute_worm_optical_fields(proj, pump_open=pump_open)

        opd_roi = np.zeros((bh, bw), dtype=np.float32)
        abs_roi = np.zeros((bh, bw), dtype=np.float32)
        opd_roi[py, px] = opd_pix
        abs_roi[py, px] = absorb_pix

        opd_smooth = cv2.GaussianBlur(opd_roi, (0, 0), 0.46)
        opd_broad = cv2.GaussianBlur(opd_roi, (0, 0), max(1.15, 1.35 * np.sqrt(scale)))

        # ── 5. Physical Nomarski DIC Directional Shear Derivative ──
        gx_f = cv2.Sobel(opd_smooth, cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy_f = cv2.Sobel(opd_smooth, cv2.CV_32F, 0, 1, ksize=3) * 0.125
        gx_b = cv2.Sobel(opd_broad, cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy_b = cv2.Sobel(opd_broad, cv2.CV_32F, 0, 1, ksize=3) * 0.125

        gain = 5.1 * np.sqrt(scale)
        shear_f = (gx_f * 0.7071 + gy_f * 0.7071) * gain
        shear_b = (gx_b * 0.7071 + gy_b * 0.7071) * (gain * 0.62)
        dic_relief = np.tanh(shear_f + shear_b) * 94.0

        dic_delta = dic_relief - cv2.GaussianBlur(abs_roi, (0, 0), 0.55) * 26.0

        bg[by0:by1, bx0:bx1] = np.clip(bg[by0:by1, bx0:bx1] + dic_delta, 0.0, 255.0)
        return bg

    # ── Mode 1: myo-2::GFP Pharyngeal Musculature + Gut-Granule Autofluorescence ──

    def render_gfp(
        self,
        body_world: np.ndarray,
        worm_width: float,
        x0: float,
        y0: float,
        scale: float,
        out_w: int,
        out_h: int,
        pump_open: float = 0.0,
    ) -> np.ndarray:
        """Render authentic myo-2::GFP bilobed pharyngeal musculature + punctate gut autofluorescence."""
        proj = self._project_worm_bbox(
            body_world, worm_width, x0, y0, scale, out_w, out_h,
            pad_px=max(2.5, 2.0 * scale),
        )
        if proj is None:
            return np.zeros((out_h, out_w), dtype=np.float32)

        bx0, by0, bx1, by1, bw, bh = proj["bbox"]
        px, py = proj["px"], proj["py"]
        u, vn, R_vp = proj["u"], proj["vn"], proj["R_vp"]
        abs_vn = np.abs(vn)
        po = float(np.clip(pump_open, 0.0, 1.0))

        aa = 0.85 / np.maximum(R_vp, 1.0)
        inside = _smoothstep(1.0 + aa, 1.0 - aa, abs_vn)

        # 1. Intensely glowing myo-2::GFP bilobed pharynx (procorpus, metacorpus, isthmus, terminal bulb)
        r_ph = pharynx_radius_norm(u)
        ph_sig = np.zeros_like(u, dtype=np.float32)
        in_ph = (r_ph > 0.02) & (abs_vn < r_ph + 0.14)
        if np.any(in_ph):
            u_p = u[in_ph]
            vn_p = vn[in_ph]
            r_p = r_ph[in_ph]
            rn_p = np.abs(vn_p) / np.maximum(r_p, 1e-4)
            ph_mask = _smoothstep(1.08, 0.84, rn_p)
            # Cylindrical 3D optical integration (thickest muscular wall mid-radius)
            ph_vol = np.sqrt(np.clip(1.0 - np.minimum(rn_p, 1.0) ** 2, 0.0, 1.0))
            wall_thick = 0.58 + 0.52 * ph_vol

            # Dark unlabelled central pharyngeal lumen (widens briefly during active pump!)
            meta_env = np.exp(-0.5 * ((u_p - 0.114) / 0.024) ** 2)
            lumen_u = _smoothstep(0.015, 0.032, u_p) * _smoothstep(0.194, 0.175, u_p)
            lumen_w = 0.055 + 0.085 * po * (0.4 + 0.6 * meta_env)
            lumen_cut = 1.0 - 0.82 * np.exp(-0.5 * (vn_p / lumen_w) ** 2) * lumen_u

            # Dark cuticular grinder cavity inside spherical terminal bulb (u ~ 0.197)
            g_u0 = 0.197 + 0.003 * po
            grinder_d2 = ((u_p - g_u0) / 0.0085) ** 2 + (vn_p / 0.27) ** 2
            grinder_cut = 1.0 - 0.86 * np.exp(-0.75 * grinder_d2)

            # Fine radial pharyngeal myofibril striations & slightly brighter metacorpus/terminal bulb
            stria = 0.84 + 0.22 * np.sin(2.0 * np.pi * u_p * 240.0)
            bulb_boost = (
                0.82
                + 0.26 * np.exp(-0.5 * ((u_p - 0.114) / 0.026) ** 2)
                + 0.34 * np.exp(-0.5 * ((u_p - 0.197) / 0.028) ** 2)
            )
            ph_sig[in_ph] = (
                218.0 * ph_mask * wall_thick * lumen_cut * grinder_cut * stria * bulb_boost
            ) * inside[in_ph]

        # 2. Punctate autofluorescent lipofuscin gut granules along translucent intestine
        #    (with natural dark shadows where uterine embryos displace the intestine)
        gfp_gut = self._sample_atlas(self._gfp_gut_atlas, u, vn)
        gut_region = _smoothstep(0.215, 0.248, u) * _smoothstep(0.89, 0.82, u)
        soma_faint = 4.5 * np.sqrt(np.clip(1.0 - np.minimum(abs_vn, 1.0) ** 2, 0.0, 1.0)) * inside
        auto_sig = (gfp_gut * 1.15 * gut_region + soma_faint) * inside

        sig = np.maximum(ph_sig, auto_sig) + np.minimum(ph_sig, auto_sig) * 0.20

        roi = np.zeros((bh, bw), dtype=np.float32)
        roi[py, px] = sig

        return self._paste_with_roi_bloom(
            roi, proj["bbox"], out_w, out_h,
            sigma_near=max(2.0, 3.4 * np.sqrt(scale)), w_near=0.28,
            sigma_far=max(6.5, 11.0 * np.sqrt(scale)), w_far=0.12,
        )

    # ── Mode 2: myo-3::mCherry Body-Wall Muscle Quadrants ────────────────

    def render_mcherry(
        self,
        body_world: np.ndarray,
        worm_width: float,
        x0: float,
        y0: float,
        scale: float,
        out_w: int,
        out_h: int,
    ) -> np.ndarray:
        """Render myo-3::mCherry body-wall muscle epifluorescence (float32, 0..255)."""
        proj = self._project_worm_bbox(
            body_world, worm_width, x0, y0, scale, out_w, out_h,
            pad_px=max(2.5, 2.0 * scale),
        )
        if proj is None:
            return np.zeros((out_h, out_w), dtype=np.float32)

        bx0, by0, bx1, by1, bw, bh = proj["bbox"]
        px, py = proj["px"], proj["py"]
        u, vn, R_vp = proj["u"], proj["vn"], proj["R_vp"]
        abs_vn = np.abs(vn)

        aa = 0.85 / np.maximum(R_vp, 1.0)
        outer_mask = _smoothstep(0.98 + aa, 0.94 - aa, abs_vn)
        axial_env = _smoothstep(0.015, 0.068, u) * _smoothstep(0.96, 0.84, u)

        # ── Dark unlabelled central cavity (pharynx bulbs + gut + uterus) ──
        r_ph = pharynx_radius_norm(u)
        v_inner = np.full_like(u, 0.36, dtype=np.float32)
        v_inner = np.maximum(v_inner, np.clip(r_ph * 0.98, 0.0, 0.74))
        v_inner += 0.09 * _smoothstep(0.24, 0.36, u) * _smoothstep(0.78, 0.66, u)
        v_inner *= (1.0 - 0.34 * _smoothstep(0.74, 0.92, u))

        # ── Elongated interlocking diamond/spindle body-wall muscle cells ──
        is_dorsal = vn >= 0.0
        n_cells = float(self._n_muscle_cells)
        phase_u = u * n_cells + np.where(is_dorsal, 0.0, 0.42)

        # Iconic scalloped/zig-zag inner edge of interlocking spindle muscle cells
        scallop = 0.115 * np.abs(np.sin(np.pi * phase_u))
        v_in_eff = np.clip(v_inner - scallop, 0.12, 0.78)

        band_w = np.maximum(0.96 - v_in_eff, 0.12)
        v_band = (abs_vn - v_in_eff) / band_w
        inner_mask = _smoothstep(-aa * 1.1, aa * 1.1 + 0.06, v_band)
        band_mask = outer_mask * inner_mask * axial_env

        # Distinct oblique inter-cell clefts & elongated fibrous myofilament bundles
        # (eliminates flat solid neon-pink fills!)
        vb_c = np.clip(v_band, 0.0, 1.0)
        d_main = phase_u + 0.45 * vb_c
        d_sub = phase_u - 0.45 * vb_c
        b_main = np.abs((d_main - np.floor(d_main)) - 0.5)
        b_sub = np.abs((d_sub - np.floor(d_sub)) - 0.5)
        cleft_main = 0.28 + 0.72 * _smoothstep(0.03, 0.15, b_main)
        cleft_sub = 0.58 + 0.42 * _smoothstep(0.03, 0.13, b_sub)
        cell_cleft = cleft_main * cleft_sub

        # Longitudinal quadrant cleft separating sub-dorsal / sub-ventral rows
        row_split = 1.0 - 0.34 * np.exp(-0.5 * ((vb_c - 0.52) / 0.085) ** 2)

        # Deterministic per-cell expression level + dark myocyte nuclear exclusion pocket
        cell_id = np.clip(np.floor(phase_u).astype(np.int32), 0, self._n_muscle_cells + 3)
        outer_row = vb_c > 0.52
        expr = np.where(
            is_dorsal,
            np.where(outer_row, self._muscle_expr_d[cell_id], self._muscle_expr_d2[cell_id]),
            np.where(outer_row, self._muscle_expr_v[cell_id], self._muscle_expr_v2[cell_id]),
        )
        u_local = (phase_u - np.floor(phase_u)) - 0.5
        v_local = np.where(outer_row, (vb_c - 0.74) / 0.16, (vb_c - 0.28) / 0.16)
        nuc_hole = 1.0 - 0.48 * np.exp(-0.5 * ((u_local / 0.16) ** 2 + v_local ** 2))

        # Fine fibrous sarcomeric myofibril striations (rich dynamic texture, not solid fill)
        side_sign = np.where(is_dorsal, 1.0, -1.0)
        sarcomere = 0.78 + 0.32 * np.sin(
            2.0 * np.pi * (u * 68.0 + side_sign * vb_c * 3.2)
        )
        filaments = 0.75 + 0.35 * np.sin(2.0 * np.pi * (vb_c * 4.5 + u * 8.0))

        # Translucent lateral flank taper
        flank_profile = 0.48 + 0.62 * np.power(np.sin(np.pi * np.clip(vb_c, 0.0, 1.0) ** 0.75), 0.90)

        sig = (
            208.0 * band_mask * cell_cleft * row_split * nuc_hole
            * expr * sarcomere * filaments * flank_profile
        )

        # Subtle out-of-focus contralateral muscle quadrant glow visible through translucent cylinder
        contra = 14.0 * np.sqrt(np.clip(1.0 - np.minimum(abs_vn, 1.0) ** 2, 0.0, 1.0)) * outer_mask * axial_env
        sig = np.maximum(sig, contra)

        roi = np.zeros((bh, bw), dtype=np.float32)
        roi[py, px] = sig

        return self._paste_with_roi_bloom(
            roi, proj["bbox"], out_w, out_h,
            sigma_near=max(2.0, 3.4 * np.sqrt(scale)), w_near=0.25,
            sigma_far=max(5.5, 9.0 * np.sqrt(scale)), w_far=0.08,
        )

    # ── Fast Camera Optics (PSF, Vignette, Linear Exposure, sCMOS Noise) ──

    def apply_fast_optics(
        self,
        frame: np.ndarray,
        mode: int,
        exposure: float,
        intensity: float,
        psf_sigma: float,
        vignette: float,
    ) -> np.ndarray:
        """Apply fast camera optics (PSF, vignette, linear exposure, sCMOS noise).

        Linear exposure/intensity scaling: scale = (exposure / 50.0) * intensity.
        When intensity <= 0 or exposure <= 0, returns a completely dark frame.
        """
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        if scale <= 0.0:
            return np.zeros(frame.shape[:2], dtype=np.uint8)

        f = frame.astype(np.float32, copy=False)

        if psf_sigma > 0.25:
            f = cv2.GaussianBlur(f, (0, 0), psf_sigma)

        if vignette > 1e-4:
            f = f * (vignette_map(f.shape[:2], vignette) * scale)
        elif abs(scale - 1.0) > 1e-5:
            f = f * scale

        h, w = f.shape[:2]
        oy = int(self._frame_rng.integers(0, self._noise_pool.shape[0]))
        ox = int(self._frame_rng.integers(0, self._noise_pool.shape[1]))
        if h == self._noise_pool.shape[0] and w == self._noise_pool.shape[1]:
            noise = np.roll(self._noise_pool, (oy, ox), axis=(0, 1))
        else:
            ys = (np.arange(h) + oy) % self._noise_pool.shape[0]
            xs = (np.arange(w) + ox) % self._noise_pool.shape[1]
            noise = self._noise_pool[np.ix_(ys, xs)]

        if mode == 0:
            read_std = 0.90
            photon_k = 0.14
            f = f + noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)))
        else:
            # Subtle dark sCMOS read-noise floor (zero dead clipped black voids)
            read_std = 1.65
            photon_k = 0.24
            f = f + 4.4 + noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)))

        return np.clip(f, 0.0, 255.0).astype(np.uint8)
