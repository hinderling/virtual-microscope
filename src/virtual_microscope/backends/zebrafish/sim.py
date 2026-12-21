"""
ZebrafishSim — 48hpf zebrafish embryo simulation backend.

Simulates a zebrafish embryo (pharyngula stage, 48 hours post-fertilization)
in lateral view:
  - Transparent body with smooth organic contour, granular yolk sac &
    tapered yolk extension, pigmented eye with iridophore ring & lens,
    otic vesicle with twin otoliths, vacuolated brick-like notochord,
    chevron V-somite myotomes, transparent dorsal/ventral median fin fold
    with actinotrichia rays, and feathery dendritic stellate melanophores
  - Beating 2-chamber looped heart (~150 bpm at 28°C, Q10=2.0) with
    myocardial trabeculation
  - Blood cells flowing through curved vasculature (cranial plexus, DA,
    PCV, honeycombed caudal vein plexus, chevron S-curved ISVs, DLAV)
  - Z-stack navigation through different tissue layers

Channels:
  - mode 0 (brightfield): Transparent embryo, anatomical landmarks
  - mode 1 (flk1-GFP): Tg(flk1:GFP) — vascular endothelium + cranial vessels
  - mode 2 (myl7-mCherry): Tg(myl7:mCherry) — cardiac myocytes

World: 1024x512 pixels (wide, embryo runs left-to-right).
At 10x FOV=512, agent sees half the body; must tile to survey full embryo.

Usage:
    sim = ZebrafishSim(n_rbc=30, cardiac_freq=2.5, seed=42)
    bridge = SimulationBridge(sim)
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur as _fast_blur
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField


# ── Fast optical & spline helpers ────────────────────────────────────────


def _catmull_rom(pts: np.ndarray, samples_per_seg: int = 10,
                 closed: bool = False) -> np.ndarray:
    """Smooth Catmull-Rom spline through 2D control points (pure NumPy)."""
    pts = np.asarray(pts, dtype=np.float32)
    n = len(pts)
    if n < 3:
        return pts
    if closed:
        p = np.vstack([pts[-1:], pts, pts[:2]])
        n_seg = n
    else:
        p0 = 2.0 * pts[0] - pts[1]
        p_end = 2.0 * pts[-1] - pts[-2]
        p = np.vstack([p0[None, :], pts, p_end[None, :]])
        n_seg = n - 1

    t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False, dtype=np.float32)
    t2 = t * t
    t3 = t2 * t

    w0 = (-0.5 * t3 + t2 - 0.5 * t)[:, None]
    w1 = (1.5 * t3 - 2.5 * t2 + 1.0)[:, None]
    w2 = (-1.5 * t3 + 2.0 * t2 + 0.5 * t)[:, None]
    w3 = (0.5 * t3 - 0.5 * t2)[:, None]

    segs = []
    for i in range(n_seg):
        segs.append(w0 * p[i] + w1 * p[i + 1] + w2 * p[i + 2] + w3 * p[i + 3])
    if not closed:
        segs.append(pts[-1:])
    return np.vstack(segs)


class ZebrafishSim(SimBase):
    """48hpf zebrafish embryo with beating heart and blood flow."""

    continuous = True
    wellplate_step_dt: float = 0.05
    world_pixel_size_um: float = 5.0

    def _apply_exposure(self, viewport, exposure, intensity):
        """Clamped exposure scaling: fluo gets the same min(0.02*exp, 2.0)
        cap as BF instead of the base class's unclamped 0.01*exp."""
        scale = min(intensity * 0.02 * exposure, 2.0)
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)

    def __init__(self, n_rbc=30, cardiac_freq=2.5,
                 world_width=1024, world_height=512, seed=42,
                 viewport_width=512, viewport_height=512,
                 internal_scale=2):
        super().__init__(
            width=world_width, height=world_height,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=1.0,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,
                ("mCherry(587/610)", "ORANGE"): 2,
            },
        )

        self._seed = seed
        self.rgb_mode = True
        self._bf_noise_rng = np.random.default_rng(seed + 7707)
        # Frame anterior-to-mid embryo by default so BF, flk1-GFP vasculature,
        # and myl7-mCherry beating heart are all visible immediately at 10x.
        if world_width >= 1024 and viewport_width == 512:
            self.camera_offset = np.array([75.0, 0.0])

        # Override DOF table (zebrafish uses 3.0 for 20x instead of default 4.0)
        self._dof_table = {10: 6.0, 20: 3.0, 40: 1.5, 100: 0.6}

        # Cardiac
        self._cardiac_freq = cardiac_freq
        self._base_cardiac_freq = cardiac_freq

        # Temperature (zebrafish optimal 28°C)
        self._temperature = 28.0
        self._q10 = 2.0

        # Anesthesia (Tricaine/MS-222)
        self._anesthesia_factor = 1.0  # 1.0 = no effect, 0.0 = full arrest

        chromatic_fl = {
            "objective_type": "fluorite",
            "reference_wavelength": 550,
            "magnification": 40,
        }

        self._pipeline = {
            0: OpticalPipeline(
                psf_sigma=0.42,
                vignette=0.16, rng_seed=seed + 700),
            1: OpticalPipeline(
                psf_sigma=0.78, noise={"photon_scale": 6.5, "read_std": 2.0},
                vignette=0.14, chromatic=chromatic_fl, rng_seed=seed + 701),
            2: OpticalPipeline(
                psf_sigma=0.78, noise={"photon_scale": 6.5, "read_std": 2.0},
                vignette=0.14, chromatic=chromatic_fl, rng_seed=seed + 702),
        }

        self._rng = self.rng

        # Cache version counters & static-layer caches
        self._isv_version = 0
        self._edema_version = 0
        self._bf_static_cache: dict = {}
        self._tx_static_cache: dict = {}
        self._gfp_static_cache: dict = {}
        self._mch_bg_cache: dict = {}

        # Modular rig optics declarations (48 hpf zebrafish transmitted optics + FPbase eGFP/mCherry)
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 154.0
        self._sample_fluorophores = [
            SampleFluorophore("vasculature", 1, "eGFP"),
            SampleFluorophore("heart", 2, "mCherry"),
        ]

        self._generate_body()
        self._generate_vasculature()
        self._generate_heart()
        self._generate_blood_cells(n_rbc)
        self._generate_somites()
        self._precompute_textures()

    # ── Spine & contour lookup helpers ──

    def _spine_y_at(self, x):
        return np.interp(x, self._spine_xs, self._spine_ys)

    def _dorsal_y_at(self, x):
        return np.interp(x, self._dorsal_xs, self._dorsal_ys)

    def _ventral_y_at(self, x):
        return np.interp(x, self._ventral_xs, self._ventral_ys)

    def _noto_hw_at(self, x):
        t = np.clip((x - self._noto_x0) / max(self._noto_x1 - self._noto_x0, 1.0), 0.0, 1.0)
        return 6.2 * (1.0 - t) + 2.1 * t

    def _da_y_at(self, x):
        return np.interp(x, self._da_wobble_xs, self._da_wobble_ys)

    def _pcv_y_at(self, x):
        return np.interp(x, self._pcv_wobble_xs, self._pcv_wobble_ys)

    def _dlav_y_at(self, x):
        return np.interp(x, self._dlav_xs, self._dlav_ys)

    def _isv_curve_xy(self, j: int, f):
        """Parametric chevron/S-curved (x, y) along ISV j for f in [0, 1]."""
        f_arr = np.asarray(f, dtype=np.float32)
        f_c = np.clip(f_arr, 0.0, 1.0)
        ix_w = float(self._isv_xs[j])
        y_bot = float(self._isv_y_bot_arr[j])
        y_top = float(self._isv_y_top_arr[j])
        y = y_bot - f_c * (y_bot - y_top)
        chevron_amp = float(self._isv_chevron_amp[j])
        top_dx = float(self._isv_top_dx[j])
        wob = float(self._isv_wobble[j])
        # Smooth organic boomerang/chevron S-curve following somite myosepta into dorsal T-arch
        dx = (-chevron_amp * np.sin(np.pi * np.power(f_c, 0.92))
              + top_dx * np.power(f_c, 1.35)
              + wob * np.sin(2.0 * np.pi * f_c + float(self._isv_phase[j])))
        x = ix_w + dx
        return x, y

    # ── Anatomy generation ──

    def _generate_body(self):
        """Define smooth organic embryo body contour, eye, otic vesicle,
        yolk sac + extension, swim bladder, notochord, fin fold, melanophores."""
        rng = self._rng

        # Gently arched organic spine (notochord midline, lateral view)
        spine_ctrl = np.array([
            [210, 240], [265, 234], [345, 230], [450, 232],
            [565, 237], [685, 243], [795, 248], [868, 251], [898, 252],
        ], dtype=np.float32)
        spine_curve = _catmull_rom(spine_ctrl, samples_per_seg=14, closed=False)
        self._spine_xs = spine_curve[:, 0]
        self._spine_ys = spine_curve[:, 1]

        # Smooth dorsal contour (snout -> head dome -> trunk -> tail tip)
        dorsal_ctrl = np.array([
            [96, 246], [104, 224], [124, 203], [156, 192],
            [196, 190], [238, 193], [290, 195], [375, 195],
            [475, 199], [585, 207], [695, 218], [790, 230],
            [858, 242], [890, 249], [902, 252],
        ], dtype=np.float32)
        self._dorsal_pts = _catmull_rom(dorsal_ctrl, samples_per_seg=8, closed=False)
        self._dorsal_xs = self._dorsal_pts[:, 0]
        self._dorsal_ys = self._dorsal_pts[:, 1]

        # Smooth ventral body contour (snout -> mouth/jaw -> throat -> trunk -> tail tip)
        ventral_ctrl = np.array([
            [96, 246], [98, 255], [107, 257], [103, 263],
            [122, 275], [154, 285], [186, 290], [218, 293],
            [252, 284], [320, 276], [420, 273], [535, 272],
            [645, 269], [755, 266], [840, 261], [888, 256], [902, 252],
        ], dtype=np.float32)
        self._ventral_pts = _catmull_rom(ventral_ctrl, samples_per_seg=8, closed=False)
        order_v = np.argsort(self._ventral_pts[:, 0])
        self._ventral_xs = self._ventral_pts[order_v, 0]
        self._ventral_ys = self._ventral_pts[order_v, 1]

        # Unified smooth teardrop yolk sac + tapered yolk extension
        yolk_ctrl = np.array([
            [248, 287], [282, 276], [336, 273], [402, 273],
            [468, 275], [520, 279], [552, 285], [558, 289],
            [548, 295], [510, 301], [462, 307], [420, 315],
            [388, 338], [358, 363], [318, 375], [278, 368],
            [252, 344], [244, 314],
        ], dtype=np.float32)
        self._yolk_poly = _catmull_rom(yolk_ctrl, samples_per_seg=8, closed=True)
        self._yolk_cx = 316.0
        self._yolk_cy = 324.0
        self._yolk_rx = 76.0
        self._yolk_ry = 51.0
        self._yolk_z = -60.0

        self._yolk_ext_x0 = 385.0
        self._yolk_ext_x1 = 558.0
        self._yolk_ext_y = 289.0
        self._yolk_ext_hy = 12.0
        self._yolk_ext_hy_tail = 3.5

        # Pigmented eye
        self._eye_x = 152.0
        self._eye_y = 242.0
        self._eye_radius = 27.0
        self._lens_radius = 11.5
        self._eye_z = 15.0

        # Otic vesicle
        self._otic_x = 212.0
        self._otic_y = 228.0
        self._otic_r = 14.0
        self._otic_z = 10.0

        # Brain region
        self._brain_x0 = 118.0
        self._brain_x1 = 230.0
        self._brain_y0 = 194.0
        self._brain_y1 = 244.0
        self._brain_z = 12.0

        # Notochord
        self._noto_x0 = 222.0
        self._noto_x1 = 888.0
        self._noto_y = 236.0
        self._noto_hw = 5.0
        self._noto_z = 0.0

        # Swim bladder primordia
        self._sb_x = 336.0
        self._sb_y = 263.0
        self._sb_r = 14.0
        self._sb_rx = 29.0
        self._sb_ry = 12.5
        self._sb_z = -5.0

        # Continuous transparent median fin fold
        fin_outer_ctrl = np.array([
            [315, 195], [390, 187], [485, 183], [595, 188],
            [705, 199], [800, 212], [868, 224], [906, 236],
            [920, 252], [906, 269], [868, 281], [795, 290],
            [695, 294], [595, 297], [552, 305], [510, 314],
            [455, 320], [412, 324], [386, 336],
        ], dtype=np.float32)
        self._fin_outer_pts = _catmull_rom(fin_outer_ctrl, samples_per_seg=8, closed=False)
        self._fin_dorsal_pts = self._fin_outer_pts[:len(self._fin_outer_pts) // 2]
        self._fin_ventral_pts = self._fin_outer_pts[len(self._fin_outer_pts) // 2:]
        self._fin_z = 0.0

        self._generate_melanophores(rng)

    def _generate_melanophores(self, rng):
        """Generate photorealistic, organic, granular dendritic melanophores
        strictly positioned inside the embryo body and yolk compartments
        (dorsal head/trunk stripe, lateral myoseptum stripe, swim bladder cap,
        ventral stripe, and sparse yolk surface patches)."""
        mel_records = []
        mel_simple = []

        def _slope_deg(fn, x):
            y0 = float(fn(x - 3.0))
            y1 = float(fn(x + 3.0))
            return float(np.degrees(np.arctan2(y1 - y0, 6.0)))

        def _make_organic_patch(cx, cy, rx_base, ry_base, tangent_deg, style):
            """Build organic multi-lobed granular melanin patch + short feathered wisps."""
            lobes = []
            wisps = []
            granules = []
            ang_rad = np.radians(tangent_deg)
            ct, st = float(np.cos(ang_rad)), float(np.sin(ang_rad))

            if style == "stripe":
                n_lobes = int(rng.integers(5, 9))
                for k in range(n_lobes):
                    along = rng.uniform(-1.15, 1.15) * rx_base
                    across = rng.uniform(-0.42, 0.42) * ry_base
                    lx = cx + along * ct - across * st
                    ly = cy + along * st + across * ct
                    lrx = rx_base * rng.uniform(0.35, 0.78)
                    lry = ry_base * rng.uniform(0.42, 0.88)
                    la = tangent_deg + float(rng.uniform(-22.0, 22.0))
                    alpha = float(rng.uniform(0.55, 0.92) * (1.0 - 0.25 * abs(along) / max(rx_base * 1.2, 0.5)))
                    lobes.append((lx, ly, lrx, lry, la, alpha))

                # Short ruffled pigment wisps mostly hugging the stripe tangent
                n_w = int(rng.integers(2, 5))
                for _ in range(n_w):
                    side = float(rng.choice([-1.0, 1.0]))
                    wa = ang_rad + (0.0 if side > 0 else np.pi) + float(rng.uniform(-0.42, 0.42))
                    wlen = rx_base * float(rng.uniform(0.65, 1.35))
                    pts = [(cx + rng.uniform(-0.3, 0.3) * rx_base, cy + rng.uniform(-0.25, 0.25) * ry_base)]
                    px, py = pts[0]
                    cur_a = wa
                    for _ in range(3):
                        cur_a += float(rng.uniform(-0.45, 0.45))
                        px += np.cos(cur_a) * (wlen / 3.0)
                        py += np.sin(cur_a) * (wlen / 3.0) * 0.62
                        pts.append((px, py))
                    wisps.append((pts, float(ry_base * rng.uniform(0.28, 0.48)), float(rng.uniform(0.40, 0.72))))

                # Fine peripheral melanosome granules
                n_g = int(rng.integers(6, 12))
                for _ in range(n_g):
                    along = rng.uniform(-1.55, 1.55) * rx_base
                    across = rng.uniform(-0.85, 0.85) * ry_base
                    gx = cx + along * ct - across * st
                    gy = cy + along * st + across * ct
                    granules.append((gx, gy, float(rng.uniform(0.45, 1.05)), float(rng.uniform(0.35, 0.82))))

            elif style == "cranial":
                # Organic irregular mottled cranial pigment patch with asymmetric wisps
                n_lobes = int(rng.integers(4, 8))
                for _ in range(n_lobes):
                    rad_off = rx_base * float(rng.uniform(0.0, 0.55))
                    theta = float(rng.uniform(0.0, 2.0 * np.pi))
                    lx = cx + np.cos(theta) * rad_off
                    ly = cy + np.sin(theta) * rad_off * (ry_base / max(rx_base, 0.5))
                    lrx = rx_base * float(rng.uniform(0.28, 0.58))
                    lry = ry_base * float(rng.uniform(0.24, 0.52))
                    la = float(rng.uniform(0.0, 180.0))
                    lobes.append((lx, ly, lrx, lry, la, float(rng.uniform(0.58, 0.94))))
                n_w = int(rng.integers(3, 6))
                for _ in range(n_w):
                    wa = float(rng.uniform(0.0, 2.0 * np.pi))
                    wlen = rx_base * float(rng.uniform(0.75, 1.75))
                    px, py = cx + rng.uniform(-0.3, 0.3) * rx_base, cy + rng.uniform(-0.3, 0.3) * ry_base
                    pts = [(px, py)]
                    cur_a = wa
                    n_st = int(rng.integers(3, 5))
                    for _ in range(n_st):
                        cur_a += float(rng.uniform(-0.65, 0.65))
                        px += np.cos(cur_a) * (wlen / n_st)
                        py += np.sin(cur_a) * (wlen / n_st) * (ry_base / max(rx_base, 0.5))
                        pts.append((px, py))
                    wisps.append((pts, float(rx_base * rng.uniform(0.14, 0.28)), float(rng.uniform(0.50, 0.85))))
                n_g = int(rng.integers(8, 16))
                for _ in range(n_g):
                    gr_d = rx_base * float(rng.uniform(0.25, 1.85))
                    ga = float(rng.uniform(0.0, 2.0 * np.pi))
                    granules.append((cx + np.cos(ga) * gr_d, cy + np.sin(ga) * gr_d * (ry_base / max(rx_base, 0.5)),
                                     float(rng.uniform(0.40, 0.95)), float(rng.uniform(0.40, 0.82))))

            elif style == "yolk":
                # Organic asymmetric amoeboid/branched dendritic melanophores (NO repetitive star stamps!)
                # Mix of elongated curved pigment sheets, irregular amoeboid somata & asymmetric forked dendrites
                morph = float(rng.random())
                pref_ang = ang_rad + float(rng.uniform(-0.5, 0.5))
                n_lobes = int(rng.integers(4, 9))
                for _ in range(n_lobes):
                    along = float(rng.uniform(-0.85, 0.85)) * rx_base
                    across = float(rng.uniform(-0.55, 0.55)) * ry_base
                    lx = cx + along * np.cos(pref_ang) - across * np.sin(pref_ang)
                    ly = cy + along * np.sin(pref_ang) + across * np.cos(pref_ang)
                    lrx = rx_base * float(rng.uniform(0.22, 0.62))
                    lry = ry_base * float(rng.uniform(0.18, 0.48))
                    la = float(np.degrees(pref_ang) + rng.uniform(-55.0, 55.0))
                    lobes.append((lx, ly, lrx, lry, la, float(rng.uniform(0.48, 0.90))))

                # Asymmetric, organically curved pseudopodia/dendrites (random non-uniform angles & lengths)
                n_w = int(rng.integers(2, 5)) if morph < 0.45 else int(rng.integers(4, 7))
                for _ in range(n_w):
                    # Bias slightly along yolk contour tangent so cells hug yolk curvature naturally
                    wa = pref_ang + float(rng.normal(0.0, 1.15)) + (np.pi if rng.random() < 0.5 else 0.0)
                    wlen = rx_base * float(rng.uniform(0.75, 2.35))
                    sx = cx + float(rng.uniform(-0.45, 0.45)) * rx_base
                    sy = cy + float(rng.uniform(-0.45, 0.45)) * ry_base
                    pts = [(sx, sy)]
                    px, py = sx, sy
                    cur_a = wa
                    n_st = int(rng.integers(3, 6))
                    for st_i in range(n_st):
                        cur_a += float(rng.uniform(-0.72, 0.72))
                        step_l = (wlen / n_st) * float(rng.uniform(0.65, 1.35))
                        px += np.cos(cur_a) * step_l
                        py += np.sin(cur_a) * step_l * float(rng.uniform(0.65, 1.0))
                        pts.append((px, py))
                        if st_i >= 1 and rng.random() < 0.48:
                            fa = cur_a + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.35, 1.05))
                            fl = step_l * float(rng.uniform(0.65, 1.45))
                            fx1 = px + np.cos(fa) * fl * 0.55
                            fy1 = py + np.sin(fa) * fl * 0.55
                            fa2 = fa + float(rng.uniform(-0.55, 0.55))
                            fx2 = fx1 + np.cos(fa2) * fl * 0.50
                            fy2 = fy1 + np.sin(fa2) * fl * 0.50
                            wisps.append(([(px, py), (fx1, fy1), (fx2, fy2)],
                                          float(rx_base * rng.uniform(0.10, 0.22)),
                                          float(rng.uniform(0.38, 0.76))))
                    wisps.append((pts, float(rx_base * rng.uniform(0.14, 0.30)), float(rng.uniform(0.45, 0.85))))

                # Scattered peripheral melanosome dust clouds
                n_g = int(rng.integers(10, 20))
                for _ in range(n_g):
                    gr_d = rx_base * float(rng.uniform(0.20, 2.25))
                    ga = float(rng.uniform(0.0, 2.0 * np.pi))
                    granules.append((cx + np.cos(ga) * gr_d, cy + np.sin(ga) * gr_d * 0.78,
                                     float(rng.uniform(0.35, 0.95)), float(rng.uniform(0.30, 0.76))))

            else:  # "cap" — mottled granular saddle above swim bladder
                n_lobes = int(rng.integers(6, 10))
                for _ in range(n_lobes):
                    lx = cx + float(rng.uniform(-1.1, 1.1) * rx_base)
                    ly = cy + float(rng.uniform(-0.55, 0.55) * ry_base)
                    lrx = rx_base * float(rng.uniform(0.36, 0.75))
                    lry = ry_base * float(rng.uniform(0.38, 0.78))
                    lobes.append((lx, ly, lrx, lry, float(rng.uniform(-25.0, 25.0)), float(rng.uniform(0.50, 0.88))))
                n_g = int(rng.integers(8, 14))
                for _ in range(n_g):
                    gx = cx + float(rng.uniform(-1.35, 1.35) * rx_base)
                    gy = cy + float(rng.uniform(-0.85, 0.85) * ry_base)
                    granules.append((gx, gy, float(rng.uniform(0.50, 1.10)), float(rng.uniform(0.35, 0.82))))

            return lobes, wisps, granules

        # 1. Cranial dorsal head patches (strictly inset beneath dorsal dome, clear of eye)
        head_spots = [
            (114.0, 6.2, 5.2, 3.4, 1),
            (132.0, 5.8, 6.2, 3.8, 0),
            (152.0, 5.6, 6.6, 4.0, 0),
            (172.0, 7.0, 6.0, 3.8, 1),
            (191.0, 5.8, 6.4, 3.8, 0),
            (210.0, 5.4, 5.8, 3.4, 0),
            (228.0, 6.0, 5.4, 3.0, 1),
        ]
        for bx, inset, rx_b, ry_b, d_layer in head_spots:
            mx = bx + float(rng.uniform(-4.5, 4.5))
            dy = float(self._dorsal_y_at(mx))
            my = dy + inset + float(rng.uniform(0.0, 3.2))
            # Keep strictly clear of the eye socket
            if np.hypot(mx - self._eye_x, my - self._eye_y) < self._eye_radius + 5.5:
                my = dy + 4.8
            rx = rx_b * float(rng.uniform(0.84, 1.18))
            ry = ry_b * float(rng.uniform(0.84, 1.15))
            ang = _slope_deg(self._dorsal_y_at, mx)
            lobes, wisps, granules = _make_organic_patch(mx, my, rx, ry, ang, "cranial")
            mel_records.append({
                "x": mx, "y": my, "r": rx,
                "compartment": "body",
                "depth_layer": d_layer,
                "density": float(rng.uniform(0.76, 0.96) if d_layer == 0 else rng.uniform(0.46, 0.68)),
                "lobes": lobes, "wisps": wisps, "granules": granules,
            })
            mel_simple.append([mx, my, rx])

        # 2. Dorsal trunk & tail stripe (elongated flattened mossy patches strictly inside dorsal rim)
        dorsal_xs = np.linspace(246.0, 868.0, 26) + rng.uniform(-6.5, 6.5, 26)
        for mx in dorsal_xs:
            mx = float(np.clip(mx, 242.0, 876.0))
            t_tail = np.clip((mx - 242.0) / 634.0, 0.0, 1.0)
            dy = float(self._dorsal_y_at(mx))
            inset = (3.2 + rng.uniform(0.2, 2.0)) * (1.0 - 0.35 * t_tail)
            my = dy + inset
            rx = float(rng.uniform(4.8, 8.2) * (1.0 - 0.45 * t_tail))
            ry = float(rng.uniform(1.8, 2.7) * (1.0 - 0.42 * t_tail))
            ang = _slope_deg(self._dorsal_y_at, mx)
            d_layer = 1 if rng.random() < 0.25 else 0
            lobes, wisps, granules = _make_organic_patch(mx, my, rx, ry, ang, "stripe")
            mel_records.append({
                "x": mx, "y": my, "r": rx,
                "compartment": "body",
                "depth_layer": d_layer,
                "density": float(rng.uniform(0.76, 0.96) if d_layer == 0 else rng.uniform(0.45, 0.66)),
                "lobes": lobes, "wisps": wisps, "granules": granules,
            })
            mel_simple.append([mx, my, rx])

        # 3. Lateral midline stripe (crisp spider-like stellate dendritic melanophores along horizontal myoseptum)
        lat_xs = np.linspace(305.0, 795.0, 14) + rng.uniform(-10.0, 10.0, 14)
        for mx in lat_xs:
            mx = float(mx)
            t_tail = np.clip((mx - 305.0) / 490.0, 0.0, 1.0)
            my = float(self._spine_y_at(mx) + rng.uniform(-2.0, 4.5))
            rx = float(rng.uniform(3.2, 5.4) * (1.0 - 0.30 * t_tail))
            ry = float(rng.uniform(2.0, 3.2) * (1.0 - 0.28 * t_tail))
            ang = _slope_deg(self._spine_y_at, mx)
            d_layer = 1 if rng.random() < 0.25 else 0
            lobes, wisps, granules = _make_organic_patch(mx, my, rx, ry, ang, "yolk")
            mel_records.append({
                "x": mx, "y": my, "r": rx,
                "compartment": "body",
                "depth_layer": d_layer,
                "density": float(rng.uniform(0.68, 0.92) if d_layer == 0 else rng.uniform(0.40, 0.62)),
                "lobes": lobes, "wisps": wisps, "granules": granules,
            })
            mel_simple.append([mx, my, rx])

        # 4. Dorsal swim bladder pigment cap (dense mottled saddle hugging dorsal swim bladder)
        sb_xs = np.linspace(self._sb_x - 24.0, self._sb_x + 25.0, 6) + rng.uniform(-3.0, 3.0, 6)
        for mx in sb_xs:
            mx = float(mx)
            dx_sb = (mx - self._sb_x) / max(self._sb_rx, 1.0)
            dome_h = float(self._sb_ry * np.sqrt(max(0.05, 1.0 - min(0.92, dx_sb * dx_sb))))
            my = float(self._sb_y - dome_h * rng.uniform(0.55, 0.92))
            rx = float(rng.uniform(4.2, 6.4))
            ry = float(rng.uniform(2.2, 3.4))
            d_layer = 1 if rng.random() < 0.35 else 0
            lobes, wisps, granules = _make_organic_patch(mx, my, rx, ry, -4.0, "cap")
            mel_records.append({
                "x": mx, "y": my, "r": rx,
                "compartment": "body",
                "depth_layer": d_layer,
                "density": float(rng.uniform(0.65, 0.88) if d_layer == 0 else rng.uniform(0.45, 0.65)),
                "lobes": lobes, "wisps": wisps, "granules": granules,
            })
            mel_simple.append([mx, my, rx])

        # 5. Ventral trunk & tail stripe (elongated granular dashes strictly inside ventral boundary)
        vent_xs = np.linspace(396.0, 864.0, 17) + rng.uniform(-7.0, 7.0, 17)
        for mx in vent_xs:
            mx = float(np.clip(mx, 392.0, 872.0))
            t_tail = np.clip((mx - 392.0) / 480.0, 0.0, 1.0)
            vy = float(self._ventral_y_at(mx))
            inset = (3.0 + rng.uniform(0.3, 2.0)) * (1.0 - 0.35 * t_tail)
            my = vy - inset
            rx = float(rng.uniform(4.0, 6.8) * (1.0 - 0.45 * t_tail))
            ry = float(rng.uniform(1.5, 2.3) * (1.0 - 0.40 * t_tail))
            ang = _slope_deg(self._ventral_y_at, mx)
            d_layer = 1 if rng.random() < 0.30 else 0
            lobes, wisps, granules = _make_organic_patch(mx, my, rx, ry, ang, "stripe")
            mel_records.append({
                "x": mx, "y": my, "r": rx,
                "compartment": "body",
                "depth_layer": d_layer,
                "density": float(rng.uniform(0.64, 0.88) if d_layer == 0 else rng.uniform(0.38, 0.60)),
                "lobes": lobes, "wisps": wisps, "granules": granules,
            })
            mel_simple.append([mx, my, rx])

        # 6. Organic yolk sac & yolk extension melanophores (varied dendritic/amoeboid patches hugging yolk curvature)
        yolk_spots = [
            (276.0, 356.0, 8.2, 4.4, 24.0, 0),
            (318.0, 366.0, 9.0, 4.0, -6.0, 0),
            (356.0, 344.0, 7.2, 4.6, -38.0, 1),
            (292.0, 304.0, 5.8, 4.4, 15.0, 1),
            (336.0, 316.0, 6.4, 4.8, -18.0, 0),
            (384.0, 294.0, 6.2, 3.6, -10.0, 0),
            (434.0, 292.0, 5.6, 3.2, 6.0, 1),
            (484.0, 289.0, 5.2, 2.8, -4.0, 0),
            (522.0, 288.0, 4.4, 2.4, 8.0, 1),
        ]
        for bx, by, rx_b, ry_b, tang_deg, d_layer in yolk_spots:
            mx = bx + float(rng.uniform(-6.0, 6.0))
            my = by + float(rng.uniform(-3.5, 3.5))
            rx = rx_b * float(rng.uniform(0.78, 1.24))
            ry = ry_b * float(rng.uniform(0.76, 1.22))
            lobes, wisps, granules = _make_organic_patch(mx, my, rx, ry, tang_deg, "yolk")
            mel_records.append({
                "x": mx, "y": my, "r": rx,
                "compartment": "yolk",
                "depth_layer": d_layer,
                "density": float(rng.uniform(0.62, 0.86) if d_layer == 0 else rng.uniform(0.36, 0.58)),
                "lobes": lobes, "wisps": wisps, "granules": granules,
            })
            mel_simple.append([mx, my, rx])

        self._melanophore_dendrites = mel_records
        self._melanophores = np.array(mel_simple, dtype=np.float32)
        self._melanophore_z = 5.0

    def _generate_vasculature(self):
        """Generate organically curved vessel network: rich cranial capillary
        plexus, DA, PCV, honeycombed caudal vein plexus (CVP), chevron S-curved
        ISVs with smooth dorsal T-arches, curved DLAV, and looping yolk SIV."""
        rng = self._rng

        # Dorsal aorta
        self._da_x0 = 235.0
        self._da_x1 = 852.0
        self._da_z = 8.0
        self._da_r = 3.4
        self._da_r_head = 3.7
        self._da_r_tail = 1.85

        n_pts = 52
        self._da_wobble_xs = np.linspace(self._da_x0, self._da_x1, n_pts, dtype=np.float32)
        da_base_y = self._spine_y_at(self._da_wobble_xs) + self._noto_hw_at(self._da_wobble_xs) + 4.5
        self._da_wobble_ys = (
            da_base_y
            + 0.75 * np.sin(np.linspace(0, 3.2 * np.pi, n_pts) + rng.uniform(0, 2 * np.pi))
            + rng.uniform(-0.35, 0.35, n_pts)
        ).astype(np.float32)
        self._da_y = float(np.median(self._da_wobble_ys))

        # Posterior cardinal vein
        self._pcv_x0 = 240.0
        self._pcv_x1 = 850.0
        self._pcv_z = -8.0
        self._pcv_r = 3.0
        self._pcv_r_head = 3.5
        self._pcv_r_tail = 1.75

        self._pcv_wobble_xs = np.linspace(self._pcv_x0, self._pcv_x1, n_pts, dtype=np.float32)
        t_pcv = (self._pcv_wobble_xs - self._pcv_x0) / (self._pcv_x1 - self._pcv_x0)
        pcv_sep = 12.0 * (1.0 - 0.55 * t_pcv)
        pcv_base_y = self._da_y_at(self._pcv_wobble_xs) + pcv_sep
        self._pcv_wobble_ys = (
            pcv_base_y
            + 0.9 * np.sin(np.linspace(0, 2.5 * np.pi, n_pts) + rng.uniform(0, 2 * np.pi))
            + rng.uniform(-0.4, 0.4, n_pts)
        ).astype(np.float32)
        self._pcv_y = float(np.median(self._pcv_wobble_ys))

        # Honeycombed Caudal Vein Plexus (CVP) starting near posterior yolk extension
        self._cvp_x0 = 468.0
        self._cvp_x1 = 842.0
        self._cvp_segments = self._build_caudal_plexus(rng)

        # Curved DLAV following dorsal neural tube contour
        n_dlav = 52
        self._dlav_xs = np.linspace(248.0, 848.0, n_dlav, dtype=np.float32)
        t_dl = (self._dlav_xs - 248.0) / (848.0 - 248.0)
        dlav_inset = 7.5 * (1.0 - 0.45 * t_dl)
        self._dlav_ys = (
            self._dorsal_y_at(self._dlav_xs) + dlav_inset
            + 0.7 * np.sin(np.linspace(0, 5.5 * np.pi, n_dlav) + rng.uniform(0, 2 * np.pi))
        ).astype(np.float32)
        self._dlav_y = float(np.median(self._dlav_ys))
        self._dlav_z = 30.0
        self._dlav_r = 1.45

        # 26 organically curved Intersegmental Vessels (ISVs) with natural variability
        n_isv = 26
        u = np.linspace(0.0, 1.0, n_isv)
        u_warped = u - 0.05 * np.sin(np.pi * u)
        self._isv_xs = (256.0 + u_warped * (836.0 - 256.0)
                        + rng.uniform(-2.6, 2.6, n_isv)).astype(np.float64)
        self._isv_y_bot_arr = self._da_y_at(self._isv_xs).astype(np.float32)
        self._isv_y_top_arr = self._dlav_y_at(self._isv_xs).astype(np.float32)
        self._isv_y_bot = float(np.median(self._isv_y_bot_arr))
        self._isv_y_top = float(np.median(self._isv_y_top_arr))
        self._isv_z_bot = self._da_z
        self._isv_z_top = 30.0
        self._isv_r = 1.18
        self._n_isv = n_isv

        self._isv_chevron_amp = (13.8 - 4.5 * u + rng.uniform(-2.0, 2.0, n_isv)).astype(np.float32)
        self._isv_top_dx = (4.2 + rng.uniform(-3.0, 3.0, n_isv)).astype(np.float32)
        self._isv_wobble = rng.uniform(-2.2, 2.2, n_isv).astype(np.float32)
        self._isv_phase = rng.uniform(0.0, 2.0 * np.pi, n_isv).astype(np.float32)
        self._isv_growth = np.ones(n_isv, dtype=np.float64)

        self._dlav_x0 = float(self._isv_xs[0] - 5)
        self._dlav_x1 = float(self._isv_xs[-1] + 5)

        # Organic GFP intensities (moderate vessel stalks + bright endothelial nuclei nodes)
        self._da_gfp = 158.0
        self._pcv_gfp = 128.0
        self._isv_gfp = 112.0 + rng.uniform(-22, 22, n_isv)
        self._dlav_gfp = 108.0

        n_seg = 10
        self._isv_n_seg = n_seg
        self._isv_seg_gain = np.clip(
            1.0 + 0.30 * rng.standard_normal((n_isv, n_seg)).astype(np.float32),
            0.46, 1.56
        )

        # Delicate horizontal myoseptum / inter-ISV sprouting branches & dorsal filopodia
        self._isv_sprouts = []
        for j in range(n_isv):
            if rng.random() < 0.72:
                f_sp = float(rng.uniform(0.36, 0.58))
                direction = float(rng.choice([-1.0, 1.0]))
                sp_len = float(rng.uniform(5.5, 13.0))
                dy_sp = float(rng.uniform(-3.2, 3.2))
                self._isv_sprouts.append((j, f_sp, direction * sp_len, dy_sp, float(rng.uniform(0.55, 0.92))))
            if rng.random() < 0.45:
                # Tiny dorsal filopodial twig off the DLAV arch
                f_sp = float(rng.uniform(0.92, 1.0))
                self._isv_sprouts.append((j, f_sp, float(rng.uniform(-4.0, 4.0)), float(rng.uniform(-6.0, -2.5)), float(rng.uniform(0.45, 0.78))))

        # Endothelial cell-body peaks along DA & PCV & ISVs
        n_da_cells = 44
        self._da_cell_t = np.clip(
            np.linspace(0.0, 1.0, n_da_cells) + rng.uniform(-0.012, 0.012, n_da_cells),
            0.0, 1.0
        )
        self._da_cell_gain = np.clip(
            1.28 + 0.38 * rng.standard_normal(n_da_cells), 0.78, 2.05
        ).astype(np.float32)

        n_pcv_cells = 34
        self._pcv_cell_t = np.clip(
            np.linspace(0.0, 1.0, n_pcv_cells) + rng.uniform(-0.014, 0.014, n_pcv_cells),
            0.0, 1.0
        )
        self._pcv_cell_gain = np.clip(
            1.22 + 0.34 * rng.standard_normal(n_pcv_cells), 0.75, 1.92
        ).astype(np.float32)

        self._isv_nuc_fs = rng.uniform(0.22, 0.78, (n_isv, 2)).astype(np.float32)
        self._isv_nuc_gains = rng.uniform(1.38, 1.98, (n_isv, 2)).astype(np.float32)

        self._cranial_vessels = self._build_cranial_and_yolk_vessels(rng)

    def _build_caudal_plexus(self, rng):
        """Build a realistic honeycombed looping caudal vein plexus (CVP)
        with organic polygonal/oval venous fenestrations."""
        curves = []
        x0, x1 = self._cvp_x0, self._cvp_x1

        n_nodes = 28
        xs = np.linspace(x0, x1, n_nodes)
        t = (xs - x0) / (x1 - x0)
        envelope = np.sin(np.pi * np.power(t, 0.80)) ** 0.72
        da_ys = self._da_y_at(xs)
        vent_ys = self._ventral_y_at(xs) - 1.5
        avail = np.maximum(7.0, vent_ys - da_ys - 3.5)

        tier_ys = []
        for tier, frac in enumerate([0.28, 0.62, 0.96]):
            wob = rng.uniform(-1.8, 1.8, n_nodes) * envelope
            ys = da_ys + 3.5 + avail * frac * (0.32 + 0.68 * envelope) + wob
            tier_ys.append(ys)
            sm = _catmull_rom(np.column_stack([xs, ys]), samples_per_seg=4, closed=False)
            curves.append((sm, 1.55 - 0.22 * tier, 0.82 - 0.08 * tier))

        # Oblique curved cross-anastomoses forming honeycomb fenestrations
        for tier in range(2):
            y_top = tier_ys[tier]
            y_bot = tier_ys[tier + 1]
            for k in range(1, n_nodes - 2):
                if envelope[k] < 0.16:
                    continue
                shift = 1 if (k + tier) % 2 == 0 else -1
                k2 = int(np.clip(k + shift, 0, n_nodes - 1))
                xm = 0.5 * (xs[k] + xs[k2]) + rng.uniform(-2.2, 2.2)
                ym = 0.5 * (y_top[k] + y_bot[k2]) + rng.uniform(-1.5, 1.5)
                strut = _catmull_rom(
                    np.array([[xs[k], y_top[k]], [xm, ym], [xs[k2], y_bot[k2]]],
                             dtype=np.float32),
                    samples_per_seg=4, closed=False
                )
                curves.append((strut, float(rng.uniform(0.95, 1.35)), float(rng.uniform(0.60, 0.88))))
                if tier == 0 and k % 2 == 0:
                    link = _catmull_rom(
                        np.array([[xs[k], da_ys[k]],
                                  [xs[k] + rng.uniform(-2.5, 2.5), 0.5 * (da_ys[k] + y_top[k])],
                                  [xs[k] + rng.uniform(-2.0, 2.0), y_top[k]]], dtype=np.float32),
                        samples_per_seg=3, closed=False
                    )
                    curves.append((link, 1.0, 0.72))
        return curves

    def _build_cranial_and_yolk_vessels(self, rng):
        """Build realistic intricate branching cranial capillary/venous plexus,
        pharyngeal aortic arches, Duct of Cuvier, and organic looping SIV."""
        curves = []  # (pts_Nx2, radius, gfp_scale, z_depth)

        def _add(pts, rad, gfp_s, vz, jitter=1.4):
            arr = np.array(pts, dtype=np.float32)
            if jitter > 0:
                arr += rng.uniform(-jitter, jitter, arr.shape).astype(np.float32)
            curves.append((_catmull_rom(arr, samples_per_seg=5), rad, gfp_s, vz))

        # 1. Major cranial venous/arterial trunks (PHBC, LDA, midbrain veins)
        _add([[110, 232], [128, 210], [158, 198], [192, 200], [220, 212], [238, 236], [252, 245]],
             1.75, 0.88, 10.0)
        _add([[104, 244], [116, 222], [138, 203], [168, 194], [198, 196], [226, 206], [248, 224]],
             1.35, 0.72, 16.0)
        _add([[116, 260], [140, 274], [172, 278], [202, 270], [226, 256], [244, 247]],
             1.60, 0.80, 6.0)
        _add([[102, 252], [120, 266], [148, 274], [178, 272], [206, 260], [232, 248]],
             1.25, 0.65, 14.0)

        # 2. Intricate central arteries (CtAs) & anastomosing midbrain/hindbrain capillary loops
        brain_loops = [
            [[126, 214], [138, 204], [154, 202], [164, 212]],
            [[144, 200], [156, 212], [166, 200], [180, 202]],
            [[162, 196], [170, 210], [178, 222], [188, 216]],
            [[176, 196], [184, 208], [186, 226], [196, 236]],
            [[190, 198], [198, 210], [208, 204], [218, 214]],
            [[196, 210], [202, 224], [194, 238], [204, 248]],
            [[210, 206], [218, 220], [228, 214], [238, 226]],
            [[218, 218], [224, 234], [234, 242], [244, 234]],
            [[178, 224], [190, 232], [206, 234], [222, 230]],
            [[182, 244], [194, 248], [208, 244], [224, 246]],
            [[114, 234], [124, 224], [134, 218], [144, 210]],
            [[108, 244], [118, 240], [124, 228]],
            [[130, 268], [144, 266], [158, 274], [170, 266]],
            [[174, 268], [186, 258], [196, 266], [210, 258]],
            [[228, 210], [240, 214], [248, 205], [258, 202]],  # anterior DLAV connection
            [[236, 226], [246, 218], [254, 208]],
        ]
        for pts in brain_loops:
            _add(pts, float(rng.uniform(0.9, 1.35)),
                 float(rng.uniform(0.48, 0.82)),
                 float(rng.uniform(4.0, 20.0)), jitter=1.6)

        # 3. Periocular & hyaloid eye plexus (irregular ring + fine radial vessels)
        thetas = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        ex, ey, er = self._eye_x, self._eye_y, self._eye_radius
        wob = 1.0 + 0.06 * np.sin(3 * thetas + 0.4) + 0.04 * np.cos(5 * thetas)
        eye_ring = np.column_stack([
            ex + er * 0.98 * wob * np.cos(thetas),
            ey + er * 0.90 * wob * np.sin(thetas),
        ]).astype(np.float32)
        curves.append((_catmull_rom(eye_ring, samples_per_seg=3, closed=True), 1.3, 0.68, 15.0))
        # Inner optic vessel arc
        for ang0 in [0.4, 2.2, 4.1]:
            arc = np.array([
                [ex + er * 0.95 * np.cos(ang0), ey + er * 0.88 * np.sin(ang0)],
                [ex + er * 0.62 * np.cos(ang0 + 0.4), ey + er * 0.58 * np.sin(ang0 + 0.4)],
                [ex + er * 0.92 * np.cos(ang0 + 0.9), ey + er * 0.85 * np.sin(ang0 + 0.9)],
            ], dtype=np.float32)
            curves.append((_catmull_rom(arc, samples_per_seg=4), 0.95, 0.42, 16.0))

        # 4. Pharyngeal aortic arches + ventral aorta connecting heart outflow to DA
        _add([[232, 294], [228, 282], [222, 270], [216, 258]], 1.7, 0.78, 2.0, jitter=0.8)
        for k, ax in enumerate([194, 204, 214, 224]):
            _add([[228 - k * 2, 284], [ax - 3, 268], [ax + 3, 255], [234 + k * 5, 246]],
                 1.25, 0.68, 4.0 + k * 2.0, jitter=1.1)

        # 5. Common cardinal vein (Duct of Cuvier) sweeping broadly across anterior yolk
        for dv in [-3.5, 0.0, 3.5]:
            _add([[248 + dv, 258], [262 + dv * 1.4, 276], [264 + dv * 1.3, 296], [248 + dv, 312]],
                 1.5, 0.46 if dv != 0 else 0.62, -16.0, jitter=1.0)

        # 6. Delicate organic looping Subintestinal Vein (SIV) plexus along dorsal yolk
        # (wavy anastomosing basket hugging the yolk roof — NOT vertical comb ticks!)
        siv_xs = np.linspace(278, 488, 12)
        siv_top_y = 276.0 + 3.0 * np.sin(np.linspace(0, 2.2 * np.pi, 12)) + rng.uniform(-1.5, 1.5, 12)
        siv_bot_y = siv_top_y + 11.0 * np.sin(np.linspace(0.25, np.pi - 0.25, 12)) + rng.uniform(-1.5, 2.5, 12)
        curves.append((_catmull_rom(np.column_stack([siv_xs, siv_top_y]), samples_per_seg=4), 1.05, 0.42, -20.0))
        curves.append((_catmull_rom(np.column_stack([siv_xs[1:-1], siv_bot_y[1:-1]]), samples_per_seg=4), 0.95, 0.34, -22.0))
        for k in range(1, len(siv_xs) - 2):
            if k % 2 == 0 or rng.random() < 0.55:
                xm = 0.5 * (siv_xs[k] + siv_xs[k + 1]) + rng.uniform(-3, 3)
                ym = 0.5 * (siv_top_y[k] + siv_bot_y[k + 1])
                _add([[siv_xs[k], siv_top_y[k]], [xm, ym], [siv_xs[k + 1], siv_bot_y[k + 1]]],
                     0.85, 0.32, -22.0, jitter=1.0)

        return curves

    def _generate_heart(self):
        """Looped two-chamber heart (48hpf): trabeculated ventricle, atrium,
        AV canal, bulbus arteriosus tucked in pericardial cavity."""
        rng = self._rng
        self._heart_x = 228.0
        self._heart_y = 307.0
        self._heart_z = -5.0

        self._vent_x = 236.0
        self._vent_y = 315.0
        self._vent_r0 = 13.5
        self._vent_rx0 = 16.8
        self._vent_ry0 = 13.2
        self._vent_angle_deg = 32.0

        self._atri_x = 216.0
        self._atri_y = 303.0
        self._atri_r0 = 13.0
        self._atri_rx0 = 15.2
        self._atri_ry0 = 12.6
        self._atri_angle_deg = -22.0

        self._avc_x = 0.5 * (self._vent_x + self._atri_x)
        self._avc_y = 0.5 * (self._vent_y + self._atri_y)
        self._avc_w = 5.5
        self._avc_h = 3.8

        self._bulb_x = 233.0
        self._bulb_y = 294.0
        self._bulb_rx = 6.5
        self._bulb_ry = 4.5

        self._atri_phase_lead = 1.85  # ~106 deg AV nodal delay (atrium contracts before ventricle)

        self._n_wobble = 40
        th = np.linspace(0, 2 * np.pi, self._n_wobble, endpoint=False)
        self._vent_wobble = (
            0.09 * np.sin(th * 3 + rng.uniform(0, 2 * np.pi))
            + 0.05 * np.sin(th * 5 + rng.uniform(0, 2 * np.pi))
        )
        self._atri_wobble = (
            0.08 * np.sin(th * 3 + rng.uniform(0, 2 * np.pi))
            + 0.05 * np.sin(th * 4 + rng.uniform(0, 2 * np.pi))
        )

        # Precompute high-contrast spongy trabecular ridge texture for mCherry ROI
        s = self.internal_scale
        pad_w = 72.0
        hx0 = max(0, self._s(self._heart_x - pad_w))
        hx1 = min(self._iw, self._s(self._heart_x + pad_w))
        hy0 = max(0, self._s(self._heart_y - pad_w))
        hy1 = min(self._ih, self._s(self._heart_y + pad_w))
        self._heart_roi_box = (hx0, hy0, hx1, hy1)
        rh, rw = hy1 - hy0, hx1 - hx0

        rng_h = np.random.default_rng(self._seed + 4444)
        trab = rng_h.normal(0, 1, (max(16, rh // 2), max(16, rw // 2))).astype(np.float32)
        t_c = cv2.GaussianBlur(trab, (0, 0), sigmaX=2.6)
        t_f = cv2.GaussianBlur(trab, (0, 0), sigmaX=1.0)
        # Ridged trabecular bundles (abs-ridge pattern gives muscular fibers!)
        ridge = 1.0 - np.abs(t_c) * 1.4
        ridge = np.clip(ridge, 0.0, 1.0) * 0.65 + np.clip(0.5 + 0.35 * t_f, 0.0, 1.0) * 0.35
        ridge = (ridge - ridge.min()) / (ridge.max() - ridge.min() + 1e-6)
        self._trab_roi = cv2.resize(ridge, (rw, rh), interpolation=cv2.INTER_LINEAR)

        self._pericardial_edema = 0.0
        self._cardiac_gfp = 205.0

    def _chamber_polygon(self, cx, cy, rx, ry, angle_deg, wobble, scale=1.0,
                         ox=0.0, oy=0.0):
        """Return (N, 2) int polygon of an irregular ellipse in internal coords."""
        ang = np.radians(angle_deg)
        cos_a, sin_a = np.cos(ang), np.sin(ang)
        thetas = np.linspace(0, 2 * np.pi, self._n_wobble, endpoint=False)
        wob = 1.0 + wobble
        ex = rx * scale * np.cos(thetas) * wob
        ey = ry * scale * np.sin(thetas) * wob
        wx = cx + ex * cos_a - ey * sin_a
        wy = cy + ex * sin_a + ey * cos_a
        s = self.internal_scale
        pts = np.empty((self._n_wobble, 2), dtype=np.int32)
        pts[:, 0] = np.rint(wx * s - ox).astype(np.int32)
        pts[:, 1] = np.rint(wy * s - oy).astype(np.int32)
        return pts

    def _generate_blood_cells(self, n_rbc):
        """RBCs on parametric curved vessel paths."""
        rng = self._rng
        self._n_rbc = n_rbc

        n_da = int(n_rbc * 0.4)
        n_pcv = int(n_rbc * 0.3)
        n_isv = n_rbc - n_da - n_pcv

        path_type = []
        path_param = []
        isv_idx = []
        isv_dir = []

        for _ in range(n_da):
            path_type.append(0)
            path_param.append(rng.uniform(0, 1))
            isv_idx.append(-1)
            isv_dir.append(0)

        for _ in range(n_pcv):
            path_type.append(1)
            path_param.append(rng.uniform(0, 1))
            isv_idx.append(-1)
            isv_dir.append(0)

        for _ in range(n_isv):
            path_type.append(2)
            path_param.append(rng.uniform(0, 1))
            isv_idx.append(int(rng.integers(0, self._n_isv)))
            isv_dir.append(int(rng.choice([-1, 1])))

        self._rbc_ptype = np.array(path_type, dtype=np.int32)
        self._rbc_param = np.array(path_param, dtype=np.float64)
        self._rbc_isv_idx = np.array(isv_idx, dtype=np.int32)
        self._rbc_isv_dir = np.array(isv_dir, dtype=np.int32)
        self._rbc_size = rng.uniform(1.6, 2.4, n_rbc).astype(np.float32)
        self._rbc_y_off = rng.uniform(-0.9, 0.9, n_rbc).astype(np.float32)

        self._da_speed = 40.0
        self._pcv_speed = 30.0
        self._isv_speed = 10.0

    def _generate_somites(self):
        """Somite boundary positions (chevron pattern matching ISVs)."""
        rng = self._rng
        n = 28
        u = np.linspace(0.0, 1.0, n)
        u_warped = u - 0.05 * np.sin(np.pi * u)
        self._somite_xs = 248.0 + u_warped * (862.0 - 248.0) + rng.uniform(-1.0, 1.0, n)
        self._somite_z = 0.0
        self._somite_chevron_angle = 26.0

    def _precompute_textures(self):
        """Precompute textures & tight embryo-ROI masks for fast rendering."""
        h, w = self.height, self.width
        s = self.internal_scale
        ih, iw = self._ih, self._iw

        # Tight bounding box around entire embryo (including fin fold + yolk)
        # Processing inside this ROI cuts cold-build memory/blur cost ~3x!
        ex0 = max(0, self._s(80))
        ex1 = min(iw, self._s(936))
        ey0 = max(0, self._s(168))
        ey1 = min(ih, self._s(396))
        self._emb_box = (ex0, ey0, ex1, ey1)
        eh, ew = ey1 - ey0, ex1 - ex0

        # Multi-scale granular yolk platelet texture (generated at world res, cropped to ROI)
        rng_y = np.random.default_rng(self._seed + 1111)
        n_y = rng_y.normal(0, 1, (h, w)).astype(np.float32)
        c1 = _fast_blur(n_y, 7.5)
        c2 = cv2.GaussianBlur(n_y, (0, 0), sigmaX=2.6)
        c3 = cv2.GaussianBlur(n_y, (0, 0), sigmaX=1.0)
        yolk_tex = c1 * 0.42 + c2 * 0.38 + c3 * 0.20
        yolk_tex /= (yolk_tex.std() + 1e-6)
        self._yolk_tex = yolk_tex

        # Anisotropic muscle-fiber striation texture
        rng_b = np.random.default_rng(self._seed + 2222)
        n_b = rng_b.normal(0, 1, (h, w)).astype(np.float32)
        b_x = cv2.GaussianBlur(n_b, (0, 0), sigmaX=4.8, sigmaY=0.8)
        b_f = cv2.GaussianBlur(n_b, (0, 0), sigmaX=1.4)
        body_tex = b_x * 0.72 + b_f * 0.28
        body_tex /= (body_tex.std() + 1e-6)
        self._body_tex = body_tex

        # Subtle background brightfield illumination grain
        rng_bg = np.random.default_rng(self._seed + 5555)
        bg_n = rng_bg.normal(0, 1, (h // 4, w // 4)).astype(np.float32)
        bg_n = cv2.GaussianBlur(bg_n, (0, 0), sigmaX=8.0)
        bg_n /= (bg_n.std() + 1e-6)
        self._bf_bg_tex = cv2.resize(bg_n, (iw, ih), interpolation=cv2.INTER_LINEAR)

        # Low-frequency tissue autofluorescence texture
        rng_g = np.random.default_rng(self._seed + 3333)
        af = rng_g.normal(0, 1, (h // 2, w // 2)).astype(np.float32)
        af = cv2.GaussianBlur(af, (0, 0), sigmaX=8.0)
        af /= (af.std() + 1e-6)
        self._gfp_autofluor = cv2.resize(af, (w, h), interpolation=cv2.INTER_LINEAR)

        # Pre-slice ROI textures at internal scale (avoid resizing on every build)
        wx0, wy0, wx1, wy1 = ex0 // s, ey0 // s, (ex1 + s - 1) // s, (ey1 + s - 1) // s
        self._yolk_tex_roi = cv2.resize(yolk_tex[wy0:wy1, wx0:wx1], (ew, eh),
                                        interpolation=cv2.INTER_LINEAR)
        self._body_tex_roi = cv2.resize(body_tex[wy0:wy1, wx0:wx1], (ew, eh),
                                        interpolation=cv2.INTER_LINEAR)

        # Glistening translucent 3D spherical yolk lipid droplets (crisp tiny glassy pearls like stereomicroscopy ref!)
        glob_hi = np.zeros((eh, ew), dtype=np.float32)
        glob_lo = np.zeros((eh, ew), dtype=np.float32)
        rng_gl = np.random.default_rng(self._seed + 8181)
        y_pts_roi = np.rint(self._yolk_poly * s).astype(np.int32) - np.array([ex0, ey0], dtype=np.int32)
        ym_tmp = np.zeros((eh, ew), dtype=np.uint8)
        cv2.fillPoly(ym_tmp, [y_pts_roi], 255)
        k_in = max(3, self._s(3.2) | 1)
        ym_in = cv2.erode(ym_tmp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_in, k_in)))
        y_ys, y_xs = np.nonzero(ym_in)
        if len(y_xs) > 0:
            n_glob = 240
            sel = rng_gl.integers(0, len(y_xs), n_glob)
            for si in sel:
                gx = int(y_xs[si])
                gy = int(y_ys[si])
                wx_g = (gx + ex0) / float(s)
                in_ext = wx_g > 395.0
                # Mix of crisp tiny micro-droplets and shimmering medium lipid spheres
                if in_ext:
                    gr_w = float(rng_gl.uniform(1.0, 2.0))
                else:
                    gr_w = float(rng_gl.uniform(1.2, 2.2) if rng_gl.random() < 0.65 else rng_gl.uniform(2.3, 4.0))
                gr = max(1, self._s(gr_w))
                amp = float(rng_gl.uniform(0.55, 1.0)) * (0.65 if in_ext else 1.0)
                off_hl = max(1, int(round(gr * 0.38)))
                # Crisp dark outer refractive ring around sphere
                cv2.circle(glob_lo, (gx + max(1, off_hl // 2), gy + max(1, off_hl // 2)), gr,
                           amp * 1.15, max(1, self._s(0.55)), lineType=cv2.LINE_AA)
                # Bright specular droplet highlight on upper-left quadrant + glassy core
                cv2.circle(glob_hi, (gx, gy), max(1, int(round(gr * 0.78))),
                           amp * 0.34, -1, lineType=cv2.LINE_AA)
                cv2.circle(glob_hi, (gx - off_hl, gy - off_hl), max(1, int(round(gr * 0.45))),
                           amp * 1.35, -1, lineType=cv2.LINE_AA)
        glob_hi = cv2.GaussianBlur(glob_hi, (0, 0), sigmaX=max(0.42, self._sf(0.42)))
        glob_lo = cv2.GaussianBlur(glob_lo, (0, 0), sigmaX=max(0.48, self._sf(0.48)))
        self._yolk_glob_hi_roi = np.clip(glob_hi, 0.0, 1.85).astype(np.float32)
        self._yolk_glob_lo_roi = np.clip(glob_lo, 0.0, 1.85).astype(np.float32)
        self._yolk_glob_roi = (self._yolk_glob_hi_roi * 36.0 - self._yolk_glob_lo_roi * 38.0).astype(np.float32)

        # Precompute exact geometric Euclidean distance-from-edge fields for 3D cylindrical & yolk optics!
        self._yolk_dist_roi = cv2.distanceTransform(ym_tmp, cv2.DIST_L2, 5).astype(np.float32) / float(s)

        # Embryo polygons shifted into ROI coordinates
        d_pts = np.rint(self._dorsal_pts * s).astype(np.int32)
        v_pts = np.rint(self._ventral_pts * s).astype(np.int32)
        body_poly_full = np.vstack([d_pts, v_pts[::-1]])
        yolk_poly_full = np.rint(self._yolk_poly * s).astype(np.int32)
        fin_outer_full = np.rint(self._fin_outer_pts * s).astype(np.int32)

        off = np.array([ex0, ey0], dtype=np.int32)
        self._body_poly_roi = body_poly_full - off
        self._yolk_poly_roi = yolk_poly_full - off
        self._fin_outer_roi = fin_outer_full - off

        body_mask = np.zeros((eh, ew), dtype=np.uint8)
        cv2.fillPoly(body_mask, [self._body_poly_roi], 255, lineType=cv2.LINE_AA)
        self._body_mask_roi = body_mask.astype(np.float32) / 255.0
        self._body_dist_roi = cv2.distanceTransform((body_mask > 127).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) / float(s)

        yolk_mask = np.zeros((eh, ew), dtype=np.uint8)
        cv2.fillPoly(yolk_mask, [self._yolk_poly_roi], 255, lineType=cv2.LINE_AA)
        self._yolk_mask_roi = yolk_mask.astype(np.float32) / 255.0

        embryo_u8 = np.maximum(body_mask, yolk_mask)
        fin_mask = np.zeros((eh, ew), dtype=np.uint8)
        cv2.fillPoly(fin_mask, [self._fin_outer_roi], 255, lineType=cv2.LINE_AA)
        fin_mask = cv2.subtract(fin_mask, embryo_u8)
        self._fin_mask_roi = fin_mask.astype(np.float32) / 255.0

        # Strict inner anatomical clipping masks for melanophores (zero pixels outside outline!)
        k_body = max(3, int(round(2.4 * s)) | 1)
        ker_b = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_body, k_body))
        mel_body_u8 = cv2.erode(body_mask, ker_b)
        # Keep cranial melanophores strictly off the pigmented eye globe
        cv2.ellipse(
            mel_body_u8,
            (self._s(self._eye_x) - ex0, self._s(self._eye_y) - ey0),
            (self._s(self._eye_radius * 1.06), self._s(self._eye_radius * 0.98)),
            0.0, 0, 360, 0, -1,
        )
        mel_body_soft = cv2.GaussianBlur(mel_body_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=max(0.6, 0.55 * s))
        self._mel_body_clip_roi = mel_body_soft * (body_mask > 0).astype(np.float32)

        k_yolk = max(3, int(round(3.2 * s)) | 1)
        ker_y = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_yolk, k_yolk))
        mel_yolk_u8 = cv2.erode(yolk_mask, ker_y)
        mel_yolk_soft = cv2.GaussianBlur(mel_yolk_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=max(0.7, 0.65 * s))
        self._mel_yolk_clip_roi = mel_yolk_soft * (yolk_mask > 0).astype(np.float32)

        # Fine organic melanosome granule texture (gives mossy/granular melanin substructure)
        rng_m = np.random.default_rng(self._seed + 6666)
        mg_raw = rng_m.normal(0.0, 1.0, (eh, ew)).astype(np.float32)
        mg_fine = cv2.GaussianBlur(mg_raw, (0, 0), sigmaX=max(0.6, 0.55 * s))
        mg_mid = cv2.GaussianBlur(mg_raw, (0, 0), sigmaX=max(1.4, 1.45 * s))
        mg = 0.62 * (mg_fine / (mg_fine.std() + 1e-6)) + 0.38 * (mg_mid / (mg_mid.std() + 1e-6))
        self._mel_grain_roi = np.clip(0.84 + 0.30 * mg, 0.28, 1.38).astype(np.float32)

        # Trunk muscle mask for clean somite clipping
        muscle_u8 = body_mask.copy()
        cut_x = max(0, self._s(235) - ex0)
        muscle_u8[:, :cut_x] = 0
        muscle_u8 = cv2.subtract(muscle_u8, yolk_mask)
        muscle_f = muscle_u8.astype(np.float32) / 255.0
        fade_x1 = max(cut_x, self._s(262) - ex0)
        if fade_x1 > cut_x:
            ramp = np.linspace(0.0, 1.0, fade_x1 - cut_x, dtype=np.float32)
            muscle_f[:, cut_x:fade_x1] *= ramp[None, :]
        self._muscle_mask_roi = muscle_f

        # Soft yolk & body autofluorescence masks (world res)
        ym_full = np.zeros((h, w), dtype=np.float32)
        cv2.fillPoly(ym_full, [np.rint(self._yolk_poly).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
        self._gfp_yolk_mask = _fast_blur(ym_full, 6.0)

        bm_full = np.zeros((h, w), dtype=np.float32)
        cv2.fillPoly(bm_full, [np.rint(np.vstack([self._dorsal_pts, self._ventral_pts[::-1]])).astype(np.int32)],
                     1.0, lineType=cv2.LINE_AA)
        bm_full = np.maximum(bm_full, ym_full)
        self._gfp_body_mask = _fast_blur(bm_full, 4.0)

    # ── Cardiac & Z-defocus helpers ──

    def _cardiac_phase(self):
        return 2 * np.pi * self._cardiac_freq * self._time

    @staticmethod
    def _systole_wave(phi: float) -> float:
        """Asymmetric cardiac contraction waveform in [-0.85, +1.0]: brisk systole, smooth diastole."""
        raw = np.sin(phi) + 0.34 * np.sin(2.0 * phi - 0.35) - 0.10 * np.sin(3.0 * phi)
        return float(np.clip(raw / 1.24, -0.9, 1.0))

    def _ventricle_state(self):
        phi = self._cardiac_phase()
        w = self._systole_wave(phi)
        contraction = 0.22 * w
        r = self._vent_r0 * (1.0 - contraction)
        wall_factor = 1.0 + 0.38 * max(0.0, w)
        return r, wall_factor

    def _atrium_state(self):
        # Atrium contracts BEFORE ventricle (positive phase lead -> earlier systole)
        phi = self._cardiac_phase() + self._atri_phase_lead
        w = self._systole_wave(phi)
        contraction = 0.20 * w
        r = self._atri_r0 * (1.0 - contraction)
        wall_factor = 1.0 + 0.32 * max(0.0, w)
        return r, wall_factor

    def _defocus_weight(self, struct_z, extent=5.0):
        """Smooth visibility weight and defocus blur for a structure at Z depth."""
        focal_z = self.focal_plane - self.tissue_z
        dz = abs(focal_z - struct_z)
        half_dof = self._dof / 2.0
        threshold = half_dof + extent / 2.0

        if dz <= threshold:
            return 1.0, 0.0
        over = dz - threshold
        fade_span = half_dof * 5.0 + extent * 0.35
        if over < fade_span:
            frac = over / max(fade_span, 1e-6)
            opacity = max(0.05, 1.0 - frac)
            blur = max(0.0, over * 0.45)
            return opacity, blur
        return 0.0, 0.0

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Blur only against mechanical tissue_z drift, never intentional Z-stepping."""
        drift = abs(getattr(self, "tissue_z", 0.0))
        half_dof = self._dof / 2.0
        if drift <= half_dof:
            return img
        sigma = min((drift - half_dof) * self._blur_scale_table.get(
            self.current_objectiv, 0.5), 30.0)
        if sigma < 0.3:
            return img
        return _fast_blur(img.astype(np.float32), sigma).clip(0, 255).astype(np.uint8)

    def _rbc_positions(self):
        """Current (x, y, z) for all RBCs along curved vessels."""
        xs = np.empty(self._n_rbc, dtype=np.float64)
        ys = np.empty(self._n_rbc, dtype=np.float64)
        zs = np.empty(self._n_rbc, dtype=np.float64)

        t = self._rbc_param % 1.0
        da_m = self._rbc_ptype == 0
        pcv_m = self._rbc_ptype == 1
        isv_m = self._rbc_ptype == 2

        if np.any(da_m):
            xs[da_m] = self._da_x0 + t[da_m] * (self._da_x1 - self._da_x0)
            ys[da_m] = self._da_y_at(xs[da_m]) + self._rbc_y_off[da_m]
            zs[da_m] = self._da_z

        if np.any(pcv_m):
            xs[pcv_m] = self._pcv_x1 - t[pcv_m] * (self._pcv_x1 - self._pcv_x0)
            ys[pcv_m] = self._pcv_y_at(xs[pcv_m]) + self._rbc_y_off[pcv_m]
            zs[pcv_m] = self._pcv_z

        if np.any(isv_m):
            for i in np.flatnonzero(isv_m):
                idx = int(self._rbc_isv_idx[i])
                ti = float(t[i])
                f = ti if self._rbc_isv_dir[i] > 0 else (1.0 - ti)
                cx, cy = self._isv_curve_xy(idx, f)
                xs[i] = float(cx) + float(self._rbc_y_off[i]) * 0.45
                ys[i] = float(cy)
                zs[i] = self._isv_z_bot + f * (self._isv_z_top - self._isv_z_bot)

        return xs, ys, zs

    # ── Rendering dispatch ──

    def _render_for_mode(self, mode):
        if mode == 0:
            return self._render_bf()
        elif mode == 1:
            return self._render_vascular_gfp()
        elif mode == 2:
            return self._render_cardiac_gfp()
        return self._render_bf()

    def _auto_step_tick(self):
        """Read environmental controls, then auto-step."""
        self._read_temperature()
        self._read_anesthesia()
        super()._auto_step_tick()

    # ── Photorealistic 3D Translucent RGB Brightfield (Mode 0) ──

    def _build_bf_static(self, focal_key, mag):
        """Build cached true-RGB uint8 static brightfield embryo with photorealistic
        3D translucent stereomicroscopy optics (warm golden-amber refractile yolk sac
        with glistening lipid droplets & dark curved underside meniscus, crisp 3D
        chevron somites, stacked-vacuole notochord, sculpted head/brain/otic vesicle,
        dark pigmented eye with glassy spherical lens, dendritic melanophores, finfold)."""
        s = self.internal_scale
        ex0, ey0, ex1, ey1 = self._emb_box
        eh, ew = ey1 - ey0, ex1 - ex0

        # Warm stereomicroscopy ivory-cream transmitted Köhler illumination
        bg_r = np.clip(233.0 + self._bf_bg_tex * 2.2, 0, 255).astype(np.uint8)
        bg_g = np.clip(228.0 + self._bf_bg_tex * 2.1, 0, 255).astype(np.uint8)
        bg_b = np.clip(217.0 + self._bf_bg_tex * 2.0, 0, 255).astype(np.uint8)
        full_rgb = np.stack([bg_r, bg_g, bg_b], axis=-1)

        img = full_rgb[ey0:ey1, ex0:ex1].astype(np.float32)
        scratch_a = np.zeros((eh, ew), dtype=np.float32)
        scratch_b = np.zeros((eh, ew), dtype=np.float32)

        def _rx(wx):
            return self._s(wx) - ex0

        def _ry(wy):
            return self._s(wy) - ey0

        # World-coordinate grids inside compact embryo ROI (for smooth 3D directional shading)
        wy_roi = (np.arange(ey0, ey1, dtype=np.float32) / float(s))[:, None]
        wx_roi = (np.arange(ex0, ex1, dtype=np.float32) / float(s))[None, :]

        # Reusable RGB optical shading tones (R, G, B)
        REFR_DARK = np.array([1.00, 0.99, 0.95], dtype=np.float32)   # neutral-warm refractive meniscus shadow
        SPEC_WARM = np.array([1.02, 1.00, 0.93], dtype=np.float32)   # warm ivory specular glint

        # ── 1. Median dorsal/ventral fin fold (crystal-clear membrane + delicate refractive outer rim) ──
        fin_op, fin_bl = self._defocus_weight(self._fin_z, extent=18.0)
        if fin_op > 0.08:
            fin_f = self._fin_mask_roi
            if fin_bl > 0.5:
                fin_f = _fast_blur(fin_f, self._sf(fin_bl))
            # Subtle airy translucent tint
            fin_tint = np.array([224.0, 219.0, 207.0], dtype=np.float32)
            al_f = (fin_f * (0.28 * fin_op))[..., None]
            img = img * (1.0 - al_f) + fin_tint * al_f

            # Razor-delicate double refractive outer finfold margin
            scratch_a.fill(0.0)
            cv2.polylines(scratch_a, [self._fin_outer_roi], False, 1.0,
                          max(1, self._s(0.62)), lineType=cv2.LINE_AA)
            fe = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=max(0.65, self._sf(0.58 + fin_bl * 0.22)))
            fe_halo = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=max(1.8, self._sf(2.1 + fin_bl * 0.28)))
            img -= (fe * (36.0 * fin_op))[..., None] * REFR_DARK
            img += (np.clip(fe_halo - fe * 0.85, 0.0, 1.0) * (12.0 * fin_op))[..., None] * SPEC_WARM

            # Delicate radial actinotrichia rays
            scratch_a.fill(0.0)
            idxs = np.linspace(2, len(self._fin_outer_pts) - 3, 84).astype(int)
            for k in idxs:
                ox, oy = self._fin_outer_pts[k]
                sy = float(self._spine_y_at(ox))
                dx = (ox - min(ox, 895.0)) * 0.4
                dy = oy - sy
                norm = np.hypot(dx, dy) + 1e-6
                cv2.line(scratch_a,
                         (_rx(ox - (dx / norm) * 1.2), _ry(oy - (dy / norm) * 1.2)),
                         (_rx(ox - (dx / norm) * 15.0), _ry(oy - (dy / norm) * 15.0)),
                         1.0, 1, lineType=cv2.LINE_AA)
            img -= ((scratch_a * fin_f) * (8.5 * fin_op))[..., None] * REFR_DARK

        # ── 2. Translucent 3D Cylindrical Body & Sculpted Dorsal/Ventral Meniscus ──
        body_op, _ = self._defocus_weight(0.0, extent=240.0)
        if body_op > 0.08:
            body_f = self._body_mask_roi
            b_dist = self._body_dist_roi
            # True 3D cylindrical thickness profile: dark curved meniscus near skin, warm translucent golden-ivory core!
            cyl_depth = np.clip(b_dist / 16.0, 0.0, 1.0)
            cyl_dome = np.sqrt(cyl_depth)
            # Crisp total-internal-reflection meniscus band right inside dorsal/ventral skin contour
            rim_dark = np.exp(-np.square(b_dist / 4.2)) * body_f
            outer_halo = np.clip(_fast_blur(body_f, self._sf(4.2)) - body_f, 0.0, 1.0)

            # Warm translucent golden-champagne muscle tissue with longitudinal fiber striations
            tex_b = self._body_tex_roi
            body_rgb = np.empty((eh, ew, 3), dtype=np.float32)
            # Subtle warm-amber tone in thick trunk/head, clearing slightly toward thin tail
            trunk_warm = np.clip(1.0 - (wx_roi - 220.0) / 760.0, 0.35, 1.0)
            body_rgb[..., 0] = 200.0 + 18.0 * cyl_dome + tex_b * 7.8
            body_rgb[..., 1] = 190.0 + 16.0 * cyl_dome - 6.0 * trunk_warm + tex_b * 7.2
            body_rgb[..., 2] = 160.0 + 15.0 * cyl_dome - 14.0 * trunk_warm + tex_b * 6.0

            al = (body_f * (0.86 * body_op))[..., None]
            img = img * (1.0 - al) + body_rgb * al

            # Strong curved 3D refractive skin rim (gives unmistakable stereomicroscopy depth!)
            # Slightly stronger along curved dorsal crest (matches reference dark dorsal contour!)
            dorsal_y_map = np.interp(wx_roi[0], self._dorsal_xs, self._dorsal_ys)[None, :]
            dorsal_prox = np.exp(-np.square((wy_roi - dorsal_y_map) / 8.5))
            rim_w = (54.0 + 52.0 * dorsal_prox) * body_op
            img -= (rim_dark * rim_w)[..., None] * REFR_DARK
            img += (outer_halo * (16.0 * body_op))[..., None] * SPEC_WARM

            # Crisp dark outer cuticle boundary line
            scratch_a.fill(0.0)
            cv2.polylines(scratch_a, [self._body_poly_roi], True, 1.0,
                          max(1, self._s(0.80)), lineType=cv2.LINE_AA)
            rim_line = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=max(0.75, self._sf(0.68)))
            img -= (rim_line * (56.0 * body_op))[..., None] * REFR_DARK

        # ── 3. Sculpted Translucent Head, Brain Compartments, MHB Fold & Pharyngeal Arches ──
        brain_op, brain_bl = self._defocus_weight(self._brain_z, extent=35.0)
        if brain_op > 0.08:
            # Translucent forebrain / optic tectum / cerebellum / hindbrain optical depth lobes
            scratch_a.fill(0.0)
            scratch_b.fill(0.0)
            for cx, cy, rx, ry, ang in [
                (134, 214, 21, 13, -24),
                (172, 208, 25, 16, -6),
                (212, 213, 24, 14, 8),
            ]:
                cv2.ellipse(scratch_a, (_rx(cx), _ry(cy)),
                            (self._s(rx), self._s(ry)), ang, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
                cv2.ellipse(scratch_b, (_rx(cx), _ry(cy)),
                            (self._s(rx), self._s(ry)), ang, 0, 360, 1.0, max(1, self._s(0.80)), lineType=cv2.LINE_AA)
            bmask = _fast_blur(scratch_a, self._sf(3.5 + brain_bl * 0.35)) * self._body_mask_roi
            bwall = cv2.GaussianBlur(scratch_b, (0, 0), sigmaX=max(0.9, self._sf(0.95))) * self._body_mask_roi
            # Subtle warm-olive translucency inside neural ventricles + curved refractive lobe walls
            img -= (bmask * (18.0 * brain_op))[..., None] * np.array([0.85, 0.94, 1.15], dtype=np.float32)
            img -= (bwall * (28.0 * brain_op))[..., None] * REFR_DARK

            # Crisp midbrain-hindbrain boundary (MHB) refractive fold + bright edge
            scratch_a.fill(0.0)
            mhb_pts = np.array([
                [_rx(193), _ry(193)], [_rx(187), _ry(210)], [_rx(194), _ry(227)], [_rx(202), _ry(235)],
            ], dtype=np.int32)
            cv2.polylines(scratch_a, [mhb_pts], False, 1.0, max(1, self._s(1.05)), lineType=cv2.LINE_AA)
            mhb = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=max(0.85, self._sf(0.85))) * self._body_mask_roi
            img -= (mhb * (38.0 * brain_op))[..., None] * REFR_DARK

            # Sculpted lower jaw / pharyngeal branchial arches between eye and pericardium
            scratch_a.fill(0.0)
            for j_off in range(4):
                ax0 = 148.0 + j_off * 12.5
                arch_pts = np.array([
                    [_rx(ax0 - 4.0), _ry(266.0 + j_off * 1.5)],
                    [_rx(ax0 + 2.0), _ry(276.0 + j_off * 1.5)],
                    [_rx(ax0 + 9.0), _ry(285.0 + j_off * 1.0)],
                ], dtype=np.int32)
                cv2.polylines(scratch_a, [arch_pts], False, 1.0, max(1, self._s(0.75)), lineType=cv2.LINE_AA)
            arches = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=max(0.8, self._sf(0.82))) * self._body_mask_roi
            img -= (arches * (30.0 * brain_op))[..., None] * REFR_DARK

        # ── 4. Crisp 3D Translucent Chevron V-Somites & Refractive Myosepta ──
        som_op, som_bl = self._defocus_weight(self._somite_z, extent=22.0)
        if som_op > 0.05:
            scratch_a.fill(0.0)
            scratch_b.fill(0.0)
            thick = max(1, self._s(0.82))
            tan_ang = np.tan(np.radians(self._somite_chevron_angle))
            shift = max(1, self._s(1.55))
            f_vals = np.linspace(0.0, 1.0, 11)
            # Graceful curved boomerang chevron aligning organically with ISVs & myotomes!
            curve_f = 0.56 * f_vals + 0.44 * np.power(f_vals, 1.65)

            for si, sx in enumerate(self._somite_xs):
                sy = float(self._spine_y_at(sx))
                y_top = float(self._dorsal_y_at(sx)) + 1.5
                y_bot = float(self._ventral_y_at(sx)) - 1.5
                h_up = max(4.0, sy - y_top)
                h_dn = max(4.0, y_bot - sy)

                xs_up = sx + h_up * tan_ang * curve_f
                ys_up = sy - h_up * f_vals
                xs_dn = sx + h_dn * tan_ang * curve_f
                ys_dn = sy + h_dn * f_vals

                pts_up = np.column_stack([np.rint(xs_up * s) - ex0, np.rint(ys_up * s) - ey0]).astype(np.int32)
                pts_dn = np.column_stack([np.rint(xs_dn * s) - ex0, np.rint(ys_dn * s) - ey0]).astype(np.int32)

                w_som = float(0.82 + 0.24 * (0.5 + 0.5 * np.sin(si * 1.9 + 0.4)))
                cv2.polylines(scratch_a, [pts_up], False, w_som, thick, lineType=cv2.LINE_AA)
                cv2.polylines(scratch_a, [pts_dn], False, w_som, thick, lineType=cv2.LINE_AA)

                pts_up_r = pts_up.copy()
                pts_dn_r = pts_dn.copy()
                pts_up_r[:, 0] += shift
                pts_dn_r[:, 0] += shift
                cv2.polylines(scratch_b, [pts_up_r], False, w_som, thick, lineType=cv2.LINE_AA)
                cv2.polylines(scratch_b, [pts_dn_r], False, w_som, thick, lineType=cv2.LINE_AA)

            blur_s = max(0.65, self._sf(0.68 + som_bl * 0.25))
            dark_l = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=blur_s) * self._muscle_mask_roi
            light_l = cv2.GaussianBlur(scratch_b, (0, 0), sigmaX=blur_s) * self._muscle_mask_roi
            # Crisp high-contrast 3D oblique refractive chevron myosepta (warm dark olive shadow + bright glassy edge!)
            img -= (dark_l * (76.0 * som_op))[..., None] * np.array([0.92, 0.96, 1.06], dtype=np.float32)
            img += (light_l * (40.0 * som_op))[..., None] * SPEC_WARM

        # ── 5. Crystal-Clear Stacked-Vacuole Notochord (Double Refractive Sheath + Coin-Stack Septa) ──
        noto_op, noto_bl = self._defocus_weight(self._noto_z, extent=12.0)
        if noto_op > 0.06:
            n_xs = np.linspace(self._noto_x0, self._noto_x1, 140)
            n_ys = self._spine_y_at(n_xs)
            n_hw = self._noto_hw_at(n_xs)

            top_edge = np.column_stack([np.rint(n_xs * s) - ex0, np.rint((n_ys - n_hw) * s) - ey0]).astype(np.int32)
            bot_edge = np.column_stack([np.rint(n_xs * s) - ex0, np.rint((n_ys + n_hw) * s) - ey0]).astype(np.int32)
            top_in = np.column_stack([np.rint(n_xs * s) - ex0, np.rint((n_ys - n_hw + 1.35) * s) - ey0]).astype(np.int32)
            bot_in = np.column_stack([np.rint(n_xs * s) - ex0, np.rint((n_ys + n_hw - 1.35) * s) - ey0]).astype(np.int32)
            noto_poly = np.vstack([top_edge, bot_edge[::-1]])

            noto_mask = np.zeros((eh, ew), dtype=np.float32)
            cv2.fillPoly(noto_mask, [noto_poly], 1.0, lineType=cv2.LINE_AA)

            # Clear translucent pale-ivory glassy lumen
            noto_tone = np.array([218.0, 213.0, 198.0], dtype=np.float32)
            al_n = (noto_mask * (0.52 * noto_op))[..., None]
            img = img * (1.0 - al_n) + noto_tone * al_n

            # Crisp stacked-coin transverse vacuole cell walls
            scratch_a.fill(0.0)
            scratch_b.fill(0.0)
            cell_xs = np.linspace(self._noto_x0 + 3.0, self._noto_x1 - 3.0, 114)
            rng_n = np.random.default_rng(self._seed + 7777)
            cell_xs += rng_n.uniform(-0.8, 0.8, len(cell_xs))
            septa_thick = max(1, self._s(0.48))

            for ci, cx in enumerate(cell_xs):
                cy = float(self._spine_y_at(cx))
                hw = float(self._noto_hw_at(cx))
                slant = float(rng_n.uniform(-1.1, 1.1))
                bow = float(rng_n.uniform(-1.0, 1.0))
                p0 = (_rx(cx - slant * 0.5), _ry(cy - hw + 0.5))
                pm = (_rx(cx + bow), _ry(cy))
                p1 = (_rx(cx + slant * 0.5), _ry(cy + hw - 0.5))
                cv2.polylines(scratch_a, [np.array([p0, pm, p1], dtype=np.int32)],
                              False, 1.0, septa_thick, lineType=cv2.LINE_AA)
                if ci < len(cell_xs) - 1:
                    vx = 0.5 * (cx + cell_xs[ci + 1])
                    cv2.circle(scratch_b, (_rx(vx), _ry(cy)),
                               max(1, self._s(hw * 0.44)), 1.0, -1, lineType=cv2.LINE_AA)

            septa = cv2.GaussianBlur(scratch_a * noto_mask, (0, 0),
                                     sigmaX=max(0.45, self._sf(0.40 + noto_bl * 0.30)))
            img += ((scratch_b * noto_mask) * (15.0 * noto_op))[..., None] * SPEC_WARM
            img -= (septa * (48.0 * noto_op))[..., None] * REFR_DARK

            # Bold double-walled refractive notochord sheath (dark outer wall + bright inner highlight!)
            scratch_a.fill(0.0)
            scratch_b.fill(0.0)
            cv2.polylines(scratch_a, [top_edge], False, 1.0, max(1, self._s(0.95)), lineType=cv2.LINE_AA)
            cv2.polylines(scratch_a, [bot_edge], False, 1.0, max(1, self._s(0.95)), lineType=cv2.LINE_AA)
            cv2.polylines(scratch_b, [top_in], False, 1.0, max(1, self._s(0.65)), lineType=cv2.LINE_AA)
            cv2.polylines(scratch_b, [bot_in], False, 1.0, max(1, self._s(0.65)), lineType=cv2.LINE_AA)
            sheath_d = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=max(0.62, self._sf(0.55 + noto_bl * 0.25)))
            sheath_b = cv2.GaussianBlur(scratch_b, (0, 0), sigmaX=max(0.62, self._sf(0.55 + noto_bl * 0.25)))
            img -= (sheath_d * (66.0 * noto_op))[..., None] * REFR_DARK
            img += (sheath_b * (24.0 * noto_op))[..., None] * SPEC_WARM

        # ── 6. High-Relief Dark-Rimmed Swim Bladder / Dorsal Gut Cavity ──
        sb_op, sb_bl = self._defocus_weight(self._sb_z, extent=16.0)
        if sb_op > 0.06:
            sbx, sby = _rx(self._sb_x), _ry(self._sb_y)
            sbrx, sbry = self._s(self._sb_rx * 1.18), self._s(self._sb_ry * 1.12)
            pad = sbrx + self._s(16)
            sy0, sy1 = max(0, sby - pad), min(eh, sby + pad)
            sx0, sx1 = max(0, sbx - pad), min(ew, sbx + pad)
            sroi = img[sy0:sy1, sx0:sx1]
            sh_r, sw_r = sroi.shape[:2]
            sb_m = np.zeros((sh_r, sw_r), dtype=np.float32)
            cv2.ellipse(sb_m, (sbx - sx0, sby - sy0), (sbrx, sbry), -4.0, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
            sb_dist = cv2.distanceTransform((sb_m > 0.5).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32) / float(s)
            sb_rim = np.exp(-np.square(sb_dist / 3.8)) * sb_m
            sb_soft = cv2.GaussianBlur(sb_m, (0, 0), sigmaX=max(1.0, self._sf(3.2 + sb_bl * 0.3)))

            # Smoky olive-charcoal total-internal-reflection air-interface wall + luminous interior highlight
            sb_fill = np.array([154.0, 150.0, 134.0], dtype=np.float32)
            al_sb = (sb_soft * (0.58 * sb_op))[..., None]
            sroi[:] = sroi * (1.0 - al_sb) + sb_fill * al_sb

            hl = np.zeros((sh_r, sw_r), dtype=np.float32)
            cv2.ellipse(hl, (sbx - sx0 - self._s(2.0), sby - sy0 + self._s(1.5)),
                        (int(sbrx * 0.54), int(sbry * 0.38)), -4.0, 0, 360, 1.0, -1)
            hl = cv2.GaussianBlur(hl, (0, 0), sigmaX=max(1.0, self._sf(2.6)))
            sroi[:] += (hl * (38.0 * sb_op))[..., None] * SPEC_WARM
            sroi[:] -= (sb_rim * (102.0 * sb_op))[..., None] * REFR_DARK

        # ── 7. Photorealistic 3D Warm Golden-Amber Refractile Yolk Sac & Yolk Extension ──
        yolk_op, yolk_bl = self._defocus_weight(self._yolk_z, extent=90.0)
        if yolk_op > 0.06:
            yf = self._yolk_mask_roi
            y_dist = self._yolk_dist_roi
            # Distinguish thick spherical anterior yolk sac (wx < 405) vs thinner translucent yolk extension (wx >= 405)
            sac_w = np.clip((425.0 - wx_roi) / 55.0, 0.0, 1.0).astype(np.float32)
            # Normalized 3D optical dome thickness inside yolk sac & extension
            max_d = 12.0 + 36.0 * sac_w
            y_dome = np.sqrt(np.clip(y_dist / max_d, 0.0, 1.0))

            # Directional oblique 3D stereomicroscopy lighting: upper-anterior lit warm gold, curved underside deeply shaded!
            dx_y = (wx_roi - self._yolk_cx) / max(self._yolk_rx, 1.0)
            dy_y = (wy_roi - self._yolk_cy) / max(self._yolk_ry, 1.0)
            # Ventral & posterior curved underside meniscus refraction (darkens bottom arc dramatically like reference!)
            underside = np.clip(0.55 + 0.65 * dy_y + 0.18 * dx_y, 0.12, 1.35) * sac_w + 0.55 * (1.0 - sac_w)
            y_meniscus = np.exp(-np.square(y_dist / (4.5 + 7.5 * sac_w))) * yf
            y_deep_rim = np.exp(-np.square(y_dist / (2.2 + 2.6 * sac_w))) * yf
            y_halo = np.clip(_fast_blur(yf, self._sf(4.5)) - yf, 0.0, 1.0)

            # Warm translucent golden-amber / honey-ochre yolk base + rich organic yolk platelets + 3D lipid droplets!
            # Lit upper-middle glows warm honey-gold (~208, 194, 152), curved edges drop smoothly to deep smoky olive-charcoal!
            lit = np.clip(0.32 + 0.72 * y_dome - 0.24 * np.clip(dy_y, 0.0, 1.2) * sac_w, 0.08, 1.08)
            ytex = self._yolk_tex_roi
            g_hi = self._yolk_glob_hi_roi
            g_lo = self._yolk_glob_lo_roi

            yolk_rgb = np.empty((eh, ew, 3), dtype=np.float32)
            # Silky glassy golden-amber yolk sac with crisp glistening 3D lipid droplets!
            ext_clear = (1.0 - sac_w) * 28.0
            yolk_rgb[..., 0] = 94.0 + 114.0 * lit + ext_clear + ytex * 5.2 + g_hi * 44.0 - g_lo * 50.0
            yolk_rgb[..., 1] = 87.0 + 105.0 * lit + ext_clear * 0.96 + ytex * 4.8 + g_hi * 42.0 - g_lo * 48.0
            yolk_rgb[..., 2] = 65.0 + 82.0 * lit + ext_clear * 1.15 + ytex * 3.8 + g_hi * 36.0 - g_lo * 42.0

            al_y = yf * (0.95 * yolk_op)
            if yolk_bl > 0.6:
                al_y = _fast_blur(al_y, self._sf(min(yolk_bl * 0.45, 5.0)))
            al_y3 = al_y[..., None]
            img = img * (1.0 - al_y3) + yolk_rgb * al_y3

            # Deep curved 3D total-internal-reflection meniscus around yolk sac & underside!
            img -= (y_meniscus * underside * (78.0 * yolk_op))[..., None] * REFR_DARK
            img -= (y_deep_rim * (52.0 * yolk_op))[..., None] * REFR_DARK
            img += (y_halo * (16.0 * yolk_op))[..., None] * SPEC_WARM

            # Razor-crisp dark outer yolk sac membrane contour
            scratch_a.fill(0.0)
            cv2.polylines(scratch_a, [self._yolk_poly_roi], True, 1.0,
                          max(1, self._s(0.85)), lineType=cv2.LINE_AA)
            ym_line = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=max(1.0, self._sf(0.95 + yolk_bl * 0.15)))
            img -= (ym_line * (44.0 * yolk_op))[..., None] * REFR_DARK

        # ── 8. Glassy Concentric Otic Vesicle + Dense Refractile Twin Otoliths ──
        otic_op, otic_bl = self._defocus_weight(self._otic_z, extent=24.0)
        if otic_op > 0.08:
            ox, oy = _rx(self._otic_x), _ry(self._otic_y)
            orx, ory = self._s(self._otic_r * 1.28), self._s(self._otic_r * 0.98)
            pad = orx + self._s(10)
            oy0, oy1 = max(0, oy - pad), min(eh, oy + pad)
            ox0, ox1 = max(0, ox - pad), min(ew, ox + pad)
            oroi = img[oy0:oy1, ox0:ox1]
            oh_r, ow_r = oroi.shape[:2]
            om = np.zeros((oh_r, ow_r), dtype=np.float32)
            cv2.ellipse(om, (ox - ox0, oy - oy0), (orx, ory), -12.0, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
            osoft = cv2.GaussianBlur(om, (0, 0), sigmaX=max(1.0, self._sf(2.2 + otic_bl * 0.25)))
            ot_fill = np.array([224.0, 219.0, 206.0], dtype=np.float32)
            al_o = (osoft * (0.34 * otic_op))[..., None]
            oroi[:] = oroi * (1.0 - al_o) + ot_fill * al_o

            # Soft concentric glassy otic vesicle chambers + subtle translucent refractile otoliths
            owall = np.zeros((oh_r, ow_r), dtype=np.float32)
            ohigh = np.zeros((oh_r, ow_r), dtype=np.float32)
            cv2.ellipse(owall, (ox - ox0, oy - oy0), (orx, ory), -12.0, 0, 360, 1.0,
                        max(1, self._s(0.85)), lineType=cv2.LINE_AA)
            cv2.ellipse(owall, (ox - ox0, oy - oy0), (max(2, int(orx * 0.62)), max(2, int(ory * 0.62))),
                        -12.0, 0, 360, 0.55, max(1, self._s(0.65)), lineType=cv2.LINE_AA)
            cv2.ellipse(ohigh, (ox - ox0, oy - oy0), (max(2, int(orx * 0.84)), max(2, int(ory * 0.84))),
                        -12.0, 0, 360, 1.0, max(1, self._s(0.75)), lineType=cv2.LINE_AA)
            owall = cv2.GaussianBlur(owall, (0, 0), sigmaX=max(1.0, self._sf(1.05 + otic_bl * 0.2)))
            ohigh = cv2.GaussianBlur(ohigh, (0, 0), sigmaX=max(0.9, self._sf(0.95 + otic_bl * 0.2)))
            oroi[:] -= (owall * (42.0 * otic_op))[..., None] * REFR_DARK
            oroi[:] += (ohigh * (22.0 * otic_op))[..., None] * SPEC_WARM

            # Delicate translucent refractile twin otolith stones (sagitta & lapillus — optical crystals, not black dots!)
            for dx, dy, rrx, rry, oang in [(-4.4, 2.2, 2.4, 1.9, -15.0), (3.8, 1.4, 2.7, 2.1, 18.0)]:
                px, py = (ox - ox0) + self._s(dx), (oy - oy0) + self._s(dy)
                prx, pry = max(1, self._s(rrx)), max(1, self._s(rry))
                ot_m = np.zeros((oh_r, ow_r), dtype=np.float32)
                cv2.ellipse(ot_m, (px, py), (prx, pry), oang, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
                ot_rim = np.zeros((oh_r, ow_r), dtype=np.float32)
                cv2.ellipse(ot_rim, (px, py), (prx, pry), oang, 0, 360, 1.0,
                            max(1, self._s(0.65)), lineType=cv2.LINE_AA)
                sig_o = max(0.70, self._sf(0.70 + otic_bl * 0.2))
                ot_m = cv2.GaussianBlur(ot_m, (0, 0), sigmaX=sig_o)
                ot_rim = cv2.GaussianBlur(ot_rim, (0, 0), sigmaX=sig_o)
                stone_tone = np.array([128.0, 120.0, 102.0], dtype=np.float32)
                al_st = (ot_m * (0.58 * otic_op))[..., None]
                oroi[:] = oroi * (1.0 - al_st) + stone_tone * al_st
                oroi[:] -= (ot_rim * (38.0 * otic_op))[..., None] * REFR_DARK

        # ── 9. Photorealistic Pigmented Eye (Dark RPE Cup + Subtle Iridophore Sheen + Glassy Spherical Lens) ──
        eye_op, eye_bl = self._defocus_weight(self._eye_z, extent=45.0)
        if eye_op > 0.08:
            ex, ey = _rx(self._eye_x), _ry(self._eye_y)
            erx, ery = self._s(self._eye_radius), self._s(self._eye_radius * 0.92)
            lr = self._s(self._lens_radius)

            pad = erx + self._s(12)
            y0, y1 = max(0, ey - pad), min(eh, ey + pad)
            x0, x1 = max(0, ex - pad), min(ew, ex + pad)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dx = (xx - ex) / max(erx, 1.0)
            dy = (yy - ey) / max(ery, 1.0)
            r_norm = np.hypot(dx, dy)
            r_lens = np.hypot(xx - ex, yy - ey) / max(lr, 1.0)

            # Orbital socket refractive shadow
            socket = np.exp(-np.maximum(0.0, r_norm - 0.95) ** 2 / 0.045) * (r_norm >= 0.95)
            eroi = img[y0:y1, x0:x1]
            eroi -= (socket * (44.0 * eye_op))[..., None] * REFR_DARK

            eye_mask = np.clip((1.02 - r_norm) * 11.0, 0.0, 1.0)
            iris_grain = self._mel_grain_roi[y0:y1, x0:x1]
            hemi_z = np.sqrt(np.clip(1.0 - np.minimum(r_norm, 1.0) ** 2, 0.0, 1.0))

            # Subtle metallic golden-silver iridophore sheen on dorsal-anterior retinal cup + ventral choroid fissure
            sheen = np.clip(-dx * 0.42 - dy * 0.56 + 0.36, 0.0, 1.0) * (1.0 - hemi_z * 0.45) * (0.55 + 0.55 * iris_grain)
            fissure = np.exp(-((dx - 0.05) / 0.13) ** 2) * np.clip((dy - 0.38) / 0.52, 0.0, 1.0)
            outer_rim_dark = np.clip((r_norm - 0.80) * 5.0, 0.0, 1.0)

            rpe_rgb = np.empty((*r_norm.shape, 3), dtype=np.float32)
            rpe_rgb[..., 0] = 20.0 + 34.0 * sheen + 14.0 * hemi_z * iris_grain + 22.0 * fissure - outer_rim_dark * 10.0
            rpe_rgb[..., 1] = 18.0 + 31.0 * sheen + 13.0 * hemi_z * iris_grain + 20.0 * fissure - outer_rim_dark * 9.0
            rpe_rgb[..., 2] = 15.0 + 25.0 * sheen + 11.0 * hemi_z * iris_grain + 16.0 * fissure - outer_rim_dark * 8.0

            # Crystal-clear glassy spherical lens nestled inside the dark retinal cup!
            lens_mask = np.clip((1.02 - r_lens) * 9.0, 0.0, 1.0)
            lens_dome = np.sqrt(np.clip(1.0 - np.minimum(r_lens, 1.0) ** 2, 0.0, 1.0))
            lens_rim = np.exp(-((r_lens - 0.90) / 0.11) ** 2)
            spec = np.exp(-((xx - (ex - lr * 0.30)) ** 2 + (yy - (ey - lr * 0.30)) ** 2)
                          / max(2.0 * (lr * 0.34) ** 2, 1.0))

            lens_rgb = np.empty((*r_norm.shape, 3), dtype=np.float32)
            lens_rgb[..., 0] = 26.0 + 54.0 * lens_dome - 18.0 * lens_rim + spec * 76.0
            lens_rgb[..., 1] = 25.0 + 51.0 * lens_dome - 17.0 * lens_rim + spec * 74.0
            lens_rgb[..., 2] = 22.0 + 44.0 * lens_dome - 15.0 * lens_rim + spec * 68.0

            eye_rgb = rpe_rgb * (1.0 - 0.82 * lens_mask[..., None]) + lens_rgb * (0.82 * lens_mask[..., None])
            al_e = eye_mask * (0.96 * eye_op)
            if eye_bl > 0.5:
                al_e = cv2.GaussianBlur(al_e, (0, 0), sigmaX=self._sf(eye_bl * 0.35))
            al_e3 = al_e[..., None]
            eroi[:] = eroi * (1.0 - al_e3) + eye_rgb * al_e3

        # ── 10. Organic Irregularly Branched Dendritic Melanophores (Deep Sepia-Charcoal Melanin) ──
        mel_op, mel_bl = self._defocus_weight(self._melanophore_z, extent=16.0)
        if mel_op > 0.08:
            body_sharp = np.zeros((eh, ew), dtype=np.float32)
            body_soft = np.zeros((eh, ew), dtype=np.float32)
            yolk_sharp = np.zeros((eh, ew), dtype=np.float32)
            yolk_soft = np.zeros((eh, ew), dtype=np.float32)

            for rec in self._melanophore_dendrites:
                dens = rec["density"]
                if rec["compartment"] == "body":
                    buf = body_sharp if rec["depth_layer"] == 0 else body_soft
                else:
                    buf = yolk_sharp if rec["depth_layer"] == 0 else yolk_soft

                for lx, ly, lrx, lry, la, alpha in rec["lobes"]:
                    cv2.ellipse(
                        buf,
                        (_rx(lx), _ry(ly)),
                        (max(1, self._s(lrx)), max(1, self._s(lry))),
                        float(la), 0, 360,
                        float(dens * alpha), -1, lineType=cv2.LINE_AA,
                    )
                for pts, w_r, alpha in rec["wisps"]:
                    n_p = len(pts)
                    for k in range(n_p - 1):
                        frac = 1.0 - k / max(n_p, 1)
                        p0 = (_rx(pts[k][0]), _ry(pts[k][1]))
                        p1 = (_rx(pts[k + 1][0]), _ry(pts[k + 1][1]))
                        t_px = max(1, self._s(w_r * (0.45 + 0.55 * frac)))
                        cv2.line(buf, p0, p1,
                                 float(dens * alpha * (0.45 + 0.55 * frac)),
                                 t_px, lineType=cv2.LINE_AA)
                for gx, gy, gr, alpha in rec["granules"]:
                    cv2.circle(
                        buf, (_rx(gx), _ry(gy)),
                        max(1, self._s(gr)),
                        float(dens * alpha), -1, lineType=cv2.LINE_AA,
                    )

            sig_sharp = max(0.42, self._sf(0.42 + mel_bl * 0.25))
            sig_soft = max(1.2, self._sf(1.35 + mel_bl * 0.34))

            grain_sharp = self._mel_grain_roi
            grain_soft = 0.80 + 0.24 * grain_sharp

            b_sh = np.clip(cv2.GaussianBlur(body_sharp, (0, 0), sigmaX=sig_sharp) * grain_sharp, 0.0, 1.0)
            b_sf = np.clip(cv2.GaussianBlur(body_soft, (0, 0), sigmaX=sig_soft) * grain_soft, 0.0, 1.0)
            mel_body = np.clip(b_sh + b_sf * 0.72, 0.0, 1.0) * self._mel_body_clip_roi

            y_sh = np.clip(cv2.GaussianBlur(yolk_sharp, (0, 0), sigmaX=sig_sharp * 1.05) * grain_sharp, 0.0, 1.0)
            y_sf = np.clip(cv2.GaussianBlur(yolk_soft, (0, 0), sigmaX=sig_soft * 1.05) * grain_soft, 0.0, 1.0)
            mel_yolk = np.clip(y_sh + y_sf * 0.70, 0.0, 1.0) * self._mel_yolk_clip_roi

            mel_total = np.clip(np.maximum(mel_body, mel_yolk), 0.0, 1.0)
            al_m = ((mel_total ** 0.76) * (0.94 * mel_op))[..., None]
            # Rich organic sepia-charcoal melanin pigment tone
            mel_rgb = np.empty((eh, ew, 3), dtype=np.float32)
            mel_rgb[..., 0] = 24.0 + (1.0 - mel_total) * 32.0
            mel_rgb[..., 1] = 21.0 + (1.0 - mel_total) * 28.0
            mel_rgb[..., 2] = 17.0 + (1.0 - mel_total) * 22.0
            img = img * (1.0 - al_m) + mel_rgb * al_m

        full_rgb[ey0:ey1, ex0:ex1] = np.clip(img, 0, 255).astype(np.uint8)
        return full_rgb

    def _render_bf(self):
        """Brightfield: cached static 3D translucent RGB embryo + dynamic beating
        heart (patched on small ROI) + circulating pale rose-amber elliptical RBCs."""
        focal_z = round(float(self.focal_plane - self.tissue_z), 1)
        mag = self.current_objectiv
        key = (focal_z, mag)
        if key not in self._bf_static_cache:
            if len(self._bf_static_cache) >= 8:
                self._bf_static_cache.clear()
            self._bf_static_cache[key] = self._build_bf_static(focal_z, mag)

        img_rgb = self._bf_static_cache[key].copy()
        s = self.internal_scale
        ih, iw = self._ih, self._iw

        # ── Dynamic Pericardial Cavity & Beating 2-Chamber Heart ──
        h_op, h_bl = self._defocus_weight(self._heart_z, extent=28.0)
        if h_op > 0.08:
            edema = self._pericardial_edema
            pad_x_l = 74.0 + edema * 14.0
            pad_x_r = 46.0 + edema * 10.0
            pad_y = 54.0 + edema * 14.0
            hx0 = max(0, self._s(self._heart_x - pad_x_l))
            hx1 = min(iw, self._s(self._heart_x + pad_x_r))
            hy0 = max(0, self._s(self._heart_y - pad_y))
            hy1 = min(ih, self._s(self._heart_y + pad_y))
            rh, rw = hy1 - hy0, hx1 - hx0
            if rh > 4 and rw > 4:
                roi = img_rgb[hy0:hy1, hx0:hx1].astype(np.float32)

                peri_ctrl = np.array([
                    [164, 284],
                    [178 - edema * 4, 306 + edema * 3],
                    [198 - edema * 4, 329 + edema * 6],
                    [224, 342 + edema * 10],
                    [254 + edema * 3, 343 + edema * 6],
                    [256, 314],
                    [250, 286],
                    [210, 287],
                ], dtype=np.float32)
                peri_poly = np.rint(_catmull_rom(peri_ctrl, samples_per_seg=6, closed=True) * s).astype(np.int32)
                peri_poly[:, 0] -= hx0
                peri_poly[:, 1] -= hy0

                pmask = np.zeros((rh, rw), dtype=np.float32)
                cv2.fillPoly(pmask, [peri_poly], 1.0, lineType=cv2.LINE_AA)
                # Clip pericardial sac smoothly against anterior yolk sac so yolk's curved 3D meniscus stays seamless!
                ex0_b, ey0_b, ex1_b, ey1_b = self._emb_box
                ix0, iy0 = max(hx0, ex0_b), max(hy0, ey0_b)
                ix1, iy1 = min(hx1, ex1_b), min(hy1, ey1_b)
                yolk_clip = np.ones((rh, rw), dtype=np.float32)
                if ix1 > ix0 and iy1 > iy0:
                    yolk_clip[iy0 - hy0:iy1 - hy0, ix0 - hx0:ix1 - hx0] = (
                        1.0 - self._yolk_mask_roi[iy0 - ey0_b:iy1 - ey0_b, ix0 - ex0_b:ix1 - ex0_b]
                    )
                pmask *= yolk_clip
                psoft = cv2.GaussianBlur(pmask, (0, 0), sigmaX=max(1.5, self._sf(2.5 + edema * 0.5))) * yolk_clip
                p_edge = np.clip(pmask - _fast_blur(pmask, self._sf(5.0)), 0.0, 1.0) * yolk_clip
                p_halo = np.clip(_fast_blur(pmask, self._sf(4.5)) - pmask, 0.0, 1.0) * yolk_clip

                # Clear glassy pericardial cavity
                peri_tone = np.array([214.0 + edema * 2.0, 208.0 + edema * 2.0, 194.0 + edema * 2.0], dtype=np.float32)
                al_p = (psoft * h_op * (0.46 + edema * 0.08))[..., None]
                roi = roi * (1.0 - al_p) + peri_tone * al_p

                ventral_arc = np.rint(_catmull_rom(peri_ctrl[:5], samples_per_seg=6, closed=False) * s).astype(np.int32)
                ventral_arc[:, 0] -= hx0
                ventral_arc[:, 1] -= hy0
                pwall = np.zeros((rh, rw), dtype=np.float32)
                cv2.polylines(pwall, [ventral_arc], False, 1.0, max(1, self._s(0.95)), lineType=cv2.LINE_AA)
                pwall = cv2.GaussianBlur(pwall, (0, 0), sigmaX=max(0.85, self._sf(0.85))) * yolk_clip
                roi -= (p_edge * (32.0 * h_op) + pwall * (42.0 * h_op))[..., None]
                roi += (p_halo * (12.0 * h_op))[..., None]

                v_r, _ = self._ventricle_state()
                a_r, _ = self._atrium_state()
                v_scale = v_r / max(self._vent_r0, 1e-6)
                a_scale = a_r / max(self._atri_r0, 1e-6)

                vent_poly = self._chamber_polygon(
                    self._vent_x, self._vent_y, self._vent_rx0, self._vent_ry0,
                    self._vent_angle_deg, self._vent_wobble, scale=v_scale, ox=hx0, oy=hy0)
                atri_poly = self._chamber_polygon(
                    self._atri_x, self._atri_y, self._atri_rx0, self._atri_ry0,
                    self._atri_angle_deg, self._atri_wobble, scale=a_scale, ox=hx0, oy=hy0)

                heart_fill = np.zeros((rh, rw), dtype=np.float32)
                heart_wall = np.zeros((rh, rw), dtype=np.float32)
                cv2.fillPoly(heart_fill, [atri_poly], 0.72, lineType=cv2.LINE_AA)
                cv2.fillPoly(heart_fill, [vent_poly], 1.0, lineType=cv2.LINE_AA)
                cv2.polylines(heart_wall, [atri_poly], True, 0.75,
                              max(1, self._s(0.90)), lineType=cv2.LINE_AA)
                cv2.polylines(heart_wall, [vent_poly], True, 0.95,
                              max(1, self._s(1.15)), lineType=cv2.LINE_AA)

                bx = self._s(self._bulb_x) - hx0
                by = self._s(self._bulb_y) - hy0
                cv2.ellipse(heart_fill, (bx, by),
                            (max(1, self._s(self._bulb_rx)), max(1, self._s(self._bulb_ry))),
                            -70.0, 0, 360, 0.52, -1, lineType=cv2.LINE_AA)

                sig_h = max(1.1, self._sf(1.25 + h_bl * 0.32))
                heart_fill = cv2.GaussianBlur(heart_fill, (0, 0), sigmaX=sig_h)
                heart_wall = cv2.GaussianBlur(heart_wall, (0, 0), sigmaX=sig_h)

                # Translucent hemoglobin-blushed chambers + crisp refractive myocardial wall
                al_hf = (heart_fill * (0.28 * h_op))[..., None]
                blood_tint = np.array([192.0, 152.0, 138.0], dtype=np.float32)
                roi = roi * (1.0 - al_hf) + blood_tint * al_hf
                roi -= (heart_wall * (36.0 * h_op))[..., None] * np.array([0.88, 1.00, 1.06], dtype=np.float32)
                img_rgb[hy0:hy1, hx0:hx1] = np.clip(roi, 0, 255).astype(np.uint8)

        # ── Dynamic Circulating Elliptical RBCs (subtle translucent pale rose-amber discs) ──
        if mag >= 10:
            rbc_xs, rbc_ys, rbc_zs = self._rbc_positions()
            contrast = 0.44 if mag <= 10 else (0.64 if mag == 20 else 0.92)
            for i in range(self._n_rbc):
                rop, _ = self._defocus_weight(rbc_zs[i], extent=12.0 if mag <= 10 else 2.5)
                if rop < 0.15:
                    continue
                rx = self._s(rbc_xs[i])
                ry = self._s(rbc_ys[i])
                if rx < 0 or rx >= iw or ry < 0 or ry >= ih:
                    continue
                r_maj = max(1, self._s(self._rbc_size[i] * 1.18))
                r_min = max(1, self._s(self._rbc_size[i] * 0.72))
                ang = 85.0 if self._rbc_ptype[i] == 2 else 3.0
                w_c = rop * contrast
                r_c = int(np.clip(186.0 - 46.0 * w_c, 112, 198))
                g_c = int(np.clip(164.0 - 54.0 * w_c, 84, 182))
                b_c = int(np.clip(142.0 - 52.0 * w_c, 70, 162))
                cv2.ellipse(img_rgb, (rx, ry), (r_maj, r_min), ang, 0, 360,
                            (r_c, g_c, b_c), -1, lineType=cv2.LINE_AA)

        return img_rgb

    # ── Unified Transmitted Condenser Optics (Physical OpticalPathField) ──

    def _build_tx_static(self, focal_key, mag):
        """Build cached float32 (opd, absorb, scatter) strictly inside tight embryo ROI."""
        s = self.internal_scale
        ex0, ey0, ex1, ey1 = self._emb_box
        eh, ew = ey1 - ey0, ex1 - ex0

        opd = np.zeros((eh, ew), dtype=np.float32)
        absorb = np.zeros((eh, ew), dtype=np.float32)
        scatter = np.zeros((eh, ew), dtype=np.float32)

        scratch_a = np.zeros((eh, ew), dtype=np.float32)
        scratch_b = np.zeros((eh, ew), dtype=np.float32)

        def _rx(wx):
            return self._s(wx) - ex0

        def _ry(wy):
            return self._s(wy) - ey0

        # ── 1. Median dorsal/ventral/caudal fin fold + actinotrichia rays ──
        fin_op, fin_bl = self._defocus_weight(self._fin_z, extent=18.0)
        if fin_op > 0.08:
            fin_f = self._fin_mask_roi
            if fin_bl > 0.5:
                fin_f = _fast_blur(fin_f, self._sf(fin_bl))
            opd += fin_f * np.float32(0.14 * fin_op)
            absorb += fin_f * np.float32(0.03 * fin_op)

            scratch_a.fill(0.0)
            cv2.polylines(scratch_a, [self._fin_outer_roi], False, 1.0,
                          max(1, self._s(0.55)), lineType=cv2.LINE_AA)
            fe = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=max(0.75, self._sf(0.65 + fin_bl * 0.25)))
            opd += fe * np.float32(0.16 * fin_op)
            absorb += fe * np.float32(0.14 * fin_op)
            scatter += fe * np.float32(0.24 * fin_op)

            scratch_a.fill(0.0)
            idxs = np.linspace(2, len(self._fin_outer_pts) - 3, 76).astype(int)
            for k in idxs:
                ox, oy = self._fin_outer_pts[k]
                sy = float(self._spine_y_at(ox))
                dx = (ox - min(ox, 895.0)) * 0.4
                dy = oy - sy
                norm = np.hypot(dx, dy) + 1e-6
                cv2.line(scratch_a,
                         (_rx(ox - (dx / norm) * 1.2), _ry(oy - (dy / norm) * 1.2)),
                         (_rx(ox - (dx / norm) * 14.5), _ry(oy - (dy / norm) * 14.5)),
                         1.0, 1, lineType=cv2.LINE_AA)
            rays = scratch_a * fin_f
            opd += rays * np.float32(0.09 * fin_op)
            scatter += rays * np.float32(0.16 * fin_op)

        # ── 2. Cylindrical translucent trunk & head body ──
        body_op, _ = self._defocus_weight(0.0, extent=240.0)
        if body_op > 0.08:
            body_f = self._body_mask_roi
            body_deep = _fast_blur(body_f, self._sf(9.0))
            body_soft = _fast_blur(body_f, self._sf(5.5))
            edge_band = np.clip(body_f - body_soft, 0.0, 1.0)

            cyl_prof = np.sqrt(np.clip(body_deep, 0.0, 1.0))
            opd += body_f * (np.float32(0.28) + np.float32(0.42) * cyl_prof + self._body_tex_roi * np.float32(0.045)) * np.float32(body_op)
            absorb += body_f * np.float32(0.08 * body_op) + edge_band * np.float32(0.24 * body_op)
            scatter += edge_band * np.float32(0.22 * body_op)

            scratch_a.fill(0.0)
            cv2.polylines(scratch_a, [self._body_poly_roi], True, 1.0,
                          max(1, self._s(0.55)), lineType=cv2.LINE_AA)
            rim = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=max(0.85, self._sf(0.75)))
            opd += rim * np.float32(0.16 * body_op)
            absorb += rim * np.float32(0.22 * body_op)
            scatter += rim * np.float32(0.32 * body_op)

        # ── 3. Brain translucent compartments & MHB fold ──
        brain_op, brain_bl = self._defocus_weight(self._brain_z, extent=35.0)
        if brain_op > 0.08:
            scratch_a.fill(0.0)
            for cx, cy, rx, ry, ang in [
                (136, 214, 22, 14, -22),
                (174, 208, 25, 16, -5),
                (212, 214, 24, 15, 10),
            ]:
                cv2.ellipse(scratch_a, (_rx(cx), _ry(cy)),
                            (self._s(rx), self._s(ry)), ang, 0, 360, 1.0, -1)
            bmask = _fast_blur(scratch_a, self._sf(4.0 + brain_bl * 0.4)) * self._body_mask_roi
            opd += bmask * np.float32(0.14 * brain_op)
            absorb += bmask * np.float32(0.08 * brain_op)

            scratch_a.fill(0.0)
            mhb_pts = np.array([
                [_rx(192), _ry(194)], [_rx(188), _ry(210)], [_rx(195), _ry(226)],
            ], dtype=np.int32)
            cv2.polylines(scratch_a, [mhb_pts], False, 1.0, max(1, self._s(0.9)), lineType=cv2.LINE_AA)
            mhb = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=max(0.9, self._sf(0.9)))
            opd -= mhb * np.float32(0.14 * brain_op)
            absorb += mhb * np.float32(0.18 * brain_op)
            scatter += mhb * np.float32(0.16 * brain_op)

        # ── 4. Fine chevron V-somite myotomes ──
        som_op, som_bl = self._defocus_weight(self._somite_z, extent=22.0)
        if som_op > 0.05:
            scratch_a.fill(0.0)
            scratch_b.fill(0.0)
            thick = max(1, self._s(0.7))
            tan_ang = np.tan(np.radians(self._somite_chevron_angle))
            shift = max(1, self._s(1.2))
            f_vals = np.linspace(0.0, 1.0, 7)
            curve_f = 0.85 * f_vals + 0.15 * np.sin(0.5 * np.pi * f_vals)

            for sx in self._somite_xs:
                sy = float(self._spine_y_at(sx))
                y_top = float(self._dorsal_y_at(sx)) + 1.0
                y_bot = float(self._ventral_y_at(sx)) - 1.0
                h_up = max(4.0, sy - y_top)
                h_dn = max(4.0, y_bot - sy)

                xs_up = sx + h_up * tan_ang * curve_f
                ys_up = sy - h_up * f_vals
                xs_dn = sx + h_dn * tan_ang * curve_f
                ys_dn = sy + h_dn * f_vals

                pts_up = np.column_stack([np.rint(xs_up * s) - ex0, np.rint(ys_up * s) - ey0]).astype(np.int32)
                pts_dn = np.column_stack([np.rint(xs_dn * s) - ex0, np.rint(ys_dn * s) - ey0]).astype(np.int32)
                cv2.polylines(scratch_a, [pts_up], False, 1.0, thick, lineType=cv2.LINE_AA)
                cv2.polylines(scratch_a, [pts_dn], False, 1.0, thick, lineType=cv2.LINE_AA)
                pts_up[:, 0] += shift
                pts_dn[:, 0] += shift
                cv2.polylines(scratch_b, [pts_up], False, 1.0, thick, lineType=cv2.LINE_AA)
                cv2.polylines(scratch_b, [pts_dn], False, 1.0, thick, lineType=cv2.LINE_AA)

            blur_s = max(0.50, self._sf(0.50 + som_bl * 0.25))
            dark_l = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=blur_s) * self._muscle_mask_roi
            light_l = cv2.GaussianBlur(scratch_b, (0, 0), sigmaX=blur_s) * self._muscle_mask_roi
            opd += (light_l * np.float32(0.14) - dark_l * np.float32(0.24)) * np.float32(som_op)
            absorb += dark_l * np.float32(0.20 * som_op)
            scatter += dark_l * np.float32(0.28 * som_op)

        # ── 5. Glassy vacuolated notochord ──
        noto_op, noto_bl = self._defocus_weight(self._noto_z, extent=12.0)
        if noto_op > 0.06:
            n_xs = np.linspace(self._noto_x0, self._noto_x1, 120)
            n_ys = self._spine_y_at(n_xs)
            n_hw = self._noto_hw_at(n_xs)

            top_edge = np.column_stack([np.rint(n_xs * s) - ex0, np.rint((n_ys - n_hw) * s) - ey0]).astype(np.int32)
            bot_edge = np.column_stack([np.rint(n_xs * s) - ex0, np.rint((n_ys + n_hw) * s) - ey0]).astype(np.int32)
            noto_poly = np.vstack([top_edge, bot_edge[::-1]])

            noto_mask = np.zeros((eh, ew), dtype=np.float32)
            cv2.fillPoly(noto_mask, [noto_poly], 1.0, lineType=cv2.LINE_AA)
            opd += noto_mask * np.float32(0.24 * noto_op)

            scratch_a.fill(0.0)
            scratch_b.fill(0.0)
            cell_xs = np.linspace(self._noto_x0 + 4.0, self._noto_x1 - 4.0, 92)
            rng_n = np.random.default_rng(self._seed + 7777)
            cell_xs += rng_n.uniform(-1.0, 1.0, len(cell_xs))
            septa_thick = max(1, self._s(0.42))

            for ci, cx in enumerate(cell_xs):
                cy = float(self._spine_y_at(cx))
                hw = float(self._noto_hw_at(cx))
                slant = float(rng_n.uniform(-1.4, 1.4))
                bow = float(rng_n.uniform(-1.2, 1.2))
                p0 = (_rx(cx - slant * 0.5), _ry(cy - hw + 0.5))
                pm = (_rx(cx + bow), _ry(cy))
                p1 = (_rx(cx + slant * 0.5), _ry(cy + hw - 0.5))
                cv2.polylines(scratch_a, [np.array([p0, pm, p1], dtype=np.int32)],
                              False, 1.0, septa_thick, lineType=cv2.LINE_AA)
                if ci < len(cell_xs) - 1:
                    vx = 0.5 * (cx + cell_xs[ci + 1])
                    cv2.circle(scratch_b, (_rx(vx), _ry(cy)),
                               max(1, self._s(hw * 0.42)), 1.0, -1, lineType=cv2.LINE_AA)

            septa = cv2.GaussianBlur(scratch_a * noto_mask, (0, 0),
                                     sigmaX=max(0.55, self._sf(0.48 + noto_bl * 0.35)))
            opd += (scratch_b * noto_mask) * np.float32(0.11 * noto_op) - septa * np.float32(0.16 * noto_op)
            absorb += septa * np.float32(0.14 * noto_op)
            scatter += septa * np.float32(0.18 * noto_op)

            scratch_a.fill(0.0)
            cv2.polylines(scratch_a, [top_edge], False, 1.0, max(1, self._s(0.65)), lineType=cv2.LINE_AA)
            cv2.polylines(scratch_a, [bot_edge], False, 1.0, max(1, self._s(0.65)), lineType=cv2.LINE_AA)
            sheath = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=max(0.75, self._sf(0.65 + noto_bl * 0.25)))
            opd += sheath * np.float32(0.22 * noto_op)
            absorb += sheath * np.float32(0.22 * noto_op)
            scatter += sheath * np.float32(0.28 * noto_op)

        # ── 6. Swim bladder primordia ──
        sb_op, sb_bl = self._defocus_weight(self._sb_z, extent=16.0)
        if sb_op > 0.06:
            sbx, sby = _rx(self._sb_x), _ry(self._sb_y)
            sbrx, sbry = self._s(self._sb_rx), self._s(self._sb_ry)
            pad = sbrx + self._s(14)
            sy0, sy1 = max(0, sby - pad), min(eh, sby + pad)
            sx0, sx1 = max(0, sbx - pad), min(ew, sbx + pad)
            sh_r, sw_r = sy1 - sy0, sx1 - sx0
            sb_m = np.zeros((sh_r, sw_r), dtype=np.float32)
            cv2.ellipse(sb_m, (sbx - sx0, sby - sy0), (sbrx, sbry), -4.0, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
            sb_soft = cv2.GaussianBlur(sb_m, (0, 0), sigmaX=max(1.0, self._sf(3.5 + sb_bl * 0.3)))
            sb_rim = np.clip(sb_m - sb_soft, 0.0, 1.0)
            opd[sy0:sy1, sx0:sx1] += sb_soft * np.float32(0.32 * sb_op)
            absorb[sy0:sy1, sx0:sx1] += (sb_soft * np.float32(0.14) + sb_rim * np.float32(0.45)) * np.float32(sb_op)
            scatter[sy0:sy1, sx0:sx1] += sb_rim * np.float32(0.42 * sb_op)

        # ── 7. Dense granular yolk sac & tapered yolk extension ──
        yolk_op, yolk_bl = self._defocus_weight(self._yolk_z, extent=90.0)
        if yolk_op > 0.06:
            yf = self._yolk_mask_roi
            y_deep = _fast_blur(yf, self._sf(17.0))
            y_rim = np.clip(yf - _fast_blur(yf, self._sf(7.5)), 0.0, 1.0)
            al_y = yf * np.float32(yolk_op)
            if yolk_bl > 0.6:
                al_y = _fast_blur(al_y, self._sf(min(yolk_bl * 0.45, 5.0)))

            ytex = self._yolk_tex_roi
            opd += al_y * (np.float32(0.54) + np.float32(0.40) * y_deep + np.float32(0.14) * ytex)
            absorb += al_y * (np.float32(0.46) + np.float32(0.36) * (np.float32(1.0) - y_deep) + np.float32(0.18) * np.maximum(-ytex, np.float32(0.0)))
            absorb += y_rim * np.float32(0.56 * yolk_op)
            scatter += al_y * (np.float32(0.46) + np.float32(0.32) * np.abs(ytex)) + y_rim * np.float32(0.44 * yolk_op)

            scratch_a.fill(0.0)
            cv2.polylines(scratch_a, [self._yolk_poly_roi], True, 1.0,
                          max(1, self._s(0.7)), lineType=cv2.LINE_AA)
            ym_line = cv2.GaussianBlur(scratch_a, (0, 0), sigmaX=max(0.95, self._sf(0.9 + yolk_bl * 0.15)))
            opd += ym_line * np.float32(0.20 * yolk_op)
            absorb += ym_line * np.float32(0.28 * yolk_op)
            scatter += ym_line * np.float32(0.34 * yolk_op)

        # ── 8. Transparent otic vesicle + twin mineralized high-OPD/absorb otoliths ──
        otic_op, otic_bl = self._defocus_weight(self._otic_z, extent=24.0)
        if otic_op > 0.08:
            ox, oy = _rx(self._otic_x), _ry(self._otic_y)
            orx, ory = self._s(self._otic_r * 1.25), self._s(self._otic_r * 0.95)
            pad = orx + self._s(8)
            oy0, oy1 = max(0, oy - pad), min(eh, oy + pad)
            ox0, ox1 = max(0, ox - pad), min(ew, ox + pad)
            oh_r, ow_r = oy1 - oy0, ox1 - ox0
            om = np.zeros((oh_r, ow_r), dtype=np.float32)
            cv2.ellipse(om, (ox - ox0, oy - oy0), (orx, ory), -12.0, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
            osoft = cv2.GaussianBlur(om, (0, 0), sigmaX=max(1.2, self._sf(2.4 + otic_bl * 0.25)))
            opd[oy0:oy1, ox0:ox1] -= osoft * np.float32(0.16 * otic_op)

            owall = np.zeros((oh_r, ow_r), dtype=np.float32)
            cv2.ellipse(owall, (ox - ox0, oy - oy0), (orx, ory), -12.0, 0, 360, 1.0,
                        max(1, self._s(0.65)), lineType=cv2.LINE_AA)
            owall = cv2.GaussianBlur(owall, (0, 0), sigmaX=max(0.8, self._sf(0.75 + otic_bl * 0.2)))
            opd[oy0:oy1, ox0:ox1] += owall * np.float32(0.22 * otic_op)
            absorb[oy0:oy1, ox0:ox1] += owall * np.float32(0.22 * otic_op)
            scatter[oy0:oy1, ox0:ox1] += owall * np.float32(0.32 * otic_op)

            for dx_o, dy_o, rrx, rry, oang in [(-4.2, 2.2, 2.2, 1.8, -15.0), (3.8, 1.4, 2.6, 2.0, 18.0)]:
                px, py = (ox - ox0) + self._s(dx_o), (oy - oy0) + self._s(dy_o)
                prx, pry = max(1, self._s(rrx)), max(1, self._s(rry))
                ot_m = np.zeros((oh_r, ow_r), dtype=np.float32)
                cv2.ellipse(ot_m, (px, py), (prx, pry), oang, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
                ot_rim = np.zeros((oh_r, ow_r), dtype=np.float32)
                cv2.ellipse(ot_rim, (px, py), (prx, pry), oang, 0, 360, 1.0,
                            max(1, self._s(0.60)), lineType=cv2.LINE_AA)
                sig_o = max(0.55, self._sf(0.5 + otic_bl * 0.2))
                ot_m = cv2.GaussianBlur(ot_m, (0, 0), sigmaX=sig_o)
                ot_rim = cv2.GaussianBlur(ot_rim, (0, 0), sigmaX=sig_o)
                opd[oy0:oy1, ox0:ox1] += ot_m * np.float32(0.90 * otic_op)
                absorb[oy0:oy1, ox0:ox1] += (ot_m * np.float32(1.55) + ot_rim * np.float32(0.65)) * np.float32(otic_op)
                scatter[oy0:oy1, ox0:ox1] += (ot_m * np.float32(0.95) + ot_rim * np.float32(0.85)) * np.float32(otic_op)

        # ── 9. Pigmented Eye (strongly absorbing pupil/RPE + metallic high-scatter iridophore iris) ──
        eye_op, eye_bl = self._defocus_weight(self._eye_z, extent=45.0)
        if eye_op > 0.08:
            ex, ey = _rx(self._eye_x), _ry(self._eye_y)
            erx, ery = self._s(self._eye_radius), self._s(self._eye_radius * 0.92)
            lr = self._s(self._lens_radius)

            pad = erx + self._s(10)
            y0, y1 = max(0, ey - pad), min(eh, ey + pad)
            x0, x1 = max(0, ex - pad), min(ew, ex + pad)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dx_e = (xx - ex) / max(erx, 1.0)
            dy_e = (yy - ey) / max(ery, 1.0)
            r_norm = np.hypot(dx_e, dy_e)
            r_lens = np.hypot(xx - ex, yy - ey) / max(lr, 1.0)

            socket = np.exp(-np.maximum(0.0, r_norm - 0.96) ** 2 / 0.05) * (r_norm >= 0.96)
            absorb[y0:y1, x0:x1] += socket * np.float32(0.28 * eye_op)

            eye_mask = np.clip((1.02 - r_norm) * 14.0, 0.0, 1.0)
            al_e = eye_mask * np.float32(eye_op)
            if eye_bl > 0.5:
                al_e = cv2.GaussianBlur(al_e, (0, 0), sigmaX=self._sf(eye_bl * 0.35))

            iris_band = np.exp(-((r_norm - 0.70) / 0.17) ** 2)
            iris_grain = self._mel_grain_roi[y0:y1, x0:x1]
            iris_dir = 0.62 + 0.50 * np.clip(dx_e * 0.55 + dy_e * 0.55 + 0.35, 0.0, 1.0)
            iris_sheen = iris_band * iris_dir * (0.60 + 0.65 * iris_grain)

            lens_mask = np.clip((1.02 - r_lens) * 12.0, 0.0, 1.0)
            lens_dome = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(r_lens, 1.0) ** 2))
            lens_rim = np.exp(-((r_lens - 0.94) / 0.08) ** 2)

            eye_opd = (
                np.float32(0.42) * np.sqrt(np.maximum(0.0, 1.0 - np.minimum(r_norm, 1.0) ** 2))
                + np.float32(0.68) * lens_dome * lens_mask
                + np.float32(0.22) * lens_rim
            )
            # Jet-black RPE & pupil (absorb ~ 3.6) with shimmering lighter iridophore iris band
            eye_abs = (
                np.float32(3.55)
                - np.float32(1.95) * np.clip(iris_sheen, 0.0, 1.15) * (np.float32(1.0) - lens_mask)
                + np.float32(0.65) * lens_mask
            )
            # Metallic high-scatter iridophore iris rim + glistening lens rim
            eye_sct = (
                np.float32(1.45) * iris_sheen * (np.float32(1.0) - lens_mask)
                + np.float32(0.85) * lens_rim
                + np.float32(0.18) * eye_mask
            )

            opd[y0:y1, x0:x1] = opd[y0:y1, x0:x1] * (np.float32(1.0) - al_e) + eye_opd * al_e
            absorb[y0:y1, x0:x1] = absorb[y0:y1, x0:x1] * (np.float32(1.0) - al_e) + np.maximum(eye_abs, np.float32(0.4)) * al_e
            scatter[y0:y1, x0:x1] = scatter[y0:y1, x0:x1] * (np.float32(1.0) - al_e) + eye_sct * al_e

        # ── 10. Branching stellate melanophores (high optical absorption) ──
        mel_op, mel_bl = self._defocus_weight(self._melanophore_z, extent=16.0)
        if mel_op > 0.08:
            body_sharp = np.zeros((eh, ew), dtype=np.float32)
            body_soft = np.zeros((eh, ew), dtype=np.float32)
            yolk_sharp = np.zeros((eh, ew), dtype=np.float32)
            yolk_soft = np.zeros((eh, ew), dtype=np.float32)

            for rec in self._melanophore_dendrites:
                dens = rec["density"]
                if rec["compartment"] == "body":
                    buf = body_sharp if rec["depth_layer"] == 0 else body_soft
                else:
                    buf = yolk_sharp if rec["depth_layer"] == 0 else yolk_soft

                for lx, ly, lrx, lry, la, alpha in rec["lobes"]:
                    cv2.ellipse(
                        buf, (_rx(lx), _ry(ly)),
                        (max(1, self._s(lrx)), max(1, self._s(lry))),
                        float(la), 0, 360, float(dens * alpha), -1, lineType=cv2.LINE_AA,
                    )
                for pts, w_r, alpha in rec["wisps"]:
                    n_p = len(pts)
                    for k in range(n_p - 1):
                        frac = 1.0 - k / max(n_p, 1)
                        p0 = (_rx(pts[k][0]), _ry(pts[k][1]))
                        p1 = (_rx(pts[k + 1][0]), _ry(pts[k + 1][1]))
                        t_px = max(1, self._s(w_r * (0.45 + 0.55 * frac)))
                        cv2.line(buf, p0, p1,
                                 float(dens * alpha * (0.40 + 0.60 * frac)),
                                 t_px, lineType=cv2.LINE_AA)
                for gx, gy, gr, alpha in rec["granules"]:
                    cv2.circle(
                        buf, (_rx(gx), _ry(gy)),
                        max(1, self._s(gr)), float(dens * alpha), -1, lineType=cv2.LINE_AA,
                    )

            sig_sharp = max(0.45, self._sf(0.48 + mel_bl * 0.26))
            sig_soft = max(1.3, self._sf(1.45 + mel_bl * 0.36))
            grain_sharp = self._mel_grain_roi
            grain_soft = 0.80 + 0.24 * grain_sharp

            b_sh = np.clip(cv2.GaussianBlur(body_sharp, (0, 0), sigmaX=sig_sharp) * grain_sharp, 0.0, 1.0)
            b_sf = np.clip(cv2.GaussianBlur(body_soft, (0, 0), sigmaX=sig_soft) * grain_soft, 0.0, 1.0)
            mel_body = np.clip(b_sh + b_sf * 0.72, 0.0, 1.0) * self._mel_body_clip_roi

            y_sh = np.clip(cv2.GaussianBlur(yolk_sharp, (0, 0), sigmaX=sig_sharp * 1.1) * grain_sharp, 0.0, 1.0)
            y_sf = np.clip(cv2.GaussianBlur(yolk_soft, (0, 0), sigmaX=sig_soft * 1.1) * grain_soft, 0.0, 1.0)
            mel_yolk = np.clip(y_sh + y_sf * 0.70, 0.0, 1.0) * self._mel_yolk_clip_roi

            mel_total = np.clip(np.maximum(mel_body, mel_yolk), 0.0, 1.0)
            absorb += np.power(mel_total, np.float32(0.80)) * np.float32(3.15 * mel_op)
            opd += mel_total * np.float32(0.22 * mel_op)
            scatter += mel_total * np.float32(0.30 * mel_op)

        return opd, absorb, scatter

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Return viewport-space 48 hpf zebrafish OpticalPathField(opd, absorb, scatter)
        with cached static anatomy + live beating pericardial heart & circulating RBCs."""
        focal_z = round(float(self.focal_plane - self.tissue_z), 1)
        mag = self.current_objectiv
        key = (focal_z, mag)
        if key not in self._tx_static_cache:
            if len(self._tx_static_cache) >= 8:
                self._tx_static_cache.clear()
            self._tx_static_cache[key] = self._build_tx_static(focal_z, mag)

        opd_roi, abs_roi, sct_roi = self._tx_static_cache[key]

        s = self.internal_scale
        fov_world = self._FOV_MAP.get(mag, 512)
        fov_int = fov_world * s
        ih, iw = self._ih, self._iw
        out_w, out_h = self.viewport_width, self.viewport_height

        cx = (int(self.camera_offset[0]) + out_w // 2) * s
        cy = (int(self.camera_offset[1]) + out_h // 2) * s
        half = fov_int // 2
        ox = max(0, min(cx - half, iw - fov_int))
        oy = max(0, min(cy - half, ih - fov_int))

        opd_crop = np.zeros((fov_int, fov_int), dtype=np.float32)
        abs_crop = np.zeros((fov_int, fov_int), dtype=np.float32)
        sct_crop = np.zeros((fov_int, fov_int), dtype=np.float32)

        # Blit intersection of cached embryo ROI into viewport crop (zero full-canvas copy!)
        ex0, ey0, ex1, ey1 = self._emb_box
        ix0, iy0 = max(ox, ex0), max(oy, ey0)
        ix1, iy1 = min(ox + fov_int, ex1), min(oy + fov_int, ey1)
        if ix1 > ix0 and iy1 > iy0:
            opd_crop[iy0 - oy:iy1 - oy, ix0 - ox:ix1 - ox] = opd_roi[iy0 - ey0:iy1 - ey0, ix0 - ex0:ix1 - ex0]
            abs_crop[iy0 - oy:iy1 - oy, ix0 - ox:ix1 - ox] = abs_roi[iy0 - ey0:iy1 - ey0, ix0 - ex0:ix1 - ex0]
            sct_crop[iy0 - oy:iy1 - oy, ix0 - ox:ix1 - ox] = sct_roi[iy0 - ey0:iy1 - ey0, ix0 - ex0:ix1 - ex0]

        # ── Live Dynamic Pericardial Cavity & Beating 2-Chamber Heart ──
        h_op, h_bl = self._defocus_weight(self._heart_z, extent=28.0)
        if h_op > 0.08:
            edema = self._pericardial_edema
            pad_w = 52.0 + edema * 14.0
            hx0 = max(ox, self._s(self._heart_x - pad_w))
            hx1 = min(ox + fov_int, self._s(self._heart_x + pad_w))
            hy0 = max(oy, self._s(self._heart_y - pad_w))
            hy1 = min(oy + fov_int, self._s(self._heart_y + pad_w))
            rh, rw = hy1 - hy0, hx1 - hx0
            if rh > 4 and rw > 4:
                peri_ctrl = np.array([
                    [184 - edema * 4, 289],
                    [196 - edema * 5, 314 + edema * 4],
                    [216, 336 + edema * 9],
                    [244 + edema * 4, 340 + edema * 8],
                    [254 + edema * 3, 316 + edema * 3],
                    [250, 287],
                ], dtype=np.float32)
                peri_poly = np.rint(_catmull_rom(peri_ctrl, samples_per_seg=6, closed=True) * s).astype(np.int32)
                peri_poly[:, 0] -= hx0
                peri_poly[:, 1] -= hy0

                pwall = np.zeros((rh, rw), dtype=np.float32)
                cv2.polylines(pwall, [peri_poly], True, 1.0, max(1, self._s(0.6)), lineType=cv2.LINE_AA)
                pwall = cv2.GaussianBlur(pwall, (0, 0), sigmaX=max(1.5, self._sf(1.6)))

                v_r, _ = self._ventricle_state()
                a_r, _ = self._atrium_state()
                v_scale = v_r / max(self._vent_r0, 1e-6)
                a_scale = a_r / max(self._atri_r0, 1e-6)

                vent_poly = self._chamber_polygon(
                    self._vent_x, self._vent_y, self._vent_rx0, self._vent_ry0,
                    self._vent_angle_deg, self._vent_wobble, scale=v_scale, ox=hx0, oy=hy0)
                atri_poly = self._chamber_polygon(
                    self._atri_x, self._atri_y, self._atri_rx0, self._atri_ry0,
                    self._atri_angle_deg, self._atri_wobble, scale=a_scale, ox=hx0, oy=hy0)

                heart_fill = np.zeros((rh, rw), dtype=np.float32)
                heart_wall = np.zeros((rh, rw), dtype=np.float32)
                cv2.fillPoly(heart_fill, [atri_poly], 0.65, lineType=cv2.LINE_AA)
                cv2.fillPoly(heart_fill, [vent_poly], 1.0, lineType=cv2.LINE_AA)
                cv2.polylines(heart_wall, [atri_poly], True, 0.68,
                              max(1, self._s(0.85)), lineType=cv2.LINE_AA)
                cv2.polylines(heart_wall, [vent_poly], True, 0.88,
                              max(1, self._s(1.1)), lineType=cv2.LINE_AA)

                bx = self._s(self._bulb_x) - hx0
                by = self._s(self._bulb_y) - hy0
                cv2.ellipse(heart_fill, (bx, by),
                            (max(1, self._s(self._bulb_rx)), max(1, self._s(self._bulb_ry))),
                            -70.0, 0, 360, 0.48, -1, lineType=cv2.LINE_AA)

                sig_h = max(1.4, self._sf(1.6 + h_bl * 0.35))
                heart_fill = cv2.GaussianBlur(heart_fill, (0, 0), sigmaX=sig_h)
                heart_wall = cv2.GaussianBlur(heart_wall, (0, 0), sigmaX=sig_h)

                cy0, cy1 = hy0 - oy, hy1 - oy
                cx0, cx1 = hx0 - ox, hx1 - ox
                opd_crop[cy0:cy1, cx0:cx1] += (heart_fill * np.float32(0.28) + heart_wall * np.float32(0.20) + pwall * np.float32(0.10)) * np.float32(h_op)
                abs_crop[cy0:cy1, cx0:cx1] += (heart_fill * np.float32(0.22) + heart_wall * np.float32(0.24) + pwall * np.float32(0.12)) * np.float32(h_op)
                sct_crop[cy0:cy1, cx0:cx1] += (heart_wall * np.float32(0.32) + pwall * np.float32(0.16)) * np.float32(h_op)

        # ── Live Dynamic Circulating Elliptical RBCs ──
        rbc_xs, rbc_ys, rbc_zs = self._rbc_positions()
        contrast = 0.28 if mag <= 10 else (0.55 if mag == 20 else 0.95)
        for i in range(self._n_rbc):
            rop, _ = self._defocus_weight(rbc_zs[i], extent=3.0)
            if rop < 0.15:
                continue
            rx = self._s(rbc_xs[i]) - ox
            ry = self._s(rbc_ys[i]) - oy
            if rx < -4 or rx >= fov_int + 4 or ry < -4 or ry >= fov_int + 4:
                continue
            r_maj = max(1, self._s(self._rbc_size[i] * 1.15))
            r_min = max(1, self._s(self._rbc_size[i] * 0.72))
            ang = 85.0 if self._rbc_ptype[i] == 2 else 3.0
            w_rbc = float(rop * contrast)
            cv2.ellipse(opd_crop, (rx, ry), (r_maj, r_min), ang, 0, 360,
                        float(0.34 * w_rbc), -1, lineType=cv2.LINE_AA)
            cv2.ellipse(abs_crop, (rx, ry), (r_maj, r_min), ang, 0, 360,
                        float(0.45 * w_rbc), -1, lineType=cv2.LINE_AA)
            cv2.ellipse(sct_crop, (rx, ry), (r_maj, r_min), ang, 0, 360,
                        float(0.48 * w_rbc), -1, lineType=cv2.LINE_AA)

        interp = cv2.INTER_AREA if fov_int > out_w else cv2.INTER_LINEAR
        if fov_int != out_w or fov_int != out_h:
            opd_vp = cv2.resize(opd_crop, (out_w, out_h), interpolation=interp)
            abs_vp = cv2.resize(abs_crop, (out_w, out_h), interpolation=interp)
            sct_vp = cv2.resize(sct_crop, (out_w, out_h), interpolation=interp)
        else:
            opd_vp, abs_vp, sct_vp = opd_crop, abs_crop, sct_crop

        # Subtle warm golden-amber colorimetric absorption for modular rig Brightfield
        abs_pos = np.maximum(abs_vp, np.float32(0.0))
        rgb_abs = np.empty((out_h, out_w, 3), dtype=np.float32)
        rgb_abs[..., 0] = abs_pos * np.float32(0.84)
        rgb_abs[..., 1] = abs_pos * np.float32(0.95)
        rgb_abs[..., 2] = abs_pos * np.float32(1.24)

        return OpticalPathField(
            opd=opd_vp,
            absorb=abs_pos,
            scatter=np.maximum(sct_vp, np.float32(0.0)),
            rgb_absorb=rgb_abs,
            scale=float(out_w) / float(fov_world),
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without baked-in dark pedestal."""
        full = self._render_vascular_gfp() if mode_id == 1 else self._render_cardiac_gfp()
        saved_mode = self.mode
        try:
            self.mode = mode_id
            vp = self._crop_fov(full)
        finally:
            self.mode = saved_mode
        if vp.ndim == 3:
            vp = cv2.cvtColor(vp, cv2.COLOR_BGR2GRAY)
        # Subtract static 5-6 ADU background floor so SpectralChannelMixer adds sCMOS pedestal once
        ped = np.float32(6.0 if mode_id == 1 else 5.0)
        return np.maximum(vp.astype(np.float32) - ped, np.float32(0.0))

    def _spectral_state_key(self) -> tuple:
        return (
            round(float(getattr(self, "_time", 0.0)), 6),
            round(float(self.focal_plane - self.tissue_z), 4),
            tuple(np.round(self.camera_offset, 3)),
            int(self.current_objectiv),
            int(self._isv_version),
            int(self._edema_version),
        )

    def _effective_modular_defocus_um(self) -> float:
        """3D-aware defocus: focal_plane focuses zebrafish Z-layers natively; only tissue_z blurs."""
        return -float(self.tissue_z)

    def _build_gfp_static(self, focal_key, mag):
        """Build cached uint8 static flk1-GFP vasculature + widefield glow
        + subtle granular yolk & tissue autofluorescence."""
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        ex0, ey0, ex1, ey1 = self._emb_box
        eh, ew = ey1 - ey0, ex1 - ex0

        img = np.zeros((eh, ew), dtype=np.float32)
        is_low_mag = mag <= 10

        def _rx(wx):
            return self._s(wx) - ex0

        def _ry(wy):
            return self._s(wy) - ey0

        def _draw_tapered_vessel(xs, ys, r_head, r_tail, gfp, op):
            n = len(xs)
            for k in range(n - 1):
                t = k / max(n - 2, 1)
                r_k = r_head + t * (r_tail - r_head)
                r_jit = 1.0 + 0.09 * np.sin(k * 0.8 + 1.1) + 0.06 * np.sin(k * 1.9 + 0.4)
                jitter = 1.0 + 0.13 * np.sin(k * 1.4) + 0.08 * np.sin(k * 0.55 + 0.8)
                stroke = max(1, self._s(r_k * r_jit * 1.45))
                cv2.line(img,
                         (_rx(xs[k]), _ry(ys[k])),
                         (_rx(xs[k + 1]), _ry(ys[k + 1])),
                         float(gfp * op * jitter), stroke, lineType=cv2.LINE_AA)

        def _draw_endo_cells(xs, ys, r_head, r_tail, gfp, op, cell_ts, cell_gains):
            n = len(xs)
            if n < 2:
                return
            for ct, cg in zip(cell_ts, cell_gains):
                k_f = ct * (n - 1)
                k0 = int(np.floor(k_f))
                k1 = min(k0 + 1, n - 1)
                a = k_f - k0
                cx = xs[k0] * (1 - a) + xs[k1] * a
                cy = ys[k0] * (1 - a) + ys[k1] * a
                r_loc = r_head + ct * (r_tail - r_head)
                rx = max(1, self._s(r_loc * 1.4))
                ry = max(1, self._s(r_loc * 0.88))
                cv2.ellipse(img, (_rx(cx), _ry(cy)), (rx, ry), 2.0, 0, 360,
                            float(gfp * op * cg), -1, lineType=cv2.LINE_AA)

        # 1. Cranial vascular plexus & subintestinal yolk basket (delicate organic capillaries)
        off = np.array([ex0, ey0], dtype=np.int32)
        for ci, (pts, rad, gfp_s, vz) in enumerate(self._cranial_vessels):
            v_op, _ = self._defocus_weight(vz, extent=40.0 if is_low_mag else 10.0)
            if v_op < 0.05:
                continue
            pts_i = np.rint(pts * s).astype(np.int32) - off
            cv2.polylines(img, [pts_i], False, float(124.0 * gfp_s * v_op),
                          max(1, self._s(rad * 1.02)), lineType=cv2.LINE_AA)
            # Subtle endothelial cell body nodes on cranial vessels
            if len(pts_i) >= 4:
                mid_p = pts_i[len(pts_i) // 2]
                cv2.circle(img, (int(mid_p[0]), int(mid_p[1])),
                           max(1, self._s(rad * 1.3)),
                           float(155.0 * gfp_s * v_op), -1, lineType=cv2.LINE_AA)

        # 2. Dorsal Aorta (DA)
        da_op, _ = self._defocus_weight(self._da_z, extent=24.0 if is_low_mag else 7.0)
        if da_op > 0.05:
            _draw_tapered_vessel(self._da_wobble_xs, self._da_wobble_ys,
                                 self._da_r_head, self._da_r_tail,
                                 self._da_gfp, da_op)
            _draw_endo_cells(self._da_wobble_xs, self._da_wobble_ys,
                             self._da_r_head, self._da_r_tail,
                             self._da_gfp, da_op,
                             self._da_cell_t, self._da_cell_gain)

        # 3. Posterior Cardinal Vein (PCV) + Honeycombed Caudal Vein Plexus (CVP)
        pcv_op, _ = self._defocus_weight(self._pcv_z, extent=24.0 if is_low_mag else 6.0)
        if pcv_op > 0.05:
            pcv_mask = self._pcv_wobble_xs <= (self._cvp_x0 + 28.0)
            _draw_tapered_vessel(self._pcv_wobble_xs[pcv_mask], self._pcv_wobble_ys[pcv_mask],
                                 self._pcv_r_head, self._pcv_r_tail * 1.15,
                                 self._pcv_gfp, pcv_op)
            sub_m = self._pcv_cell_t <= 0.45
            if np.any(sub_m):
                _draw_endo_cells(self._pcv_wobble_xs[pcv_mask], self._pcv_wobble_ys[pcv_mask],
                                 self._pcv_r_head, self._pcv_r_tail * 1.15,
                                 self._pcv_gfp, pcv_op,
                                 self._pcv_cell_t[sub_m] / 0.45,
                                 self._pcv_cell_gain[sub_m])

            for pts, rad, gfp_s in self._cvp_segments:
                pts_i = np.rint(pts * s).astype(np.int32) - off
                cv2.polylines(img, [pts_i], False,
                              float(self._pcv_gfp * gfp_s * pcv_op),
                              max(1, self._s(rad * 1.3)), lineType=cv2.LINE_AA)

        # 4. Organic slightly curving Intersegmental Vessels (ISVs) with endothelial nuclei & sprouts
        n_segs = self._isv_n_seg
        isv_extent = 42.0 if is_low_mag else 7.0
        for j in range(self._n_isv):
            growth = self._isv_growth[j]
            if growth < 0.01:
                continue
            for seg in range(n_segs):
                f0 = seg / n_segs
                if f0 >= growth:
                    break
                f1 = min((seg + 1) / n_segs, growth)
                fm = 0.5 * (f0 + f1)
                z_seg = self._isv_z_bot + fm * (self._isv_z_top - self._isv_z_bot)
                iop, _ = self._defocus_weight(z_seg, extent=isv_extent)
                if iop < 0.05:
                    continue

                x0_w, y0_w = self._isv_curve_xy(j, f0)
                x1_w, y1_w = self._isv_curve_xy(j, f1)
                taper = 1.0 + 0.16 * (1.0 - fm)
                thick = max(1, self._s(self._isv_r * 1.18 * taper))
                gain = float(self._isv_seg_gain[j, seg])
                cv2.line(img,
                         (_rx(float(x0_w)), _ry(float(y0_w))),
                         (_rx(float(x1_w)), _ry(float(y1_w))),
                         float(self._isv_gfp[j] * iop * gain),
                         thick, lineType=cv2.LINE_AA)

            # Distinct bright oval endothelial cell nuclei along ISV base & shaft
            iop_b, _ = self._defocus_weight(self._isv_z_bot, extent=isv_extent)
            if iop_b > 0.05 and growth > 0.05:
                xb, yb = self._isv_curve_xy(j, 0.02)
                cv2.ellipse(img, (_rx(float(xb)), _ry(float(yb))),
                            (max(1, self._s(self._isv_r * 1.75)), max(1, self._s(self._isv_r * 1.25))),
                            0.0, 0, 360, float(self._isv_gfp[j] * iop_b * 1.55), -1, lineType=cv2.LINE_AA)
            if hasattr(self, "_isv_nuc_fs"):
                for nf, ng in zip(self._isv_nuc_fs[j], self._isv_nuc_gains[j]):
                    if float(nf) < growth:
                        z_n = self._isv_z_bot + float(nf) * (self._isv_z_top - self._isv_z_bot)
                        iop_n, _ = self._defocus_weight(z_n, extent=isv_extent)
                        if iop_n > 0.05:
                            xn, yn = self._isv_curve_xy(j, float(nf))
                            cv2.ellipse(img, (_rx(float(xn)), _ry(float(yn))),
                                        (max(1, self._s(self._isv_r * 1.15)), max(1, self._s(self._isv_r * 1.85))),
                                        12.0, 0, 360, float(self._isv_gfp[j] * iop_n * float(ng)), -1, lineType=cv2.LINE_AA)

        # Delicate horizontal myoseptum / inter-ISV sprouting twigs & dorsal filopodia
        if hasattr(self, "_isv_sprouts"):
            for j, f_sp, dx_sp, dy_sp, g_sp in self._isv_sprouts:
                if f_sp > self._isv_growth[j]:
                    continue
                z_sp = self._isv_z_bot + f_sp * (self._isv_z_top - self._isv_z_bot)
                sop, _ = self._defocus_weight(z_sp, extent=isv_extent)
                if sop < 0.05:
                    continue
                xs0, ys0 = self._isv_curve_xy(j, f_sp)
                xm_s = float(xs0) + dx_sp * 0.55
                ym_s = float(ys0) + dy_sp * 0.45 + (1.2 if j % 2 == 0 else -1.2)
                xe_s = float(xs0) + dx_sp
                ye_s = float(ys0) + dy_sp
                pts_sp = np.array([[_rx(float(xs0)), _ry(float(ys0))],
                                   [_rx(xm_s), _ry(ym_s)],
                                   [_rx(xe_s), _ry(ye_s)]], dtype=np.int32)
                cv2.polylines(img, [pts_sp], False, float(self._isv_gfp[j] * sop * g_sp),
                              max(1, self._s(0.85)), lineType=cv2.LINE_AA)

        # 5. Curved DLAV with smooth rounded T-arch bifurcations from ISVs
        dlav_extent = 48.0 if is_low_mag else 5.0
        dlav_op, _ = self._defocus_weight(self._dlav_z, extent=dlav_extent)
        if dlav_op > 0.05:
            dlr = max(1, self._s(self._dlav_r * 1.18))
            dlav_val = float(self._dlav_gfp * dlav_op)
            for j in range(self._n_isv - 1):
                if self._isv_growth[j] >= 0.95 and self._isv_growth[j + 1] >= 0.95:
                    x0_a, y0_a = self._isv_curve_xy(j, 0.90)
                    x0_t, y0_t = self._isv_curve_xy(j, 1.0)
                    x1_t, y1_t = self._isv_curve_xy(j + 1, 1.0)
                    x1_a, y1_a = self._isv_curve_xy(j + 1, 0.90)
                    xm = 0.5 * (float(x0_t) + float(x1_t))
                    ym = float(self._dlav_y_at(xm)) - 1.4
                    arc = _catmull_rom(
                        np.array([[float(x0_a), float(y0_a)],
                                  [float(x0_t) + 2.5, float(y0_t) - 0.8],
                                  [xm, ym],
                                  [float(x1_t) - 2.5, float(y1_t) - 0.8],
                                  [float(x1_a), float(y1_a)]], dtype=np.float32),
                        samples_per_seg=4, closed=False
                    )
                    cv2.polylines(img, [np.rint(arc * s).astype(np.int32) - off], False,
                                  dlav_val * (0.85 + 0.28 * np.sin(j * 1.3)), dlr, lineType=cv2.LINE_AA)
                    # Endothelial junctional brightening at DLAV T-node
                    if j % 2 == 0:
                        cv2.ellipse(img, (_rx(float(x0_t)), _ry(float(y0_t))),
                                    (max(1, self._s(2.1)), max(1, self._s(1.3))),
                                    0.0, 0, 360, dlav_val * 1.48, -1, lineType=cv2.LINE_AA)

        # Realistic widefield epifluorescence PSF + multi-scale optical bloom (inside ROI)
        core = cv2.GaussianBlur(img, (0, 0), sigmaX=max(0.95, self._sf(1.05)))
        glow_mid = _fast_blur(core, self._sf(6.2))
        glow_wide = _fast_blur(core, self._sf(20.0))
        img = core * 0.86 + glow_mid * 0.42 + glow_wide * 0.20

        # Place ROI into full canvas over living sCMOS camera dark floor + yolk/tissue autofluorescence
        full = np.full((ih, iw), 6.0, dtype=np.float32)
        full[ey0:ey1, ex0:ex1] += img

        yolk_op, _ = self._defocus_weight(self._yolk_z, extent=90.0)
        af_w = self._gfp_autofluor
        ym_w = self._gfp_yolk_mask
        bm_w = self._gfp_body_mask
        # Authentic mottled widefield yolk autofluorescence + faint trunk tissue glow
        auto_w = (bm_w * (7.5 + af_w * 3.2)
                  + ym_w * (22.0 + self._yolk_tex * 8.5 + af_w * 5.0) * max(0.45, yolk_op))
        auto_w = _fast_blur(auto_w.astype(np.float32), 2.5)
        if s > 1:
            full += cv2.resize(auto_w, (iw, ih), interpolation=cv2.INTER_LINEAR)
        else:
            full += auto_w

        return np.clip(full, 0, 255).astype(np.uint8)

    def _render_vascular_gfp(self):
        """Tg(flk1:GFP) — cached static vasculature + soft dynamic endocardium
        + dynamic RBC dark shadows in vessel lumens (>=20x)."""
        focal_z = round(float(self.focal_plane - self.tissue_z), 1)
        mag = self.current_objectiv
        key = (focal_z, mag, self._isv_version)
        if key not in self._gfp_static_cache:
            if len(self._gfp_static_cache) >= 8:
                self._gfp_static_cache.clear()
            self._gfp_static_cache[key] = self._build_gfp_static(focal_z, mag)

        img_u8 = self._gfp_static_cache[key].copy()
        ih, iw = self._ih, self._iw

        # Soft out-of-focus heart endocardium on small ROI (blends organically with heart)
        h_op, h_bl = self._defocus_weight(self._heart_z, extent=28.0)
        if h_op > 0.08:
            hx0, hy0, hx1, hy1 = self._heart_roi_box
            rh, rw = hy1 - hy0, hx1 - hx0
            v_r, _ = self._ventricle_state()
            a_r, _ = self._atrium_state()
            v_scale = v_r / max(self._vent_r0, 1e-6)
            a_scale = a_r / max(self._atri_r0, 1e-6)
            vent_poly = self._chamber_polygon(
                self._vent_x, self._vent_y, self._vent_rx0 * 0.72, self._vent_ry0 * 0.72,
                self._vent_angle_deg, self._vent_wobble, scale=v_scale, ox=hx0, oy=hy0)
            atri_poly = self._chamber_polygon(
                self._atri_x, self._atri_y, self._atri_rx0 * 0.72, self._atri_ry0 * 0.72,
                self._atri_angle_deg, self._atri_wobble, scale=a_scale, ox=hx0, oy=hy0)

            endo = np.zeros((rh, rw), dtype=np.float32)
            endo_val = float(52.0 * h_op)
            cv2.fillPoly(endo, [vent_poly], endo_val * 0.45, lineType=cv2.LINE_AA)
            cv2.fillPoly(endo, [atri_poly], endo_val * 0.35, lineType=cv2.LINE_AA)
            cv2.polylines(endo, [vent_poly], True, endo_val,
                          max(1, self._s(1.4)), lineType=cv2.LINE_AA)
            cv2.polylines(endo, [atri_poly], True, endo_val * 0.8,
                          max(1, self._s(1.2)), lineType=cv2.LINE_AA)
            endo *= (0.65 + 0.55 * self._trab_roi)
            endo = _fast_blur(endo, max(1.5, self._sf(2.0 + h_bl * 0.35)))
            roi = img_u8[hy0:hy1, hx0:hx1].astype(np.float32) + endo
            img_u8[hy0:hy1, hx0:hx1] = np.clip(roi, 0, 255).astype(np.uint8)

        # Subtle soft lumen dimming (~12-16%) from unlabelled RBCs passing inside GFP-labelled
        # endothelial vessel walls (NO opaque black polka-dot cutouts!)
        if mag >= 10:
            rbc_xs, rbc_ys, rbc_zs = self._rbc_positions()
            dim_strength = 0.14 if mag <= 10 else 0.18
            for i in range(self._n_rbc):
                rop, _ = self._defocus_weight(rbc_zs[i], extent=14.0 if mag <= 10 else 2.5)
                if rop < 0.15:
                    continue
                rx = self._s(rbc_xs[i])
                ry = self._s(rbc_ys[i])
                rr = max(1, self._s(self._rbc_size[i] * 0.85))
                x0_r, x1_r = max(0, rx - rr - 1), min(iw, rx + rr + 2)
                y0_r, y1_r = max(0, ry - rr - 1), min(ih, ry + rr + 2)
                if x1_r <= x0_r or y1_r <= y0_r:
                    continue
                yy_r, xx_r = np.ogrid[y0_r:y1_r, x0_r:x1_r]
                d2_r = ((xx_r - rx) ** 2 + (yy_r - ry) ** 2) / float(max(rr * rr, 1))
                atten = 1.0 - (dim_strength * rop) * np.exp(-1.5 * d2_r)
                img_u8[y0_r:y1_r, x0_r:x1_r] = np.clip(
                    img_u8[y0_r:y1_r, x0_r:x1_r].astype(np.float32) * atten, 0, 255
                ).astype(np.uint8)

        return img_u8

    # ── Tg(myl7:mCherry) Cardiac Myocytes (Mode 2) ──

    def _build_mch_bg(self, focal_key):
        """Build cached dark sCMOS floor + ultra-faint granular yolk autofluorescence."""
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        yolk_op, _ = self._defocus_weight(self._yolk_z, extent=90.0)
        bg_w = 5.0 + self._gfp_yolk_mask * (4.2 + self._yolk_tex * 1.1) * max(0.35, yolk_op)
        if s > 1:
            bg = cv2.resize(bg_w, (iw, ih), interpolation=cv2.INTER_LINEAR)
        else:
            bg = bg_w
        return np.clip(bg, 0, 255).astype(np.uint8)

    def _render_cardiac_gfp(self):
        """Tg(myl7:mCherry) — muscular beating 2-chamber heart with rich
        myocardial trabeculation and widefield red fluorescence glow."""
        focal_z = round(float(self.focal_plane - self.tissue_z), 1)
        if focal_z not in self._mch_bg_cache:
            if len(self._mch_bg_cache) >= 8:
                self._mch_bg_cache.clear()
            self._mch_bg_cache[focal_z] = self._build_mch_bg(focal_z)

        img_u8 = self._mch_bg_cache[focal_z].copy()

        h_op, h_blur = self._defocus_weight(self._heart_z, extent=32.0)
        if h_op > 0.05:
            hx0, hy0, hx1, hy1 = self._heart_roi_box
            rh, rw = hy1 - hy0, hx1 - hx0
            v_r, v_wf = self._ventricle_state()
            a_r, a_wf = self._atrium_state()
            v_scale = v_r / max(self._vent_r0, 1e-6)
            a_scale = a_r / max(self._atri_r0, 1e-6)

            trab = self._trab_roi

            # Ventricle: thick bright outer compact wall + spongy trabecular ridges + dark lumen
            vent_outer = self._chamber_polygon(
                self._vent_x, self._vent_y, self._vent_rx0, self._vent_ry0,
                self._vent_angle_deg, self._vent_wobble, scale=v_scale, ox=hx0, oy=hy0)
            vent_inner = self._chamber_polygon(
                self._vent_x, self._vent_y, self._vent_rx0 * 0.58, self._vent_ry0 * 0.58,
                self._vent_angle_deg, self._vent_wobble, scale=v_scale, ox=hx0, oy=hy0)

            v_mask = np.zeros((rh, rw), dtype=np.float32)
            v_lumen = np.zeros((rh, rw), dtype=np.float32)
            cv2.fillPoly(v_mask, [vent_outer], 1.0, lineType=cv2.LINE_AA)
            cv2.fillPoly(v_lumen, [vent_inner], 1.0, lineType=cv2.LINE_AA)
            v_lumen = cv2.GaussianBlur(v_lumen, (0, 0), sigmaX=max(1.0, self._sf(2.0)))
            v_wall = np.clip(v_mask - v_lumen * 0.82, 0.0, 1.0)
            v_val = self._cardiac_gfp * h_op * v_wf

            # Distinct spongy trabecular ridges in wall + fine interlacing inner trabeculae
            vent_sig = v_mask * v_val * (0.20 + 0.80 * v_wall) * (0.45 + 0.88 * trab)
            # Subtle radial trabecular bands protruding from compact wall into lumen
            trab_bands = np.zeros((rh, rw), dtype=np.float32)
            vcx, vcy = self._s(self._vent_x) - hx0, self._s(self._vent_y) - hy0
            for k in range(0, len(vent_outer), 6):
                px, py = int(vent_outer[k, 0]), int(vent_outer[k, 1])
                mx = int(round(px * 0.58 + vcx * 0.42))
                my = int(round(py * 0.58 + vcy * 0.42))
                cv2.line(trab_bands, (px, py), (mx, my), 1.0,
                         max(1, self._s(1.1)), lineType=cv2.LINE_AA)
            trab_bands = cv2.GaussianBlur(trab_bands, (0, 0), sigmaX=max(0.8, self._sf(0.9)))
            vent_sig += (trab_bands * v_mask) * (v_val * 0.28)
            v_rim = np.zeros((rh, rw), dtype=np.float32)
            cv2.polylines(v_rim, [vent_outer], True, 1.0,
                          max(1, self._s(2.4)), lineType=cv2.LINE_AA)
            v_rim = cv2.GaussianBlur(v_rim, (0, 0), sigmaX=max(0.9, self._sf(1.0)))
            vent_sig += v_rim * (v_val * 0.45)

            # Atrium: thinner-walled, softer translucent sac (phase-led)
            atri_outer = self._chamber_polygon(
                self._atri_x, self._atri_y, self._atri_rx0, self._atri_ry0,
                self._atri_angle_deg, self._atri_wobble, scale=a_scale, ox=hx0, oy=hy0)
            atri_inner = self._chamber_polygon(
                self._atri_x, self._atri_y, self._atri_rx0 * 0.68, self._atri_ry0 * 0.68,
                self._atri_angle_deg, self._atri_wobble, scale=a_scale, ox=hx0, oy=hy0)

            a_mask = np.zeros((rh, rw), dtype=np.float32)
            a_lumen = np.zeros((rh, rw), dtype=np.float32)
            cv2.fillPoly(a_mask, [atri_outer], 1.0, lineType=cv2.LINE_AA)
            cv2.fillPoly(a_lumen, [atri_inner], 1.0, lineType=cv2.LINE_AA)
            a_lumen = cv2.GaussianBlur(a_lumen, (0, 0), sigmaX=max(1.0, self._sf(2.0)))
            a_wall = np.clip(a_mask - a_lumen * 0.78, 0.0, 1.0)
            a_val = self._cardiac_gfp * h_op * a_wf * 0.72
            atri_sig = a_mask * a_val * (0.20 + 0.80 * a_wall) * (0.58 + 0.65 * trab)
            a_rim = np.zeros((rh, rw), dtype=np.float32)
            cv2.polylines(a_rim, [atri_outer], True, 1.0,
                          max(1, self._s(1.6)), lineType=cv2.LINE_AA)
            a_rim = cv2.GaussianBlur(a_rim, (0, 0), sigmaX=max(0.9, self._sf(1.0)))
            atri_sig += a_rim * (a_val * 0.34)

            h_sig = np.maximum(vent_sig, atri_sig)

            # Continuous muscular AV canal bridge connecting atrium & ventricle into a cohesive looped tube
            avcx = self._s(self._avc_x) - hx0
            avcy = self._s(self._avc_y) - hy0
            avc_ang = float(np.degrees(np.arctan2(
                self._vent_y - self._atri_y, self._vent_x - self._atri_x)))
            avc_buf = np.zeros((rh, rw), dtype=np.float32)
            cv2.ellipse(avc_buf, (avcx, avcy),
                        (max(1, self._s(self._avc_h * 1.95)), max(1, self._s(self._avc_w * 1.25))),
                        avc_ang, 0, 360, float((v_val + a_val) * 0.56), -1, lineType=cv2.LINE_AA)
            avc_buf *= (0.62 + 0.55 * trab)
            h_sig = np.maximum(h_sig, avc_buf)

            # Outflow collar (bulbus arteriosus — smooth ascending muscular cone)
            bx = self._s(self._bulb_x) - hx0
            by = self._s(self._bulb_y) - hy0
            cv2.ellipse(h_sig, (bx, by),
                        (max(1, self._s(self._bulb_rx * 1.10)), max(1, self._s(self._bulb_ry * 0.95))),
                        -70.0, 0, 360, float(v_val * 0.44), -1, lineType=cv2.LINE_AA)

            # Fast PSF + widefield out-of-focus red fluorescence bloom
            psf_s = max(0.9, self._sf(0.95 + h_blur * 0.45))
            core = _fast_blur(h_sig, psf_s)
            glow_mid = _fast_blur(core, self._sf(5.5))
            glow_wide = _fast_blur(core, self._sf(16.0))
            total = core * 0.92 + glow_mid * 0.38 + glow_wide * 0.20

            roi = img_u8[hy0:hy1, hx0:hx1].astype(np.float32) + total
            img_u8[hy0:hy1, hx0:hx1] = np.clip(roi, 0, 255).astype(np.uint8)

        return img_u8

    def _crop_fov(self, full_img):
        s = self.internal_scale
        fov_world = self._FOV_MAP.get(self.current_objectiv, 512)
        fov_int = fov_world * s

        ih, iw = full_img.shape[:2]

        cx = (int(self.camera_offset[0]) + self.viewport_width // 2) * s
        cy = (int(self.camera_offset[1]) + self.viewport_height // 2) * s
        half = fov_int // 2
        ox = max(0, min(cx - half, iw - fov_int))
        oy = max(0, min(cy - half, ih - fov_int))

        crop = full_img[oy:oy + fov_int, ox:ox + fov_int]

        if crop.shape[0] < fov_int or crop.shape[1] < fov_int:
            if crop.ndim == 3:
                bg = (232, 227, 216) if self.mode == 0 else (0, 0, 0)
                padded = np.empty((fov_int, fov_int, 3), dtype=crop.dtype)
                padded[:] = bg
            else:
                bg = 212 if self.mode == 0 else 0
                padded = np.full((fov_int, fov_int), bg, dtype=crop.dtype)
            padded[:crop.shape[0], :crop.shape[1]] = crop
            crop = padded

        out_w, out_h = self.viewport_width, self.viewport_height
        interp = cv2.INTER_AREA if fov_int > out_w else cv2.INTER_LINEAR
        return cv2.resize(crop, (out_w, out_h), interpolation=interp)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Return true-RGB (H, W, 3) uint8 output with fast realistic sCMOS noise in BF."""
        if self.mode == 0:
            if viewport.ndim == 2:
                rgb = np.stack([viewport, viewport, viewport], axis=-1).astype(np.float32)
            else:
                rgb = viewport.astype(np.float32)
            h, w = rgb.shape[:2]
            luma = rgb[:, :, 1]
            sigma = 1.25 + 0.11 * np.sqrt(np.maximum(luma, 0.0))
            n_lum = self._bf_noise_rng.standard_normal((h, w), dtype=np.float32) * sigma
            n_chr = self._bf_noise_rng.standard_normal((h, w, 3), dtype=np.float32) * 0.55
            rgb += n_lum[:, :, None] + n_chr
            return np.clip(rgb, 0.0, 255.0).astype(np.uint8)
        # Fluorescence modes: preserve exact single-channel sCMOS signal stacked to RGB
        if viewport.ndim == 2:
            return np.stack([viewport, viewport, viewport], axis=-1)
        return viewport

    # ── Device state ──

    def _read_temperature(self):
        if "Temperature" not in self.state_devices:
            return
        ts = self.state_devices["Temperature"]
        label = ts.get("label", "28")
        try:
            temp = float(label)
        except (ValueError, TypeError):
            temp = 28.0
        if temp != self._temperature:
            self._temperature = temp
        self._update_cardiac_freq()

    def _read_anesthesia(self):
        """Read Tricaine anesthesia state -> cardiac suppression factor."""
        if "Anesthesia" not in self.state_devices:
            return
        ts = self.state_devices["Anesthesia"]
        state = ts.get("state", 0)
        if isinstance(state, str):
            try:
                state = int(state)
            except (ValueError, TypeError):
                state = 0
        factors = [1.0, 0.50, 0.20, 0.05]
        new_factor = factors[min(state, len(factors) - 1)]
        if new_factor != self._anesthesia_factor:
            self._anesthesia_factor = new_factor
            self._update_cardiac_freq()

    def _update_cardiac_freq(self):
        """Recompute cardiac frequency from temperature + anesthesia."""
        q10 = self._q10 ** ((self._temperature - 28.0) / 10.0)
        self._cardiac_freq = (self._base_cardiac_freq * q10
                              * self._anesthesia_factor)

    # ── Dynamics ──

    def step(self, dt: float = 1.0):
        """Advance: cardiac phase, blood cell positions, Z-drift."""
        q10 = self._q10 ** ((self._temperature - 28.0) / 10.0)
        af = self._anesthesia_factor
        self._time += dt

        phi = self._cardiac_phase()
        # Windkessel pulsatile arterial surge synchronized to ventricular systolic ejection!
        v_eject = max(0.0, self._systole_wave(phi - 0.35))
        da_spd = self._da_speed * (0.72 + 1.15 * (v_eject ** 1.4)) * q10 * af
        pcv_spd = self._pcv_speed * (0.92 + 0.18 * v_eject) * q10 * af
        isv_spd = self._isv_speed * (0.85 + 0.35 * v_eject) * q10 * af

        da_len = self._da_x1 - self._da_x0
        pcv_len = self._pcv_x1 - self._pcv_x0
        isv_len = max(1.0, self._isv_y_bot - self._isv_y_top)

        da_mask = self._rbc_ptype == 0
        pcv_mask = self._rbc_ptype == 1
        isv_mask = self._rbc_ptype == 2

        self._rbc_param[da_mask] += da_spd * dt / da_len
        self._rbc_param[pcv_mask] += pcv_spd * dt / pcv_len
        self._rbc_param[isv_mask] += isv_spd * dt / isv_len
        self._rbc_param %= 1.0

        self._accumulate_z_drift(dt)

    def step_autonomous(self, dt: float = 1.0):
        self.step(dt)

    # ── ISV defects ──

    def set_isv_defects(self, n_absent=0, n_truncated=0,
                        truncation_range=(0.2, 0.6), seed=None):
        """Introduce ISV growth defects (angiogenesis inhibitor phenotype)."""
        rng = np.random.default_rng(seed or self._seed + 9999)
        self._isv_growth[:] = 1.0

        indices = rng.permutation(self._n_isv)
        n_a = min(n_absent, self._n_isv)
        n_t = min(n_truncated, self._n_isv - n_a)

        for i in indices[:n_a]:
            self._isv_growth[i] = 0.0
        for i in indices[n_a:n_a + n_t]:
            self._isv_growth[i] = rng.uniform(*truncation_range)
        self._isv_version += 1

    def get_isv_state(self):
        """Return per-ISV growth fractions and defect counts."""
        n_normal = int(np.sum(self._isv_growth >= 0.99))
        n_absent = int(np.sum(self._isv_growth < 0.01))
        n_truncated = self._n_isv - n_normal - n_absent
        return {
            "n_isv": self._n_isv,
            "n_normal": n_normal,
            "n_absent": n_absent,
            "n_truncated": n_truncated,
            "growth_fractions": self._isv_growth.tolist(),
        }

    # ── Pericardial edema ──

    def set_pericardial_edema(self, severity=1.0):
        """Set pericardial edema severity (toxicity phenotype)."""
        self._pericardial_edema = float(severity)
        self._edema_version += 1

    def get_pericardial_edema(self):
        return self._pericardial_edema

    # ── Ground truth ──

    def get_ground_truth(self):
        focal_z = self.focal_plane - self.tissue_z
        phi = self._cardiac_phase()
        v_r, _ = self._ventricle_state()
        a_r, _ = self._atrium_state()

        visible = []
        for name, z, ext in [
            ("yolk", self._yolk_z, 90.0),
            ("notochord", self._noto_z, 10.0),
            ("dorsal_aorta", self._da_z, 7.0),
            ("pcv", self._pcv_z, 6.0),
            ("heart", self._heart_z, 28.0),
            ("isv_base", self._isv_z_bot, 3.0),
            ("dlav", self._dlav_z, 3.0),
            ("eye", self._eye_z, 45.0),
            ("swim_bladder", self._sb_z, 14.0),
        ]:
            op, _ = self._defocus_weight(z, ext)
            if op > 0.3:
                visible.append(name)

        rbc_xs, rbc_ys, rbc_zs = self._rbc_positions()
        n_vis_rbc = sum(1 for i in range(self._n_rbc)
                        if self._defocus_weight(rbc_zs[i], 2.0)[0] > 0.3)

        q10 = self._q10 ** ((self._temperature - 28.0) / 10.0)
        af = self._anesthesia_factor
        da_spd_inst = self._da_speed * (1 + 0.4 * np.sin(phi)) * q10 * af

        return {
            "focal_z_um": round(float(focal_z), 1),
            "cardiac_freq_hz": round(float(self._cardiac_freq), 2),
            "cardiac_bpm": round(float(self._cardiac_freq * 60), 0),
            "cardiac_phase_rad": round(float(phi % (2 * np.pi)), 2),
            "ventricle_radius_px": round(float(v_r), 1),
            "atrium_radius_px": round(float(a_r), 1),
            "temperature_c": round(float(self._temperature), 1),
            "anesthesia_factor": round(float(af), 2),
            "pericardial_edema": round(float(self._pericardial_edema), 1),
            "n_rbc": self._n_rbc,
            "n_visible_rbc": n_vis_rbc,
            "da_speed_um_s": round(float(da_spd_inst * 5.0), 1),
            "visible_structures": visible,
            "n_isv": self._n_isv,
            "n_isv_normal": int(np.sum(self._isv_growth >= 0.99)),
            "n_isv_absent": int(np.sum(self._isv_growth < 0.01)),
            "time_s": round(float(self._time), 2),
        }

    def get_heart_rate(self):
        return round(float(self._cardiac_freq * 60), 1)

    def get_z_anatomy(self):
        return {
            "yolk_z": self._yolk_z,
            "pcv_z": self._pcv_z,
            "notochord_z": self._noto_z,
            "da_z": self._da_z,
            "isv_z_range": (self._isv_z_bot, self._isv_z_top),
            "dlav_z": self._dlav_z,
            "heart_z": self._heart_z,
            "eye_z": self._eye_z,
            "swim_bladder_z": self._sb_z,
            "swim_bladder_x": self._sb_x,
            "swim_bladder_y": self._sb_y,
            "swim_bladder_r": self._sb_r,
        }
