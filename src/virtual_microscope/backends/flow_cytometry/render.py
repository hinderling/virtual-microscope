"""Fast, optically realistic imaging flow cytometry renderer.

Models suspended human leukocytes hydrodynamically focused in a glass/PDMS
microfluidic sheath-flow channel (similar to Amnis ImageStream / high-speed
microfluidic imaging cytometers) across three channels:

  - mode 0 (brightfield / phase-contrast):
      Out-of-focus textured PDMS walls with organic micro-roughness and
      refractive Becke/Fresnel phase fringes, uneven vignetted illumination,
      sCMOS noise, and population-specific suspended cell morphologies:
        * Lymphocytes:  small smooth round cells, large high-N:C round nucleus
        * Monocytes:    larger slightly ruffled cells, eccentric bean/kidney nucleus
        * Granulocytes: multilobed (neutrophil) / bilobed (eosinophil) nucleus
                        with SSC-proportional cytoplasmic granulation
        * Doublets:     two distinct touching/adhering cells
        * Debris:       small irregular faint amorphous fragments
      Rendered via 3D optical thickness domes, natural gradient-derived phase
      halos (blur(T) - T), tileable chromatin/granule noise, and slight
      horizontal flow-axis motion blur.

  - mode 1 (FL1-FITC) and mode 2 (FL2-PE):
      Epifluorescence on a dark noisy sCMOS baseline with very faint PDMS
      wall autofluorescence. Surface-stained positive cells (CD3-FITC,
      CD14-PE) show limb-brightened plasma membrane fluorescent rings with
      dimmer mottled cytoplasmic interiors, widefield PSF + subtle bloom,
      and realistic intensity scaling from the simulated FL1/FL2 event values.
      Eosinophils exhibit intracellular granular FITC autofluorescence.
"""

from __future__ import annotations

import cv2
import numpy as np


# ── Fast optical helpers ────────────────────────────────────────────────────

def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for float32/uint8 images; constant-cost for large sigma."""
    if sigma <= 0.3:
        return img
    if sigma < 4.0:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape
    k = 1 << int(np.log2(sigma / 2.0))
    while k > 1 and (w % k or h % k):
        k >>= 1
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _hash_u01(ids: np.ndarray, salt: int) -> np.ndarray:
    """Deterministic vectorized uniform [0, 1) float32 hash from integer IDs."""
    with np.errstate(over="ignore"):
        x = (ids.astype(np.uint64) + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)
        x ^= x >> np.uint64(30)
        x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27)
        x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return ((x >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))).astype(np.float32)


def _intrinsic_event_ids(
    fsc: np.ndarray,
    ssc: np.ndarray,
    fl1: np.ndarray,
    fl2: np.ndarray,
    pop: np.ndarray,
) -> np.ndarray:
    """Slice-invariant deterministic int64 ID derived from intrinsic event values.

    Ensures a cell's morphology, nuclear rotation, and doublet partner angle
    never jump even when a caller passes a compacted/sliced subset with batch_start=0.
    """
    with np.errstate(over="ignore"):
        a = np.ascontiguousarray(fsc, dtype=np.float64).view(np.uint64)
        b = np.ascontiguousarray(ssc, dtype=np.float64).view(np.uint64)
        c = np.ascontiguousarray(fl1, dtype=np.float64).view(np.uint64)
        d = np.ascontiguousarray(fl2, dtype=np.float64).view(np.uint64)
        p = np.ascontiguousarray(pop, dtype=np.uint64)
        h = a * np.uint64(0x9E3779B97F4A7C15)
        h ^= (b + np.uint64(0xBF58476D1CE4E5B9)) * np.uint64(0x94D049BB133111EB)
        h ^= (c + np.uint64(0xD6E8FEB86659FD93)) * np.uint64(0x9E3779B97F4A7C15)
        h ^= (d + np.uint64(0xA5A3564E27F8862D)) * np.uint64(0xBF58476D1CE4E5B9)
        h ^= p * np.uint64(0x517CC1B727220A95)
        h ^= h >> np.uint64(30)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(27)
        # Keep top bit clear so multiplication by 2 in uid derivation never collides
        return (h & np.uint64(0x3FFFFFFFFFFFFFFF)).astype(np.int64)


def _norm_intensity(intensity: float) -> float:
    """Normalize intensity accepting both [0..1] (showcase) and [0..100] (bridge)."""
    val = float(intensity)
    if val > 2.0:
        val /= 100.0
    return float(np.clip(val, 0.05, 2.5))


def _paint_polys(canvas: np.ndarray, polys: list[np.ndarray],
                 values: np.ndarray, bins: int = 32, shift: int = 0) -> None:
    """Fill polygons with per-polygon values in [0, 1] using quantized batching."""
    if not polys:
        return
    q = np.clip(np.rint(np.asarray(values, dtype=np.float32) * bins), 0, bins).astype(int)
    for k in np.unique(q):
        if k == 0:
            continue
        group = [polys[i] for i in np.flatnonzero(q == k)]
        cv2.fillPoly(canvas, group, int(round(k * 255 / bins)),
                     lineType=cv2.LINE_AA, shift=shift)


def _stroke_polys(canvas: np.ndarray, polys: list[np.ndarray],
                  values: np.ndarray, thickness: int = 1,
                  bins: int = 32, shift: int = 0) -> None:
    """Stroke closed polygon rims with per-polygon values in [0, 1]."""
    if not polys:
        return
    q = np.clip(np.rint(np.asarray(values, dtype=np.float32) * bins), 0, bins).astype(int)
    for k in np.unique(q):
        if k == 0:
            continue
        group = [polys[i] for i in np.flatnonzero(q == k)]
        cv2.polylines(canvas, group, True, int(round(k * 255 / bins)),
                      thickness, lineType=cv2.LINE_AA, shift=shift)


def fsc_to_radius_vec(fsc: np.ndarray, is_debris: np.ndarray) -> np.ndarray:
    """Vectorized FSC -> cell radius (px) mapping."""
    return np.where(
        is_debris,
        np.clip(0.42 * np.sqrt(np.maximum(fsc, 4.0)), 1.8, 4.8),
        np.clip(0.58 * np.sqrt(np.maximum(fsc, 16.0)), 4.2, 14.8),
    ).astype(np.float32)


# ── Precomputed angular tables ──────────────────────────────────────────────

_N_CELL_PTS = 36
_THETA = np.linspace(0.0, 2.0 * np.pi, _N_CELL_PTS, endpoint=False, dtype=np.float32)
_COS_T = np.cos(_THETA)
_SIN_T = np.sin(_THETA)
_COS_2T = np.cos(2.0 * _THETA)
_SIN_2T = np.sin(2.0 * _THETA)
_COS_3T = np.cos(3.0 * _THETA)
_SIN_3T = np.sin(3.0 * _THETA)
_COS_4T = np.cos(4.0 * _THETA)
_SIN_4T = np.sin(4.0 * _THETA)
_COS_5T = np.cos(5.0 * _THETA)
_SIN_5T = np.sin(5.0 * _THETA)

# Kidney/bean-shaped monocyte nucleus template (24 vertices in unit cell coords)
_N_BEAN_PTS = 24
_BEAN_T = np.linspace(0.0, 2.0 * np.pi, _N_BEAN_PTS, endpoint=False, dtype=np.float32)
_BEAN_S = np.cos(_BEAN_T)
_BEAN_W = np.sin(_BEAN_T)
_BEAN_U = 0.64 * _BEAN_S
_BEAN_V = (0.18 - 0.41 * _BEAN_S ** 2) + 0.26 * _BEAN_W

# Round / ovoid nuclear lobe template (14 vertices)
_N_LOBE_PTS = 14
_LOBE_T = np.linspace(0.0, 2.0 * np.pi, _N_LOBE_PTS, endpoint=False, dtype=np.float32)
_LOBE_COS = np.cos(_LOBE_T)
_LOBE_SIN = np.sin(_LOBE_T)

# Thickness dome nested scales and fill levels
_T_SCALES = (1.0, 0.78, 0.55, 0.32)
_T_LEVELS = (72, 142, 204, 255)


class FlowChannelRenderer:
    """Fast optical renderer for imaging flow cytometry frames."""

    def __init__(self, width: int = 512, height: int = 512, seed: int = 42):
        self.width = int(width)
        self.height = int(height)
        self.seed = int(seed)

        self._tile_size = 256
        fine, med = self._make_noise_tiles(seed, n=self._tile_size)
        # Pre-tile 4x4 so any (roi_h, w) slice with arbitrary offset is a zero-copy view
        reps_y = max(3, (self.height // self._tile_size) + 2)
        reps_x = max(3, (self.width // self._tile_size) + 2)
        self._tile_fine_big = np.tile(fine, (reps_y, reps_x))
        self._tile_med_big = np.tile(med, (reps_y, reps_x))

        self._bg_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._hot_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    @staticmethod
    def _make_noise_tiles(seed: int, n: int = 256) -> tuple[np.ndarray, np.ndarray]:
        """Two periodic Fourier-filtered noise tiles (fine granules & medium chromatin)."""
        rng = np.random.default_rng(seed + 7717)
        k = np.fft.fftfreq(n)
        k2 = k[:, None] ** 2 + k[None, :] ** 2

        # Fine high-frequency tile for cytoplasmic granules (~0.9 px correlation)
        white1 = np.fft.fft2(rng.standard_normal((n, n)))
        g_fine = np.exp(-2.0 * (np.pi * 0.85) ** 2 * k2)
        fine = np.real(np.fft.ifft2(white1 * g_fine))
        fine = ((fine - fine.mean()) / (fine.std() + 1e-6)).astype(np.float32)

        # Medium tile for chromatin patches & fluorescence receptor heterogeneity (~2.3 px)
        white2 = np.fft.fft2(rng.standard_normal((n, n)))
        g_med = np.exp(-2.0 * (np.pi * 2.3) ** 2 * k2)
        med = np.real(np.fft.ifft2(white2 * g_med))
        med = ((med - med.mean()) / (med.std() + 1e-6)).astype(np.float32)

        return fine, med

    def _get_hot_pixels(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        if shape not in self._hot_cache:
            h, w = shape
            rng = np.random.default_rng(self.seed + 91823 + h)
            n_hot = max(1, int(1.0e-4 * h * w))
            idx = rng.choice(h * w, n_hot, replace=False)
            amp = rng.uniform(8.0, 26.0, n_hot).astype(np.float32)
            self._hot_cache[shape] = (idx, amp)
        return self._hot_cache[shape]

    def _get_backgrounds(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return cached (bf_bg, fl_bg, vignette_map) float32 arrays for shape."""
        cached = self._bg_cache.get(shape)
        if cached is not None:
            return cached

        h, w = shape
        rng = np.random.default_rng(self.seed + 31337)
        ch_y0 = h // 4
        ch_y1 = 3 * h // 4
        ch_h = ch_y1 - ch_y0
        y_mid = 0.5 * (ch_y0 + ch_y1)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        # Smooth organic micro-roughness along top & bottom PDMS walls
        x_norm = np.linspace(0.0, 1.0, w, dtype=np.float32)
        raw_top = rng.standard_normal(w).astype(np.float32)
        raw_bot = rng.standard_normal(w).astype(np.float32)
        dy_top = cv2.GaussianBlur(raw_top[None, :], (0, 0), sigmaX=9.0, sigmaY=0.5)[0] * 1.35
        dy_bot = cv2.GaussianBlur(raw_bot[None, :], (0, 0), sigmaX=9.0, sigmaY=0.5)[0] * 1.35
        dy_top += 0.40 * np.sin(2.0 * np.pi * x_norm * 3.0 + 0.7)
        dy_bot += 0.40 * np.sin(2.0 * np.pi * x_norm * 2.5 + 2.1)

        # Local optical glint modulation along the channel edges
        mod_top = 1.0 + 0.18 * cv2.GaussianBlur(
            rng.standard_normal((1, w)).astype(np.float32), (0, 0), sigmaX=12.0, sigmaY=0.5
        )[0]
        mod_bot = 1.0 + 0.18 * cv2.GaussianBlur(
            rng.standard_normal((1, w)).astype(np.float32), (0, 0), sigmaX=12.0, sigmaY=0.5
        )[0]
        mod_top = np.clip(mod_top, 0.72, 1.30)
        mod_bot = np.clip(mod_bot, 0.72, 1.30)

        # Signed distance inside the fluid channel (positive inside, negative in PDMS)
        d_top = yy - (ch_y0 + dy_top[None, :])
        d_bot = (ch_y1 + dy_bot[None, :]) - yy
        d_wall = np.minimum(d_top, d_bot)

        # Out-of-focus PDMS substrate texture (multi-scale soft cloudiness + subtle striations)
        mottle_lg = _blur(rng.standard_normal((h, w)).astype(np.float32), 18.0)
        mottle_lg = mottle_lg / (mottle_lg.std() + 1e-6)
        mottle_md = _blur(rng.standard_normal((h, w)).astype(np.float32), 6.5)
        mottle_md = mottle_md / (mottle_md.std() + 1e-6)

        striations_raw = rng.standard_normal((h, w)).astype(np.float32)
        striations = cv2.GaussianBlur(striations_raw, (0, 0), sigmaX=34.0, sigmaY=3.2)
        M_rot = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 24.0, 1.18)
        striations = cv2.warpAffine(striations, M_rot, (w, h), borderMode=cv2.BORDER_REFLECT)
        striations = striations / (striations.std() + 1e-6)

        # Subtle horizontal flow-axis optical background streaks inside channel
        flow_streaks = cv2.GaussianBlur(
            rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigmaX=42.0, sigmaY=2.5
        )
        flow_streaks = flow_streaks / (flow_streaks.std() + 1e-6)

        # ── Brightfield channel background ──
        in_channel = 1.0 / (1.0 + np.exp(-np.clip(d_wall * 0.75, -40.0, 40.0)))
        pdms_base = 149.0 + 4.0 * mottle_lg + 2.2 * mottle_md + 1.8 * striations
        # Subtle laminar flow sheen inside channel
        rel_y = (yy - y_mid) / (0.5 * ch_h)
        sheen = 3.2 * np.clip(1.0 - rel_y ** 2, 0.0, 1.0)
        fluid_base = 161.0 + sheen + 1.6 * mottle_lg + 1.2 * flow_streaks

        bf_bg = pdms_base * (1.0 - in_channel) + fluid_base * in_channel

        # Refractive phase fringes at top and bottom walls (Becke lines + damped Fresnel ripples)
        for d, mod in ((d_top, mod_top[None, :]), (d_bot, mod_bot[None, :])):
            # Dark refractive wall core
            bf_bg -= 68.0 * np.exp(-((d / 2.6) ** 2)) * mod
            # Bright inner Becke fringe (fluid side)
            bf_bg += 25.0 * np.exp(-(((d - 4.7) / 2.3) ** 2)) * mod
            # Bright outer Becke fringe (PDMS side)
            bf_bg += 30.0 * np.exp(-(((d + 4.9) / 2.8) ** 2)) * mod
            # Soft secondary inner dark ring
            bf_bg -= 4.0 * np.exp(-(((d - 9.2) / 3.0) ** 2)) * mod
            # Damped Fresnel diffraction ripples fading into PDMS
            outer = d < -5.8
            ripple = np.zeros_like(d)
            ripple[outer] = (
                7.5
                * np.sin((d[outer] + 5.8) * 0.85)
                * np.exp((d[outer] + 5.8) / 13.0)
            )
            bf_bg += ripple * mod

        # Subtle out-of-focus optical dust specks (very restrained)
        dust = np.zeros((h, w), dtype=np.float32)
        n_specks = 14
        sx = rng.uniform(15, w - 15, n_specks)
        sy = rng.uniform(15, h - 15, n_specks)
        sr = rng.uniform(0.9, 2.0, n_specks)
        sa = rng.uniform(-11.0, -5.0, n_specks)
        for px, py, pr, pa in zip(sx, sy, sr, sa):
            cv2.circle(
                dust,
                (int(round(px * 4)), int(round(py * 4))),
                max(1, int(round(pr * 4))),
                float(pa),
                -1,
                lineType=cv2.LINE_AA,
                shift=2,
            )
        bf_bg += _blur(dust, 1.3)

        # ── Epifluorescence background (subtle PDMS & wall autofluorescence) ──
        fl_bg = (
            (3.0 + 0.85 * mottle_lg + 0.35 * striations) * (1.0 - in_channel)
            + 0.7 * in_channel
        )
        for d, mod in ((d_top, mod_top[None, :]), (d_bot, mod_bot[None, :])):
            # Soft autofluorescent wall rim (no sharp 1px line!)
            fl_bg += 7.2 * np.exp(-((d / 3.3) ** 2)) * mod
            fl_bg += 2.2 * np.exp(-(((d + 5.8) / 5.5) ** 2)) * mod
        fl_bg = np.clip(_blur(fl_bg.astype(np.float32), 1.3), 0.0, 28.0)

        # ── Uneven illumination / vignetting map (off-center hotspot) ──
        cx, cy = -0.09, -0.07
        r2 = ((xx - w * 0.5) / (w * 0.5) - cx) ** 2 + ((yy - h * 0.5) / (h * 0.5) - cy) ** 2
        vignette = np.clip(1.0 - 0.11 * r2, 0.72, 1.02).astype(np.float32)

        res = (bf_bg.astype(np.float32), fl_bg.astype(np.float32), vignette)
        self._bg_cache[shape] = res
        return res

    # ── Vectorized batch expansion & geometry ───────────────────────────────

    def _expand_units(
        self,
        positions: list[tuple[float, float]],
        batch_start: int,
        sample_fsc: np.ndarray,
        sample_ssc: np.ndarray,
        sample_fl1: np.ndarray,
        sample_fl2: np.ndarray,
        sample_pop: np.ndarray,
        sample_is_doublet: np.ndarray,
        sample_is_eos: np.ndarray,
        pair_meta: dict[str, np.ndarray] | None,
        y_offset: float = 0.0,
        event_ids: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Vectorized expansion of events into cell sub-units (doublets -> 2 cells)."""
        n_ev = min(len(positions), len(sample_fsc) - batch_start)
        if n_ev <= 0:
            return {"n": 0}

        sl = slice(batch_start, batch_start + n_ev)
        pos_arr = np.asarray(positions[:n_ev], dtype=np.float32)
        ev_x = pos_arr[:, 0]
        ev_y = pos_arr[:, 1] - np.float32(y_offset)
        if event_ids is not None:
            ev_idx = np.asarray(event_ids[:n_ev], dtype=np.int64)
        else:
            ev_idx = _intrinsic_event_ids(
                sample_fsc[sl], sample_ssc[sl], sample_fl1[sl], sample_fl2[sl], sample_pop[sl]
            )

        is_dbl_ev = (
            sample_is_doublet[sl]
            if pair_meta is not None
            else np.zeros(n_ev, dtype=bool)
        )
        s_mask = ~is_dbl_ev

        # Singlet sub-units
        sx = ev_x[s_mask]
        sy = ev_y[s_mask]
        spop = sample_pop[sl][s_mask].astype(np.int32)
        sfsc = sample_fsc[sl][s_mask].astype(np.float32)
        sr = fsc_to_radius_vec(sfsc, spop == 3)
        sssc = sample_ssc[sl][s_mask].astype(np.float32)
        sfl1 = sample_fl1[sl][s_mask].astype(np.float32)
        sfl2 = sample_fl2[sl][s_mask].astype(np.float32)
        seos = sample_is_eos[sl][s_mask]
        suid = ev_idx[s_mask] * 2
        sdbl = np.zeros(len(sx), dtype=bool)

        if not np.any(is_dbl_ev):
            return {
                "n": len(sx),
                "x": sx, "y": sy, "r": sr, "ssc": sssc,
                "fl1": sfl1, "fl2": sfl2, "pop": spop,
                "eos": seos, "uid": suid, "is_dbl": sdbl,
            }

        # Doublet sub-units (each doublet -> pair_a and pair_b touching cells)
        d_idx = ev_idx[is_dbl_ev]
        dx0 = ev_x[is_dbl_ev]
        dy0 = ev_y[is_dbl_ev]

        pop_a = pair_meta["pop_a"][sl][is_dbl_ev]
        pop_b = pair_meta["pop_b"][sl][is_dbl_ev]
        ra = fsc_to_radius_vec(pair_meta["fsc_a"][sl][is_dbl_ev], pop_a == 3)
        rb = fsc_to_radius_vec(pair_meta["fsc_b"][sl][is_dbl_ev], pop_b == 3)

        theta = (_hash_u01(d_idx, 401) - 0.5) * (2.0 * np.pi)
        sep = (ra + rb) * 0.85
        ddx = 0.5 * sep * np.cos(theta)
        ddy = 0.5 * sep * np.sin(theta)

        x_all = np.concatenate([sx, dx0 - ddx, dx0 + ddx])
        y_all = np.concatenate([sy, dy0 - ddy, dy0 + ddy])
        r_all = np.concatenate([sr, ra, rb])
        ssc_all = np.concatenate([
            sssc,
            pair_meta["ssc_a"][sl][is_dbl_ev],
            pair_meta["ssc_b"][sl][is_dbl_ev],
        ])
        fl1_all = np.concatenate([
            sfl1,
            pair_meta["fl1_a"][sl][is_dbl_ev],
            pair_meta["fl1_b"][sl][is_dbl_ev],
        ])
        fl2_all = np.concatenate([
            sfl2,
            pair_meta["fl2_a"][sl][is_dbl_ev],
            pair_meta["fl2_b"][sl][is_dbl_ev],
        ])
        pop_all = np.concatenate([spop, pop_a, pop_b])
        eos_all = np.concatenate([
            seos,
            pair_meta["eos_a"][sl][is_dbl_ev],
            pair_meta["eos_b"][sl][is_dbl_ev],
        ])
        uid_all = np.concatenate([suid, d_idx * 2, d_idx * 2 + 1])
        nd = len(d_idx)
        dbl_all = np.concatenate([sdbl, np.ones(2 * nd, dtype=bool)])

        return {
            "n": len(x_all),
            "x": x_all, "y": y_all, "r": r_all, "ssc": ssc_all,
            "fl1": fl1_all, "fl2": fl2_all, "pop": pop_all,
            "eos": eos_all, "uid": uid_all, "is_dbl": dbl_all,
        }

    def _build_body_polygons(self, units: dict[str, np.ndarray]) -> np.ndarray:
        """Vectorized organic cell outlines of shape (n, _N_CELL_PTS, 2) float32."""
        n = units["n"]
        uid = units["uid"]
        pop = units["pop"]
        r = units["r"][:, None]

        p2 = _hash_u01(uid, 101)[:, None] * (2.0 * np.pi)
        p3 = _hash_u01(uid, 203)[:, None] * (2.0 * np.pi)
        p4 = _hash_u01(uid, 307)[:, None] * (2.0 * np.pi)
        p5 = _hash_u01(uid, 409)[:, None] * (2.0 * np.pi)

        a2_u = _hash_u01(uid, 503)[:, None]
        a3_u = _hash_u01(uid, 607)[:, None]
        a4_u = _hash_u01(uid, 709)[:, None]
        a5_u = _hash_u01(uid, 811)[:, None]

        is_lymph = (pop == 0)[:, None]
        is_mono = (pop == 1)[:, None]
        is_gran = (pop == 2)[:, None]

        # Monocytes are slightly larger and more amoeboid/translucent in suspension
        r_eff = np.where(is_mono, r * 1.08, r)

        w2 = np.where(is_lymph, 0.022, np.where(is_mono, 0.072, np.where(is_gran, 0.042, 0.25)))
        w3 = np.where(is_lymph, 0.010, np.where(is_mono, 0.052, np.where(is_gran, 0.036, 0.22)))
        w4 = np.where(is_lymph, 0.006, np.where(is_mono, 0.028, np.where(is_gran, 0.028, 0.15)))
        w5 = np.where(is_lymph, 0.004, np.where(is_mono, 0.016, np.where(is_gran, 0.020, 0.11)))

        rad_mod = (
            1.0
            + (w2 * a2_u) * (_COS_2T * np.cos(p2) + _SIN_2T * np.sin(p2))
            + (w3 * a3_u) * (_COS_3T * np.cos(p3) + _SIN_3T * np.sin(p3))
            + (w4 * a4_u) * (_COS_4T * np.cos(p4) + _SIN_4T * np.sin(p4))
            + (w5 * a5_u) * (_COS_5T * np.cos(p5) + _SIN_5T * np.sin(p5))
        )
        rr = r_eff * np.clip(rad_mod, 0.42, 1.48)

        polys = np.empty((n, _N_CELL_PTS, 2), dtype=np.float32)
        polys[..., 0] = units["x"][:, None] + rr * _COS_T
        polys[..., 1] = units["y"][:, None] + rr * _SIN_T
        return polys

    def _tile_slice(self, big_tile: np.ndarray, roi_h: int, w: int, key: int) -> np.ndarray:
        """Zero-copy periodic noise view for the active channel ROI."""
        n = self._tile_size
        ox = (self.seed * 37 + key * 73) % n
        oy = (self.seed * 19 + key * 53) % n
        return big_tile[oy : oy + roi_h, ox : ox + w]

    def _paste_cell_textures(
        self,
        roi_h: int,
        w: int,
        units: dict[str, np.ndarray],
        indices: np.ndarray,
        big_tile: np.ndarray,
        salt: int,
    ) -> np.ndarray:
        """Paste periodic texture anchored rigidly to each cell center (moves with flow)."""
        out = np.zeros((roi_h, w), dtype=np.float32)
        if len(indices) == 0:
            return out
        n = self._tile_size
        xs = units["x"][indices]
        ys = units["y"][indices]
        rs = units["r"][indices]
        uids = units["uid"][indices]
        ox_all = (_hash_u01(uids, salt) * n).astype(np.int32)
        oy_all = (_hash_u01(uids, salt + 137) * n).astype(np.int32)
        for cx, cy, r, ox, oy in zip(xs, ys, rs, ox_all, oy_all):
            pad = int(np.ceil(r * 1.45)) + 2
            icx = int(round(float(cx)))
            icy = int(round(float(cy)))
            x0 = max(0, icx - pad)
            y0 = max(0, icy - pad)
            x1 = min(w, icx + pad + 1)
            y1 = min(roi_h, icy + pad + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            tx0 = (x0 - icx + int(ox)) % n
            ty0 = (y0 - icy + int(oy)) % n
            out[y0:y1, x0:x1] = big_tile[ty0 : ty0 + (y1 - y0), tx0 : tx0 + (x1 - x0)]
        return out

    # ── Brightfield / phase-contrast channel (mode 0) ───────────────────────

    def render_bf(
        self,
        positions: list[tuple[float, float]],
        batch_start: int,
        sample_fsc: np.ndarray,
        sample_ssc: np.ndarray,
        sample_fl1: np.ndarray,
        sample_fl2: np.ndarray,
        sample_pop: np.ndarray,
        sample_is_doublet: np.ndarray,
        sample_is_eos: np.ndarray,
        pair_meta: dict[str, np.ndarray] | None,
        snap_count: int,
        exposure: float = 50.0,
        intensity: float = 100.0,
        event_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        """Render brightfield / phase-contrast imaging flow cytometry frame."""
        h, w = self.height, self.width
        bf_bg, _, vignette = self._get_backgrounds((h, w))
        img = bf_bg.copy()

        # All cells live strictly inside the central fluid channel strip;
        # rasterizing & blurring only on [roi_y0:roi_y1] cuts pixel work in half!
        roi_y0 = max(0, h // 4 - 8)
        roi_y1 = min(h, 3 * h // 4 + 8)
        roi_h = roi_y1 - roi_y0

        units = self._expand_units(
            positions, batch_start, sample_fsc, sample_ssc,
            sample_fl1, sample_fl2, sample_pop, sample_is_doublet,
            sample_is_eos, pair_meta, y_offset=float(roi_y0),
            event_ids=event_ids,
        )

        if units["n"] > 0:
            roi = img[roi_y0:roi_y1]
            polys_f = self._build_body_polygons(units)
            pop = units["pop"]
            cell_idx = np.flatnonzero(pop != 3)
            deb_idx = np.flatnonzero(pop == 3)

            halo_src = np.zeros((roi_h, w), dtype=np.float32)

            # ── Debris fragments (irregular faint translucent pieces) ──
            if len(deb_idx) > 0:
                deb_polys = [np.rint(polys_f[i]).astype(np.int32) for i in deb_idx]
                deb_op = 0.42 + 0.48 * _hash_u01(units["uid"][deb_idx], 911)
                deb_u8 = np.zeros((roi_h, w), dtype=np.uint8)
                _paint_polys(deb_u8, deb_polys, deb_op, bins=16)
                deb_u8 = cv2.GaussianBlur(deb_u8, (0, 0), 0.65)
                deb_f = deb_u8.astype(np.float32) * (1.0 / 255.0)
                roi -= 30.0 * deb_f
                halo_src += 0.52 * deb_f

            # ── Suspended leukocytes (cells) ──
            if len(cell_idx) > 0:
                c_polys_f = polys_f[cell_idx]
                c_centers = np.stack([units["x"][cell_idx], units["y"][cell_idx]], axis=-1)
                c_polys_q = [np.rint(p * 4.0).astype(np.int32) for p in c_polys_f]

                # 1. Cell mask & 3D optical thickness dome T (subpixel anti-aliased)
                mask_u8 = np.zeros((roi_h, w), dtype=np.uint8)
                cv2.fillPoly(mask_u8, c_polys_q, 255, lineType=cv2.LINE_AA, shift=2)
                mask_f = mask_u8.astype(np.float32) * (1.0 / 255.0)

                dome_u8 = np.zeros((roi_h, w), dtype=np.uint8)
                c_anc = c_centers[:, None, :]
                for sc, lv in zip(_T_SCALES, _T_LEVELS):
                    scaled_q = (
                        c_polys_q
                        if sc == 1.0
                        else list(np.rint((c_anc + sc * (c_polys_f - c_anc)) * 4.0).astype(np.int32))
                    )
                    cv2.fillPoly(dome_u8, scaled_q, lv, lineType=cv2.LINE_AA, shift=2)
                dome_u8 = cv2.GaussianBlur(dome_u8, (0, 0), 1.55)
                T = (dome_u8.astype(np.float32) * (1.0 / 255.0)) * mask_f

                # 2. Dark refractive plasma membrane rim (subpixel smooth)
                rim_u8 = np.zeros((roi_h, w), dtype=np.uint8)
                cv2.polylines(rim_u8, c_polys_q, True, 255, 1, lineType=cv2.LINE_AA, shift=2)
                mem_rim = (cv2.GaussianBlur(rim_u8, (0, 0), 0.55).astype(np.float32) * (1.0 / 255.0)) * mask_f

                # 3. Population-specific nuclear anatomy
                nuc_u8 = np.zeros((roi_h, w), dtype=np.uint8)
                nuc_polys_lymph = []
                nuc_polys_mono = []
                nuc_polys_gran = []
                bridge_segs = []

                uid_c = units["uid"][cell_idx]
                phi_all = _hash_u01(uid_c, 1201) * (2.0 * np.pi)
                off_ang = _hash_u01(uid_c, 1303) * (2.0 * np.pi)

                xs_all = units["x"]
                ys_all = units["y"]
                rs_all = units["r"]
                eos_all = units["eos"]

                for k, gi in enumerate(cell_idx):
                    p = int(pop[gi])
                    cx, cy = float(xs_all[gi]), float(ys_all[gi])
                    r = float(rs_all[gi])
                    phi = float(phi_all[k])
                    cphi, sphi = np.cos(phi), np.sin(phi)

                    if p == 0:
                        # Lymphocyte: large round slightly eccentric nucleus with crisp collar
                        rn = r * 0.62
                        oa = float(off_ang[k])
                        nx = cx + 0.06 * r * np.cos(oa)
                        ny = cy + 0.06 * r * np.sin(oa)
                        pts = np.empty((_N_LOBE_PTS, 2), dtype=np.float32)
                        pts[:, 0] = nx + rn * 1.03 * _LOBE_COS
                        pts[:, 1] = ny + rn * 0.97 * _LOBE_SIN
                        nuc_polys_lymph.append(np.rint(pts * 4.0).astype(np.int32))

                    elif p == 1:
                        # Monocyte: prominent eccentric kidney/bean-shaped nucleus
                        oa = float(off_ang[k])
                        nx = cx + 0.10 * r * np.cos(oa)
                        ny = cy + 0.10 * r * np.sin(oa)
                        bu = _BEAN_U * (r * 1.06)
                        bv = _BEAN_V * (r * 1.06)
                        pts = np.empty((_N_BEAN_PTS, 2), dtype=np.float32)
                        pts[:, 0] = nx + bu * cphi - bv * sphi
                        pts[:, 1] = ny + bu * sphi + bv * cphi
                        nuc_polys_mono.append(np.rint(pts * 4.0).astype(np.int32))

                    else:
                        # Granulocyte: 3-lobed (neutrophil) or 2-lobed (eosinophil) nucleus
                        if bool(eos_all[gi]):
                            lobe_angles = (phi - 0.85, phi + 0.85)
                            lobe_r_a, lobe_r_b, orbit = r * 0.30, r * 0.23, r * 0.33
                        else:
                            lobe_angles = (phi - 1.25, phi, phi + 1.25)
                            lobe_r_a, lobe_r_b, orbit = r * 0.27, r * 0.20, r * 0.36

                        lobe_centers = []
                        for la in lobe_angles:
                            lx = cx + orbit * np.cos(la)
                            ly = cy + orbit * np.sin(la)
                            lobe_centers.append((int(round(lx * 4.0)), int(round(ly * 4.0))))
                            cla, sla = np.cos(la + 1.57), np.sin(la + 1.57)
                            u = lobe_r_a * _LOBE_COS
                            v = lobe_r_b * _LOBE_SIN
                            pts = np.empty((_N_LOBE_PTS, 2), dtype=np.float32)
                            pts[:, 0] = lx + u * cla - v * sla
                            pts[:, 1] = ly + u * sla + v * cla
                            nuc_polys_gran.append(np.rint(pts * 4.0).astype(np.int32))
                        for m in range(len(lobe_centers) - 1):
                            bridge_segs.append((lobe_centers[m], lobe_centers[m + 1]))

                if nuc_polys_lymph:
                    cv2.fillPoly(nuc_u8, nuc_polys_lymph, 230, lineType=cv2.LINE_AA, shift=2)
                    cv2.polylines(nuc_u8, nuc_polys_lymph, True, 255, 1, lineType=cv2.LINE_AA, shift=2)
                if nuc_polys_mono:
                    cv2.fillPoly(nuc_u8, nuc_polys_mono, 215, lineType=cv2.LINE_AA, shift=2)
                    cv2.polylines(nuc_u8, nuc_polys_mono, True, 248, 1, lineType=cv2.LINE_AA, shift=2)
                if nuc_polys_gran:
                    cv2.fillPoly(nuc_u8, nuc_polys_gran, 238, lineType=cv2.LINE_AA, shift=2)
                    cv2.polylines(nuc_u8, nuc_polys_gran, True, 255, 1, lineType=cv2.LINE_AA, shift=2)
                for p0, p1 in bridge_segs:
                    cv2.line(nuc_u8, p0, p1, 185, 1, lineType=cv2.LINE_AA, shift=2)

                nuc_f = (cv2.GaussianBlur(nuc_u8, (0, 0), 0.65).astype(np.float32) * (1.0 / 255.0)) * mask_f

                # 4. SSC-proportional cytoplasmic granulation + chromatin texture
                ssc_vals = np.clip((units["ssc"][cell_idx] - 75.0) / 480.0, 0.03, 1.45)
                eos_boost = np.where(units["eos"][cell_idx], 1.38, 1.0)
                ssc_u8 = np.zeros((roi_h, w), dtype=np.uint8)
                _paint_polys(
                    ssc_u8, c_polys_q, np.clip(ssc_vals * eos_boost / 1.6, 0.0, 1.0),
                    bins=24, shift=2,
                )
                ssc_field = ssc_u8.astype(np.float32) * (1.6 / 255.0)

                tex_fine = self._paste_cell_textures(roi_h, w, units, cell_idx, self._tile_fine_big, salt=2111)
                tex_med = self._paste_cell_textures(roi_h, w, units, cell_idx, self._tile_med_big, salt=2503)

                cyto_mask = mask_f * np.clip(1.0 - 0.80 * nuc_f, 0.10, 1.0)
                gran_dark = np.clip(tex_fine - 0.42, 0.0, None) * ssc_field * cyto_mask
                gran_bright = np.clip(-tex_fine - 0.72, 0.0, None) * ssc_field * cyto_mask

                # 5. Compose cell brightfield / phase-contrast signal in-place on ROI
                roi -= 14.0 * T
                roi -= 15.0 * (ssc_field * cyto_mask * T)
                roi -= 40.0 * mem_rim
                roi -= 46.0 * nuc_f
                roi -= 34.0 * gran_dark
                roi -= (11.5 * tex_med + 4.5 * tex_fine) * nuc_f
                roi += 14.0 * gran_bright

                halo_src += 0.66 * mask_f + 0.54 * T

            # 6. Single-blur bidirectional phase edge:
            #    positive (blur - S) -> bright outer phase halo
            #    negative (S - blur) -> crisp dark inner plasma membrane bevel
            halo_blur = cv2.GaussianBlur(halo_src, (0, 0), 1.90)
            diff = halo_blur - halo_src
            roi += 135.0 * np.clip(diff, 0.0, None)
            roi -= 40.0 * np.clip(-diff, 0.0, None)

        # ── Optical PSF + slight horizontal flow-axis motion blur ──
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=0.78, sigmaY=0.50)

        # Uneven illumination / vignetting & exposure/intensity scaling
        scale = (float(exposure) / 50.0) * _norm_intensity(intensity)
        img *= vignette
        if scale != 1.0:
            img *= scale

        # Realistic sCMOS sensor noise (read + photon shot noise)
        noise_rng = np.random.default_rng(self.seed + 20000 + snap_count)
        noise = noise_rng.standard_normal((h, w), dtype=np.float32)
        img += noise * (1.6 + 0.24 * np.sqrt(np.maximum(img, 0.0)))

        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ── Epifluorescence channels (mode 1 FL1-FITC & mode 2 FL2-PE) ──────────

    def render_fl(
        self,
        channel: int,
        positions: list[tuple[float, float]],
        batch_start: int,
        sample_fsc: np.ndarray,
        sample_ssc: np.ndarray,
        sample_fl1: np.ndarray,
        sample_fl2: np.ndarray,
        sample_pop: np.ndarray,
        sample_is_doublet: np.ndarray,
        sample_is_eos: np.ndarray,
        pair_meta: dict[str, np.ndarray] | None,
        snap_count: int,
        exposure: float = 50.0,
        intensity: float = 100.0,
        event_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        """Render FL1-FITC (channel=1) or FL2-PE (channel=2) epifluorescence frame."""
        h, w = self.height, self.width
        _, fl_bg, vignette = self._get_backgrounds((h, w))
        sig = fl_bg.copy()

        roi_y0 = max(0, h // 4 - 12)
        roi_y1 = min(h, 3 * h // 4 + 12)
        roi_h = roi_y1 - roi_y0

        units = self._expand_units(
            positions, batch_start, sample_fsc, sample_ssc,
            sample_fl1, sample_fl2, sample_pop, sample_is_doublet,
            sample_is_eos, pair_meta, y_offset=float(roi_y0),
            event_ids=event_ids,
        )

        if units["n"] > 0:
            polys_f = self._build_body_polygons(units)
            fl_vals = units["fl1"] if channel == 1 else units["fl2"]
            pop = units["pop"]
            is_eos = units["eos"]
            is_dbl = units["is_dbl"]

            # Map raw cytometry FL intensity (~15..700) to normalized brightness [0, 1.25]
            # with smooth highlight compression so bright membrane rings stay silky & unclipped
            raw = fl_vals / 420.0
            amp = raw / (1.0 + 0.38 * np.maximum(raw - 0.60, 0.0))
            amp = np.clip(amp, 0.0, 1.25)

            is_deb = pop == 3
            # Eosinophils in FL1 autofluoresce from intracellular cytoplasmic granules
            is_gran_af = (channel == 1) & is_eos & (~is_deb)
            is_pos_surface = (fl_vals >= 52.0) & (~is_deb) & (~is_gran_af)
            is_neg_af = (~is_pos_surface) & (~is_gran_af)

            centers = np.stack([units["x"], units["y"]], axis=-1)
            anc = centers[:, None, :]
            rim_polys_f = anc + 0.93 * (polys_f - anc)

            body_f = np.zeros((roi_h, w), dtype=np.float32)
            rim_f = np.zeros((roi_h, w), dtype=np.float32)
            gran_f = np.zeros((roi_h, w), dtype=np.float32)
            af_f = np.zeros((roi_h, w), dtype=np.float32)

            def _accum_surface(indices: np.ndarray) -> None:
                if len(indices) == 0:
                    return
                sub_amp = np.clip(amp[indices] / 1.25, 0.0, 1.0)
                sub_body_q = [np.rint(polys_f[i] * 4.0).astype(np.int32) for i in indices]
                sub_rim_q = [np.rint(rim_polys_f[i] * 4.0).astype(np.int32) for i in indices]

                b_u8 = np.zeros((roi_h, w), dtype=np.uint8)
                _paint_polys(b_u8, sub_body_q, sub_amp, bins=48, shift=2)
                body_f[:] += b_u8.astype(np.float32) * (1.25 / 255.0)

                # Subpixel anti-aliased 1px/2px membrane ring -> silky circular fluorescence limb
                r_u8 = np.zeros((roi_h, w), dtype=np.uint8)
                _stroke_polys(r_u8, sub_rim_q, sub_amp, thickness=1, bins=48, shift=2)
                rim_f[:] += r_u8.astype(np.float32) * (1.25 / 255.0)

            dbl_second = is_dbl & ((units["uid"] & 1) == 1)
            _accum_surface(np.flatnonzero(is_pos_surface & (~dbl_second)))
            _accum_surface(np.flatnonzero(is_pos_surface & dbl_second))

            gran_idx = np.flatnonzero(is_gran_af)
            if len(gran_idx) > 0:
                g_polys_q = [np.rint(polys_f[i] * 4.0).astype(np.int32) for i in gran_idx]
                g_u8 = np.zeros((roi_h, w), dtype=np.uint8)
                _paint_polys(g_u8, g_polys_q, np.clip(amp[gran_idx] / 1.25, 0.0, 1.0), bins=24, shift=2)
                gran_f = g_u8.astype(np.float32) * (1.25 / 255.0)

            af_idx = np.flatnonzero(is_neg_af)
            if len(af_idx) > 0:
                af_polys_q = [np.rint(polys_f[i] * 4.0).astype(np.int32) for i in af_idx]
                af_amp = np.clip(amp[af_idx] / 0.35, 0.0, 1.0)
                af_u8 = np.zeros((roi_h, w), dtype=np.uint8)
                _paint_polys(af_u8, af_polys_q, af_amp, bins=24, shift=2)
                af_f = af_u8.astype(np.float32) * (0.35 / 255.0)

            # Subtle organic membrane receptor patching / clustering (anchored per-cell)
            all_idx = np.arange(units["n"], dtype=np.int64)
            tex_med = self._paste_cell_textures(
                roi_h, w, units, all_idx, self._tile_med_big, salt=3109 + channel * 41
            )
            patch_mod = np.clip(0.90 + 0.22 * tex_med, 0.55, 1.32)

            # Combine crisp membrane rim + optical spherical-shell limb gradient (body - blur(body))
            rim_soft = cv2.GaussianBlur(rim_f, (0, 0), 0.72)
            limb_grad = np.clip(body_f - cv2.GaussianBlur(body_f, (0, 0), 1.8), 0.0, None)
            cell_sig = 215.0 * (
                (0.95 * rim_soft + 0.85 * limb_grad) * patch_mod
                + 0.32 * body_f * np.clip(0.90 + 0.20 * tex_med, 0.55, 1.28)
            )

            if len(gran_idx) > 0:
                tex_fine = self._paste_cell_textures(
                    roi_h, w, units, gran_idx, self._tile_fine_big, salt=3889
                )
                gran_mod = np.clip(0.75 + 0.36 * tex_fine, 0.25, 1.48)
                cell_sig += 155.0 * gran_f * gran_mod

            if len(af_idx) > 0:
                cell_sig += 135.0 * af_f * np.clip(0.88 + 0.16 * tex_med, 0.55, 1.20)

            # Anisotropic PSF + widefield glow on ROI strip
            cell_sig = cv2.GaussianBlur(cell_sig, (0, 0), sigmaX=0.92, sigmaY=0.72)
            cell_sig += 0.20 * _blur(cell_sig, 4.5)
            sig[roi_y0:roi_y1] += cell_sig

        # Vignetting + exposure / intensity gain (nominal FL exposure ~65 ms)
        scale = (float(exposure) / 65.0) * _norm_intensity(intensity)
        sig *= vignette
        if scale != 1.0:
            sig *= scale

        # Camera baseline offset + sparse hot pixels
        sig += 3.2
        hot_idx, hot_amp = self._get_hot_pixels((h, w))
        sig.reshape(-1)[hot_idx] += hot_amp * (float(exposure) / 65.0)

        # Realistic sCMOS shot + read noise
        noise_rng = np.random.default_rng(
            self.seed + (30000 if channel == 1 else 40000) + snap_count
        )
        noise = noise_rng.standard_normal((h, w), dtype=np.float32)
        sig += noise * (1.45 + 0.30 * np.sqrt(np.maximum(sig, 0.0)))

        return np.clip(sig, 0.0, 255.0).astype(np.uint8)
