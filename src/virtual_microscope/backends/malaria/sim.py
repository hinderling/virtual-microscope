"""
MalariaSmearSim — Photorealistic Giemsa-stained thin blood smear with Plasmodium falciparum.

Simulates a 100x oil-immersion Giemsa-stained thin peripheral blood smear containing
intra-erythrocytic Plasmodium parasites:
  - Normal RBCs: translucent biconcave discs (~7 µm diameter) rendered with
    Beer-Lambert optical density (warm pinkish-buff / dusty rose with distinct
    translucent central pallor, natural anisocytosis/anisochromia, occasional
    overlapping pairs, subtle echinocytes, ovalocytes, and rouleaux chains),
    filling the entire world edge-to-edge with zero margin border.
  - Infected RBCs: P. falciparum stages with textbook WHO/CDC morphology:
      * Ring (early trophozoite): delicate sky-blue/periwinkle signet ring with
        1-2 crisp ruby-magenta chromatin dots ("signet" and "headphone" double-dot
        forms), plus peripheral appliqué/accolé rim forms and multi-infected RBCs.
      * Trophozoite: thicker irregular lobulated pale-blue cytoplasm, prominent
        ruby chromatin mass, pale food vacuole, dark golden-brown hemozoin pigment
        granules, and subtle Maurer's clefts.
      * Schizont: rosette/cluster of 8-18 tiny purple merozoite nuclei with pale
        cytoplasmic halos around a clumped dark-brown hemozoin core.
      * Gametocyte: diagnostic P. falciparum banana/crescent shape with Laveran's
        bib remnant membrane, macro/micro dimorphism, central chromatin, and coarse
        hemozoin pigment.
  - WBCs: segmented neutrophils (irregular multi-lobed deep violet nuclei with
    chromatin filaments in finely granular pink cytoplasm) and lymphocytes
    (eccentric clumped nucleus + pale sky-blue rim).
  - Platelets: soft lavender-pink granular tufts with azurophilic purple granules.

Channels:
  - mode 0: Brightfield Giemsa stain (RGB output)
  - mode 1: chromatin-aid — parasite chromatin fluorescence overlay (2D uint8)
  - mode 2: RBC-overlay — infected RBC outline overlay (2D uint8)
"""

from __future__ import annotations

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


def _pyramid_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast Gaussian blur for 2D or 3D images using power-of-two downsampling
    when sigma >= 4.0 (constant cost even for large Z-defocus)."""
    if sigma <= 0.25:
        return img
    if sigma < 4.0:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape[:2]
    k = 1 << int(np.log2(sigma / 2.0))
    while k > 1 and (w % k or h % k):
        k >>= 1
    small = cv2.resize(img, (w // k, h // k), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class MalariaSmearSim(SimBase):
    """Giemsa-stained thin blood smear with P. falciparum parasites.

    Primary workflow: scan at 40x/100x oil immersion, identify infected RBCs,
    classify parasite stages, and calculate parasitemia.
    """

    # Parasite stage parameters (empirically calibrated to 100x Giemsa micrographs)
    PARASITE_STAGES = {
        "ring": {
            "fraction": 0.70,
            "size_ratio": 0.26,
            "chromatin_dots": (1, 2),
            "color_cyto": (122, 132, 174),     # delicate hair-thin dusty periwinkle blue
            "color_chromatin": (106, 34, 110), # crisp deep muted ruby-plum chromatin dot
        },
        "trophozoite": {
            "fraction": 0.10,
            "size_ratio": 0.66,
            "chromatin_dots": (1, 1),
            "color_cyto": (158, 160, 194),     # translucent mottled dusty lavender-blue
            "color_chromatin": (124, 58, 126), # irregular dusty plum chromatin mass
        },
        "schizont": {
            "fraction": 0.05,
            "size_ratio": 0.82,
            "chromatin_dots": (10, 16),        # organic merozoite cluster
            "color_cyto": (172, 166, 198),     # pale translucent dusty lavender matrix
            "color_chromatin": (110, 48, 118), # mottled dusty purple merozoite nuclei
        },
        "gametocyte": {
            "fraction": 0.15,
            "size_ratio": 1.15,
            "chromatin_dots": (1, 1),
            "color_cyto": (152, 150, 184),     # translucent dusty slate-lavender crescent
            "color_chromatin": (132, 74, 130), # diffuse dusty mauve-plum chromatin
        },
    }

    # Stage progression thresholds (hours of parasite age)
    STAGE_THRESHOLDS = {
        "ring": (0, 16),
        "trophozoite": (16, 36),
        "schizont": (36, 48),
    }

    # Antimalarial drug profiles
    DRUG_PROFILES = {
        "artemisinin": {
            "kill_rates": {
                "ring": 0.15,
                "trophozoite": 0.08,
                "schizont": 0.05,
                "gametocyte": 0.02,
            },
            "onset_rate": 0.15,
            "washout_rate": 0.08,
        },
        "chloroquine": {
            "kill_rates": {
                "ring": 0.02,
                "trophozoite": 0.12,
                "schizont": 0.10,
                "gametocyte": 0.01,
            },
            "onset_rate": 0.10,
            "washout_rate": 0.05,
        },
    }

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_rbc: int = 5000,
        n_wbc: int = 8,
        parasitemia: float = 0.05,
        stage_distribution: dict | None = None,
        multi_infection_rate: float = 0.10,
        n_platelets: int = 0,
        applique_rate: float = 0.35,
        rouleaux_fraction: float = 0.04,
        echinocyte_fraction: float = 0.04,
        ovalocyte_fraction: float = 0.02,
        seed: int = 42,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=world_size,
            height=world_size,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            seed=seed,
            internal_scale=internal_scale,
            auto_step=False,
            snaps_per_step=2,
            mode_map={
                ("mScarlet3(569/582)", "ORANGE"): 1,  # chromatin-aid
                ("miRFP670(642/670)", "RED"): 2,      # RBC-overlay
            },
        )

        # Override DOF table (malaria uses 0.5 µm DOF at 100x oil immersion)
        self._dof_table = {10: 6.0, 20: 4.0, 40: 1.5, 100: 0.5}
        self._seed = int(seed)
        self._noise_rng = np.random.default_rng(seed + 7777)
        self._render_rng = np.random.default_rng(seed + 5555)
        self._sensor_rng = np.random.default_rng(seed + 9991)

        # Dynamic lifecycle
        self._hours_per_step = 2.0
        self._destroyed = None
        self._dirty = False
        self._step_count = 0
        self._max_parasitemia = 0.25

        # Drug state
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_washing_out = False

        # Cell parameters
        self.n_rbc = int(n_rbc)
        self.n_wbc = int(n_wbc)
        self.parasitemia = float(parasitemia)
        self.multi_infection_rate = float(multi_infection_rate)
        self._applique_rate = float(applique_rate)
        self._rouleaux_fraction = float(rouleaux_fraction)
        self._echinocyte_fraction = float(echinocyte_fraction)
        self._ovalocyte_fraction = float(ovalocyte_fraction)

        if n_platelets == 0:
            n_platelets = max(20, self.n_rbc // 18)
        self.n_platelets = int(n_platelets)

        if stage_distribution is not None:
            self._stage_dist = dict(stage_distribution)
        else:
            self._stage_dist = {
                k: v["fraction"] for k, v in self.PARASITE_STAGES.items()
            }

        # Photorealistic RGB Giemsa pH 7.2 optical palette (empirically matched to 100x micrographs)
        self.rgb_mode = True
        self._bg_color = np.array([232.0, 227.0, 224.0], dtype=np.float32)
        # Beer-Lambert hemoglobin optical depth:
        # Produces authentic muted dusty mauve-taupe / dusty rose-buff RBCs ~RGB(196, 174, 174)
        # with subtle translucent central pallor ~RGB(217, 203, 202), NEVER glossy rubber balls.
        self._hb_od = np.array([0.140, 0.266, 0.252], dtype=np.float32)
        self._hemozoin_dark = (52, 40, 32)
        self._hemozoin_gold = (102, 74, 42)
        self._ghost_outline = (198, 188, 186)
        self._wbc_nuc = (112, 62, 128)
        self._wbc_nuc_dark = (74, 38, 92)
        self._wbc_nuc_light = (158, 112, 164)
        self._wbc_cyto_neut = (224, 204, 210)
        self._wbc_cyto_lymph = (182, 184, 208)

        # Optical pipeline (kept compatible with SimBase hooks: bleaching, AO, STED, Modality)
        self._malaria_pipeline = OpticalPipeline(
            psf_sigma=0.45,
            noise={"photon_scale": 600.0, "read_std": 1.2},
            vignette=0.07,
            rng_seed=seed + 3333,
        )
        self._pipeline = {
            0: self._malaria_pipeline,
            1: OpticalPipeline(
                psf_sigma=0.45,
                noise={"photon_scale": 500.0, "read_std": 1.0},
                vignette=0.04,
                rng_seed=seed + 3334,
            ),
            2: OpticalPipeline(
                psf_sigma=0.35,
                noise={"photon_scale": 500.0, "read_std": 1.0},
                vignette=0.04,
                rng_seed=seed + 3335,
            ),
        }

        # Render caches (RBC OD+cov stamps, platelet stamps, parasite patch+chrom cache, viewport & world cache)
        self._stamp_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._plt_stamp_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._parasite_patch_cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = {}
        self._vignette_cache: dict[tuple[int, int, float], np.ndarray] = {}
        self._bg_wash_world: np.ndarray | None = None
        self._viewport_cache_key = None
        self._viewport_cache_img: np.ndarray | None = None
        self._direct_viewport: bool = False

        # Low-mag (10x / 20x) cached world buffers (built lazily at 2x scale)
        self._world_cache_scale = 2
        self._bf_full: np.ndarray | None = None
        self._nuc_full: np.ndarray | None = None
        self._mem_full: np.ndarray | None = None

        # Generate biological specimen (fast, edge-to-edge, zero white border!)
        self._generate_cells()
        self._build_bg_wash()

    # ──────────────────────────────────────────────────────────
    # Cell & Parasite Generation (edge-to-edge, zero white border)
    # ──────────────────────────────────────────────────────────

    def _build_bg_wash(self) -> None:
        """Precompute smooth low-frequency plasma stain wash over the world."""
        rng = np.random.default_rng(self._seed + 4111)
        gw = max(8, self.width // 24)
        gh = max(8, self.height // 24)
        wash = rng.normal(0.0, 2.5, (gh, gw, 3)).astype(np.float32)
        lum = wash.mean(axis=2, keepdims=True)
        wash = 0.78 * lum + 0.22 * wash
        wash = cv2.GaussianBlur(wash, (0, 0), 1.4)
        self._bg_wash_world = cv2.resize(
            wash, (self.width, self.height), interpolation=cv2.INTER_CUBIC
        )

    def _pack_rbc_positions(self, n: int, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fast edge-to-edge monolayer packing across [0, width] x [0, height].

        Uses a shuffled jittered hexagonal lattice + spatial hash so 5000 RBCs
        pack in ~20 ms with zero blank margin border, crisp inter-cell plasma
        gaps, and ~11% natural gently overlapping pairs.
        """
        rng = self.rng
        w, h = float(self.width), float(self.height)
        xs = np.empty(n, dtype=np.float64)
        ys = np.empty(n, dtype=np.float64)

        if n <= 0:
            return xs, ys

        cell = max(4.0, float(np.median(radii)) * 2.15)
        gx = int(np.ceil(w / cell)) + 2
        gy = int(np.ceil(h / cell)) + 2
        grid: list[list[tuple[float, float, float]]] = [[] for _ in range(gx * gy)]

        area_per_cell = (w * h) / max(n * 1.12, 1.0)
        dx_hex = np.sqrt(area_per_cell * 2.0 / np.sqrt(3.0))
        dy_hex = dx_hex * (np.sqrt(3.0) / 2.0)
        ny_lat = int(np.ceil(h / dy_hex)) + 2
        nx_lat = int(np.ceil(w / dx_hex)) + 2
        iy, ix = np.mgrid[0:ny_lat, 0:nx_lat]
        cx_lat = (ix.astype(np.float64) + 0.5 * (iy & 1)) * dx_hex - 0.25 * dx_hex
        cy_lat = iy.astype(np.float64) * dy_hex - 0.25 * dy_hex
        cx_lat = cx_lat.ravel() + rng.uniform(-0.46 * dx_hex, 0.46 * dx_hex, cx_lat.size)
        cy_lat = cy_lat.ravel() + rng.uniform(-0.46 * dy_hex, 0.46 * dy_hex, cy_lat.size)
        valid = (cx_lat >= -1.0) & (cx_lat <= w + 1.0) & (cy_lat >= -1.0) & (cy_lat <= h + 1.0)
        cand_x = cx_lat[valid]
        cand_y = cy_lat[valid]
        perm = rng.permutation(len(cand_x))
        cand_x = cand_x[perm]
        cand_y = cand_y[perm]
        cand_ptr = 0
        n_cand = len(cand_x)

        overlap_flags = rng.random(n) < 0.11

        order = np.argsort(-radii)
        for k in order:
            r = float(radii[k])
            sep_factor = 0.62 if overlap_flags[k] else 0.96
            placed = False

            for _ in range(2):
                if cand_ptr >= n_cand:
                    break
                x = float(cand_x[cand_ptr])
                y = float(cand_y[cand_ptr])
                cand_ptr += 1
                cix = max(0, min(gx - 1, int(x / cell)))
                ciy = max(0, min(gy - 1, int(y / cell)))
                ok = True
                for ddy in (-1, 0, 1):
                    cy_i = ciy + ddy
                    if cy_i < 0 or cy_i >= gy:
                        continue
                    row_off = cy_i * gx
                    for ddx in (-1, 0, 1):
                        cx_i = cix + ddx
                        if cx_i < 0 or cx_i >= gx:
                            continue
                        for (px, py, pr) in grid[row_off + cx_i]:
                            min_d = (r + pr) * sep_factor
                            dx_ = px - x
                            dy_ = py - y
                            if dx_ * dx_ + dy_ * dy_ < min_d * min_d:
                                ok = False
                                break
                        if not ok:
                            break
                    if not ok:
                        break
                if ok:
                    xs[k] = x
                    ys[k] = y
                    grid[ciy * gx + cix].append((x, y, r))
                    placed = True
                    break

            if not placed:
                for _ in range(14):
                    x = float(rng.uniform(-0.5, w + 0.5))
                    y = float(rng.uniform(-0.5, h + 0.5))
                    cix = max(0, min(gx - 1, int(x / cell)))
                    ciy = max(0, min(gy - 1, int(y / cell)))
                    ok = True
                    for ddy in (-1, 0, 1):
                        cy_i = ciy + ddy
                        if cy_i < 0 or cy_i >= gy:
                            continue
                        row_off = cy_i * gx
                        for ddx in (-1, 0, 1):
                            cx_i = cix + ddx
                            if cx_i < 0 or cx_i >= gx:
                                continue
                            for (px, py, pr) in grid[row_off + cx_i]:
                                min_d = (r + pr) * sep_factor
                                dx_ = px - x
                                dy_ = py - y
                                if dx_ * dx_ + dy_ * dy_ < min_d * min_d:
                                    ok = False
                                    break
                            if not ok:
                                break
                        if not ok:
                            break
                    if ok:
                        xs[k] = x
                        ys[k] = y
                        grid[ciy * gx + cix].append((x, y, r))
                        placed = True
                        break

            if not placed:
                xs[k] = float(rng.uniform(0.0, w))
                ys[k] = float(rng.uniform(0.0, h))
                cix = max(0, min(gx - 1, int(xs[k] / cell)))
                ciy = max(0, min(gy - 1, int(ys[k] / cell)))
                grid[ciy * gx + cix].append((xs[k], ys[k], r))

        return xs, ys

    def _add_rouleaux_chains(self, n_chain_cells: int) -> None:
        """Place a small fraction of RBCs as stacked coin chains (rouleaux)."""
        if n_chain_cells <= 0 or self.n_rbc < 5:
            return
        rng = self.rng
        chain_size_options = (3, 4, 5)
        idx_pool = np.arange(self.n_rbc - n_chain_cells, self.n_rbc)
        consumed = 0
        while consumed < len(idx_pool):
            chain_n = min(int(rng.choice(chain_size_options)), len(idx_pool) - consumed)
            if chain_n < 2:
                break
            r = float(rng.uniform(3.1, 3.8))
            pad = r * 1.5
            cx = float(rng.uniform(pad, self.width - pad))
            cy = float(rng.uniform(pad, self.height - pad))
            theta = float(rng.uniform(0, 2 * np.pi))
            ux, uy = np.cos(theta), np.sin(theta)
            spacing = r * 1.38
            for k in range(chain_n):
                global_idx = int(idx_pool[consumed])
                self._rbc_x[global_idx] = cx + (k - (chain_n - 1) / 2.0) * spacing * ux
                self._rbc_y[global_idx] = cy + (k - (chain_n - 1) / 2.0) * spacing * uy
                self._rbc_radius[global_idx] = r
                self._rbc_in_rouleaux[global_idx] = True
                consumed += 1

    def _generate_cells(self) -> None:
        """Generate edge-to-edge RBC monolayer, WBCs, platelets, and parasites."""
        rng = self.rng

        # RBC radii (mild natural anisocytosis, ~7 µm diameter)
        self._rbc_radius = rng.normal(3.35, 0.34, self.n_rbc).clip(2.4, 4.4)

        # Morphology: 0=biconcave disc, 1=echinocyte, 2=ovalocyte
        morph_codes = np.zeros(self.n_rbc, dtype=np.int8)
        n_echino = int(round(self._echinocyte_fraction * self.n_rbc))
        n_oval = int(round(self._ovalocyte_fraction * self.n_rbc))
        if n_echino + n_oval > 0 and self.n_rbc > 0:
            n_pick = min(self.n_rbc, n_echino + n_oval)
            picks = rng.choice(self.n_rbc, size=n_pick, replace=False)
            morph_codes[picks[: min(n_echino, n_pick)]] = 1
            morph_codes[picks[min(n_echino, n_pick) :]] = 2
        self._rbc_morph = morph_codes
        self._rbc_angle = rng.uniform(0, 2 * np.pi, self.n_rbc)
        self._rbc_variant = rng.integers(0, 18, self.n_rbc, dtype=np.int8)
        self._rbc_flip = rng.integers(0, 8, self.n_rbc, dtype=np.int8)
        self._rbc_in_rouleaux = np.zeros(self.n_rbc, dtype=bool)

        # Natural hemoglobin density + subtle warm/cool tint jitter (anisochromia)
        self._rbc_brightness = rng.uniform(0.80, 1.20, self.n_rbc).astype(np.float32)
        self._rbc_tint = rng.normal(0.0, 0.018, (self.n_rbc, 3)).astype(np.float32)

        # Edge-to-edge RBC monolayer packing (NO white margin border!)
        self._rbc_x = np.zeros(self.n_rbc, dtype=np.float64)
        self._rbc_y = np.zeros(self.n_rbc, dtype=np.float64)
        n_rouleaux = int(round(self._rouleaux_fraction * self.n_rbc))
        n_packed = self.n_rbc - n_rouleaux
        if n_packed > 0:
            pxs, pys = self._pack_rbc_positions(n_packed, self._rbc_radius[:n_packed])
            self._rbc_x[:n_packed] = pxs
            self._rbc_y[:n_packed] = pys
        self._add_rouleaux_chains(n_rouleaux)

        # Infection assignment
        n_infected = int(round(self.parasitemia * self.n_rbc))
        if n_infected > 0 and self.n_rbc > 0:
            infected_indices = rng.choice(
                self.n_rbc, min(n_infected, self.n_rbc), replace=False
            )
        else:
            infected_indices = np.array([], dtype=np.int64)
        self._infected = np.zeros(self.n_rbc, dtype=bool)
        self._infected[infected_indices] = True
        self.n_infected = int(self._infected.sum())

        # Assign parasite stages and placements
        self._parasites: list[list[dict]] = []
        stage_names = list(self._stage_dist.keys())
        stage_probs = np.array([self._stage_dist[s] for s in stage_names], dtype=np.float64)
        stage_probs /= stage_probs.sum()
        stage_counts = {s: 0 for s in self.PARASITE_STAGES}

        for i in range(self.n_rbc):
            if not self._infected[i]:
                self._parasites.append([])
                continue

            if rng.random() < self.multi_infection_rate:
                n_parasites = 2 if rng.random() < 0.84 else 3
            else:
                n_parasites = 1

            r = float(self._rbc_radius[i])
            base_sector = float(rng.uniform(0, 2 * np.pi))
            cell_parasites = []

            for p_idx in range(n_parasites):
                if n_parasites > 1 and p_idx > 0 and "ring" in stage_names:
                    stage = "ring" if rng.random() < 0.90 else str(
                        rng.choice(stage_names, p=stage_probs)
                    )
                else:
                    stage = str(rng.choice(stage_names, p=stage_probs))

                angle = float(rng.uniform(0, 2 * np.pi))
                dot_lo, dot_hi = self.PARASITE_STAGES[stage]["chromatin_dots"]
                if stage == "ring":
                    n_dots = 2 if rng.random() < 0.40 else 1
                else:
                    n_dots = int(rng.integers(dot_lo, dot_hi + 1))

                gam_sex = None
                if stage == "gametocyte":
                    gam_sex = "macro" if rng.random() < 0.60 else "micro"

                ring_scale = float(rng.uniform(0.22, 0.28))
                # Multi-infected RBCs look cleanest as crisp non-overlapping internal rings
                is_applique = bool(
                    stage == "ring"
                    and n_parasites == 1
                    and rng.random() < self._applique_rate
                )

                if stage == "ring":
                    if is_applique:
                        edge_angle = float(rng.uniform(0, 2 * np.pi))
                        off_x = r * 0.90 * np.cos(edge_angle)
                        off_y = r * 0.90 * np.sin(edge_angle)
                        angle = edge_angle
                    else:
                        if n_parasites > 1:
                            sec_a = base_sector + p_idx * (2.0 * np.pi / n_parasites) + float(rng.uniform(-0.18, 0.18))
                            rad = r * float(rng.uniform(0.36, 0.46))
                            off_x = rad * np.cos(sec_a)
                            off_y = rad * np.sin(sec_a)
                            ring_scale = float(rng.uniform(0.20, 0.24))
                        else:
                            max_off = r * max(0.08, 0.76 - ring_scale)
                            rad = float(np.sqrt(rng.uniform(0.04, 1.0))) * max_off
                            a_off = float(rng.uniform(0, 2 * np.pi))
                            off_x = rad * np.cos(a_off)
                            off_y = rad * np.sin(a_off)
                elif stage == "trophozoite":
                    off_x = float(rng.uniform(-r * 0.12, r * 0.12))
                    off_y = float(rng.uniform(-r * 0.12, r * 0.12))
                elif stage == "schizont":
                    off_x = float(rng.uniform(-r * 0.05, r * 0.05))
                    off_y = float(rng.uniform(-r * 0.05, r * 0.05))
                else:  # gametocyte
                    off_x = float(rng.uniform(-r * 0.10, r * 0.10))
                    off_y = float(rng.uniform(-r * 0.10, r * 0.10))

                if stage == "gametocyte":
                    age = -1.0
                elif stage in self.STAGE_THRESHOLDS:
                    lo, hi = self.STAGE_THRESHOLDS[stage]
                    age = float(rng.uniform(lo, hi))
                else:
                    age = 0.0

                double_close = bool(rng.random() < 0.68)
                cell_parasites.append({
                    "stage": stage,
                    "offset_x": float(off_x),
                    "offset_y": float(off_y),
                    "angle": angle,
                    "n_dots": n_dots,
                    "gam_sex": gam_sex,
                    "applique": is_applique,
                    "ring_scale": ring_scale,
                    "double_close": double_close,
                    "age": age,
                    "p_seed": int(rng.integers(1, 2**31 - 1)),
                })
                if stage in stage_counts:
                    stage_counts[stage] += 1
            self._parasites.append(cell_parasites)

        self._stage_counts = stage_counts
        self._dominant_stage = (
            max(stage_counts, key=stage_counts.get)
            if any(v > 0 for v in stage_counts.values())
            else "ring"
        )
        self._destroyed = np.zeros(self.n_rbc, dtype=bool)

        # WBCs scattered across full edge-to-edge world
        self._wbc_x = rng.uniform(6.0, self.width - 6.0, self.n_wbc)
        self._wbc_y = rng.uniform(6.0, self.height - 6.0, self.n_wbc)
        n_neut = max(1, (self.n_wbc + 1) // 2) if self.n_wbc > 0 else 0
        wbc_types = ["neutrophil"] * n_neut + ["lymphocyte"] * max(0, self.n_wbc - n_neut)
        rng.shuffle(wbc_types)
        self._wbc_types = wbc_types[: self.n_wbc]
        self._wbc_radius = np.array(
            [6.3 if t == "neutrophil" else 4.6 for t in self._wbc_types],
            dtype=np.float64,
        )
        self._wbc_seeds = rng.integers(1, 2**31 - 1, size=self.n_wbc)

        # Platelets scattered across full edge-to-edge world
        self._plt_x = rng.uniform(0.0, float(self.width), self.n_platelets)
        self._plt_y = rng.uniform(0.0, float(self.height), self.n_platelets)
        self._plt_radius = rng.uniform(1.05, 1.65, self.n_platelets)
        self._plt_variant = rng.integers(0, 6, self.n_platelets, dtype=np.int8)
        self._plt_flip = rng.integers(0, 8, self.n_platelets, dtype=np.int8)

        # Spatial x-sort indices for O(log N + K) viewport queries
        self._rbc_x_order = np.argsort(self._rbc_x)
        self._rbc_x_sorted = self._rbc_x[self._rbc_x_order]
        self._plt_x_order = np.argsort(self._plt_x)
        self._plt_x_sorted = self._plt_x[self._plt_x_order]
        self._invalidate_render_caches()

    def _invalidate_render_caches(self) -> None:
        self._viewport_cache_key = None
        self._viewport_cache_img = None
        self._parasite_patch_cache.clear()
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None

    # ──────────────────────────────────────────────────────────
    # Beer-Lambert Biconcave RBC & Platelet Stamp Banks
    # ──────────────────────────────────────────────────────────

    def _get_rbc_od_stamp(
        self, morph: int, variant: int, radius_px: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return cached (h_map, cov_mask) float32 pair for an organic non-circular RBC.

        Every single variant has genuine low-order Fourier contour irregularity,
        subtle ellipticity, off-center gradual biconcave pallor, and internal
        micro-mottling — NO cell is ever a mathematical circle or shiny 3D sphere.
        """
        r_quant = max(1.5, round(radius_px * 2.0) / 2.0)
        key = (morph, variant, r_quant)
        cached = self._stamp_cache.get(key)
        if cached is not None:
            return cached

        vrng = np.random.default_rng(10007 * (morph + 1) + 7919 * (variant + 1) + 37)

        if morph == 2:
            aspect = float(vrng.uniform(1.24, 1.42))
            pad_r = int(np.ceil(r_quant * np.sqrt(aspect) * 1.15)) + 2
        elif morph == 1:
            aspect = float(vrng.uniform(0.90, 1.12))
            pad_r = int(np.ceil(r_quant * 1.22)) + 2
        else:
            aspect = float(vrng.uniform(0.85, 1.16))
            pad_r = int(np.ceil(r_quant * np.sqrt(max(aspect, 1.0 / aspect)) * 1.16)) + 2

        yy, xx = np.mgrid[-pad_r : pad_r + 1, -pad_r : pad_r + 1].astype(np.float32)
        rx_scale = r_quant * np.sqrt(aspect)
        ry_scale = r_quant / np.sqrt(aspect)
        ux = xx / rx_scale
        uy = yy / ry_scale
        theta = np.arctan2(uy, ux)
        rho = np.hypot(ux, uy)

        if morph == 1:
            # Organic mildly crenated echinocyte (irregular soft scallops, NOT flower cookie-cutter)
            n_lobes = int(vrng.integers(9, 14))
            ph1, ph2, ph3 = [float(vrng.uniform(0, 2 * np.pi)) for _ in range(3)]
            env = 0.72 + 0.28 * np.cos(2.0 * theta + ph2)
            r_mod = (
                1.0
                + 0.052 * env * np.cos(n_lobes * theta + ph1)
                + 0.022 * np.sin((n_lobes + 3) * theta + ph2)
                + 0.036 * np.cos(2 * theta + ph3)
                + 0.028 * np.cos(3 * theta + ph1)
            )
        else:
            # Genuine biological poikilocytosis / gentle crowding asymmetry (smooth organic, never polygonal)
            a2 = float(vrng.uniform(0.022, 0.054)) * (1.0 if vrng.random() < 0.5 else -1.0)
            a3 = float(vrng.uniform(0.014, 0.036)) * (1.0 if vrng.random() < 0.5 else -1.0)
            a4 = float(vrng.uniform(0.005, 0.018)) * (1.0 if vrng.random() < 0.5 else -1.0)
            a5 = float(vrng.uniform(0.002, 0.010)) * (1.0 if vrng.random() < 0.5 else -1.0)
            p2, p3, p4, p5 = [float(vrng.uniform(0, 2 * np.pi)) for _ in range(4)]
            r_mod = (
                1.0
                + a2 * np.cos(2 * theta + p2)
                + a3 * np.cos(3 * theta + p3)
                + a4 * np.cos(4 * theta + p4)
                + a5 * np.cos(5 * theta + p5)
            )
            # Occasional subtle one-sided flattening (like neighboring cell contact in a smear)
            if vrng.random() < 0.42:
                flat_a = float(vrng.uniform(0, 2 * np.pi))
                flat_w = float(vrng.uniform(0.025, 0.060))
                r_mod -= flat_w * np.maximum(0.0, np.cos(theta - flat_a)) ** 4

        t = rho / np.maximum(0.65, r_mod)

        edge_px = max(1.25 / max(r_quant, 2.0), 0.042)
        cov = np.clip((1.0 + 0.5 * edge_px - t) / edge_px, 0.0, 1.0)
        cov = (cov * cov * (3.0 - 2.0 * cov)).astype(np.float32)

        # Flat-ish translucent Giemsa biconcave disc profile (matched to real 100x micrographs,
        # NOT a 3D shaded rubber sphere!) with off-center gentle central pallor.
        t_c = np.clip(t, 0.0, 0.9999)
        pdx = float(vrng.uniform(-0.12, 0.12))
        pdy = float(vrng.uniform(-0.12, 0.12))
        t_pal = np.clip(np.hypot(ux - pdx, uy - pdy) / np.maximum(0.65, r_mod), 0.0, 1.0)

        c0 = float(vrng.uniform(0.20, 0.46))
        pallor_rise = 1.0 / (1.0 + np.exp(-6.8 * (t_pal - 0.37)))
        rim_roll = np.power(np.maximum(0.0, 1.0 - np.power(t_c, 4.2)), 0.28)
        h_prof = (c0 + (1.06 - c0) * pallor_rise) * rim_roll

        # Subtle internal hemoglobin micro-mottling for authentic oil-immersion texture
        sz = 2 * pad_r + 1
        if sz >= 11:
            g = max(4, sz // 5)
            mottle = cv2.resize(
                vrng.standard_normal((g, g)).astype(np.float32),
                (sz, sz),
                interpolation=cv2.INTER_CUBIC,
            )
            h_prof = np.maximum(0.0, h_prof * (1.0 + 0.055 * mottle))

        # Delicate soft optical edge transition (zero harsh dark ring)
        rim = 0.045 * np.exp(-((t_c - 0.89) / 0.08) ** 2)
        h_map = ((h_prof + rim) * cov).astype(np.float32)

        self._stamp_cache[key] = (h_map, cov)
        return h_map, cov

    def _get_rbc_transformed_stamps(
        self, i: int, r_px: float, scale: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (h_map, cov_mask) with the exact per-cell organic rotation/flip."""
        morph = int(self._rbc_morph[i])
        variant = int(self._rbc_variant[i])
        h_map, cov = self._get_rbc_od_stamp(morph, variant, r_px)
        if scale >= 1.5:
            hh, ww = h_map.shape
            deg = float(np.degrees(self._rbc_angle[i]))
            rot_m = cv2.getRotationMatrix2D((ww * 0.5, hh * 0.5), deg, 1.0)
            h_rot = cv2.warpAffine(h_map, rot_m, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=0.0)
            c_rot = cv2.warpAffine(cov, rot_m, (ww, hh), flags=cv2.INTER_LINEAR, borderValue=0.0)
            return h_rot, c_rot
        fl = int(self._rbc_flip[i])
        return self._transform_stamp(h_map, fl), self._transform_stamp(cov, fl)

    def _get_platelet_stamp(self, variant: int, radius_px: float) -> tuple[np.ndarray, np.ndarray]:
        """Return cached (patch_rgb, patch_alpha) for a delicate blurred granular lavender platelet."""
        r_quant = max(1.5, round(radius_px * 2.0) / 2.0)
        key = (variant, r_quant)
        cached = self._plt_stamp_cache.get(key)
        if cached is not None:
            return cached

        prng = np.random.default_rng(31337 * (variant + 1) + 911)
        pad = int(np.ceil(r_quant * 1.50)) + 2
        sz = 2 * pad + 1
        yy, xx = np.mgrid[-pad : pad + 1, -pad : pad + 1].astype(np.float32)
        th = np.arctan2(yy, xx)
        rho = np.hypot(xx, yy)

        p1, p2, p3 = [float(prng.uniform(0, 6.28)) for _ in range(3)]
        r_b = r_quant * (
            1.0
            + 0.16 * np.cos(2 * th + p1)
            + 0.14 * np.cos(3 * th + p2)
            + 0.10 * np.cos(5 * th + p3)
        )
        t_n = rho / np.maximum(r_b, 0.8)
        hyal_a = np.clip((1.16 - t_n) * 1.25, 0.0, 1.0)
        hyal_a = (hyal_a * hyal_a * (3.0 - 2.0 * hyal_a)) * 0.46
        patch_rgb = np.empty((sz, sz, 3), dtype=np.float32)
        patch_rgb[:] = np.array([196.0, 182.0, 202.0], dtype=np.float32)

        # Accumulate soft azurophilic dusty mauve-purple granules
        n_gran = int(prng.integers(7, 14)) if r_quant >= 4.0 else 4
        gran_mask = np.zeros((sz, sz), dtype=np.float32)
        for _ in range(n_gran):
            ga = float(prng.uniform(0, 2 * np.pi))
            gd = float(prng.uniform(0.0, 0.65)) * r_quant
            gx, gy = gd * np.cos(ga), gd * np.sin(ga)
            gr = max(0.75, r_quant * float(prng.uniform(0.15, 0.25)))
            gm = np.exp(-0.5 * ((xx - gx) ** 2 + (yy - gy) ** 2) / max(0.35, gr * gr)) * 0.56
            gran_mask = np.maximum(gran_mask, gm)

        g_col = np.array([140.0, 108.0, 156.0], dtype=np.float32)
        out_a = gran_mask + hyal_a * (1.0 - gran_mask)
        safe_a = np.maximum(out_a, 1e-6)
        patch_rgb = (
            g_col[None, None, :] * gran_mask[..., None]
            + patch_rgb * (hyal_a * (1.0 - gran_mask))[..., None]
        ) / safe_a[..., None]

        self._plt_stamp_cache[key] = (patch_rgb, out_a)
        return patch_rgb, out_a

    @staticmethod
    def _transform_stamp(stamp: np.ndarray, flip_code: int) -> np.ndarray:
        k = flip_code & 3
        out = np.rot90(stamp, k) if k else stamp
        if flip_code & 4:
            out = out[:, ::-1]
        return out

    # ──────────────────────────────────────────────────────────
    # Viewport Coordinate & Spatial Query Helpers
    # ──────────────────────────────────────────────────────────

    def _compute_fov_rect(self) -> tuple[float, float, float]:
        """Return (x0_world, y0_world, fov_world) matching SimBase._crop_fov."""
        obj = self.current_objectiv
        fov_world = float(self._FOV_MAP.get(obj, min(512, self.width)))
        cx_world = (
            float(self.camera_offset[0] + self._drift_accumulator[0])
            + self.viewport_width / 2.0
        )
        cy_world = (
            float(self.camera_offset[1] + self._drift_accumulator[1])
            + self.viewport_height / 2.0
        )
        half = fov_world / 2.0
        x0 = max(0.0, min(cx_world - half, float(self.width) - fov_world))
        y0 = max(0.0, min(cy_world - half, float(self.height) - fov_world))
        return x0, y0, fov_world

    def _query_rbcs_in_rect(
        self, x0: float, y0: float, x1: float, y1: float, pad: float = 8.0
    ) -> np.ndarray:
        lo = int(np.searchsorted(self._rbc_x_sorted, x0 - pad, side="left"))
        hi = int(np.searchsorted(self._rbc_x_sorted, x1 + pad, side="right"))
        cand = self._rbc_x_order[lo:hi]
        if cand.size == 0:
            return cand
        ys = self._rbc_y[cand]
        return cand[(ys >= y0 - pad) & (ys <= y1 + pad)]

    def _query_platelets_in_rect(
        self, x0: float, y0: float, x1: float, y1: float, pad: float = 4.0
    ) -> np.ndarray:
        lo = int(np.searchsorted(self._plt_x_sorted, x0 - pad, side="left"))
        hi = int(np.searchsorted(self._plt_x_sorted, x1 + pad, side="right"))
        cand = self._plt_x_order[lo:hi]
        if cand.size == 0:
            return cand
        ys = self._plt_y[cand]
        return cand[(ys >= y0 - pad) & (ys <= y1 + pad)]

    # ──────────────────────────────────────────────────────────
    # Photorealistic Giemsa Brightfield Renderer (Any Region & Scale)
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _alpha_composite_patch(
        img: np.ndarray,
        patch_rgb: np.ndarray,
        patch_alpha: np.ndarray,
        cx: int,
        cy: int,
    ) -> None:
        """Alpha-blend a small RGB patch centered at (cx, cy) onto float32 img in-place."""
        ih, iw = img.shape[:2]
        ph, pw = patch_alpha.shape[:2]
        hr, wr = ph // 2, pw // 2
        y0, x0 = cy - hr, cx - wr
        y1, x1 = y0 + ph, x0 + pw
        sy0, sx0 = 0, 0
        if y0 < 0:
            sy0 = -y0
            y0 = 0
        if x0 < 0:
            sx0 = -x0
            x0 = 0
        if y1 > ih:
            y1 = ih
        if x1 > iw:
            x1 = iw
        if y1 <= y0 or x1 <= x0:
            return
        a = patch_alpha[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0), None]
        rgb = patch_rgb[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
        dst = img[y0:y1, x0:x1]
        img[y0:y1, x0:x1] = dst * (1.0 - a) + rgb * a

    def _render_bf_region(
        self, x0: float, y0: float, fov_w: float, fov_h: float, out_w: int, out_h: int
    ) -> np.ndarray:
        """Render Giemsa brightfield RGB uint8 image for world rect [x0, x0+fov_w] x [y0, y0+fov_h]."""
        px_per_w = out_w / fov_w
        px_per_h = out_h / fov_h
        scale = 0.5 * (px_per_w + px_per_h)

        # 1. Warm-white brightfield background with subtle plasma wash
        bg = np.empty((out_h, out_w, 3), dtype=np.float32)
        bg[:] = self._bg_color
        if self._bg_wash_world is not None:
            ix0 = max(0, int(np.floor(x0)))
            iy0 = max(0, int(np.floor(y0)))
            ix1 = min(self.width, int(np.ceil(x0 + fov_w)))
            iy1 = min(self.height, int(np.ceil(y0 + fov_h)))
            if ix1 > ix0 and iy1 > iy0:
                crop_w = self._bg_wash_world[iy0:iy1, ix0:ix1]
                bg += cv2.resize(crop_w, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        # 2. Fast 1-channel Beer-Lambert hemoglobin optical-thickness accumulation
        od_h = np.zeros((out_h, out_w), dtype=np.float32)
        tint_r = np.zeros((out_h, out_w), dtype=np.float32)
        rbc_indices = self._query_rbcs_in_rect(x0, y0, x0 + fov_w, y0 + fov_h, pad=8.0)

        infected_visible: list[int] = []
        destroyed_visible: list[int] = []

        for idx in rbc_indices:
            i = int(idx)
            if self._destroyed[i]:
                destroyed_visible.append(i)
                continue

            vx = int(round((self._rbc_x[i] - x0) * px_per_w))
            vy = int(round((self._rbc_y[i] - y0) * px_per_h))
            r_px = float(self._rbc_radius[i]) * scale

            # Mature P. falciparum gametocytes stretch and largely replace the host RBC
            # into Laveran's bib; skip stamping a separate circular host RBC underneath!
            is_gam_host = bool(
                self._infected[i]
                and any(p["stage"] == "gametocyte" for p in self._parasites[i])
            )
            if is_gam_host:
                infected_visible.append(i)
                continue

            h_map, _ = self._get_rbc_transformed_stamps(i, r_px, scale)

            sh, sw = h_map.shape
            hr, wr = sh // 2, sw // 2
            yy0, xx0 = vy - hr, vx - wr
            yy1, xx1 = yy0 + sh, xx0 + sw
            sy0, sx0 = 0, 0
            if yy0 < 0:
                sy0 = -yy0
                yy0 = 0
            if xx0 < 0:
                sx0 = -xx0
                xx0 = 0
            if yy1 > out_h:
                yy1 = out_h
            if xx1 > out_w:
                xx1 = out_w
            if yy1 <= yy0 or xx1 <= xx0:
                continue

            sub_h = h_map[sy0 : sy0 + (yy1 - yy0), sx0 : sx0 + (xx1 - xx0)]
            br = float(self._rbc_brightness[i])
            if self._infected[i]:
                infected_visible.append(i)
                has_mature = any(
                    p["stage"] in ("trophozoite", "schizont")
                    for p in self._parasites[i]
                )
                if has_mature:
                    br *= 0.85

            od_h[yy0:yy1, xx0:xx1] += sub_h * br
            # Subtle per-cell warm/cool hue variation (polychromasia)
            t_shift = float(self._rbc_tint[i, 2] - self._rbc_tint[i, 0])
            if abs(t_shift) > 0.002:
                tint_r[yy0:yy1, xx0:xx1] += sub_h * t_shift

        # Smooth Beer-Lambert transmission with gentle overlap compression
        od_eff = od_h / (1.0 + 0.22 * od_h)
        od_rgb = od_eff[..., None] * self._hb_od[None, None, :]
        od_rgb[..., 0] -= tint_r * 0.5
        od_rgb[..., 2] += tint_r * 0.5
        img = bg * np.exp(-np.maximum(od_rgb, 0.0))

        # 3. Destroyed ghost RBCs (faint lysed membrane + scattered hemozoin debris)
        for i in destroyed_visible:
            vx = int(round((self._rbc_x[i] - x0) * px_per_w))
            vy = int(round((self._rbc_y[i] - y0) * px_per_h))
            r_px = max(2, int(round(self._rbc_radius[i] * scale)))
            lt = max(1, int(round(scale * 0.22)))
            cv2.circle(img, (vx, vy), r_px, self._ghost_outline, lt, cv2.LINE_AA)
            grng = np.random.default_rng(self._seed + i * 313 + 7)
            for _ in range(int(grng.integers(4, 8))):
                a = float(grng.uniform(0, 2 * np.pi))
                d = float(grng.uniform(0.0, 0.75 * r_px))
                hx = int(round(vx + d * np.cos(a)))
                hy = int(round(vy + d * np.sin(a)))
                cv2.circle(
                    img, (hx, hy), max(1, int(round(scale * 0.2))),
                    self._hemozoin_dark, -1, cv2.LINE_AA
                )

        # 4. Parasites inside infected RBCs (cached per-parasite translucent dye patches!)
        for i in infected_visible:
            vx = (self._rbc_x[i] - x0) * px_per_w
            vy = (self._rbc_y[i] - y0) * px_per_h
            r_px = float(self._rbc_radius[i]) * scale

            has_mature = any(
                p["stage"] in ("trophozoite", "schizont") for p in self._parasites[i]
            )
            if has_mature and scale >= 2.0:
                crng = np.random.default_rng(self._seed + i * 521 + 19)
                n_clefts = int(crng.integers(2, 5))
                for _ in range(n_clefts):
                    a = float(crng.uniform(0, 2 * np.pi))
                    d = float(crng.uniform(0.62, 0.88)) * r_px
                    cx_c = int(round(vx + d * np.cos(a)))
                    cy_c = int(round(vy + d * np.sin(a)))
                    clen = max(1, int(round(scale * crng.uniform(0.22, 0.42))))
                    ca = float(crng.uniform(0, np.pi))
                    x1_c = int(round(cx_c - clen * np.cos(ca)))
                    y1_c = int(round(cy_c - clen * np.sin(ca)))
                    x2_c = int(round(cx_c + clen * np.cos(ca)))
                    y2_c = int(round(cy_c + clen * np.sin(ca)))
                    oy0 = max(0, min(y1_c, y2_c) - 2)
                    ox0 = max(0, min(x1_c, x2_c) - 2)
                    oy1 = min(out_h, max(y1_c, y2_c) + 3)
                    ox1 = min(out_w, max(x1_c, x2_c) + 3)
                    if oy1 > oy0 and ox1 > ox0:
                        overlay = img[oy0:oy1, ox0:ox1]
                        tmp = overlay.copy()
                        cv2.line(
                            tmp,
                            (x1_c - ox0, y1_c - oy0),
                            (x2_c - ox0, y2_c - oy0),
                            (164, 122, 158),
                            1,
                            cv2.LINE_AA,
                        )
                        overlay[:] = 0.68 * overlay + 0.32 * tmp

            for p in self._parasites[i]:
                self._draw_parasite_bf(img, vx, vy, r_px, scale, p)

        # 5. Platelets (cached fuzzy granular lavender tufts)
        plt_indices = self._query_platelets_in_rect(x0, y0, x0 + fov_w, y0 + fov_h, pad=4.0)
        for idx in plt_indices:
            i = int(idx)
            px = (self._plt_x[i] - x0) * px_per_w
            py = (self._plt_y[i] - y0) * px_per_h
            pr = float(self._plt_radius[i]) * scale
            if pr < 1.3:
                ix, iy = int(round(px)), int(round(py))
                if 0 <= ix < out_w and 0 <= iy < out_h:
                    img[iy, ix] = 0.45 * img[iy, ix] + 0.55 * np.array(
                        [156.0, 108.0, 168.0], dtype=np.float32
                    )
            else:
                p_rgb, p_a = self._get_platelet_stamp(int(self._plt_variant[i]), pr)
                fl = int(self._plt_flip[i])
                p_rgb = self._transform_stamp(p_rgb, fl)
                p_a = self._transform_stamp(p_a, fl)
                self._alpha_composite_patch(img, p_rgb, p_a, int(round(px)), int(round(py)))

        # 6. WBCs (segmented neutrophils & lymphocytes)
        for i in range(self.n_wbc):
            wx, wy = self._wbc_x[i], self._wbc_y[i]
            wr = self._wbc_radius[i]
            if (
                wx + wr + 2.0 < x0
                or wx - wr - 2.0 > x0 + fov_w
                or wy + wr + 2.0 < y0
                or wy - wr - 2.0 > y0 + fov_h
            ):
                continue
            vx = (wx - x0) * px_per_w
            vy = (wy - y0) * px_per_h
            vr = wr * scale
            self._draw_wbc_bf(img, vx, vy, vr, self._wbc_types[i], int(self._wbc_seeds[i]))

        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ──────────────────────────────────────────────────────────
    # Parasite & WBC Drawing Helpers (Cached Subpixel RGB Patches)
    # ──────────────────────────────────────────────────────────

    def _get_parasite_chromatin_world_points(
        self, rbc_x: float, rbc_y: float, rbc_r: float, p: dict
    ) -> list[tuple[float, float, float]]:
        """Deterministic list of (wx, wy, rad_world) for chromatin dots of parasite p.
        Shared identically between BF rendering and the chromatin-aid channel."""
        stage = p["stage"]
        px = rbc_x + p["offset_x"]
        py = rbc_y + p["offset_y"]
        angle = float(p["angle"])
        prng = np.random.default_rng(int(p.get("p_seed", 1)))

        pts: list[tuple[float, float, float]] = []
        if stage == "ring":
            if p.get("applique", False):
                edge_a = angle
                r_dot = rbc_r * 0.94
                dot_w = rbc_r * 0.095
                if p["n_dots"] >= 2:
                    for sgn in (-1.0, 1.0):
                        a_d = edge_a + sgn * 0.16
                        pts.append((rbc_x + r_dot * np.cos(a_d), rbc_y + r_dot * np.sin(a_d), dot_w * 0.88))
                else:
                    pts.append((rbc_x + r_dot * np.cos(edge_a), rbc_y + r_dot * np.sin(edge_a), dot_w))
            else:
                ring_r = rbc_r * float(p.get("ring_scale", 0.26))
                dot_w = max(0.24, ring_r * 0.30)
                if p["n_dots"] >= 2:
                    if p.get("double_close", True):
                        d_angles = [angle - 0.38, angle + 0.38]
                    else:
                        d_angles = [angle, angle + np.pi * 0.88]
                else:
                    d_angles = [angle]
                for da in d_angles:
                    pts.append((px + ring_r * np.cos(da), py + ring_r * np.sin(da), dot_w))
        elif stage == "trophozoite":
            base_r = rbc_r * 0.66
            ch_a = angle + np.pi * 0.72
            ch_x = px + base_r * 0.26 * np.cos(ch_a)
            ch_y = py + base_r * 0.26 * np.sin(ch_a)
            pts.append((ch_x, ch_y, base_r * 0.30))
        elif stage == "schizont":
            sch_r = rbc_r * 0.82
            n_mero = max(8, min(16, int(p["n_dots"])))
            n_outer = min(n_mero, max(8, int(round(n_mero * 0.72))))
            n_inner = n_mero - n_outer
            mero_r = sch_r * 0.14
            for k in range(n_outer):
                ma = angle + 2.0 * np.pi * k / n_outer + float(prng.uniform(-0.15, 0.15))
                mr = sch_r * float(prng.uniform(0.58, 0.72))
                pts.append((px + mr * np.cos(ma), py + mr * np.sin(ma), mero_r * float(prng.uniform(0.88, 1.12))))
            for k in range(n_inner):
                ma = angle + 0.4 + 2.0 * np.pi * k / max(1, n_inner) + float(prng.uniform(-0.22, 0.22))
                mr = sch_r * float(prng.uniform(0.26, 0.39))
                pts.append((px + mr * np.cos(ma), py + mr * np.sin(ma), mero_r * float(prng.uniform(0.85, 1.10))))
        elif stage == "gametocyte":
            pts.append((px, py, rbc_r * 0.24))
        return pts

    def _build_parasite_patch(
        self, rbc_r: float, scale: float, p: dict
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
        """Build (patch_rgb, patch_a, chrom_fluo, mem_outline, anchor_is_rbc_center).

        Both brightfield Giemsa (mode 0) and fluorescence aids (mode 1 chromatin-aid,
        mode 2 gametocyte membrane) share the exact same organic subpixel geometry!
        """
        stage = p["stage"]
        params = self.PARASITE_STAGES[stage]
        color_cyto = np.array(params["color_cyto"], dtype=np.float32)
        color_chrom = np.array(params["color_chromatin"], dtype=np.float32)
        color_chrom_core = np.clip(color_chrom * 0.72, 0, 255)

        prng = np.random.default_rng(int(p.get("p_seed", 1)) + 997)
        angle = float(p["angle"])

        if stage == "ring":
            if p.get("applique", False):
                # ── Appliqué / Accolé peripheral rim form (organic thin crescent on RBC margin) ──
                pad = int(np.ceil(rbc_r * 1.16)) + 3
                sz = 2 * pad + 1
                yy, xx = np.mgrid[-pad : pad + 1, -pad : pad + 1].astype(np.float32)
                patch_rgb = np.empty((sz, sz, 3), dtype=np.float32)
                patch_rgb[:] = color_cyto

                edge_a = angle
                half_arc = float(prng.uniform(0.46, 0.70))
                ts = np.linspace(-1.0, 1.0, 24)
                angs = edge_a + ts * half_arc
                wob_p = float(prng.uniform(0, 6.28))
                r_out = rbc_r * (0.97 + 0.03 * (1.0 - ts * ts) + 0.015 * np.sin(4.0 * ts + wob_p))
                r_in = rbc_r * (0.94 - 0.14 * np.cos(ts * np.pi * 0.5) ** 1.35)
                ox = pad + r_out * np.cos(angs)
                oy = pad + r_out * np.sin(angs)
                ix = pad + r_in[::-1] * np.cos(angs[::-1])
                iy = pad + r_in[::-1] * np.sin(angs[::-1])
                poly = np.column_stack([np.concatenate([ox, ix]), np.concatenate([oy, iy])])
                pts_i = np.round(poly * 16).astype(np.int32).reshape((-1, 1, 2))

                mask = np.zeros((sz, sz), dtype=np.uint8)
                cv2.fillPoly(mask, [pts_i], 255, cv2.LINE_AA, shift=4)
                patch_a = (mask.astype(np.float32) / 255.0) * 0.68

                dot_r_px = max(1.15, rbc_r * 0.095)
                dot_angles = (
                    [edge_a - 0.16, edge_a + 0.16] if p["n_dots"] >= 2 else [edge_a]
                )
                if p["n_dots"] >= 2:
                    dot_r_px *= 0.88

                d_max = np.zeros((sz, sz), dtype=np.float32)
                for da in dot_angles:
                    dx = rbc_r * 0.92 * np.cos(da)
                    dy = rbc_r * 0.92 * np.sin(da)
                    ca_d, sa_d = np.cos(da), np.sin(da)
                    lx_d = (xx - dx) * ca_d + (yy - dy) * sa_d
                    ly_d = -(xx - dx) * sa_d + (yy - dy) * ca_d
                    d_el = np.hypot(lx_d / max(0.7, dot_r_px * 0.82), ly_d / max(0.9, dot_r_px * 1.24))
                    d_a = np.clip((1.12 - d_el) * 2.4, 0.0, 1.0)
                    d_a = d_a * d_a * (3.0 - 2.0 * d_a) * 0.92
                    d_max = np.maximum(d_max, d_a)

                out_a = d_max + patch_a * (1.0 - d_max)
                safe_a = np.maximum(out_a, 1e-6)
                patch_rgb = (
                    color_chrom[None, None, :] * d_max[..., None]
                    + patch_rgb * (patch_a * (1.0 - d_max))[..., None]
                ) / safe_a[..., None]

                # Organic chromatin-aid fluorescence: elongated marginal chromatin + faint rim RNA
                chrom_fluo = np.clip(d_max * 245.0 + patch_a * 72.0, 0.0, 250.0)
                return patch_rgb, out_a, chrom_fluo, None, 1

            # ── Classic intra-erythrocytic organic signet / headphone ring ──
            ring_r = max(1.8, rbc_r * float(p.get("ring_scale", 0.26)))
            pad = int(np.ceil(ring_r * 1.75)) + 3
            sz = 2 * pad + 1
            yy, xx = np.mgrid[-pad : pad + 1, -pad : pad + 1].astype(np.float32)

            ov = float(prng.uniform(0.84, 1.18))
            ca, sa = np.cos(angle), np.sin(angle)
            lx = xx * ca + yy * sa
            ly = -xx * sa + yy * ca
            rho = np.hypot(lx / ov, ly * ov)
            th = np.arctan2(ly, lx)

            # Organic irregular amoeboid ring contour (NEVER a perfect geometric circle!)
            wp1, wp2, wp3 = [float(prng.uniform(0, 6.28)) for _ in range(3)]
            ring_r_eff = ring_r * (
                1.0
                + float(prng.uniform(0.06, 0.14)) * np.cos(2.0 * th + wp1)
                + float(prng.uniform(0.05, 0.11)) * np.cos(3.0 * th + wp2)
                + float(prng.uniform(0.02, 0.06)) * np.cos(4.0 * th + wp3)
            )

            # Very subtle pale translucent clearing inside ring food vacuole
            vac_a = np.clip((ring_r_eff * 0.85 - rho) / max(1.0, ring_r * 0.30), 0.0, 1.0) * 0.24
            patch_rgb = np.empty((sz, sz, 3), dtype=np.float32)
            patch_rgb[:] = np.array([228.0, 222.0, 220.0], dtype=np.float32)
            patch_a = vac_a

            # Delicate hair-thin variable-width dusty periwinkle ring cytoplasm (thicker opposite chromatin)
            base_thick = max(0.65, ring_r * 0.115)
            signet_thick = base_thick * (
                0.62
                + 0.65 * (0.5 * (1.0 - np.cos(th)))
                + 0.22 * np.sin(3.0 * th + wp2)
            )
            dist_ring = np.abs(rho - ring_r_eff)
            ring_alpha = np.exp(
                -0.5 * (dist_ring / np.maximum(0.48, signet_thick * 0.56)) ** 2
            )
            ring_alpha *= 0.66 + 0.18 * np.sin(2.0 * th + wp1)
            ring_alpha = np.clip(ring_alpha, 0.0, 0.78)

            out_a = ring_alpha + patch_a * (1.0 - ring_alpha)
            safe_a = np.maximum(out_a, 1e-6)
            patch_rgb = (
                color_cyto[None, None, :] * ring_alpha[..., None]
                + patch_rgb * (patch_a * (1.0 - ring_alpha))[..., None]
            ) / safe_a[..., None]
            patch_a = out_a

            # Subtle slightly-oval dark ruby-plum chromatin dot(s) sitting on the organic ring
            dot_r = max(1.05, ring_r * 0.29)
            if p["n_dots"] >= 2:
                d_angles = (
                    [angle - 0.38, angle + 0.38]
                    if p.get("double_close", True)
                    else [angle, angle + np.pi * 0.88]
                )
                dot_r *= 0.90
            else:
                d_angles = [angle]

            d_max = np.zeros((sz, sz), dtype=np.float32)
            core_max = np.zeros((sz, sz), dtype=np.float32)
            for da in d_angles:
                d_rel = da - angle
                # Place dot directly on the deformed organic ring contour
                r_at_d = ring_r * (
                    1.0
                    + 0.08 * np.cos(2.0 * d_rel + wp1)
                    + 0.06 * np.cos(3.0 * d_rel + wp2)
                )
                ddx_l = r_at_d * np.cos(d_rel) * ov
                ddy_l = r_at_d * np.sin(d_rel) / ov
                ddx = ddx_l * ca - ddy_l * sa
                ddy = ddx_l * sa + ddy_l * ca
                # Slightly oval/irregular chromatin dot oriented tangent to the ring
                ta = da + np.pi * 0.5 + float(prng.uniform(-0.25, 0.25))
                ct, st = np.cos(ta), np.sin(ta)
                ex = (xx - ddx) * ct + (yy - ddy) * st
                ey = -(xx - ddx) * st + (yy - ddy) * ct
                el_a = dot_r * float(prng.uniform(1.04, 1.24))
                el_b = dot_r * float(prng.uniform(0.80, 0.96))
                d_dist = np.hypot(ex / max(0.6, el_a), ey / max(0.6, el_b))
                d_a = np.clip((1.14 - d_dist) * 2.4, 0.0, 1.0)
                d_a = d_a * d_a * (3.0 - 2.0 * d_a) * 0.92
                d_max = np.maximum(d_max, d_a)
                core_max = np.maximum(core_max, np.clip(1.0 - d_dist, 0.0, 1.0))

            d_rgb = (
                color_chrom[None, None, :] * (1.0 - 0.42 * core_max[..., None])
                + color_chrom_core[None, None, :] * (0.42 * core_max[..., None])
            )
            out_a = d_max + patch_a * (1.0 - d_max)
            safe_a = np.maximum(out_a, 1e-6)
            patch_rgb = (
                d_rgb * d_max[..., None]
                + patch_rgb * (patch_a * (1.0 - d_max))[..., None]
            ) / safe_a[..., None]

            # Organic chromatin-aid: crisp oval chromatin dot(s) + delicate faint wobbly ring RNA glow
            chrom_fluo = np.clip(d_max * 240.0 + ring_alpha * 78.0, 0.0, 250.0)
            return patch_rgb, out_a, chrom_fluo, None, 0

        elif stage == "trophozoite":
            # ── Mature Amoeboid Trophozoite (wispy irregular pale-blue + irregular chromatin + hemozoin) ──
            base_r = max(3.0, rbc_r * 0.65)
            pad = int(np.ceil(base_r * 1.44)) + 3
            sz = 2 * pad + 1
            yy, xx = np.mgrid[-pad : pad + 1, -pad : pad + 1].astype(np.float32)

            ov = float(prng.uniform(0.84, 1.18))
            ca, sa = np.cos(angle), np.sin(angle)
            lx = (xx * ca + yy * sa) / ov
            ly = (-xx * sa + yy * ca) * ov
            rho_e = np.hypot(lx, ly)
            th_e = np.arctan2(ly, lx)

            p1, p2, p3, p4 = [float(prng.uniform(0, 6.28)) for _ in range(4)]
            r_bound = base_r * (
                1.0
                + 0.14 * np.cos(2 * th_e + p1)
                + 0.12 * np.cos(3 * th_e + p2)
                + 0.08 * np.cos(4 * th_e + p3)
                + 0.06 * np.cos(5 * th_e + p4)
            )
            t_norm = rho_e / np.maximum(r_bound, 1.0)
            edge_w = max(1.5 / max(base_r, 2.0), 0.08)
            cyto_a = np.clip((1.0 + 0.5 * edge_w - t_norm) / edge_w, 0.0, 1.0)
            cyto_a = cyto_a * cyto_a * (3.0 - 2.0 * cyto_a) * 0.78

            # Finely mottled translucent dusty lavender-periwinkle cytoplasm (matched to ref_malaria)
            fine_tex = prng.normal(0.0, 1.0, (max(4, sz // 3), max(4, sz // 3))).astype(np.float32)
            fine_tex = cv2.resize(fine_tex, (sz, sz), interpolation=cv2.INTER_CUBIC)
            mottle = np.clip(0.5 + 0.34 * fine_tex, 0.0, 1.0)
            rim_dark = np.clip((t_norm - 0.72) / 0.28, 0.0, 1.0)

            cyto_light = np.array([186.0, 186.0, 214.0], dtype=np.float32)[None, None, :]
            cyto_mid = color_cyto[None, None, :]
            cyto_dark = np.array([128.0, 132.0, 174.0], dtype=np.float32)[None, None, :]
            patch_rgb = cyto_light * (1.0 - mottle[..., None]) + cyto_mid * mottle[..., None]
            patch_rgb = patch_rgb * (1.0 - 0.38 * rim_dark[..., None]) + cyto_dark * (0.38 * rim_dark[..., None])

            # Subtle pale irregular digestive vacuole pocket
            vac_dir = angle - np.pi * 0.25
            vx_l = base_r * 0.24 * np.cos(vac_dir)
            vy_l = base_r * 0.24 * np.sin(vac_dir)
            vac_r = max(1.3, base_r * 0.25)
            v_f = np.exp(-0.5 * (((xx - vx_l) ** 2 + (yy - vy_l) ** 2) / (vac_r * vac_r)))
            patch_rgb = (
                patch_rgb * (1.0 - 0.34 * v_f[..., None])
                + np.array([220.0, 214.0, 222.0], dtype=np.float32) * (0.34 * v_f[..., None])
            )
            patch_a = cyto_a * (1.0 - 0.22 * v_f)

            # Irregular lobulated mottled chromatin mass (NEVER a round sphere!)
            ch_dir = angle + np.pi * 0.72
            chx = base_r * 0.28 * np.cos(ch_dir)
            chy = base_r * 0.28 * np.sin(ch_dir)
            ch_r = max(1.7, base_r * 0.33)
            ch_th = np.arctan2(yy - chy, xx - chx)
            ch_rho = np.hypot((xx - chx) * 1.24, (yy - chy) * 0.82)
            ch_bound = ch_r * (
                1.0
                + 0.22 * np.cos(2 * ch_th + p1)
                + 0.18 * np.cos(3 * ch_th + p2)
                + 0.10 * np.sin(5 * ch_th + p3)
            )
            ch_m = np.clip((ch_bound + 0.75 - ch_rho) / 1.5, 0.0, 1.0)
            ch_m = ch_m * ch_m * (3.0 - 2.0 * ch_m) * 0.88 * (cyto_a > 0.08)
            ch_clump = np.clip(0.5 + 0.40 * fine_tex, 0.0, 1.0)
            ch_rgb = (
                color_chrom[None, None, :] * (0.62 + 0.38 * ch_clump[..., None])
                + color_chrom_core[None, None, :] * (0.38 * (1.0 - ch_clump[..., None]))
            )
            out_a = ch_m + patch_a * (1.0 - ch_m)
            safe_a = np.maximum(out_a, 1e-6)
            patch_rgb = (ch_rgb * ch_m[..., None] + patch_rgb * (patch_a * (1.0 - ch_m))[..., None]) / safe_a[..., None]
            patch_a = out_a

            # Clustered golden-brown & dark-umber hemozoin pigment granules (like ref_malaria)
            hem_dark_m = np.zeros((sz, sz), dtype=np.float32)
            hem_gold_m = np.zeros((sz, sz), dtype=np.float32)
            n_hem = int(prng.integers(10, 18))
            for _ in range(n_hem):
                if prng.random() < 0.78:
                    hx = vx_l + float(prng.normal(0.0, vac_r * 0.78))
                    hy = vy_l + float(prng.normal(0.0, vac_r * 0.78))
                else:
                    ha = float(prng.uniform(0, 2 * np.pi))
                    hd = float(prng.uniform(0.14, 0.68)) * base_r
                    hx = hd * np.cos(ha)
                    hy = hd * np.sin(ha)
                hr = max(0.75, scale * float(prng.uniform(0.11, 0.22)))
                hm = np.exp(-0.5 * ((xx - hx) ** 2 + (yy - hy) ** 2) / max(0.32, (hr * 0.72) ** 2)) * 0.94
                if prng.random() < 0.42:
                    hem_gold_m = np.maximum(hem_gold_m, hm)
                else:
                    hem_dark_m = np.maximum(hem_dark_m, hm)

            for h_m, h_col in (
                (hem_gold_m, np.array(self._hemozoin_gold, dtype=np.float32)),
                (hem_dark_m, np.array(self._hemozoin_dark, dtype=np.float32)),
            ):
                out_a = h_m + patch_a * (1.0 - h_m)
                safe_a = np.maximum(out_a, 1e-6)
                patch_rgb = (h_col[None, None, :] * h_m[..., None] + patch_rgb * (patch_a * (1.0 - h_m))[..., None]) / safe_a[..., None]
                patch_a = out_a

            # Organic chromatin-aid: irregular mottled chromatin mass + wispy amoeboid RNA glow
            chrom_fluo = np.clip(
                ch_m * (175.0 + 75.0 * (1.0 - ch_clump)) + cyto_a * 52.0 * (0.65 + 0.35 * mottle),
                0.0,
                250.0,
            )
            return patch_rgb, patch_a, chrom_fluo, None, 0

        elif stage == "schizont":
            # ── Schizont: organic irregular cluster of merozoites around off-center hemozoin clump ──
            sch_r = max(3.5, rbc_r * 0.80)
            pad = int(np.ceil(sch_r * 1.28)) + 3
            sz = 2 * pad + 1
            yy, xx = np.mgrid[-pad : pad + 1, -pad : pad + 1].astype(np.float32)
            rho = np.hypot(xx, yy)
            th_s = np.arctan2(yy, xx)
            sp1, sp2 = float(prng.uniform(0, 6.28)), float(prng.uniform(0, 6.28))
            r_sch_eff = sch_r * (1.0 + 0.08 * np.cos(2 * th_s + sp1) + 0.06 * np.cos(3 * th_s + sp2))

            edge_w = max(1.5 / max(sch_r, 2.0), 0.07)
            t_n = rho / np.maximum(r_sch_eff, 1.0)
            patch_a = np.clip((1.0 + 0.5 * edge_w - t_n) / edge_w, 0.0, 1.0)
            patch_a = patch_a * patch_a * (3.0 - 2.0 * patch_a) * 0.72
            patch_rgb = np.empty((sz, sz, 3), dtype=np.float32)
            patch_rgb[:] = color_cyto

            chrom_rng = np.random.default_rng(int(p.get("p_seed", 1)))
            n_mero = max(8, min(16, int(p["n_dots"])))
            mero_base_r = max(1.05, sch_r * 0.145)

            # Off-center clumped hemozoin core position (breaks pizza-pie symmetry!)
            pig_ox = sch_r * float(prng.uniform(-0.18, 0.18))
            pig_oy = sch_r * float(prng.uniform(-0.18, 0.18))

            halo_m = np.zeros((sz, sz), dtype=np.float32)
            nuc_m = np.zeros((sz, sz), dtype=np.float32)
            core_m = np.zeros((sz, sz), dtype=np.float32)

            # Organic irregular packing of merozoites avoiding hemozoin clump
            mero_list: list[tuple[float, float, float, float, float]] = []
            for k in range(n_mero):
                best = None
                for _try in range(24):
                    ma = float(chrom_rng.uniform(0.0, 2.0 * np.pi))
                    mr = sch_r * float(np.sqrt(chrom_rng.uniform(0.10, 0.74)))
                    mx, my = mr * np.cos(ma), mr * np.sin(ma)
                    if np.hypot(mx - pig_ox, my - pig_oy) < sch_r * 0.25:
                        continue
                    r_m = mero_base_r * float(chrom_rng.uniform(0.80, 1.20))
                    if all(np.hypot(mx - ox, my - oy) > (r_m + or_) * 1.45 for ox, oy, or_, _, _ in mero_list):
                        best = (mx, my, r_m, float(chrom_rng.uniform(0, np.pi)), float(chrom_rng.uniform(0.75, 1.0)))
                        break
                if best is None:
                    ma = angle + 2.0 * np.pi * k / n_mero + float(chrom_rng.uniform(-0.25, 0.25))
                    mr = sch_r * float(chrom_rng.uniform(0.45, 0.72))
                    r_m = mero_base_r * float(chrom_rng.uniform(0.82, 1.15))
                    best = (mr * np.cos(ma), mr * np.sin(ma), r_m, ma, float(chrom_rng.uniform(0.75, 1.0)))
                mero_list.append(best)

            for mx, my, r_m, ma, br_m in mero_list:
                ca_m, sa_m = np.cos(ma), np.sin(ma)
                dx_m = (xx - mx) * ca_m + (yy - my) * sa_m
                dy_m = -(xx - mx) * sa_m + (yy - my) * ca_m
                th_m = np.arctan2(dy_m, dx_m)
                wob_m = 1.0 + 0.14 * np.cos(2 * th_m + ma) + 0.10 * np.cos(3 * th_m + sp1)
                d_halo = np.hypot(dx_m / (r_m * 1.62), dy_m / (r_m * 1.32)) / wob_m
                halo_m = np.maximum(halo_m, np.clip((1.05 - d_halo) * 1.9, 0.0, 1.0) * 0.56)
                d_nuc = np.hypot(dx_m / (r_m * 1.12), dy_m / (r_m * 0.80)) / wob_m
                nm = np.clip((1.10 - d_nuc) * 2.4, 0.0, 1.0) * (0.86 * br_m)
                nuc_m = np.maximum(nuc_m, nm)
                core_m = np.maximum(core_m, np.clip(1.0 - d_nuc, 0.0, 1.0) * br_m)

            halo_rgb = np.array([154.0, 158.0, 198.0], dtype=np.float32)
            out_a = halo_m + patch_a * (1.0 - halo_m)
            safe_a = np.maximum(out_a, 1e-6)
            patch_rgb = (halo_rgb[None, None, :] * halo_m[..., None] + patch_rgb * (patch_a * (1.0 - halo_m))[..., None]) / safe_a[..., None]
            patch_a = out_a

            nuc_rgb = (
                color_chrom[None, None, :] * (1.0 - 0.42 * core_m[..., None])
                + color_chrom_core[None, None, :] * (0.42 * core_m[..., None])
            )
            out_a = nuc_m + patch_a * (1.0 - nuc_m)
            safe_a = np.maximum(out_a, 1e-6)
            patch_rgb = (nuc_rgb * nuc_m[..., None] + patch_rgb * (patch_a * (1.0 - nuc_m))[..., None]) / safe_a[..., None]
            patch_a = out_a

            # Irregular off-center clumped golden-brown & dark-umber hemozoin pigment core
            hem_dark_m = np.zeros((sz, sz), dtype=np.float32)
            hem_gold_m = np.zeros((sz, sz), dtype=np.float32)
            for _ in range(int(prng.integers(9, 16))):
                bx = pig_ox + float(prng.normal(0.0, sch_r * 0.12))
                by = pig_oy + float(prng.normal(0.0, sch_r * 0.12))
                br = max(0.85, sch_r * float(prng.uniform(0.075, 0.145)))
                bm = np.exp(-0.5 * ((xx - bx) ** 2 + (yy - by) ** 2) / max(0.36, (br * 0.70) ** 2)) * 0.95
                if prng.random() < 0.36:
                    hem_gold_m = np.maximum(hem_gold_m, bm)
                else:
                    hem_dark_m = np.maximum(hem_dark_m, bm)

            for h_m, h_col in (
                (hem_gold_m, np.array(self._hemozoin_gold, dtype=np.float32)),
                (hem_dark_m, np.array(self._hemozoin_dark, dtype=np.float32)),
            ):
                out_a = h_m + patch_a * (1.0 - h_m)
                safe_a = np.maximum(out_a, 1e-6)
                patch_rgb = (h_col[None, None, :] * h_m[..., None] + patch_rgb * (patch_a * (1.0 - h_m))[..., None]) / safe_a[..., None]
                patch_a = out_a

            # Organic chromatin-aid: irregular packed merozoite nuclei + faint matrix glow (dim over hemozoin)
            hem_block = 1.0 - 0.75 * np.maximum(hem_dark_m, hem_gold_m)
            chrom_fluo = np.clip((nuc_m * 245.0 + halo_m * 48.0) * hem_block, 0.0, 250.0)
            return patch_rgb, patch_a, chrom_fluo, None, 0

        else:
            # ── P. falciparum Banana / Crescent Gametocyte + Laveran's bib (matched to ref_malaria) ──
            gam_half_len = max(4.0, rbc_r * 1.24)
            gam_half_w = max(1.9, rbc_r * 0.35)
            gam_sex = p.get("gam_sex", "macro")
            if gam_sex == "macro":
                body_col = np.array([154.0, 152.0, 186.0], dtype=np.float32)
                edge_col = np.array([124.0, 124.0, 164.0], dtype=np.float32)
                chrom_col = np.array([134.0, 74.0, 132.0], dtype=np.float32)
            else:
                body_col = np.array([174.0, 162.0, 192.0], dtype=np.float32)
                edge_col = np.array([144.0, 134.0, 168.0], dtype=np.float32)
                chrom_col = np.array([150.0, 90.0, 138.0], dtype=np.float32)
                gam_half_w *= 1.08

            pad = int(np.ceil(gam_half_len * 1.46)) + 5
            sz = 2 * pad + 1
            yy, xx = np.mgrid[-pad : pad + 1, -pad : pad + 1].astype(np.float32)

            ca, sa = np.cos(angle), np.sin(angle)
            lx = xx * ca + yy * sa
            ly = -xx * sa + yy * ca

            # Natural slightly asymmetric banana curvature
            R_arc = gam_half_len * float(prng.uniform(1.65, 2.05))
            arc_span = gam_half_len / R_arc
            ang_p = np.arctan2(lx, ly + R_arc)
            ang_c = np.clip(ang_p, -arc_span, arc_span)
            cx_arc = R_arc * np.sin(ang_c)
            cy_arc = R_arc * np.cos(ang_c) - R_arc

            u_arc = ang_c / max(arc_span, 1e-4)
            gp = float(prng.uniform(0, 6.28))
            local_w = gam_half_w * (
                1.0
                - 0.30 * (u_arc * u_arc)
                + 0.07 * np.sin(3.0 * u_arc + gp)
                + 0.05 * u_arc
            )
            dist_centerline = np.hypot(lx - cx_arc, ly - cy_arc)

            # Delicate translucent pinkish-taupe Laveran's bib (stretched host RBC remnant on concave side)
            chord_y = R_arc * np.cos(arc_span) - R_arc
            bib_mask = (
                (np.abs(lx) < gam_half_len * 0.90)
                & (ly < cy_arc)
                & (ly > chord_y - gam_half_w * 0.45 * (1.0 - (lx / gam_half_len) ** 2))
            )
            bib_a = np.zeros((sz, sz), dtype=np.float32)
            if bib_mask.any():
                bib_dist = np.abs(
                    ly - (chord_y - gam_half_w * 0.24 * (1.0 - np.clip((lx / gam_half_len) ** 2, 0, 1)))
                )
                bib_a[bib_mask] = 0.22 + 0.16 * np.exp(
                    -0.5 * (bib_dist[bib_mask] / max(1.2, gam_half_w * 0.24)) ** 2
                )
                bib_a = cv2.GaussianBlur(bib_a, (0, 0), max(0.65, scale * 0.16))

            patch_rgb = np.empty((sz, sz, 3), dtype=np.float32)
            patch_rgb[:] = np.array([208.0, 184.0, 184.0], dtype=np.float32)
            patch_a = bib_a

            # Translucent mottled dusty lavender-blue banana body
            edge_w = max(1.0, gam_half_w * 0.24)
            body_a = np.clip((local_w + 0.5 * edge_w - dist_centerline) / edge_w, 0.0, 1.0)
            body_a = body_a * body_a * (3.0 - 2.0 * body_a) * 0.78
            fine_t = prng.normal(0.0, 1.0, (max(4, sz // 3), max(4, sz // 3))).astype(np.float32)
            fine_t = cv2.resize(fine_t, (sz, sz), interpolation=cv2.INTER_CUBIC)
            rim_f = np.clip((dist_centerline / np.maximum(local_w, 1.0) - 0.62) / 0.38, 0.0, 1.0)
            b_rgb = (
                body_col[None, None, :] * (1.0 - 0.48 * rim_f[..., None])
                + edge_col[None, None, :] * (0.48 * rim_f[..., None])
            )
            b_rgb = np.clip(b_rgb + fine_t[..., None] * 10.0, 0.0, 255.0)

            out_a = body_a + patch_a * (1.0 - body_a)
            safe_a = np.maximum(out_a, 1e-6)
            patch_rgb = (b_rgb * body_a[..., None] + patch_rgb * (patch_a * (1.0 - body_a))[..., None]) / safe_a[..., None]
            patch_a = out_a

            # Organic curved mottled central chromatin (follows the banana curvature!)
            arc_dist = np.abs(ang_p) * R_arc
            if gam_sex == "macro":
                ch_d = np.hypot(arc_dist / (gam_half_len * 0.34), dist_centerline / (gam_half_w * 0.80))
                ch_a = np.clip((1.12 - ch_d + 0.16 * fine_t) * 1.8, 0.0, 1.0) * 0.82 * (body_a > 0.1)
            else:
                ch_d = np.hypot(arc_dist / (gam_half_len * 0.54), dist_centerline / (gam_half_w * 0.82))
                ch_a = np.clip(np.exp(-0.5 * ch_d * ch_d) * (0.68 + 0.24 * fine_t), 0.0, 0.86) * (body_a > 0.1)

            ch_mod = np.clip(0.82 + 0.24 * fine_t, 0.55, 1.15)[..., None]
            out_a = ch_a + patch_a * (1.0 - ch_a)
            safe_a = np.maximum(out_a, 1e-6)
            patch_rgb = (
                np.clip(chrom_col[None, None, :] * ch_mod, 0, 255) * ch_a[..., None]
                + patch_rgb * (patch_a * (1.0 - ch_a))[..., None]
            ) / safe_a[..., None]
            patch_a = out_a

            # Coarse dark-umber & golden-brown hemozoin pigment rods/granules clustered across center
            hem_dark_m = np.zeros((sz, sz), dtype=np.float32)
            hem_gold_m = np.zeros((sz, sz), dtype=np.float32)
            n_pig = 16 if gam_sex == "macro" else 12
            spread_x = gam_half_len * (0.30 if gam_sex == "macro" else 0.48)
            for _ in range(n_pig):
                pa_l = float(np.clip(prng.normal(0.0, spread_x / max(R_arc, 1.0)), -arc_span * 0.72, arc_span * 0.72))
                px_l = R_arc * np.sin(pa_l)
                py_l = R_arc * np.cos(pa_l) - R_arc + float(prng.uniform(-0.48, 0.48)) * gam_half_w
                pr_h = max(0.75, scale * float(prng.uniform(0.11, 0.22)))
                hm = np.exp(-0.5 * ((lx - px_l) ** 2 + (ly - py_l) ** 2) / max(0.30, (pr_h * 0.70) ** 2)) * 0.94
                if prng.random() < 0.35:
                    hem_gold_m = np.maximum(hem_gold_m, hm)
                else:
                    hem_dark_m = np.maximum(hem_dark_m, hm)

            for h_m, h_col in (
                (hem_gold_m, np.array(self._hemozoin_gold, dtype=np.float32)),
                (hem_dark_m, np.array(self._hemozoin_dark, dtype=np.float32)),
            ):
                out_a = h_m + patch_a * (1.0 - h_m)
                safe_a = np.maximum(out_a, 1e-6)
                patch_rgb = (h_col[None, None, :] * h_m[..., None] + patch_rgb * (patch_a * (1.0 - h_m))[..., None]) / safe_a[..., None]
                patch_a = out_a

            # Organic chromatin-aid: curved mottled central chromatin + delicate crescent RNA glow
            hem_block = 1.0 - 0.45 * np.maximum(hem_dark_m, hem_gold_m)
            chrom_fluo = np.clip(
                (ch_a * 235.0 * np.clip(0.85 + 0.25 * fine_t, 0.5, 1.15) + body_a * 54.0) * hem_block,
                0.0,
                250.0,
            )

            # Stretched host RBC + banana membrane outline for RBC-overlay (mode 2)!
            host_sil = np.clip(body_a * 1.25 + bib_a * 1.4, 0.0, 1.0).astype(np.float32)
            gx_m = cv2.Sobel(host_sil, cv2.CV_32F, 1, 0, ksize=3)
            gy_m = cv2.Sobel(host_sil, cv2.CV_32F, 0, 1, ksize=3)
            mem_edge = np.clip(np.hypot(gx_m, gy_m) * 1.25, 0.0, 1.0)
            mem_outline = np.clip(mem_edge * 215.0 + host_sil * 42.0, 0.0, 235.0).astype(np.float32)
            return patch_rgb, patch_a, chrom_fluo.astype(np.float32), mem_outline, 0

    def _get_parasite_patch_cached(
        self, rbc_r: float, scale: float, p: dict
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
        cache_key = (int(p.get("p_seed", 1)), p["stage"], round(rbc_r, 1), round(scale, 2))
        cached = self._parasite_patch_cache.get(cache_key)
        if cached is None:
            cached = self._build_parasite_patch(rbc_r, scale, p)
            if len(self._parasite_patch_cache) > 1024:
                self._parasite_patch_cache.clear()
            self._parasite_patch_cache[cache_key] = cached
        return cached

    def _draw_parasite_bf(
        self,
        img: np.ndarray,
        rbc_vx: float,
        rbc_vy: float,
        rbc_r: float,
        scale: float,
        p: dict,
    ) -> None:
        """Composite cached subpixel parasite patch onto float32 RGB image."""
        patch_rgb, patch_a, _, _, anchor_rbc = self._get_parasite_patch_cached(rbc_r, scale, p)
        if anchor_rbc:
            cx, cy = int(round(rbc_vx)), int(round(rbc_vy))
        else:
            cx = int(round(rbc_vx + p["offset_x"] * scale))
            cy = int(round(rbc_vy + p["offset_y"] * scale))
        self._alpha_composite_patch(img, patch_rgb, patch_a, cx, cy)

    def _draw_wbc_bf(
        self, img: np.ndarray, vx: float, vy: float, r_px: float, wtype: str, w_seed: int
    ) -> None:
        """Render a realistic Giemsa WBC (segmented neutrophil or lymphocyte)."""
        wrng = np.random.default_rng(w_seed)
        pad = int(np.ceil(r_px * 1.24)) + 4
        sz = 2 * pad + 1
        yy, xx = np.mgrid[-pad : pad + 1, -pad : pad + 1].astype(np.float32)
        th = np.arctan2(yy, xx)
        rho = np.hypot(xx, yy)

        p1, p2 = float(wrng.uniform(0, 6.28)), float(wrng.uniform(0, 6.28))
        r_b = r_px * (1.0 + 0.045 * np.cos(2 * th + p1) + 0.03 * np.sin(3 * th + p2))
        edge_w = 1.8 / max(r_px, 2.0)
        cyto_a = np.clip((1.0 + 0.5 * edge_w - rho / r_b) / edge_w, 0.0, 1.0)
        cyto_a = cyto_a * cyto_a * (3.0 - 2.0 * cyto_a) * 0.76

        patch_rgb = np.empty((sz, sz, 3), dtype=np.float32)
        if wtype == "neutrophil":
            patch_rgb[:] = np.array(self._wbc_cyto_neut, dtype=np.float32)
            # Fine neutrophilic pink-lilac cytoplasmic granules (like ref_giemsa_rings_100x)
            if r_px >= 10.0:
                gran = wrng.normal(0.0, 11.0, (sz, sz)).astype(np.float32)
                gran = cv2.GaussianBlur(gran, (0, 0), max(0.65, r_px * 0.025))
                patch_rgb[..., 0] = np.clip(patch_rgb[..., 0] + gran * 0.60, 0, 255)
                patch_rgb[..., 1] = np.clip(patch_rgb[..., 1] + gran * 1.15, 0, 255)
                patch_rgb[..., 2] = np.clip(patch_rgb[..., 2] + gran * 0.55, 0, 255)
            rim = np.clip((rho / r_b - 0.86) / 0.14, 0.0, 1.0)
            patch_rgb *= 1.0 - 0.055 * rim[..., None]
            patch_a = cyto_a

            # 3-4 organically irregular, closely curved deep-violet nuclear lobes
            n_lobes = int(wrng.integers(3, 5))
            lobe_centers = []
            base_a = float(wrng.uniform(0, 2 * np.pi))
            arc_span = float(wrng.uniform(3.4, 4.6))  # curved C/horseshoe arrangement
            nuc_mask = np.zeros((sz, sz), dtype=np.float32)
            for k in range(n_lobes):
                frac = k / max(1, n_lobes - 1) - 0.5
                la = base_a + frac * arc_span + float(wrng.uniform(-0.22, 0.22))
                lr = r_px * float(wrng.uniform(0.28, 0.42))
                lx_c = lr * np.cos(la)
                ly_c = lr * np.sin(la)
                lobe_centers.append((lx_c, ly_c))
                # Fat organic kidney/bean lobe composed of 2 tightly overlapping blobs
                for sub_i in range(2):
                    sa_off = la + (np.pi * 0.5 if sub_i == 0 else -np.pi * 0.4) + float(wrng.uniform(-0.3, 0.3))
                    sd_off = r_px * float(wrng.uniform(0.04, 0.13)) if sub_i else 0.0
                    sx_c = lx_c + sd_off * np.cos(sa_off)
                    sy_c = ly_c + sd_off * np.sin(sa_off)
                    l_rx = max(2.0, r_px * float(wrng.uniform(0.24, 0.34)))
                    l_ry = max(1.6, r_px * float(wrng.uniform(0.18, 0.27)))
                    ca_l, sa_l = np.cos(la + 0.5 + sub_i * 0.6), np.sin(la + 0.5 + sub_i * 0.6)
                    dx_l = (xx - sx_c) * ca_l + (yy - sy_c) * sa_l
                    dy_l = -(xx - sx_c) * sa_l + (yy - sy_c) * ca_l
                    d_l = np.hypot(dx_l / l_rx, dy_l / l_ry)
                    nuc_mask = np.maximum(nuc_mask, np.clip((1.08 - d_l) * 3.0, 0.0, 1.0))

            # Delicate curved chromatin filaments linking adjacent lobes
            if r_px >= 6.0:
                strand = np.zeros((sz, sz), dtype=np.uint8)
                thick = max(1, int(round(r_px * 0.032)))
                for k in range(n_lobes - 1):
                    x_a, y_a = lobe_centers[k]
                    x_b, y_b = lobe_centers[k + 1]
                    # Slight outward bow along the curve so bridges don't look like straight sticks
                    mx, my = 0.5 * (x_a + x_b) * 1.18, 0.5 * (y_a + y_b) * 1.18
                    pts_b = np.array(
                        [
                            [int(round(pad + x_a)), int(round(pad + y_a))],
                            [int(round(pad + mx)), int(round(pad + my))],
                            [int(round(pad + x_b)), int(round(pad + y_b))],
                        ],
                        dtype=np.int32,
                    ).reshape((-1, 1, 2))
                    cv2.polylines(strand, [pts_b], False, 200, thick, cv2.LINE_AA)
                nuc_mask = np.maximum(nuc_mask, strand.astype(np.float32) / 255.0)
        else:
            # Lymphocyte: thin sky-blue rim + large eccentric clumped dark-violet nucleus
            patch_rgb[:] = np.array(self._wbc_cyto_lymph, dtype=np.float32)
            patch_a = cyto_a
            nx_off = r_px * float(wrng.uniform(-0.12, 0.12))
            ny_off = r_px * float(wrng.uniform(-0.12, 0.12))
            nr = r_px * 0.78
            d_n = np.hypot((xx - nx_off) * 1.04, (yy - ny_off) * 0.96) / max(nr, 1.0)
            nuc_mask = np.clip((1.06 - d_n) * 3.5, 0.0, 1.0)

        # Clumped heterochromatin texture inside WBC nucleus
        nuc_a = nuc_mask * 0.94
        if r_px >= 6.0:
            clump = wrng.normal(0.0, 1.0, (max(4, sz // 4), max(4, sz // 4))).astype(np.float32)
            clump = cv2.resize(clump, (sz, sz), interpolation=cv2.INTER_CUBIC)
            clump = np.clip(0.5 + 0.38 * clump, 0.0, 1.0)
        else:
            clump = np.full((sz, sz), 0.5, dtype=np.float32)
        c_dark = np.array(self._wbc_nuc_dark, dtype=np.float32)[None, None, :]
        c_mid = np.array(self._wbc_nuc, dtype=np.float32)[None, None, :]
        c_light = np.array(self._wbc_nuc_light, dtype=np.float32)[None, None, :]
        nuc_rgb = np.where(
            clump[..., None] < 0.5,
            c_dark * (1.0 - 2.0 * clump[..., None]) + c_mid * (2.0 * clump[..., None]),
            c_mid * (2.0 - 2.0 * clump[..., None]) + c_light * (2.0 * clump[..., None] - 1.0),
        )

        out_a = nuc_a + patch_a * (1.0 - nuc_a)
        safe_a = np.maximum(out_a, 1e-6)
        patch_rgb = (nuc_rgb * nuc_a[..., None] + patch_rgb * (patch_a * (1.0 - nuc_a))[..., None]) / safe_a[..., None]
        patch_a = out_a

        self._alpha_composite_patch(img, patch_rgb, patch_a, int(round(vx)), int(round(vy)))

    # ──────────────────────────────────────────────────────────
    # Auxiliary Channels: chromatin-aid (mode 1) & RBC-overlay (mode 2)
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _max_composite_2d(img: np.ndarray, patch: np.ndarray, cx: int, cy: int) -> None:
        """Max-composite a 2D float32 patch centered at (cx, cy) onto img in-place."""
        ih, iw = img.shape[:2]
        ph, pw = patch.shape[:2]
        hr, wr = ph // 2, pw // 2
        y0, x0 = cy - hr, cx - wr
        y1, x1 = y0 + ph, x0 + pw
        sy0, sx0 = 0, 0
        if y0 < 0:
            sy0 = -y0
            y0 = 0
        if x0 < 0:
            sx0 = -x0
            x0 = 0
        if y1 > ih:
            y1 = ih
        if x1 > iw:
            x1 = iw
        if y1 <= y0 or x1 <= x0:
            return
        sub = patch[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
        img[y0:y1, x0:x1] = np.maximum(img[y0:y1, x0:x1], sub)

    def _render_nuc_region(
        self, x0: float, y0: float, fov_w: float, fov_h: float, out_w: int, out_h: int
    ) -> np.ndarray:
        """Render organic parasite chromatin-aid fluorescence aligned pixel-for-pixel with BF.

        Uses each parasite's actual irregular organic chromatin & ring geometry
        (oval/crescent chromatin, irregular amoeboid trophozoite chromatin,
        organically packed schizont merozoite nuclei, curved gametocyte chromatin)
        — NEVER geometric circular spheres!
        """
        px_per_w = out_w / fov_w
        px_per_h = out_h / fov_h
        scale = 0.5 * (px_per_w + px_per_h)
        img = np.zeros((out_h, out_w), dtype=np.float32)

        rbc_indices = self._query_rbcs_in_rect(x0, y0, x0 + fov_w, y0 + fov_h, pad=8.0)
        for idx in rbc_indices:
            i = int(idx)
            if not self._infected[i] or self._destroyed[i]:
                continue
            rbc_vx = (float(self._rbc_x[i]) - x0) * px_per_w
            rbc_vy = (float(self._rbc_y[i]) - y0) * px_per_h
            r_px = float(self._rbc_radius[i]) * scale
            for p in self._parasites[i]:
                _, _, chrom_fluo, _, anchor_rbc = self._get_parasite_patch_cached(r_px, scale, p)
                if anchor_rbc:
                    cx, cy = int(round(rbc_vx)), int(round(rbc_vy))
                else:
                    cx = int(round(rbc_vx + p["offset_x"] * px_per_w))
                    cy = int(round(rbc_vy + p["offset_y"] * px_per_h))
                self._max_composite_2d(img, chrom_fluo, cx, cy)

        img += 2.0
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def _render_mem_region(
        self, x0: float, y0: float, fov_w: float, fov_h: float, out_w: int, out_h: int
    ) -> np.ndarray:
        """Render organic infected-RBC membrane fluorescence aligned pixel-for-pixel with BF.

        Traces each infected RBC's EXACT deformed organic contour (or stretched
        crescent + Laveran's bib host membrane for gametocytes) with natural
        non-uniform membrane intensity & subtle body translucency — NEVER
        geometric circles!
        """
        px_per_w = out_w / fov_w
        px_per_h = out_h / fov_h
        scale = 0.5 * (px_per_w + px_per_h)
        img = np.zeros((out_h, out_w), dtype=np.float32)

        rbc_indices = self._query_rbcs_in_rect(x0, y0, x0 + fov_w, y0 + fov_h, pad=8.0)
        for idx in rbc_indices:
            i = int(idx)
            if not self._infected[i] or self._destroyed[i]:
                continue
            rbc_vx = (float(self._rbc_x[i]) - x0) * px_per_w
            rbc_vy = (float(self._rbc_y[i]) - y0) * px_per_h
            r_px = float(self._rbc_radius[i]) * scale

            gam_list = [p for p in self._parasites[i] if p["stage"] == "gametocyte"]
            if gam_list:
                # Stretched crescent + Laveran's bib host membrane contour
                for p in gam_list:
                    _, _, _, mem_outline, anchor_rbc = self._get_parasite_patch_cached(r_px, scale, p)
                    if mem_outline is not None:
                        if anchor_rbc:
                            cx, cy = int(round(rbc_vx)), int(round(rbc_vy))
                        else:
                            cx = int(round(rbc_vx + p["offset_x"] * px_per_w))
                            cy = int(round(rbc_vy + p["offset_y"] * px_per_h))
                        self._max_composite_2d(img, mem_outline, cx, cy)
                continue

            # Exact organic non-circular erythrocyte contour from the shared stamp!
            h_map, cov = self._get_rbc_transformed_stamps(i, r_px, scale)
            cov_f = cov.astype(np.float32, copy=False)
            gx = cv2.Sobel(cov_f, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(cov_f, cv2.CV_32F, 0, 1, ksize=3)
            grad = np.hypot(gx, gy)
            gmax = float(grad.max())
            rim = np.clip(grad / max(gmax * 0.68, 1e-4), 0.0, 1.0)

            # Natural subtle non-uniform membrane stain modulation along the organic cell boundary
            sh, sw = cov.shape
            mrng = np.random.default_rng(self._seed + i * 977 + 13)
            mg = max(4, min(sh, sw) // 4)
            mod_field = cv2.resize(
                mrng.uniform(0.76, 1.16, (mg, mg)).astype(np.float32),
                (sw, sh),
                interpolation=cv2.INTER_CUBIC,
            )
            # Crisp glowing organic membrane rim + subtle translucent biconcave body signal
            mem_patch = np.clip(
                (rim * 205.0 + h_map * 38.0 + cov * 16.0) * mod_field,
                0.0,
                238.0,
            )
            self._max_composite_2d(img, mem_patch, int(round(rbc_vx)), int(round(rbc_vy)))

        img += 2.0
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    # ──────────────────────────────────────────────────────────
    # Lazy Full-World Cache (10x / 20x) + Viewport-Direct Path (40x / 100x)
    # ──────────────────────────────────────────────────────────

    def _ensure_world_cache(self, mode: int) -> np.ndarray:
        """Build 2x-supersampled full-world buffer lazily for 10x/20x overview snaps."""
        s = self._world_cache_scale
        w_out, h_out = self.width * s, self.height * s
        if mode == 0:
            if self._bf_full is None:
                self._bf_full = self._render_bf_region(
                    0.0, 0.0, float(self.width), float(self.height), w_out, h_out
                )
            return self._bf_full
        if mode == 1:
            if self._nuc_full is None:
                self._nuc_full = self._render_nuc_region(
                    0.0, 0.0, float(self.width), float(self.height), w_out, h_out
                )
            return self._nuc_full
        if mode == 2:
            if self._mem_full is None:
                self._mem_full = self._render_mem_region(
                    0.0, 0.0, float(self.width), float(self.height), w_out, h_out
                )
            return self._mem_full
        return self._ensure_world_cache(0)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Return rendered image for active channel.

        At 40x / 100x, renders directly in native viewport space (512x512) for
        razor-sharp subpixel parasite detail and fast frame times. At 10x / 20x,
        serves a lazily built 2x supersampled full-world buffer cropped via _crop_fov.
        """
        if self._dirty:
            self._invalidate_render_caches()
            self._dirty = False

        if mode in self._extra_channels:
            self._direct_viewport = False
            return self._extra_channels[mode].get("image", self._ensure_world_cache(0))

        obj = self.current_objectiv
        if mode in (0, 1, 2) and obj >= 40:
            x0, y0, fov_w = self._compute_fov_rect()
            cache_key = (
                mode,
                obj,
                round(x0, 3),
                round(y0, 3),
                self.viewport_width,
                self.viewport_height,
                self._step_count,
            )
            if self._viewport_cache_key == cache_key and self._viewport_cache_img is not None:
                self._direct_viewport = True
                return self._viewport_cache_img

            if mode == 0:
                vp = self._render_bf_region(
                    x0, y0, fov_w, fov_w, self.viewport_width, self.viewport_height
                )
            elif mode == 1:
                vp = self._render_nuc_region(
                    x0, y0, fov_w, fov_w, self.viewport_width, self.viewport_height
                )
            else:
                vp = self._render_mem_region(
                    x0, y0, fov_w, fov_w, self.viewport_width, self.viewport_height
                )

            self._viewport_cache_key = cache_key
            self._viewport_cache_img = vp
            self._direct_viewport = True
            return vp

        self._direct_viewport = False
        return self._ensure_world_cache(mode)

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Crop FOV to viewport, passing through direct viewport renders with zero overhead."""
        if self._direct_viewport:
            self._direct_viewport = False
            return full

        ih, iw = full.shape[:2]
        out_w, out_h = self.viewport_width, self.viewport_height
        sx = iw / float(self.width)
        sy = ih / float(self.height)
        x0_w, y0_w, fov_w = self._compute_fov_rect()

        x0 = int(round(x0_w * sx))
        y0 = int(round(y0_w * sy))
        fw = int(round(fov_w * sx))
        fh = int(round(fov_w * sy))
        x0 = max(0, min(x0, iw - fw))
        y0 = max(0, min(y0, ih - fh))

        crop = full[y0 : y0 + fh, x0 : x0 + fw]
        if crop.shape[0] == out_h and crop.shape[1] == out_w:
            return crop.copy()
        interp = cv2.INTER_AREA if crop.shape[0] > out_h else cv2.INTER_LINEAR
        return cv2.resize(crop, (out_w, out_h), interpolation=interp)

    # ──────────────────────────────────────────────────────────
    # Fast Optical Pipeline: Pyramid Z-Defocus, PSF, Vignette, Linear Exposure, Noise
    # ──────────────────────────────────────────────────────────

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """Apply fast pyramid Gaussian defocus blur based on Z-stage distance from focal plane."""
        dz = abs(self.focal_plane - self.tissue_z)
        dof = self._dof_table.get(self.current_objectiv, self._dof)
        half_dof = dof / 2.0
        if dz <= half_dof:
            return img
        sigma = min(
            (dz - half_dof) * self._blur_scale_table.get(self.current_objectiv, 0.5),
            30.0,
        )
        if sigma < 0.3:
            return img
        return _pyramid_blur(img, sigma)

    def _get_vignette_map(self, h: int, w: int, strength: float) -> np.ndarray:
        key = (h, w, round(strength, 4))
        v = self._vignette_cache.get(key)
        if v is None:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            rx = (xx - w * 0.5) / (w * 0.5) - 0.03
            ry = (yy - h * 0.5) / (h * 0.5) + 0.02
            r2 = rx * rx + ry * ry
            v = np.clip(1.0 - strength * r2, 0.60, 1.0).astype(np.float32)
            self._vignette_cache[key] = v
        return v

    def _has_advanced_pipeline_state(self) -> bool:
        """True if photobleaching, AO Zernike, STED, or Modality requires full OpticalPipeline."""
        pipe = self._pipeline.get(self.mode)
        if pipe is None:
            return False
        if pipe.photobleach_rate > 0 and self.mode > 0:
            return True
        if any(abs(c) > 1e-9 for c in self._active_zernike_coeffs()):
            return True
        if self._active_sted_saturation() > 0.0:
            return True
        if getattr(self, "_modality_profiles", None):
            mod = self._active_modality_profile()
            if mod is not self._DEFAULT_MODALITY_PROFILE:
                return True
        return False

    def _apply_pipeline(self, viewport: np.ndarray, exposure: float) -> np.ndarray:
        """Apply in-focus microscope PSF and Köhler vignetting (fast float32 path)."""
        if self._has_advanced_pipeline_state():
            return super()._apply_pipeline(viewport, exposure)

        f = viewport.astype(np.float32)
        obj = self.current_objectiv
        psf_sigma = {10: 0.0, 20: 0.25, 40: 0.45, 100: 0.72}.get(obj, 0.40)
        if psf_sigma > 0.15:
            f = cv2.GaussianBlur(f, (0, 0), psf_sigma)

        vig_strength = 0.075 if self.mode == 0 else 0.04
        vmap = self._get_vignette_map(f.shape[0], f.shape[1], vig_strength)
        if f.ndim == 3:
            f *= vmap[..., None]
        else:
            f *= vmap
        return f

    def _apply_exposure(
        self, viewport: np.ndarray, exposure: float, intensity: float
    ) -> np.ndarray:
        """Apply true linear (exposure / 50.0) * intensity scaling + realistic sensor noise.

        intensity == 0 produces a dark frame; exposure=50, intensity=1 is nominal.
        """
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        if scale <= 0.0:
            return np.zeros(viewport.shape, dtype=np.uint8)

        f = viewport.astype(np.float32, copy=False) * scale

        noise = self._sensor_rng.standard_normal(f.shape, dtype=np.float32)
        if self.mode == 0:
            f = f + noise * (1.1 + 0.13 * np.sqrt(np.maximum(f, 0.0)))
        else:
            f = f + noise * (1.0 + 0.22 * np.sqrt(np.maximum(f, 0.0)))

        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    def _finalize_output(self, viewport: np.ndarray) -> np.ndarray:
        """Return true RGB for Giemsa stain (mode 0) and 2D uint8 for auxiliary channels."""
        if viewport.ndim == 2:
            if self.mode == 0:
                return np.stack([viewport, viewport, viewport], axis=-1)
            return viewport
        return viewport

    # ──────────────────────────────────────────────────────────
    # Parasite Lifecycle Dynamics & Drug Pharmacology
    # ──────────────────────────────────────────────────────────

    def _age_to_stage(self, age: float) -> str:
        """Convert parasite age (hours) to lifecycle stage name."""
        if age < 0:
            return "gametocyte"
        for stage, (lo, hi) in self.STAGE_THRESHOLDS.items():
            if lo <= age < hi:
                return stage
        return "burst"

    def _check_perfusion_drug(self) -> None:
        if "Perfusion" not in self.state_devices:
            return
        p_state = str(self.state_devices["Perfusion"].get("label", "Off"))
        if p_state == "Drug":
            if not self._drug_active or self._drug_name != "artemisinin":
                self.apply_drug("artemisinin")
        elif p_state == "Drug2":
            if not self._drug_active or self._drug_name != "chloroquine":
                self.apply_drug("chloroquine")
        else:
            if self._drug_active:
                self.remove_drug()

    def step(self, dt: float = 1.0) -> None:
        """Advance parasite lifecycle by one time step (hours_per_step * dt hours)."""
        self._step_count += 1
        self._time += dt
        hours = self._hours_per_step * dt

        self._check_perfusion_drug()
        self._update_drug_effect()

        burst_indices = []
        for i in range(self.n_rbc):
            if not self._infected[i] or self._destroyed[i]:
                continue

            surviving = []
            any_burst = False

            for p in self._parasites[i]:
                if p["age"] < 0:
                    if self._drug_active:
                        if self.rng.random() < self._get_kill_rate("gametocyte"):
                            continue
                    surviving.append(p)
                    continue

                p["age"] += hours
                new_stage = self._age_to_stage(p["age"])

                if new_stage == "burst":
                    any_burst = True
                    continue

                if self._drug_active:
                    if self.rng.random() < self._get_kill_rate(new_stage):
                        continue

                if new_stage != p["stage"]:
                    params = self.PARASITE_STAGES[new_stage]
                    dot_lo, dot_hi = params["chromatin_dots"]
                    p["n_dots"] = int(self.rng.integers(dot_lo, dot_hi + 1))
                    p["stage"] = new_stage
                    if new_stage in ("trophozoite", "schizont"):
                        p["applique"] = False
                        r = float(self._rbc_radius[i])
                        p["offset_x"] = float(self.rng.uniform(-r * 0.12, r * 0.12))
                        p["offset_y"] = float(self.rng.uniform(-r * 0.12, r * 0.12))

                surviving.append(p)

            self._parasites[i] = surviving
            if any_burst:
                burst_indices.append(i)
            if len(surviving) == 0 and not any_burst:
                self._infected[i] = False

        for idx in burst_indices:
            self._handle_burst(idx)

        self._update_stage_counts()
        self._dirty = True

    def _handle_burst(self, rbc_idx: int) -> None:
        """Handle schizont burst: lyse host RBC and infect nearby cells with new rings."""
        self._destroyed[rbc_idx] = True
        self._infected[rbc_idx] = False
        self._parasites[rbc_idx] = []

        if self.n_rbc <= 0:
            return
        current_parasitemia = self._infected.sum() / self.n_rbc
        if current_parasitemia >= self._max_parasitemia:
            return

        bx, by = self._rbc_x[rbc_idx], self._rbc_y[rbc_idx]
        n_merozoites = int(self.rng.integers(8, 20))
        infection_radius = 40.0

        dx = self._rbc_x - bx
        dy = self._rbc_y - by
        dist2 = dx * dx + dy * dy
        candidates = np.where(
            (dist2 < infection_radius * infection_radius)
            & ~self._infected
            & ~self._destroyed
        )[0]
        if len(candidates) == 0:
            return

        n_new = 0
        for _ in range(n_merozoites):
            if self.rng.random() < 0.30 and n_new < len(candidates):
                target = int(candidates[n_new])
                self._infected[target] = True
                r = float(self._rbc_radius[target])
                ring_scale = float(self.rng.uniform(0.22, 0.28))
                is_applique = bool(self.rng.random() < self._applique_rate)
                angle = float(self.rng.uniform(0, 2 * np.pi))
                if is_applique:
                    off_x = r * 0.90 * np.cos(angle)
                    off_y = r * 0.90 * np.sin(angle)
                else:
                    max_off = r * max(0.08, 0.76 - ring_scale)
                    rad = float(np.sqrt(self.rng.uniform(0.04, 1.0))) * max_off
                    a_off = float(self.rng.uniform(0, 2 * np.pi))
                    off_x = rad * np.cos(a_off)
                    off_y = rad * np.sin(a_off)
                self._parasites[target].append({
                    "stage": "ring",
                    "offset_x": float(off_x),
                    "offset_y": float(off_y),
                    "angle": angle,
                    "n_dots": 2 if self.rng.random() < 0.40 else 1,
                    "age": 0.0,
                    "gam_sex": None,
                    "applique": is_applique,
                    "ring_scale": ring_scale,
                    "double_close": bool(self.rng.random() < 0.68),
                    "p_seed": int(self.rng.integers(1, 2**31 - 1)),
                })
                n_new += 1

    def _update_stage_counts(self) -> None:
        counts = {s: 0 for s in self.PARASITE_STAGES}
        for i in range(self.n_rbc):
            for p in self._parasites[i]:
                stage = p["stage"]
                if stage in counts:
                    counts[stage] += 1
        self._stage_counts = counts
        self.n_infected = int(self._infected.sum())
        self._dominant_stage = (
            max(counts, key=counts.get)
            if any(v > 0 for v in counts.values())
            else "ring"
        )

    def _get_kill_rate(self, stage: str) -> float:
        if not self._drug_active or self._drug_name is None:
            return 0.0
        profile = self.DRUG_PROFILES.get(self._drug_name, {})
        base_rate = profile.get("kill_rates", {}).get(stage, 0.0)
        return base_rate * self._drug_effect

    def _update_drug_effect(self) -> None:
        if not self._drug_active and not self._drug_washing_out:
            return
        profile = self.DRUG_PROFILES.get(self._drug_name, {})
        if self._drug_washing_out:
            rate = profile.get("washout_rate", 0.05)
            self._drug_effect = max(0.0, self._drug_effect - rate)
            if self._drug_effect <= 0.01:
                self._drug_effect = 0.0
                self._drug_washing_out = False
                self._drug_name = None
        else:
            rate = profile.get("onset_rate", 0.10)
            self._drug_effect = min(1.0, self._drug_effect + rate)

    def apply_drug(self, name: str) -> None:
        """Apply an antimalarial drug. Available: 'artemisinin', 'chloroquine'."""
        name = name.lower()
        if name not in self.DRUG_PROFILES:
            raise ValueError(
                f"Unknown drug: {name}. Available: {list(self.DRUG_PROFILES)}"
            )
        self._drug_active = True
        self._drug_name = name
        self._drug_effect = 0.0
        self._drug_washing_out = False

    def remove_drug(self) -> None:
        """Remove drug — begins washout phase."""
        if self._drug_active:
            self._drug_active = False
            self._drug_washing_out = True

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._seed = int(seed)
            self.rng = np.random.default_rng(seed)
            self._noise_rng = np.random.default_rng(seed + 7777)
            self._render_rng = np.random.default_rng(seed + 5555)
            self._sensor_rng = np.random.default_rng(seed + 9991)
            self._step_count = 0
            self._time = 0.0
            self._drug_active = False
            self._drug_name = None
            self._drug_effect = 0.0
            self._drug_washing_out = False
            self._generate_cells()
            self._build_bg_wash()

    def get_ground_truth(self) -> dict:
        """Return ground truth for grading."""
        infected_positions = []
        for i in range(self.n_rbc):
            if self._infected[i]:
                stages = [p["stage"] for p in self._parasites[i]]
                infected_positions.append({
                    "x": float(self._rbc_x[i]),
                    "y": float(self._rbc_y[i]),
                    "stages": stages,
                })

        n_destroyed = int(self._destroyed.sum())
        gt = {
            "n_rbc": self.n_rbc,
            "n_infected": self.n_infected,
            "parasitemia": round(self.n_infected / max(1, self.n_rbc), 4),
            "stage_counts": dict(self._stage_counts),
            "dominant_stage": self._dominant_stage,
            "n_wbc": self.n_wbc,
            "n_destroyed": n_destroyed,
            "step_count": self._step_count,
            "simulated_hours": self._time * self._hours_per_step,
            "infected_positions": infected_positions,
        }
        if self._drug_active or self._drug_washing_out:
            gt["drug"] = {
                "name": self._drug_name,
                "active": self._drug_active,
                "effect": round(self._drug_effect, 3),
                "washing_out": self._drug_washing_out,
            }
        return gt

    def add_channel(self, channel_id, name, filter_label, led_label, image=None):
        self._extra_channels[channel_id] = {
            "name": name,
            "filter": filter_label,
            "led": led_label,
            "image": image,
        }
