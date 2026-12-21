"""
YeastSim — Budding yeast (S. cerevisiae) agarose-pad microscopy simulation.

Simulates ovoid budding *Saccharomyces cerevisiae* microcolonies (~5–7 µm cells) with:
  - Continuous budding cell cycle (G1 → S nascent bud → G2 teardrop → M hourglass)
    and seamless mother-daughter cytokinesis with zero jumping/popping
  - Replicative bud scars and chitin-rich bud-neck septum rings (Calcofluor-White)
  - Cytoplasmic GFP with soft dark vacuolar exclusion voids
  - Phase-contrast optics with optical-thickness-gradient halos, dark refractile
    cell walls, translucent internal vacuoles, and granular cytoplasm
  - Temperature-dependent growth (optimal 30°C, cold arrest <8°C, heat lethal ≥42°C)
    and phase-specific drug arrest (nocodazole, hydroxyurea, alpha_factor)

Usage via SimulationBridge:
    sim = YeastSim(world_size=512, n_cells=200, seed=42)
    bridge = SimulationBridge(sim)
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.backends.yeast.render import (
    YeastRenderer,
    bud_geometry,
    fast_blur,
)


class YeastSim(SimBase):
    """Budding yeast simulation.

    Channels:
      - mode 0: Phase contrast (agarose pad, dark cell wall rim, bright halo, vacuoles)
      - mode 1: Calcofluor-White (chitin cell wall, intense bud-neck rings & bud scars)
      - mode 2: GFP reporter (cytoplasmic fluorescence with vacuolar exclusion voids)
    """

    # True continuous open-boundary microfluidic chemostat steady state:
    # interior cells bud & accumulate bud scars indefinitely while peripheral
    # cells wash out smoothly across the outer margin.
    continuous = True
    _default_temperature = 20.0
    wellplate_expand_world: int = 1024

    # Cell cycle phases
    PHASE_G1 = 0      # No bud, growing toward mature size
    PHASE_S_BUD = 1   # Bud emerging (tiny nascent pimple → small bud)
    PHASE_G2_BUD = 2  # Bud growing (teardrop/ovoid bud)
    PHASE_M_BUD = 3   # Bud mature (pre-scission hourglass dumbbell)

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_cells: int = 200,
        seed: int = 42,
        fixed_dt: float = 1.0,
        internal_scale: int = 4,
        division_time: float = 15.0,
        chemostat_mode: bool = True,
        continuous: bool = True,
    ):
        super().__init__(
            width=world_size,
            height=world_size,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            seed=seed,
            internal_scale=internal_scale,
            fixed_dt=fixed_dt,
            auto_step=True,
            snaps_per_step=2,
            mode_map={
                ("Electra1(402/454)", "UV"): 1,
                ("TagGFP2(483/506)", "BLUE"): 2,
            },
        )

        self.continuous = bool(continuous)
        self._noise_rng = np.random.default_rng(seed + 7777)

        # Population parameters (scale carrying capacity with initial seeding)
        self.max_cells = max(800, int(round(int(n_cells) * 3.5)))
        self.chemostat_mode = bool(chemostat_mode)
        self._chemostat_target = min(
            int(round(self.max_cells * 0.65)),
            max(int(round(int(n_cells) * 1.65)), int(round(330 * (world_size / 512.0) ** 2))),
        )
        self._washout_margin = 6.0
        self._total_divisions = 0
        self._total_washed_out = 0
        self.division_time = float(division_time)
        self.gfp_expression = True

        # Optical pipelines (per-channel so photobleach/AO/vignette stay independent;
        # fast float32 sCMOS shot+read noise is applied after exposure scaling)
        self._pipeline = {
            0: OpticalPipeline(vignette=0.07, rng_seed=seed + 101),
            1: OpticalPipeline(vignette=0.09, rng_seed=seed + 102),
            2: OpticalPipeline(vignette=0.09, rng_seed=seed + 103),
        }

        # Viewport-space renderer (cached tiles + pyramid blur)
        self._renderer = YeastRenderer(seed=seed)

        # Modular rig optics declarations (Phase default + Calcofluor-White & eGFP)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 158.0
        self._sample_fluorophores = [
            SampleFluorophore("calcofluor", 1, "Calcofluor-White", relative_brightness=9.0),
            SampleFluorophore("gfp", 2, "eGFP", relative_brightness=1.10),
        ]

        # ── Cell state arrays (natural microcolonies + budding pairs) ──
        self.n_cells = int(n_cells)
        cap = max(self.n_cells, 32)
        self.x = np.zeros(cap, dtype=np.float64)
        self.y = np.zeros(cap, dtype=np.float64)
        self.radius = np.full(cap, 2.7, dtype=np.float64)
        self._target_radius = np.full(cap, 2.8, dtype=np.float64)
        self.alive = np.zeros(cap, dtype=bool)
        self.phase = np.full(cap, self.PHASE_G1, dtype=int)
        self.phase_timer = np.zeros(cap, dtype=np.float64)
        self.bud_angle = np.zeros(cap, dtype=np.float64)
        self.bud_size = np.zeros(cap, dtype=np.float64)
        self.gfp_intensity = np.full(cap, 165.0, dtype=np.float64)
        self._aspect_ratio = np.full(cap, 1.20, dtype=np.float64)
        self._orientation = np.zeros(cap, dtype=np.float64)
        self._oval_taper = np.zeros(cap, dtype=np.float64)
        self._wobble_amp = np.zeros(cap, dtype=np.float64)
        self._wobble_phase = np.zeros(cap, dtype=np.float64)
        self._z_offset = np.zeros(cap, dtype=np.float64)
        self._cfw_asym_angle = np.zeros(cap, dtype=np.float64)
        self._phase_contrast = np.full(cap, 0.85, dtype=np.float64)

        # Drug & heat-stress state
        self._drug_active = False
        self._drug_arrest_phase = None
        self._drug_name = None
        self._arrest_time = np.zeros(cap, dtype=np.float64)
        self._heat_stress = np.zeros(cap, dtype=np.float64)
        self._drug_death_threshold = 0.0
        self._dead_cells = np.zeros(cap, dtype=bool)

        self._bud_scars: list[list[float]] = []
        self._vacuoles: list[list[tuple[float, float, float]]] = []
        self._lipid_droplets: list[list[tuple[float, float]]] = []

        self._init_population(world_size)

        # Compatibility caches (lazy, only populated if _render_for_mode called directly)
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._dirty = True

    def _init_population(self, world_size: int) -> None:
        """Populate agarose pad with natural budding pairs & small microcolonies."""
        n = self.n_cells
        if n <= 0:
            return

        margin = max(14.0, min(28.0, world_size * 0.06))
        cx_mid = world_size * 0.5
        cy_mid = world_size * 0.5

        # Partition cells into natural compact microcolonies + budding pairs.
        # Place 3 organic monolayer microcolonies near center FOV (~24 cells
        # plus buds) so 100x oil-immersion views resemble real tightly packed
        # S. cerevisiae agarose-pad microcolonies rather than sparse quadrants.
        cluster_sizes = []
        rem = n
        central_plan = [11, 9, 5]
        for target_sz in central_plan:
            if rem <= 0:
                break
            csize = int(min(rem, target_sz))
            cluster_sizes.append((csize, True))
            rem -= csize

        while rem > 0:
            if rem <= 2:
                csize = rem
            else:
                r = float(self.rng.random())
                if r < 0.12:
                    csize = 1
                elif r < 0.30:
                    csize = 2
                else:
                    csize = int(min(rem, self.rng.integers(3, 10)))
            cluster_sizes.append((csize, False))
            rem -= csize

        # Place cluster centers with gentle minimum separation
        placed_centers: list[tuple[float, float]] = []
        cell_idx = 0
        center_offsets = [
            (-8.5, -5.5),
            (8.5, 5.5),
            (-10.0, 12.5),
        ]

        for c_i, (csize, is_central) in enumerate(cluster_sizes):
            if is_central:
                ox, oy = center_offsets[c_i % len(center_offsets)]
                jx = float(self.rng.uniform(-2.5, 2.5))
                jy = float(self.rng.uniform(-2.5, 2.5))
                seed_x = float(np.clip(cx_mid + ox + jx, margin, world_size - margin))
                seed_y = float(np.clip(cy_mid + oy + jy, margin, world_size - margin))
            else:
                # Sample well-spaced colony centers across the whole agarose pad
                best_xy = None
                best_min_d2 = -1.0
                for _ in range(12):
                    tx = float(self.rng.uniform(margin, world_size - margin))
                    ty = float(self.rng.uniform(margin, world_size - margin))
                    if not placed_centers:
                        best_xy = (tx, ty)
                        break
                    min_d2 = min((tx - px) ** 2 + (ty - py) ** 2 for px, py in placed_centers)
                    if min_d2 > best_min_d2:
                        best_min_d2 = min_d2
                        best_xy = (tx, ty)
                    if min_d2 > 34.0 ** 2:
                        break
                seed_x, seed_y = best_xy
            placed_centers.append((seed_x, seed_y))

            # Build compact clonal rosette outward from founder cell
            members: list[int] = []
            for m in range(csize):
                i = cell_idx
                cell_idx += 1
                self.alive[i] = True

                # Realistic S. cerevisiae ovoid size distribution (semi-minor b ~ 2.1-3.3 um)
                r_base = float(np.clip(self.rng.lognormal(mean=0.98, sigma=0.14), 2.10, 3.30))
                if m == 0 and csize >= 3:
                    r_base = float(np.clip(r_base * 1.07, 2.50, 3.40))
                self.radius[i] = r_base
                self._target_radius[i] = max(r_base, float(np.clip(self.rng.normal(2.85, 0.24), 2.45, 3.40)))
                self._aspect_ratio[i] = float(self.rng.uniform(1.10, 1.33))
                self._orientation[i] = float(self.rng.uniform(0.0, np.pi))
                self._oval_taper[i] = float(self.rng.uniform(-0.09, 0.09))
                self._wobble_amp[i] = float(self.rng.uniform(0.014, 0.032))
                self._wobble_phase[i] = float(self.rng.uniform(0.0, 2.0 * np.pi))
                # Subtle natural micro-Z focus spread across the agarose pad
                z_off = float(self.rng.normal(0.0, 0.18))
                if self.rng.random() < 0.12:
                    z_off = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.32, 0.55))
                self._z_offset[i] = float(np.clip(z_off, -0.58, 0.58))
                self._cfw_asym_angle[i] = float(self.rng.uniform(0.0, 2.0 * np.pi))

                if m == 0:
                    self.x[i] = seed_x
                    self.y[i] = seed_y
                else:
                    # Tight organic clonal monolayer rosette packing
                    placed = False
                    for _attempt in range(36):
                        parent = members[0] if (self.rng.random() < 0.55 or len(members) == 1) else members[int(self.rng.integers(0, len(members)))]
                        ang = float(self.rng.uniform(0.0, 2.0 * np.pi))
                        r_p = self.radius[parent] * (0.48 + 0.52 * self._aspect_ratio[parent])
                        r_c = r_base * (0.48 + 0.52 * self._aspect_ratio[i])
                        dist = (r_p + r_c) * float(self.rng.uniform(0.95, 1.03))
                        tx = float(np.clip(self.x[parent] + np.cos(ang) * dist, 8.0, world_size - 8.0))
                        ty = float(np.clip(self.y[parent] + np.sin(ang) * dist, 8.0, world_size - 8.0))
                        ok = True
                        for other in members:
                            r_o = self.radius[other] * (0.48 + 0.52 * self._aspect_ratio[other])
                            min_sep = (r_o + r_c) * 0.90
                            if (tx - self.x[other]) ** 2 + (ty - self.y[other]) ** 2 < min_sep ** 2:
                                ok = False
                                break
                        if ok:
                            self.x[i] = tx
                            self.y[i] = ty
                            self._orientation[i] = float((ang + self.rng.normal(0.0, 0.45)) % np.pi)
                            placed = True
                            break
                    if not placed:
                        parent = members[-1]
                        ang = float(self.rng.uniform(0.0, 2.0 * np.pi))
                        dist = (self.radius[parent] * self._aspect_ratio[parent] + r_base * self._aspect_ratio[i]) * 1.00
                        self.x[i] = float(np.clip(self.x[parent] + np.cos(ang) * dist, 8.0, world_size - 8.0))
                        self.y[i] = float(np.clip(self.y[parent] + np.sin(ang) * dist, 8.0, world_size - 8.0))

                members.append(i)

                # Replicative age (bud scars): older mothers carry 1-4 scars
                if m == 0 and csize >= 3:
                    n_scars = int(self.rng.integers(2, 5))
                elif r_base > 2.65:
                    n_scars = int(self.rng.integers(1, 4))
                else:
                    n_scars = int(self.rng.choice([0, 0, 1, 2]))
                scars = []
                for _ in range(n_scars):
                    pole = self._orientation[i] + (0.0 if self.rng.random() < 0.5 else np.pi)
                    scars.append(float((pole + self.rng.normal(0.0, 0.70)) % (2.0 * np.pi)))
                self._bud_scars.append(scars)

                # Cytoplasmic GFP intensity: natural lognormal expression heterogeneity
                self.gfp_intensity[i] = float(np.clip(self.rng.lognormal(mean=5.06, sigma=0.26), 78.0, 224.0))

                # Phase contrast metabolic density
                self._phase_contrast[i] = float(self.rng.uniform(0.64, 1.0))

                # Organelles: vacuoles + restrained lipid droplets
                self._vacuoles.append(self._generate_vacuoles(i))
                self._lipid_droplets.append(self._generate_lipid_droplets())

        # Relax initial cell-cell overlaps so touching cells kiss cleanly without intersecting
        for _ in range(10):
            self._relax_overlaps(dt=1.5, max_disp=0.65)

        # Assign realistic cell-cycle phases across G1 / S / G2 / M (~48% budding)
        for i in range(n):
            if self.rng.random() < 0.48:
                u = float(self.rng.random())
                if u < 0.28:
                    self.phase[i] = self.PHASE_S_BUD
                    self.phase_timer[i] = float(self.rng.uniform(0.05, 0.95) * self.division_time * 0.20)
                elif u < 0.72:
                    self.phase[i] = self.PHASE_G2_BUD
                    self.phase_timer[i] = float(self.rng.uniform(0.05, 0.95) * self.division_time * 0.20)
                else:
                    self.phase[i] = self.PHASE_M_BUD
                    self.phase_timer[i] = float(self.rng.uniform(0.08, 0.95) * self.division_time * 0.10)
                self.bud_angle[i] = self._choose_bud_angle(i)
            else:
                self.phase[i] = self.PHASE_G1
                self.phase_timer[i] = float(self.rng.uniform(0.05, 0.95) * self.division_time * 0.50)
                self.bud_angle[i] = self._choose_bud_angle(i)
                self._phase_contrast[i] *= float(self.rng.uniform(0.82, 1.0))

        self._update_bud_sizes()

    def _choose_bud_angle(self, cell_idx: int) -> float:
        """Pick a polar-biased bud emergence angle pointing into open space."""
        ori = float(self._orientation[cell_idx])
        cx = float(self.x[cell_idx])
        cy = float(self.y[cell_idx])
        r = float(self.radius[cell_idx])

        # Candidate angles: polar-biased plus open-space fallback directions
        candidates = [
            (ori + float(self.rng.normal(0.0, 0.28)), 1.18),
            (ori + np.pi + float(self.rng.normal(0.0, 0.28)), 1.18),
            (ori + 0.55 + float(self.rng.normal(0.0, 0.18)), 1.08),
            (ori - 0.55 + float(self.rng.normal(0.0, 0.18)), 1.08),
            (ori + np.pi + 0.55 + float(self.rng.normal(0.0, 0.18)), 1.08),
            (ori + np.pi - 0.55 + float(self.rng.normal(0.0, 0.18)), 1.08),
            (ori + np.pi * 0.5 + float(self.rng.normal(0.0, 0.22)), 0.92),
            (ori - np.pi * 0.5 + float(self.rng.normal(0.0, 0.22)), 0.92),
        ]
        n = self.n_cells
        if n <= 1 or (n > 400 and getattr(self, "_in_catchup", False)):
            return float(candidates[0][0] % (2.0 * np.pi))

        xs = self.x[:n]
        ys = self.y[:n]
        rs = self.radius[:n]
        alive = self.alive[:n]
        dx = xs - cx
        dy = ys - cy
        d2 = dx * dx + dy * dy
        nearby = alive & (d2 > 1e-6) & (d2 < (r * 5.5) ** 2)
        if not np.any(nearby):
            return float(candidates[0][0] % (2.0 * np.pi))

        nx_arr = xs[nearby]
        ny_arr = ys[nearby]
        nr_arr = rs[nearby]
        best_ang = candidates[0][0]
        best_score = -1e9
        for ang, polar_w in candidates:
            ca, sa = float(np.cos(ang)), float(np.sin(ang))
            # Check clearance at both mid-bud and mature-bud reach
            px1, py1 = cx + ca * (r * 1.45), cy + sa * (r * 1.45)
            px2, py2 = cx + ca * (r * 2.05), cy + sa * (r * 2.05)
            clear1 = float(np.min(np.hypot(nx_arr - px1, ny_arr - py1) - nr_arr))
            clear2 = float(np.min(np.hypot(nx_arr - px2, ny_arr - py2) - nr_arr))
            score = min(clear1, clear2) * polar_w
            if score > best_score:
                best_score = score
                best_ang = ang
        return float(best_ang % (2.0 * np.pi))

    def _generate_vacuoles(self, cell_idx: int) -> list[tuple[float, float, float]]:
        """Generate rounded internal vacuole(s) for a cell.

        Returns list of (rel_x, rel_y, rel_radius) in units of cell semi-axes.
        Mature mothers reliably show a distinct rounded vacuole (~38-52% radius);
        younger cells show a smaller vacuole or 1-2 small lobes.
        """
        n_scars = len(self._bud_scars[cell_idx]) if cell_idx < len(self._bud_scars) else 0
        r_cell = float(self.radius[cell_idx]) if cell_idx < len(self.radius) else 2.7

        # Mature mothers (scars >= 1 or larger radius): prominent single rounded vacuole
        if n_scars >= 1 or r_cell >= 2.65:
            if self.rng.random() < 0.92:
                size = float(self.rng.uniform(0.36, 0.48) + 0.014 * min(n_scars, 4))
                size = min(size, 0.50)
                max_off = max(0.04, 0.64 - size)
                dist = float(self.rng.uniform(0.04, max_off))
                angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
                return [(dist * np.cos(angle), dist * np.sin(angle), size)]

        # Smaller/younger cells: 0-2 smaller vacuoles
        if self.rng.random() < 0.78:
            size = float(self.rng.uniform(0.28, 0.40))
            dist = float(self.rng.uniform(0.05, 0.24))
            angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
            vacs = [(dist * np.cos(angle), dist * np.sin(angle), size)]
            if self.rng.random() < 0.24:
                size2 = float(self.rng.uniform(0.18, 0.25))
                ang2 = angle + np.pi + float(self.rng.uniform(-0.5, 0.5))
                vacs.append((0.30 * np.cos(ang2), 0.30 * np.sin(ang2), size2))
            return vacs
        return []

    def _generate_lipid_droplets(self) -> list[tuple[float, float]]:
        """Generate 3-8 crisp cytoplasmic granules & refractile lipid bodies."""
        n_drops = int(np.clip(self.rng.poisson(4.8), 2, 8))
        drops = []
        for _ in range(n_drops):
            angle = float(self.rng.uniform(0.0, 2.0 * np.pi))
            dist = float(self.rng.uniform(0.20, 0.68))
            drops.append((dist * np.cos(angle), dist * np.sin(angle)))
        return drops

    def _update_bud_sizes(self) -> None:
        """Set bud sizes continuously across S (0.02→0.34), G2 (0.34→0.62), M (0.62→0.82)."""
        n = self.n_cells
        div_t = max(self.division_time, 1e-6)
        for i in range(n):
            if not self.alive[i] or self.phase[i] == self.PHASE_G1:
                self.bud_size[i] = 0.0
            elif self.phase[i] == self.PHASE_S_BUD:
                dur = div_t * 0.20
                prog = float(np.clip(1.0 - self.phase_timer[i] / dur, 0.0, 1.0))
                self.bud_size[i] = 0.02 + 0.32 * prog
            elif self.phase[i] == self.PHASE_G2_BUD:
                dur = div_t * 0.20
                prog = float(np.clip(1.0 - self.phase_timer[i] / dur, 0.0, 1.0))
                self.bud_size[i] = 0.34 + 0.28 * prog
            elif self.phase[i] == self.PHASE_M_BUD:
                dur = div_t * 0.10
                prog = float(np.clip(1.0 - self.phase_timer[i] / dur, 0.0, 1.0))
                self.bud_size[i] = 0.62 + 0.20 * prog

    def _relax_overlaps(self, dt: float, max_disp: float = 0.10) -> None:
        """Smooth, gentle steric repulsion so dividing microcolonies pack naturally."""
        n = self.n_cells
        if n <= 1 or dt <= 0.0:
            return
        alive_idx = np.flatnonzero(self.alive[:n])
        m = len(alive_idx)
        if m <= 1:
            return

        xs = self.x[alive_idx]
        ys = self.y[alive_idx]
        # Effective contact radius (slightly above geometric mean so ovoid walls kiss cleanly)
        rs = self.radius[alive_idx] * (0.45 + 0.55 * self._aspect_ratio[alive_idx])

        fx = np.zeros(m, dtype=np.float64)
        fy = np.zeros(m, dtype=np.float64)
        step_gain = min(0.35, 0.18 * dt)

        if m > 256:
            # O(m log m) spatial KD-tree path for expanded multi-FOV wellplate colonies
            max_r = float(rs.max()) * 2.05
            pts = np.column_stack([xs, ys])
            tree = cKDTree(pts)
            pairs = tree.query_pairs(max_r, output_type="ndarray")
            if len(pairs) > 0:
                i_p = pairs[:, 0]
                j_p = pairs[:, 1]
                dx_p = xs[i_p] - xs[j_p]
                dy_p = ys[i_p] - ys[j_p]
                d2_p = dx_p * dx_p + dy_p * dy_p
                md_p = (rs[i_p] + rs[j_p]) * 1.02
                hit_p = (d2_p < md_p * md_p) & (d2_p > 1e-8)
                if np.any(hit_p):
                    i_p, j_p = i_p[hit_p], j_p[hit_p]
                    dist_p = np.sqrt(d2_p[hit_p])
                    ov_p = (md_p[hit_p] - dist_p) * step_gain
                    ux_p = (dx_p[hit_p] / dist_p) * ov_p
                    uy_p = (dy_p[hit_p] / dist_p) * ov_p
                    np.add.at(fx, i_p, ux_p)
                    np.add.at(fy, i_p, uy_p)
                    np.add.at(fx, j_p, -ux_p)
                    np.add.at(fy, j_p, -uy_p)
        else:
            dx = xs[:, None] - xs[None, :]
            dy = ys[:, None] - ys[None, :]
            dist2 = dx * dx + dy * dy
            min_d = (rs[:, None] + rs[None, :]) * 1.02
            min_d2 = min_d * min_d

            # Overlap pairs (excluding self)
            mask = (dist2 < min_d2) & (dist2 > 1e-8)
            if np.any(mask):
                dist = np.sqrt(np.where(mask, dist2, 1.0))
                overlap = np.where(mask, min_d - dist, 0.0)
                ux = np.where(mask, dx / dist, 0.0)
                uy = np.where(mask, dy / dist, 0.0)
                fx += np.sum(ux * overlap, axis=1) * step_gain
                fy += np.sum(uy * overlap, axis=1) * step_gain

        # Bud steric pushing: growing attached buds smoothly push neighboring cells
        # apart in crowded microcolonies so buds never intersect neighbor cells!
        b_sizes = self.bud_size[alive_idx]
        bud_local = np.flatnonzero(b_sizes > 0.06)
        if len(bud_local) > 0:
            bud_gain = min(0.42, 0.24 * dt)
            b_tree = cKDTree(np.column_stack([xs, ys])) if m > 256 else None
            max_br = float(rs.max()) * 2.5
            for loc_i in bud_local:
                ci = int(alive_idx[loc_i])
                bx, by, bud_b, bud_asp, _, _, _, _ = bud_geometry(
                    float(xs[loc_i]), float(ys[loc_i]),
                    float(self.radius[ci]), float(self._aspect_ratio[ci]),
                    float(self._orientation[ci]), float(self.bud_angle[ci]),
                    float(b_sizes[loc_i]),
                )
                br_eff = bud_b * (0.48 + 0.52 * bud_asp)
                if b_tree is not None:
                    cand = np.asarray(b_tree.query_ball_point((bx, by), max_br), dtype=np.intp)
                    cand = cand[cand != loc_i]
                    if len(cand) == 0:
                        continue
                    dbx = xs[cand] - bx
                    dby = ys[cand] - by
                    bd2 = dbx * dbx + dby * dby
                    bmin = (rs[cand] + br_eff) * 1.01
                    bmask = (bd2 < bmin * bmin) & (bd2 > 1e-8)
                    if np.any(bmask):
                        hits = cand[bmask]
                        bd = np.sqrt(bd2[bmask])
                        ov = bmin[bmask] - bd
                        ux_b = dbx[bmask] / bd
                        uy_b = dby[bmask] / bd
                        fx[hits] += ux_b * ov * bud_gain
                        fy[hits] += uy_b * ov * bud_gain
                        fx[loc_i] -= float(np.sum(ux_b * ov)) * bud_gain * 0.55
                        fy[loc_i] -= float(np.sum(uy_b * ov)) * bud_gain * 0.55
                else:
                    dbx = xs - bx
                    dby = ys - by
                    bd2 = dbx * dbx + dby * dby
                    bmin = (rs + br_eff) * 1.01
                    bmask = (bd2 < bmin * bmin) & (bd2 > 1e-8)
                    bmask[loc_i] = False
                    if np.any(bmask):
                        hits = np.flatnonzero(bmask)
                        bd = np.sqrt(bd2[hits])
                        ov = bmin[hits] - bd
                        ux_b = dbx[hits] / bd
                        uy_b = dby[hits] / bd
                        # Push neighbor outward and recoil mother gently
                        fx[hits] += ux_b * ov * bud_gain
                        fy[hits] += uy_b * ov * bud_gain
                        fx[loc_i] -= float(np.sum(ux_b * ov)) * bud_gain * 0.55
                        fy[loc_i] -= float(np.sum(uy_b * ov)) * bud_gain * 0.55

        if not np.any(fx) and not np.any(fy):
            return

        # Cap per-step displacement for silky-smooth motion (no jitter!)
        cap_d = max_disp * min(dt, 2.0)
        mag = np.hypot(fx, fy)
        scale = np.where(mag > cap_d, cap_d / np.maximum(mag, 1e-9), 1.0)
        wb = getattr(self, "_well_boundary", None)
        if wb is not None:
            nx_a = np.clip(xs + fx * scale, 6.0, self.width - 6.0)
            ny_a = np.clip(ys + fy * scale, 6.0, self.height - 6.0)
            nx_a, ny_a, _, _, _ = wb.confine_points(nx_a, ny_a, margin=8.0)
        elif self.chemostat_mode:
            pad = self._washout_margin + 4.0
            nx_a = np.clip(xs + fx * scale, -pad, self.width + pad)
            ny_a = np.clip(ys + fy * scale, -pad, self.height + pad)
        else:
            nx_a = np.clip(xs + fx * scale, 6.0, self.width - 6.0)
            ny_a = np.clip(ys + fy * scale, 6.0, self.height - 6.0)
        self.x[alive_idx] = nx_a
        self.y[alive_idx] = ny_a

    def set_well_boundary(self, boundary) -> None:
        """Attach a physical PlateSpec well boundary and confine initial yeast."""
        self._well_boundary = boundary
        if boundary is None or self.n_cells <= 0:
            return
        n = self.n_cells
        sdf, _, _ = boundary.sdf_and_normal(self.x[:n], self.y[:n])
        outside = sdf > -8.0
        if np.any(outside):
            rx, ry = boundary.sample_inside(
                self.rng, int(np.count_nonzero(outside)),
                margin=8.0, width=self.width, height=self.height,
            )
            self.x[:n][outside] = rx
            self.y[:n][outside] = ry

    # ── Drug response API ──

    def apply_drug(
        self,
        drug_name: str = "nocodazole",
        arrest_phase: int | None = None,
        death_threshold: float = 0.0,
    ):
        """Apply a drug that arrests cells at a specific phase.

        Parameters
        ----------
        drug_name : str
            Drug name: 'nocodazole' (M arrest), 'hydroxyurea' (S arrest),
            'alpha_factor' (G1 arrest), or custom name with arrest_phase.
        arrest_phase : int, optional
            Phase to arrest at (overrides drug_name default).
        death_threshold : float
            Time steps arrested before cell dies (0 = no death).
        """
        self._drug_active = True
        self._drug_name = drug_name

        phase_map = {
            "nocodazole": self.PHASE_M_BUD,
            "hydroxyurea": self.PHASE_S_BUD,
            "alpha_factor": self.PHASE_G1,
        }
        if arrest_phase is not None:
            self._drug_arrest_phase = arrest_phase
        else:
            self._drug_arrest_phase = phase_map.get(drug_name, self.PHASE_M_BUD)

        self._drug_death_threshold = float(death_threshold)
        self._arrest_time[:self.n_cells] = 0.0

    def remove_drug(self):
        """Remove drug — cells resume cycling from current phase."""
        if self._drug_arrest_phase is not None:
            for i in range(self.n_cells):
                if (
                    self.alive[i]
                    and not self._dead_cells[i]
                    and self.phase[i] == self._drug_arrest_phase
                    and self._arrest_time[i] > 0
                ):
                    remaining = self.division_time * 0.05
                    self.phase_timer[i] = max(
                        0.05, remaining + float(self.rng.normal(0.0, remaining * 0.3))
                    )

        self._drug_active = False
        self._drug_name = None
        self._drug_arrest_phase = None
        self._arrest_time[:self.n_cells] = 0.0

    # ── Temperature response ──

    def _temp_growth_factor(self) -> float:
        """Cell-cycle rate multiplier. S. cerevisiae optimal at 30°C.

        - < 8°C (incl. 4°C): 0.0 (cold arrest)
        - 8..30°C: Q10 = 2.0 rising to 1.0 at 30°C (0.5 at 20°C)
        - 30..37°C: mild heat stress (0.58 at 37°C)
        - 37..42°C: steep decline to 0.0 at 42°C (lethal heat shock >= 42°C)
        """
        temp = self._get_temperature()
        if temp < 8.0 or temp >= 42.0:
            return 0.0
        if temp <= 30.0:
            return float(2.0 ** ((temp - 30.0) / 10.0))
        if temp <= 37.0:
            return float(1.0 - 0.06 * (temp - 30.0))
        return float(max(0.0, 0.58 * (42.0 - temp) / 5.0))

    def step(self, dt: float | None = None):
        """Advance the simulation by ``dt`` time units.

        When called without arguments (e.g. from ``auto_step``), uses
        ``self.fixed_dt`` (default 1.0). Explicit ``dt`` values (such as
        ``0.2`` for smooth high-FPS budding or ``1.0``) are respected directly.
        """
        if dt is None:
            dt = self.fixed_dt if self.fixed_dt > 0 else 1.0
        dt = float(dt)

        self._time += dt
        temp = self._get_temperature()
        growth_factor = self._temp_growth_factor()
        heat_lethal = temp >= 42.0

        n_cur = self.n_cells
        for i in range(n_cur):
            if not self.alive[i] or self._dead_cells[i]:
                continue

            # Lethal heat shock above/at 42°C: arrest immediately, lose viability if sustained
            if heat_lethal:
                self._heat_stress[i] += dt * (1.0 + 0.5 * max(0.0, temp - 42.0))
                if self._heat_stress[i] >= 12.0:
                    self._dead_cells[i] = True
                    self.gfp_intensity[i] *= 0.15
                continue

            # Drug arrest
            if self._drug_active and self.phase[i] == self._drug_arrest_phase:
                self._arrest_time[i] += dt
                if (
                    self._drug_death_threshold > 0
                    and self._arrest_time[i] >= self._drug_death_threshold
                ):
                    self._dead_cells[i] = True
                    self.gfp_intensity[i] *= 0.15
                continue

            # Smooth G1 daughter growth toward mature radius
            if self.phase[i] == self.PHASE_G1 and self.radius[i] < self._target_radius[i]:
                grow_rate = (self._target_radius[i] - self.radius[i]) * min(
                    1.0, 0.18 * dt * growth_factor
                )
                self.radius[i] += grow_rate
                # Mature vacuole develops smoothly as daughter grows
                if not self._vacuoles[i] and self.radius[i] > 2.45:
                    self._vacuoles[i] = self._generate_vacuoles(i)

            self.phase_timer[i] -= dt * growth_factor

            # Advance cell cycle phase (loop handles large dt cleanly without skipping)
            guard = 0
            while self.phase_timer[i] <= 0.0 and guard < 4:
                guard += 1
                overshoot = -self.phase_timer[i]
                next_phase = self.phase[i] + 1

                # Drug blocks entry into arrest phase
                if (
                    self._drug_active
                    and next_phase == self._drug_arrest_phase
                    and self.phase[i] != self._drug_arrest_phase
                ):
                    self.phase[i] = next_phase
                    if next_phase == self.PHASE_S_BUD:
                        self.bud_angle[i] = self._choose_bud_angle(i)
                    self.phase_timer[i] = 999.0
                    break

                if self.phase[i] == self.PHASE_G1:
                    self.phase[i] = self.PHASE_S_BUD
                    self.bud_angle[i] = self._choose_bud_angle(i)
                    self.phase_timer[i] = self.division_time * 0.20 - overshoot

                elif self.phase[i] == self.PHASE_S_BUD:
                    self.phase[i] = self.PHASE_G2_BUD
                    self.phase_timer[i] = self.division_time * 0.20 - overshoot

                elif self.phase[i] == self.PHASE_G2_BUD:
                    self.phase[i] = self.PHASE_M_BUD
                    self.phase_timer[i] = self.division_time * 0.10 - overshoot

                elif self.phase[i] == self.PHASE_M_BUD:
                    # Seamless division at exact pre-scission bud coordinates!
                    self._divide(i)
                    self.phase[i] = self.PHASE_G1
                    g1_dur = max(
                        self.division_time * 0.25,
                        self.division_time * 0.50
                        + float(self.rng.normal(0.0, self.division_time * 0.08)),
                    )
                    self.phase_timer[i] = g1_dur - overshoot
                    self._bud_scars[i].append(float(self.bud_angle[i]))
                    break

        self._update_bud_sizes()
        if growth_factor > 0.0:
            self._relax_overlaps(dt * growth_factor)
            if self.chemostat_mode and not self._drug_active:
                self._apply_chemostat_outflow(dt * growth_factor)

        self._accumulate_z_drift(dt)
        self._dirty = True

    def fast_forward(self, lag: float) -> None:
        """Bounded-cost catch-up for budding yeast microcolonies."""
        lag = float(lag)
        if lag <= 0.0:
            return
        prev = getattr(self, "_in_catchup", False)
        self._in_catchup = True
        try:
            n_steps = min(15, max(1, int(np.ceil(lag / 8.0))))
            step_dt = min(lag / n_steps, 12.0)
            t_start = self._time
            for _ in range(n_steps):
                self.step(step_dt)
            self._time = t_start + lag
        finally:
            self._in_catchup = prev

    def step_autonomous(self, dt: float | None = None):
        """Background dynamics — same as step."""
        self.step(dt)

    def _compact_cells(self, keep_mask: np.ndarray) -> None:
        """Compact active per-cell arrays & organelle lists after peripheral washout."""
        n = self.n_cells
        if len(keep_mask) != n:
            return
        n_keep = int(np.count_nonzero(keep_mask))
        n_drop = n - n_keep
        if n_drop <= 0:
            return

        keep_idx = np.flatnonzero(keep_mask)
        arr_names = (
            "x", "y", "radius", "_target_radius", "alive", "phase",
            "phase_timer", "bud_angle", "bud_size", "gfp_intensity",
            "_phase_contrast", "_arrest_time", "_heat_stress", "_dead_cells",
            "_aspect_ratio", "_orientation", "_oval_taper", "_wobble_amp",
            "_wobble_phase", "_z_offset", "_cfw_asym_angle",
        )
        for name in arr_names:
            arr = getattr(self, name)
            arr[:n_keep] = arr[keep_idx]
            if name in ("alive", "_dead_cells"):
                arr[n_keep:n] = False
            elif name == "phase":
                arr[n_keep:n] = self.PHASE_G1
            elif name == "bud_size":
                arr[n_keep:n] = 0.0

        self._bud_scars = [self._bud_scars[int(i)] for i in keep_idx]
        self._vacuoles = [self._vacuoles[int(i)] for i in keep_idx]
        self._lipid_droplets = [self._lipid_droplets[int(i)] for i in keep_idx]
        self.n_cells = n_keep
        self._total_washed_out += n_drop

    def _apply_chemostat_outflow(self, dt_eff: float) -> None:
        """Open-boundary microfluidic washout maintaining steady budding density."""
        n = self.n_cells
        if n <= 0:
            return
        xs = self.x[:n]
        ys = self.y[:n]
        alive_m = self.alive[:n]
        n_alive = int(alive_m.sum())
        if n_alive == 0:
            return

        wb = getattr(self, "_well_boundary", None)
        wash = np.zeros(n, dtype=bool)
        target = float(self._chemostat_target)

        if wb is None:
            # 1. Cells pushed beyond outer world margin wash out into flow channel
            m = self._washout_margin
            out = alive_m & (
                (xs < -m) | (xs > self.width + m)
                | (ys < -m) | (ys > self.height + m)
            )
            wash |= out

            # 2. Above chemostat target, microfluidic laminar media flow sweeps out:
            #    (a) cells drifting across the open outer world boundary, and
            #    (b) excess cells pushed out of over-packed microcolony margins into
            #        the overhead laminar flow (as in a microfluidic monolayer trap),
            # preserving crisp non-overlapping colonies across the entire 10x & 100x FOV!
            if n_alive > target:
                excess = (n_alive - target) / max(target, 1.0)
                cx_w, cy_w = self.width * 0.5, self.height * 0.5
                dx = xs - cx_w
                dy = ys - cy_w
                dist = np.hypot(dx, dy)
                d_edge = np.minimum(
                    np.minimum(xs, self.width - xs),
                    np.minimum(ys, self.height - ys),
                )
                periph_band = 0.16 * min(self.width, self.height)
                in_band = alive_m & (~wash) & (d_edge < periph_band)
                if np.any(in_band):
                    b_idx = np.flatnonzero(in_band)
                    inv_d = 1.0 / np.maximum(dist[b_idx], 1e-4)
                    band_w = 1.0 - np.clip(d_edge[b_idx] / periph_band, 0.0, 1.0)
                    drift = np.minimum(4.0, (0.7 + 2.8 * excess) * band_w * max(dt_eff, 0.25))
                    self.x[b_idx] += dx[b_idx] * inv_d * drift
                    self.y[b_idx] += dy[b_idx] * inv_d * drift
                    exited = (
                        (self.x[b_idx] < 2.0) | (self.x[b_idx] > self.width - 2.0)
                        | (self.y[b_idx] < 2.0) | (self.y[b_idx] > self.height - 2.0)
                    )
                    wash[b_idx[exited]] = True

                # Microfluidic monolayer-trap washout: preferentially lift off excess
                # cells from the most crowded colonies (highest local neighbor count)
                # or near the outer border so neither the center nor edges pile up!
                rem_idx = np.flatnonzero(alive_m & ~wash)
                rem_alive = len(rem_idx)
                if rem_alive > target * 1.03:
                    pts = np.column_stack([self.x[rem_idx], self.y[rem_idx]])
                    tree = cKDTree(pts)
                    nbrs = tree.query_ball_point(pts, r=11.0, return_length=True) - 1
                    # Preserve authentic 15-35 cell microcolonies in the central 100x FOV;
                    # preferentially wash out outer-margin cells and only shed excess G1
                    # daughters from truly over-jammed cores (nbrs > 11).
                    is_g1 = (self.phase[rem_idx] == self.PHASE_G1).astype(np.float64)
                    edge_bias = np.clip(1.0 - d_edge[rem_idx] / (0.28 * min(self.width, self.height)), 0.0, 1.0)
                    score = (
                        np.maximum(0.0, nbrs.astype(np.float64) - 11.0) * 1.6
                        + 6.0 * edge_bias
                        + 0.8 * is_g1
                        + self.rng.uniform(0.0, 1.0, rem_alive)
                    )
                    order = rem_idx[np.argsort(-score)]
                    n_need = min(len(order) // 3, max(1, int(np.ceil((rem_alive - target) * 0.45))))
                    wash[order[:n_need]] = True
        else:
            # Physical wellplate confinement: keep all cells inside well SDF and
            # gently dilute only peripheral cells near the well wall above 88% cap
            well_cap = int(round(self.max_cells * 0.88))
            if n_alive > well_cap:
                alive_idx = np.flatnonzero(alive_m)
                sdf, _, _ = wb.sdf_and_normal(xs[alive_idx], ys[alive_idx])
                order = alive_idx[np.argsort(-sdf)]
                n_drop = min(len(order) // 4, max(1, n_alive - well_cap))
                wash[order[:n_drop]] = True

        if np.any(wash):
            self._compact_cells(~wash)

    def _divide(self, mother_idx: int) -> None:
        """Create a daughter cell seamlessly at the exact pre-scission bud geometry."""
        if self.n_cells >= self.max_cells:
            return
        self._total_divisions += 1

        mx = float(self.x[mother_idx])
        my = float(self.y[mother_idx])
        mr = float(self.radius[mother_idx])
        masp = float(self._aspect_ratio[mother_idx])
        mori = float(self._orientation[mother_idx])
        bang = float(self.bud_angle[mother_idx])

        # Compute exact pre-scission bud location, radius, aspect, orientation (bud_size=0.82)
        bx, by, bud_b, bud_asp, bud_ori, _, _, _ = bud_geometry(
            mx, my, mr, masp, mori, bang, 0.82
        )
        daughter_x = float(np.clip(bx, 6.0, self.width - 6.0))
        daughter_y = float(np.clip(by, 6.0, self.height - 6.0))
        wb = getattr(self, "_well_boundary", None)
        if wb is not None:
            dx_c, dy_c, _, _, _ = wb.confine_points(daughter_x, daughter_y, margin=8.0)
            daughter_x, daughter_y = float(dx_c), float(dy_c)

        if self.n_cells >= len(self.x):
            self._grow_arrays()

        idx = self.n_cells
        self.x[idx] = daughter_x
        self.y[idx] = daughter_y
        # Exact visual match to pre-scission bud — zero size/position pop!
        self.radius[idx] = float(np.clip(bud_b, 1.75, 3.1))
        self._target_radius[idx] = max(
            self.radius[idx] + 0.15,
            float(np.clip(self.rng.normal(2.90, 0.24), 2.45, 3.50)),
        )
        self.alive[idx] = True
        self.phase[idx] = self.PHASE_G1
        self.phase_timer[idx] = max(
            self.division_time * 0.30,
            self.division_time * 0.55
            + float(self.rng.normal(0.0, self.division_time * 0.08)),
        )
        self.bud_angle[idx] = float((bud_ori + self.rng.normal(0.0, 0.35)) % (2.0 * np.pi))
        self.bud_size[idx] = 0.0
        # Inherit mother GFP expression smoothly (small clonal fluctuation)
        self.gfp_intensity[idx] = float(
            np.clip(
                self.gfp_intensity[mother_idx] * self.rng.normal(0.98, 0.06),
                70.0,
                245.0,
            )
        )
        self._bud_scars.append([])  # fresh daughter — no bud scars yet
        self._aspect_ratio[idx] = float(np.clip(bud_asp, 1.05, 1.32))
        self._orientation[idx] = float(bud_ori % np.pi)
        self._oval_taper[idx] = float(self.rng.uniform(-0.08, 0.08))
        self._wobble_amp[idx] = float(self.rng.uniform(0.014, 0.030))
        self._wobble_phase[idx] = float(self.rng.uniform(0.0, 2.0 * np.pi))
        self._z_offset[idx] = float(np.clip(self._z_offset[mother_idx] + self.rng.normal(0.0, 0.08), -0.58, 0.58))
        self._cfw_asym_angle[idx] = float(self.rng.uniform(0.0, 2.0 * np.pi))
        # Inherit nascent vacuole matching pre-scission bud vacuole (no visual pop!)
        self._vacuoles.append([(0.08, 0.0, 0.36)])
        self._lipid_droplets.append(self._generate_lipid_droplets())
        self._phase_contrast[idx] = float(
            np.clip(self._phase_contrast[mother_idx] * 0.90, 0.55, 0.95)
        )
        self._arrest_time[idx] = 0.0
        self._heat_stress[idx] = 0.0
        self._dead_cells[idx] = False
        self.n_cells += 1

    def _grow_arrays(self) -> None:
        """Double capacity of all per-cell arrays."""
        n = len(self.x)
        self.x = np.concatenate([self.x, np.zeros(n)])
        self.y = np.concatenate([self.y, np.zeros(n)])
        self.radius = np.concatenate([self.radius, np.full(n, 2.5)])
        self._target_radius = np.concatenate([self._target_radius, np.full(n, 2.8)])
        self.alive = np.concatenate([self.alive, np.zeros(n, dtype=bool)])
        self.phase = np.concatenate([self.phase, np.zeros(n, dtype=int)])
        self.phase_timer = np.concatenate([self.phase_timer, np.zeros(n)])
        self.bud_angle = np.concatenate([self.bud_angle, np.zeros(n)])
        self.bud_size = np.concatenate([self.bud_size, np.zeros(n)])
        self.gfp_intensity = np.concatenate([self.gfp_intensity, np.full(n, 165.0)])
        self._phase_contrast = np.concatenate([self._phase_contrast, np.full(n, 0.80)])
        self._arrest_time = np.concatenate([self._arrest_time, np.zeros(n)])
        self._heat_stress = np.concatenate([self._heat_stress, np.zeros(n)])
        self._dead_cells = np.concatenate([self._dead_cells, np.zeros(n, dtype=bool)])
        self._aspect_ratio = np.concatenate([self._aspect_ratio, np.full(n, 1.18)])
        self._orientation = np.concatenate([self._orientation, np.zeros(n)])
        self._oval_taper = np.concatenate([self._oval_taper, np.zeros(n)])
        self._wobble_amp = np.concatenate([self._wobble_amp, np.full(n, 0.02)])
        self._wobble_phase = np.concatenate([self._wobble_phase, np.zeros(n)])
        self._z_offset = np.concatenate([self._z_offset, np.zeros(n)])
        self._cfw_asym_angle = np.concatenate([self._cfw_asym_angle, np.zeros(n)])

    # ── Viewport geometry & fast rendering ──

    def _viewport_world_bounds(self) -> tuple[float, float, float]:
        """Return (x0_world, y0_world, fov_world) matching SimBase._crop_fov."""
        vb = self._viewport_bounds(clamp=True)
        return vb.x0, vb.y0, vb.fov_world

    def _render_transmitted_fields(self):
        """Return viewport-space physical OpticalPathField for unified condenser optics."""
        x0, y0, fov = self._viewport_world_bounds()
        return self._renderer.render_transmitted_fields(
            self, x0, y0, fov, self.viewport_height, self.viewport_width
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field without sCMOS read noise."""
        return self._render_viewport(mode_id).astype(np.float32, copy=False)

    def _render_viewport(self, mode: int) -> np.ndarray:
        """Render the current camera viewport directly at output resolution (float32)."""
        x0, y0, fov = self._viewport_world_bounds()
        h, w = self.viewport_height, self.viewport_width
        if mode == 1:
            return self._renderer.render_calcofluor(self, x0, y0, fov, h, w)
        if mode == 2:
            return self._renderer.render_gfp(self, x0, y0, fov, h, w)
        return self._renderer.render_phase_contrast(self, x0, y0, fov, h, w)

    def _apply_defocus_float(self, img: np.ndarray) -> np.ndarray:
        """Apply realistic Z-focus Gaussian defocus blur using pyramid blur."""
        dz = abs(float(self.focal_plane) - float(self.tissue_z))
        dof = self._dof_table.get(self.current_objectiv, self._dof)
        half_dof = dof / 2.0
        if dz <= half_dof:
            return img
        sigma = min(
            (dz - half_dof) * self._blur_scale_table.get(self.current_objectiv, 0.5),
            30.0,
        )
        if sigma < 0.25:
            return img
        return fast_blur(img, sigma)

    def _apply_exposure(
        self, viewport: np.ndarray, exposure: float, intensity: float
    ) -> np.ndarray:
        """Linear (exposure / 50.0) * intensity scaling + realistic sCMOS noise.

        - ``intensity == 0`` or ``exposure <= 0`` produces a clean dark frame.
        - Otherwise scales signal linearly by ``(exposure / 50.0) * intensity``
          and adds signal-dependent shot noise + sCMOS read noise.
        """
        gain = max(0.0, (float(exposure) / 50.0) * float(intensity))
        if gain <= 0.0:
            return np.zeros(viewport.shape[:2], dtype=np.uint8)

        f = viewport.astype(np.float32) * gain

        # Fast realistic sCMOS noise (read noise + photon shot noise)
        if self.mode == 0:
            read_std = 0.85
            photon_k = 0.14
            offset = 0.0
        else:
            read_std = 1.55
            photon_k = 0.25
            # Authentic dark-level pedestal on fluorescence detector (never flat 0)
            offset = 3.0 * min(1.0, gain)

        f += offset
        noise = self._noise_rng.standard_normal(f.shape, dtype=np.float32)
        f += noise * (read_std + photon_k * np.sqrt(np.maximum(f, 0.0)))
        if self.mode > 0:
            # Gentle highlight shoulder above 232 prevents flat 255 septum blowouts
            over = np.maximum(f - np.float32(232.0), np.float32(0.0))
            f = np.minimum(f, np.float32(232.0)) + np.float32(19.0) * (
                np.float32(1.0) - np.exp(-over / np.float32(28.0))
            )
        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    def snap_frame(
        self, mask=None, exposure: float = 50.0, intensity: float = 1.0, **kwargs
    ) -> np.ndarray:
        """Fast viewport-space snap pipeline preserving all SimBase device hooks."""
        self._update_mode()
        self._update_objectif()
        if mask is not None:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1
        self._current_exposure = exposure

        modular_out = self._try_modular_snap(exposure, intensity)
        if modular_out is not None:
            return modular_out

        # Fast-path viewport rendering for native modes 0, 1, 2
        if self.mode in (0, 1, 2):
            viewport_f = self._render_viewport(self.mode)
            viewport_f = self._apply_defocus_float(viewport_f)
            viewport = np.clip(viewport_f, 0.0, 255.0).astype(np.uint8)
        elif self.mode in self._extra_channels:
            extra_img = self._extra_channels[self.mode].get("image")
            if extra_img is not None:
                viewport = self._crop_fov(extra_img)
            else:
                viewport = np.clip(self._render_viewport(0), 0.0, 255.0).astype(np.uint8)
            viewport = self._apply_defocus(viewport)
        else:
            viewport_f = self._render_viewport(0)
            viewport_f = self._apply_defocus_float(viewport_f)
            viewport = np.clip(viewport_f, 0.0, 255.0).astype(np.uint8)

        # Standard SimBase optical device hooks (zero-cost when inactive)
        viewport = self._apply_off_axis_lateral_shift(viewport)
        viewport = self._apply_sample_rotation(viewport)
        viewport = self._apply_lightsheet_envelope(viewport)
        viewport = self._apply_sim_pattern(viewport)
        viewport = self._apply_pipeline(viewport, exposure)
        viewport = self._apply_exposure(viewport, exposure, intensity)
        return self._finalize_output(viewport)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Fallback full-world render (satisfies SimBase ABC if invoked directly)."""
        if mode in self._extra_channels:
            return self._extra_channels[mode].get("image", self._render_for_mode(0))
        h, w = self._ih, self._iw
        if mode == 1:
            buf = self._renderer.render_calcofluor(self, 0.0, 0.0, float(self.width), h, w)
        elif mode == 2:
            buf = self._renderer.render_gfp(self, 0.0, 0.0, float(self.width), h, w)
        else:
            buf = self._renderer.render_phase_contrast(self, 0.0, 0.0, float(self.width), h, w)
        return np.clip(buf, 0.0, 255.0).astype(np.uint8)

    # ── Ground truth ──

    def get_ground_truth(self) -> dict:
        """Return ground truth for budding-index, colony-counting, and drug-assay grading."""
        alive_mask = self.alive[:self.n_cells]
        n_alive = int(alive_mask.sum())

        budding = sum(
            1
            for i in range(self.n_cells)
            if self.alive[i] and not self._dead_cells[i] and self.phase[i] > 0
        )
        n_live = sum(
            1
            for i in range(self.n_cells)
            if self.alive[i] and not self._dead_cells[i]
        )
        bud_index = budding / n_live if n_live > 0 else 0.0

        n_dead = int(self._dead_cells[:self.n_cells].sum())

        phase_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        for i in range(self.n_cells):
            if self.alive[i] and not self._dead_cells[i]:
                phase_counts[int(self.phase[i])] += 1

        n_arrested = 0
        if self._drug_active and self._drug_arrest_phase is not None:
            n_arrested = sum(
                1
                for i in range(self.n_cells)
                if self.alive[i]
                and not self._dead_cells[i]
                and self.phase[i] == self._drug_arrest_phase
                and self._arrest_time[i] > 0
            )

        scar_counts = [
            len(self._bud_scars[i]) for i in range(self.n_cells) if self.alive[i]
        ]
        mean_scars = float(np.mean(scar_counts)) if scar_counts else 0.0
        max_scars = max(scar_counts) if scar_counts else 0

        gt = {
            "n_cells": n_alive,
            "n_live": n_live,
            "n_dead": n_dead,
            "n_budding": budding,
            "bud_index": round(bud_index, 3),
            "phase_distribution": {
                "G1": phase_counts[0],
                "S": phase_counts[1],
                "G2": phase_counts[2],
                "M": phase_counts[3],
            },
            "mean_bud_scars": round(mean_scars, 1),
            "max_bud_scars": int(max_scars),
            "total_divisions": int(self._total_divisions),
            "total_washed_out": int(self._total_washed_out),
            "chemostat_mode": bool(self.chemostat_mode),
            "time": round(self._time, 2),
            "positions": [
                (float(self.x[i]), float(self.y[i]))
                for i in range(self.n_cells)
                if self.alive[i]
            ],
        }

        if self._drug_active:
            gt["drug"] = self._drug_name
            gt["arrest_phase"] = self._drug_arrest_phase
            gt["n_arrested"] = n_arrested

        return gt

    def add_channel(
        self,
        channel_id: int,
        name: str,
        filter_label: str,
        led_label: str,
        image: np.ndarray = None,
    ):
        """Register an extra imaging channel."""
        self._extra_channels[channel_id] = {
            "name": name,
            "filter": filter_label,
            "led": led_label,
            "image": image,
        }
