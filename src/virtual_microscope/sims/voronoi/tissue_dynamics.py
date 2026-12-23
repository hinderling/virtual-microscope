"""
Tissue Dynamics — Cell migration, division, and wound healing.

Extends VoronoiSim with temporal evolution:
  - Wound creation (rectangular or circular cell removal)
  - Edge migration (cells near wound move toward gap)
  - Random motility (Brownian-like cell movement)
  - Cell division (probabilistic, area-dependent)
  - Apoptosis (probabilistic cell death)

Key design: Move centroids → recompute Voronoi → re-render.
For N=200 cells, recomputation takes ~1ms. Acceptable for 10-50 frames.

Usage:
    from tissue_dynamics import DynamicVoronoiSim

    sim = DynamicVoronoiSim(width=1024, height=1024, n_cells=200, ...)
    sim.create_wound(shape="rectangle", center=(512, 512), size=(200, 1024))

    for t in range(20):
        sim.step(dt=1.0)
        # snap_frame() will use updated tissue
"""

import numpy as np
import cv2
from scipy.spatial import ConvexHull, QhullError, cKDTree
from virtual_microscope.sims.voronoi.voronoi import VoronoiSim, _clip_polygon_to_box


class _PowerVoronoi:
    """Lightweight Voronoi-compatible view of a 2D Laguerre / Power diagram."""

    __slots__ = ("vertices", "regions", "point_region", "ridge_points", "ridge_vertices")

    def __init__(self, vertices, regions, point_region, ridge_points, ridge_vertices):
        self.vertices = vertices
        self.regions = regions
        self.point_region = point_region
        self.ridge_points = ridge_points
        self.ridge_vertices = ridge_vertices


def _poly_area(poly: np.ndarray) -> float:
    """Unsigned area of a 2D polygon via shoelace formula."""
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    c = float((x[:-1] * y[1:] - x[1:] * y[:-1]).sum()) + float(x[-1] * y[0] - x[0] * y[-1])
    return 0.5 * abs(c)


def _compute_power_diagram_2d(
    pts: np.ndarray,
    weights: np.ndarray,
    region_indices: np.ndarray,
    n_cell_sites: int,
    orig_cell_ids: np.ndarray | None = None,
    n_orig_cells: int | None = None,
) -> tuple[_PowerVoronoi, dict[int, list[int]]]:
    """Compute exact 2D Laguerre (Power) diagram via 3D lower convex hull.

    Minimizes ``||x - p_i||^2 - w_i`` over all sites ``i``. When all weights
    are 0 this is mathematically identical to ``scipy.spatial.Voronoi``.
    Lowering a phantom's weight ``w_m < 0`` shrinks its power cell continuously
    to zero area so removing it causes zero discontinuity to any neighbor.

    Args:
        pts: (M, 2) array of site coordinates (cells first, then phantoms/mirrors).
        weights: (M,) scalar site weights (<= 0 for shrinking phantoms, 0 for cells).
        region_indices: 1D array of site indices whose CCW polygon vertex lists
            should be built (typically alive cells + primary wound phantoms).
        n_cell_sites: Number of leading cell sites (ridges emitted for pairs
            with both endpoints < ``n_cell_sites``).
        orig_cell_ids: Optional length-``n_cell_sites`` mapping from local site
            index to original cell index in ``0..n_orig_cells-1``.
        n_orig_cells: Total original cell count when ``orig_cell_ids`` is given.

    Returns:
        (power_vor, site_regions) where ``power_vor`` exposes the same
        ``vertices/regions/point_region/ridge_points/ridge_vertices`` interface
        as ``scipy.spatial.Voronoi`` (indexed in original cell space) and
        ``site_regions`` maps each requested local site index in
        ``region_indices`` to its vertex-index list (empty if 0-area).
    """
    pts = np.asarray(pts, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    m = len(pts)

    mean_xy = pts.mean(axis=0)
    centered = pts - mean_xy
    scale = float(max(np.abs(centered).max(), 1.0))
    inv_s = 1.0 / scale
    u = centered[:, 0] * inv_s
    v = centered[:, 1] * inv_s
    z = u * u + v * v - w * (inv_s * inv_s)

    lifted = np.column_stack([u, v, z])
    try:
        hull = ConvexHull(lifted)
    except QhullError:
        # Deterministic micro-perturbation on exact co-planar degeneracy
        eps = 1e-11 * (np.arange(m, dtype=np.float64) + 1.0) / max(m, 1)
        lifted[:, 2] += eps
        hull = ConvexHull(lifted)

    lower_facets = np.flatnonzero(hull.equations[:, 2] < -1e-9)
    n_verts = len(lower_facets)
    if n_verts == 0:
        n_pr = n_orig_cells if n_orig_cells is not None else m
        empty_vor = _PowerVoronoi(
            np.empty((0, 2), dtype=np.float64),
            [[]],
            np.zeros(n_pr, dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            [],
        )
        return empty_vor, {int(idx): [] for idx in region_indices}

    facet_to_vert = np.full(len(hull.equations), -1, dtype=np.int32)
    facet_to_vert[lower_facets] = np.arange(n_verts, dtype=np.int32)

    eq = hull.equations[lower_facets]
    inv_2c = -0.5 * scale / eq[:, 2]
    vertices = np.column_stack([
        mean_xy[0] + eq[:, 0] * inv_2c,
        mean_xy[1] + eq[:, 1] * inv_2c,
    ])

    simplices = hull.simplices[lower_facets]
    neighbors = hull.neighbors[lower_facets]

    want_mask = np.zeros(m, dtype=bool)
    want_mask[region_indices] = True
    site_verts: dict[int, list[int]] = {int(idx): [] for idx in region_indices}
    site_unbounded: dict[int, bool] = {int(idx): False for idx in region_indices}

    ridge_pts_list = []
    ridge_verts_list = []

    # Map lower-hull facets -> site vertex lists & cell-cell ridges
    simplices_list = simplices.tolist()
    neighbors_list = neighbors.tolist()
    ftv_list = facet_to_vert.tolist()
    want_list = want_mask.tolist()
    orig_list = orig_cell_ids.tolist() if orig_cell_ids is not None else None

    for v_idx in range(n_verts):
        s0, s1, s2 = simplices_list[v_idx]
        if want_list[s0]:
            site_verts[s0].append(v_idx)
        if want_list[s1]:
            site_verts[s1].append(v_idx)
        if want_list[s2]:
            site_verts[s2].append(v_idx)

        n0, n1, n2 = neighbors_list[v_idx]
        # Edge opposite k=0:(s1,s2), k=1:(s2,s0), k=2:(s0,s1)
        for pa, pb, nf in ((s1, s2, n0), (s2, s0, n1), (s0, s1, n2)):
            nv = ftv_list[nf] if nf >= 0 else -1
            if nv < 0:
                if want_list[pa]:
                    site_unbounded[pa] = True
                if want_list[pb]:
                    site_unbounded[pb] = True
                if pa < n_cell_sites and pb < n_cell_sites:
                    oa = orig_list[pa] if orig_list is not None else pa
                    ob = orig_list[pb] if orig_list is not None else pb
                    ridge_pts_list.append((oa, ob))
                    ridge_verts_list.append([-1, v_idx])
            elif v_idx < nv and pa < n_cell_sites and pb < n_cell_sites:
                oa = orig_list[pa] if orig_list is not None else pa
                ob = orig_list[pb] if orig_list is not None else pb
                ridge_pts_list.append((oa, ob))
                ridge_verts_list.append([v_idx, nv])

    # Sort each requested convex power cell CCW around its vertex mean
    site_regions: dict[int, list[int]] = {}
    for idx_np in region_indices:
        idx = int(idx_np)
        vs = site_verts[idx]
        if not vs:
            site_regions[idx] = []
        elif site_unbounded[idx]:
            site_regions[idx] = [-1] + vs
        elif len(vs) >= 3:
            pts_v = vertices[vs]
            cx = float(pts_v[:, 0].mean())
            cy = float(pts_v[:, 1].mean())
            ang = np.arctan2(pts_v[:, 1] - cy, pts_v[:, 0] - cx)
            order = np.argsort(ang)
            site_regions[idx] = [vs[j] for j in order]
        else:
            site_regions[idx] = vs

    n_pr = n_orig_cells if n_orig_cells is not None else n_cell_sites
    regions: list[list[int]] = [[]]
    point_region = np.zeros(n_pr, dtype=np.int32)
    for local_i in range(n_cell_sites):
        reg = site_regions.get(local_i, [])
        if reg:
            regions.append(reg)
            oid = int(orig_cell_ids[local_i]) if orig_cell_ids is not None else local_i
            point_region[oid] = len(regions) - 1

    ridge_points = (
        np.array(ridge_pts_list, dtype=np.int32)
        if ridge_pts_list
        else np.empty((0, 2), dtype=np.int32)
    )
    return _PowerVoronoi(vertices, regions, point_region, ridge_points, ridge_verts_list), site_regions


# Electrode label → unit migration vector (toward cathode)
_ELECTRODE_VECTORS = {
    "+X": np.array([1.0, 0.0]),
    "-X": np.array([-1.0, 0.0]),
    "+Y": np.array([0.0, 1.0]),
    "-Y": np.array([0.0, -1.0]),
}


def _electrode_label_to_vector(label: str) -> list:
    """Convert Electrode device label to [dx, dy] unit vector, or [0,0] if Off."""
    v = _ELECTRODE_VECTORS.get(label, np.zeros(2))
    return v.tolist()


class DynamicVoronoiSim(VoronoiSim):
    """VoronoiSim with temporal dynamics (wound healing, migration, division)."""

    continuous = True

    def __init__(
        self,
        migration_speed: float = 2.0,
        random_motility: float = 0.5,
        division_rate: float = 0.0,
        apoptosis_rate: float = 0.0,
        **kwargs,
    ):
        """
        Args:
            migration_speed: Speed of directed migration toward wound (px/step)
            random_motility: Random walk magnitude (px/step)
            division_rate: Probability of division per cell per step
            apoptosis_rate: Probability of death per cell per step
            **kwargs: Passed to VoronoiSim.__init__
        """
        super().__init__(**kwargs)

        self.migration_speed = migration_speed
        self.random_motility = random_motility
        self.division_rate = division_rate
        self.apoptosis_rate = apoptosis_rate

        # Cell state
        self.alive = np.ones(self.n_cells, dtype=bool)
        self.velocities = np.zeros((self.n_cells, 2))
        # Temporally correlated Ornstein-Uhlenbeck motility velocities (eliminates
        # frame-to-frame white-noise cell jitter while preserving smooth migration).
        self._motility_vel = np.zeros((self.n_cells, 2), dtype=float)
        self._motility_initialized = False
        self._galvano_lat_vel = np.zeros(self.n_cells, dtype=float)
        self.frame_count = 0
        self._time = 0.0  # bookkept simulation time (sec); read by Camera.SimTime

        # Apoptosis state: tracks dying cells through visible morphological stages
        # 0 = healthy, 1+ = apoptosis stage (higher = further along)
        self.apoptosis_stage = np.zeros(self.n_cells, dtype=int)
        self.apoptosis_max_stage = 4  # stages before cell becomes ghost
        # Shrinkage factor per stage (1.0 = full size, 0.0 = vanished)
        self._apoptosis_shrink = np.array([1.0, 0.85, 0.65, 0.45, 0.0])

        # Fluorescence dynamics: per-cell intensity change over time
        # Each entry is a callable(cell_idx, time_step) -> new_intensity or None
        self._nuc_dynamics = None   # function(idx, t) -> float or None
        self._mem_dynamics = None   # function(idx, t) -> float or None

        # Wound state
        self.wound_region = None  # (shape, center, size) or None
        self._wound_mask = None   # bool array [height, width]
        self._wound_phantoms = None  # persistent smoothly yielding phantom seeds
        self._wound_phantom_weights = None  # Laguerre power-diagram weights (<= 0)
        self._wound_phantom_spacing = None

        # Auto-step mode: advance dynamics automatically on snap_frame()
        self.auto_step = False         # enable auto-advancing
        self.auto_step_dt = 1.0        # timestep per advance
        self.snaps_per_step = 1        # snap calls between each step
        self._snap_counter = 0         # internal counter

        # SLM optogenetic stimulation: illuminated cells migrate faster
        self._stim_mask = None         # bool array [height, width] from SLM
        self.stim_speed_multiplier = 2.0  # how much faster stimulated cells move

        # Optogenetic gene induction: SLM illumination drives expression
        self._gene_induction_enabled = False
        self._gene_induction_rate = 0.0    # expression increase per step under SLM
        self._gene_induction_max = 1.0     # max expression level (0-1)
        self._gene_decay_rate = 0.0        # passive expression decay per step
        self._gene_expression = np.zeros(self.n_cells, dtype=float)  # per-cell
        self._gene_baseline = None         # baseline intensities before induction
        self._cumulative_illumination = np.zeros(self.n_cells, dtype=float)

        # Ghost weight for wound healing: each ghost starts at weight 1.0
        # (full cell-sized gap). Weight decays over time, displacing the
        # ghost centroid toward its nearest alive neighbor. When weight → 0,
        # the ghost is removed entirely and the alive neighbor's Voronoi
        # polygon expands naturally. No new tiny cells are created.
        self._ghost_weight = np.ones(self.n_cells, dtype=float)

        self.exclude_ghosts_from_voronoi = False

        # Default modality profiles for the entire DynamicVoronoiSim
        # family (voronoi-itself, fucci, fish, lipid_droplet,
        # stress_granule, wound_healing). Subclasses can
        # override by re-calling _register_modality_profiles() with
        # biology-specific channel allow-lists. Default keeps the
        # asymmetric scout/confocal/sted set; STED locks to mScarlet3
        # (membrane channel) since most voronoi-family backends mark
        # the punctate / sub-cellular target on that channel.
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
                "channels_allowed": ["mScarlet3(569/592)"],
            },
        })

        # Homeostatic mode: balanced division + apoptosis to maintain
        # a target cell count indefinitely. When enabled, the tissue
        # sustains interesting dynamics without growing or shrinking.
        self.homeostatic = False
        self.target_cells = self.n_cells  # target = initial count
        self._homeostatic_base_div = 0.005  # base division rate when homeostatic
        self._homeostatic_base_apo = 0.005  # base apoptosis rate when homeostatic

        # Nuclear translocation: drug-induced protein shuttling (e.g. NF-kB)
        self._transloc_enabled = False
        self._transloc_nuc_fraction = np.full(self.n_cells, 0.2)  # 20% nuclear at rest
        self._transloc_import_rate = 0.08   # nuclear import rate under drug
        self._transloc_export_rate = 0.03   # nuclear export rate (baseline re-export)
        self._transloc_baseline = 0.2       # resting nuclear fraction
        self._transloc_drug_active = False   # set by Perfusion device or manual flag
        self._transloc_total_reporter = np.ones(self.n_cells)  # total GFP per cell
        self._transloc_mode_id = None       # mode_id of extra GFP channel

        # Z-drift: tissue slowly moves out of focus during timelapse
        # Simulates thermal drift, mechanical relaxation, etc.
        self.z_drift_rate = 0.0    # µm/s (positive = tissue drifts up)
        self.z_drift_noise = 0.0   # σ of z-jitter (µm·s⁻½, Brownian)
        self._initial_tissue_z = self.tissue_z  # store for drift measurement

        # Extension hooks: subclasses register callbacks for modular features
        self._step_hooks: list = []       # called after core dynamics in step()
        self._render_hooks: dict = {}     # mode_id → render callable
        self._divide_hooks: list = []     # called in _divide_append_one(parent_idx)
        self._transloc_dirty: bool = True
        self._render_hooks_dirty: set[int] = set()

    # ---- Fluorescence dynamics ----

    def set_fluorescence_dynamics(self, channel: str, fn):
        """Set a function that updates per-cell fluorescence each step.

        Args:
            channel: "nucleus" or "membrane"
            fn: Callable(cell_idx: int, time_step: int) -> float or None
                Returns new intensity (0-1) or None to leave unchanged.
                Called for every alive cell at each step().
        """
        if channel == "nucleus":
            self._nuc_dynamics = fn
        elif channel == "membrane":
            self._mem_dynamics = fn

    def _apply_fluorescence_dynamics(self):
        """Update fluorescence intensities based on dynamics functions."""
        if self._nuc_dynamics is not None:
            for i in range(self.n_cells):
                if not self.alive[i]:
                    continue
                val = self._nuc_dynamics(i, self.frame_count)
                if val is not None:
                    self.nucleus_intensity[i] = np.clip(val, 0.0, 1.0)

        if self._mem_dynamics is not None:
            for i in range(self.n_cells):
                if not self.alive[i]:
                    continue
                val = self._mem_dynamics(i, self.frame_count)
                if val is not None:
                    self.membrane_intensity[i] = np.clip(val, 0.0, 1.0)

    # ---- Optogenetic gene induction ----

    def enable_gene_induction(self, rate: float = 0.05, max_expression: float = 1.0,
                              decay_rate: float = 0.01):
        """Enable SLM-driven optogenetic gene induction.

        When the SLM illuminates cells, their nuclear fluorescence gradually
        increases (simulating light-activated gene expression, e.g.
        photoactivatable GFP, CRE-lox, optogenetic promoter systems).

        Expression accumulates while illuminated and decays slowly when
        illumination is removed (protein degradation).

        Args:
            rate: Expression increase per step for illuminated cells (0-1 scale).
                  At rate=0.05, a cell reaches ~50% expression in 10 steps.
            max_expression: Maximum nuclear intensity (0-1 scale).
            decay_rate: Passive decay per step when NOT illuminated.
                        At 0.01, half-life is ~70 steps.
        """
        self._gene_induction_enabled = True
        self._gene_induction_rate = rate
        self._gene_induction_max = max_expression
        self._gene_decay_rate = decay_rate
        self._gene_baseline = self.nucleus_intensity.copy()
        self._gene_expression = np.zeros(self.n_cells, dtype=float)
        self._cumulative_illumination = np.zeros(self.n_cells, dtype=float)

    def _apply_gene_induction(self):
        """Update per-cell gene expression based on SLM illumination."""
        if not self._gene_induction_enabled:
            return

        for i in range(self.n_cells):
            if not self.alive[i]:
                continue

            # Check if cell is under SLM illumination
            illuminated = False
            if self._stim_mask is not None:
                px = int(np.clip(self.centers[i][0], 0, self.width - 1))
                py = int(np.clip(self.centers[i][1], 0, self.height - 1))
                illuminated = bool(self._stim_mask[py, px])

            if illuminated:
                # Expression increases toward max
                self._gene_expression[i] += self._gene_induction_rate * (
                    self._gene_induction_max - self._gene_expression[i]
                )
                self._cumulative_illumination[i] += 1.0
            else:
                # Expression decays toward zero
                self._gene_expression[i] *= (1.0 - self._gene_decay_rate)

            self._gene_expression[i] = np.clip(
                self._gene_expression[i], 0.0, self._gene_induction_max
            )

            # Update nuclear fluorescence: baseline + induction
            base = self._gene_baseline[i] if self._gene_baseline is not None else 0.3
            self.nucleus_intensity[i] = np.clip(
                base + self._gene_expression[i], 0.0, 1.0
            )

    def get_gene_expression(self):
        """Return per-cell gene expression levels.

        Returns:
            dict with:
                expression: array of per-cell expression (0 to max)
                illuminated_cells: indices of currently illuminated cells
                mean_expression: mean over alive cells
                induced_cells: indices where expression > 0.1
        """
        alive_mask = self.alive[:len(self._gene_expression)]
        expr = self._gene_expression[:self.n_cells]

        illuminated = []
        if self._stim_mask is not None:
            for i in range(self.n_cells):
                if not self.alive[i]:
                    continue
                px = int(np.clip(self.centers[i][0], 0, self.width - 1))
                py = int(np.clip(self.centers[i][1], 0, self.height - 1))
                if self._stim_mask[py, px]:
                    illuminated.append(i)

        return {
            "expression": expr.copy(),
            "illuminated_cells": illuminated,
            "mean_expression": float(expr[alive_mask].mean()) if alive_mask.any() else 0.0,
            "induced_cells": list(np.where((expr > 0.1) & alive_mask)[0]),
            "cumulative_illumination": self._cumulative_illumination[:self.n_cells].copy(),
        }

    # ---- Photoconversion ----

    def enable_photoconversion(self, conversion_threshold: int = 1):
        """Enable SLM-driven photoconversion of fluorescent proteins.

        Simulates Kaede/Dendra2/mEos-type photoconvertible proteins.
        Before conversion: cells are bright in nucleus channel (green),
        dim in membrane channel (red).  After SLM illumination:
        converted cells become dim in nucleus (green) and bright in
        membrane (red).  Conversion is PERMANENT and irreversible.

        This enables cell fate tracking: illuminate a region, then
        observe which cells (now red) migrate to new positions.

        Args:
            conversion_threshold: Number of illumination steps needed to
                convert a cell. Default 1 (instant conversion).
        """
        self._photoconversion_enabled = True
        self._conversion_threshold = conversion_threshold
        self._converted = np.zeros(self.n_cells, dtype=bool)
        self._conversion_exposure = np.zeros(self.n_cells, dtype=int)

        # Set initial fluorescence: green-bright, red-dim
        self._pre_nuc = self.nucleus_intensity.copy()    # save green baseline
        self._pre_mem = self.membrane_intensity.copy()    # save red baseline
        self._green_bright = 0.75  # nucleus intensity for unconverted
        self._green_dim = 0.10     # nucleus intensity for converted
        self._red_dim = 0.10       # membrane intensity for unconverted
        self._red_bright = 0.80    # membrane intensity for converted

        # Apply initial state
        self.nucleus_intensity[:] = self._green_bright
        self.membrane_intensity[:] = self._red_dim

    def _apply_photoconversion(self):
        """Check SLM mask and convert illuminated cells."""
        if not getattr(self, '_photoconversion_enabled', False):
            return

        if self._stim_mask is None:
            return

        newly_converted = False
        for i in range(self.n_cells):
            if not self.alive[i] or self._converted[i]:
                continue

            px = int(np.clip(self.centers[i][0], 0, self.width - 1))
            py = int(np.clip(self.centers[i][1], 0, self.height - 1))

            if self._stim_mask[py, px]:
                self._conversion_exposure[i] += 1
                if self._conversion_exposure[i] >= self._conversion_threshold:
                    self._converted[i] = True
                    newly_converted = True

        # Update fluorescence for all cells
        for i in range(self.n_cells):
            if not self.alive[i]:
                continue
            if self._converted[i]:
                # Converted: green-dim, red-bright
                self.nucleus_intensity[i] = self._green_dim
                self.membrane_intensity[i] = self._red_bright
            else:
                # Unconverted: green-bright, red-dim
                self.nucleus_intensity[i] = self._green_bright
                self.membrane_intensity[i] = self._red_dim

    def get_photoconversion_state(self):
        """Return per-cell photoconversion state.

        Returns:
            dict with:
                converted: bool array of per-cell conversion status
                n_converted: number of converted cells
                n_unconverted: number of alive unconverted cells
                converted_indices: list of converted cell indices
        """
        if not getattr(self, '_photoconversion_enabled', False):
            return {"converted": np.array([]), "n_converted": 0,
                    "n_unconverted": 0, "converted_indices": []}

        alive_mask = self.alive[:self.n_cells]
        conv = self._converted[:self.n_cells]
        n_conv = int((conv & alive_mask).sum())
        n_unconv = int((~conv & alive_mask).sum())

        return {
            "converted": conv.copy(),
            "n_converted": n_conv,
            "n_unconverted": n_unconv,
            "converted_indices": list(np.where(conv & alive_mask)[0]),
        }

    # ---- Laser ablation ----

    def enable_laser_ablation(self, kill_threshold: float = 3.0,
                               damage_rate: float = 1.0,
                               healing_response: bool = True):
        """Enable SLM-driven laser ablation of cells.

        Simulates UV/two-photon laser ablation: cells under SLM illumination
        accumulate damage each step.  When cumulative damage exceeds
        ``kill_threshold``, the cell dies and becomes a ghost (invisible,
        holds Voronoi space).

        As cells take damage, their nuclei brighten (pyknosis — chromatin
        condensation visible in DAPI channel).  After death, surrounding
        cells respond with wound healing: directed migration toward the gap.

        The SLM mask defines the ablation pattern — the agent draws where
        the laser fires.  Threshold > 1 requires sustained illumination,
        modeling realistic two-photon ablation that needs multiple pulses.

        Args:
            kill_threshold: Cumulative damage needed to kill a cell.
                Default 3.0 (needs 3 steps of illumination at rate 1.0).
            damage_rate: Damage accumulated per step under SLM illumination.
            healing_response: If True, enable directed migration toward
                the ablation site after cell death.
        """
        self._ablation_enabled = True
        self._ablation_threshold = kill_threshold
        self._ablation_damage_rate = damage_rate
        self._ablation_healing = healing_response
        self._laser_damage = np.zeros(self.n_cells, dtype=float)
        self._ablated = np.zeros(self.n_cells, dtype=bool)
        self._ablation_center = None  # mean position of ablated cells

        # Ghost cells stay in tessellation — their regions render as empty
        # background, creating a visible wound gap. Wound closure happens
        # via gradual ghost centroid drift + colonization.
        self.exclude_ghosts_from_voronoi = False

    def _apply_laser_ablation(self):
        """Check SLM mask and apply laser damage to illuminated cells."""
        if not getattr(self, '_ablation_enabled', False):
            return

        if self._stim_mask is None:
            return

        newly_killed = []
        for i in range(self.n_cells):
            if not self.alive[i] or self._ablated[i]:
                continue

            px = int(np.clip(self.centers[i][0], 0, self.width - 1))
            py = int(np.clip(self.centers[i][1], 0, self.height - 1))

            if self._stim_mask[py, px]:
                self._laser_damage[i] += self._ablation_damage_rate

                # Pyknosis: nucleus brightens as chromatin condenses
                if self.has_nucleus_marker[i]:
                    frac = min(1.0, self._laser_damage[i] / self._ablation_threshold)
                    self.nucleus_intensity[i] = min(
                        1.0, self.nucleus_intensity[i] * (1.0 + 0.5 * frac))

                if self._laser_damage[i] >= self._ablation_threshold:
                    # Cell dies — becomes ghost with full weight
                    self.alive[i] = False
                    self._renderable[i] = False
                    self._ablated[i] = True
                    if i < len(self._ghost_weight):
                        self._ghost_weight[i] = 1.0
                    newly_killed.append(i)

        # Update wound region for directed migration
        if newly_killed or (self._ablation_center is not None
                            and self._ablation_healing):
            ablated_idx = np.where(self._ablated[:self.n_cells])[0]
            if len(ablated_idx) > 0:
                self._ablation_center = self.centers[ablated_idx].mean(axis=0)

                if self._ablation_healing:
                    cx, cy = self._ablation_center
                    if len(ablated_idx) > 1:
                        dists = np.sqrt(
                            (self.centers[ablated_idx, 0] - cx) ** 2 +
                            (self.centers[ablated_idx, 1] - cy) ** 2
                        )
                        radius = float(dists.max()) + 30
                    else:
                        radius = 30.0
                    self.wound_region = ("circle", (cx, cy), (radius,))
                    # Build wound mask for get_wound_area() etc.
                    Y, X = np.ogrid[:self.height, :self.width]
                    self._wound_mask = ((X - cx) ** 2 + (Y - cy) ** 2) < radius ** 2

    def get_ablation_state(self):
        """Return laser ablation state for ground truth.

        Returns:
            dict with per-cell damage, kill counts, and wound geometry.
        """
        if not getattr(self, '_ablation_enabled', False):
            return {"n_ablated": 0, "n_damaged": 0, "n_alive": 0,
                    "ablated_indices": [], "ablation_center": None}

        ablated = self._ablated[:self.n_cells]
        damage = self._laser_damage[:self.n_cells]
        alive_mask = self.alive[:self.n_cells]

        return {
            "n_ablated": int(ablated.sum()),
            "n_damaged": int(((damage > 0) & ~ablated & alive_mask).sum()),
            "n_alive": int(alive_mask.sum()),
            "ablated_indices": list(np.where(ablated)[0]),
            "ablation_center": (self._ablation_center.tolist()
                                if self._ablation_center is not None else None),
        }

    # ---- Nuclear translocation ----

    def enable_translocation(self, import_rate: float = 0.08,
                              export_rate: float = 0.03,
                              baseline_nuc_fraction: float = 0.2,
                              heterogeneity: float = 0.15):
        """Enable drug-induced nuclear translocation reporter (e.g. NF-kB-GFP).

        Models a fluorescent protein that shuttles between cytoplasm and nucleus.
        At rest, most protein is cytoplasmic (low nuc_fraction). Drug treatment
        triggers nuclear import (nuc_fraction increases). Washout allows
        re-export to cytoplasm.

        The GFP reporter is registered as an extra channel ("gfp-channel").
        Agent uses DAPI (nucleus-channel) for segmentation, E-cadherin
        (membrane-channel) for cell boundaries, and gfp-channel to measure
        N:C ratio.

        Args:
            import_rate: Rate of nuclear import under drug (per step).
                         At 0.08, nuc_fraction reaches ~0.8 in 20 steps.
            export_rate: Rate of nuclear export when drug removed (per step).
                         At 0.03, half-life ~23 steps.
            baseline_nuc_fraction: Resting nuclear fraction (0-1).
            heterogeneity: Per-cell variation in total reporter (σ, relative).
        """
        self._transloc_enabled = True
        self._transloc_import_rate = import_rate
        self._transloc_export_rate = export_rate
        self._transloc_baseline = baseline_nuc_fraction
        self._transloc_nuc_fraction = np.full(self.n_cells, baseline_nuc_fraction)
        # Per-cell total reporter with heterogeneity (some cells load more dye)
        self._transloc_total_reporter = np.clip(
            1.0 + self.rng.normal(0, heterogeneity, self.n_cells), 0.3, 1.7
        )

    def enable_translocation_channel(self, core=None):
        """Register GFP reporter as extra channel for translocation imaging.

        Call after enable_translocation(). Renders initial GFP distribution
        and registers it as 'gfp-channel' in the channel system.

        Args:
            core: Optional CMMCore to register Channel config group entry.

        Returns:
            mode_id for the GFP channel.
        """
        gfp_img = self._render_translocation_full()
        mode_id = self.add_channel(
            "gfp", gfp_img,
            filter_label="TagGFP2(483/506)", led_label="BLUE",
        )
        self._transloc_mode_id = mode_id
        if core is not None:
            core.defineConfig("Channel", "gfp-channel",
                              "LED", "Label", "BLUE")
            core.defineConfig("Channel", "gfp-channel",
                              "Filter Wheel", "Label", "TagGFP2(483/506)")
        return mode_id

    def set_translocation_drug(self, active: bool):
        """Set whether translocation-inducing drug is active."""
        self._transloc_drug_active = active

    def enable_drug_gradient(self, edge: str = "left",
                             lambda_px: float = 200.0,
                             edge_b: str | None = None,
                             lambda_px_b: float | None = None) -> None:
        """Enable spatial drug-concentration gradient from a reservoir edge.

        Maps to position-aware dosing scenarios (Lugagne 2024 MPC
        wakeup 3). When a Perfusion drug or Fluidics drug_A label is
        active, per-cell drug concentration falls off exponentially
        with distance from the named edge:
            conc[i] = target * exp(-distance_to_edge[i] / lambda_px)

        ``edge`` ∈ {"left", "right", "top", "bottom"} — which side
        of the FOV the reservoir is on.
        ``lambda_px`` — 1/e diffusion length in viewport pixels.

        ``edge_b`` (optional) enables a SECOND opposing/orthogonal
        reservoir holding drug B. When set, ``_cell_drug_conc_b``
        is allocated alongside the A field and tracked independently:
        drug_A label drives A→1.0, B→0.0; drug_B label drives the
        opposite. Use ``set_dual_perfusion_coflow(True)`` to hold both
        gradients simultaneously (Y-channel mixer geometry).

        Backwards-compatible: when this method is NOT called, the
        existing scalar ``_perfusion_migration_factor`` path runs
        unchanged (uniform drug exposure across the tissue). Single-
        reservoir calls (no ``edge_b``) preserve byte-equivalent
        behavior with prior versions.
        """
        assert edge in ("left", "right", "top", "bottom")
        self._drug_reservoir_edge = edge
        self._drug_lambda_px = float(lambda_px)
        # Per-cell concentration array, populated lazily by
        # _sync_perfusion_drug_state / _sync_fluidics_state once a
        # drug label is active.
        self._cell_drug_conc = np.zeros(self.n_cells, dtype=float)
        if edge_b is not None:
            assert edge_b in ("left", "right", "top", "bottom")
            assert edge_b != edge, "edge_b must differ from edge"
            self._drug_reservoir_edge_b = edge_b
            self._drug_lambda_px_b = float(
                lambda_px_b if lambda_px_b is not None else lambda_px)
            self._cell_drug_conc_b = np.zeros(self.n_cells, dtype=float)

    def set_dual_perfusion_coflow(self, active: bool) -> None:
        """Enable Y-channel mixer mode: both A and B reservoirs drive
        their fields to 1.0 simultaneously, regardless of the active
        Fluidics label. Requires ``enable_drug_gradient`` with
        ``edge_b`` to have been called first.
        """
        if not getattr(self, "_drug_reservoir_edge_b", None):
            raise RuntimeError(
                "set_dual_perfusion_coflow requires a second reservoir "
                "(call enable_drug_gradient with edge_b first)")
        self._dual_perfusion_coflow = bool(active)

    def _distance_to_drug_edge(self) -> np.ndarray:
        """Per-cell distance to the drug reservoir edge (px)."""
        if not getattr(self, "_drug_reservoir_edge", None):
            return np.zeros(self.n_cells)
        return self._distance_to_named_edge(self._drug_reservoir_edge)

    def _distance_to_drug_edge_b(self) -> np.ndarray:
        """Per-cell distance to the SECOND reservoir edge (px)."""
        edge_b = getattr(self, "_drug_reservoir_edge_b", None)
        if not edge_b:
            return np.zeros(self.n_cells)
        return self._distance_to_named_edge(edge_b)

    def _distance_to_named_edge(self, edge: str) -> np.ndarray:
        if edge == "left":
            return self.centers[:self.n_cells, 0]
        if edge == "right":
            return self.width - self.centers[:self.n_cells, 0]
        if edge == "top":
            return self.centers[:self.n_cells, 1]
        if edge == "bottom":
            return self.height - self.centers[:self.n_cells, 1]
        return np.zeros(self.n_cells)

    def _update_per_cell_drug_conc(self, target: float, dt: float) -> None:
        """Update ``_cell_drug_conc`` toward the target via per-cell
        exponential profile + first-order relaxation."""
        if not getattr(self, "_drug_reservoir_edge", None):
            return
        d = self._distance_to_drug_edge()
        steady = target * np.exp(-d / self._drug_lambda_px)
        tau = 3.0
        current = self._cell_drug_conc
        self._cell_drug_conc = current + (steady - current) * min(1.0, dt / tau)

    def _update_per_cell_drug_conc_b(self, target: float, dt: float) -> None:
        """Update ``_cell_drug_conc_b`` toward the target via per-cell
        exponential profile from the SECOND reservoir edge."""
        if not getattr(self, "_drug_reservoir_edge_b", None):
            return
        d = self._distance_to_drug_edge_b()
        steady = target * np.exp(-d / self._drug_lambda_px_b)
        tau = 3.0
        current = self._cell_drug_conc_b
        self._cell_drug_conc_b = current + (steady - current) * min(1.0, dt / tau)

    def _sync_perfusion_drug_state(self, dt: float = 1.0):
        """Sync drug-dependent reporters with Perfusion device state.

        Called once per step() to couple Perfusion state 4 ("Drug") to
        translocation, stress granule activation, and a wound-healing
        pro-migratory drug effect (2x migration_speed). This avoids
        requiring manual snap_frame hooks in challenge scenarios.

        Hysteresis-aware: the migration factor exponentially relaxes
        toward the target (2.0 for drug-on, 1.0 for drug-off) with a
        time constant of ~3 sim-seconds, matching the dead-volume +
        cell-response lag of a real perfusion system. Translocation
        and stress-granule reporters already have their own internal
        kinetics so they handle hysteresis natively.
        """
        perf = self.state_devices.get("Perfusion", {})
        if not isinstance(perf, dict):
            return
        drug_on = str(perf.get("state", "0")) == "4"
        if self._transloc_enabled:
            self._transloc_drug_active = drug_on
        if hasattr(self, '_sg_stress_active'):
            self._sg_stress_active = drug_on
        # Pro-migratory drug effect with first-order kinetics so the
        # transition isn't a step. Real perfusion in a 100-µL chamber
        # at 1 µL/s has dead-volume ~30-60 s; we use tau=3 s here as a
        # compromise between realism and scenario tractability.
        target = 2.0 if drug_on else 1.0
        current = getattr(self, "_perfusion_migration_factor", 1.0)
        tau = 3.0
        self._perfusion_migration_factor = current + (target - current) * min(1.0, dt / tau)
        # Spatial gradient: per-cell concentration falls off from the
        # reservoir edge. Uses (target - 1.0) as the drug effect — the
        # baseline 1.0 is "no-drug migration" so the per-cell delta
        # tracks how much extra drug each cell has been exposed to.
        #
        # Skip when Fluidics is the active drug driver (it owns the
        # gradient via _sync_fluidics_state). Without this guard, the
        # two paths fight: Perfusion drives target=0 when its state
        # isn't 4, decaying the field that Fluidics is trying to hold.
        fl = self.state_devices.get("Fluidics")
        if isinstance(fl, dict):
            fl_label = fl.get("label") or fl.get("Label") or "buffer"
            if fl_label in ("drug_A", "drug_B"):
                return
            if getattr(self, "_dual_perfusion_coflow", False):
                return
        self._update_per_cell_drug_conc(max(target - 1.0, 0.0), dt)

    def _sync_fluidics_state(self, dt: float = 1.0):
        """Sync drug + fixation state with the Fluidics device label.

        FluidicsDevice generalises PerfusionPumpDevice to a labelled-
        reservoir model (buffer / drug_A / drug_B / wash / probe / fix).
        On reagent change the new label's biology takes effect after
        a dead-volume period (default 5 s sim-time), then exponentially
        relaxes to the new target with tau ≈ settle_time/3.

        ``fix`` is sticky: once set, ``self._fluidics_fixed = True``
        until sim is reconstructed. step() callers should early-return
        when ``self._fluidics_fixed`` is True (cell motion / division /
        drug response stop; bleach + chromatic continue, matching real
        fixed samples).

        If both Perfusion and Fluidics are wired on a backend, Fluidics
        wins (it's the more expressive controller).
        """
        fl = self.state_devices.get("Fluidics", {})
        if not isinstance(fl, dict):
            return
        label = fl.get("label") or fl.get("Label") or "buffer"

        # Sticky fix latch
        if label == "fix":
            self._fluidics_fixed = True
            return

        # Track reagent transition for dead-volume / settle dynamics
        prev_target = getattr(self, "_fluidics_target_label", "buffer")
        if label != prev_target:
            self._fluidics_target_label = label
            self._fluidics_arrived_at = self._time + 5.0  # dead_volume_s
            return  # skip biology update during dead-volume period

        # After dead-volume cleared, biology kicks in
        if self._time < getattr(self, "_fluidics_arrived_at", 0.0):
            return

        # Map label → biology
        drug_on = label in ("drug_A", "drug_B")
        if self._transloc_enabled:
            self._transloc_drug_active = drug_on
        if hasattr(self, "_sg_stress_active"):
            self._sg_stress_active = drug_on

        # Drug_B has anti-migratory effect; drug_A has pro-migratory
        if label == "drug_A":
            target = 2.0
        elif label == "drug_B":
            target = 0.3
        elif label == "wash":
            target = 1.0  # decay back to baseline
        elif label == "probe":
            target = 1.0
            self._probe_active = True
        else:  # buffer
            target = 1.0
            self._probe_active = False

        current = getattr(self, "_perfusion_migration_factor", 1.0)
        tau = 3.0  # sim-seconds (settle_time_s / ~10)
        self._perfusion_migration_factor = current + (target - current) * min(1.0, dt / tau)
        # Spatial drug gradient (opt-in via enable_drug_gradient).
        # Only update from this path when Fluidics is the active drug
        # driver — otherwise Perfusion drives via _sync_perfusion_drug_
        # state. Avoids the two paths fighting at gradient level.
        has_b = getattr(self, "_drug_reservoir_edge_b", None) is not None
        coflow = getattr(self, "_dual_perfusion_coflow", False)
        if has_b and coflow:
            # Y-channel mixer: both A and B fields hold steady at 1.0
            # regardless of active label (other biology still gated
            # by the exclusive label above).
            self._update_per_cell_drug_conc(1.0, dt)
            self._update_per_cell_drug_conc_b(1.0, dt)
        elif has_b:
            # Exclusive dual-reservoir: drug_A drives A, drug_B drives B
            if label == "drug_A":
                self._update_per_cell_drug_conc(1.0, dt)
                self._update_per_cell_drug_conc_b(0.0, dt)
            elif label == "drug_B":
                self._update_per_cell_drug_conc(0.0, dt)
                self._update_per_cell_drug_conc_b(1.0, dt)
            else:
                self._update_per_cell_drug_conc(0.0, dt)
                self._update_per_cell_drug_conc_b(0.0, dt)
        elif label in ("drug_A", "drug_B"):
            self._update_per_cell_drug_conc(max(target - 1.0, 0.0), dt)

    def get_fluidics_state(self) -> dict:
        """Return current Fluidics device state for GT scoring."""
        return {
            "label": getattr(self, "_fluidics_target_label", "buffer"),
            "is_fixed": getattr(self, "_fluidics_fixed", False),
            "probe_active": getattr(self, "_probe_active", False),
            "time_since_exchange": max(
                0.0, self._time - getattr(self, "_fluidics_arrived_at", 0.0)),
        }

    def get_cell_state(self) -> dict:
        """Per-cell forward-model observability for closed-loop control.

        Maps to Lugagne 2024 (deep MPC for gene expression) — the agent
        gets a vector of per-cell internal-state readouts they can pair
        with their own forward model + reference trajectory to drive the
        ensemble. Each ``cell_id`` key returns a dict of internal-state
        scalars (expression, nuclear shuttling, cumulative illumination,
        centroid). ``alive`` lets the agent skip ghost cells.

        ``_meta`` carries tissue-global state (n_alive, sim time,
        active fluidics label, gene-induction params) so the agent
        doesn't have to re-derive them from snaps.

        Subclassable: backends with extra per-cell observables (FUCCI
        Cdt1/Geminin, stress-granule foci counts, etc.) can override
        and extend the per-cell dicts.
        """
        n = self.n_cells
        out: dict = {}
        expr = (self._gene_expression[:n].copy()
                if hasattr(self, "_gene_expression") else None)
        cum_ill = (self._cumulative_illumination[:n].copy()
                   if hasattr(self, "_cumulative_illumination") else None)
        nuc_frac = (self._transloc_nuc_fraction[:n].copy()
                    if hasattr(self, "_transloc_nuc_fraction") else None)
        # Drug concentration is a tissue-global proxy via the perfusion
        # migration factor. Per-cell gradient would require a spatial
        # reservoir model — tracked as a wakeup-2 follow-up.
        drug_global = float(getattr(self, "_perfusion_migration_factor", 1.0))
        # Per-cell drug concentration takes precedence when the
        # spatial-gradient mechanic is opted in via enable_drug_gradient.
        cell_drug = getattr(self, "_cell_drug_conc", None)
        cell_drug_b = getattr(self, "_cell_drug_conc_b", None)
        for i in range(n):
            per_cell_drug = (float(cell_drug[i]) if cell_drug is not None
                             else drug_global)
            cell: dict = {
                "alive": bool(self.alive[i]),
                "centroid_xy": [float(self.centers[i, 0]),
                                float(self.centers[i, 1])],
                "intracellular_drug_conc": per_cell_drug,
            }
            if cell_drug_b is not None:
                cell["intracellular_drug_conc_b"] = float(cell_drug_b[i])
            if expr is not None:
                cell["expression"] = float(expr[i])
            if cum_ill is not None:
                cell["cumulative_illumination"] = float(cum_ill[i])
            if nuc_frac is not None:
                cell["nuclear_fraction"] = float(nuc_frac[i])
            out[i] = cell
        out["_meta"] = {
            "n_cells": int(n),
            "n_alive": int(self.alive[:n].sum()),
            "t_sim": float(getattr(self, "_time", 0.0)),
            "fluidics_label": getattr(
                self, "_fluidics_target_label", "buffer"),
            "gene_induction_rate": float(
                getattr(self, "_gene_induction_rate", 0.0)),
            "gene_decay_rate": float(
                getattr(self, "_gene_decay_rate", 0.0)),
            "gene_induction_max": float(
                getattr(self, "_gene_induction_max", 0.0)),
            "perfusion_migration_factor": drug_global,
        }
        return out

    def _apply_translocation(self, dt: float = 1.0):
        """Update nuclear fraction based on drug state."""
        if not self._transloc_enabled:
            return
        n = self.n_cells
        frac = self._transloc_nuc_fraction[:n]
        if self._transloc_drug_active:
            # Nuclear import: fraction increases toward 1.0
            frac += self._transloc_import_rate * (1.0 - frac) * dt
        else:
            # Nuclear export: fraction decays toward baseline
            frac -= self._transloc_export_rate * (frac - self._transloc_baseline) * dt
        self._transloc_nuc_fraction[:n] = np.clip(frac, 0.0, 1.0)

    def get_translocation_state(self):
        """Return translocation state for ground truth.

        Returns:
            dict with mean/std nuclear fraction and per-cell data.
        """
        if not self._transloc_enabled:
            return {"enabled": False}
        n = self.n_cells
        alive_mask = self.alive[:n]
        fracs = self._transloc_nuc_fraction[:n][alive_mask]
        return {
            "enabled": True,
            "drug_active": self._transloc_drug_active,
            "mean_nuc_fraction": round(float(fracs.mean()), 3),
            "std_nuc_fraction": round(float(fracs.std()), 3),
            "n_alive": int(alive_mask.sum()),
            "baseline_nuc_fraction": self._transloc_baseline,
        }

    # ---- Z-drift helpers ----

    def get_z_drift(self) -> float:
        """Return cumulative Z-drift since initialization (µm)."""
        return self.tissue_z - self._initial_tissue_z

    def reset_z_drift(self):
        """Reset tissue Z to initial position."""
        self.tissue_z = self._initial_tissue_z


    # ---- Galvanotaxis (electric field) ----

    def enable_galvanotaxis(self, strength: float = 2.0, noise_frac: float = 0.3):
        """Enable electric-field-directed cell migration (galvanotaxis).

        When enabled, the Electrode device (state_devices["Electrode"]) controls
        which direction the electric field points.  Cells migrate toward the
        cathode (negative electrode) — a well-documented behaviour in epithelial
        and fibroblast cultures.

        Args:
            strength: Base migration speed in the field direction (px/step,
                      scaled by dt and temperature).  Default 2.0 px/step.
            noise_frac: Perpendicular noise as a fraction of strength (0-1).
                        Models the imperfect alignment of real galvanotaxis.
                        Default 0.3 (30 % lateral spread).
        """
        self._galvanotaxis_strength = float(strength)
        self._galvanotaxis_noise = float(noise_frac)

    def get_galvanotaxis_state(self) -> dict:
        """Return current galvanotaxis parameters for ground truth."""
        mode = self.state_devices.get("Electrode", {}).get("label", "Off")
        return {
            "electrode_mode": mode,
            "strength": getattr(self, "_galvanotaxis_strength", 0.0),
            "field_vector": _electrode_label_to_vector(mode),
        }

    # ---- Wound creation ----

    def create_wound(self, shape: str = "rectangle", center: tuple = (512, 512),
                     size: tuple = (200, 1024), jagged: float = 0.0):
        """Create a wound by marking cells as ghost (invisible but space-holding).

        Ghost cells still participate in Voronoi tessellation (holding their
        space) but are not rendered in any channel. This creates a visible gap
        in the tissue, unlike the old approach where removing cells caused
        remaining cells to expand and fill the void.

        Args:
            shape: "rectangle" or "circle"
            center: (x, y) center of the wound
            size: (width, height) for rectangle, or (radius,) for circle
            jagged: 0.0 to 1.0 — stochastic edge irregularity.
                0 = perfectly geometric (default), 1 = very jagged edges.
                Cells near the wound boundary are probabilistically included/
                excluded, creating a realistic irregular scratch pattern.
        """
        self.wound_region = (shape, center, size)
        cx, cy = center

        # Edge zone width: proportional to cell spacing for realistic irregularity
        expected_spacing = np.sqrt(self.width * self.height / max(1, self.n_cells))
        edge_zone = jagged * expected_spacing * 0.8

        # Determine which cells are in the wound
        wounded = []
        for i in range(self.n_cells):
            if not self.alive[i]:
                continue
            px, py = self.centers[i]

            if shape == "rectangle":
                w, h = size
                # Signed distance: negative = inside wound, positive = outside
                dx = abs(px - cx) - w / 2
                dy = abs(py - cy) - h / 2
                signed_dist = max(dx, dy)
            elif shape == "circle":
                r = size[0] if isinstance(size, tuple) else size
                signed_dist = np.hypot(px - cx, py - cy) - r
            else:
                continue

            if edge_zone > 0 and abs(signed_dist) < edge_zone:
                # Transition zone: probabilistic removal
                # p=1 at center of wound, p=0 at edge, smooth sigmoid
                t = (signed_dist + edge_zone) / (2 * edge_zone)  # 0..1
                prob_wound = 1.0 - t  # higher = more likely wounded
                if self.rng.random() < prob_wound:
                    wounded.append(i)
            elif signed_dist < 0:
                # Clearly inside wound
                wounded.append(i)

        # Mark wound cells as ghost (alive for Voronoi, invisible for rendering)
        for i in wounded:
            self.alive[i] = False
            self._renderable[i] = False
            if i < len(self._ghost_weight):
                self._ghost_weight[i] = 1.0

        # Cellular debris: real scratch wounds leave shed fragments in the
        # gap (ruptured membrane bits, nuclear material, organelle debris).
        # Store ~3-6 debris particles per wounded cell, scattered locally.
        debris_rng = np.random.default_rng(self.seed + 4242)
        debris = []
        for i in wounded:
            cx_i, cy_i = self.centers[i]
            n_frags = int(debris_rng.integers(3, 7))
            for _ in range(n_frags):
                # Scatter near the original cell position
                ox = float(debris_rng.normal(cx_i, expected_spacing * 0.25))
                oy = float(debris_rng.normal(cy_i, expected_spacing * 0.25))
                radius = float(debris_rng.uniform(0.8, 2.2))   # world px
                # Brightness: dim relative to live cells
                bright = float(debris_rng.uniform(0.25, 0.55))
                debris.append((ox, oy, radius, bright))
        self._wound_debris = debris

        # Build wound mask for rendering
        self._wound_mask = np.zeros((self.height, self.width), dtype=bool)
        if shape == "rectangle":
            w, h = size
            x1 = max(0, int(cx - w / 2))
            x2 = min(self.width, int(cx + w / 2))
            y1 = max(0, int(cy - h / 2))
            y2 = min(self.height, int(cy + h / 2))
            self._wound_mask[y1:y2, x1:x2] = True
        elif shape == "circle":
            r = size[0] if isinstance(size, tuple) else size
            Y, X = np.ogrid[:self.height, :self.width]
            self._wound_mask = ((X - cx)**2 + (Y - cy)**2) < r**2

        # Initialize persistent, smoothly yielding phantom-seed cushion
        self._init_wound_phantoms(wounded=wounded)

        # Invalidate render cache (ghost cells now skip rendering)
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None

        n_wounded = len(wounded)
        n_alive = int(self.alive.sum())
        return {"n_killed": n_wounded, "n_alive": n_alive}

    def create_wound_from_mask(
        self,
        world_mask: np.ndarray,
        append: bool = True,
    ) -> dict:
        """Create or expand an arbitrary-shape wound from a boolean world mask.

        Cells overlapping ``world_mask`` are ablated (marked dead & non-renderable)
        and replaced by smoothly yielding Laguerre power-diagram phantom seeds so
        the monolayer opens cleanly in the exact mask shape and surrounding cells
        polarize and migrate inward to close the micro-wound.
        """
        mask = np.asarray(world_mask, dtype=bool)
        if mask.shape != (self.height, self.width):
            mask = cv2.resize(
                mask.astype(np.uint8),
                (self.width, self.height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        if not np.any(mask):
            return {
                "n_killed": 0,
                "n_alive": int(self.alive[: self.n_cells].sum()),
                "ablation_mask_area": 0,
                "ablated_centers": [],
            }

        expected_spacing = float(np.sqrt(self.width * self.height / max(1, self.n_cells)))
        wounded: list[int] = []
        render_polys = getattr(self, "render_polygons", None) or getattr(self, "cell_polygons", None)

        for i in range(self.n_cells):
            if not self.alive[i]:
                continue
            px, py = float(self.centers[i, 0]), float(self.centers[i, 1])
            ix = int(np.clip(round(px), 0, self.width - 1))
            iy = int(np.clip(round(py), 0, self.height - 1))
            hit = bool(mask[iy, ix])
            if not hit and render_polys is not None and i < len(render_polys):
                poly = render_polys[i]
                if len(poly) >= 3:
                    vxs = np.clip(np.rint(poly[:, 0]).astype(int), 0, self.width - 1)
                    vys = np.clip(np.rint(poly[:, 1]).astype(int), 0, self.height - 1)
                    # Sample both polygon vertices and midpoints toward centroid
                    mxs = np.clip(np.rint(0.5 * (poly[:, 0] + px)).astype(int), 0, self.width - 1)
                    mys = np.clip(np.rint(0.5 * (poly[:, 1] + py)).astype(int), 0, self.height - 1)
                    frac = 0.5 * (float(mask[vys, vxs].mean()) + float(mask[mys, mxs].mean()))
                    if frac >= 0.35:
                        hit = True
            if hit:
                wounded.append(i)

        # Tiny sub-cell laser spot fallback: ablate the single closest cell whose
        # territory contains the mask centroid (within one cell spacing).
        if not wounded:
            ys_m, xs_m = np.nonzero(mask)
            mcx = float(xs_m.mean())
            mcy = float(ys_m.mean())
            alive_idx = np.flatnonzero(self.alive[: self.n_cells])
            if len(alive_idx) > 0:
                dists = np.hypot(
                    self.centers[alive_idx, 0] - mcx,
                    self.centers[alive_idx, 1] - mcy,
                )
                k_min = int(np.argmin(dists))
                if float(dists[k_min]) <= 0.95 * expected_spacing:
                    wounded.append(int(alive_idx[k_min]))

        ablated_centers: list[tuple[float, float]] = []
        for i in wounded:
            self.alive[i] = False
            self._renderable[i] = False
            if i < len(self._ghost_weight):
                self._ghost_weight[i] = 1.0
            ablated_centers.append((float(self.centers[i, 0]), float(self.centers[i, 1])))

        # Update wound mask (union if appending to an existing open wound)
        had_existing = (
            append
            and self._wound_mask is not None
            and self.wound_region is not None
            and self._wound_phantoms is not None
            and len(self._wound_phantoms) > 0
        )
        if had_existing:
            self._wound_mask = self._wound_mask | mask
        else:
            self._wound_mask = mask.copy()

        ys_all, xs_all = np.nonzero(self._wound_mask)
        if len(xs_all) > 0:
            x_min, x_max = float(xs_all.min()), float(xs_all.max())
            y_min, y_max = float(ys_all.min()), float(ys_all.max())
            w_cx = 0.5 * (x_min + x_max)
            w_cy = 0.5 * (y_min + y_max)
            w_bw = max(8.0, x_max - x_min + 1.0)
            w_bh = max(8.0, y_max - y_min + 1.0)
            self.wound_region = ("mask", (w_cx, w_cy), (w_bw, w_bh))
        else:
            self.wound_region = None
            self._wound_mask = None

        # Seed cushion phantoms strictly inside the newly ablated mask region
        if self._wound_mask is not None and self.wound_region is not None:
            spacing = max(12.0, 0.62 * expected_spacing)
            self._wound_phantom_spacing = spacing
            h, w = mask.shape
            dy = spacing * 0.8660254
            ys = np.arange(dy * 0.5, h, dy)
            pts_list = []
            for row_idx, y in enumerate(ys):
                x_off = (0.5 * spacing) if (row_idx % 2 == 1) else 0.0
                xs = np.arange(spacing * 0.5 + x_off, w, spacing)
                if len(xs) > 0:
                    pts_list.append(np.column_stack([xs, np.full_like(xs, y)]))
            if pts_list:
                grid = np.vstack(pts_list)
                ix = np.clip(grid[:, 0].astype(int), 0, w - 1)
                iy = np.clip(grid[:, 1].astype(int), 0, h - 1)
                grid = grid[mask[iy, ix]]
            else:
                grid = np.empty((0, 2), dtype=float)

            active_seeds = (
                self.centers[: self.n_cells][self.alive[: self.n_cells]]
                if self.exclude_ghosts_from_voronoi
                else self.centers[: self.n_cells]
            )
            init_buffer = 0.62 * expected_spacing
            if len(grid) > 0 and len(active_seeds) > 0:
                tree = cKDTree(active_seeds)
                d, _ = tree.query(grid, k=1)
                grid = grid[d > init_buffer]

            if self.exclude_ghosts_from_voronoi and wounded:
                wounded_pts = self.centers[np.asarray(wounded, dtype=int)].copy()
                if len(grid) > 0 and len(wounded_pts) > 0:
                    w_tree = cKDTree(wounded_pts)
                    dw, _ = w_tree.query(grid, k=1)
                    grid = grid[dw > 0.52 * spacing]
                new_phantoms = (
                    np.vstack([wounded_pts, grid])
                    if len(grid) > 0
                    else wounded_pts
                )
            else:
                new_phantoms = grid

            if had_existing and self._wound_phantoms is not None and len(self._wound_phantoms) > 0:
                if len(new_phantoms) > 0:
                    ex_tree = cKDTree(self._wound_phantoms)
                    de, _ = ex_tree.query(new_phantoms, k=1)
                    new_phantoms = new_phantoms[de > 0.45 * spacing]
                if len(new_phantoms) > 0:
                    self._wound_phantoms = np.vstack([
                        self._wound_phantoms,
                        new_phantoms.astype(float, copy=True),
                    ])
                    old_w = getattr(self, "_wound_phantom_weights", None)
                    if old_w is None or len(old_w) != len(self._wound_phantoms) - len(new_phantoms):
                        old_w = np.zeros(len(self._wound_phantoms) - len(new_phantoms), dtype=np.float64)
                    self._wound_phantom_weights = np.concatenate([
                        old_w,
                        np.zeros(len(new_phantoms), dtype=np.float64),
                    ])
            else:
                if len(new_phantoms) > 0:
                    self._wound_phantoms = new_phantoms.astype(float, copy=True)
                    self._wound_phantom_weights = np.zeros(len(new_phantoms), dtype=np.float64)
                else:
                    self._wound_phantoms = None
                    self._wound_phantom_weights = None
                    self.wound_region = None
                    self._wound_mask = None

            if self._wound_phantoms is not None and len(self._wound_phantoms) > 0:
                self._wound_phantom_bounds = ("mask",)

        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._recompute_tissue()

        return {
            "n_killed": len(wounded),
            "n_alive": int(self.alive[: self.n_cells].sum()),
            "ablation_mask_area": int(mask.sum()),
            "ablated_centers": ablated_centers,
        }

    def _init_wound_phantoms(self, wounded: list[int] | None = None):
        """Initialize persistent phantom seeds inside ``_wound_mask``.

        Uses a slightly finer staggered cushion grid (``~0.65 * sqrt(cell_area)``)
        plus, when ghosts are excluded from Voronoi, the initial positions of
        freshly wounded cells so the organic jagged wound edge is preserved at
        ``t=0`` with zero sudden popping on subsequent steps.
        """
        if self._wound_mask is None or self.wound_region is None:
            self._wound_phantoms = None
            self._wound_phantom_spacing = None
            return

        cell_area = (self.width * self.height) / max(self.n_cells, 1)
        expected_spacing = float(np.sqrt(cell_area))
        spacing = max(14.0, 0.65 * expected_spacing)
        self._wound_phantom_spacing = spacing

        h, w = self._wound_mask.shape
        dy = spacing * 0.8660254  # hex-staggered rows for isotropic margins
        ys = np.arange(dy * 0.5, h, dy)
        pts_list = []
        for row_idx, y in enumerate(ys):
            x_off = (0.5 * spacing) if (row_idx % 2 == 1) else 0.0
            xs = np.arange(spacing * 0.5 + x_off, w, spacing)
            if len(xs) > 0:
                pts_list.append(np.column_stack([xs, np.full_like(xs, y)]))

        if pts_list:
            grid = np.vstack(pts_list)
            ix = np.clip(grid[:, 0].astype(int), 0, w - 1)
            iy = np.clip(grid[:, 1].astype(int), 0, h - 1)
            grid = grid[self._wound_mask[iy, ix]]
        else:
            grid = np.empty((0, 2), dtype=float)

        # Active cell seeds to keep a clean buffer around at t=0
        if self.exclude_ghosts_from_voronoi:
            active_seeds = self.centers[: self.n_cells][self.alive[: self.n_cells]]
        else:
            active_seeds = self.centers[: self.n_cells]

        init_buffer = 0.72 * expected_spacing
        if len(grid) > 0 and len(active_seeds) > 0:
            tree = cKDTree(active_seeds)
            d, _ = tree.query(grid, k=1)
            grid = grid[d > init_buffer]

        # When ghosts are excluded from Voronoi, seed with the exact positions
        # of the freshly wounded cells first so t=0 preserves the exact organic
        # jagged wound margin, then top up interior voids with the cushion grid.
        if self.exclude_ghosts_from_voronoi and wounded:
            wounded_pts = self.centers[np.asarray(wounded, dtype=int)].copy()
            if len(grid) > 0 and len(wounded_pts) > 0:
                w_tree = cKDTree(wounded_pts)
                dw, _ = w_tree.query(grid, k=1)
                grid = grid[dw > 0.55 * spacing]
            phantoms = (
                np.vstack([wounded_pts, grid])
                if len(grid) > 0
                else wounded_pts
            )
        else:
            phantoms = grid

        if len(phantoms) == 0:
            self._wound_phantoms = None
            self._wound_phantom_weights = None
            self._wound_phantom_bounds = None
        else:
            self._wound_phantoms = phantoms.astype(float, copy=True)
            self._wound_phantom_weights = np.zeros(len(phantoms), dtype=np.float64)
            # Compute confinement bounds that strictly contain all initial
            # jagged-edge wounded_pts so step 1 never snaps any phantom inward.
            shape, center, size = self.wound_region
            w_cx, w_cy = float(center[0]), float(center[1])
            if shape == "rectangle":
                w_rw, w_rh = float(size[0]), float(size[1])
                x_lo = max(4.0, min(w_cx - 0.5 * w_rw, float(self._wound_phantoms[:, 0].min())))
                x_hi = min(self.width - 4.0, max(w_cx + 0.5 * w_rw, float(self._wound_phantoms[:, 0].max())))
                y_lo = max(4.0, min(w_cy - 0.5 * w_rh, float(self._wound_phantoms[:, 1].min())))
                y_hi = min(self.height - 4.0, max(w_cy + 0.5 * w_rh, float(self._wound_phantoms[:, 1].max())))
                self._wound_phantom_bounds = ("rectangle", x_lo, x_hi, y_lo, y_hi)
            elif shape == "mask":
                self._wound_phantom_bounds = ("mask",)
            else:
                w_rad = float(size[0] if isinstance(size, tuple) else size)
                max_pr = float(np.hypot(
                    self._wound_phantoms[:, 0] - w_cx,
                    self._wound_phantoms[:, 1] - w_cy,
                ).max())
                self._wound_phantom_bounds = ("circle", w_cx, w_cy, max(w_rad, max_pr))

    @staticmethod
    def _smoothstep_down(x: np.ndarray, hi: float, lo: float) -> np.ndarray:
        """C1-continuous smoothstep from 0 (at x >= hi) to 1 (at x <= lo)."""
        t = np.clip((hi - x) / max(hi - lo, 1e-6), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    @staticmethod
    def _smoothstep_up(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        """C1-continuous smoothstep from 0 (at x <= lo) to 1 (at x >= hi)."""
        t = np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    def _update_wound_phantoms(self, dt: float, max_sub: int | None = None):
        """Smoothly yield wound phantoms and decay their Laguerre weights.

        Instead of abruptly deleting squeezed phantoms from the Voronoi site
        array (which causes instant 20-55% polygon area jumps), squeezed
        phantoms smoothly ramp their Laguerre power-diagram weight ``w_m <= 0``
        at a bisector-speed-controlled rate ``dw_m/dt = -2 * d_min * v_shrink``.
        Each dissolving phantom's power cell shrinks continuously to zero area
        and is pruned in ``_compute_voronoi`` / ``_prune_empty_wound_phantoms``
        only AFTER its visible area inside the frame is identically 0.
        """
        if self._wound_mask is None or self.wound_region is None:
            self._wound_phantoms = None
            self._wound_phantom_weights = None
            return
        if self._wound_phantoms is None:
            self._init_wound_phantoms()
        if self._wound_phantoms is None or len(self._wound_phantoms) == 0:
            self._wound_phantoms = None
            self._wound_phantom_weights = None
            self.wound_region = None
            self._wound_mask = None
            return
        if dt <= 0.0:
            return

        phantoms = self._wound_phantoms
        weights = getattr(self, "_wound_phantom_weights", None)
        if weights is None or len(weights) != len(phantoms):
            weights = np.zeros(len(phantoms), dtype=np.float64)

        cell_area = (self.width * self.height) / max(self.n_cells, 1)
        expected_spacing = float(np.sqrt(cell_area))
        spacing = float(self._wound_phantom_spacing or max(14.0, 0.65 * expected_spacing))

        if self.exclude_ghosts_from_voronoi:
            active_seeds = self.centers[: self.n_cells][self.alive[: self.n_cells]]
        else:
            active_seeds = self.centers[: self.n_cells]
        if len(active_seeds) == 0:
            return

        alive_spacing = float(np.sqrt((self.width * self.height) / max(len(active_seeds), 1)))
        shape, center, size = self.wound_region
        w_cx, w_cy = float(center[0]), float(center[1])
        is_rect = (shape == "rectangle")
        is_mask = (shape == "mask")
        bounds = getattr(self, "_wound_phantom_bounds", None)
        if is_rect:
            w_rw, w_rh = float(size[0]), float(size[1])
            vertical_wound = w_rh >= w_rw
            if bounds is not None and bounds[0] == "rectangle":
                _, x_lo, x_hi, y_lo, y_hi = bounds
            else:
                x_lo = max(4.0, w_cx - 0.5 * w_rw)
                x_hi = min(self.width - 4.0, w_cx + 0.5 * w_rw)
                y_lo = max(4.0, w_cy - 0.5 * w_rh)
                y_hi = min(self.height - 4.0, w_cy + 0.5 * w_rh)
        elif not is_mask:
            if bounds is not None and bounds[0] == "circle":
                _, w_cx, w_cy, w_rad = bounds
            else:
                w_rad = float(size[0] if isinstance(size, tuple) else size)

        base_speed = max(1.0, float(self.migration_speed))
        v_sheet = 0.35 * base_speed
        r_push = 0.95 * expected_spacing
        r_inner = 0.55 * expected_spacing
        r_opp = 1.08 * alive_spacing
        r_opp_full = 0.65 * alive_spacing
        d_exp2 = expected_spacing * expected_spacing
        w_min_clamp = -4.0 * float(max(self.width, self.height) ** 2)

        n_sub = max(1, int(np.ceil(dt / 0.25)))
        if max_sub is not None:
            n_sub = min(n_sub, max(1, int(max_sub)))
        sub_dt = dt / n_sub
        k_nn = min(6, len(active_seeds))

        for _ in range(n_sub):
            m = len(phantoms)
            if m == 0:
                break

            # Pairwise vectors from active cells to phantoms: diff[m, j] = p_m - c_j
            diff = phantoms[:, None, :] - active_seeds[None, :, :]  # (M, N, 2)
            dist = np.sqrt(np.maximum((diff * diff).sum(axis=2), 1e-12))
            min_d = dist.min(axis=1)

            # Smooth C1 squeeze factors (0 = open interior phantom, 1 = actively dissolving)
            s_prox = self._smoothstep_down(min_d, 0.72 * expected_spacing, 0.34 * expected_spacing)

            edge_d = np.minimum.reduce([
                phantoms[:, 0],
                self.width - phantoms[:, 0],
                phantoms[:, 1],
                self.height - phantoms[:, 1],
            ])
            s_border = (
                self._smoothstep_down(edge_d, 22.0, 6.0)
                * self._smoothstep_down(min_d, 1.05 * alive_spacing, 0.50 * alive_spacing)
            )

            s_pinch = np.zeros(m, dtype=np.float64)
            s_opp = np.zeros(m, dtype=np.float64)
            if dist.shape[1] >= 2:
                two_d = np.partition(dist, 1, axis=1)[:, :2]
                d0 = np.minimum(two_d[:, 0], two_d[:, 1])
                d1 = np.maximum(two_d[:, 0], two_d[:, 1])
                s_pinch = (
                    self._smoothstep_down(d0, 0.72 * alive_spacing, 0.38 * alive_spacing)
                    * self._smoothstep_down(d1, 1.05 * alive_spacing, 0.65 * alive_spacing)
                )

                # Smooth opposing-fronts factor: weighted by each neighbor's distance ramp
                for m_idx in range(m):
                    d_row = dist[m_idx]
                    near = np.flatnonzero(d_row < r_opp)
                    if len(near) >= 2:
                        if len(near) > k_nn:
                            near = near[np.argpartition(d_row[near], k_nn - 1)[:k_nn]]
                        d_near = d_row[near]
                        cw = self._smoothstep_down(d_near, r_opp, r_opp_full)
                        vecs = -diff[m_idx, near] / np.maximum(d_near[:, None], 1e-6)
                        dots = np.einsum("ik,jk->ij", vecs, vecs)     # small BLAS products can crash on Macs
                        opp_mat = (cw[:, None] * cw[None, :]) * self._smoothstep_up(-dots, 0.10, 0.60)
                        np.fill_diagonal(opp_mat, 0.0)
                        s_opp[m_idx] = float(opp_mat.max())

            # Once a phantom has started dissolving, keep a gentle finish-dissolving floor
            s_finish = 0.40 * self._smoothstep_up(-weights, 0.015 * d_exp2, 0.08 * d_exp2)
            squeeze = np.maximum.reduce([s_prox, s_border, s_pinch, s_opp, s_finish])

            # Smooth repulsion from approaching active cells (damped as phantom dissolves in place)
            u_outer = np.maximum(0.0, (r_push - dist) / r_push)
            u_inner = np.maximum(0.0, (r_inner - dist) / r_inner)
            mag = (u_outer ** 1.5) * (1.8 * base_speed) + (u_inner ** 2) * (3.6 * base_speed)
            inv_dist = 1.0 / np.maximum(dist, 1e-6)
            vel = (diff * (mag * inv_dist)[:, :, None]).sum(axis=1)

            # Gentle phantom-phantom repulsion so the cushion compresses cleanly
            if m > 1:
                r_pp = 0.45 * spacing
                diff_pp = phantoms[:, None, :] - phantoms[None, :, :]
                dist_pp = np.sqrt(np.maximum((diff_pp * diff_pp).sum(axis=2), 1e-12))
                u_pp = np.maximum(0.0, (r_pp - dist_pp) / r_pp)
                np.fill_diagonal(u_pp, 0.0)
                mag_pp = u_pp * (0.20 * base_speed)
                inv_dpp = 1.0 / np.maximum(dist_pp, 1e-6)
                vel += (diff_pp * (mag_pp * inv_dpp)[:, :, None]).sum(axis=1)

            # Damp parallel drift along scratch axis so phantoms compress in the gap
            # instead of squirting out to image borders.
            if is_rect:
                if vertical_wound:
                    vel[:, 1] *= 0.20
                else:
                    vel[:, 0] *= 0.20

            # Dissolving phantoms damp lateral motion so they shrink symmetrically in place
            vel *= (1.0 - 0.70 * squeeze)[:, None]

            # Cap velocity magnitude to match advancing sheet speed
            spd = np.linalg.norm(vel, axis=1, keepdims=True)
            max_v = 1.05 * base_speed
            scale = np.minimum(1.0, max_v / np.maximum(spd, 1e-8))
            phantoms = phantoms + vel * scale * sub_dt

            # Confine phantoms strictly inside the initial wound band
            if is_rect:
                phantoms[:, 0] = np.clip(phantoms[:, 0], x_lo, x_hi)
                phantoms[:, 1] = np.clip(phantoms[:, 1], y_lo, y_hi)
            elif is_mask:
                phantoms[:, 0] = np.clip(phantoms[:, 0], 4.0, self.width - 4.0)
                phantoms[:, 1] = np.clip(phantoms[:, 1], 4.0, self.height - 4.0)
            else:
                pdx = phantoms[:, 0] - w_cx
                pdy = phantoms[:, 1] - w_cy
                pr = np.hypot(pdx, pdy)
                out = pr > w_rad
                if np.any(out):
                    s_in = w_rad / np.maximum(pr[out], 1e-6)
                    phantoms[out, 0] = w_cx + pdx[out] * s_in
                    phantoms[out, 1] = w_cy + pdy[out] * s_in
                phantoms[:, 0] = np.clip(phantoms[:, 0], 4.0, self.width - 4.0)
                phantoms[:, 1] = np.clip(phantoms[:, 1], 4.0, self.height - 4.0)

            # Bisector-speed-controlled monotonic Laguerre weight decay:
            # bisector speed against nearest cell = |dw/dt| / (2 * d_min) = v_shrink.
            shrink_mult = 2.05 if is_mask else 1.65
            v_shrink = (shrink_mult * v_sheet) * squeeze
            d_eff = np.maximum(min_d, 0.12 * expected_spacing)
            weights = np.maximum(w_min_clamp, weights - 2.0 * d_eff * v_shrink * sub_dt)

        self._wound_phantoms = phantoms
        self._wound_phantom_weights = weights

    def _build_power_voronoi_inputs(self):
        """Assemble active cells, mirrored boundaries, and weighted wound phantoms."""
        n = self.n_cells
        if self.exclude_ghosts_from_voronoi:
            orig_ids = np.flatnonzero(self.alive[:n]).astype(np.int32)
        else:
            # Exclude fully absorbed ghosts (weight <= 0) placed directly on top
            # of their nearest alive neighbor by _colonize_ghosts(), preventing
            # coincident-site degeneracy in the 3D lower convex hull.
            gw = getattr(self, "_ghost_weight", None)
            if gw is not None and len(gw) >= n:
                active_mask = self.alive[:n] | (gw[:n] > 0.0)
                orig_ids = np.flatnonzero(active_mask).astype(np.int32)
            else:
                orig_ids = np.arange(n, dtype=np.int32)

        pts = self.centers[orig_ids].astype(np.float64, copy=True)
        n_active = len(pts)
        w_f = float(self.width)
        h_f = float(self.height)
        hw = 0.5 * w_f
        hh = 0.5 * h_f

        blocks_pts = [pts]
        blocks_w = [np.zeros(n_active, dtype=np.float64)]

        # Primary wound phantoms right after active cells
        phantoms = self._wound_phantoms
        n_ph = len(phantoms) if phantoms is not None else 0
        ph_w = getattr(self, "_wound_phantom_weights", None)
        if ph_w is None or len(ph_w) != n_ph:
            ph_w = np.zeros(n_ph, dtype=np.float64)
        ph_start = n_active
        if n_ph > 0:
            blocks_pts.append(np.asarray(phantoms, dtype=np.float64))
            blocks_w.append(np.asarray(ph_w, dtype=np.float64))

        # Mirror active cells across all 4 frame borders + 4 quadrant corners
        if n_active > 0:
            cell_mirrors = [
                np.column_stack([-pts[:, 0], pts[:, 1]]),
                np.column_stack([2.0 * w_f - pts[:, 0], pts[:, 1]]),
                np.column_stack([pts[:, 0], -pts[:, 1]]),
                np.column_stack([pts[:, 0], 2.0 * h_f - pts[:, 1]]),
            ]
            m_tl = (pts[:, 0] < hw) & (pts[:, 1] < hh)
            m_tr = (pts[:, 0] >= hw) & (pts[:, 1] < hh)
            m_bl = (pts[:, 0] < hw) & (pts[:, 1] >= hh)
            m_br = (pts[:, 0] >= hw) & (pts[:, 1] >= hh)
            if np.any(m_tl):
                cell_mirrors.append(np.column_stack([-pts[m_tl, 0], -pts[m_tl, 1]]))
            if np.any(m_tr):
                cell_mirrors.append(np.column_stack([2.0 * w_f - pts[m_tr, 0], -pts[m_tr, 1]]))
            if np.any(m_bl):
                cell_mirrors.append(np.column_stack([-pts[m_bl, 0], 2.0 * h_f - pts[m_bl, 1]]))
            if np.any(m_br):
                cell_mirrors.append(np.column_stack([2.0 * w_f - pts[m_br, 0], 2.0 * h_f - pts[m_br, 1]]))
            for cm in cell_mirrors:
                blocks_pts.append(cm)
                blocks_w.append(np.zeros(len(cm), dtype=np.float64))

        # Mirror edge-adjacent phantoms with identical weights so every phantom
        # touching a frame edge has a strictly bounded symmetric power cell.
        if n_ph > 0:
            p_arr = blocks_pts[1]
            pw_arr = blocks_w[1]
            mx = 0.35 * w_f
            my = 0.35 * h_f
            for mask, mirror_fn in (
                (p_arr[:, 0] < mx, lambda a: np.column_stack([-a[:, 0], a[:, 1]])),
                (p_arr[:, 0] > w_f - mx, lambda a: np.column_stack([2.0 * w_f - a[:, 0], a[:, 1]])),
                (p_arr[:, 1] < my, lambda a: np.column_stack([a[:, 0], -a[:, 1]])),
                (p_arr[:, 1] > h_f - my, lambda a: np.column_stack([a[:, 0], 2.0 * h_f - a[:, 1]])),
            ):
                if np.any(mask):
                    blocks_pts.append(mirror_fn(p_arr[mask]))
                    blocks_w.append(pw_arr[mask])

        all_pts = np.vstack(blocks_pts)
        all_w = np.concatenate(blocks_w)
        return all_pts, all_w, orig_ids, n_active, ph_start, n_ph

    def _prune_phantoms_from_regions(
        self,
        vertices: np.ndarray,
        site_regions: dict[int, list[int]],
        ph_start: int,
        n_ph: int,
    ) -> None:
        """Silently drop wound phantoms whose visible power-cell area is 0.

        Because a site with empty clipped power cell contributes identically
        0 pixels to every cell polygon inside ``[0, W-1] x [0, H-1]``, dropping
        it produces zero discontinuity. When all phantoms vanish, wound
        attraction shuts off cleanly.
        """
        if n_ph <= 0 or self._wound_phantoms is None or len(self._wound_phantoms) != n_ph:
            return
        x_hi = float(self.width - 1)
        y_hi = float(self.height - 1)
        keep = np.zeros(n_ph, dtype=bool)
        for k in range(n_ph):
            reg = site_regions.get(ph_start + k, [])
            if not reg:
                continue
            if -1 in reg:
                # Unbounded phantom: keep unless no vertices exist
                keep[k] = len(reg) > 1
                continue
            if len(reg) >= 3:
                clipped = _clip_polygon_to_box(vertices[reg].copy(), 0.0, 0.0, x_hi, y_hi)
                if len(clipped) >= 3 and _poly_area(clipped) > 1e-3:
                    keep[k] = True

        if np.all(keep):
            return
        if not np.any(keep):
            self._wound_phantoms = None
            self._wound_phantom_weights = None
            self._phantom_seeds = None
            self.wound_region = None
            self._wound_mask = None
        else:
            self._wound_phantoms = self._wound_phantoms[keep]
            if self._wound_phantom_weights is not None:
                self._wound_phantom_weights = self._wound_phantom_weights[keep]
            self._phantom_seeds = self._wound_phantoms

    def _prune_empty_wound_phantoms(self) -> None:
        """Lightweight power-hull prune for fast_forward chunks without full render."""
        if self._wound_phantoms is None or len(self._wound_phantoms) == 0:
            return
        weights = getattr(self, "_wound_phantom_weights", None)
        if weights is None or not np.any(weights < -1.0):
            return
        all_pts, all_w, orig_ids, n_active, ph_start, n_ph = self._build_power_voronoi_inputs()
        if n_active == 0 or n_ph == 0:
            return
        ph_indices = np.arange(ph_start, ph_start + n_ph, dtype=np.int32)
        vor, site_regions = _compute_power_diagram_2d(
            all_pts, all_w, ph_indices, n_cell_sites=0, n_orig_cells=self.n_cells,
        )
        self._prune_phantoms_from_regions(vor.vertices, site_regions, ph_start, n_ph)

    def _wound_phantom_seeds(self) -> np.ndarray | None:
        """Return persistent phantom seeds inside the wound to bound the Voronoi.

        Phantoms are initialized on ``create_wound()`` inside ``_wound_mask``
        and smoothly yield away from approaching cells during ``step(dt)``.
        They act as Voronoi-only seeds — not rendered, not counted as cells.
        """
        if self._wound_mask is None or self.wound_region is None:
            self._wound_phantoms = None
            return None
        if self._wound_phantoms is None:
            self._init_wound_phantoms()
        if self._wound_phantoms is None or len(self._wound_phantoms) == 0:
            return None
        return self._wound_phantoms

    # ---- Temperature response ----

    def _temp_rate_factor(self) -> float:
        """Temperature-dependent rate scaling for mammalian tissue.

        Optimal at 37°C. Q10 ~ 2.0 for cell biology processes.
        Cold arrest below 10°C, heat shock above 42°C.
        """
        return self._temp_q10_factor()

    # ---- Dynamics steps ----

    def step(self, dt: float = 1.0):
        """Advance simulation by one timestep.

        1. Compute forces (wound attraction, random walk, neighbor repulsion)
        2. Move centroids
        3. Colonize ghost cells near leading edge (wound closure)
        4. Handle division and apoptosis
        5. Recompute Voronoi tessellation
        """
        # Fluidics fixation latch: skip biology updates entirely once
        # the sample has been fixed. Bleach + chromatic continue
        # downstream because they live in the render pipeline, not
        # step(). Matches real PFA-fixed sample behavior.
        if getattr(self, "_fluidics_fixed", False):
            self._time += dt  # advance clock so dose-budget still ticks
            return

        # Scale effective dt by temperature factor
        temp_factor = self._temp_rate_factor()
        effective_dt = dt * temp_factor

        self._migrate(effective_dt)
        self._update_wound_phantoms(effective_dt)
        self._colonize_ghosts()

        # Homeostatic feedback: adjust rates to maintain target cell count
        if self.homeostatic:
            self._homeostatic_step(effective_dt)
        else:
            if self.division_rate > 0:
                self._divide(effective_dt)
            if self.apoptosis_rate > 0:
                self._apoptose(effective_dt)

        # Update fluorescence intensities before re-rendering
        if self._nuc_dynamics is not None or self._mem_dynamics is not None:
            self._apply_fluorescence_dynamics()

        # SLM-driven gene induction (updates nucleus_intensity based on illumination)
        self._apply_gene_induction()

        # SLM-driven photoconversion (permanent green→red switch)
        self._apply_photoconversion()

        # SLM-driven laser ablation (cell killing + wound healing)
        self._apply_laser_ablation()

        # Auto-couple Perfusion device to drug-dependent reporters
        self._sync_perfusion_drug_state(effective_dt)
        self._sync_fluidics_state(effective_dt)

        # Drug-induced nuclear translocation (NF-kB, etc.)
        self._apply_translocation(effective_dt)

        # Z-drift: tissue plane moves, causing defocus unless agent refocuses
        self._accumulate_z_drift(dt)

        # Extension hooks (FUCCI, lysosomes, stress granules, etc.)
        for hook in self._step_hooks:
            hook(effective_dt)

        self._recompute_tissue()
        # Render cache invalidated by _recompute_tissue — lazy re-render
        # on next snap_frame(). This avoids expensive rendering during
        # background dynamics or rapid stepping.
        self.frame_count += 1
        self._time += dt

    def fast_forward(self, dt: float):
        """Advance dynamics & reporter hooks across ``dt`` with a single final Voronoi rebuild.

        Avoids rebuilding the full Voronoi tessellation dozens of times during
        lazy wellplate catch-up, cutting 600s catch-up from 1-2.5s down to <150ms.
        """
        dt = float(dt)
        if dt <= 0.0:
            return
        if getattr(self, "_fluidics_fixed", False):
            self._time += dt
            return

        temp_factor = self._temp_rate_factor()
        # Advance continuous hooks & dynamics in bounded coarse chunks
        n_chunks = min(20, max(1, int(np.ceil(dt / 5.0))))
        chunk_dt = dt / n_chunks

        for chunk_idx in range(n_chunks):
            eff_chunk = chunk_dt * temp_factor
            # Bound per-chunk migration dt so large lags close wounds cleanly without overshoot
            mig_dt = min(eff_chunk, 6.0)
            has_motion = (
                self.wound_region is not None
                or self.random_motility > 0
                or float(getattr(self, "_galvanotaxis_strength", 0.0)) > 0.0
            )
            if has_motion:
                self._migrate(mig_dt, max_sub=6 if self._wound_mask is not None else 3)
                if self._wound_mask is not None:
                    self._update_wound_phantoms(mig_dt, max_sub=6)
                    if (chunk_idx + 1) % 5 == 0 or chunk_idx == n_chunks - 1:
                        self._prune_empty_wound_phantoms()
                    self._colonize_ghosts()
            elif self.division_rate > 0 or len(self._step_hooks) > 0:
                # Light steric relaxation for dividing/dynamic monolayers
                self._migrate(min(mig_dt, 1.0), max_sub=1)

            if self.homeostatic:
                self._homeostatic_step(min(eff_chunk, 5.0))
            else:
                if self.division_rate > 0:
                    self._divide(min(eff_chunk, 5.0))
                if self.apoptosis_rate > 0:
                    self._apoptose(min(eff_chunk, 5.0))

            if self._nuc_dynamics is not None or self._mem_dynamics is not None:
                self._apply_fluorescence_dynamics()

            self._sync_perfusion_drug_state(eff_chunk)
            self._sync_fluidics_state(eff_chunk)
            self._apply_translocation(eff_chunk)

            # Sub-chunk lightweight FUCCI cell-cycle hooks at <= 4.0 so short M-phase is
            # never skipped; run other reporter hooks (lipid_droplet, stress_granule)
            # once per chunk to keep 600s catch-up under ~200 ms.
            if self._step_hooks:
                if getattr(self, "_fucci_enabled", False):
                    n_h = min(10, max(1, int(np.ceil(eff_chunk / 4.0))))
                else:
                    n_h = 1
                h_dt = eff_chunk / n_h
                for _ in range(n_h):
                    for hook in self._step_hooks:
                        hook(h_dt)

        self._accumulate_z_drift(dt)
        self._recompute_tissue()
        self.frame_count += n_chunks
        self._time += dt

    def step_autonomous(self, dt: float = 1.0):
        """Advance simulation without SLM-dependent effects.

        Used by RealtimeEngine for background dynamics. Skips gene induction
        and photoconversion (which are observation-coupled via SLM mask).
        Migration, cell cycle, FUCCI, Z-drift all advance normally.
        """
        temp_factor = self._temp_rate_factor()
        effective_dt = dt * temp_factor

        self._migrate(effective_dt)
        self._update_wound_phantoms(effective_dt)
        self._colonize_ghosts()

        if self.homeostatic:
            self._homeostatic_step(effective_dt)
        else:
            if self.division_rate > 0:
                self._divide(effective_dt)
            if self.apoptosis_rate > 0:
                self._apoptose(effective_dt)

        if self._nuc_dynamics is not None or self._mem_dynamics is not None:
            self._apply_fluorescence_dynamics()

        # SLM-driven effects are continuous illumination — apply in background
        self._apply_gene_induction()
        self._apply_photoconversion()
        self._apply_laser_ablation()

        # Auto-couple Perfusion device to drug-dependent reporters
        self._sync_perfusion_drug_state(effective_dt)
        self._sync_fluidics_state(effective_dt)

        # Translocation is drug-coupled (not SLM), so advance it
        self._apply_translocation(effective_dt)

        # Extension hooks (FUCCI, lysosomes, stress granules, etc.)
        for hook in self._step_hooks:
            hook(effective_dt)

        self._accumulate_z_drift(dt)

        self._recompute_tissue()
        # Lazy rendering — snap_frame() will re-render on next call
        self.frame_count += 1
        self._time += dt

    def _colonize_ghosts(self):
        """Gradual wound closure via ghost weight decay.

        Ghost cells stay in the Voronoi tessellation with a decaying weight.
        As weight decays, the ghost centroid moves toward its nearest alive
        neighbor, effectively shrinking the ghost's Voronoi region and letting
        alive neighbors expand into the wound gap.

        When weight reaches 0, the ghost centroid is placed on top of its
        nearest alive neighbor (zero-area Voronoi region = effectively removed).
        No new tiny cells are created — existing cells grow to fill the gap.
        """
        ghost_indices = np.where(~self.alive[:self.n_cells])[0]
        if len(ghost_indices) == 0:
            return

        alive_indices = np.where(self.alive[:self.n_cells])[0]
        if len(alive_indices) == 0:
            return

        alive_centers = self.centers[alive_indices]

        # Weight decay rate: faster migration = faster wound closure
        decay_rate = 0.03 * max(1.0, self.migration_speed / 5.0)

        for gi in ghost_indices:
            if gi >= len(self._ghost_weight):
                continue

            # Decay weight
            self._ghost_weight[gi] = max(0.0, self._ghost_weight[gi] - decay_rate)

            # Find nearest alive neighbor
            gx, gy = self.centers[gi]
            dists = np.sqrt((alive_centers[:, 0] - gx)**2 +
                            (alive_centers[:, 1] - gy)**2)
            nearest_alive = alive_indices[dists.argmin()]
            nx, ny = self.centers[nearest_alive]

            # Interpolate ghost centroid toward alive neighbor based on weight
            # weight=1.0 → ghost stays at original position (full gap)
            # weight=0.0 → ghost overlaps alive neighbor (zero-area region)
            w = self._ghost_weight[gi]
            if w <= 0:
                # Ghost fully absorbed — place on top of nearest alive cell
                self.centers[gi] = self.centers[nearest_alive].copy()
            else:
                # Gradual drift: move a fraction toward the alive neighbor
                t = 1.0 - w  # interpolation parameter (0→original, 1→neighbor)
                # Use the original position saved when cell died
                # Since we drift incrementally, just move the centroid
                dx = nx - gx
                dy = ny - gy
                step = (1.0 - w) * 0.15  # accelerates as weight drops
                self.centers[gi, 0] += dx * step
                self.centers[gi, 1] += dy * step

    def _ensure_motility_state(self) -> None:
        """Ensure per-cell OU motility & galvanotaxis velocity arrays match n_cells."""
        n = self.n_cells
        if not hasattr(self, "_motility_vel") or self._motility_vel is None:
            self._motility_vel = np.zeros((n, 2), dtype=float)
            self._motility_initialized = False
        elif len(self._motility_vel) < n:
            pad = np.zeros((n - len(self._motility_vel), 2), dtype=float)
            self._motility_vel = np.vstack([self._motility_vel, pad])
        if not hasattr(self, "_galvano_lat_vel") or self._galvano_lat_vel is None:
            self._galvano_lat_vel = np.zeros(n, dtype=float)
        elif len(self._galvano_lat_vel) < n:
            pad = np.zeros(n - len(self._galvano_lat_vel), dtype=float)
            self._galvano_lat_vel = np.concatenate([self._galvano_lat_vel, pad])

    def _migrate(self, dt: float, max_sub: int | None = None):
        """Move cells smoothly based on overdamped forces and persistent OU motility.

        Uses temporally correlated Ornstein-Uhlenbeck motility (tau ~ 8 sim units)
        instead of uncorrelated frame-to-frame white noise, plus sub-stepped
        steric neighbor repulsion so cells glide organically without jitter or
        Voronoi bisector whipping.

        If an SLM stimulation mask is active, cells whose centroid falls
        under illuminated pixels have their migration speed multiplied by
        ``stim_speed_multiplier`` (default 2x).
        """
        dt = float(max(dt, 0.0))
        if dt <= 0.0:
            return

        n = self.n_cells
        self._ensure_motility_state()

        # 1. Update temporally correlated Ornstein-Uhlenbeck motility velocity once per step
        tau_mot = 8.0
        if self.random_motility > 0:
            sigma_v = 0.30 * float(self.random_motility)
            if not getattr(self, "_motility_initialized", False):
                self._motility_vel[:n] = self.rng.normal(0.0, sigma_v * 0.6, (n, 2))
                self._motility_initialized = True
            decay = float(np.exp(-dt / tau_mot))
            innov = sigma_v * float(np.sqrt(max(0.0, 1.0 - decay * decay)))
            self._motility_vel[:n] = (
                self._motility_vel[:n] * decay
                + self.rng.normal(0.0, innov, (n, 2))
            )
        else:
            self._motility_vel[:n] = 0.0

        # Smooth lateral Ornstein-Uhlenbeck component for galvanotaxis
        galvano_strength = float(getattr(self, "_galvanotaxis_strength", 0.0))
        field_vec = None
        perp_vec = None
        if galvano_strength > 0.0:
            elec_label = self.state_devices.get("Electrode", {}).get("label", "Off")
            field_vec = _ELECTRODE_VECTORS.get(elec_label)
            if field_vec is not None:
                perp_vec = np.array([-field_vec[1], field_vec[0]])
                noise_frac = float(getattr(self, "_galvanotaxis_noise", 0.3))
                g_decay = float(np.exp(-dt / 6.0))
                g_sigma = galvano_strength * noise_frac * 0.55
                g_innov = g_sigma * float(np.sqrt(max(0.0, 1.0 - g_decay * g_decay)))
                self._galvano_lat_vel[:n] = (
                    self._galvano_lat_vel[:n] * g_decay
                    + self.rng.normal(0.0, g_innov, n)
                )

        # Perfusion-drug pro-migratory factor (set by _sync_perfusion_drug_state)
        perf_factor = float(getattr(self, "_perfusion_migration_factor", 1.0))

        # Sub-step overdamped mechanics for unconditionally smooth, non-oscillating motion
        n_sub = max(1, int(np.ceil(dt / 0.25)))
        if max_sub is not None:
            n_sub = min(n_sub, max(1, int(max_sub)))
        sub_dt = dt / n_sub
        margin = 10.0
        wall_pad = 8.0
        alive_mask = self.alive[:n]
        alive_idx = np.flatnonzero(alive_mask)
        if len(alive_idx) == 0:
            return
        base_n = n if self._wound_mask is not None else len(alive_idx)
        expected_spacing = float(np.sqrt((self.width * self.height) / max(1, base_n)))
        max_sub_disp = min(2.8, 0.18 * expected_spacing)

        # Precompute gentle Lloyd centroidal tension (SPV epithelial elasticity)
        # so Voronoi seeds stay organically centered within their cell bodies,
        # preventing eccentric sliver polygons and sudden T1 boundary jumps.
        has_centroids = (
            hasattr(self, "cell_centroids")
            and len(self.cell_centroids) >= n
            and self._wound_mask is None
        )

        has_wound_mig = self.wound_region is not None and self.migration_speed > 0
        w_f = float(self.width)
        h_f = float(self.height)
        low_b = margin + wall_pad
        hi_x = w_f - margin - wall_pad
        hi_y = h_f - margin - wall_pad
        inv_wp = 0.35 / wall_pad

        for _ in range(n_sub):
            repulsion_forces = self._batch_neighbor_repulsion()
            c_alive = self.centers[alive_idx]
            forces = repulsion_forces[alive_idx].copy()

            if self._stim_mask is not None:
                pxs = np.clip(c_alive[:, 0].astype(np.intp), 0, self.width - 1)
                pys = np.clip(c_alive[:, 1].astype(np.intp), 0, self.height - 1)
                speed_mult = np.where(
                    self._stim_mask[pys, pxs], float(self.stim_speed_multiplier), 1.0
                )
            else:
                speed_mult = None

            # Gentle centroidal relaxation (only in confluent non-wound tissues)
            if has_centroids:
                dc = self.cell_centroids[alive_idx] - c_alive
                dc_n = np.hypot(dc[:, 0], dc[:, 1])
                valid_dc = dc_n > 1e-4
                if np.any(valid_dc):
                    lloyd_cap = np.minimum(dc_n[valid_dc] * 0.10, 1.2)
                    forces[valid_dc] += dc[valid_dc] * (lloyd_cap / dc_n[valid_dc])[:, None]

            # Directed migration toward wound (scaled by perfusion drug)
            if has_wound_mig:
                mig_scale = float(self.migration_speed) * perf_factor
                for k_i, i in enumerate(alive_idx):
                    wf = self._wound_attraction(int(i))
                    if wf[0] != 0.0 or wf[1] != 0.0:
                        sm = float(speed_mult[k_i]) if speed_mult is not None else 1.0
                        forces[k_i, 0] += wf[0] * mig_scale * sm
                        forces[k_i, 1] += wf[1] * mig_scale * sm

            # Smooth persistent OU motility
            if self.random_motility > 0:
                if speed_mult is not None:
                    forces += self._motility_vel[alive_idx] * speed_mult[:, None]
                else:
                    forces += self._motility_vel[alive_idx]

            # Galvanotaxis: directed migration in electric field (toward cathode)
            if field_vec is not None:
                forces += field_vec[None, :] * galvano_strength + perp_vec[None, :] * self._galvano_lat_vel[alive_idx, None]

            # Gentle soft boundary cushion prevents hard-wall pinning jumps
            cx_a = c_alive[:, 0]
            cy_a = c_alive[:, 1]
            forces[:, 0] += np.maximum(0.0, low_b - cx_a) * inv_wp
            forces[:, 0] -= np.maximum(0.0, cx_a - hi_x) * inv_wp
            forces[:, 1] += np.maximum(0.0, low_b - cy_a) * inv_wp
            forces[:, 1] -= np.maximum(0.0, cy_a - hi_y) * inv_wp

            disp = forces * sub_dt
            disp_norm = np.hypot(disp[:, 0], disp[:, 1])
            over = disp_norm > max_sub_disp
            if np.any(over):
                disp[over] *= (max_sub_disp / disp_norm[over])[:, None]

            new_c = c_alive + disp
            np.clip(new_c[:, 0], margin, w_f - margin, out=new_c[:, 0])
            np.clip(new_c[:, 1], margin, h_f - margin, out=new_c[:, 1])
            self.centers[alive_idx] = new_c

    def _wound_attraction(self, cell_idx: int) -> np.ndarray:
        """Compute smooth C1-continuous attraction force into the wound gap.

        Cells outside the wound edge are pulled inward with strength decaying
        smoothly into the monolayer; cells migrating inside the wound continue
        gliding smoothly toward the wound centerline and taper gently to zero
        near the centerline so opposing sheets meet cleanly without pile-up or
        boundary discontinuities.
        """
        if self._wound_mask is None:
            return np.zeros(2)

        px, py = float(self.centers[cell_idx, 0]), float(self.centers[cell_idx, 1])
        shape, center, size = self.wound_region
        cx, cy = float(center[0]), float(center[1])
        expected_spacing = float(np.sqrt((self.width * self.height) / max(1, self.n_cells)))
        taper_c = max(22.0, 0.72 * expected_spacing)

        if shape == "rectangle":
            w, h = float(size[0]), float(size[1])
            vertical = h >= w

            if vertical:
                dx_c = cx - px
                abs_dx = abs(dx_c)
                dx_out = max(0.0, abs_dx - 0.5 * w)
                dy_out = max(0.0, abs(py - cy) - 0.5 * h)
                reach = max(0.65 * w, 2.2 * expected_spacing)
                dist_out = float(np.hypot(dx_out, dy_out))
                if dist_out >= reach:
                    return np.zeros(2)

                # Smooth centerline taper (0 at centerline, 1 past taper_c)
                u_c = min(1.0, abs_dx / taper_c)
                s_in = u_c * u_c * (3.0 - 2.0 * u_c)
                # Smooth outer monolayer falloff (1 at wound edge, 0 at reach)
                u_out = 1.0 - dist_out / reach
                s_out = u_out * u_out * (3.0 - 2.0 * u_out)

                if dy_out <= 0.0:
                    if abs_dx < 1e-4:
                        return np.zeros(2)
                    dir_x = 1.0 if dx_c > 0.0 else -1.0
                    # Smooth 0.32 speed scale gives realistic collective closure
                    # across long timelapses without crushing leading-edge cells.
                    return np.array([dir_x * 0.32 * s_in * s_out, 0.0])
                target_x = cx
                target_y = float(np.clip(py, cy - 0.5 * h, cy + 0.5 * h))
                vx, vy = target_x - px, target_y - py
                vn = float(np.hypot(vx, vy))
                if vn < 1e-4:
                    return np.zeros(2)
                return np.array([vx / vn, vy / vn]) * (0.32 * s_out)
            else:
                dy_c = cy - py
                abs_dy = abs(dy_c)
                dy_out = max(0.0, abs_dy - 0.5 * h)
                dx_out = max(0.0, abs(px - cx) - 0.5 * w)
                reach = max(0.65 * h, 2.2 * expected_spacing)
                dist_out = float(np.hypot(dx_out, dy_out))
                if dist_out >= reach:
                    return np.zeros(2)

                u_c = min(1.0, abs_dy / taper_c)
                s_in = u_c * u_c * (3.0 - 2.0 * u_c)
                u_out = 1.0 - dist_out / reach
                s_out = u_out * u_out * (3.0 - 2.0 * u_out)

                if dx_out <= 0.0:
                    if abs_dy < 1e-4:
                        return np.zeros(2)
                    dir_y = 1.0 if dy_c > 0.0 else -1.0
                    return np.array([0.0, dir_y * 0.32 * s_in * s_out])
                target_x = float(np.clip(px, cx - 0.5 * w, cx + 0.5 * w))
                target_y = cy
                vx, vy = target_x - px, target_y - py
                vn = float(np.hypot(vx, vy))
                if vn < 1e-4:
                    return np.zeros(2)
                return np.array([vx / vn, vy / vn]) * (0.32 * s_out)

        elif shape == "circle":
            r = float(size[0] if isinstance(size, tuple) else size)
            vx, vy = cx - px, cy - py
            dist = float(np.hypot(vx, vy))
            if dist < 1e-4 or dist > r * 2.2:
                return np.zeros(2)
            u_c = min(1.0, dist / taper_c)
            s_in = u_c * u_c * (3.0 - 2.0 * u_c)
            d_out = max(0.0, dist - r)
            u_out = max(0.0, 1.0 - d_out / max(r * 1.2, 1.0))
            s_out = u_out * u_out * (3.0 - 2.0 * u_out)
            return np.array([vx / dist, vy / dist]) * (0.32 * s_in * s_out)

        elif shape == "mask":
            phantoms = self._wound_phantoms
            if phantoms is None or len(phantoms) == 0:
                return np.zeros(2)
            dx = phantoms[:, 0] - px
            dy = phantoms[:, 1] - py
            dists = np.hypot(dx, dy)
            d_min = float(dists.min())
            reach = max(3.0 * expected_spacing, 95.0)
            if d_min >= reach:
                return np.zeros(2)
            # Local Gaussian attraction toward remaining undissolved phantoms so
            # surrounding cells polarize perpendicular to ANY arbitrary wound shape
            # (circle, star, curved strip, or multiple disjoint micro-wounds).
            sigma_r = max(1.35 * expected_spacing, 30.0)
            kw = np.exp(-0.5 * (dists / sigma_r) ** 2)
            ph_w = getattr(self, "_wound_phantom_weights", None)
            if ph_w is not None and len(ph_w) == len(phantoms):
                d_exp2 = max(expected_spacing * expected_spacing, 1.0)
                kw = kw * np.clip(np.exp(ph_w / (0.65 * d_exp2)), 0.15, 1.0)
            w_sum = float(kw.sum())
            if w_sum <= 1e-8:
                return np.zeros(2)
            vx = float((dx * kw).sum() / w_sum)
            vy = float((dy * kw).sum() / w_sum)
            vn = float(np.hypot(vx, vy))
            if vn < 1e-4:
                return np.zeros(2)
            # Smooth outer reach falloff and gentle inner center taper (zero pile-up)
            u_out = max(0.0, 1.0 - d_min / reach)
            s_out = u_out * u_out * (3.0 - 2.0 * u_out)
            u_in = min(1.0, vn / max(0.45 * expected_spacing, 10.0))
            s_in = u_in * u_in * (3.0 - 2.0 * u_in)
            return np.array([vx / vn, vy / vn]) * (0.36 * s_in * s_out)

        return np.zeros(2)

    def _batch_neighbor_repulsion(self) -> np.ndarray:
        """Compute smooth two-zone steric neighbor repulsion via KDTree (O(N log N)).

        Combines a gentle outer monolayer-spacing push with a stronger smooth
        quadratic inner steric core barrier so cells never crush within a few
        pixels of each other (which otherwise causes rapid Voronoi bisector
        rotation and frame-to-frame boundary/nucleus jumping).
        """
        forces = np.zeros((self.n_cells, 2))
        alive_mask = self.alive[:self.n_cells]
        n_alive = int(alive_mask.sum())
        if n_alive < 2:
            return forces

        alive_idx = np.where(alive_mask)[0]
        alive_centers = self.centers[alive_idx]

        # When a wound is present, use total tissue cell count for the true
        # monolayer spacing rather than inflating spacing due to empty wound area.
        base_n = self.n_cells if self._wound_mask is not None else n_alive
        expected_spacing = float(np.sqrt((self.width * self.height) / max(1, base_n)))
        r_outer = expected_spacing * 0.85
        r_core = expected_spacing * 0.58

        tree = cKDTree(alive_centers)
        pairs = tree.query_pairs(r_outer, output_type='ndarray')
        if len(pairs) == 0:
            return forces

        # Vectorized pairwise force computation
        ci = alive_centers[pairs[:, 0]]
        cj = alive_centers[pairs[:, 1]]
        delta = ci - cj  # direction from j to i
        dist = np.sqrt((delta ** 2).sum(axis=1))

        # Filter out near-zero distances
        valid = dist > 0.1
        if not np.any(valid):
            return forces
        pairs = pairs[valid]
        delta = delta[valid]
        dist = dist[valid]

        u_outer = (r_outer - dist) / r_outer
        u_core = np.maximum(0.0, (r_core - dist) / r_core)
        k_core = max(3.5, 1.8 * float(self.migration_speed))
        mag = 0.65 * u_outer + k_core * (u_core * u_core)

        fx = (delta[:, 0] / dist) * mag
        fy = (delta[:, 1] / dist) * mag

        # Accumulate forces (Newton's 3rd law: equal and opposite)
        alive_forces = np.zeros((len(alive_idx), 2))
        np.add.at(alive_forces[:, 0], pairs[:, 0], fx)
        np.add.at(alive_forces[:, 1], pairs[:, 0], fy)
        np.add.at(alive_forces[:, 0], pairs[:, 1], -fx)
        np.add.at(alive_forces[:, 1], pairs[:, 1], -fy)

        # Smoothly cap per-cell repulsion magnitude for overdamped stability
        max_rep = max(4.5, 2.2 * float(self.migration_speed))
        fnorm = np.hypot(alive_forces[:, 0], alive_forces[:, 1])
        over = fnorm > max_rep
        if np.any(over):
            alive_forces[over] *= (max_rep / fnorm[over])[:, None]

        # Map back to full array
        forces[alive_idx] = alive_forces
        return forces

    def _divide(self, dt: float):
        """Probabilistic cell division."""
        new_centers = []
        new_alive = []
        new_has_nuc = []
        new_has_mem = []
        new_nuc_int = []
        new_mem_int = []
        new_parent_idx = []

        for i in range(self.n_cells):
            if not self.alive[i]:
                continue

            if self.rng.random() < self.division_rate * dt:
                # Cell divides: create daughter cell nearby
                angle = self.rng.uniform(0, 2 * np.pi)
                offset = 5.0  # daughter placed 5px away
                new_center = self.centers[i] + np.array([np.cos(angle), np.sin(angle)]) * offset

                # Keep within bounds
                new_center[0] = np.clip(new_center[0], 10, self.width - 10)
                new_center[1] = np.clip(new_center[1], 10, self.height - 10)

                new_centers.append(new_center)
                new_alive.append(True)
                new_has_nuc.append(self.has_nucleus_marker[i])
                new_has_mem.append(self.has_membrane_marker[i])
                new_nuc_int.append(self.nucleus_intensity[i])
                new_mem_int.append(self.membrane_intensity[i])
                new_parent_idx.append(i)

        if new_centers:
            n_new = len(new_centers)
            self.centers = np.vstack([self.centers, np.array(new_centers)])
            self.alive = np.concatenate([self.alive, np.array(new_alive)])
            self.has_nucleus_marker = np.concatenate([self.has_nucleus_marker, np.array(new_has_nuc)])
            self.has_membrane_marker = np.concatenate([self.has_membrane_marker, np.array(new_has_mem)])
            self.nucleus_intensity = np.concatenate([self.nucleus_intensity, np.array(new_nuc_int)])
            self.membrane_intensity = np.concatenate([self.membrane_intensity, np.array(new_mem_int)])
            self.cell_gray = np.concatenate([self.cell_gray,
                self.rng.uniform(100, 155, n_new).astype(np.uint8)])
            self.apoptosis_stage = np.concatenate([self.apoptosis_stage,
                np.zeros(n_new, dtype=int)])
            self._renderable = np.concatenate([self._renderable,
                np.ones(n_new, dtype=bool)])
            # Nucleus morphology for new cells
            self._nuc_offset_frac = np.concatenate([self._nuc_offset_frac,
                self.rng.uniform(0.0, 0.3, n_new)])
            self._nuc_offset_angle = np.concatenate([self._nuc_offset_angle,
                self.rng.uniform(0, 2 * np.pi, n_new)])
            self._nuc_aspect = np.concatenate([self._nuc_aspect,
                self.rng.uniform(1.0, 1.3, n_new)])
            self._nuc_orient = np.concatenate([self._nuc_orient,
                self.rng.uniform(0, np.pi, n_new)])
            # Laser ablation arrays (new daughters start undamaged)
            if getattr(self, '_ablation_enabled', False):
                self._laser_damage = np.concatenate([self._laser_damage,
                    np.zeros(n_new)])
                self._ablated = np.concatenate([self._ablated,
                    np.zeros(n_new, dtype=bool)])
            # Photoconversion: daughters inherit parent's converted state
            if getattr(self, '_photoconversion_enabled', False):
                daughter_conv = np.array([self._converted[pi] for pi in new_parent_idx])
                self._converted = np.concatenate([self._converted, daughter_conv])
                self._conversion_exposure = np.concatenate([
                    self._conversion_exposure, np.zeros(n_new, dtype=int)])
            # Ghost weight for wound healing
            self._ghost_weight = np.concatenate([self._ghost_weight,
                np.ones(n_new)])
            # FUCCI geminin intensity (new daughters start in G1 → 0.05)
            if hasattr(self, '_geminin_intensity'):
                gem_vals = getattr(self, '_fucci_geminin_intensity_values',
                                   {0: 0.05, 1: 0.25, 2: 0.85, 3: 0.95})
                self._geminin_intensity = np.concatenate([
                    self._geminin_intensity,
                    np.full(n_new, gem_vals.get(0, 0.05))])
            self.n_cells += n_new

    def _apoptose(self, dt: float):
        """Probabilistic cell death with visible stages.

        Cells progress through apoptosis stages:
          0 → healthy
          1 → early apoptosis (slight shrinkage, nucleus brightens)
          2 → mid apoptosis (more shrinkage, nucleus condensing)
          3 → late apoptosis (small, bright nucleus, membrane breaking)
          4 → dead/ghost (invisible, holds Voronoi space)

        At each step, healthy cells may initiate apoptosis, and cells
        already dying advance one stage.
        """
        for i in range(self.n_cells):
            if not self.alive[i]:
                continue

            if self.apoptosis_stage[i] > 0:
                # Advance existing apoptosis
                self.apoptosis_stage[i] += 1
                stage = self.apoptosis_stage[i]

                if stage > self.apoptosis_max_stage:
                    # Cell dies (becomes ghost)
                    self.alive[i] = False
                    self._renderable[i] = False
                    self.apoptosis_stage[i] = 0
                else:
                    # Nucleus condenses (brighter)
                    if self.has_nucleus_marker[i]:
                        self.nucleus_intensity[i] = min(1.0, self.nucleus_intensity[i] * 1.15)

            elif self.rng.random() < self.apoptosis_rate * dt:
                # Initiate apoptosis
                self.apoptosis_stage[i] = 1

    def _homeostatic_step(self, dt: float):
        """Feedback-controlled division and apoptosis to maintain target cell count.

        Uses proportional control: when alive count exceeds target, increase
        apoptosis rate; when below target, increase division rate.  Dead (ghost)
        cells are recycled as daughter positions to cap array growth.
        """
        n_alive = int(self.alive.sum())
        error = n_alive - self.target_cells  # positive = too many cells

        # Proportional gain: 0.002 per cell of error
        gain = 0.002
        div_rate = max(0.0, self._homeostatic_base_div - gain * error)
        apo_rate = max(0.0, self._homeostatic_base_apo + gain * error)

        # Division with ghost recycling
        ghost_indices = list(np.where(~self.alive & ~self._renderable)[0])
        for i in range(self.n_cells):
            if not self.alive[i]:
                continue
            if self.rng.random() < div_rate * dt:
                angle = self.rng.uniform(0, 2 * np.pi)
                new_center = self.centers[i] + np.array([
                    np.cos(angle), np.sin(angle)
                ]) * 5.0
                new_center[0] = np.clip(new_center[0], 10, self.width - 10)
                new_center[1] = np.clip(new_center[1], 10, self.height - 10)

                if ghost_indices:
                    # Recycle a ghost cell slot
                    gi = ghost_indices.pop()
                    self.centers[gi] = new_center
                    self.alive[gi] = True
                    self._renderable[gi] = True
                    self.has_nucleus_marker[gi] = self.has_nucleus_marker[i]
                    self.has_membrane_marker[gi] = self.has_membrane_marker[i]
                    self.nucleus_intensity[gi] = self.nucleus_intensity[i]
                    self.membrane_intensity[gi] = self.membrane_intensity[i]
                    self.apoptosis_stage[gi] = 0
                    # Photoconversion: daughter inherits parent state
                    if getattr(self, '_photoconversion_enabled', False):
                        self._converted[gi] = self._converted[i]
                        self._conversion_exposure[gi] = 0
                else:
                    # Append new cell (only if no ghosts to recycle)
                    self._divide_append_one(i, new_center)

        # Apoptosis (same as _apoptose but with adjusted rate)
        for i in range(self.n_cells):
            if not self.alive[i]:
                continue
            if self.apoptosis_stage[i] > 0:
                self.apoptosis_stage[i] += 1
                if self.apoptosis_stage[i] > self.apoptosis_max_stage:
                    self.alive[i] = False
                    self._renderable[i] = False
                    self.apoptosis_stage[i] = 0
                else:
                    if self.has_nucleus_marker[i]:
                        self.nucleus_intensity[i] = min(
                            1.0, self.nucleus_intensity[i] * 1.15
                        )
            elif self.rng.random() < apo_rate * dt:
                self.apoptosis_stage[i] = 1

    def _divide_append_one(self, parent_idx: int, new_center: np.ndarray):
        """Append a single daughter cell (used when no ghost slots available)."""
        self.centers = np.vstack([self.centers, new_center.reshape(1, 2)])
        self.alive = np.concatenate([self.alive, [True]])
        self.has_nucleus_marker = np.concatenate([
            self.has_nucleus_marker, [self.has_nucleus_marker[parent_idx]]
        ])
        self.has_membrane_marker = np.concatenate([
            self.has_membrane_marker, [self.has_membrane_marker[parent_idx]]
        ])
        self.nucleus_intensity = np.concatenate([
            self.nucleus_intensity, [self.nucleus_intensity[parent_idx]]
        ])
        self.membrane_intensity = np.concatenate([
            self.membrane_intensity, [self.membrane_intensity[parent_idx]]
        ])
        self.cell_gray = np.concatenate([
            self.cell_gray, self.rng.uniform(100, 155, 1).astype(np.uint8)
        ])
        self.apoptosis_stage = np.concatenate([self.apoptosis_stage, [0]])
        self._renderable = np.concatenate([self._renderable, [True]])
        # Nucleus morphology for new cell
        self._nuc_offset_frac = np.concatenate([
            self._nuc_offset_frac, self.rng.uniform(0.0, 0.3, 1)])
        self._nuc_offset_angle = np.concatenate([
            self._nuc_offset_angle, self.rng.uniform(0, 2 * np.pi, 1)])
        self._nuc_aspect = np.concatenate([
            self._nuc_aspect, self.rng.uniform(1.0, 1.3, 1)])
        self._nuc_orient = np.concatenate([
            self._nuc_orient, self.rng.uniform(0, np.pi, 1)])
        # Laser ablation arrays (new daughter starts undamaged)
        if getattr(self, '_ablation_enabled', False):
            self._laser_damage = np.concatenate([self._laser_damage, [0.0]])
            self._ablated = np.concatenate([self._ablated, [False]])
        # Photoconversion: daughter inherits parent's converted state
        if getattr(self, '_photoconversion_enabled', False):
            self._converted = np.concatenate([
                self._converted, [self._converted[parent_idx]]])
            self._conversion_exposure = np.concatenate([
                self._conversion_exposure, [0]])
        # Ghost weight
        self._ghost_weight = np.concatenate([self._ghost_weight, [1.0]])
        self.n_cells += 1
        # Extension hooks (FUCCI geminin propagation, etc.)
        for hook in self._divide_hooks:
            hook(parent_idx)

    # ---- Tissue recomputation ----

    def _compute_voronoi(self):
        """Compute Voronoi (or Laguerre Power diagram when wound phantoms are active).

        When ``self._wound_phantoms`` is active, uses an exact 2D Laguerre Power
        diagram where dissolving phantoms smoothly ramp their negative weights
        until their power cells reach identically zero area, eliminating all
        phantom-culling polygon jumps. When no wound phantoms are present,
        delegates directly to ``VoronoiSim._compute_voronoi()`` with zero overhead.
        """
        phantoms = getattr(self, "_wound_phantoms", None)
        if phantoms is None or len(phantoms) == 0 or getattr(self, "_phantom_seeds", None) is None:
            return super()._compute_voronoi()

        all_pts, all_w, orig_ids, n_active, ph_start, n_ph = self._build_power_voronoi_inputs()
        if n_active == 0:
            return super()._compute_voronoi()

        region_indices = np.arange(0, n_active + n_ph, dtype=np.int32)
        vor, site_regions = _compute_power_diagram_2d(
            all_pts,
            all_w,
            region_indices=region_indices,
            n_cell_sites=n_active,
            orig_cell_ids=orig_ids,
            n_orig_cells=self.n_cells,
        )
        self.vor = vor

        # Build clipped polygons for every cell (alive cells get exact power cells;
        # excluded ghosts receive a small fallback hexagon that is never rendered).
        n = self.n_cells
        x_hi = float(self.width - 1)
        y_hi = float(self.height - 1)
        angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        hex_dx = 10.0 * np.cos(angles)
        hex_dy = 10.0 * np.sin(angles)

        self.cell_regions = []
        self.cell_polygons = [None] * n
        for local_i in range(n_active):
            oid = int(orig_ids[local_i])
            reg = site_regions.get(local_i, [])
            if reg and -1 not in reg:
                verts = _clip_polygon_to_box(
                    vor.vertices[reg].copy(), 0.0, 0.0, x_hi, y_hi
                )
                if len(verts) >= 3:
                    self.cell_polygons[oid] = verts
                    continue
            cx, cy = self.centers[oid]
            self.cell_polygons[oid] = np.column_stack([cx + hex_dx, cy + hex_dy])

        for i in range(n):
            if self.cell_polygons[i] is None:
                cx, cy = self.centers[i]
                self.cell_polygons[i] = np.column_stack([cx + hex_dx, cy + hex_dy])

        # Silently remove phantoms whose visible power cell has already hit 0 area
        self._prune_phantoms_from_regions(vor.vertices, site_regions, ph_start, n_ph)

    def _recompute_tissue(self):
        """Recompute Voronoi tessellation after cell movement.

        If ``exclude_ghosts_from_voronoi`` is True, ghost cells are excluded
        from the tessellation (directly in the Power-diagram wound path, or
        temporarily scattered off-screen on the standard Voronoi path) so alive
        cells' polygons expand into the wound gap cleanly.
        """
        # Phantom seeds inside the wound bound the Laguerre/Voronoi tessellation
        # so leading-edge cells don't stretch across the open scratch.
        self._phantom_seeds = self._wound_phantom_seeds()
        use_power_voronoi = (
            self._phantom_seeds is not None
            and self._wound_phantoms is not None
            and len(self._wound_phantoms) > 0
        )

        ghost_saved = None
        if self.exclude_ghosts_from_voronoi and not use_power_voronoi:
            ghost_idx = np.where(~self.alive)[0]
            if len(ghost_idx) > 0:
                ghost_saved = (ghost_idx, self.centers[ghost_idx].copy())
                # Scatter ghosts far outside the visible area
                for k, gi in enumerate(ghost_idx):
                    self.centers[gi] = [-10000 - k * 100, -10000 - k * 100]

        self._compute_voronoi()
        self._compute_cell_properties()
        self._compute_ruffled_polygons()

        # Restore ghost positions (needed for colonization distance calc)
        if ghost_saved is not None:
            idx, pos = ghost_saved
            self.centers[idx] = pos

        # Apply apoptosis shrinkage to nucleus radii (after recomputation)
        dying = self.apoptosis_stage > 0
        if dying.any():
            for i in np.where(dying)[0]:
                stage = min(self.apoptosis_stage[i], len(self._apoptosis_shrink) - 1)
                self.nucleus_radii[i] *= self._apoptosis_shrink[stage]
                self.nucleus_radii[i] = max(3, self.nucleus_radii[i])

        # Invalidate render cache (lazy per-channel re-rendering)
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._transloc_dirty = True
        if self._render_hooks:
            self._render_hooks_dirty = set(self._render_hooks.keys())

    def _invalidate_render_cache(self) -> None:
        """Invalidate all cached renders including dynamic extra channels."""
        super()._invalidate_render_cache()
        self._transloc_dirty = True
        if getattr(self, "_render_hooks", None):
            self._render_hooks_dirty = set(self._render_hooks.keys())

    # ---- Template method overrides for SimBase pipeline ----

    def _handle_mask(self, mask: np.ndarray) -> None:
        """Map SLM mask to world coordinates for optogenetic stimulation.

        Illuminated cells migrate faster during subsequent step() calls.
        Also drives gene induction, photoconversion, and laser ablation.
        """
        if np.any(mask):
            self._stim_mask = self._map_slm_to_world(mask)
        else:
            self._stim_mask = None

    def _auto_step_tick(self):
        """No-op: DynamicVoronoiSim steps AFTER rendering, not before."""

    def _render_for_mode(self, mode):
        """True lazy per-channel re-render on cache miss, then delegate to VoronoiSim."""
        want_ws = self._voronoi_work_scale()
        last_ws = getattr(self, "_voronoi_last_ws", None)
        if last_ws is not None and last_ws != want_ws:
            self._invalidate_render_cache()

        use_lazy = (
            not self.live_pipeline
            and not self.crosstalk
            and not getattr(self, "_spectral_bleed_enabled", False)
        )
        if use_lazy:
            if mode == 0:
                if self._bf_full is None:
                    self._bf_full = self._render_bf_full()
                return self._bf_full
            if mode == 1:
                if self._nuc_z_layers is not None:
                    return self._composite_z_nuc()
                if self._nuc_full is None:
                    self._nuc_full = self._render_nuc_full()
                return self._nuc_full
            if mode == 2:
                if self._mem_full is None:
                    self._mem_full = self._render_mem_full()
                return self._mem_full
            if self._transloc_enabled and mode == self._transloc_mode_id:
                if getattr(self, "_transloc_dirty", True) or self._extra_channels[mode]["image"] is None:
                    self._extra_channels[mode]["image"] = self._render_translocation_full()
                    self._transloc_dirty = False
                return self._extra_channels[mode]["image"]
            if mode in self._render_hooks:
                dirty = getattr(self, "_render_hooks_dirty", None)
                if dirty is None or mode in dirty or self._extra_channels[mode]["image"] is None:
                    self._extra_channels[mode]["image"] = self._render_hooks[mode]()
                    if dirty is not None:
                        dirty.discard(mode)
                return self._extra_channels[mode]["image"]
            if mode in self._extra_channels:
                return self._extra_channels[mode]["image"]
            if self._bf_full is None:
                self._bf_full = self._render_bf_full()
            return self._bf_full

        if self._bf_full is None:
            self._render_full_tissue()
            if self._transloc_enabled and self._transloc_mode_id is not None:
                gfp_img = self._render_translocation_full()
                self._extra_channels[self._transloc_mode_id]["image"] = gfp_img
                self._transloc_dirty = False
            for mode_id, render_fn in self._render_hooks.items():
                self._extra_channels[mode_id]["image"] = render_fn()
            self._render_hooks_dirty = set()
        return super()._render_for_mode(mode)

    def snap_frame(self, mask=None, exposure=50.0, intensity=1.0, **kwargs):
        """Thin wrapper: run full template pipeline, then post-render step.

        DynamicVoronoiSim advances dynamics AFTER rendering so that
        multi-channel acquisitions (e.g. BF + membrane) within one
        timepoint see the same tissue state.
        """
        result = super().snap_frame(
            mask=mask, exposure=exposure, intensity=intensity, **kwargs,
        )

        # Auto-advance dynamics after N snaps (post-render)
        if self.auto_step:
            self._snap_counter += 1
            if self._snap_counter >= self.snaps_per_step:
                self._snap_counter = 0
                self.step(dt=self.auto_step_dt)

        return result

    # ---- Tracking ----

    def get_tracking_snapshot(self):
        """Capture current cell state for tracking ground truth.

        Cell indices are stable tracking IDs (same cell keeps same index
        unless new cells are added via division at the end).

        Returns:
            dict with frame_count and per-cell state.
        """
        cells = []
        for i in range(self.n_cells):
            cells.append({
                "id": i,
                "x": round(float(self.centers[i][0]), 1),
                "y": round(float(self.centers[i][1]), 1),
                "alive": bool(self.alive[i]),
                "visible": bool(self._renderable[i]),
                "apoptosis_stage": int(self.apoptosis_stage[i]),
            })
        return {
            "frame": self.frame_count,
            "n_alive": int(self.alive.sum()),
            "n_visible": int(self._renderable.sum()),
            "cells": cells,
        }

    # ---- Metrics ----

    def get_wound_area(self) -> float:
        """Estimate current wound area (pixels without cells)."""
        if self._wound_mask is None:
            return 0.0

        # Render membrane to find cell-covered area in wound region
        if self._mem_full is None:
            self._render_full_tissue()

        # Count wound pixels not covered by membrane
        mem_gray = self._mem_full[:, :, 0] if self._mem_full.ndim == 3 else self._mem_full
        # Scale wound mask to match internal resolution if needed
        s = getattr(self, 'internal_scale', 1)
        if s > 1 and self._wound_mask.shape != mem_gray.shape:
            wound_mask = cv2.resize(
                self._wound_mask.astype(np.uint8),
                (mem_gray.shape[1], mem_gray.shape[0]),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        else:
            wound_mask = self._wound_mask
        wound_pixels = wound_mask.sum()
        covered = (mem_gray[wound_mask] > 20).sum()
        uncovered = wound_pixels - covered
        # Normalize back to world-resolution pixel count
        return float(max(0, uncovered / (s * s)))

    def get_migration_front(self) -> dict:
        """Get position of the migration front (nearest cells to wound center)."""
        if self.wound_region is None:
            return {}

        _, center, _ = self.wound_region
        cx, cy = center

        # Find the closest alive cell to wound center
        dists = [np.hypot(self.centers[i][0] - cx, self.centers[i][1] - cy)
                 for i in range(self.n_cells) if self.alive[i]]

        if not dists:
            return {"min_dist": float("inf"), "mean_dist": float("inf")}

        return {
            "min_dist": round(float(min(dists)), 1),
            "mean_dist": round(float(np.mean(sorted(dists)[:5])), 1),  # mean of 5 closest
            "n_alive": int(self.alive.sum()),
        }

    def get_wound_gap_width(self) -> float:
        """Measure mean wound gap width from alive-cell positions.

        For a vertical wound, computes the mean horizontal gap between
        the rightmost left-side cells and leftmost right-side cells,
        sampled at multiple y-levels.
        """
        if self.wound_region is None:
            return 0.0

        _, center, size = self.wound_region
        cx, cy = center

        alive_centers = self.centers[self.alive]
        if len(alive_centers) == 0:
            return float(size[0]) if isinstance(size, tuple) else 0.0

        # Split cells into left and right of wound center
        left = alive_centers[alive_centers[:, 0] < cx]
        right = alive_centers[alive_centers[:, 0] >= cx]

        if len(left) == 0 or len(right) == 0:
            return float(size[0]) if isinstance(size, tuple) else 0.0

        # Sample at multiple y-levels: find gap width at each
        if isinstance(size, tuple) and len(size) >= 2:
            y_min = max(30, int(cy - size[1] / 3))
            y_max = min(self.height - 30, int(cy + size[1] / 3))
        elif isinstance(size, tuple) and len(size) == 1:
            # Circle wound: use radius for y-range
            r = size[0]
            y_min = max(30, int(cy - r))
            y_max = min(self.height - 30, int(cy + r))
        else:
            y_min, y_max = 30, self.height - 30
        y_samples = np.linspace(y_min, y_max, 10)

        gaps = []
        for y in y_samples:
            # Cells within ±30 px of this y-level
            band = 40.0
            left_band = left[np.abs(left[:, 1] - y) < band]
            right_band = right[np.abs(right[:, 1] - y) < band]

            if len(left_band) > 0 and len(right_band) > 0:
                left_edge = left_band[:, 0].max()
                right_edge = right_band[:, 0].min()
                gap = max(0, right_edge - left_edge)
                gaps.append(gap)

        if not gaps:
            return float(size[0]) if isinstance(size, tuple) else 0.0

        return round(float(np.mean(gaps)), 1)
