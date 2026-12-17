# Optimized microscope simulation based on the nwe opto-loop implmentation
import numpy as np
from typing import Optional, List, Union, Literal, Sequence
from virtual_microscope.base import SimBase
from virtual_microscope.sims.cell.optogenetic import OptogeneticCell
from virtual_microscope.sims.cell.drug import DrugResponseCell
from virtual_microscope.sims.cell.renderer import CellCycleRenderer
from virtual_microscope.sims.cell.spatial_grid import SpatialGrid
from virtual_microscope.sims.cell.cell import CellBase, update_all_cells_parallel, check_collision
from virtual_microscope.sims.cell.normal import NormalCell
from virtual_microscope.sims.cell.cycle import CellCycleNormal
from virtual_microscope.sims.cell.cycle_manager import CellCycleManager
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
import cv2


class ScatteredCellSim(SimBase):
    """Optmized microscope simulation with modular cell types."""

    continuous = True
    wellplate_expand_world: int = 1024
    wellplate_step_dt: float = 0.05

    def __init__(self, width: int = 1500, height: int = 1500,
                 n_cells: int = 240, cell_type: str = "optogenetic",
                 viewport_width: int = 512, viewport_height: int = 512,
                 base_radius: float = 20.0, seed: int = 0,
                 cell_mix: Optional[dict] = None, concentration: float = 0.01, drug_type: Literal["growth", "mobility", "apoptosis"] = "growth"):
        super().__init__(
            width=width, height=height,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=1,
            fixed_dt=0.005,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,           # DAPI
                ("mScarlet3(569/592)", "GREEN"): 2,    # membrane
            },
        )

        self.n_cells = n_cells
        self.base_radius = base_radius
        self.cell_type = cell_type
        self.cell_mix = cell_mix
        self.concentration = concentration
        self.drug_type = drug_type
        # Initialize components
        self.renderer = CellCycleRenderer(viewport_width, viewport_height)
        self.spatial_grid = SpatialGrid(width, height, base_radius * 3)

        # Per-channel optical pipelines (noise, PSF, vignette)
        if cell_type == "optogenetic":
            self._pipeline = {
                0: OpticalPipeline(
                    psf_sigma=0.28, noise={"photon_scale": 14.0, "read_std": 1.3},
                    vignette=0.10, rng_seed=seed + 300),
                1: OpticalPipeline(
                    psf_sigma=0.30, noise={"photon_scale": 10.0, "read_std": 1.5},
                    vignette=0.08, rng_seed=seed + 301),
                2: OpticalPipeline(
                    psf_sigma=0.30, noise={"photon_scale": 10.0, "read_std": 1.5},
                    vignette=0.08, rng_seed=seed + 302),
            }
        else:
            self._pipeline = {
                0: OpticalPipeline(
                    psf_sigma=0.4, noise={"photon_scale": 8.0, "read_std": 2.0},
                    vignette=0.08, rng_seed=seed + 300),
                1: OpticalPipeline(
                    psf_sigma=0.6, noise={"photon_scale": 5.0, "read_std": 2.5},
                    vignette=0.10, rng_seed=seed + 301),
                2: OpticalPipeline(
                    psf_sigma=0.6, noise={"photon_scale": 5.0, "read_std": 2.5},
                    vignette=0.10, rng_seed=seed + 302),
            }

        # Initialize cells based on type
        self._rng = np.random.RandomState(seed)

        # Create cell objects
        self._cells = self._create_cells()
        self._resolve_initial_overlaps()
        self._init_numpy_arrays()
        self._step_count = 0

        # Modular rig optics declarations (Phase default + FPbase DAPI/mScarlet3)
        self._default_transmitted_modality = "phase"
        self._transmitted_bg_level = 136.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI"),
            SampleFluorophore("actin", 2, "mScarlet3"),
        ]
        self._tx_fields_cache = None

        # Initialize cell cycle manager if using cell cycle cells
        self.cycle_manager: Optional[CellCycleManager] = None
        if self.cell_type == "cycle":
            self.cycle_manager = CellCycleManager(max_divisions=10, track_stats=True)


    def _create_cells(self) -> List[Union[OptogeneticCell, DrugResponseCell, NormalCell, CellCycleNormal]]:
        """Create cells of specific type."""
        cells = []
        if self.cell_mix is None:

            for i in range(self.n_cells):
                seed = self._rng.randint(0, 10000)

                if self.cell_type == "optogenetic":
                    cell = OptogeneticCell(self.width, self.height, self.base_radius,vertices=24, seed=seed) # to check

                elif self.cell_type == "drug":
                    cell = DrugResponseCell(self.width, self.height, self.base_radius, vertices=24, seed=seed) # to check
                elif self.cell_type == "normal":
                    cell = NormalCell(self.width, self.height, self.base_radius, vertices = 24, seed= seed)
                elif self.cell_type == "mixed":
                    # Default mixed population
                        cell_choice = self._rng.choice(['normal', 'optogenetic'], p=[0.7, 0.3])
                        if cell_choice == 'normal':
                            cell = NormalCell(
                                self.width, self.height, self.base_radius,
                                vertices=24, seed=seed
                            )
                        else:
                            cell = OptogeneticCell(
                                self.width, self.height, self.base_radius,
                                vertices=24, seed=seed
                            )
                elif self.cell_type == "cycle":
                    cell = CellCycleNormal(self.width, self.height, self.base_radius, vertices=24, seed=seed, initial_state='M', initial_mitosis='Metaphase', initial_divisions=10, initial_time=496)
                else:
                    raise ValueError(f"Unknow celly type: {self.cell_type}")
                
                cells.append(cell)
        else:
            # cell_mix = {"normal": 60, "optogenetic": 40, "drug": 20}
            #total = sum(self.cell_mix.values())
            for cell_type, count in self.cell_mix.items():
                for _ in range(count):
                    seed = self._rng.randint(0, 10000)
                    
                    if cell_type == "normal":
                        cell = NormalCell(
                            self.width, self.height, self.base_radius,
                            vertices=24, seed=seed
                        )
                    elif cell_type == "optogenetic":
                        cell = OptogeneticCell(
                            self.width, self.height, self.base_radius,
                            vertices=24, seed=seed
                        )
                    elif cell_type == "drug":
                        cell = DrugResponseCell(
                            self.width, self.height, self.base_radius,
                            vertices=24, seed=seed
                        )
                    else:
                        continue
                    
                    cells.append(cell)
            
            # Shuffle cells for random positioning
            self._rng.shuffle(cells)
            #self.n_cells = len(cells)

        return cells

    def _resolve_initial_overlaps(self, min_gap: float = 2.0,
                                  max_attempts: int = 500) -> None:
        """Reposition cells so none overlap at initialisation.

        For each cell, rejection-sample a new position until it is at
        least ``base_r_i + base_r_j + min_gap`` from every previously
        placed cell (with periodic wrapping).  For elongated optogenetic
        fibroblasts, prefers slightly wider spacing and falls back smoothly
        if the field is crowded.
        """
        placed: list[tuple[np.ndarray, float]] = []  # (center, effective_r)
        w, h = self.width, self.height
        is_opto = self.cell_type == "optogenetic"
        gaps = (8.0, 2.0, -4.0, -10.0) if is_opto else (min_gap,)

        for cell in self._cells:
            c_eff = (
                max(cell.base_r * 1.15, float(getattr(cell, "_max_reach_px", cell.base_r * 1.45)) * 0.62)
                if is_opto
                else cell.base_r
            )
            found = False
            for gap in gaps:
                for _ in range(max_attempts // 2):
                    candidate = np.array([
                        self._rng.uniform(0, w),
                        self._rng.uniform(0, h),
                    ], dtype=np.float64)

                    ok = True
                    for other_center, other_r in placed:
                        dvec = candidate - other_center
                        dvec[0] -= w * round(dvec[0] / w)
                        dvec[1] -= h * round(dvec[1] / h)
                        dist = np.sqrt(dvec[0] ** 2 + dvec[1] ** 2)
                        if dist < c_eff + other_r + gap:
                            ok = False
                            break

                    if ok:
                        cell.center = candidate
                        found = True
                        break
                if found:
                    break

            placed.append((cell.center.copy(), c_eff))

    def _init_numpy_arrays(self):
        """Initialize numpy arrays from cell objects for fast physics."""
        self.centers = np.zeros((self.n_cells, 2), dtype=np.float64)
        self.velocities = np.zeros((self.n_cells, 2), dtype=np.float64)
        self.radii = np.zeros((self.n_cells, 24), dtype=np.float64)
        self.base_radii = np.zeros(self.n_cells, dtype=np.float64)
        self.areas = np.zeros(self.n_cells, dtype=np.float64)
        self.angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        
        # Copy data from cell objects to arrays
        for i, cell in enumerate(self._cells):
            self.centers[i] = cell.center
            self.velocities[i] = cell.vel
            self.radii[i] = cell.r
            self.base_radii[i] = cell.base_r
            self.areas[i] = cell.area0

    def _sync_arrays_to_cells(self):
        """Sync numpy arrays back to cell objects."""
        for i, cell in enumerate(self._cells):
            cell.center = self.centers[i].copy()
            cell.vel = self.velocities[i].copy()
            cell.r = self.radii[i].copy()
    
    def _resync_arrays_after_division(self):
        """Rebuild numpy arrays when cell count changes due to divisions/apoptosis."""
        n_cells = len(self._cells)
        
        # Only rebuild if size changed
        if n_cells != len(self.centers):
            # Create new arrays with new size
            self.centers = np.zeros((n_cells, 2), dtype=np.float64)
            self.velocities = np.zeros((n_cells, 2), dtype=np.float64)
            self.radii = np.zeros((n_cells, 24), dtype=np.float64)
            self.base_radii = np.zeros(n_cells, dtype=np.float64)
            self.areas = np.zeros(n_cells, dtype=np.float64)
            
            # Copy data from all cells
            for i, cell in enumerate(self._cells):
                self.centers[i] = cell.center
                self.velocities[i] = cell.vel
                self.radii[i] = cell.r
                self.base_radii[i] = cell.base_r
                self.areas[i] = cell.area0
            
            # Update tracking variable
            self.n_cells = n_cells
    

    def step(self, dt: float = 0.005) -> None:
        """Advance physics by *dt*.  Called by RealtimeEngine or manually."""
        if self.cell_type == "optogenetic" and self.cell_mix is None:
            # Polarized fibroblast crawling physics (replaces isotropic circular Brownian motion)
            for cell in self._cells:
                if hasattr(cell, "update_behavior"):
                    cell.update_behavior(dt)  # type: ignore
            self._step_count += 1
        else:
            # Snapshot optogenetic cells in mixed populations so circular physics doesn't overwrite them
            opto_backup = [
                (i, c.center.copy(), c.vel.copy(), c.r.copy())
                for i, c in enumerate(self._cells)
                if isinstance(c, OptogeneticCell)
            ]
            update_all_cells_parallel(
                self.centers, self.velocities, self.radii, self.angles,
                self.base_radii, self.areas, self.width, self.height, dt,
                step_count=self._step_count,
            )
            self._step_count += 1

            # Sync back to cell objects
            self._sync_arrays_to_cells()

            # Restore optogenetic cells before their own polarized crawling update
            for i, c_pos, c_vel, c_r in opto_backup:
                self._cells[i].center = c_pos
                self._cells[i].vel = c_vel
                self._cells[i].r = c_r

            # Call cell-specific behaviours (safe - no list modification during iteration)
            for cell in self._cells:
                if hasattr(cell, "update_behavior"):
                    cell.update_behavior(dt)  # type: ignore

        # Handle collisions
        self._handle_collisions_with_spatial_grid()

        # Enforce physical PlateSpec well-wall confinement if attached
        wb = getattr(self, "_well_boundary", None)
        if wb is not None:
            for cell in self._cells:
                margin = float(getattr(cell, "base_r", self.base_radius)) + 6.0
                cx_n, cy_n, hit, wnx, wny = wb.confine_points(
                    cell.center[0], cell.center[1], margin=margin
                )
                if hit:
                    cell.center[0] = float(np.clip(cx_n, margin, self.width - margin))
                    cell.center[1] = float(np.clip(cy_n, margin, self.height - margin))
                    vn = float(cell.vel[0]) * float(wnx) + float(cell.vel[1]) * float(wny)
                    if vn > 0.0:
                        cell.vel[0] -= 2.0 * vn * float(wnx)
                        cell.vel[1] -= 2.0 * vn * float(wny)

        # Sync collision/behavior changes back to arrays so next step
        # starts from the corrected positions, velocities, and radii
        for i, cell in enumerate(self._cells):
            self.centers[i] = cell.center
            self.velocities[i] = cell.vel
            self.radii[i] = cell.r

        # Update cell cycle dynamics (divisions, apoptosis)
        # This modifies self._cells (adds/removes cells), so do it last
        if self.cycle_manager is not None:
            self.cycle_manager.update(self._cells, self) # type: ignore
            # Resync numpy arrays after cell list changes
            # This protects against index misalignment by rebuilding arrays completely
            self._resync_arrays_after_division()

    def set_well_boundary(self, boundary) -> None:
        """Attach a physical PlateSpec well boundary and confine all cells."""
        self._well_boundary = boundary
        if boundary is None:
            return
        rng = np.random.default_rng(int(getattr(self, "seed", 0)) + 12345)
        for i, cell in enumerate(self._cells):
            cell._well_boundary = boundary
            margin = float(getattr(cell, "base_r", self.base_radius)) + 6.0
            sdf, _, _ = boundary.sdf_and_normal(cell.center[0], cell.center[1])
            if float(sdf) > -margin:
                rx, ry = boundary.sample_inside(
                    rng, 1, margin=margin, width=self.width, height=self.height
                )
                cell.center[0] = float(rx[0])
                cell.center[1] = float(ry[0])
            self.centers[i] = cell.center

    def _handle_collisions_with_spatial_grid(self) -> None:
        """Use SpatialGrid for collision detection."""
        self.spatial_grid.clear()
        
        # Add all cells to spatial grid
        for i, cell in enumerate(self._cells):
            self.spatial_grid.add_cell(cell, i)
        
        # Check collisions only for nearby cells
        checked_pairs = set()
        for i, cell in enumerate(self._cells):
            potential = self.spatial_grid.get_potential_collisions(cell, i)
            
            for j in potential:
                if (i, j) not in checked_pairs and (j, i) not in checked_pairs:
                    if cell.check_collision(self._cells[j]):
                        # Additional collision response for normal cells
                        if isinstance(cell, NormalCell):
                            cell.respond_to_collision(self._cells[j])
                        #if isinstance(self._cells[j], NormalCell):
                        #    self._cells[j].respond_to_collision(cell)
                    
                    checked_pairs.add((i, j))

    def apply_optogenetic_stimulator(self, mask: np.ndarray) -> None:
        """Apply optogenetic stimulation to cells.

        The mask is in viewport/camera space.  Cell vertex positions are
        converted from world to viewport coordinates using camera_offset
        so the mask always corresponds to what the camera sees.
        """
        if self.cell_type != "optogenetic":
            return
        if mask is None or not np.any(mask):
            return

        offset = tuple(self.camera_offset)

        for cell in self._cells:
            if isinstance(cell, OptogeneticCell):
                cell.stimulate(mask, camera_offset=offset)

        # Sync changes back to arrays
        for i, cell in enumerate(self._cells):
            self.radii[i] = cell.r
            self.velocities[i] = cell.vel
        self._tx_fields_cache = None


    def apply_drug(self, concentration: float, drug_type: str = "growth") -> None:
        """Apply drug to all cells"""
        if self.cell_type != "drug":
            return
        
        for cell in self._cells:
            if isinstance(cell, DrugResponseCell):
                cell.apply_drug(concentration, drug_type)
        
        # Sync changes back to arrays
        for i, cell in enumerate(self._cells):
            self.base_radii[i] = cell.base_r
            self.radii[i] = cell.r
            self.areas[i] = cell.area0
        self._tx_fields_cache = None

    
    def _handle_mask(self, mask: np.ndarray) -> None:
        """Process an SLM mask for optogenetic stimulation or drug response."""
        if self.cell_type == "optogenetic":
            self.apply_optogenetic_stimulator(mask)
        elif self.cell_type == "drug":
            if np.any(mask):
                self.apply_drug(self.concentration, self.drug_type)

    def _render_transmitted_fields(self):
        """Return cached viewport-space OpticalPathField for unified condenser optics."""
        cache_key = (
            int(self._step_count),
            tuple(np.round(self.camera_offset, 3)),
            int(self.current_objectiv),
        )
        cached = getattr(self, "_tx_fields_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]

        scale = float(self.current_objectiv) / 10.0
        fields = self.renderer.render_transmitted_fields(
            self._cells,
            camera_offset=tuple(self.camera_offset),
            focal_plane=0.0,
            world_size=(self.width, self.height),
            scale=scale,
        )
        self._tx_fields_cache = (cache_key, fields)
        return fields

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        """Render clean float32 viewport photon field with FLUO_BG pedestal removed."""
        for cell in self._cells:
            self._update_cell_fluorescence(cell, mode_id)
        if self.cell_type == "cycle":
            img = self.renderer.render_cell_cycle(
                self._cells, mode_id,  # type: ignore
                tuple(self.camera_offset),
                0.0,
            )
        else:
            img = self.renderer.render_cells(
                self._cells, mode_id,  # type: ignore
                tuple(self.camera_offset),
                0.0,
                world_size=(self.width, self.height),
            )
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return np.maximum(
            img.astype(np.float32) - np.float32(self.renderer.FLUO_BG),
            np.float32(0.0),
        )

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Render the current cell state for the given channel mode.

        Updates per-cell fluorescence, then delegates to the CellCycleRenderer.
        Returns a BGR uint8 image at viewport resolution (internal_scale=1,
        so _crop_fov is a no-op identity).
        """
        # Update cell fluorescence based on mode
        for cell in self._cells:
            self._update_cell_fluorescence(cell, mode)

        # Render frame based on cell type
        if self.cell_type == "cycle":
            img = self.renderer.render_cell_cycle(
                self._cells, mode,  # type: ignore
                tuple(self.camera_offset),
                self.focal_plane)
        else:
            img = self.renderer.render_cells(
                self._cells, mode,  # type: ignore
                tuple(self.camera_offset),
                self.focal_plane,
                world_size=(self.width, self.height))

        return img

    def _crop_fov(self, full: np.ndarray) -> np.ndarray:
        """Pass viewport-sized renders through without double-cropping.

        CellCycleRenderer already applies camera_offset and objective
        magnification (_crop_and_rescale), so SimBase._crop_fov must NOT
        crop and upscale a second time at 20x/40x/100x.
        """
        return full

    def _apply_exposure(self, viewport: np.ndarray, exposure: float,
                        intensity: float) -> np.ndarray:
        """Apply uniform exposure scaling for all modes.

        ScatteredCellSim uses a single formula (intensity * 0.01 * exposure)
        for all channels, unlike the base class which uses 2x for BF mode.
        """
        scale = intensity * 0.01 * exposure
        return (viewport.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)


    def _on_objective_changed(self, mag: int, dof: float) -> None:
        """Forward objective changes to the cell renderer."""
        self.renderer.set_objective(mag, dof)
            

    def _update_cell_fluorescence(self, cell: CellBase, mode: int) -> None:
        """Update cell fluorescence base on mode"""
        if isinstance(cell, NormalCell):
            if mode == 0:
                # Brightfield - no fluorescence visible
                pass # Keep markes ans skip
            elif mode == 1:
                # Shows nucleus only if cell has marker
                if not cell.has_nucleus_marker:
                    cell.nucleus_fluorescence = 0.0
            elif mode == 2:
                # Show membrane only if cell has marker
                if not cell.has_membrane_marker:
                    cell.membrane_fluorescence[:] = 0.0
        
        # For other types of cell (optogenetic/drug), always show fluorescence
        if mode == 0:
            cell.nucleus_fluorescence = 0.0
            cell.membrane_fluorescence[:] = 0.0
        elif mode == 1:
            cell.nucleus_fluorescence = 1.0
        elif mode == 2:
            cell.membrane_fluorescence[:] = 1.0


    def get_visible_cells(self) -> Sequence[CellBase | CellCycleNormal]:
        """Get cells visible in current viewport."""
        return self.renderer._get_visible_cells(self._cells, tuple(self.camera_offset))
    
    def reset(self) -> None:
        """Reset simulation."""
        self._cells = self._create_cells()
        self._resolve_initial_overlaps()
        self._init_numpy_arrays()
        self._step_count = 0
        self._tx_fields_cache = None