"""
MicrofluidicsSim — cells flowing through microfluidic channels.

Fundamentally different from other backends: confined geometry with
pressure-driven flow. Cells move through channels, can be trapped,
sorted, or exposed to chemical gradients.

Device geometry:
  - Main channel: horizontal, ~100px wide, cells flow left→right
  - Side channels (optional): branch off for sorting/collection
  - Traps (optional): small constrictions that catch cells
  - Gradient zone: chemical gradient across channel width (top→bottom)

Physics:
  - Laminar flow: parabolic velocity profile (faster in center)
  - Cells are carried by flow, with some Brownian diffusion
  - Larger cells move slower (Stokes drag)
  - Cells can be "trapped" at constrictions if larger than trap width
  - Chemical gradient: linear across channel width, affects cell behavior

Perfusion (optional):
  - Drug flows in from left when activated via enable_perfusion()
  - Reagent advects with flow + diffuses laterally
  - Cells accumulate drug exposure over time
  - Above lethal threshold: cells die (stop moving, change fluorescence)
  - Membrane channel shows live reagent concentration field

Channels:
  - mode 0 (brightfield): Channel walls + flowing cells (phase contrast)
  - mode 1 (nucleus): DAPI — nuclear staining of flowing cells
  - mode 2 (membrane): Fluorescent dye gradient OR reagent concentration

Usage:
    sim = MicrofluidicsSim(n_cells=30, seed=42)
    sim.enable_perfusion(lethal_conc=5.0)  # optional
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class MicrofluidicsSim(SimBase):
    """Microfluidic channel simulation with flowing cells."""

    continuous = True
    _default_temperature = 20.0

    def __init__(self, n_cells=30, channel_width=100, flow_speed=3.0,
                 world_size=512, seed=42, viewport_width=512, viewport_height=512,
                 n_traps=0, gradient=False, internal_scale: int = 1):
        """
        Parameters:
            n_cells: number of cells in the channel
            channel_width: width of the main channel in pixels
            flow_speed: base flow speed (px/step) at channel center
            world_size: full image size
            seed: random seed
            n_traps: number of trapping constrictions (0 = none)
            gradient: whether to add a chemical gradient across channel width
        """
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=1.0,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,
                ("TagGFP2(483/506)", "GREEN"): 2,
            },
        )

        self.n_cells = n_cells
        self.channel_width = channel_width
        self.flow_speed = flow_speed
        # Remember the constructor's flow speed so the Perfusion="Off" default
        # doesn't silently zero it on the first step (pre-v4 latent bug: a
        # caller passing flow_speed=8 saw flow=0 after one step because the
        # perfusion device defaults to "Off" → speed_map["Off"]=0 clobbered
        # the constructor value).  When Perfusion is unset / Off, use the
        # constructor speed as baseline; only honour the device speed map
        # when the device has been explicitly set to a flow label.
        self._baseline_flow_speed = float(flow_speed)
        self._seed = seed
        self.n_traps = n_traps
        self.has_gradient = gradient

        # Optical pipeline per channel
        self._pipeline = {
            0: OpticalPipeline.fluorescence(),
            1: OpticalPipeline.fluorescence(),
            2: OpticalPipeline.fluorescence(),
        }

        # Perfusion (off by default)
        self._perfusion_enabled = False
        self._perfusion_active = False
        self._perfusion_start_time = None
        self._drug_name = "cytotoxic"
        self._lethal_conc = 5.0
        self._drug_diffusion = 2.0
        self._reagent_field = None
        self._cell_drug_exposure = None
        self._drug_flow_speed = None

        # Time (separate from SimBase._time; used for perfusion tracking)
        self.time = 0.0

        # Initialize
        self._rng = np.random.default_rng(seed)
        self._noise_rng = np.random.default_rng(seed + 999)
        self._init_geometry()
        self._init_cells()
        self._init_cell_morphology()

    def _init_geometry(self):
        """Set up channel geometry."""
        w, h = self.width, self.height
        # Main channel: horizontal, centered vertically
        self._channel_y0 = h // 2 - self.channel_width // 2
        self._channel_y1 = h // 2 + self.channel_width // 2

        # Channel walls (list of wall segments for rendering)
        self._walls = [
            (0, self._channel_y0, w, self._channel_y0),  # top wall
            (0, self._channel_y1, w, self._channel_y1),  # bottom wall
        ]

        # Traps: narrow constrictions in the channel
        self._traps = []
        if self.n_traps > 0:
            rng = self._rng
            trap_spacing = w // (self.n_traps + 1)
            for i in range(self.n_traps):
                tx = (i + 1) * trap_spacing + int(rng.normal(0, 10))
                trap_width = rng.integers(8, 16)  # narrow opening
                self._traps.append({
                    "x": tx,
                    "width": trap_width,
                    "y_top": self._channel_y0,
                    "y_bot": self._channel_y1,
                    "protrusion_top": self.channel_width // 2 - trap_width // 2 - rng.integers(0, 5),
                    "protrusion_bot": self.channel_width // 2 - trap_width // 2 - rng.integers(0, 5),
                })

        # Gradient: linear across channel width (top = low, bottom = high)
        if self.has_gradient:
            self._gradient_strength = self._rng.uniform(0.5, 1.0)
        else:
            self._gradient_strength = 0.0

    def _init_cells(self):
        """Place cells in the channel."""
        rng = self._rng
        cy_mid = (self._channel_y0 + self._channel_y1) / 2
        margin = 5

        # Cell properties
        self._cell_x = np.zeros(self.n_cells)
        self._cell_y = np.zeros(self.n_cells)
        self._cell_radius = np.zeros(self.n_cells)
        self._cell_type = []  # 'small', 'medium', 'large'
        self._cell_trapped = np.zeros(self.n_cells, dtype=bool)
        self._cell_intensity = np.zeros(self.n_cells)  # nuclear staining
        self._cell_alive = np.ones(self.n_cells, dtype=bool)

        for i in range(self.n_cells):
            # Distribute along the channel
            self._cell_x[i] = rng.uniform(20, self.width - 20)
            self._cell_y[i] = rng.uniform(
                self._channel_y0 + margin,
                self._channel_y1 - margin
            )

            # Cell types with different sizes
            ctype = rng.choice(["small", "medium", "large"], p=[0.4, 0.4, 0.2])
            self._cell_type.append(ctype)

            if ctype == "small":
                self._cell_radius[i] = rng.uniform(3, 5)
                self._cell_intensity[i] = rng.uniform(160, 200)
            elif ctype == "medium":
                self._cell_radius[i] = rng.uniform(5, 8)
                self._cell_intensity[i] = rng.uniform(175, 215)
            else:  # large
                self._cell_radius[i] = rng.uniform(8, 12)
                self._cell_intensity[i] = rng.uniform(190, 230)

        # Track cells that have exited (for counting throughput)
        self._cells_exited = 0
        self._cells_entered = 0

        # SLM release tracking
        self._release_events = []  # list of {"cell_idx", "cell_type", "time", "x", "y"}
        self._slm_release_threshold = 100  # minimum SLM pixel value to trigger release

    def _init_cell_morphology(self):
        """Pre-compute per-cell rendering details (nucleolus, texture seed)."""
        rng = self._rng
        n = self.n_cells
        # Each cell gets a nucleolus offset and size (visible at 40x+)
        self._nuc_offset_x = rng.uniform(-0.2, 0.2, n)
        self._nuc_offset_y = rng.uniform(-0.2, 0.2, n)
        self._nucleolus_r_frac = rng.uniform(0.15, 0.25, n)
        # Per-cell texture seed for chromatin pattern
        self._cell_texture_seed = rng.integers(0, 100000, n)

    # ── Perfusion ──

    def enable_perfusion(self, drug_name: str = "cytotoxic",
                         lethal_conc: float = 5.0,
                         diffusion_rate: float = 2.0,
                         drug_flow_speed: float | None = None):
        """Enable the perfusion system (drug initially off).

        Call start_perfusion() to begin flowing drug through the channel.

        Parameters:
            drug_name: label for the drug (for ground truth)
            lethal_conc: cumulative exposure that kills a cell
            diffusion_rate: lateral diffusion coefficient (px²/step)
            drug_flow_speed: override flow speed when Drug mode is active
                             (default None → uses speed_map value of 3.0)
        """
        self._perfusion_enabled = True
        self._drug_name = drug_name
        self._lethal_conc = lethal_conc
        self._drug_diffusion = diffusion_rate
        self._drug_flow_speed = drug_flow_speed
        # 1D reagent profile along channel length (x-axis)
        self._reagent_field = np.zeros(self.width, dtype=np.float32)
        self._cell_drug_exposure = np.zeros(self.n_cells, dtype=np.float64)

    def start_perfusion(self):
        """Begin flowing drug into the channel from the left inlet.

        Also routes the Perfusion device state to "Drug" so that the
        per-step _read_perfusion_state() doesn't immediately re-disable
        perfusion to its default "Off" label.
        """
        if not self._perfusion_enabled:
            return
        self._perfusion_active = True
        if self._perfusion_start_time is None:
            self._perfusion_start_time = self.time
        # Sync device state so step() doesn't undo us next tick.
        if "Perfusion" in self.state_devices:
            dev = self.state_devices["Perfusion"]
            labels = dev.get("labels") or {}
            for state, label in (labels.items() if isinstance(labels, dict)
                                 else enumerate(labels)):
                if label == "Drug":
                    dev["state"] = state
                    dev["label"] = "Drug"
                    break

    def stop_perfusion(self):
        """Stop drug flow (washout — existing reagent still advects out)."""
        self._perfusion_active = False

    def _update_reagent(self, dt: float):
        """Advect and diffuse the reagent field, update cell exposure."""
        if not self._perfusion_enabled or self._reagent_field is None:
            return

        rf = self._reagent_field

        # Inlet: constant concentration while perfusion is active
        if self._perfusion_active:
            rf[0] = 1.0

        # Advection: shift reagent rightward at mean flow speed
        # Use first-order upwind: new[x] = old[x] - v * dt * (old[x] - old[x-1]) / dx
        v_adv = self.flow_speed * 0.7  # mean flow speed (parabolic avg ≈ 0.67 * v_max)
        shift_px = v_adv * dt
        if shift_px >= 1.0:
            # Discrete shift
            n_shift = int(shift_px)
            rf[n_shift:] = rf[:-n_shift].copy()
            if self._perfusion_active:
                rf[:n_shift] = 1.0
            else:
                rf[:n_shift] = 0.0
        else:
            # Sub-pixel advection via interpolation
            new_rf = np.zeros_like(rf)
            alpha = shift_px
            new_rf[1:] = (1 - alpha) * rf[1:] + alpha * rf[:-1]
            if self._perfusion_active:
                new_rf[0] = 1.0
            rf[:] = new_rf

        # Diffusion: smooth along x (1D Gaussian blur)
        if self._drug_diffusion > 0:
            sigma = np.sqrt(2 * self._drug_diffusion * dt)
            if sigma > 0.3:
                ksize = int(sigma * 6) | 1  # ensure odd
                ksize = max(3, min(ksize, 31))
                rf[:] = cv2.GaussianBlur(
                    rf.reshape(1, -1), (ksize, 1), sigma
                ).flatten()

        # Outlet: reagent exits at right edge
        rf[-1] = rf[-2] * 0.95

        # Update cell drug exposure
        for i in range(self.n_cells):
            if not self._cell_alive[i]:
                continue
            xi = int(np.clip(self._cell_x[i], 0, self.width - 1))
            local_conc = float(rf[xi])
            self._cell_drug_exposure[i] += local_conc * dt

            # Cell death at lethal concentration
            if self._cell_drug_exposure[i] >= self._lethal_conc:
                self._cell_alive[i] = False

    def _temp_speed_factor(self) -> float:
        """Temperature-dependent factor for cell motility in the channel.

        Diffusion and active cell movement scale with temperature.
        Q10 ~ 1.5. Reference at 20°C (room temp for microfluidics).
        """
        temp = self._get_temperature()
        if temp < 8:
            return 0.1
        return 1.5 ** ((temp - 20) / 10.0)

    def _read_perfusion_state(self):
        """Read the Perfusion device and apply flow/drug settings.

        v4: when Perfusion is "Off" (default state for callers that never
        touch the device), preserve the constructor's flow_speed instead of
        zeroing it.  The device labels Slow/Medium/Fast/Drug do override
        the baseline flow as before (those represent explicit pump control).
        """
        if "Perfusion" not in self.state_devices:
            return
        label = self.state_devices["Perfusion"].get("label", "Off")
        speed_map = {"Slow": 1.0, "Medium": 3.0, "Fast": 10.0, "Drug": 3.0}
        if label == "Drug" and getattr(self, "_drug_flow_speed", None) is not None:
            self.flow_speed = self._drug_flow_speed
        elif label in speed_map:
            self.flow_speed = speed_map[label]
        else:  # "Off" or unknown — keep the constructor baseline
            self.flow_speed = self._baseline_flow_speed
        # Auto-start/stop perfusion drug delivery
        if label == "Drug" and self._perfusion_enabled and not self._perfusion_active:
            self.start_perfusion()
        elif label != "Drug" and self._perfusion_active:
            self._perfusion_active = False

    def step(self, dt: float = 1.0):
        """Advance simulation by one timestep."""
        self.time += dt
        rng = self._rng

        # Read perfusion pump state (controls flow speed + drug)
        self._read_perfusion_state()

        # Temperature factor — scales Brownian diffusion & chemotaxis
        # (flow speed is pump-driven, not temperature-dependent)
        temp_factor = self._temp_speed_factor()

        # Z-drift
        self._accumulate_z_drift(dt)

        cy_mid = (self._channel_y0 + self._channel_y1) / 2
        half_w = self.channel_width / 2

        for i in range(self.n_cells):
            if self._cell_trapped[i]:
                continue
            # Dead cells still flow but slower (no active movement)
            if not self._cell_alive[i]:
                # Dead cells drift with flow but no active behavior
                y_rel = (self._cell_y[i] - cy_mid) / half_w
                # v5: clip to [-1.0, 1.0] not [-0.95, 0.95]. The 0.95
                # cap meant cells touching walls still moved at ~10%
                # of v_max instead of zero, breaking quantitative
                # shear / wall-velocity profile analysis.
                y_rel = np.clip(y_rel, -1.0, 1.0)
                v_flow = self.flow_speed * (1.0 - y_rel ** 2) * 0.5
                self._cell_x[i] += v_flow * dt
                if self._cell_x[i] > self.width + 20:
                    self._cell_x[i] = -10
                    self._cells_exited += 1
                    self._cells_entered += 1
                    r = self._cell_radius[i]
                    self._cell_y[i] = rng.uniform(
                        self._channel_y0 + r + 2,
                        self._channel_y1 - r - 2
                    )
                continue

            # Parabolic flow profile: v(y) = v_max * (1 - ((y-center)/half_w)^2).
            # v5: clip to [-1.0, 1.0] for true no-slip (v=0 at walls).
            y_rel = (self._cell_y[i] - cy_mid) / half_w
            y_rel = np.clip(y_rel, -1.0, 1.0)
            v_flow = self.flow_speed * (1.0 - y_rel ** 2)

            # Larger cells experience more drag (slower)
            drag_factor = 1.0 / (1.0 + 0.05 * self._cell_radius[i])
            v_x = v_flow * drag_factor

            # Brownian diffusion (smaller cells diffuse more)
            # Temperature scales diffusion coefficient
            diff_scale = 0.5 / (self._cell_radius[i] ** 0.5) * temp_factor
            dx = v_x * dt + rng.normal(0, diff_scale)
            dy = rng.normal(0, diff_scale * 0.5)

            # Gradient chemotaxis: cells drift toward high concentration (bottom)
            if self.has_gradient:
                dy += self._gradient_strength * 0.3 * dt * temp_factor

            self._cell_x[i] += dx
            self._cell_y[i] += dy

            # Keep cells in channel
            r = self._cell_radius[i]
            self._cell_y[i] = np.clip(
                self._cell_y[i],
                self._channel_y0 + r + 1,
                self._channel_y1 - r - 1
            )

            # Check trap collisions
            for trap in self._traps:
                tx = trap["x"]
                tw = trap["width"]
                if abs(self._cell_x[i] - tx) < 15:
                    # Cell is near trap — check if it fits through
                    if self._cell_radius[i] * 2 > tw:
                        # Cell is too large — trapped!
                        self._cell_trapped[i] = True
                        self._cell_x[i] = tx - self._cell_radius[i] - 1

            # Wrap around (cells that exit right re-enter from left)
            if self._cell_x[i] > self.width + 20:
                self._cell_x[i] = -10
                self._cells_exited += 1
                self._cells_entered += 1
                # Re-randomize Y position
                self._cell_y[i] = rng.uniform(
                    self._channel_y0 + r + 2,
                    self._channel_y1 - r - 2
                )

        # Update reagent field
        self._update_reagent(dt)

    def step_autonomous(self, dt: float = 1.0):
        """Background dynamics — same as step (no SLM effects)."""
        self.step(dt)

    # ── Rendering ──

    def _cell_elongation(self, i: int) -> float:
        """Compute flow-induced cell elongation (aspect ratio) for cell i.

        Cells near channel center (fast flow) elongate more.
        Trapped cells deform against the constriction.

        Real cells in microfluidic shear (Otto et al. RT-DC, Nat Methods
        2015; Mietke et al. Biophys J 2015) reach deformation index
        DI=1.5–2.5 in fast laminar flow, with stiffer cells less deformed.
        Pre-v4 cap was DI≈1.35 — too rigid.  v4: bump the shear coefficient
        and let small cells deform too (small cells in shear are still
        elongated by extensional drag, just less than large soft cells).

        v4c: trapped cells are NOT round — they deform against the trap
        constriction (Hou et al. Lab Chip 2010, Sun et al. Lab Chip 2013).
        The squeeze along the trap-narrow direction is the canonical
        microfluidic-trap signature; rendering trapped cells as circles
        was the most obvious cheap-fake of the trapping behaviour.
        Returns aspect ratio >= 1.0 (long axis along flow direction).
        """
        if not self._cell_alive[i]:
            return 1.0
        if self._cell_trapped[i]:
            # Trapped cell: squashed against the perpendicular constriction.
            # The trap is top+bottom pillars with a narrow gap of width tw.
            # Cell with 2r > tw must deform from circle (r,r) to ellipse
            # (a, b) with b ≤ tw/2 to fit.  Volume conservation: πr² ≈ πab,
            # so a = r²/b.  Find the narrowest trap this cell could be in.
            r = self._cell_radius[i]
            min_tw = 16  # max trap width in _init_geometry
            for trap in self._traps:
                if abs(self._cell_x[i] - trap["x"]) < 18:
                    min_tw = min(min_tw, trap["width"])
            # Effective short axis = tw/2 - 0.5 (slight wall pressure)
            b = max(1.5, min_tw / 2.0 - 0.5)
            if r > b:
                # Volume-conservation aspect (long/short = r²/b²)
                aspect = (r / b) ** 2
                return float(min(2.8, aspect))  # cap at DI=2.8
            return 1.0
        cy_mid = (self._channel_y0 + self._channel_y1) / 2
        half_w = self.channel_width / 2
        y_rel = abs(self._cell_y[i] - cy_mid) / half_w
        # Elongation proportional to local shear rate (~flow speed)
        # Higher pump speed → larger deformation (capillary number scales
        # linearly with flow speed for low-Re flow)
        speed_frac = max(0, 1.0 - y_rel ** 2)
        flow_factor = min(2.5, self.flow_speed / 3.0)  # default flow=3.0 → 1.0
        # Soft size dependence — large cells deform more (more contact area
        # with shear field) but even small cells deform some.
        size_frac = 0.4 + 0.6 * min(1.0, self._cell_radius[i] / 10.0)
        return 1.0 + 0.85 * speed_frac * size_frac * flow_factor

    def _render_bf(self) -> np.ndarray:
        """Render brightfield with phase-contrast-like optics.

        PDMS walls show bright inner refraction edge.  Cells show dark body
        with shade-off gradient, bright phase halo, and visible nucleus.
        Traps rendered as pillar-like constrictions.
        """
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        bg_pdms = 195   # PDMS substrate (slightly darker than channel)
        bg_channel = 235  # aqueous medium in channel (bright)

        img = np.full((ih, iw), bg_pdms, dtype=np.float32)

        iy0, iy1 = self._s(self._channel_y0), self._s(self._channel_y1)
        img[iy0:iy1, :] = bg_channel

        # --- PDMS wall rendering ---
        # Real PDMS walls: thick dark edge with bright refraction fringe on
        # channel side.  Wall thickness ~6-8 world px.
        wall_thick = max(2, 6 * s)
        fringe_thick = max(1, 3 * s)

        # Top wall: dark band then bright fringe below
        wt0 = max(0, iy0 - wall_thick)
        img[wt0:iy0, :] = 65   # dark PDMS edge
        img[iy0:iy0 + fringe_thick, :] = 250  # bright refraction fringe

        # Bottom wall: bright fringe above then dark band
        wb1 = min(ih, iy1 + wall_thick)
        img[iy1:wb1, :] = 65
        img[iy1 - fringe_thick:iy1, :] = 250

        # PDMS texture (fine granular pattern from casting + low-freq mottling
        # from cure/dust at the substrate interface, plus occasional darker
        # specks for embedded particulate)
        pdms_rng = np.random.default_rng(self._seed + 777)
        pdms_noise_w = pdms_rng.normal(0, 2.5, (self.height, self.width))
        # Low-frequency mottling: blur a coarse noise pattern at world scale
        coarse_w = pdms_rng.normal(0, 1.0, (self.height // 8, self.width // 8))
        coarse_w = cv2.resize(coarse_w.astype(np.float32),
                              (self.width, self.height),
                              interpolation=cv2.INTER_CUBIC) * 4.0
        pdms_noise_w = pdms_noise_w + coarse_w
        if s > 1:
            pdms_noise = cv2.resize(pdms_noise_w.astype(np.float32), (iw, ih),
                                    interpolation=cv2.INTER_LINEAR)
        else:
            pdms_noise = pdms_noise_w.astype(np.float32)
        mask_pdms = np.ones((ih, iw), dtype=bool)
        mask_pdms[iy0:iy1, :] = False
        img[mask_pdms] += pdms_noise[mask_pdms]

        # Sparse darker specks in the PDMS substrate (dust/embedded debris)
        n_specks = max(2, (self.width * self.height) // 40000)
        for _ in range(n_specks):
            sx = pdms_rng.integers(0, self.width)
            sy_top_or_bot = pdms_rng.choice([0, 1])
            if sy_top_or_bot == 0:
                sy = pdms_rng.integers(0, max(1, self._channel_y0 - 8))
            else:
                sy = pdms_rng.integers(min(self.height - 1,
                                           self._channel_y1 + 8),
                                       self.height)
            sr = max(1, int(pdms_rng.uniform(0.6, 1.8) * s))
            cv2.circle(img, (self._s(sx), self._s(sy)), sr,
                       float(bg_pdms - pdms_rng.uniform(20, 45)),
                       -1, cv2.LINE_AA)

        # Channel interior: subtle aqueous noise (less than PDMS) + a few
        # tiny floating debris flecks (dust, focus artefacts)
        ch_noise_w = self._noise_rng.normal(0, 1.5, (self.height, self.width))
        if s > 1:
            ch_noise = cv2.resize(ch_noise_w.astype(np.float32), (iw, ih),
                                  interpolation=cv2.INTER_LINEAR)
        else:
            ch_noise = ch_noise_w.astype(np.float32)
        mask_ch = ~mask_pdms
        img[mask_ch] += ch_noise[mask_ch]

        n_flecks = max(1, self.width // 256)
        for _ in range(n_flecks):
            fx = pdms_rng.integers(0, self.width)
            fy = pdms_rng.integers(self._channel_y0 + 4,
                                   self._channel_y1 - 4)
            fr = max(1, int(pdms_rng.uniform(0.4, 1.0) * s))
            cv2.circle(img, (self._s(fx), self._s(fy)), fr,
                       float(bg_channel - pdms_rng.uniform(30, 60)),
                       -1, cv2.LINE_AA)

        # --- Traps as pillar-like constrictions ---
        # Real PDMS pillars are SU-8-mould-defined, so they have rounded
        # corners (mould radius ~1-3 µm) and a graded refractive edge — not
        # a 1-px hard line.  Render: tapered pillar body (rounded tip,
        # straight sides at root) with a soft refractive halo on the channel
        # side and a thin dark contour.
        trap_rng = np.random.default_rng(self._seed + 1234)
        for trap in self._traps:
            tx = self._s(trap["x"])
            pt = self._s(trap["protrusion_top"])
            pb = self._s(trap["protrusion_bot"])
            pw = max(2, 4 * s)  # pillar half-width
            tip_r = max(2, int(pw * 0.85))  # rounded tip radius
            halo_w = max(1, int(2 * s))

            # Slight per-trap jitter in stem width to avoid lattice look
            pw_top = pw + int(trap_rng.normal(0, 0.4 * s))
            pw_bot = pw + int(trap_rng.normal(0, 0.4 * s))
            pw_top = max(2, pw_top)
            pw_bot = max(2, pw_bot)

            # ── Top pillar ──
            p_top_end = iy0 + pt
            # Body (straight stem ending before the tip)
            stem_end_top = max(iy0 + 1, p_top_end - tip_r)
            cv2.rectangle(img, (tx - pw_top, iy0),
                          (tx + pw_top, stem_end_top), 75, -1)
            # Rounded tip
            cv2.ellipse(img, (tx, stem_end_top),
                        (pw_top, tip_r), 0, 0, 180, 75, -1, cv2.LINE_AA)
            # Soft bright refractive halo just below tip (on channel side)
            cv2.ellipse(img, (tx, p_top_end + halo_w),
                        (pw_top + halo_w, tip_r + halo_w),
                        0, 0, 180, 248, halo_w, cv2.LINE_AA)
            # Thin graded dark contour on body sides (smooth, AA)
            cv2.line(img, (tx - pw_top, iy0), (tx - pw_top, stem_end_top),
                     58, max(1, s), cv2.LINE_AA)
            cv2.line(img, (tx + pw_top, iy0), (tx + pw_top, stem_end_top),
                     58, max(1, s), cv2.LINE_AA)
            # Tip contour
            cv2.ellipse(img, (tx, stem_end_top),
                        (pw_top, tip_r), 0, 0, 180, 58,
                        max(1, s), cv2.LINE_AA)

            # ── Bottom pillar (mirror) ──
            p_bot_start = iy1 - pb
            stem_start_bot = min(iy1 - 1, p_bot_start + tip_r)
            cv2.rectangle(img, (tx - pw_bot, stem_start_bot),
                          (tx + pw_bot, iy1), 75, -1)
            cv2.ellipse(img, (tx, stem_start_bot),
                        (pw_bot, tip_r), 0, 180, 360, 75, -1, cv2.LINE_AA)
            cv2.ellipse(img, (tx, p_bot_start - halo_w),
                        (pw_bot + halo_w, tip_r + halo_w),
                        0, 180, 360, 248, halo_w, cv2.LINE_AA)
            cv2.line(img, (tx - pw_bot, stem_start_bot),
                     (tx - pw_bot, iy1), 58, max(1, s), cv2.LINE_AA)
            cv2.line(img, (tx + pw_bot, stem_start_bot),
                     (tx + pw_bot, iy1), 58, max(1, s), cv2.LINE_AA)
            cv2.ellipse(img, (tx, stem_start_bot),
                        (pw_bot, tip_r), 0, 180, 360, 58,
                        max(1, s), cv2.LINE_AA)

        # --- Phase-contrast cells ---
        for alive_pass in (False, True):
            for i in range(self.n_cells):
                if self._cell_alive[i] != alive_pass:
                    continue
                cx = self._s(self._cell_x[i])
                cy = self._s(self._cell_y[i])
                r = max(2, self._s(self._cell_radius[i]))

                if not (0 <= cx < iw and iy0 < cy < iy1):
                    continue

                # Flow-induced elongation
                aspect = self._cell_elongation(i)

                if not self._cell_alive[i]:
                    # Dead cell: faint, swollen, no halo, blebbed outline
                    dead_r = int(r * 1.15)
                    if aspect > 1.05:
                        axes = (int(dead_r * aspect), dead_r)
                        cv2.ellipse(img, (cx, cy), axes, 0, 0, 360,
                                    205.0, -1, cv2.LINE_AA)
                        cv2.ellipse(img, (cx, cy), axes, 0, 0, 360,
                                    195.0, max(1, s), cv2.LINE_AA)
                    else:
                        cv2.circle(img, (cx, cy), dead_r, 205.0, -1, cv2.LINE_AA)
                        cv2.circle(img, (cx, cy), dead_r, 195.0,
                                   max(1, s), cv2.LINE_AA)
                    continue

                # --- Alive cell: phase-contrast rendering ---
                # Halo width scales with cell size (larger cells → wider halos)
                halo_w = max(1, int(1.5 * s + r * 0.15))
                body_val = 55 if self._cell_trapped[i] else 65

                # Smooth shade-off: 5-band radial gradient from dark edge
                # to lighter center (real PC shade-off is continuous)
                shade_bands = [
                    (1.00, body_val),
                    (0.80, body_val + 8),
                    (0.60, body_val + 18),
                    (0.40, body_val + 26),
                    (0.20, body_val + 32),
                ]

                # Per-cell texture rng for organelle / cytoplasm speckle
                ctex = np.random.default_rng(self._cell_texture_seed[i])

                if aspect > 1.05:
                    ax_long = int(r * aspect)
                    ax_short = r

                    # Bright halo (wider perpendicular to long axis).  Use AA
                    # ellipse with a stroke; let the OpticalPipeline blur
                    # handle the soft refractive falloff.
                    halo_axes = (ax_long + halo_w, ax_short + halo_w + max(1, s))
                    cv2.ellipse(img, (cx, cy), halo_axes, 0, 0, 360,
                                250.0, halo_w, cv2.LINE_AA)

                    # Smooth shade-off bands (outer → inner)
                    for frac, val in shade_bands:
                        ba = (max(1, int(ax_long * frac)),
                              max(1, int(ax_short * frac)))
                        cv2.ellipse(img, (cx, cy), ba, 0, 0, 360,
                                    float(val), -1, cv2.LINE_AA)

                    # Soft nucleus: smaller, lower-contrast, off-centre.
                    # Real PC nucleus has only ~5-8 grey-level contrast vs
                    # cytoplasm, not a hard 15-level dip.
                    nuc_r = max(1, int(r * 0.35))
                    nox = int(self._nuc_offset_x[i] * r * aspect)
                    noy = int(self._nuc_offset_y[i] * r)
                    nuc_val = body_val - 8
                    cv2.ellipse(img, (cx + nox, cy + noy),
                                (max(1, int(nuc_r * aspect * 0.8)), nuc_r),
                                0, 0, 360, float(nuc_val), -1, cv2.LINE_AA)

                    # Cytoplasmic granular speckle (organelles)
                    if r >= 4:
                        for _ in range(int(ctex.integers(2, 5))):
                            ga = ctex.uniform(0, 2 * np.pi)
                            gr = ctex.uniform(0.4, 0.85) * r
                            gx = cx + int(gr * np.cos(ga) * aspect)
                            gy = cy + int(gr * np.sin(ga))
                            gv = body_val + int(ctex.uniform(-6, 12))
                            cv2.circle(img, (gx, gy), max(1, int(s * 0.6)),
                                       float(gv), -1, cv2.LINE_AA)
                else:
                    # Round cell — circles
                    cv2.circle(img, (cx, cy), r + halo_w, 250.0,
                               halo_w, cv2.LINE_AA)

                    for frac, val in shade_bands:
                        band_r = max(1, int(r * frac))
                        cv2.circle(img, (cx, cy), band_r,
                                   float(val), -1, cv2.LINE_AA)

                    nuc_r = max(1, int(r * 0.35))
                    nox = int(self._nuc_offset_x[i] * r)
                    noy = int(self._nuc_offset_y[i] * r)
                    nuc_val = body_val - 8
                    cv2.circle(img, (cx + nox, cy + noy), nuc_r,
                               float(nuc_val), -1, cv2.LINE_AA)

                    # Cytoplasmic granular speckle
                    if r >= 4:
                        for _ in range(int(ctex.integers(2, 5))):
                            ga = ctex.uniform(0, 2 * np.pi)
                            gr = ctex.uniform(0.4, 0.85) * r
                            gx = cx + int(gr * np.cos(ga))
                            gy = cy + int(gr * np.sin(ga))
                            gv = body_val + int(ctex.uniform(-6, 12))
                            cv2.circle(img, (gx, gy), max(1, int(s * 0.6)),
                                       float(gv), -1, cv2.LINE_AA)

                    # Trapped cell: extra dark outline from compression
                    if self._cell_trapped[i]:
                        cv2.circle(img, (cx, cy), r, 50.0,
                                   max(1, s), cv2.LINE_AA)

        # BF exposure scaling (transmitted light, 2× fluorescence base)
        # Applied in snap_frame via pipeline

        return np.clip(img, 0, 255).astype(np.uint8)

    def _render_nuc(self) -> np.ndarray:
        """Render nuclear staining (DAPI-like).

        Real DAPI of mammalian nuclei in microfluidic channels: filled bright
        body (no bright "envelope ring"), heterogeneous chromatin texture
        (a handful of bright heterochromatin foci, a few dim regions of
        euchromatin), 1-2 small dark nucleolar voids (rRNA-rich, low DAPI).
        Pyknotic (dead) cells are smaller, brighter, more uniform.
        """
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        img = np.zeros((ih, iw), dtype=np.float32)

        iy0, iy1 = self._s(self._channel_y0), self._s(self._channel_y1)

        # Autofluorescence inside channel (low PDMS + media UV emission +
        # subtle horizontal striping from advected debris).  Bumped from a
        # mean=4 floor (invisible) to mean=18 + 6-px sin variation so that
        # PDMS pillar silhouettes have contrast to read against; also
        # matches real DAPI-filter empty-channel images which show 8-15%
        # of dynamic range as background haze, not pure black.
        # v4: also paint a weaker PDMS-substrate autofluorescence above
        # and below the channel.  Real PDMS has measurable UV emission
        # (Piruska et al. Lab Chip 2005, "The autofluorescence of plastic
        # materials and chips measured under laser irradiation").  Pre-v4
        # rendered PDMS pure black, making the channel band float against
        # vacuum — visible giveaway when scanning to 10x.  PDMS autofluor
        # is ~50% of channel media autofluor for DAPI (PDMS UV emission
        # is real but less than aqueous media + sample).
        base_rng = np.random.default_rng(self._seed + 1717)
        auto_w = self._noise_rng.normal(18, 2.0, (self.height, self.width)).astype(np.float32)
        # PDMS substrate autofluor (above + below channel) — dimmer floor
        # with low-frequency mottling matching the BF PDMS texture.
        pdms_w = base_rng.normal(9.0, 1.5, (self.height, self.width)).astype(np.float32)
        coarse_pdms = base_rng.normal(0, 1.0, (self.height // 12, self.width // 12)).astype(np.float32)
        coarse_pdms = cv2.resize(coarse_pdms, (self.width, self.height),
                                 interpolation=cv2.INTER_CUBIC) * 2.5
        pdms_w += coarse_pdms
        auto_w[:self._channel_y0, :] = pdms_w[:self._channel_y0, :]
        auto_w[self._channel_y1:, :] = pdms_w[self._channel_y1:, :]
        # Long-wavelength horizontal streaks (advected DNA fragments / dust)
        x_stripe = 4.0 * np.sin(np.arange(self.width) * 2 * np.pi / 140.0)
        auto_w[self._channel_y0:self._channel_y1, :] += x_stripe[None, :]
        if s > 1:
            auto = cv2.resize(auto_w, (iw, ih), interpolation=cv2.INTER_LINEAR)
        else:
            auto = auto_w
        # Paint everywhere (channel + PDMS) — no channel-only mask now.
        img[:] = auto
        # Channel-edge wall-attenuation fringe (real DAPI shows a 2-3 px
        # darker band right against the wall edge from PDMS absorption).
        edge_w = max(1, s)
        img[iy0:iy0 + edge_w, :] *= 0.45
        img[iy1 - edge_w:iy1, :] *= 0.45

        for i in range(self.n_cells):
            cx = self._s(self._cell_x[i])
            cy = self._s(self._cell_y[i])

            if not (0 <= cx < iw and iy0 < cy < iy1):
                continue

            aspect = self._cell_elongation(i)
            crng = np.random.default_rng(self._cell_texture_seed[i])

            if not self._cell_alive[i]:
                # Pyknotic nucleus: small, bright, uniform; faint apoptotic halo
                r = max(2, self._s(self._cell_radius[i] * 0.42))
                halo_r = r + max(1, self._s(2))
                cv2.circle(img, (cx, cy), halo_r, 35.0, -1, cv2.LINE_AA)
                # Slightly brighter rim (chromatin condensed at periphery)
                cv2.circle(img, (cx, cy), r, 250.0, -1, cv2.LINE_AA)
                # Few tiny darker patches inside (chromatin clumps)
                for _ in range(3):
                    pa = crng.uniform(0, 2 * np.pi)
                    pr = crng.uniform(0.1, 0.5) * r
                    px = cx + int(pr * np.cos(pa))
                    py = cy + int(pr * np.sin(pa))
                    cv2.circle(img, (px, py), max(1, s),
                               225.0, -1, cv2.LINE_AA)
                continue

            nuc_r = max(3, self._s(self._cell_radius[i] * 0.65))
            nuc_val = float(min(225, self._cell_intensity[i] * 1.05))

            # Determine elliptical axes
            if aspect > 1.05:
                ax_long = max(3, int(nuc_r * aspect * 0.9))
                ax_short = nuc_r
            else:
                ax_long = ax_short = nuc_r

            # ── Filled body (no bright envelope ring) ──
            # Slight intensity falloff from centre to edge to mimic the
            # ~Gaussian-ish DAPI body profile, achieved by stacking 3 ellipse
            # fills at decreasing radii and slightly increasing brightness.
            body_bands = [
                (1.00, nuc_val * 0.85),
                (0.78, nuc_val * 0.95),
                (0.50, nuc_val * 1.00),
            ]
            for frac, val in body_bands:
                axes = (max(1, int(ax_long * frac)),
                        max(1, int(ax_short * frac)))
                cv2.ellipse(img, (cx, cy), axes, 0, 0, 360,
                            float(min(245, val)), -1, cv2.LINE_AA)

            # ── Heterochromatin foci (bright punctate spots) ──
            n_foci = int(crng.integers(3, 7))
            for _ in range(n_foci):
                fa = crng.uniform(0, 2 * np.pi)
                fr = crng.uniform(0.15, 0.75) * min(ax_long, ax_short)
                fx = cx + int(fr * np.cos(fa))
                fy = cy + int(fr * np.sin(fa))
                fsize = max(1, int(s * crng.uniform(0.8, 1.6)))
                bright = float(min(250, nuc_val * crng.uniform(1.10, 1.28)))
                cv2.circle(img, (fx, fy), fsize, bright, -1, cv2.LINE_AA)

            # ── Euchromatin dim patches (slight darker speckle) ──
            n_dim = int(crng.integers(2, 4))
            for _ in range(n_dim):
                da = crng.uniform(0, 2 * np.pi)
                dr = crng.uniform(0.1, 0.7) * min(ax_long, ax_short)
                dx_ = cx + int(dr * np.cos(da))
                dy_ = cy + int(dr * np.sin(da))
                dsize = max(1, int(s * crng.uniform(0.6, 1.2)))
                cv2.circle(img, (dx_, dy_), dsize,
                           float(nuc_val * crng.uniform(0.65, 0.82)),
                           -1, cv2.LINE_AA)

            # ── Nucleolar void (1-2 small dark spots, rRNA-rich) ──
            n_nucleoli = int(crng.choice([1, 1, 2]))
            for _ in range(n_nucleoli):
                noff_a = crng.uniform(0, 2 * np.pi)
                noff_r = crng.uniform(0.05, 0.35) * min(ax_long, ax_short)
                nx = cx + int(noff_r * np.cos(noff_a))
                ny = cy + int(noff_r * np.sin(noff_a))
                nlr = max(1, int(min(ax_long, ax_short) *
                                 self._nucleolus_r_frac[i] * 0.7))
                cv2.circle(img, (nx, ny), nlr,
                           float(nuc_val * 0.50), -1, cv2.LINE_AA)

        # PDMS pillars cast dark silhouettes in DAPI too (same physics: light
        # blocked by elastomer above the channel — visible as dark constrictions
        # poking into the bright nuclear stain field).
        self._paint_pdms_silhouettes(img, fluor_mode=True)

        return np.clip(img, 0, 255).astype(np.uint8)

    def _paint_pdms_silhouettes(self, img: np.ndarray, fluor_mode: bool = True):
        """Paint dark silhouettes for trap pillars in fluorescence channels.

        PDMS pillars partially absorb / scatter excitation + emission light, so
        in DAPI/fluorescein they appear as visible darker shapes against the
        bright channel signal — not invisible. Paints pillar bodies at ~30%
        of local intensity, with a soft refractive AA edge. The wall-edge
        autofluorescence brightening is rendered separately by the calling
        function so it tracks the channel signal level.
        """
        s = self.internal_scale
        ih, iw = self._ih, self._iw
        iy0, iy1 = self._s(self._channel_y0), self._s(self._channel_y1)
        if not self._traps:
            return
        # Use a deterministic per-trap rng matched to BF for shape coherence.
        trap_rng = np.random.default_rng(self._seed + 1234)
        for trap in self._traps:
            tx = self._s(trap["x"])
            pt = self._s(trap["protrusion_top"])
            pb = self._s(trap["protrusion_bot"])
            pw = max(2, 4 * s)
            tip_r = max(2, int(pw * 0.85))
            pw_top = max(2, pw + int(trap_rng.normal(0, 0.4 * s)))
            pw_bot = max(2, pw + int(trap_rng.normal(0, 0.4 * s)))

            # Top pillar — paint as dark silhouette overlay
            p_top_end = iy0 + pt
            stem_end_top = max(iy0 + 1, p_top_end - tip_r)
            # Sample local intensity around tip → silhouette is ~30% of it.
            tip_band = img[max(iy0, stem_end_top - 2): min(ih, p_top_end + 4),
                           max(0, tx - pw_top - 4): min(iw, tx + pw_top + 4)]
            local_v = float(tip_band.mean()) if tip_band.size else 0.0
            sil_v = max(2.0, local_v * 0.30)
            cv2.rectangle(img, (tx - pw_top, iy0),
                          (tx + pw_top, stem_end_top), sil_v, -1)
            cv2.ellipse(img, (tx, stem_end_top),
                        (pw_top, tip_r), 0, 0, 180, sil_v, -1, cv2.LINE_AA)
            # Soft edge — slightly brighter rim from refractive scatter
            rim_v = min(255.0, max(local_v * 0.55, sil_v + 6))
            cv2.ellipse(img, (tx, stem_end_top),
                        (pw_top, tip_r), 0, 0, 180, rim_v,
                        max(1, s), cv2.LINE_AA)

            # Bottom pillar (mirror)
            p_bot_start = iy1 - pb
            stem_start_bot = min(iy1 - 1, p_bot_start + tip_r)
            tip_band2 = img[max(iy0, p_bot_start - 4): min(ih, stem_start_bot + 2),
                            max(0, tx - pw_bot - 4): min(iw, tx + pw_bot + 4)]
            local_v2 = float(tip_band2.mean()) if tip_band2.size else 0.0
            sil_v2 = max(2.0, local_v2 * 0.30)
            cv2.rectangle(img, (tx - pw_bot, stem_start_bot),
                          (tx + pw_bot, iy1), sil_v2, -1)
            cv2.ellipse(img, (tx, stem_start_bot),
                        (pw_bot, tip_r), 0, 180, 360, sil_v2, -1, cv2.LINE_AA)
            rim_v2 = min(255.0, max(local_v2 * 0.55, sil_v2 + 6))
            cv2.ellipse(img, (tx, stem_start_bot),
                        (pw_bot, tip_r), 0, 180, 360, rim_v2,
                        max(1, s), cv2.LINE_AA)

    def _render_gradient(self) -> np.ndarray:
        """Render chemical gradient / reagent concentration (membrane channel).

        Three regimes:
        - perfusion active → 1D advection-diffusion field (rendered with
          channel-width modulation, advection ripples, shot noise, soft
          wavefront from extra render-side Gaussian smoothing).
        - has_gradient → top→bottom linear ramp with shot noise + subtle
          horizontal advection streaks (real fluorescein under flow shows
          intensity striping, not a perfectly smooth ramp).
        - default → low PDMS+media autofluorescence (~25 counts) so the
          channel band is at least visible against PDMS, matching real
          fluorescein-filter empty channels.

        v4: PDMS substrate above and below the channel now has a low
        autofluorescence floor too (~7 cnt with mottling).  Pre-v4 left
        PDMS regions completely black (mean=4 counts world-wide), so the
        channel band floated against vacuum.  Real PDMS-on-glass devices
        in 488/525 fluorescein filter sets show a measurable PDMS floor
        a few percent of the channel signal (Piruska et al. Lab Chip 2005).

        In all regimes, trap pillars cast dark silhouettes (light absorbed).
        """
        ih, iw = self._ih, self._iw
        s = self.internal_scale
        img = np.zeros((ih, iw), dtype=np.float32)

        iy0, iy1 = self._s(self._channel_y0), self._s(self._channel_y1)
        ch_width_int = iy1 - iy0

        # v4: PDMS substrate autofluorescence (above + below channel band).
        # Lower than channel signal, with low-frequency mottling matching
        # the BF PDMS texture.  Painted first so channel signal renders on
        # top.
        pdms_rng = np.random.default_rng(self._seed + 9090)
        pdms_w = pdms_rng.normal(7.0, 1.2, (self.height, self.width)).astype(np.float32)
        coarse = pdms_rng.normal(0, 1.0, (self.height // 12, self.width // 12)).astype(np.float32)
        coarse = cv2.resize(coarse, (self.width, self.height),
                            interpolation=cv2.INTER_CUBIC) * 1.8
        pdms_w += coarse
        pdms_w = np.clip(pdms_w, 0, None)
        if s > 1:
            pdms_int = cv2.resize(pdms_w, (iw, ih), interpolation=cv2.INTER_LINEAR)
        else:
            pdms_int = pdms_w
        img[:iy0, :] = pdms_int[:iy0, :]
        img[iy1:, :] = pdms_int[iy1:, :]

        if self._perfusion_enabled and self._reagent_field is not None:
            # Render an advection-diffusion concentration field with visible
            # shot-noise ripples and a softened wavefront.
            rf_row = self._reagent_field.copy().astype(np.float32)
            # Extra render-side smoothing of the wavefront (the upwind scheme
            # produces a sharp edge that visually looks like a step function;
            # broaden it to ~6 world-px FWHM).
            if rf_row.max() > 0.05:
                rf_row = cv2.GaussianBlur(rf_row.reshape(1, -1),
                                          (9, 1), 2.5).flatten()
            rf_int = cv2.resize(
                rf_row.reshape(1, -1), (iw, 1),
                interpolation=cv2.INTER_LINEAR
            ).flatten()
            # Channel signal: bright reagent + low PDMS autofluorescence floor
            base_signal = rf_int * 195 + 18
            # Tiny y-modulation: parabolic profile (slightly brighter mid-channel
            # because optical section is thicker at centre)
            y_idx = np.arange(iy0, iy1)
            y_rel = (y_idx - 0.5 * (iy0 + iy1 - 1)) / max(1, ch_width_int / 2)
            y_mod = (1.0 - 0.18 * y_rel ** 2)[:, None]  # column vector
            band = base_signal[None, :] * y_mod
            # Advection ripples — low-frequency cosine streaks moving with flow,
            # only where reagent is present
            ripple_rng = np.random.default_rng(self._seed + 4242)
            ripple = (
                3.0 * np.cos(2 * np.pi * (np.arange(iw) - self.time * 4.0 * s) / (24 * s))
                * (rf_int > 0.05)
            )
            band = band + ripple[None, :]
            # Shot-noise (Poisson-like) scaled with sqrt of intensity
            sigma_shot = 0.18 * np.sqrt(np.maximum(band, 1.0))
            band = band + ripple_rng.normal(0, 1.0, band.shape) * sigma_shot
            img[iy0:iy1, :] = band
        elif self.has_gradient:
            # Top→bottom linear ramp + flow-induced horizontal striping
            base_int = 180.0 * float(self._gradient_strength)
            grad_rng = np.random.default_rng(self._seed + 555)
            for y in range(iy0, iy1):
                frac = (y - iy0) / max(1, ch_width_int - 1)
                img[y, :] = frac * base_int + 12  # +12 baseline floor
            # Horizontal advection streaks (laminar flow stretches concentration
            # variations into long stripes parallel to flow direction)
            stripe_seed = grad_rng.normal(0, 1.0, ch_width_int)
            stripe_amp = base_int * 0.05  # ~5% modulation
            stripes = stripe_seed[:, None] * stripe_amp
            # Replicate across x with slight long-wavelength variation
            x_var = 1.0 + 0.4 * np.cos(np.arange(iw) * 2 * np.pi / (180 * s))
            img[iy0:iy1, :] += stripes * x_var[None, :]
            # Shot noise scaled with intensity
            sigma_shot = 0.20 * np.sqrt(np.maximum(img[iy0:iy1, :], 1.0))
            img[iy0:iy1, :] += grad_rng.normal(0, 1.0, (ch_width_int, iw)) * sigma_shot
        else:
            # Empty channel — PDMS+media baseline autofluorescence (~25 counts,
            # ~10% of dynamic range so channel is visible against PDMS).
            base_rng = np.random.default_rng(self._seed + 777)
            band_base = 22.0 + 4.0 * np.sin(np.arange(iw) * 2 * np.pi / (160 * s))
            img[iy0:iy1, :] = band_base[None, :]
            sigma_shot = 0.6  # constant low shot-noise floor
            img[iy0:iy1, :] += base_rng.normal(0, sigma_shot, (ch_width_int, iw))

        # Trap pillars cast dark silhouettes in fluorescence
        self._paint_pdms_silhouettes(img, fluor_mode=True)

        # Channel-wall absorption: thin dark band immediately at the wall edge
        # (PDMS edge attenuates signal — real fluorescence channels show a 2-3
        # px dark fringe right against each wall).
        edge_w = max(1, s)
        if iy0 < ih:
            img[iy0:iy0 + edge_w, :] *= 0.55
        if iy1 - 1 >= 0:
            img[iy1 - edge_w:iy1, :] *= 0.55

        # Optical-train read-noise on top of everything (low constant)
        noise_w = self._noise_rng.normal(0, 2.0, (self.height, self.width)).astype(np.float32)
        if s > 1:
            noise = cv2.resize(noise_w, (iw, ih), interpolation=cv2.INTER_LINEAR)
        else:
            noise = noise_w
        img += noise

        return np.clip(img, 0, 255).astype(np.uint8)

    def _apply_slm_release(self, mask: np.ndarray):
        """Release trapped cells that are illuminated by SLM mask.

        Released cells are pushed 20px downstream past the trap to
        prevent immediate re-trapping in the next step.
        """
        if mask is None:
            return
        h, w = mask.shape[:2]
        for i in range(self.n_cells):
            if not self._cell_trapped[i]:
                continue
            # Map cell world coords to mask coords
            mx = int(self._cell_x[i] / self.width * w)
            my = int(self._cell_y[i] / self.height * h)
            mx = max(0, min(mx, w - 1))
            my = max(0, min(my, h - 1))
            val = int(mask[my, mx]) if mask.ndim == 2 else int(mask[my, mx, 0])
            if val >= self._slm_release_threshold:
                self._cell_trapped[i] = False
                # Push cell downstream past the trap
                self._cell_x[i] += 20 + self._cell_radius[i]
                self._release_events.append({
                    "cell_idx": int(i),
                    "cell_type": self._cell_type[i],
                    "time": float(self.time),
                    "x": float(self._cell_x[i]),
                    "y": float(self._cell_y[i]),
                })

    def _render_for_mode(self, mode):
        if mode == 1:
            return self._render_nuc()
        elif mode == 2:
            return self._render_gradient()
        return self._render_bf()


    def _handle_mask(self, mask):
        """Release trapped cells illuminated by SLM mask."""
        self._apply_slm_release(mask)

    def _apply_exposure(self, viewport, exposure, intensity):
        """Apply motion-streak from finite exposure during flow.

        Real microscopy: when a cell traverses N camera pixels during a
        long exposure, it appears as a streak of length N along the flow
        axis.  Pre-v4 left this as a no-op so cells were always crisp
        circles regardless of exposure — visible giveaway since at flow=10
        and exposure=200ms cells should be drawn-out blurs.

        Streak length (camera-px) ≈ flow_speed (world-px/step) × exposure_ms
        × scale_factor.  We pick scale_factor so a 50ms reference exposure at
        flow=3 gives ~1 px streak (no perceived motion blur), and 200ms at
        flow=10 gives ~13 px streak (clearly visible).

        Implementation: directional Gaussian blur along x with sigma equal
        to half the streak length.  Only applied to phase-contrast (mode 0)
        so the cell-body image streaks; fluorescence integrates over the
        full exposure too but motion streaks in fluor are usually less
        obvious because cells emit while moving (handled by the natural
        baseline blur).  Channel walls and PDMS are static so the wall
        edges are deliberately untouched (mask = inside-channel only).
        """
        if exposure <= 0 or self.flow_speed <= 0:
            return viewport
        # Reference: flow=3, exp=50ms → no blur (sigma < 0.4)
        streak_px = self.flow_speed * exposure * 0.0013  # 50*3*0.0013 = 0.20
        sigma = max(0.0, streak_px - 0.5)
        if sigma < 0.4:
            return viewport
        sigma = min(sigma, 18.0)  # cap to avoid wiping the image
        # Mask: only blur inside the channel (walls + PDMS stay sharp).
        # viewport may be uint8 or float; preserve dtype via float32 op.
        h, w = viewport.shape[:2]
        # Channel y-range in viewport coords — _crop_fov has already cropped
        # so we must compute from camera_offset + objective FOV scale.
        # Simpler: blur the whole image then mask back the wall band.
        # In practice the wall band is tiny (~3 px) and blurring it horizontally
        # doesn't change its appearance; we only need to NOT blur the PDMS.
        # Mode 0 only — for fluorescence, signal already smooth.
        if self.mode != 0:
            return viewport
        out = viewport.astype(np.float32)
        # Horizontal-only Gaussian: ksize must be odd
        ksize = int(sigma * 6) | 1
        ksize = max(3, min(ksize, 99))
        blurred = cv2.GaussianBlur(out, (ksize, 1), sigma)
        # Build a mask of "inside channel": locate the bright fringe rows.
        # Easier: detect by intensity — true PDMS substrate is darker (~195) than
        # in-channel (~235) but with phase-contrast features that drop to ~50.
        # Use a row-mean threshold to find the channel band rows in viewport.
        row_max = out.max(axis=1)
        # In-channel rows have peak >= 245 (bright halos); pure-PDMS rows < 240.
        in_ch = row_max >= 245
        if in_ch.any():
            # Smooth the mask boundary by 1 row to avoid hard banding
            in_ch_idx = np.where(in_ch)[0]
            y0 = max(0, in_ch_idx.min() + 2)  # skip the bright fringe row
            y1 = min(h, in_ch_idx.max() - 1)
            if y1 > y0:
                out[y0:y1, :] = blurred[y0:y1, :]
        else:
            out = blurred
        return np.clip(out, 0, 255).astype(viewport.dtype)

    def _apply_defocus(self, img):
        """Microfluidics skips defocus blur."""
        return img

    def get_ground_truth(self) -> dict:
        """Return ground truth for grading."""
        # Count cells by type
        type_counts = {"small": 0, "medium": 0, "large": 0}
        for ct in self._cell_type:
            type_counts[ct] += 1

        n_trapped = int(self._cell_trapped.sum())
        n_alive = int(self._cell_alive.sum())
        n_dead = self.n_cells - n_alive
        n_free = self.n_cells - n_trapped

        # Mean flow speed (measured from free, alive cells)
        cy_mid = (self._channel_y0 + self._channel_y1) / 2
        half_w = self.channel_width / 2
        speeds = []
        for i in range(self.n_cells):
            if not self._cell_trapped[i] and self._cell_alive[i]:
                y_rel = (self._cell_y[i] - cy_mid) / half_w
                y_rel = np.clip(y_rel, -0.95, 0.95)
                v = self.flow_speed * (1.0 - y_rel ** 2)
                drag = 1.0 / (1.0 + 0.05 * self._cell_radius[i])
                speeds.append(v * drag)

        # Cell positions
        positions = []
        for i in range(self.n_cells):
            pos = {
                "x": float(self._cell_x[i]),
                "y": float(self._cell_y[i]),
                "radius": float(self._cell_radius[i]),
                "type": self._cell_type[i],
                "trapped": bool(self._cell_trapped[i]),
                "alive": bool(self._cell_alive[i]),
            }
            if self._cell_drug_exposure is not None:
                pos["drug_exposure"] = round(float(self._cell_drug_exposure[i]), 3)
            positions.append(pos)

        gt = {
            "n_cells": self.n_cells,
            "type_counts": type_counts,
            "n_trapped": n_trapped,
            "n_free": n_free,
            "n_alive": n_alive,
            "n_dead": n_dead,
            "mean_flow_speed": round(float(np.mean(speeds)) if speeds else 0, 2),
            "channel_width": self.channel_width,
            "n_traps": self.n_traps,
            "has_gradient": self.has_gradient,
            "cells_exited": self._cells_exited,
            "cell_positions": positions,
            "n_released": len(self._release_events),
            "release_events": self._release_events,
        }

        # Perfusion-specific ground truth
        if self._perfusion_enabled:
            # Reagent wavefront position (first x where conc > 0.5)
            if self._reagent_field is not None:
                above = np.where(self._reagent_field > 0.5)[0]
                wavefront_x = float(above[-1]) if len(above) > 0 else 0.0
            else:
                wavefront_x = 0.0

            gt["perfusion"] = {
                "drug_name": self._drug_name,
                "lethal_conc": self._lethal_conc,
                "perfusion_active": self._perfusion_active,
                "perfusion_start_time": self._perfusion_start_time,
                "wavefront_x": round(wavefront_x, 1),
                "n_alive": n_alive,
                "n_dead": n_dead,
                "viability": round(n_alive / max(1, self.n_cells), 3),
            }

        return gt

    def enable_photobleaching(self, rate: float = 0.001):
        """Enable photobleaching on fluorescence channels.

        Args:
            rate: Fractional signal loss per exposure-ms.
        """
        self._pipeline[1].photobleach_rate = rate
        self._pipeline[2].photobleach_rate = rate

    def reset_photobleaching(self):
        """Reset accumulated photobleaching."""
        self._pipeline[1].reset_bleach()
        self._pipeline[2].reset_bleach()
