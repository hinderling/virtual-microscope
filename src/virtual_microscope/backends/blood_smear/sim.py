"""
BloodSmearSim — Peripheral blood smear simulation.

Simulates a Wright-Giemsa-stained blood smear with:
  - Red blood cells (RBCs): biconcave discs, ~7um diameter
  - White blood cells (WBCs): neutrophils, lymphocytes, monocytes, eosinophils
  - Platelets: tiny purple dots, often in small clusters

This is a STAINED, DRIED preparation — no dynamics, no fluorescence.
Brightfield only (RGB). The challenge is morphological classification.

Wright-Giemsa staining produces characteristic colors:
  - Background: pale pink/cream
  - RBCs: salmon pink with pale central pallor (biconcave disc)
  - WBC nuclei: dark purple/violet (basophilic chromatin)
  - WBC cytoplasm: varies by type (pale blue, pink, gray-blue)
  - Neutrophil granules: fine pink/lilac
  - Eosinophil granules: bright orange-red (refractile)
  - Platelets: purple granular

High-resolution rendering: all channels rendered at internal_scale x world_size
(default 4x), so higher objectives reveal genuine subcellular detail.

Usage via SimulationBridge:
    sim = BloodSmearSim(world_size=512, seed=42, internal_scale=4)
    bridge = SimulationBridge(sim)
"""

import numpy as np
import cv2
from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline


class BloodSmearSim(SimBase):
    """Peripheral blood smear simulation with high-resolution rendering.

    Channels:
      - mode 0: Brightfield (Wright-Giemsa stain) — the ONLY useful channel
      - mode 1: "nucleus channel" — renders WBC nuclei only (training aid)
      - mode 2: "membrane channel" — renders RBC outlines only (training aid)

    The primary workflow is brightfield-only morphological classification.
    """

    # WBC subtypes with RGB color parameters (Wright-Giemsa stain)
    WBC_TYPES = {
        "neutrophil": {
            "fraction": 0.60,
            "size_um": 13.0,
            "nucleus_lobes": (2, 5),
            "nucleus_rgb": (68, 40, 105),      # dark blue-purple
            "cyto_rgb": (220, 195, 210),       # pale pink
            "granule_rgb": (200, 165, 185),    # fine pink/lilac granules
        },
        "lymphocyte": {
            "fraction": 0.30,
            "size_um": 9.0,
            "nucleus_lobes": (1, 1),
            "nucleus_rgb": (48, 30, 85),       # very dark blue-purple
            "cyto_rgb": (185, 195, 220),       # thin pale blue rim
            "granule_rgb": None,
        },
        "monocyte": {
            "fraction": 0.05,
            "size_um": 17.0,
            "nucleus_lobes": (1, 1),
            "nucleus_rgb": (82, 55, 115),      # lighter blue-purple
            "cyto_rgb": (195, 195, 210),       # blue-gray
            "granule_rgb": None,
        },
        "eosinophil": {
            "fraction": 0.04,
            "size_um": 13.0,
            "nucleus_lobes": (2, 2),
            "nucleus_rgb": (62, 35, 100),      # dark blue-purple
            "cyto_rgb": (225, 210, 215),       # pale
            "granule_rgb": (235, 130, 50),     # vivid orange-red (coarse)
        },
        "basophil": {
            "fraction": 0.01,
            "size_um": 12.0,
            "nucleus_lobes": (2, 2),
            "nucleus_rgb": (30, 18, 60),       # very dark blue-purple (obscured)
            "cyto_rgb": (195, 185, 215),       # pale lilac
            "granule_rgb": (22, 12, 55),       # very dark blue-black granules
        },
    }

    # Abnormal RBC morphology types
    #
    # Shape variants: sickle, target, spherocyte (existing).
    # Inclusion variants (v4 — Wright-Giemsa references: StatPearls "Erythrocyte
    # Inclusions", Wikipedia "Howell-Jolly body", "Basophilic stippling",
    # eClinpath "Polychromasia vs reticulocytes"):
    #   - polychromatic: young RBC retaining ribosomal RNA, stains gray-blue
    #     instead of salmon-pink, slightly larger, no central pallor. Normal
    #     smears carry ~0.5–2% (regenerative response baseline); elevated in
    #     hemolytic anaemia and post-bleed recovery.
    #   - howell_jolly: single eccentric ~0.5 µm dark-purple DNA inclusion in
    #     an otherwise normal RBC. Normally cleared by the spleen, so seen in
    #     splenectomy, sickle-cell crisis, megaloblastic anaemia.
    #   - basophilic_stippling: multiple fine purple specks distributed across
    #     the cytoplasm (precipitated rRNA aggregates). Lead poisoning
    #     (coarse), thalassemia (fine), some haemoglobinopathies.
    RBC_MORPHOLOGIES = [
        "normal", "sickle", "target", "spherocyte",
        "polychromatic", "howell_jolly", "basophilic_stippling",
        "echinocyte",
    ]

    # Baseline polychromasia even with no user-supplied abnormality dict
    # — real "normal" smears show 0.5–2 % polychromatophils as a healthy
    # erythropoietic baseline. Picked 1.2 % for visual presence at typical
    # n_rbc=600 (~7 cells per smear).
    BASELINE_POLYCHROMASIA = 0.012

    def __init__(
        self,
        world_size: int = 512,
        viewport_width: int = 512,
        viewport_height: int = 512,
        n_rbc: int = 600,
        n_wbc: int = 12,
        n_platelets: int = 20,
        wbc_differential: dict = None,
        abnormal_rbc: dict = None,
        rouleaux_fraction: float = 0.0,
        seed: int = 42,
        fixed_dt: float = 0.0,
        internal_scale: int = 4,
    ):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=fixed_dt,
            auto_step=False, snaps_per_step=2,
            mode_map={
                ("mScarlet3(569/582)", "ORANGE"): 1,   # nuclei-aid
                ("miRFP670(642/670)", "RED"): 2,       # membrane-aid
            },
        )

        # Override DOF table (blood smear uses 0.5 for 100x instead of default 0.6)
        self._dof_table = {10: 6.0, 20: 4.0, 40: 1.5, 100: 0.5}

        self._noise_rng = np.random.default_rng(seed + 7777)

        # Cell counts
        self.n_rbc = n_rbc
        self.n_wbc = n_wbc
        self.n_platelets = n_platelets

        # WBC differential (fractions)
        if wbc_differential is not None:
            self._wbc_diff = wbc_differential
        else:
            self._wbc_diff = {k: v["fraction"] for k, v in self.WBC_TYPES.items()}

        # Abnormal RBC morphology: {"sickle": 0.05, "target": 0.03, "spherocyte": 0.02}
        self._abnormal_rbc = abnormal_rbc or {}
        self._rouleaux_fraction = rouleaux_fraction

        # RGB camera mode (Wright-Giemsa staining is color)
        self.rgb_mode = True

        # Giemsa stain colors (R, G, B) — calibrated to real Wright-Giemsa
        self._bg_color = np.array([236, 230, 230], dtype=np.float32)  # neutral pinkish-gray
        self._rbc_body = np.array([218, 158, 155], dtype=np.float32)  # salmon-pink (not orange)
        self._rbc_pallor = np.array([234, 220, 220], dtype=np.float32)  # stark pale pink center
        self._rbc_edge = np.array([198, 140, 140], dtype=np.float32)  # darker pink rim
        self._plt_color = np.array([130, 85, 145], dtype=np.float32)  # purple granules

        # Optical pipeline — shared across all modes (stained slide)
        p = OpticalPipeline()
        p.noise = {"photon_scale": 400, "read_noise": 2.0}
        p.vignette = 0.06
        self._pipeline = {0: p, 1: p, 2: p}

        # Generate cells
        self._generate_cells()

        # Pre-render full images at internal resolution
        self._bf_full = None
        self._nuc_full = None
        self._mem_full = None
        self._render_full()

    def _generate_cells(self):
        """Generate positions and types for all blood cells (world coordinates)."""
        margin = 20

        # -- RBCs -- jittered monolayer with relaxation to break the lattice.
        # Real smears in the working monolayer zone have RBCs that mostly avoid
        # overlap but show LOCAL density variation (clusters, small gaps,
        # occasional touching pairs) — never a regular grid.
        avg_spacing = (self.width - 2 * margin) / np.sqrt(self.n_rbc)
        grid_n = int(np.ceil(np.sqrt(self.n_rbc)))
        xs = np.linspace(margin + avg_spacing / 2, self.width - margin - avg_spacing / 2, grid_n)
        ys = np.linspace(margin + avg_spacing / 2, self.height - margin - avg_spacing / 2, grid_n)
        gx, gy = np.meshgrid(xs, ys)
        gx, gy = gx.ravel(), gy.ravel()
        # Shuffle and take n_rbc points
        idx_all = self.rng.permutation(len(gx))[:self.n_rbc]
        # Heavy positional jitter (0.55 vs 0.25 before): destroys the visible
        # quasi-grid without sacrificing average density. The jitter > spacing/2
        # range gives genuine cluster + gap structure characteristic of real smears.
        self._rbc_x = gx[idx_all] + self.rng.normal(0, avg_spacing * 0.55, self.n_rbc)
        self._rbc_y = gy[idx_all] + self.rng.normal(0, avg_spacing * 0.55, self.n_rbc)
        self._rbc_x = np.clip(self._rbc_x, margin, self.width - margin)
        self._rbc_y = np.clip(self._rbc_y, margin, self.height - margin)
        self._rbc_radius = self.rng.normal(3.5, 0.4, self.n_rbc).clip(2.5, 5.0)
        # Per-cell ovality (axis ratio b/a, where a is major axis = radius).
        # Real RBCs are not perfect circles when viewed from above on a smear:
        # a smear shears them slightly + many sit at small tilts. Aspect ratio
        # 0.85-1.0 covers normal variation (Bessis morphology atlas).
        self._rbc_axis_ratio = self.rng.uniform(0.85, 1.0, self.n_rbc)
        # Per-cell hue jitter — slight HbA-content variation between cells
        # (anisochromia is real; even normochromic smears have ~5% intensity
        # spread cell-to-cell from the staining run + thickness variation).
        self._rbc_tint = self.rng.normal(1.0, 0.07, self.n_rbc).clip(0.85, 1.15)
        # Assign RBC morphologies
        self._rbc_morph = ["normal"] * self.n_rbc
        for morph, frac in self._abnormal_rbc.items():
            if morph in self.RBC_MORPHOLOGIES:
                n_abnormal = int(round(frac * self.n_rbc))
                indices = self.rng.choice(
                    self.n_rbc, min(n_abnormal, self.n_rbc), replace=False
                )
                for idx in indices:
                    if self._rbc_morph[idx] == "normal":
                        self._rbc_morph[idx] = morph
        # Sickle cells get elongated shape + random angle
        self._rbc_angle = self.rng.uniform(0, np.pi, self.n_rbc)
        # Spherocytes are smaller, denser; polychromatic (reticulocytes) are
        # larger because they're younger / less-mature RBCs.
        for i in range(self.n_rbc):
            if self._rbc_morph[i] == "spherocyte":
                self._rbc_radius[i] *= 0.65
            elif self._rbc_morph[i] == "polychromatic":
                self._rbc_radius[i] *= 1.10

        # Baseline polychromasia — sprinkle a small fraction of normal cells
        # with the polychromatic flag so even an "untouched" smear shows the
        # normal regenerative trace. User can dial it up via abnormal_rbc.
        if "polychromatic" not in self._abnormal_rbc:
            n_baseline = int(round(self.BASELINE_POLYCHROMASIA * self.n_rbc))
            normal_idx = [i for i in range(self.n_rbc)
                          if self._rbc_morph[i] == "normal"]
            if n_baseline > 0 and len(normal_idx) >= n_baseline:
                pick = self.rng.choice(normal_idx, n_baseline, replace=False)
                for idx in pick:
                    self._rbc_morph[idx] = "polychromatic"
                    self._rbc_radius[idx] *= 1.10

        # Rouleaux: stacks of RBCs resembling coins stacked on edge.
        # Must be after morphology assignment (only normal RBCs form stacks).
        self._rbc_in_rouleaux = np.zeros(self.n_rbc, dtype=bool)
        self._rouleaux_stacks = []
        if self._rouleaux_fraction > 0:
            self._form_rouleaux(margin)

        # -- WBCs --
        wbc_types = []
        remaining = self.n_wbc
        type_names = list(self._wbc_diff.keys())
        for i, name in enumerate(type_names):
            if i == len(type_names) - 1:
                count = remaining
            else:
                count = round(self._wbc_diff[name] * self.n_wbc)
                count = min(count, remaining)
            wbc_types.extend([name] * count)
            remaining -= count

        self.rng.shuffle(wbc_types)
        self._wbc_types = wbc_types[: self.n_wbc]

        self._wbc_x = self.rng.uniform(
            margin + 15, self.width - margin - 15, self.n_wbc
        )
        self._wbc_y = self.rng.uniform(
            margin + 15, self.height - margin - 15, self.n_wbc
        )
        self._wbc_radius = np.array(
            [self.WBC_TYPES[t]["size_um"] / 2.0 for t in self._wbc_types]
        )

        # -- Platelets --
        self._plt_x = self.rng.uniform(margin, self.width - margin, self.n_platelets)
        self._plt_y = self.rng.uniform(margin, self.height - margin, self.n_platelets)
        n_clusters = max(1, self.n_platelets // 4)
        cluster_cx = self.rng.uniform(margin, self.width - margin, n_clusters)
        cluster_cy = self.rng.uniform(margin, self.height - margin, n_clusters)
        for i in range(self.n_platelets):
            if self.rng.random() < 0.4:
                ci = self.rng.integers(0, n_clusters)
                self._plt_x[i] = cluster_cx[ci] + self.rng.normal(0, 3)
                self._plt_y[i] = cluster_cy[ci] + self.rng.normal(0, 3)

    def _form_rouleaux(self, margin: int):
        """Arrange a fraction of RBCs into linear rouleaux stacks.

        Rouleaux are columns of RBCs stacked like coins. They form when
        elevated plasma proteins (fibrinogen, immunoglobulins) make RBCs
        sticky. In the smear, they appear as overlapping chains.

        Each stack: 3-7 cells, linear arrangement, ~40% diameter overlap.
        """
        n_in_rouleaux = int(self.n_rbc * self._rouleaux_fraction)
        if n_in_rouleaux < 3:
            return

        # Only recruit normal-morphology RBCs (sickle/spherocyte don't stack)
        normal_idx = [i for i in range(self.n_rbc)
                      if self._rbc_morph[i] == "normal"]
        n_available = min(n_in_rouleaux, len(normal_idx))
        recruited = self.rng.choice(normal_idx, n_available, replace=False)

        # Partition into stacks of 3-7 cells
        stacks = []
        ptr = 0
        while ptr < len(recruited):
            remaining = len(recruited) - ptr
            if remaining < 3:
                break
            size = min(remaining, int(self.rng.integers(3, 8)))
            stacks.append(recruited[ptr:ptr + size].tolist())
            ptr += size

        # Arrange each stack as a linear chain
        for stack_idx in stacks:
            n = len(stack_idx)
            # Stack center: use the first cell's position as anchor
            anchor = stack_idx[0]
            cx = self._rbc_x[anchor]
            cy = self._rbc_y[anchor]

            # Random stack orientation
            angle = self.rng.uniform(0, np.pi)
            ca, sa = np.cos(angle), np.sin(angle)

            # Overlap: cells spaced at 60% of diameter apart
            mean_r = float(np.mean(self._rbc_radius[stack_idx]))
            spacing = mean_r * 2 * 0.60  # 40% overlap between adjacent

            # Curvature: scales with stack length (longer → more arc)
            curvature = self.rng.uniform(-0.08, 0.08) * (1 + 0.15 * n)

            for j, cell_idx in enumerate(stack_idx):
                # Position along the stack
                offset = (j - (n - 1) / 2.0) * spacing
                # Slight lateral wobble for naturalism
                lat = self.rng.normal(0, 0.3)
                # Curvature: quadratic bend
                frac = j / max(1, n - 1) * 2 - 1  # -1 to 1
                lat += curvature * offset * offset * 0.1

                new_x = cx + offset * ca - lat * sa
                new_y = cy + offset * sa + lat * ca
                new_x = np.clip(new_x, margin, self.width - margin)
                new_y = np.clip(new_y, margin, self.height - margin)

                self._rbc_x[cell_idx] = new_x
                self._rbc_y[cell_idx] = new_y
                self._rbc_in_rouleaux[cell_idx] = True

            self._rouleaux_stacks.append({
                "indices": stack_idx,
                "center": (cx, cy),
                "angle_deg": float(np.degrees(angle)),
                "n_cells": n,
            })

    def _render_full(self):
        """Pre-render full-resolution images for all channels."""
        self._bf_full = self._render_bf()
        self._nuc_full = self._render_nuc()
        self._mem_full = self._render_mem()

    # -- RBC rendering --

    def _make_rbc_stamp(self, radius_internal: float,
                        axis_ratio: float = 1.0,
                        angle_rad: float = 0.0,
                        tint: float = 1.0) -> np.ndarray:
        """Create an RGB elliptical RBC biconcave-disc stamp (vectorised).

        Per-cell ovality (axis_ratio < 1) + per-cell rotation breaks the
        "perfect circle" cheap-fakes signal. Tint multiplies the body colour
        to add anisochromic variation cell-to-cell. Vectorised over the stamp
        bounding box (large speed-up vs the prior nested-loop renderer).

        Profile (in elliptical radial coord t in [0, ~1.2]):
          - t < 0.82: blend pallor (centre) -> body (~70% ring) per a sin profile
          - 0.75 < t < 1.0: edge-darkening ramp (membrane density)
          - 0.82 < t < 1.0: alpha-fade to background for soft membrane
        """
        # Bounding box sized for the major axis.
        r = int(np.ceil(radius_internal)) + 1
        size = 2 * r + 1

        body = self._rbc_body * tint
        pallor = self._rbc_pallor * (0.5 + 0.5 * tint)  # weak coupling
        edge = self._rbc_edge * tint
        bg = self._bg_color

        # Vectorised meshgrid in stamp coords centred at (r, r).
        ys, xs = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
        # Rotate into the cell's principal frame.
        ca, sa = np.cos(-angle_rad), np.sin(-angle_rad)
        xr = xs * ca - ys * sa
        yr = xs * sa + ys * ca
        # Elliptical normalised radius: a = radius_internal (major),
        # b = a * axis_ratio (minor). t = sqrt((xr/a)^2 + (yr/b)^2).
        b = max(1.0, radius_internal * axis_ratio)
        t = np.sqrt((xr / radius_internal) ** 2 + (yr / b) ** 2)

        stamp = np.broadcast_to(bg, (size, size, 3)).copy()
        inside = t <= 1.0
        if not np.any(inside):
            return stamp

        ti = t[inside][:, None]  # (N, 1) for broadcasting over RGB
        # Biconcave-disc radial profile: pallor at centre, peak at mid radius.
        ring_factor = np.power(np.sin(np.pi * ti), 0.7)
        color = pallor[None, :] * (1 - ring_factor) + body[None, :] * ring_factor

        # Outer edge: ramp toward darker rim color in t in (0.75, 1.0).
        edge_mask = ti > 0.75
        if np.any(edge_mask):
            edge_blend = (ti - 0.75) / 0.25
            edge_blend = np.clip(edge_blend, 0.0, 1.0)
            color = color * (1 - edge_blend * 0.3) + edge[None, :] * edge_blend * 0.3

        # Alpha-fade to background at very edge t > 0.82 (anti-aliased rim).
        rim = ti > 0.82
        if np.any(rim):
            edge_fade = np.clip((1.0 - ti) / 0.18, 0.0, 1.0)
            color = color * edge_fade + bg[None, :] * (1 - edge_fade)

        stamp_inside = stamp[inside]
        stamp_inside[:] = color
        stamp[inside] = stamp_inside
        return stamp

    # -- Inclusion overlays (paint over an already-stamped normal RBC) --

    def _paint_howell_jolly(self, img, cx, cy, radius_internal):
        """Paint a single eccentric Howell-Jolly body on an RBC.

        Real HJ bodies are ~0.5–1 µm dark-purple DNA inclusions, single per
        cell, eccentrically placed (often near the membrane). Wright-Giemsa
        stains them deep purple from the basophilic dye binding DNA.
        Distinguishable from overlying platelets because they lack the platelet
        halo (StatPearls "Erythrocyte Inclusions"; Wikipedia).
        """
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        # 0.5 µm at our 1 px/µm scale → 0.5 world px → 0.5*s internal px.
        # We render a small but clearly-visible dot ~ 0.18*radius.
        body_r = max(2, int(round(radius_internal * 0.18)))
        # Eccentric placement in the outer half of the cell (typically
        # peripheral but inside the membrane).
        jit = np.random.default_rng(int(cx * 19 + cy * 11) & 0xFFFFFFFF)
        ecc_d = jit.uniform(0.45, 0.70) * radius_internal
        ecc_t = jit.uniform(0, 2 * np.pi)
        px = int(cx + np.cos(ecc_t) * ecc_d)
        py = int(cy + np.sin(ecc_t) * ecc_d)
        # Deep purple — slightly darker than platelets so it reads as DNA.
        hj_color = tuple(int(c) for c in (self._plt_color * 0.55).clip(0, 255))
        if 0 <= px < iw and 0 <= py < ih:
            cv2.circle(img, (px, py), body_r, hj_color, -1)

    def _paint_basophilic_stippling(self, img, cx, cy, radius_internal):
        """Paint many fine basophilic stippling dots throughout RBC cytoplasm.

        Real basophilic stippling is precipitated rRNA aggregates: many
        small purple-blue specks scattered DIFFUSELY across the cell
        cytoplasm (no peripheral / nuclear bias — distinct from HJ).
        Lead poisoning gives coarse stippling; thalassaemia / haemoglobinopathy
        gives fine. We render a mid-density "diagnostic" stipple so it reads
        clearly at 100× without obliterating the host RBC pallor.
        """
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        jit = np.random.default_rng(int(cx * 23 + cy * 29) & 0xFFFFFFFF)
        # Stipple density: ~ 12–20 specks per cell, uniform random over disc.
        n_stipple = int(jit.integers(12, 22))
        # Specks are tiny (about 1–2 internal px at scale=4, < 1 viewport px
        # → small but visible after PSF blur and downsample).
        speck_r = max(1, s // 4)
        # Mid-purple — paler than HJ so the diffuse stippling pattern reads
        # as a *background texture* rather than discrete inclusions.
        st_color = tuple(int(c) for c in (self._plt_color * 0.75).clip(0, 255))
        # Sample with rejection inside the disc (avoid edge to stay in the cell)
        max_r = radius_internal * 0.78
        for _ in range(n_stipple):
            # Polar uniform-in-disc sample
            t = jit.uniform(0, 2 * np.pi)
            rr = max_r * np.sqrt(jit.uniform(0, 1))
            px = int(cx + np.cos(t) * rr)
            py = int(cy + np.sin(t) * rr)
            if 0 <= px < iw and 0 <= py < ih:
                cv2.circle(img, (px, py), speck_r, st_color, -1)

    def _render_polychromatic_rbc(self, img, cx, cy, radius_internal,
                                  axis_ratio, angle_rad):
        """Render a polychromatophilic (reticulocyte) RBC — gray-blue, no pallor.

        Young RBCs retain residual rRNA, which is acidic and binds the basic
        (blue) Wright-Giemsa dye. The cell appears slightly larger, lacks the
        biconcave central pallor (incomplete HbA fill), and shows a distinctive
        gray-blue tint (eClinpath; Wikipedia "Polychromasia"). Compared with
        the normal salmon-pink RBC, the polychromatic variant is the most
        visually distinctive trace of erythropoiesis on a peripheral smear.
        """
        # Build an elliptical disc the same way as _make_rbc_stamp, but with
        # the body colour shifted toward blue-gray and with no pallor.
        r = int(np.ceil(radius_internal)) + 1
        size = 2 * r + 1

        # Polychromatic body: tilt the salmon-body toward blue (boost B,
        # damp R). Aim for visible difference ≥ 30 counts in R-B, well over
        # the 10 % visibility heuristic for a 255-range channel.
        body_norm = self._rbc_body
        poly_body = np.array([
            body_norm[0] * 0.78,             # damp R
            body_norm[1] * 0.92,             # mild G damp
            min(255.0, body_norm[2] * 1.30), # boost B
        ], dtype=np.float32)
        poly_edge = poly_body * 0.85

        ys, xs = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
        ca, sa = np.cos(-angle_rad), np.sin(-angle_rad)
        xr = xs * ca - ys * sa
        yr = xs * sa + ys * ca
        b = max(1.0, radius_internal * axis_ratio)
        t = np.sqrt((xr / radius_internal) ** 2 + (yr / b) ** 2)

        bg = self._bg_color
        stamp = np.broadcast_to(bg, (size, size, 3)).copy()
        inside = t <= 1.0
        if not np.any(inside):
            return stamp

        ti = t[inside][:, None]
        # No pallor — uniform blue-gray fill from centre to mid-radius,
        # then ramp to edge color (the cell is more uniformly stained than
        # mature RBCs because no central thinning).
        color = poly_body[None, :].repeat(ti.shape[0], axis=0).copy()
        edge_mask = ti > 0.70
        if np.any(edge_mask):
            edge_blend = np.clip((ti - 0.70) / 0.30, 0.0, 1.0)
            color = color * (1 - edge_blend * 0.25) + poly_edge[None, :] * edge_blend * 0.25
        rim = ti > 0.85
        if np.any(rim):
            edge_fade = np.clip((1.0 - ti) / 0.15, 0.0, 1.0)
            color = color * edge_fade + bg[None, :] * (1 - edge_fade)
        stamp_inside = stamp[inside]
        stamp_inside[:] = color
        stamp[inside] = stamp_inside

        # Also paint diffuse fine puncta (residual ribosomes) — fewer than
        # basophilic stippling but visibly textured under the blue tint.
        # Reticulocytes shown with new methylene blue stain are the brilliant
        # network reference; under W-G the puncta are still faintly visible.
        rng_local = np.random.default_rng(int(cx * 37 + cy * 41) & 0xFFFFFFFF)
        n_dots = int(rng_local.integers(4, 9))
        speck_r = max(1, self.internal_scale // 4)
        speck_color = poly_body * 0.65
        max_rr = radius_internal * 0.72
        for _ in range(n_dots):
            theta = rng_local.uniform(0, 2 * np.pi)
            rr = max_rr * np.sqrt(rng_local.uniform(0, 1))
            sx = int(r + np.cos(theta) * rr)
            sy = int(r + np.sin(theta) * rr)
            if 0 <= sx < size and 0 <= sy < size and inside[sy, sx]:
                cv2.circle(stamp, (sx, sy), speck_r,
                           tuple(float(c) for c in speck_color), -1)

        # Paste onto img (centred on cx, cy).
        sh, sw = stamp.shape[:2]
        hr, wr = sh // 2, sw // 2
        iw, ih = self._iw, self._ih
        y0, y1 = cy - hr, cy - hr + sh
        x0, x1 = cx - wr, cx - wr + sw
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
        region = stamp[sy0: sy0 + (y1 - y0), sx0: sx0 + (x1 - x0)]
        if region.size > 0:
            target = img[y0:y1, x0:x1]
            img[y0:y1, x0:x1] = np.minimum(target, region)

    def _render_sickle_rbc(self, img, cx, cy, radius, angle):
        """Render a sickle (drepanocyte) shaped RBC in RGB.

        Real sickle cells span a continuum of shapes — classic elongated
        crescent ("boat"), compact spindle, holly-leaf — driven by the
        polymerised HbS fibre orientation. Per-cell elongation jitter
        breaks the "every sickle looks identical" pattern.
        """
        r = max(2, int(round(radius)))
        s = self.internal_scale
        # Per-cell jitter — stable across renders (deterministic from xy)
        jit = np.random.default_rng(int(cx * 13 + cy * 7))
        elong = jit.uniform(1.8, 2.8)            # length / radius
        thick = jit.uniform(0.35, 0.55)          # width / radius
        curve = jit.uniform(0.45, 0.65)          # crescent depth fraction
        axes = (int(r * elong), max(1, int(r * thick)))
        ang_deg = np.degrees(angle)
        # Dark salmon crescent body
        body_color = tuple(int(c) for c in (self._rbc_body * 0.75).clip(0, 255))
        cv2.ellipse(img, (cx, cy), axes, ang_deg, 0, 360, body_color, -1)
        # Lighter interior (curved membrane overlap)
        offset_x = int(np.cos(angle + np.pi / 2) * r * curve)
        offset_y = int(np.sin(angle + np.pi / 2) * r * curve)
        lighter = tuple(int(c) for c in self._bg_color.clip(0, 255))
        cv2.ellipse(
            img, (cx + offset_x, cy + offset_y),
            (int(r * (elong - 0.7)), max(1, int(r * (thick - 0.10)))),
            ang_deg, 0, 360, lighter, -1,
        )
        # Pointed tips — slightly asymmetric (the crescent is rarely perfectly
        # symmetric; one tip often more rounded than the other)
        tip_dist = r * (elong - 0.3)
        for sign in [-1, 1]:
            tip_r = max(1, int(r * jit.uniform(0.18, 0.30)))
            tip_color_dim = jit.uniform(0.75, 0.85)
            tip_color = tuple(int(c) for c in
                              (self._rbc_body * tip_color_dim).clip(0, 255))
            tx = cx + int(sign * tip_dist * np.cos(angle))
            ty = cy + int(sign * tip_dist * np.sin(angle))
            cv2.circle(img, (tx, ty), tip_r, tip_color, -1)

    def _render_target_rbc(self, img, cx, cy, radius):
        """Render a target cell (codocyte) in RGB.

        Real codocytes are NOT perfectly concentric — the central HbA spot
        is typically ECCENTRIC (the bell folds asymmetrically when flattened
        on the slide), and the cell itself has slight ovality. Rim and pallor
        ring are not perfect circles either. Per-cell jitter on:
          - cell axes (slight ovality + tilt)
          - centre-spot offset from cell centre (eccentricity)
          - centre-spot size + outer-rim thickness
        """
        r = max(2, int(round(radius)))
        # Per-cell deterministic jitter from position (stable across renders)
        jit = np.random.default_rng(int(cx * 31 + cy * 17))
        # Slight cell ovality (codocyte is leptocyte-like — flattened)
        axis_a = max(2, int(r * jit.uniform(0.95, 1.10)))
        axis_b = max(2, int(r * jit.uniform(0.85, 1.00)))
        ang = float(jit.uniform(0, 180))
        # Eccentric centre spot — bell folds off-axis
        ecc_d = jit.uniform(0.05, 0.30) * r
        ecc_t = jit.uniform(0, 2 * np.pi)
        cdx = int(np.cos(ecc_t) * ecc_d)
        cdy = int(np.sin(ecc_t) * ecc_d)
        # Variable inner-spot fraction (some cells have a tight bullseye,
        # others are folded with a wider central HbA disc)
        spot_frac = jit.uniform(0.32, 0.55)
        outer_frac = jit.uniform(0.65, 0.78)

        outer = tuple(int(c) for c in (self._rbc_body * 0.85).clip(0, 255))
        ring_light = tuple(int(c) for c in self._rbc_pallor.clip(0, 255))
        center_dark = tuple(int(c) for c in (self._rbc_body * 0.82).clip(0, 255))
        center_light = tuple(int(c) for c in (self._rbc_pallor * 0.97).clip(0, 255))
        # Outer rim — elliptical, not a perfect circle.
        cv2.ellipse(img, (cx, cy), (axis_a, axis_b), ang, 0, 360, outer, -1)
        # Pallor ring — slightly smaller ellipse.
        cv2.ellipse(img, (cx, cy),
                    (max(1, int(axis_a * outer_frac)),
                     max(1, int(axis_b * outer_frac))),
                    ang, 0, 360, ring_light, -1)
        # Central HbA spot — eccentric.
        cv2.circle(img, (cx + cdx, cy + cdy),
                   max(1, int(r * spot_frac)), center_dark, -1)
        # Tiny highlight on the spot (rare but visible in dense Hb cells).
        if spot_frac > 0.4:
            cv2.circle(img, (cx + cdx, cy + cdy),
                       max(1, int(r * 0.13)), center_light, -1)

    def _render_spherocyte_rbc(self, img, cx, cy, radius):
        """Render a spherocyte in RGB — uniformly dark, no central pallor."""
        r = max(1, int(round(radius)))
        lt = max(1, self.internal_scale // 2)
        # Uniformly stained (no biconcave = no pallor)
        body = tuple(int(c) for c in (self._rbc_body * 0.82).clip(0, 255))
        rim = tuple(int(c) for c in (self._rbc_body * 0.75).clip(0, 255))
        cv2.circle(img, (cx, cy), r, body, -1)
        cv2.circle(img, (cx, cy), r, rim, lt)

    def _render_echinocyte_rbc(self, img, cx, cy, radius_internal):
        """Render an echinocyte (burr cell) in RGB.

        Real echinocytes have 10-30 short, blunt, evenly spaced spicules
        around the rim with central pallor preserved (ScienceDirect /
        Wikipedia "Echinocyte"; ASH Image Bank). Most often an EDTA-storage
        artifact (~5-20 % of routine smears) — also uremia, pyruvate-kinase
        deficiency. Distinct from acanthocytes (fewer, irregular, longer).
        """
        s = self.internal_scale
        r = max(2, int(round(radius_internal)))

        # Substrate: a normal-looking RBC body (we keep the biconcave pallor
        # because echinocytes preserve central pallor — they're shape-edge
        # changes, not Hb changes). Use the cached body+pallor colours.
        body = tuple(int(c) for c in (self._rbc_body * 0.92).clip(0, 255))
        pallor = tuple(int(c) for c in self._rbc_pallor.clip(0, 255))
        edge = tuple(int(c) for c in (self._rbc_edge * 0.95).clip(0, 255))
        cv2.circle(img, (cx, cy), r, body, -1)
        cv2.circle(img, (cx, cy), max(1, int(r * 0.45)), pallor, -1)

        # Spicules: 14-22 short, blunt, evenly distributed around the rim,
        # with mild jitter on length + angular spacing. Length ~25 % of r,
        # tip width ~ s (small but visible after the PSF blur + downsample).
        jit = np.random.default_rng(int(cx * 41 + cy * 43) & 0xFFFFFFFF)
        n_spic = int(jit.integers(14, 23))
        # Angular jitter < spacing/2 keeps the "evenly spaced" look while
        # avoiding a perfect circle of pins.
        base_angles = np.linspace(0, 2 * np.pi, n_spic, endpoint=False)
        ang_jitter = jit.uniform(-np.pi / (1.6 * n_spic),
                                 np.pi / (1.6 * n_spic), n_spic)
        # Per-spicule length jitter (real echinocytes have slightly variable
        # spicule lengths — never identical).
        len_jitter = jit.uniform(0.18, 0.32, n_spic)
        for k in range(n_spic):
            a = base_angles[k] + ang_jitter[k]
            ca, sa = np.cos(a), np.sin(a)
            # Spicule base (just inside the rim)
            bx = cx + int(r * 0.92 * ca)
            by = cy + int(r * 0.92 * sa)
            # Spicule tip (extends beyond rim)
            tx = cx + int(r * (1.0 + len_jitter[k]) * ca)
            ty = cy + int(r * (1.0 + len_jitter[k]) * sa)
            cv2.line(img, (bx, by), (tx, ty), edge,
                     thickness=max(1, s // 2))
            # Blunt tip: small filled circle at the spicule end (so the
            # spicule doesn't taper to a single pixel; real echinocyte
            # spicules are blunt, not sharp like acanthocytes).
            cv2.circle(img, (tx, ty), max(1, s // 4), edge, -1)

    # -- Brightfield rendering --

    def _render_bf(self) -> np.ndarray:
        """Render Wright-Giemsa stained brightfield in RGB at internal resolution."""
        s = self.internal_scale
        iw, ih = self._iw, self._ih

        # RGB background (cream/pink) with low-frequency stain modulation —
        # real Wright-Giemsa slides have visible thickness/stain gradients.
        img = np.empty((ih, iw, 3), dtype=np.float32)
        img[:] = self._bg_color

        # Low-frequency stain modulation: 32x32 noise, upsampled and blurred.
        # Gives the slide a slight uneven "wash" without obvious tiling.
        lf_noise = self._noise_rng.normal(0, 1.0, (32, 32)).astype(np.float32)
        lf_noise = cv2.resize(lf_noise, (iw, ih), interpolation=cv2.INTER_CUBIC)
        # Per-channel scaling: pink/red channels modulate more (stain density).
        img[..., 0] += lf_noise * 4.0   # R
        img[..., 1] += lf_noise * 2.5   # G
        img[..., 2] += lf_noise * 2.0   # B

        # High-frequency background noise (per-pixel correlated across RGB).
        bg_noise = self._noise_rng.normal(
            0, 1.5, (self.height, self.width)
        ).astype(np.float32)
        if s > 1:
            bg_noise = cv2.resize(
                bg_noise, (iw, ih), interpolation=cv2.INTER_LINEAR
            )
        img += bg_noise[:, :, None]

        # Stain precipitate: scattered tiny dark purple/red specks throughout
        # the background. Real Giemsa films have ~10-100 visible precipitate
        # dots per high-power field from azure-eosin aggregates.
        n_precip = int((iw * ih) / 8000)  # ~density-matched at internal_scale=4
        px = self._noise_rng.integers(0, iw, n_precip)
        py = self._noise_rng.integers(0, ih, n_precip)
        precip_color = (self._plt_color * 0.6).astype(np.float32)  # dim purple
        precip_r = max(1, s // 4)
        for k in range(n_precip):
            cv2.circle(img, (int(px[k]), int(py[k])), precip_r,
                       tuple(float(c) for c in precip_color), -1)

        # -- RBC stamps (cached per quantized (radius, axis_ratio) bin) --
        # axis_ratio is binned to 0.05 steps; per-cell rotation is applied at
        # paste time (we still need a single oriented stamp per cell because
        # rotation is baked into the stamp). We bin angle to 12 buckets (15°)
        # to keep cache size O(radius_bins x ratio_bins x 12) ≈ small.
        stamp_cache = {}
        for i in range(self.n_rbc):
            r_scaled = self._rbc_radius[i] * s
            r_key = round(r_scaled * 2) / 2
            ratio_key = round(self._rbc_axis_ratio[i] * 20) / 20
            ang_key = round(self._rbc_angle[i] / (np.pi / 12)) % 12  # 12 bins
            tint_key = round(self._rbc_tint[i] * 20) / 20
            key = (r_key, ratio_key, int(ang_key), tint_key)
            if key not in stamp_cache:
                stamp_cache[key] = self._make_rbc_stamp(
                    r_key,
                    axis_ratio=ratio_key,
                    angle_rad=ang_key * (np.pi / 12),
                    tint=tint_key,
                )

        # -- RBCs --
        # Pre-compute transmittance reference for rouleaux stacking
        bg_f = self._bg_color.astype(np.float32)

        for i in range(self.n_rbc):
            cx = self._s(self._rbc_x[i])
            cy = self._s(self._rbc_y[i])
            r_scaled = self._sf(self._rbc_radius[i])
            morph = self._rbc_morph[i]

            if morph == "sickle":
                self._render_sickle_rbc(
                    img, cx, cy, r_scaled, self._rbc_angle[i]
                )
            elif morph == "target":
                self._render_target_rbc(img, cx, cy, r_scaled)
            elif morph == "spherocyte":
                self._render_spherocyte_rbc(img, cx, cy, r_scaled)
            elif morph == "echinocyte":
                self._render_echinocyte_rbc(img, cx, cy, r_scaled)
            elif morph == "polychromatic":
                # Reticulocyte: gray-blue tinted RBC, no central pallor.
                # Reuses the cell's per-cell ovality + angle for consistency.
                self._render_polychromatic_rbc(
                    img, cx, cy, r_scaled,
                    axis_ratio=self._rbc_axis_ratio[i],
                    angle_rad=self._rbc_angle[i],
                )
            else:
                # Normal cell stamp paste — also the substrate for
                # howell_jolly and basophilic_stippling overlays.
                r_key = round(r_scaled * 2) / 2
                ratio_key = round(self._rbc_axis_ratio[i] * 20) / 20
                ang_key = round(self._rbc_angle[i] / (np.pi / 12)) % 12
                tint_key = round(self._rbc_tint[i] * 20) / 20
                stamp = stamp_cache[(r_key, ratio_key, int(ang_key), tint_key)]
                sh, sw = stamp.shape[:2]
                hr, wr = sh // 2, sw // 2
                y0, y1 = cy - hr, cy - hr + sh
                x0, x1 = cx - wr, cx - wr + sw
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
                region = stamp[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
                if region.size > 0:
                    target = img[y0:y1, x0:x1]
                    if self._rbc_in_rouleaux[i]:
                        # Rouleaux: transmittance multiplication for optical
                        # density accumulation. Where stamp equals bg, T=1
                        # (no change); where stamp is cell body, T<1 (darken).
                        # Overlapping cells compound: bg * T1 * T2.
                        transmittance = region / bg_f[None, None, :]
                        np.clip(transmittance, 0.01, 1.0, out=transmittance)
                        img[y0:y1, x0:x1] = target * transmittance
                    else:
                        # Normal: per-channel minimum (darker wins)
                        img[y0:y1, x0:x1] = np.minimum(target, region)

                # Inclusion overlays (after the body has been pasted)
                if morph == "howell_jolly":
                    self._paint_howell_jolly(img, cx, cy, r_scaled)
                elif morph == "basophilic_stippling":
                    self._paint_basophilic_stippling(img, cx, cy, r_scaled)

        # -- WBCs --
        for i in range(self.n_wbc):
            self._render_wbc_bf(img, i)

        # -- Platelets --
        plt_r = max(1, s // 2)
        plt_color = tuple(int(c) for c in self._plt_color)
        for i in range(self.n_platelets):
            cx = self._s(self._plt_x[i])
            cy = self._s(self._plt_y[i])
            if 0 <= cx < iw and 0 <= cy < ih:
                cv2.circle(img, (cx, cy), plt_r, plt_color, -1)

        return np.clip(img, 0, 255).astype(np.uint8)

    def _add_chromatin_texture(self, img, lx, ly, lobe_r, nuc_rgb, rng_local,
                               n_clumps_range=(3, 7), n_pale_range=(2, 5)):
        """Stipple a filled nuclear lobe with heterochromatin clumps + pale gaps.

        Real Wright-Giemsa neutrophil/eosinophil/basophil heterochromatin is
        marginalized to the lobe edge with discrete dark clumps; euchromatic
        parachromatin areas appear as pale lighter spots near nuclear pores.
        Without this texture, lobes read as solid purple discs.

        Clump positions biased toward the lobe periphery (real heterochromatin
        is membrane-marginalized). Pale spots scattered uniformly.
        """
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        # Darker clump (heterochromatin) — push toward black-purple
        clump_rgb = tuple(max(0, int(c * 0.55)) for c in nuc_rgb)
        # Pale gap (euchromatin/parachromatin) — push toward cytoplasm tone
        pale_rgb = tuple(min(255, int(c * 1.6 + 30)) for c in nuc_rgb)

        n_clumps = int(rng_local.integers(*n_clumps_range))
        for _ in range(n_clumps):
            # Bias to outer half of the lobe (peripheral heterochromatin)
            radial = rng_local.uniform(0.45, 0.85) * lobe_r
            theta = rng_local.uniform(0, 2 * np.pi)
            px = lx + int(radial * np.cos(theta))
            py = ly + int(radial * np.sin(theta))
            if 0 <= px < iw and 0 <= py < ih:
                cv2.circle(img, (px, py),
                           max(1, int(lobe_r * 0.18)), clump_rgb, -1)

        n_pale = int(rng_local.integers(*n_pale_range))
        for _ in range(n_pale):
            radial = rng_local.uniform(0.0, 0.55) * lobe_r
            theta = rng_local.uniform(0, 2 * np.pi)
            px = lx + int(radial * np.cos(theta))
            py = ly + int(radial * np.sin(theta))
            if 0 <= px < iw and 0 <= py < ih:
                cv2.circle(img, (px, py),
                           max(1, int(lobe_r * 0.12)), pale_rgb, -1)

    def _render_wbc_bf(self, img: np.ndarray, idx: int):
        """Render a single WBC on the RGB brightfield image at internal resolution."""
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        lt = max(1, s // 2)

        wtype = self._wbc_types[idx]
        params = self.WBC_TYPES[wtype]
        cx = self._s(self._wbc_x[idx])
        cy = self._s(self._wbc_y[idx])
        r = self._sf(self._wbc_radius[idx])

        nuc_rgb = params["nucleus_rgb"]
        cyto_rgb = params["cyto_rgb"]
        gran_rgb = params["granule_rgb"]

        # Clear area (WBCs displace RBCs)
        clear_color = tuple(int(c) for c in (self._bg_color * 0.97))
        cv2.circle(img, (cx, cy), int(r) + s, clear_color, -1)
        # Cytoplasm
        cv2.circle(img, (cx, cy), int(r), cyto_rgb, -1)
        # Cell membrane ring (slightly darker)
        mem_rgb = tuple(max(0, c - 15) for c in cyto_rgb)
        cv2.circle(img, (cx, cy), int(r), mem_rgb, lt)

        rng_local = np.random.default_rng(idx * 1000 + 42)

        if wtype == "neutrophil":
            # "Sausages on a string" — 3-5 elongated kidney-shaped lobes
            # joined by thin chromatin filaments. Real PMN nuclei are NOT a
            # ring of separated balls (the previous renderer's flower-petal
            # arrangement); they are a CHAIN curling within the cell. References:
            # Univ Leeds Histology Guide, ASH Image Bank, StatPearls (2024)
            # "lobes connected by a thin filament that contains no internal
            # chromatin, giving it the appearance of a solid, dark, thread-like
            # line".
            n_lobes = int(rng_local.integers(3, 6))
            # Lobe geometry: elongated ellipse (a > b), oriented along the chain.
            lobe_a = r * 0.32        # major (along chain)
            lobe_b = r * 0.22        # minor (perpendicular)
            # Chain step: lobes ALMOST TOUCH (centre-to-centre = ~1.4 lobe_a),
            # connected by a visible chromatin filament between them.
            step = lobe_a * 1.45
            # Build a curved chain (Brownian-bridge-style) inside the cell.
            # Start at the cell centre, take a random initial heading, and
            # turn ±20-50° between each lobe so the chain curls (and
            # frequently doubles back into a horseshoe / W shape).
            heading = rng_local.uniform(0, 2 * np.pi)
            # Anchor the chain so its bbox sits inside the cell (tilted backward
            # half a chain length from the cell centre).
            chain_len = step * (n_lobes - 1)
            ax = cx - int(0.5 * chain_len * np.cos(heading))
            ay = cy - int(0.5 * chain_len * np.sin(heading))
            lobe_positions = []
            lobe_angles = []
            cur_x, cur_y = float(ax), float(ay)
            for j in range(n_lobes):
                # Clamp the lobe centre inside the cell radius (-0.6 r so the
                # lobe doesn't poke out past the membrane).
                dx = cur_x - cx
                dy = cur_y - cy
                d = np.sqrt(dx * dx + dy * dy)
                if d > r * 0.6:
                    cur_x = cx + dx * (r * 0.6) / d
                    cur_y = cy + dy * (r * 0.6) / d
                lx = int(round(cur_x))
                ly = int(round(cur_y))
                # Per-lobe size jitter (real lobes vary 0.85-1.15× in volume)
                size_jit = rng_local.uniform(0.85, 1.15)
                a_j = max(2, int(lobe_a * size_jit))
                b_j = max(2, int(lobe_b * size_jit))
                ang_deg = float(np.degrees(heading))
                cv2.ellipse(img, (lx, ly), (a_j, b_j), ang_deg, 0, 360,
                            nuc_rgb, -1)
                lobe_positions.append((lx, ly))
                lobe_angles.append(heading)
                # Heterochromatin clumps + parachromatin gaps inside the lobe
                self._add_chromatin_texture(
                    img, lx, ly, max(b_j, int(lobe_b)),
                    nuc_rgb, rng_local
                )
                # Lobe rim (slightly lighter) emphasises each lobe boundary
                lobe_rim = tuple(min(255, c + 18) for c in nuc_rgb)
                cv2.ellipse(img, (lx, ly), (a_j, b_j), ang_deg, 0, 360,
                            lobe_rim, lt)
                # Advance chain: turn by 25-60° (signed), step forward.
                turn = rng_local.uniform(0.45, 1.10) * (1 if rng_local.random() < 0.5 else -1)
                heading += turn
                cur_x += step * np.cos(heading)
                cur_y += step * np.sin(heading)

            # Thin DARK chromatin filaments between adjacent lobes (no gaps —
            # real PMNs show solid dark threads, not cytoplasm pinches).
            # Strand colour = nuclear colour but slightly lighter, drawn at
            # internal-scale-aware thickness so it survives PSF + downsample.
            strand_rgb = tuple(max(0, c - 10) for c in nuc_rgb)
            for j in range(len(lobe_positions) - 1):
                p1 = lobe_positions[j]
                p2 = lobe_positions[j + 1]
                cv2.line(img, p1, p2, strand_rgb, max(1, lt))

            # Granules (fine pink/lilac)
            if gran_rgb:
                n_granules = rng_local.integers(8, 20)
                gran_r = max(1, s // 2)
                for _ in range(n_granules):
                    gx = cx + int(rng_local.normal(0, r * 0.4))
                    gy = cy + int(rng_local.normal(0, r * 0.4))
                    if 0 <= gx < iw and 0 <= gy < ih:
                        d = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
                        if d < r * 0.85:
                            cv2.circle(img, (gx, gy), gran_r, gran_rgb, -1)

        elif wtype == "lymphocyte":
            nuc_r = r * 0.78
            cv2.circle(img, (cx, cy), max(2, int(nuc_r)), nuc_rgb, -1)
            # Dense chromatin clump
            darker_nuc = tuple(max(0, c - 10) for c in nuc_rgb)
            cv2.circle(img, (cx, cy), max(1, int(nuc_r * 0.4)),
                       darker_nuc, -1)
            # Coarse "block" chromatin (lymphocyte-style — denser clumps,
            # fewer pale gaps than a granulocyte lobe)
            self._add_chromatin_texture(
                img, cx, cy, nuc_r, nuc_rgb, rng_local,
                n_clumps_range=(5, 9), n_pale_range=(1, 3)
            )

        elif wtype == "monocyte":
            # Single kidney/horseshoe-shaped nucleus, eccentrically placed,
            # with PALER chromatin than other WBCs ("soft, spongy, lighter
            # staining" per StatPearls / labCE / Histology of Leeds). The
            # previous bilobed renderer was drawing eosinophil morphology —
            # malaria-audit lesson, sibling-subtype contamination.
            # Reference shape: ellipse with one circular indentation (bite
            # taken out by overdrawing in cytoplasm colour at the indent).
            nuc_a = r * 0.72         # major axis (large, fills ~3:1 N:C)
            nuc_b = r * 0.55         # minor axis
            # Eccentric placement (offset from cell centre)
            ecc_d = rng_local.uniform(0.08, 0.20) * r
            ecc_t = rng_local.uniform(0, 2 * np.pi)
            ncx = cx + int(np.cos(ecc_t) * ecc_d)
            ncy = cy + int(np.sin(ecc_t) * ecc_d)
            # Random nuclear orientation (+ "bite" direction perpendicular)
            nuc_ang = rng_local.uniform(0, np.pi)
            nuc_ang_deg = float(np.degrees(nuc_ang))
            cv2.ellipse(img, (ncx, ncy), (int(nuc_a), int(nuc_b)),
                        nuc_ang_deg, 0, 360, nuc_rgb, -1)
            # Carve the indentation: place a cytoplasm-coloured ellipse
            # offset perpendicular to the nuclear major axis. This is what
            # makes the kidney/bean shape — a CONCAVE bite into the nucleus.
            bite_ang = nuc_ang + np.pi / 2 * (1 if rng_local.random() < 0.5 else -1)
            bite_dx = np.cos(bite_ang) * nuc_b * 0.85
            bite_dy = np.sin(bite_ang) * nuc_b * 0.85
            bite_cx = ncx + int(bite_dx)
            bite_cy = ncy + int(bite_dy)
            bite_a = int(nuc_a * 0.65)
            bite_b = int(nuc_b * 0.85)
            cv2.ellipse(img, (bite_cx, bite_cy), (bite_a, bite_b),
                        nuc_ang_deg, 0, 360, cyto_rgb, -1)
            # Soft nuclear rim (slightly darker outline of the kidney shape)
            rim_rgb = tuple(max(0, c - 12) for c in nuc_rgb)
            cv2.ellipse(img, (ncx, ncy), (int(nuc_a), int(nuc_b)),
                        nuc_ang_deg, 0, 360, rim_rgb, lt)
            # Lacy/reticulate chromatin — many pale gaps, few clumps. The
            # texture is the diagnostic "ground glass" / "spongy" appearance.
            self._add_chromatin_texture(
                img, ncx, ncy, max(nuc_b, 4.0), nuc_rgb, rng_local,
                n_clumps_range=(2, 4), n_pale_range=(5, 9)
            )
            # Cytoplasmic vacuoles (monocyte signature) — keep the existing
            # 3 small vacuole pattern.
            vac_r = max(1, s // 2)
            vac_rgb = tuple(min(255, c + 10) for c in cyto_rgb)
            for _ in range(3):
                vx = cx + int(rng_local.normal(0, r * 0.3))
                vy = cy + int(rng_local.normal(0, r * 0.3))
                cv2.circle(img, (vx, vy), vac_r, vac_rgb, -1)

        elif wtype == "eosinophil":
            # Bilobed nucleus with two POTATO-SHAPED (elongated ovoid) lobes
            # joined by a visible thick chromatin bridge. ~80 % of eosinophils
            # show this classic shape (Blood Project; ASH Image Bank). Lobes
            # are round-to-ovoid with dense compact chromatin. The previous
            # renderer drew two perfect circles — looked like a snowman, not
            # a potato pair.
            lobe_a = r * 0.40        # major (along bridge axis)
            lobe_b = r * 0.30        # minor
            # Random orientation of the bridge axis (0-180°)
            bridge_ang = rng_local.uniform(0, np.pi)
            ang_deg = float(np.degrees(bridge_ang))
            offset = r * 0.40
            ox = np.cos(bridge_ang) * offset
            oy = np.sin(bridge_ang) * offset
            l1 = (cx - int(ox), cy - int(oy))
            l2 = (cx + int(ox), cy + int(oy))
            # Per-lobe size jitter (the two lobes are NOT perfectly equal —
            # ~10-20 % size variation is normal)
            sj1 = rng_local.uniform(0.90, 1.10)
            sj2 = rng_local.uniform(0.90, 1.10)
            cv2.ellipse(img, l1,
                        (max(2, int(lobe_a * sj1)),
                         max(2, int(lobe_b * sj1))),
                        ang_deg, 0, 360, nuc_rgb, -1)
            cv2.ellipse(img, l2,
                        (max(2, int(lobe_a * sj2)),
                         max(2, int(lobe_b * sj2))),
                        ang_deg, 0, 360, nuc_rgb, -1)
            # Heterochromatin clumps in each lobe (dense, compact chromatin)
            for (lx, ly) in [l1, l2]:
                self._add_chromatin_texture(
                    img, lx, ly, lobe_b, nuc_rgb, rng_local,
                    n_clumps_range=(2, 5), n_pale_range=(1, 3)
                )
            # Visible chromatin bridge — slightly darker than nucleus so it
            # reads as a real connecting strand, drawn at full lobe-rim
            # thickness so it survives PSF + downsample.
            bridge_rgb = tuple(max(0, c - 8) for c in nuc_rgb)
            cv2.line(img, l1, l2, bridge_rgb, max(2, lt + 1))

            # Eosinophil granules: LARGE, coarse, densely packed orange-red.
            # Real eosinophil granules are REFRACTILE — variable size, variable
            # saturation, occasional pale highlights from refraction. Per-granule
            # size jitter (0.7-1.3 of base) and color jitter eliminates the
            # "perfectly even orange specks" cheap-fakes signal.
            if gran_rgb:
                n_granules = rng_local.integers(50, 80)
                base_gran_r = max(2, int(s * 1.3))
                gran_arr = np.array(gran_rgb, dtype=np.float32)
                for _ in range(n_granules):
                    gx = cx + int(rng_local.normal(0, r * 0.45))
                    gy = cy + int(rng_local.normal(0, r * 0.45))
                    if 0 <= gx < iw and 0 <= gy < ih:
                        d = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
                        if d < r * 0.90:
                            d_lobe1 = np.sqrt(
                                (gx - l1[0]) ** 2 + (gy - l1[1]) ** 2)
                            d_lobe2 = np.sqrt(
                                (gx - l2[0]) ** 2 + (gy - l2[1]) ** 2)
                            # Avoid placing granules on top of either lobe.
                            # Use lobe_b (minor axis) as exclusion radius; close
                            # enough since granules sample isotropically.
                            if d_lobe1 > lobe_b * 0.95 and d_lobe2 > lobe_b * 0.95:
                                # Per-granule size + color jitter
                                size_jit = rng_local.uniform(0.7, 1.3)
                                color_jit = rng_local.uniform(0.85, 1.15)
                                gr = max(1, int(base_gran_r * size_jit))
                                gc = tuple(int(np.clip(c * color_jit, 0, 255))
                                           for c in gran_arr)
                                cv2.circle(img, (gx, gy), gr, gc, -1)

        elif wtype == "basophil":
            # Basophil: bilobed nucleus largely obscured by coarse dark granules
            lobe_r = r * 0.30
            offset = int(r * 0.30)
            cv2.circle(img, (cx - offset, cy), max(2, int(lobe_r)),
                       nuc_rgb, -1)
            cv2.circle(img, (cx + offset, cy), max(2, int(lobe_r)),
                       nuc_rgb, -1)
            for (lx, ly) in [(cx - offset, cy), (cx + offset, cy)]:
                self._add_chromatin_texture(
                    img, lx, ly, lobe_r, nuc_rgb, rng_local,
                    n_clumps_range=(2, 4), n_pale_range=(1, 2)
                )
            # Very dark, coarse, large granules filling most of cytoplasm
            # — per-granule size + color jitter (basophil granules are
            # famously variable in size, often water-soluble so partial dissolution).
            if gran_rgb:
                n_granules = rng_local.integers(15, 30)
                base_gran_r = max(2, int(s * 1.5))
                gran_arr = np.array(gran_rgb, dtype=np.float32)
                for _ in range(n_granules):
                    gx = cx + int(rng_local.normal(0, r * 0.40))
                    gy = cy + int(rng_local.normal(0, r * 0.40))
                    if 0 <= gx < iw and 0 <= gy < ih:
                        d = np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
                        if d < r * 0.88:
                            size_jit = rng_local.uniform(0.6, 1.4)
                            color_jit = rng_local.uniform(0.7, 1.2)
                            gr = max(1, int(base_gran_r * size_jit))
                            gc = tuple(int(np.clip(c * color_jit, 0, 255))
                                       for c in gran_arr)
                            cv2.circle(img, (gx, gy), gr, gc, -1)

    # -- Nucleus channel --

    def _render_nuc(self) -> np.ndarray:
        """Render WBC nuclei only (fluorescence channel) at internal resolution.

        Nuclear morphology is the key differentiator:
        - Neutrophil: 2-4 separate lobes
        - Lymphocyte: single large round nucleus
        - Monocyte: kidney/bean-shaped
        - Eosinophil: bilobed
        """
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        img = np.zeros((ih, iw), dtype=np.float32)

        for i in range(self.n_wbc):
            wtype = self._wbc_types[i]
            params = self.WBC_TYPES[wtype]
            cx = self._s(self._wbc_x[i])
            cy = self._s(self._wbc_y[i])
            r = self._sf(self._wbc_radius[i])
            # Darker nucleus RGB → brighter in fluorescence
            nuc_bright = 255 - int(np.mean(params["nucleus_rgb"]))

            rng_local = np.random.default_rng(i * 1000 + 42)

            if wtype == "neutrophil":
                # Mirror BF chain layout (sausage chain with strands), so the
                # nuclei-aux fluorescence channel agrees with the BF nucleus.
                n_lobes = int(rng_local.integers(3, 6))
                lobe_a = r * 0.32
                lobe_b = r * 0.22
                step = lobe_a * 1.45
                heading = rng_local.uniform(0, 2 * np.pi)
                chain_len = step * (n_lobes - 1)
                ax = cx - int(0.5 * chain_len * np.cos(heading))
                ay = cy - int(0.5 * chain_len * np.sin(heading))
                cur_x, cur_y = float(ax), float(ay)
                lobe_pts = []
                for j in range(n_lobes):
                    dx = cur_x - cx
                    dy = cur_y - cy
                    d = np.sqrt(dx * dx + dy * dy)
                    if d > r * 0.6:
                        cur_x = cx + dx * (r * 0.6) / d
                        cur_y = cy + dy * (r * 0.6) / d
                    lx = int(round(cur_x))
                    ly = int(round(cur_y))
                    sj = rng_local.uniform(0.85, 1.15)
                    a_j = max(2, int(lobe_a * sj))
                    b_j = max(2, int(lobe_b * sj))
                    cv2.ellipse(img, (lx, ly), (a_j, b_j),
                                float(np.degrees(heading)), 0, 360,
                                nuc_bright, -1)
                    lobe_pts.append((lx, ly))
                    turn = rng_local.uniform(0.45, 1.10) * (1 if rng_local.random() < 0.5 else -1)
                    heading += turn
                    cur_x += step * np.cos(heading)
                    cur_y += step * np.sin(heading)
                # Connecting strands
                for j in range(len(lobe_pts) - 1):
                    cv2.line(img, lobe_pts[j], lobe_pts[j + 1],
                             nuc_bright, max(1, s // 2))

            elif wtype == "lymphocyte":
                nuc_r = r * 0.75
                cv2.circle(img, (cx, cy), max(2, int(nuc_r)), nuc_bright, -1)

            elif wtype == "monocyte":
                # Single kidney/bean-shaped nucleus — mirror the new BF
                # rendering. Eccentric ellipse with cytoplasm-coloured
                # indentation = aux channel zero (nucleus absent at indent).
                nuc_a = r * 0.72
                nuc_b = r * 0.55
                ecc_d = rng_local.uniform(0.08, 0.20) * r
                ecc_t = rng_local.uniform(0, 2 * np.pi)
                ncx = cx + int(np.cos(ecc_t) * ecc_d)
                ncy = cy + int(np.sin(ecc_t) * ecc_d)
                nuc_ang = rng_local.uniform(0, np.pi)
                nuc_ang_deg = float(np.degrees(nuc_ang))
                cv2.ellipse(img, (ncx, ncy), (int(nuc_a), int(nuc_b)),
                            nuc_ang_deg, 0, 360, nuc_bright, -1)
                # Bite (indentation) — fill with 0
                bite_ang = nuc_ang + np.pi / 2 * (1 if rng_local.random() < 0.5 else -1)
                bite_dx = np.cos(bite_ang) * nuc_b * 0.85
                bite_dy = np.sin(bite_ang) * nuc_b * 0.85
                bite_cx = ncx + int(bite_dx)
                bite_cy = ncy + int(bite_dy)
                cv2.ellipse(img, (bite_cx, bite_cy),
                            (int(nuc_a * 0.65), int(nuc_b * 0.85)),
                            nuc_ang_deg, 0, 360, 0, -1)

            elif wtype == "eosinophil":
                # Bilobed potato-shaped lobes joined by visible bridge.
                lobe_a = r * 0.40
                lobe_b = r * 0.30
                bridge_ang = rng_local.uniform(0, np.pi)
                ang_deg = float(np.degrees(bridge_ang))
                offset = r * 0.40
                ox = np.cos(bridge_ang) * offset
                oy = np.sin(bridge_ang) * offset
                l1 = (cx - int(ox), cy - int(oy))
                l2 = (cx + int(ox), cy + int(oy))
                cv2.ellipse(img, l1, (int(lobe_a), int(lobe_b)),
                            ang_deg, 0, 360, nuc_bright, -1)
                cv2.ellipse(img, l2, (int(lobe_a), int(lobe_b)),
                            ang_deg, 0, 360, nuc_bright, -1)
                cv2.line(img, l1, l2, nuc_bright, max(1, s // 2))

            elif wtype == "basophil":
                # Bilobed nucleus, largely obscured by granules in BF
                lobe_r = r * 0.28
                offset = int(r * 0.30)
                cv2.circle(
                    img, (cx - offset, cy), max(2, int(lobe_r)), nuc_bright, -1
                )
                cv2.circle(
                    img, (cx + offset, cy), max(2, int(lobe_r)), nuc_bright, -1
                )

        return np.clip(img, 0, 255).astype(np.uint8)

    # -- Membrane (RBC morphology) channel --

    def _render_mem(self) -> np.ndarray:
        """Render RBC morphology channel at internal resolution.

        Different morphologies render with distinct patterns:
        - Normal: bright ring + dim center (donut = biconcave disc)
        - Sickle: elongated bright outline (crescent)
        - Target: concentric rings (bull's eye)
        - Spherocyte: uniform bright circle (no central pallor)
        """
        s = self.internal_scale
        iw, ih = self._iw, self._ih
        lt = max(1, s // 2)  # scaled line thickness
        img = np.zeros((ih, iw), dtype=np.float32)

        for i in range(self.n_rbc):
            cx = self._s(self._rbc_x[i])
            cy = self._s(self._rbc_y[i])
            r = self._sf(self._rbc_radius[i])
            morph = self._rbc_morph[i]

            if morph == "sickle":
                angle = self._rbc_angle[i]
                axes = (int(r * 2.5), max(1, int(r * 0.45)))
                ang_deg = np.degrees(angle)
                cv2.ellipse(img, (cx, cy), axes, ang_deg, 0, 360, 200, lt)
            elif morph == "target":
                cv2.circle(img, (cx, cy), max(1, int(r)), 180, lt)
                cv2.circle(img, (cx, cy), max(1, int(r * 0.6)), 120, lt)
                cv2.circle(img, (cx, cy), max(1, int(r * 0.3)), 180, -1)
            elif morph == "spherocyte":
                cv2.circle(img, (cx, cy), max(1, int(r)), 160, -1)
            elif morph == "echinocyte":
                # Burr cell — donut + faint rim spikes (membrane channel
                # picks up the cell outline; spicules read as rim brightness)
                cv2.circle(img, (cx, cy), max(1, int(r)), 180, lt)
                cv2.circle(img, (cx, cy), max(1, int(r * 0.5)), 60, -1)
                cv2.circle(img, (cx, cy), max(1, int(r * 1.18)), 90, lt)
            elif morph == "polychromatic":
                # Reticulocyte — uniform brightness (no central pallor),
                # slightly larger; lacks the donut signature.
                cv2.circle(img, (cx, cy), max(1, int(r)), 200, -1)
            else:
                # Normal (and HJ + stippling) cells: donut shape (biconcave
                # disc). For HJ / stippling we additionally mark a single
                # bright dot near centre so the membrane channel still hints
                # at "something inside".
                cv2.circle(img, (cx, cy), max(1, int(r)), 180, lt)
                cv2.circle(img, (cx, cy), max(1, int(r * 0.5)), 60, -1)
                if morph in ("howell_jolly", "basophilic_stippling"):
                    cv2.circle(img, (cx, cy), max(1, int(r * 0.18)),
                               220, -1)

        return np.clip(img, 0, 255).astype(np.uint8)

    # -- SimulationBridge interface --

    def _render_for_mode(self, mode):
        if mode == 0:
            return self._bf_full
        elif mode == 1:
            return self._nuc_full
        elif mode == 2:
            return self._mem_full
        elif mode in self._extra_channels:
            return self._extra_channels[mode].get("image", self._bf_full)
        return self._bf_full

    def _apply_exposure(self, viewport, exposure, intensity):
        """Blood smear is a stained slide — no exposure scaling."""
        return viewport

    def _finalize_output(self, viewport):
        """Return RGB for Wright-Giemsa stain."""
        if viewport.ndim == 2:
            return np.stack([viewport, viewport, viewport], axis=-1)
        return viewport

    def reset(self, seed: int = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self._generate_cells()
            self._render_full()

    # -- Ground truth --

    def get_ground_truth(self) -> dict:
        """Return ground truth for grading."""
        differential = {}
        for wtype in self._wbc_types:
            differential[wtype] = differential.get(wtype, 0) + 1

        wbc_positions = [
            {
                "x": float(self._wbc_x[i]),
                "y": float(self._wbc_y[i]),
                "type": self._wbc_types[i],
            }
            for i in range(self.n_wbc)
        ]

        rbc_morphology = {}
        for morph in self._rbc_morph:
            rbc_morphology[morph] = rbc_morphology.get(morph, 0) + 1

        gt = {
            "n_rbc": self.n_rbc,
            "n_wbc": self.n_wbc,
            "n_platelets": self.n_platelets,
            "wbc_differential": differential,
            "wbc_positions": wbc_positions,
            "wbc_types": list(set(self._wbc_types)),
            "rbc_morphology": rbc_morphology,
        }
        if self._rouleaux_stacks:
            gt["n_rouleaux_stacks"] = len(self._rouleaux_stacks)
            gt["n_rbc_in_rouleaux"] = int(np.sum(self._rbc_in_rouleaux))
            gt["rouleaux_stacks"] = self._rouleaux_stacks
        return gt

    # -- Convenience --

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
