"""SpectrophotometerSim — UV-Vis spectrophotometer with cuvette rack.

Two render modes (selected via Channel state device):
  - mode 0 ("rack"):     RGB image of a 2x3 cuvette rack. Each cuvette
                         renders with a colour that maps to its NADH
                         concentration (high NADH → pale yellow tint
                         from absorption at 340 nm bleeding into 400 nm,
                         depleted → clear).
  - mode 1 ("spectrum"): grayscale heatmap, rows = cuvettes, cols =
                         wavelength 300-700 nm (10 nm bins).
                         Pixel intensity ∝ absorbance at that
                         (cuvette, wavelength).

Time evolution: each `snap()` advances `dt_per_snap_s` (default 30 s)
of reaction time.  The default `enzyme_kinetics` experiment models
NADH consumption by an enzyme-substrate system following
Michaelis-Menten:

    v0([S]) = Vmax * [S] / (Km + [S])      [absorbance units / s]
    A340(t+dt) = max(0, A340(t) - v0 * dt)

Six cuvettes are configured by default:
    [0] no enzyme control       (A340 stays flat)
    [1] [S] = 0.1 mM            (slow dimming)
    [2] [S] = 0.5 mM
    [3] [S] = 1.0 mM
    [4] [S] = 2.0 mM
    [5] [S] = 5.0 mM            (fast dimming, near Vmax)

The agent reads A340 from the spectrum heatmap (col index for 340 nm
is 4 — wavelength 300 + 4 * 10 = 340), one row per cuvette, fits
v0 vs [S] across timepoints, and extracts Vmax + Km.
"""

import numpy as np
import cv2

# Wavelength axis: 300-700 nm in 10 nm bins (41 bins)
WL_MIN_NM = 300
WL_MAX_NM = 700
WL_STEP_NM = 10
WAVELENGTHS_NM = np.arange(WL_MIN_NM, WL_MAX_NM + 1, WL_STEP_NM)
N_WL = len(WAVELENGTHS_NM)

# NADH spectrum: peak at 340 nm with ~30 nm FWHM (Gaussian band)
# ε340 ≈ 6220 M⁻¹·cm⁻¹.  We work in absorbance units directly so the
# scenario sets concentrations such that A340 starts around 1.5 (mid-
# detector range).
NADH_PEAK_NM = 340.0
NADH_BAND_FWHM_NM = 30.0
NADH_BAND_SIGMA = NADH_BAND_FWHM_NM / 2.355  # FWHM → σ

# Enzyme kinetics defaults (chosen so 5 mM saturates and 0.1 mM is
# clearly sub-Km within 20 timepoints of 30 s each).
DEFAULT_VMAX = 0.10        # absorbance units per 30 s at saturation
DEFAULT_KM = 0.8           # mM
DEFAULT_INITIAL_A340 = 1.5  # NADH starts here in all enzyme cuvettes


# Cuvette layout: 2 rows × 3 columns (6 cuvettes total)
N_ROWS = 2
N_COLS = 3
N_CUVETTES = N_ROWS * N_COLS


DEFAULT_EXPERIMENT = {
    "name": "Michaelis-Menten enzyme kinetics (NADH consumption)",
    "vmax": DEFAULT_VMAX,
    "km": DEFAULT_KM,
    "initial_a340": DEFAULT_INITIAL_A340,
    # cuvettes ordered row-major (top-left → top-mid → top-right →
    # bottom-left → bottom-mid → bottom-right):
    "cuvettes": [
        {"label": "Control (no enzyme)", "S_mM": 0.5, "has_enzyme": False},
        {"label": "[S] = 0.1 mM",        "S_mM": 0.1, "has_enzyme": True},
        {"label": "[S] = 0.5 mM",        "S_mM": 0.5, "has_enzyme": True},
        {"label": "[S] = 1.0 mM",        "S_mM": 1.0, "has_enzyme": True},
        {"label": "[S] = 2.0 mM",        "S_mM": 2.0, "has_enzyme": True},
        {"label": "[S] = 5.0 mM",        "S_mM": 5.0, "has_enzyme": True},
    ],
}


EXPERIMENT_PRESETS = {
    "enzyme_kinetics": DEFAULT_EXPERIMENT,
}


def _nadh_absorbance_spectrum(a340: float) -> np.ndarray:
    """Return absorbance vs wavelength for a cuvette with given A340."""
    # Gaussian band centred at 340 nm, peak height = a340
    return a340 * np.exp(-0.5 * ((WAVELENGTHS_NM - NADH_PEAK_NM) / NADH_BAND_SIGMA) ** 2)


class SpectrophotometerSim:
    """Spectrophotometer simulator with 6-cuvette rack + time-evolving
    enzyme kinetics."""

    # Backend interface — modes match SpectrophotometerChannelDevice
    MODE_RACK = 0
    MODE_SPECTRUM = 1

    def __init__(
        self,
        experiment="enzyme_kinetics",
        seed: int = 42,
        dt_per_snap_s: float = 30.0,
        viewport_width: int = 512,
        viewport_height: int = 512,
    ):
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self.dt_per_snap_s = dt_per_snap_s
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.rgb_mode = True  # dynamic — set per snap from current mode

        # SimulationBridge interface
        self.mode = self.MODE_RACK
        self.camera_offset = [0.0, 0.0]
        self.state_devices = {}
        self.current_objectiv = 10
        self._objectif_dict = {"10x": 10, "20x": 20, "40x": 40}

        # Pull experiment dict
        if isinstance(experiment, str):
            self._experiment = EXPERIMENT_PRESETS.get(
                experiment, DEFAULT_EXPERIMENT
            )
        else:
            self._experiment = experiment or DEFAULT_EXPERIMENT
        self._vmax = float(self._experiment.get("vmax", DEFAULT_VMAX))
        self._km = float(self._experiment.get("km", DEFAULT_KM))
        self._initial_a340 = float(self._experiment.get("initial_a340",
                                                         DEFAULT_INITIAL_A340))
        self._cuvettes_def = self._experiment["cuvettes"][:N_CUVETTES]
        # Pad to 6 if scenario gives fewer:
        while len(self._cuvettes_def) < N_CUVETTES:
            self._cuvettes_def.append({"label": "Empty", "S_mM": 0.0,
                                        "has_enzyme": False})

        # v2: per-cuvette enzyme-prep variability. Real wet-lab kinetics
        # show ~5-10% Vmax scatter and ~10-15% Km scatter across cuvettes
        # in the same run from pipetting + enzyme-stock aliquot CV. Without
        # this jitter, all cuvettes had identical kinetics and an analyst
        # fitting Vmax/Km from the data would learn implausibly tight
        # confidence intervals. Per-cuvette parameters cached here so a
        # single sim run reproduces consistently.
        self._vmax_per_cuvette = self._vmax * (
            1.0 + self._rng.normal(0, 0.07, N_CUVETTES))
        self._km_per_cuvette = self._km * (
            1.0 + self._rng.normal(0, 0.12, N_CUVETTES))
        self._vmax_per_cuvette = np.clip(self._vmax_per_cuvette, 0.5 * self._vmax, 2.0 * self._vmax)
        self._km_per_cuvette = np.clip(self._km_per_cuvette, 0.5 * self._km, 2.0 * self._km)

        # v2: per-wavelength baseline ripples (~0.002 OD σ) from cuvette
        # birefringence + solvent. Persistent across reads — cached here
        # so an analyst doing blank-subtraction can in principle still
        # see the structure. Without this, blank-cuvette spectra were
        # mathematically flat at OD=0 (synthetic tell).
        self._baseline_ripple = self._rng.normal(0, 0.002, N_WL).astype(np.float32)

        # Per-cuvette state: A340 evolves; substrate concentration is fixed
        self._a340 = np.array([
            self._initial_a340 if c.get("has_enzyme", True) else 0.0
            for c in self._cuvettes_def
        ], dtype=np.float64)
        # The "no-enzyme control" stays at a constant A340 (no consumption)
        # but we still want an absorbance to read out — same starting value.
        for i, c in enumerate(self._cuvettes_def):
            if not c.get("has_enzyme", True):
                self._a340[i] = self._initial_a340

        self._S_mM = np.array([c["S_mM"] for c in self._cuvettes_def],
                              dtype=np.float64)
        self._has_enzyme = np.array([c.get("has_enzyme", True)
                                      for c in self._cuvettes_def], dtype=bool)

        # Per-cuvette per-timepoint history (for GT)
        self._time = 0.0
        self._history = []   # list of (t, A340_array_copy)
        self._history.append((0.0, self._a340.copy()))

        # Engine flags so RealtimeEngine doesn't override our snap-pacing.
        self.auto_step = True
        self.fixed_dt = self.dt_per_snap_s

    # ── Time evolution ────────────────────────────────────────────────

    def step(self, dt: float = None) -> None:
        """Advance one reaction time step (default dt_per_snap_s)."""
        if dt is None:
            dt = self.dt_per_snap_s
        # Michaelis-Menten consumption per cuvette. v2: uses per-cuvette
        # Vmax / Km arrays so an analyst sees realistic run-to-run scatter
        # in fitted parameters.
        for i in range(N_CUVETTES):
            if not self._has_enzyme[i]:
                continue
            if self._a340[i] <= 0:
                continue
            S = self._S_mM[i]
            vmax_i = self._vmax_per_cuvette[i]
            km_i = self._km_per_cuvette[i]
            v0 = vmax_i * S / (km_i + S)  # abs / 30 s units
            # Scale to per-second if dt is not 30 s
            v0_per_s = v0 / 30.0
            self._a340[i] = max(0.0, self._a340[i] - v0_per_s * dt)
        self._time += dt
        self._history.append((self._time, self._a340.copy()))

    def step_autonomous(self, dt: float = None) -> None:
        """No-op for the spectrophotometer backend.

        The backend is event-driven — each agent snap advances exactly
        `dt_per_snap_s` of sim time via `step()` inside `snap_frame()`.
        We must NOT also tick the reaction in the RealtimeEngine
        background thread, otherwise high-substrate cuvettes deplete
        before the agent connects (caught on ch598 r1, agent message
        2026-04-26).
        """
        # Intentionally do nothing.
        return

    # ── State device hookup (called by ChannelDevice / SimServer) ─────

    def _update_mode(self) -> None:
        """Sync self.mode from the Channel state device label."""
        if "Channel" not in self.state_devices:
            return
        ch = self.state_devices["Channel"]
        ch_label = ch.get("label", ch.get("Label", ""))
        if ch_label == "spectrum":
            self.mode = self.MODE_SPECTRUM
        else:
            self.mode = self.MODE_RACK
        self.rgb_mode = (self.mode == self.MODE_RACK)

    def set_mode(self, mode: int) -> None:
        self.mode = int(mode)
        self.rgb_mode = (self.mode == self.MODE_RACK)

    def set_focal_plane(self, z) -> None:
        pass

    def _update_objectif(self) -> None:
        # No optical zoom for a spec — stub for SimulationBridge
        dev = self.state_devices.get("Objective")
        if dev is None:
            return
        try:
            lbl = dev.label()
        except Exception:
            return
        if lbl in self._objectif_dict:
            self.current_objectiv = self._objectif_dict[lbl]

    # ── Rendering ─────────────────────────────────────────────────────

    def snap_frame(self, mask=None, exposure=50, intensity=100, **kwargs):
        """Advance one time step and return a rendered frame.

        Mode 0 → RGB cuvette rack.
        Mode 1 → grayscale spectrum heatmap.
        """
        self._update_mode()
        # Each snap advances reaction time
        self.step(self.dt_per_snap_s)
        if self.mode == self.MODE_SPECTRUM:
            return self._render_spectrum()
        else:
            return self._render_rack()

    def _render_rack(self) -> np.ndarray:
        """RGB cuvette rack — each cuvette is a vertical rectangle whose
        colour shifts with NADH absorbance.

        Empty (low NADH): pale clear (high R, G, B).
        Full (high NADH): yellow tint (low B, since NADH absorbs in
                          UV/violet around 340 nm so blue is depressed
                          while red/green pass through).
        """
        H, W = self.viewport_height, self.viewport_width
        img = np.full((H, W, 3), 235, dtype=np.uint8)  # bench-top off-white

        # 2 rows × 3 columns rack — geometry in viewport pixels
        rack_top = int(H * 0.15)
        rack_bot = int(H * 0.85)
        rack_left = int(W * 0.10)
        rack_right = int(W * 0.90)
        cell_w = (rack_right - rack_left) // N_COLS
        cell_h = (rack_bot - rack_top) // N_ROWS
        cuvette_w = int(cell_w * 0.55)
        cuvette_h = int(cell_h * 0.85)

        # Draw cuvettes
        for idx in range(N_CUVETTES):
            row = idx // N_COLS
            col = idx % N_COLS
            cx = rack_left + col * cell_w + cell_w // 2
            cy = rack_top + row * cell_h + cell_h // 2
            x0 = cx - cuvette_w // 2
            x1 = cx + cuvette_w // 2
            y0 = cy - cuvette_h // 2
            y1 = cy + cuvette_h // 2

            # Cuvette wall (black)
            cv2.rectangle(img, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2),
                          (40, 40, 40), 2)

            # Solution colour: pale yellow when full of NADH, clear when empty
            a340 = float(self._a340[idx])
            # Map a340 (0 to ~2) to colour:
            #   - clear (low NADH):  R=240, G=240, B=240
            #   - yellow (high NADH): R=240, G=235, B=160
            t = np.clip(a340 / 2.0, 0.0, 1.0)
            R = 240
            G = 240 - int(5 * t)
            B = 240 - int(80 * t)
            cv2.rectangle(img, (x0, y0), (x1, y1), (B, G, R), -1)

            # Liquid surface meniscus shadow
            cv2.line(img, (x0, y0 + 3), (x1, y0 + 3), (180, 180, 180), 1)

            # Cuvette label below
            label = self._cuvettes_def[idx]["label"]
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(label, font, 0.40, 1)
            tx = cx - tw // 2
            ty = y1 + 18
            cv2.putText(img, label, (tx, ty), font, 0.40,
                        (60, 60, 60), 1, cv2.LINE_AA)

        # Title
        cv2.putText(img, f"t = {self._time:.0f} s",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (40, 40, 40), 1, cv2.LINE_AA)

        # Light reader noise
        noise = self._rng.normal(0, 1.2, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img

    def _render_spectrum(self) -> np.ndarray:
        """Grayscale heatmap of absorbance.

        Layout: rows = N_CUVETTES, cols = N_WL (41 wavelengths from
        300-700 nm).  Pixel intensity ∝ absorbance (0 → black,
        2.0 → ~white).  Resized up to viewport size for display.
        """
        H, W = self.viewport_height, self.viewport_width
        # Build heatmap (cuvette × wavelength) of true absorbance.
        heatmap = np.zeros((N_CUVETTES, N_WL), dtype=np.float32)
        for i in range(N_CUVETTES):
            heatmap[i, :] = _nadh_absorbance_spectrum(float(self._a340[i]))

        # v2: stray light cap. Real UV-Vis instruments leak ~0.05-0.1%
        # stray light → effective transmittance T_eff = T + s where
        # T = 10^(-OD) and s ≈ 0.001. This caps the dynamic range at
        # OD ≈ -log10(s) ≈ 3.0. Without this, OD scales linearly to
        # any height and a synthetic tell vs real instruments was visible
        # for high-A340 cuvettes.
        STRAY = 0.001
        T = np.power(10.0, -heatmap)
        T_eff = T + STRAY
        heatmap_eff = -np.log10(np.maximum(T_eff, 1e-6))

        # v2: persistent per-wavelength baseline ripple (~0.002 OD σ)
        # broadcasts across cuvettes — cuvette/solvent birefringence,
        # detector pattern noise. A blank cuvette no longer reads OD=0
        # exactly across all λ.
        heatmap_eff = heatmap_eff + self._baseline_ripple[None, :]

        # v2: heteroscedastic shot noise. At each (cuvette, λ) the
        # transmitted-light intensity I = I0 * 10^(-OD); shot noise on
        # detected photons σ_I = sqrt(N), and converting to OD:
        # σ_OD = 1/(ln(10) * sqrt(N)) = (1/ln(10)) * 10^(OD/2) / sqrt(I0).
        # In effect σ_OD grows with OD (low-light → noisy). With
        # I0 ~ 1e6 photons (typical Xe lamp), σ_OD at OD=0 ≈ 4e-4,
        # at OD=2 ≈ 4e-3, at OD=3 ≈ 1.3e-2 — the canonical heteroscedastic
        # signature of UV-Vis spectra.
        N_PHOTONS_REF = 1e6
        sigma_od = (1.0 / np.log(10)) * np.power(10.0, heatmap_eff / 2.0) / np.sqrt(N_PHOTONS_REF)
        heatmap_eff = heatmap_eff + self._rng.normal(0, 1, heatmap_eff.shape) * sigma_od

        # Map absorbance 0..2.0 → 0..255 grayscale
        gray = np.clip(heatmap_eff / 2.0 * 255.0, 0, 255).astype(np.uint8)

        # Resize to viewport size
        # Use INTER_NEAREST so the agent gets a clean per-(cuvette, wavelength)
        # pixel mapping rather than bilinear smearing.
        img = cv2.resize(gray, (W, H), interpolation=cv2.INTER_NEAREST)

        # Add labels — wavelength axis bottom, cuvette axis left
        font = cv2.FONT_HERSHEY_SIMPLEX
        # Highlight 340 nm column with a thin line for the agent
        col_340 = int(np.argmin(np.abs(WAVELENGTHS_NM - 340)))
        col_340_px = int((col_340 + 0.5) / N_WL * W)
        cv2.line(img, (col_340_px, 0), (col_340_px, H - 20), 80, 1)
        cv2.putText(img, "340 nm", (col_340_px - 18, H - 6),
                    font, 0.35, 200, 1, cv2.LINE_AA)

        # Cuvette index labels (left margin)
        row_h = H // N_CUVETTES
        for i in range(N_CUVETTES):
            cy = row_h * i + row_h // 2
            cv2.putText(img, f"#{i}", (4, cy + 4),
                        font, 0.35, 200, 1, cv2.LINE_AA)

        # v2: small electronic-readout noise on top of the heteroscedastic
        # shot noise applied in OD space above. ~0.4 grey level matches
        # typical PMT readout noise after digitization. The previous
        # σ=0.8 was too coarse and homoscedastic, drowning the
        # signal-dependent noise pattern an analyst expects.
        noise = self._rng.normal(0, 0.4, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img

    # ── Ground truth ──────────────────────────────────────────────────

    def get_ground_truth(self) -> dict:
        """Return ground truth for the current experiment."""
        cuv_info = []
        for i, c in enumerate(self._cuvettes_def):
            cuv_info.append({
                "index": i,
                "label": c["label"],
                "S_mM": float(self._S_mM[i]),
                "has_enzyme": bool(self._has_enzyme[i]),
                "current_a340": float(self._a340[i]),
            })
        # Per-cuvette initial rate v0 in absorbance / 30 s
        v0_per_30s = []
        for i in range(N_CUVETTES):
            if not self._has_enzyme[i]:
                v0_per_30s.append(0.0)
                continue
            S = float(self._S_mM[i])
            v0_per_30s.append(self._vmax * S / (self._km + S))
        return {
            "experiment_name": self._experiment.get("name", "unknown"),
            "vmax_per_30s": float(self._vmax),
            "km_mM": float(self._km),
            "initial_a340": float(self._initial_a340),
            "current_time_s": float(self._time),
            "n_cuvettes": N_CUVETTES,
            "wavelengths_nm": list(map(int, WAVELENGTHS_NM)),
            "wavelength_340_col_index": int(
                np.argmin(np.abs(WAVELENGTHS_NM - 340))
            ),
            "cuvettes": cuv_info,
            "v0_per_30s_per_cuvette": v0_per_30s,
            "history_t_s": [float(t) for t, _ in self._history],
            "history_a340": [
                [float(x) for x in arr] for _, arr in self._history
            ],
        }
