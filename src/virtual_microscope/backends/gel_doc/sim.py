"""GelDocSim: a gel documentation box with a gel, a blot or a stained gel in it.

Three samples share one physical model (``electrophoresis.py``) and differ in how
they are seen:

  ``dna`` / ``agarose``  ethidium/SYBR agarose gel on a UV transilluminator. It
      opens in the middle of a run: the ladder is spreading out and the current
      switches off at the end; after that the bands only diffuse, slowly.
  ``western``            chemiluminescent blot. The proteins are fixed on the
      membrane, so nothing migrates: what changes is the light, which comes up
      after the substrate is added and burns out first in the strongest bands.
  ``coomassie``          SDS gel on a light box, opened during destaining: the
      blue background washes out and the bands stay. A run started from the wells
      shows only the prestained ladder and the dye front, then the stain goes on.

The camera is linear up to its hard limit: a band that is white at the default
exposure shows its profile again when the exposure is lowered, which is what
densitometry needs.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.pipeline.image_utils import hot_pixels

from . import raster, scene
from .electrophoresis import BAND, DYE, N_NODES, Run, make_geometry, smooth_curve
from .presets import (  # noqa: F401  (re-exported)
    DEFAULT_DNA_EXPERIMENT,
    DEFAULT_EXPERIMENT,
    DNA_LADDER_1KB,
    DNA_LADDER_100BP,
    EXPERIMENT_PRESETS,
    MW_LADDER_BROAD,
    MW_LADDER_PRECISION,
    RESTRICTION_DIGEST_EXPERIMENT,
)

# Camera counts (or optical density) per unit of loaded amount and world px
AMP = {"agarose": 1080.0, "western": 1650.0, "coomassie": 7.4}
DYE_SHADOW = 3.0
OPENING_PROGRESS = 0.42  # a DNA gel is first seen in the middle of its run
OPENING_REST = {"agarose": 0.0, "western": 11.0, "coomassie": 38.0}
BLOT_REFERENCE = 230.0  # light level at which a band uses up its substrate
MIN_PROGRESS = 0.02


class GelDocSim:
    """Gel documentation instrument.

    Parameters
    ----------
    n_lanes : int
        Number of lanes, ladder lanes included.
    gel_type : str
        'dna' / 'agarose' (UV), 'western' (chemiluminescence) or 'coomassie'.
    experiment : dict or str, optional
        Experiment definition or the name of a preset in EXPERIMENT_PRESETS.
    ladder : list of float, optional
        Ladder sizes in bp or kDa.
    seed : int
        Same seed, same gel, same dirt, same camera noise.
    viewport_width, viewport_height : int
        Camera image size.
    migration_progress : float, optional
        How far the run has gone at the start (1 = finished). By default a DNA
        gel opens mid-run; blots and protein gels open finished.
    migration_speed : float
        Run progress per second.
    """

    instrument_class: str = "gel_doc"
    supports_transmitted: bool = False
    continuous: bool = True
    wellplate_supported: bool = False
    # World px across the image per objective. The bridge derives the stage
    # travel from it: the view never leaves the tray, so at 10x it cannot move.
    _FOV_MAP: dict = {10: 512, 20: 256, 40: 128, 100: 64}
    sample_capabilities: dict = {
        "instrument_class": "gel_doc",
        "supports_transmitted": False,
        "supports_epi": False,
    }

    def __init__(
        self,
        n_lanes: int = 10,
        gel_type: str = "dna",
        experiment=None,
        ladder: list | None = None,
        seed: int = 42,
        viewport_width: int = 512,
        viewport_height: int = 512,
        migration_progress: float | None = None,
        migration_speed: float = 0.014,
    ):
        self._seed = int(seed)
        self.n_lanes = int(n_lanes)
        self.rgb_mode = True
        self.viewport_width = int(viewport_width)
        self.viewport_height = int(viewport_height)

        raw_type = str(gel_type).lower().strip()
        if raw_type in ("dna", "agarose", "etbr", "sybr"):
            self._modality, self.gel_type = "agarose", raw_type
        elif raw_type == "western":
            self._modality = self.gel_type = "western"
        else:
            self._modality = self.gel_type = "coomassie"

        if isinstance(experiment, str):
            self._experiment = EXPERIMENT_PRESETS.get(experiment, DEFAULT_EXPERIMENT)
        elif experiment is not None:
            self._experiment = experiment
        elif self._modality == "agarose":
            self._experiment = (
                DEFAULT_DNA_EXPERIMENT if n_lanes >= 8 else RESTRICTION_DIGEST_EXPERIMENT
            )
        else:
            self._experiment = DEFAULT_EXPERIMENT
        # a DNA experiment always runs on agarose
        if self._experiment.get("is_dna", False) and self._modality != "agarose":
            self._modality = self.gel_type = "agarose"
        self._is_dna = self._modality == "agarose"
        self._conditions = list(self._experiment["conditions"][: self.n_lanes])
        while len(self._conditions) < self.n_lanes:
            self._conditions.append({"label": "Empty", "bands": {}})
        if ladder:
            self._ladder = [float(x) for x in ladder]
        else:
            self._ladder = list(DNA_LADDER_1KB if self._is_dna else MW_LADDER_BROAD)

        # SimulationBridge interface
        self.mode = 0
        self.width = 512
        self.height = 512
        self.camera_offset = np.array([0.0, 0.0], dtype=np.float64)
        self.focal_plane = 0.0
        self.state_devices = {}
        self.current_objectiv = 10
        self._objectif_dict = {"10x": 10, "20x": 20, "40x": 40, "100x": 100}

        if migration_progress is None:
            migration_progress = OPENING_PROGRESS if self._is_dna else 1.0
        self._opening = float(np.clip(migration_progress, MIN_PROGRESS, 1.0))
        self._speed = float(max(1e-4, migration_speed))
        self._build()

    def _build(self):
        """Cast, load and dirty one gel (everything that depends on the seed)."""
        seed = self._seed
        rng = np.random.default_rng([seed, 5])
        self.geometry = make_geometry(self._modality, self.n_lanes, rng)
        self.run = Run(self._modality, self.geometry, self._conditions, self._ladder,
                       seed, self._experiment.get("name", ""))
        loaded = [c.get("label") != "Empty" and ("bands" in c or bool(c.get("is_ladder")))
                  for c in self._conditions]
        if self._modality == "agarose":
            layers = scene.agarose_scene(self.geometry, loaded, self.run.bubbles, seed)
        elif self._modality == "western":
            layers = scene.western_scene(self.geometry, self._listed_xy(1.0), seed)
        else:
            layers = scene.coomassie_scene(self.geometry, loaded, self.run.bubbles, seed)
        half = lambda a: cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        self._layers = {scene.RES: layers, 1: {k: half(a) for k, a in layers.items()}}
        # Tracking-dye front across the whole protein gel
        x = np.linspace(-1, 1, 97)
        self._front_shape = (smooth_curve(rng, 97, 2 * self.n_lanes, 1.5) + smooth_curve(rng, 97, 5, 3.0)
                             + self.run.warp[0] * 0.5 * self.geometry.run_length * (1 - 2 * x * x))
        self._front_dose = np.clip(1.0 + smooth_curve(rng, 97, 3 * self.n_lanes, 0.38), 0.2, 1.9)
        # The stain leaving an agarose gel: ragged front, slower at the sides
        self._stain_front = smooth_curve(rng, 97, 9, 5.0) + smooth_curve(rng, 97, 30, 1.5) + 9.0 * x * x
        self._grain = None  # made at the first closer look
        self._make_camera(rng)
        self._restore_opening()

    def _restore_opening(self):
        self._migration_progress = self._opening
        self._rest = OPENING_REST[self._modality] if self._opening >= 1.0 else 0.0
        if self._modality == "western":
            self._rest = OPENING_REST["western"]
        self._time = 0.0
        self._cam_rng = np.random.default_rng([self._seed, 10007])
        self._view_key = self._sample_key = None

    def _make_camera(self, rng):
        """Things that belong to the camera and stay put when the sample moves."""
        h, w = self.viewport_height, self.viewport_width
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        s = w / 512.0
        ox, oy = rng.uniform(-0.1, 0.1, 2)
        r2 = ((x - w / 2) / (w / 2) - ox) ** 2 + ((y - h / 2) / (h / 2) - oy) ** 2
        optics = 1.0 - 0.10 * r2
        for _ in range(4):  # dust on the filter: large, soft, barely there
            cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(5, 13) * s
            d = np.hypot(x - cx, y - cy)
            optics *= 1.0 - rng.uniform(0.012, 0.035) / (1.0 + np.exp(np.minimum((d - r) / (0.22 * r), 30)))
        self._optics = np.clip(optics, 0.6, 1.0).astype(np.float32)
        idx, amp = hot_pixels((h, w), seed=20260924 + h * 31 + w, intensity=(8.0, 60.0), fraction=6e-5)
        dark = np.zeros(h * w, dtype=np.float32)
        dark[idx] = amp
        self._dark = dark.reshape(h, w)

    # ── time ────────────────────────────────────────────────────────────

    @property
    def migration_progress(self) -> float:
        """Fraction of the run completed (1 = power off)."""
        return self._migration_progress

    def start_electrophoresis(self, progress: float = 0.08, speed: float = 0.014) -> None:
        """Run the gel again from the wells (blot: add fresh ECL substrate)."""
        self._speed = float(max(1e-4, speed))
        self._time = self._rest = 0.0
        if self._modality != "western":
            self._migration_progress = float(np.clip(progress, MIN_PROGRESS, 1.0))

    def step(self, dt: float = 1.0) -> None:
        """Advance by ``dt`` seconds: first the run, then what follows it."""
        dt = float(dt)
        if dt <= 0.0:
            return
        self._time += dt
        left = (1.0 - self._migration_progress) / self._speed
        if self._modality == "western" or left <= 0.0:
            self._rest += dt
        elif dt < left:
            self._migration_progress += self._speed * dt
        else:
            self._migration_progress = 1.0
            self._rest += dt - left

    def step_autonomous(self, dt: float = 1.0) -> None:
        """Background dynamics, same as step."""
        self.step(dt)

    def reset(self, seed: int | None = None) -> None:
        """Back to the opening state; with a new seed, a different gel."""
        if seed is not None and int(seed) != self._seed:
            self._seed = int(seed)
            self._build()
        else:
            self._restore_opening()

    def reset_sample(self, seed: int | None = None) -> None:
        """Reset device: load again and run from the wells (blot: fresh ECL)."""
        self.reset(seed)
        self.start_electrophoresis(progress=0.03, speed=self._speed)

    # ── imaging ─────────────────────────────────────────────────────────

    def set_focal_plane(self, z: float):
        """Camera lens focus (0 = sharp)."""
        self.focal_plane = float(z)

    def _update_objectif(self):
        obj = self.state_devices.get("Objective")
        if obj:
            label = obj.get("label", obj.get("Label", ""))
            self.current_objectiv = self._objectif_dict.get(label, self.current_objectiv)

    def _view(self):
        """World position of the image corner and image px per world px."""
        w, h = self.viewport_width, self.viewport_height
        scale = w / float(self._FOV_MAP[self.current_objectiv])
        x0 = self.width / 2 + float(self.camera_offset[0]) - 0.5 * w / scale
        y0 = self.height / 2 + float(self.camera_offset[1]) - 0.5 * h / scale
        return x0, y0, scale

    def _static_view(self, view):
        """Slab, wells and dirt as seen in this view; kept until it changes."""
        key = (view, self.viewport_width, self.viewport_height)
        if key != self._view_key:
            x0, y0, scale = view
            res = 1 if scale <= 1.0 else scene.RES
            m = np.array([[res / scale, 0, (x0 + 0.5 / scale + scene.PAD) * res - 0.5],
                          [0, res / scale, (y0 + 0.5 / scale + scene.PAD) * res - 0.5]])
            how = cv2.INTER_LINEAR if scale <= 2.0 else cv2.INTER_CUBIC
            size = (self.viewport_width, self.viewport_height)
            self._static = {
                k: np.maximum(cv2.warpAffine(a, m, size, flags=how | cv2.WARP_INVERSE_MAP,
                                             borderMode=cv2.BORDER_REPLICATE), 0.0)
                for k, a in self._layers[res].items()
            }
            self._add_surface(view)
            self._view_key = key
        return self._static

    def _add_surface(self, view):
        """Fine grain of the gel or membrane, which only a closer look resolves."""
        x0, y0, scale = view
        strength = min(1.0, max(0.0, (scale - 1.0) / 3.0))
        if strength == 0.0:
            return
        if self._grain is None:
            self._grain = scene.surface_grain(self._modality, self._seed)
        grain = scene.sample_tile(self._grain, x0, y0, scale, self.viewport_width, self.viewport_height)
        grain = np.maximum(1.0 + strength * grain, 0.0)
        for k in {"agarose": ("gel",), "western": ("haze",), "coomassie": ("od", "stain")}[self._modality]:
            self._static[k] = self._static[k] * grain

    def _sample_view(self, view):
        """Draw DNA or protein (and tracking dye) at the resolution of the view."""
        mod, p = self._modality, self._migration_progress
        rest = self._rest if mod == "agarose" else 0.0  # proteins are fixed
        stained = self._stained()
        key = (view, p, rest, stained, self.viewport_width, self.viewport_height)
        if key == self._sample_key:
            return self._sig, self._shadow
        run = self.run
        rb = run.ribbons(p, rest)
        x0, y0, scale = view
        shape = (self.viewport_height, self.viewport_width)
        sig, shadow = np.zeros(shape, np.float32), np.zeros(shape, np.float32)

        def draw(buf, sel, gain):
            a = rb["A"][sel] * np.float32(gain)
            raster.splat_ribbons(buf, rb["X"][sel], rb["Y"][sel], a, rb["SL"][sel], rb["ST"][sel],
                                 rb["tail"][sel], rb["tail_len"][sel], x0, y0, scale)

        if mod == "coomassie":
            draw(sig, run.prestained, AMP[mod])
            if stained > 0.0:
                draw(sig, ~run.prestained, AMP[mod] * stained)
            self._draw_dye_front(sig, p, stained, x0, y0, scale)
        else:
            draw(sig, run.kind != DYE, AMP[mod])
            if self._is_dna:
                draw(shadow, run.kind == DYE, DYE_SHADOW)
        self._sig, self._shadow, self._sample_key = sig, shadow, key
        return sig, shadow

    def _stained(self) -> float:
        """How much of the Coomassie has bound (0 while the gel still runs)."""
        if self._modality != "coomassie" or self._migration_progress < 1.0:
            return 0.0
        return 1.0 - math.exp(-((self._rest / 9.0) ** 2))

    def _draw_dye_front(self, sig, p, stained, x0, y0, scale):
        """Bromophenol blue runs ahead of all proteins; most of it washes out."""
        g = self.geometry
        n = len(self._front_shape)
        u = np.linspace(-1, 1, n) * (g.half_w - 0.5)
        v = g.well_v + 0.985 * g.run_length * p + self._front_shape * p
        X, Y = g.to_world(u, v)
        s = np.full((1, n), 1.3 + 1.7 * p + 1.8 * stained, np.float32)
        s *= 0.8 + 0.2 * self._front_dose[None].astype(np.float32)
        a = (1.5 - 1.05 * stained) * self._front_dose
        f32 = lambda q: np.ascontiguousarray(q, dtype=np.float32).reshape(1, n)
        raster.splat_ribbons(sig, f32(X), f32(Y), f32(a), s, 1.5 * s, np.zeros(1, np.float32),
                             np.ones(1, np.float32), x0, y0, scale)

    def snap_frame(self, mask=None, exposure: float = 50.0, intensity: float = 1.0, **kwargs) -> np.ndarray:
        """Take one picture: (height, width, 3) uint8.

        ``exposure`` (50 = nominal) and ``intensity`` scale the light linearly.
        """
        self._update_objectif()
        view = self._view()
        st = self._static_view(view)
        sig, shadow = self._sample_view(view)
        x0, y0, scale = view
        shape = sig.shape
        g, mod = self.geometry, self._modality
        if mod == "coomassie":
            img = np.empty((*shape, 3), np.float32)
            t = self._rest
            wash = 1.15 * (1.0 - math.exp(-t / 9.0)) * math.exp(-t / 20.0) if self._migration_progress >= 1.0 else 0.0
            raster.compose_coomassie(img, st["light"], st["gel"], st["od"], st["stain"],
                                     st["spec"], sig, 0.12 + 0.88 * self._stained(), wash)
        else:
            img = np.empty(shape, np.float32)
            if mod == "agarose":
                c, s = math.cos(g.theta), math.sin(g.theta)
                v0 = -(x0 + 0.5 / scale - g.cx) * s + (y0 + 0.5 / scale - g.cy) * c
                p = self._migration_progress
                u = (x0 + (np.arange(shape[1]) + 0.5) / scale - g.cx) / g.half_w
                wave = np.interp(u, np.linspace(-1, 1, 97), self._stain_front)
                front = (g.half_h * (1.10 - 0.62 * p) + p * wave).astype(np.float32)
                raster.compose_agarose(img, st["gel"], st["trans"], st["extra"], sig, shadow,
                                       v0, -s / scale, c / scale, front, 0.40, 9.0 + 14.0 * p)
            else:
                t = self._rest
                rise = (1.0 - math.exp(-t / 8.0)) * (0.55 + 0.45 * math.exp(-t / 400.0))
                raster.compose_western(img, st["haze"], st["trans"], st["extra"], sig, rise,
                                       1.25 * (1.0 - math.exp(-t / 120.0)), 1.0 / BLOT_REFERENCE)
        img = self._lens(img, scale)
        return self._expose(img, float(exposure), float(intensity))

    def _lens(self, img, scale):
        """Focus blur, and the glow that bright bands throw into the lens."""
        blur = 0.42 * math.sqrt(scale) + 0.45 * scale * abs(self.focal_plane)
        img = cv2.GaussianBlur(img, (0, 0), blur)
        if self._modality != "coomassie":
            h, w = img.shape
            small = cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
            near = cv2.GaussianBlur(small, (0, 0), 1.3 * scale**0.5)
            far = cv2.GaussianBlur(small, (0, 0), 7.0)
            k = (0.10, 0.035) if self._modality == "agarose" else (0.15, 0.05)
            glow = cv2.resize(k[0] * near + k[1] * far, (w, h), interpolation=cv2.INTER_LINEAR)
            img = cv2.addWeighted(img, 1.0 - 0.6 * sum(k), glow, 1.0, 0.0)
        return img if img.ndim == 3 else img[:, :, None]

    def _expose(self, img, exposure, intensity):
        h, w, ch = img.shape
        t = max(0.0, exposure / 50.0)
        noise = self._cam_rng.standard_normal((h, w, ch), dtype=np.float32)
        read, shot = {"agarose": (1.7, 0.27), "western": (1.6, 0.30), "coomassie": (0.9, 0.16)}[self._modality]
        out = np.empty((h, w, 3), np.uint8)
        raster.read_out(out, img, self._optics, noise, t * max(0.0, intensity), self._dark * np.float32(t),
                        3.0, read, shot)
        return out

    # ── ground truth ────────────────────────────────────────────────────

    def _listed_xy(self, p):
        rb = self.run.ribbons(p, 0.0)
        mid = N_NODES // 2
        sel = self.run.listed & ~self.run.is_ladder
        return np.stack([rb["X"][sel, mid], rb["Y"][sel, mid]], 1)

    def get_band_table(self) -> list[dict]:
        """Every band on the gel as it is now, for grading densitometry.

        ``x``, ``y`` are pixel coordinates in the picture taken now, with the
        present stage position and objective (``in_view`` tells whether the band
        is on it); ``amount`` is what was really loaded, i.e. what the
        background-corrected band volume is proportional to; ``nominal`` is the
        number in the experiment.
        """
        run = self.run
        px, py = self._to_image()
        w, h = self.viewport_width, self.viewport_height
        rb = run.ribbons(self._migration_progress, self._rest if self._is_dna else 0.0)
        mid = N_NODES // 2
        table = [
            {
                "lane": int(run.lane[i]),
                "label": self._conditions[run.lane[i]].get("label", f"Lane {run.lane[i] + 1}"),
                "is_ladder": bool(run.is_ladder[i]),
                "size": float(run.size[i]),
                "x": round(float(px(rb["X"][i, mid])), 2),
                "y": round(float(py(rb["Y"][i, mid])), 2),
                "amount": round(float(run.amount[i]), 4),
                "nominal": round(float(run.nominal[i]), 4),
            }
            for i in np.flatnonzero(run.listed & (run.kind == BAND))
        ]
        for band in table:
            band["in_view"] = bool(0 <= band["x"] <= w - 1 and 0 <= band["y"] <= h - 1)
        return table

    def _to_image(self):
        """World position -> pixel coordinate in the present view, for x and y."""
        self._update_objectif()
        x0, y0, scale = self._view()
        return (lambda x: (x - x0) * scale - 0.5), (lambda y: (y - y0) * scale - 0.5)

    def get_ground_truth(self) -> dict:
        """What is on the gel.

        conditions, ladder_sizes (= ladder_mw), n_lanes, gel_type, is_dna,
        size_unit and experiment_name describe the experiment. band_positions maps
        size to the fraction of the run length covered at the end of a run (lanes
        deviate a little: smile, wells). Everything in px (bands, lanes, run length)
        refers to the present view and follows stage and objective. bands lists
        where every band is now, and
        ladder_carryover the lanes with a faint copy of the ladder (as a fraction).
        Not listed: smears, primer-dimers, host proteins and unspecific bands, all
        much weaker than the bands of the experiment.
        """
        sizes = set(float(x) for x in self._ladder)
        for cond in self._conditions:
            sizes.update(float(k) for k in (cond.get("bands") or {}))
        g = self.geometry
        px, py = self._to_image()
        scale = self._view()[2]
        lanes = [g.to_world(u, g.well_v) for u in g.lane_u]
        ladder = sorted(self._ladder, reverse=True)
        return {
            "experiment_name": self._experiment.get("name", "Unknown"),
            "gel_type": self.gel_type,
            "is_dna": self._is_dna,
            "n_lanes": self.n_lanes,
            "ladder_sizes": ladder,
            "ladder_mw": ladder,
            "size_unit": "bp" if self._is_dna else "kDa",
            "conditions": [
                {
                    "label": c.get("label", f"Lane {i + 1}"),
                    "is_ladder": c.get("is_ladder", False),
                    "bands": {float(k): round(float(v), 3) for k, v in (c.get("bands") or {}).items()},
                }
                for i, c in enumerate(self._conditions)
            ],
            "band_positions": {
                s: round(float(self.run.distance(s)), 4) for s in sorted(sizes, reverse=True)
            },
            "run_progress": round(self._migration_progress, 4),
            "run_length_px": round(g.run_length * scale, 1),
            "lane_starts_px": [(round(float(px(x)), 1), round(float(py(y)), 1)) for x, y in lanes],
            "lane_widths_px": [round(float(t) * scale, 1) for t in g.tooth],
            "bands": self.get_band_table(),
            "ladder_carryover": dict(self.run.carryover),
        }
