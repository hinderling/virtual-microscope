"""Multi-well plate simulation engine for virtual-microscope.

Provides:
  - :class:`PlateSpec`: physical geometry of standard SBS microplates (6/12/24/48/
    96/384/1536-well), live-cell chambered slides (Ibidi 2/4/8/18-well, 35 mm dish),
    plus direct adapters for ``useq.WellPlate`` / ``useq.WellPlatePlan`` and
    ``pylabrobot.resources.Plate`` (duck-typed, no hard dependency on PyLabRobot).
  - :class:`WellPlateBridge`: a :class:`SimulationBridge` subclass that turns any
    compatible microscopy backend into a full multi-well plate with:
      * **Continuous multi-FOV worlds per well** so motile organisms and cells
        (e.g. *C. elegans*, migrating optogenetic / ERK-KTR cells, Volvox, sperm)
        crawl seamlessly across multiple FOVs for closed-loop stage tracking.
      * **Global clock + lazy on-demand catch-up**: ``RealtimeEngine`` advances a
        single O(1) clock ``sim_time``. Unobserved wells burn **0% CPU**; only the
        currently imaged well catches up across ``sim_time - well.t_local`` when
        snapped (with bounded catch-up so long gaps never stall).
      * **LRU well cache** (default 16 warm wells) so scouting a 96- or 384-well
        plate keeps RAM strictly bounded while multi-position timelapses on
        selected hits stay warm in memory.
      * **Physical well walls & inter-well plastic** rendered via signed distance
        fields (circular or rounded-square) in both transmitted light and
        fluorescence, plus seamless periodic extension across large wells for
        confluent tissue monolayers.
  - :func:`load_wellplate`: high-level entry point returning ``(core, plate_bridge)``
    ready for ``pymmcore-plus`` manual control or ``useq.WellPlatePlan`` MDA runs.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import logging
import math
import string
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from pymmcore_plus.experimental.unicore import UniMMCore

from virtual_microscope._init_standard import _install_pixel_size
from virtual_microscope.backends import list_backends
from virtual_microscope.engine.simulation_bridge import (
    SimulationBridge,
    set_global_bridge,
)

logger = logging.getLogger(__name__)


# ── Backend compatibility & spatial policies ─────────────────────────────────

# Non-wellplate / macro / slide-only / microfluidic-chip backends where a
# multi-well plate layout is not physically appropriate.
UNSUPPORTED_WELLPLATE_BACKENDS: frozenset[str] = frozenset({
    "plate_reader",    # already a macro 96-well plate reader instrument
    "gel_doc",         # macro electrophoresis gel imager
    "colony_counter",  # macro agar petri-dish imager
    "blood_smear",     # fixed peripheral smear on glass slide
    "histology",       # fixed FFPE H&E tissue slide
    "microfluidics",   # PDMS microfluidic channel chip
    "plant_cell",      # epidermal peel / leaf mount on glass slide
})

# Confluent tissue monolayers whose interior can tile seamlessly across large
# wells (e.g. 6.4 mm 96-well) up to the physical well wall.
# Note: reaction_diffusion uses true toroidal periodic PDE tiling; the other 8
# use C0-continuous mirror-reflection tiling across tile boundaries.
_TILING_MONOLAYER_BACKENDS: frozenset[str] = frozenset({
    "voronoi",
    "fucci",
    "calcium",
    "cardio",
    "viability",
    "lipid_droplet",
    "stress_granule",
    "fish",
    "reaction_diffusion",
})

# Viewport-direct backends whose native world can span large multi-FOV wells
# without allocating giant internal pixel buffers.
_VIEWPORT_DIRECT_BACKENDS: frozenset[str] = frozenset({
    "celegans",
    "erk_ktr",
})

# Viewport-direct / lightweight backends scaled to larger multi-FOV worlds per well
# (still bounded by arena masking if smaller than the full physical well).
_SCALABLE_VIEWPORT_BACKENDS: dict[str, tuple[int, str, int, int]] = {
    # backend: (max_world_size_um, count_param, default_count, max_count)
    "sperm": (4096, "n_sperm", 30, 360),
    "pollen_tube": (2048, "n_tubes", 10, 80),
    "cleavage_furrow": (2048, "n_cells", 12, 120),
}

# Dynamic channel presets registered on UniMMCore for Voronoi-extension reporters
_CORE_REPORTER_CHANNELS: dict[str, list[tuple[str, str, str]]] = {
    "fucci": [
        ("mVenus-Geminin", "CYAN", "mVenus(515/527)"),
        ("mCherry-Cdt1", "ORANGE", "mCherry(587/610)"),
    ],
    "fish": [
        ("fish-channel", "GREEN", "mRFP1-Q66T(549/570)"),
    ],
    "lipid_droplet": [
        ("bodipy-channel", "BLUE", "TagGFP2(483/506)"),
    ],
    "stress_granule": [
        ("granule-channel", "BLUE", "TagGFP2(483/506)"),
    ],
    "viability": [
        ("calcein-channel", "BLUE", "TagGFP2(483/506)"),
        ("pi-channel", "GREEN", "mCherry(587/610)"),
    ],
}

# Multi-FOV continuous backends that benefit from an expanded world_size per well
# (with reduced internal_scale=2 so memory stays small & renders stay fast).
_EXPANDABLE_WORLD_BACKENDS: frozenset[str] = frozenset({
    "optogenetic",
    "bacteria",
    "dictyostelium",
    "fibroblast",
    "neuron",
    "yeast",
    "wound_healing",
})

# Default maximum catch-up step dt (in sim time units) per backend family
_DEFAULT_STEP_DT: dict[str, float] = {
    "erk_ktr": 0.05,
    "optogenetic": 0.05,
    "celegans": 0.1,
    "sperm": 0.05,
    "volvox": 0.1,
    "zebrafish": 0.05,
    "bacteria": 0.5,
    "fucci": 0.5,
    "wound_healing": 0.5,
    "calcium": 0.2,
    "cardio": 0.05,
    "dictyostelium": 0.5,
}


def list_wellplate_backends() -> list[str]:
    """Return sorted list of microscopy backends compatible with wellplates."""
    return [b for b in list_backends() if b not in UNSUPPORTED_WELLPLATE_BACKENDS]


# ── Row / well name helpers ──────────────────────────────────────────────────

def _row_to_letters(row: int) -> str:
    """0 -> 'A', 25 -> 'Z', 26 -> 'AA', 31 -> 'AF'."""
    if row < 0:
        raise ValueError(f"Row index must be >= 0, got {row}")
    letters = []
    n = row
    while True:
        letters.append(string.ascii_uppercase[n % 26])
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(letters))


def _letters_to_row(letters: str) -> int:
    """'A' -> 0, 'Z' -> 25, 'AA' -> 26."""
    s = letters.strip().upper()
    if not s or not s.isalpha():
        raise ValueError(f"Invalid well row letters: {letters!r}")
    val = 0
    for ch in s:
        val = val * 26 + (ord(ch) - ord("A") + 1)
    return val - 1


def _parse_well_id(well_id: str | tuple[int, int]) -> tuple[int, int]:
    """Parse 'B3' or (1, 2) into zero-based (row, col)."""
    if isinstance(well_id, tuple) and len(well_id) == 2:
        return int(well_id[0]), int(well_id[1])
    if not isinstance(well_id, str):
        raise TypeError(f"well_id must be str like 'A1' or (row, col), got {type(well_id)}")
    s = well_id.strip().upper()
    i = 0
    while i < len(s) and s[i].isalpha():
        i += 1
    if i == 0 or i == len(s) or not s[i:].isdigit():
        raise ValueError(f"Invalid well name {well_id!r} (expected e.g. 'A1', 'H12')")
    row = _letters_to_row(s[:i])
    col = int(s[i:]) - 1
    if col < 0:
        raise ValueError(f"Well column must be >= 1, got {well_id!r}")
    return row, col


# ── Built-in SBS & microscopy labware presets (um) ───────────────────────────

_BUILTIN_PLATES: dict[str, dict[str, Any]] = {
    # Standard ANSI/SLAS SBS microplates (aligned with useq.WellPlate)
    "6-well": dict(
        rows=2, columns=3,
        well_spacing_um=(39120.0, 39120.0),
        well_size_um=(34800.0, 34800.0),
        circular=True, plate_size_um=(127760.0, 85480.0),
    ),
    "12-well": dict(
        rows=3, columns=4,
        well_spacing_um=(26010.0, 26010.0),
        well_size_um=(22110.0, 22110.0),
        circular=True, plate_size_um=(127760.0, 85480.0),
    ),
    "24-well": dict(
        rows=4, columns=6,
        well_spacing_um=(19300.0, 19300.0),
        well_size_um=(15620.0, 15620.0),
        circular=True, plate_size_um=(127760.0, 85480.0),
    ),
    "48-well": dict(
        rows=6, columns=8,
        well_spacing_um=(13080.0, 13080.0),
        well_size_um=(11050.0, 11050.0),
        circular=True, plate_size_um=(127760.0, 85480.0),
    ),
    "96-well": dict(
        rows=8, columns=12,
        well_spacing_um=(9000.0, 9000.0),
        well_size_um=(6400.0, 6400.0),
        circular=True, plate_size_um=(127760.0, 85480.0),
    ),
    "384-well": dict(
        rows=16, columns=24,
        well_spacing_um=(4500.0, 4500.0),
        well_size_um=(3300.0, 3300.0),
        circular=False, corner_radius_um=450.0,
        plate_size_um=(127760.0, 85480.0),
    ),
    "1536-well": dict(
        rows=32, columns=48,
        well_spacing_um=(2250.0, 2250.0),
        well_size_um=(1630.0, 1630.0),
        circular=False, corner_radius_um=200.0,
        plate_size_um=(127760.0, 85480.0),
    ),
    # Live-cell optical chambered coverslips / dishes (Ibidi & glass-bottom dishes)
    "ibidi-2well": dict(
        rows=1, columns=2,
        well_spacing_um=(24000.0, 24000.0),
        well_size_um=(21000.0, 21000.0),
        circular=False, corner_radius_um=1200.0,
        plate_size_um=(75500.0, 25500.0),
    ),
    "ibidi-4well": dict(
        rows=1, columns=4,
        well_spacing_um=(12600.0, 18700.0),
        well_size_um=(10700.0, 18700.0),
        circular=False, corner_radius_um=1000.0,
        plate_size_um=(75500.0, 25500.0),
    ),
    "ibidi-8well": dict(
        rows=2, columns=4,
        well_spacing_um=(12600.0, 11200.0),
        well_size_um=(10700.0, 9400.0),
        circular=False, corner_radius_um=800.0,
        plate_size_um=(75500.0, 25500.0),
    ),
    "ibidi-18well": dict(
        rows=3, columns=6,
        well_spacing_um=(9000.0, 9000.0),
        well_size_um=(5700.0, 6100.0),
        circular=False, corner_radius_um=600.0,
        plate_size_um=(75500.0, 25500.0),
    ),
    "35mm-dish": dict(
        rows=1, columns=1,
        well_spacing_um=(20000.0, 20000.0),
        well_size_um=(20000.0, 20000.0),
        circular=True, plate_size_um=(35000.0, 35000.0),
    ),
}


# ── PlateSpec ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PlateSpec:
    """Physical geometry of a multi-well plate or chambered slide (all units in um).

    Default coordinate convention matches ``useq.WellPlatePlan``:
      * Well ``A1`` is centered at ``a1_center_um`` (default ``(0.0, 0.0)``).
      * Columns advance in ``+X`` (A1 -> A2 is ``+well_spacing_um[0]``).
      * Rows advance in ``y_axis_sign * Y`` (default ``-1``, matching Cartesian
        microscope stages & ``useq.WellPlatePlan`` where A1 -> B1 is ``-pitch_y``).
    """

    name: str
    rows: int
    columns: int
    well_spacing_um: tuple[float, float]
    well_size_um: tuple[float, float]
    circular: bool = True
    corner_radius_um: float = 0.0
    a1_center_um: tuple[float, float] = (0.0, 0.0)
    y_axis_sign: int = -1
    plate_size_um: tuple[float, float] | None = None

    @property
    def n_wells(self) -> int:
        return self.rows * self.columns

    def well_name(self, row: int, col: int) -> str:
        if not (0 <= row < self.rows and 0 <= col < self.columns):
            raise IndexError(
                f"Well ({row}, {col}) out of bounds for {self.rows}x{self.columns} plate"
            )
        return f"{_row_to_letters(row)}{col + 1}"

    def well_index(self, well_id: str | tuple[int, int]) -> tuple[int, int]:
        r, c = _parse_well_id(well_id)
        if not (0 <= r < self.rows and 0 <= c < self.columns):
            raise KeyError(
                f"Well {well_id!r} out of bounds for {self.name} ({self.rows}x{self.columns})"
            )
        return r, c

    def well_names(self) -> list[str]:
        return [
            self.well_name(r, c)
            for r in range(self.rows)
            for c in range(self.columns)
        ]

    def well_center(self, well_id: str | tuple[int, int]) -> tuple[float, float]:
        """Return stage coordinates ``(x_um, y_um)`` of a well's center."""
        r, c = self.well_index(well_id)
        ax, ay = self.a1_center_um
        dx, dy = self.well_spacing_um
        return (ax + c * dx, ay + self.y_axis_sign * r * dy)

    @property
    def well_positions(self) -> dict[str, tuple[float, float]]:
        """Mapping ``{'A1': (x_um, y_um), ...}`` for all wells on the plate."""
        return {name: self.well_center(name) for name in self.well_names()}

    def well_sdf(self, local_dx: np.ndarray | float, local_dy: np.ndarray | float):
        """Signed distance (um, negative inside well, positive in plastic wall)."""
        hx = self.well_size_um[0] / 2.0
        hy = self.well_size_um[1] / 2.0
        if self.circular:
            if abs(hx - hy) < 1e-6:
                return np.hypot(local_dx, local_dy) - hx
            # Elliptical approximation for non-square circular wells
            nx = local_dx / max(hx, 1e-6)
            ny = local_dy / max(hy, 1e-6)
            return (np.hypot(nx, ny) - 1.0) * math.sqrt(hx * hy)
        cr = min(float(self.corner_radius_um), hx * 0.99, hy * 0.99)
        qx = np.abs(local_dx) - (hx - cr)
        qy = np.abs(local_dy) - (hy - cr)
        ox = np.maximum(qx, 0.0)
        oy = np.maximum(qy, 0.0)
        return np.hypot(ox, oy) + np.minimum(np.maximum(qx, qy), 0.0) - cr

    def nearest_well(
        self, x_um: float, y_um: float
    ) -> tuple[str, float, float, float]:
        """Return ``(well_name, local_dx_um, local_dy_um, sdf_um)`` for the nearest well."""
        ax, ay = self.a1_center_um
        px, py = self.well_spacing_um
        col = int(round((x_um - ax) / max(px, 1e-6)))
        row = int(round(self.y_axis_sign * (y_um - ay) / max(py, 1e-6)))
        col = max(0, min(self.columns - 1, col))
        row = max(0, min(self.rows - 1, row))
        wname = self.well_name(row, col)
        wx, wy = self.well_center((row, col))
        ldx = x_um - wx
        ldy = y_um - wy
        sdf = float(self.well_sdf(ldx, ldy))
        return wname, ldx, ldy, sdf

    def to_useq_plate(self):
        """Convert to a ``useq.WellPlate`` (in mm) for ``useq.WellPlatePlan``."""
        import useq

        return useq.WellPlate(
            rows=self.rows,
            columns=self.columns,
            well_spacing=(
                self.well_spacing_um[0] / 1000.0,
                self.well_spacing_um[1] / 1000.0,
            ),
            well_size=(
                self.well_size_um[0] / 1000.0,
                self.well_size_um[1] / 1000.0,
            ),
            circular_wells=self.circular,
            name=self.name,
        )

    # ── Constructors / Adapters ──────────────────────────────────────────

    @classmethod
    def from_str(
        cls,
        name: str,
        *,
        a1_center_um: tuple[float, float] = (0.0, 0.0),
        y_axis_sign: int = -1,
    ) -> "PlateSpec":
        """Create from a built-in preset name or registered ``useq.WellPlate``."""
        key = name.strip().lower()
        if key in _BUILTIN_PLATES:
            spec = _BUILTIN_PLATES[key]
            return cls(
                name=key,
                a1_center_um=tuple(map(float, a1_center_um)),
                y_axis_sign=int(y_axis_sign),
                **spec,
            )
        # Fallback to useq's plate registry (supports user-registered plates too)
        try:
            import useq

            up = useq.WellPlate.from_str(name)
            return cls.from_useq(up, a1_center_um=a1_center_um, y_axis_sign=y_axis_sign)
        except Exception as exc:
            avail = ", ".join(sorted(_BUILTIN_PLATES))
            raise ValueError(
                f"Unknown plate {name!r}. Built-in plates: {avail}"
            ) from exc

    @classmethod
    def from_useq(
        cls,
        obj: Any,
        *,
        a1_center_um: tuple[float, float] | None = None,
        y_axis_sign: int = -1,
    ) -> "PlateSpec":
        """Create from a ``useq.WellPlate`` or ``useq.WellPlatePlan``."""
        plate = getattr(obj, "plate", obj)
        if a1_center_um is None:
            raw_a1 = getattr(obj, "a1_center_xy", None)
            a1_center_um = (
                (float(raw_a1[0]), float(raw_a1[1])) if raw_a1 is not None else (0.0, 0.0)
            )
        # useq stores spacing & well_size in mm -> convert to um
        sp = plate.well_spacing
        sz = plate.well_size
        ws_x = float(sp[0] if isinstance(sp, (tuple, list)) else sp) * 1000.0
        ws_y = float(sp[1] if isinstance(sp, (tuple, list)) else sp) * 1000.0
        wz_x = float(sz[0] if isinstance(sz, (tuple, list)) else sz) * 1000.0
        wz_y = float(sz[1] if isinstance(sz, (tuple, list)) else sz) * 1000.0
        circ = bool(getattr(plate, "circular_wells", True))
        return cls(
            name=str(getattr(plate, "name", f"{plate.rows * plate.columns}-well")),
            rows=int(plate.rows),
            columns=int(plate.columns),
            well_spacing_um=(ws_x, ws_y),
            well_size_um=(wz_x, wz_y),
            circular=circ,
            corner_radius_um=0.0 if circ else min(wz_x, wz_y) * 0.12,
            a1_center_um=a1_center_um,
            y_axis_sign=int(y_axis_sign),
        )

    @classmethod
    def from_pylabrobot(
        cls,
        plr_plate: Any,
        *,
        a1_center_um: tuple[float, float] = (0.0, 0.0),
        y_axis_sign: int = -1,
    ) -> "PlateSpec":
        """Duck-typed adapter for any ``pylabrobot.resources.Plate`` instance.

        Reads well dimensions (mm -> um), grid counts, pitch, and circular vs
        rectangular cross-section directly from a PyLabRobot ``Plate`` without
        requiring PyLabRobot as a hard dependency.
        """
        rows = int(getattr(plr_plate, "num_items_y", 0) or 0)
        cols = int(getattr(plr_plate, "num_items_x", 0) or 0)
        if hasattr(plr_plate, "get_all_items"):
            wells = list(plr_plate.get_all_items())
        elif hasattr(plr_plate, "children"):
            wells = list(plr_plate.children)
        else:
            raise TypeError(
                "Object does not look like a PyLabRobot Plate (missing get_all_items/children)"
            )
        if not wells:
            raise ValueError("PyLabRobot Plate contains no wells")

        # Extract well size (mm -> um) from A1 / first well
        w0 = wells[0]
        wz_x = float(getattr(w0, "get_size_x", lambda: getattr(w0, "_size_x", getattr(w0, "size_x", 6.4)))()) * 1000.0
        wz_y = float(getattr(w0, "get_size_y", lambda: getattr(w0, "_size_y", getattr(w0, "size_y", wz_x / 1000.0)))()) * 1000.0

        # Infer cross-section shape (CIRCLE vs RECTANGLE)
        cs = getattr(w0, "cross_section_type", None)
        cs_str = str(cs).upper() if cs is not None else "CIRCLE"
        circular = "RECT" not in cs_str and "SQUARE" not in cs_str

        # Compute center-to-center pitch from well locations (mm -> um)
        xs = sorted({round(float(w.location.x), 4) for w in wells if getattr(w, "location", None) is not None})
        ys = sorted({round(float(w.location.y), 4) for w in wells if getattr(w, "location", None) is not None})
        if cols <= 0:
            cols = max(1, len(xs))
        if rows <= 0:
            rows = max(1, len(ys))
        pitch_x = float(np.median(np.diff(xs))) * 1000.0 if len(xs) > 1 else wz_x * 1.25
        pitch_y = float(np.median(np.diff(ys))) * 1000.0 if len(ys) > 1 else wz_y * 1.25

        ps_x = getattr(plr_plate, "get_size_x", lambda: getattr(plr_plate, "_size_x", None))()
        ps_y = getattr(plr_plate, "get_size_y", lambda: getattr(plr_plate, "_size_y", None))()
        plate_size = (
            (float(ps_x) * 1000.0, float(ps_y) * 1000.0)
            if ps_x is not None and ps_y is not None
            else None
        )

        return cls(
            name=str(getattr(plr_plate, "name", f"plr-{rows * cols}-well")),
            rows=rows,
            columns=cols,
            well_spacing_um=(pitch_x, pitch_y),
            well_size_um=(wz_x, wz_y),
            circular=circular,
            corner_radius_um=0.0 if circular else min(wz_x, wz_y) * 0.12,
            a1_center_um=tuple(map(float, a1_center_um)),
            y_axis_sign=int(y_axis_sign),
            plate_size_um=plate_size,
        )

    @classmethod
    def coerce(
        cls,
        plate: "str | PlateSpec | Any",
        *,
        a1_center_um: tuple[float, float] | None = None,
        y_axis_sign: int = -1,
    ) -> "PlateSpec":
        """Normalize a string, PlateSpec, useq WellPlate/Plan, or PyLabRobot Plate."""
        if isinstance(plate, cls):
            if a1_center_um is not None:
                return cls(
                    name=plate.name,
                    rows=plate.rows,
                    columns=plate.columns,
                    well_spacing_um=plate.well_spacing_um,
                    well_size_um=plate.well_size_um,
                    circular=plate.circular,
                    corner_radius_um=plate.corner_radius_um,
                    a1_center_um=tuple(map(float, a1_center_um)),
                    y_axis_sign=plate.y_axis_sign,
                    plate_size_um=plate.plate_size_um,
                )
            return plate
        if isinstance(plate, str):
            return cls.from_str(
                plate,
                a1_center_um=a1_center_um if a1_center_um is not None else (0.0, 0.0),
                y_axis_sign=y_axis_sign,
            )
        # useq.WellPlate or useq.WellPlatePlan
        mod_name = type(plate).__module__ or ""
        if mod_name.startswith("useq") or hasattr(plate, "well_spacing") or hasattr(plate, "a1_center_xy"):
            return cls.from_useq(plate, a1_center_um=a1_center_um, y_axis_sign=y_axis_sign)
        # PyLabRobot Plate (duck-typed)
        if hasattr(plate, "get_all_items") or (hasattr(plate, "children") and hasattr(plate, "num_items_x")):
            return cls.from_pylabrobot(
                plate,
                a1_center_um=a1_center_um if a1_center_um is not None else (0.0, 0.0),
                y_axis_sign=y_axis_sign,
            )
        raise TypeError(
            f"Unsupported plate specification {type(plate)!r}. "
            "Pass a preset name ('96-well'), PlateSpec, useq.WellPlate/WellPlatePlan, "
            "or PyLabRobot Plate."
        )


# ── Physical well-wall SDF helper for motile backends ────────────────────────

@dataclass(frozen=True)
class WellBoundary:
    """Physical well-wall SDF boundary in a backend sim's world-pixel coordinates.

    Matches :meth:`PlateSpec.well_sdf` exactly (circular, elliptical, or
    rounded-square) so motile entities bounce/turn off the exact rendered
    plastic well walls instead of an invisible inner box or escaping into
    inter-well plastic.
    """

    center_x: float
    center_y: float
    half_x: float
    half_y: float
    circular: bool = True
    corner_radius: float = 0.0

    @classmethod
    def from_plate_spec(cls, plate: PlateSpec, sim: Any) -> "WellBoundary":
        w_px_um = max(float(getattr(sim, "world_pixel_size_um", 1.0)), 1e-9)
        return cls(
            center_x=float(getattr(sim, "width", 512.0)) / 2.0,
            center_y=float(getattr(sim, "height", 512.0)) / 2.0,
            half_x=float(plate.well_size_um[0]) / (2.0 * w_px_um),
            half_y=float(plate.well_size_um[1]) / (2.0 * w_px_um),
            circular=bool(plate.circular),
            corner_radius=float(plate.corner_radius_um) / w_px_um,
        )

    def sdf_and_normal(self, x: np.ndarray | float, y: np.ndarray | float):
        """Return ``(sdf, nx, ny)`` in world pixels (negative inside, outward unit normal)."""
        is_scalar = np.ndim(x) == 0 and np.ndim(y) == 0
        dx = np.asarray(x, dtype=np.float64) - self.center_x
        dy = np.asarray(y, dtype=np.float64) - self.center_y
        hx, hy = max(self.half_x, 1e-6), max(self.half_y, 1e-6)

        if self.circular:
            if abs(hx - hy) < 1e-6:
                r = np.hypot(dx, dy)
                sdf = r - hx
                safe_r = np.where(r > 1e-9, r, 1.0)
                nx = np.where(r > 1e-9, dx / safe_r, 1.0)
                ny = np.where(r > 1e-9, dy / safe_r, 0.0)
            else:
                rx = dx / hx
                ry = dy / hy
                rn = np.hypot(rx, ry)
                sdf = (rn - 1.0) * math.sqrt(hx * hy)
                gx = dx / (hx * hx)
                gy = dy / (hy * hy)
                gn = np.hypot(gx, gy)
                safe_gn = np.where(gn > 1e-12, gn, 1.0)
                nx = np.where(gn > 1e-12, gx / safe_gn, 1.0)
                ny = np.where(gn > 1e-12, gy / safe_gn, 0.0)
        else:
            cr = min(float(self.corner_radius), hx * 0.99, hy * 0.99)
            qx = np.abs(dx) - (hx - cr)
            qy = np.abs(dy) - (hy - cr)
            ox = np.maximum(qx, 0.0)
            oy = np.maximum(qy, 0.0)
            outer = np.hypot(ox, oy)
            sdf = outer + np.minimum(np.maximum(qx, qy), 0.0) - cr
            sx = np.where(dx >= 0.0, 1.0, -1.0)
            sy = np.where(dy >= 0.0, 1.0, -1.0)
            safe_out = np.where(outer > 1e-9, outer, 1.0)
            in_corner = outer > 1e-9
            x_dom = qx > qy
            nx = np.where(in_corner, sx * ox / safe_out, np.where(x_dom, sx, 0.0))
            ny = np.where(in_corner, sy * oy / safe_out, np.where(x_dom, 0.0, sy))

        if is_scalar:
            return float(sdf), float(nx), float(ny)
        return sdf, nx, ny

    def confine_points(
        self, x: np.ndarray | float, y: np.ndarray | float, margin: float = 0.0
    ):
        """Push any points with ``sdf > -margin`` back inside along ``-normal``."""
        is_scalar = np.ndim(x) == 0 and np.ndim(y) == 0
        x_arr = np.asarray(x, dtype=np.float64).copy()
        y_arr = np.asarray(y, dtype=np.float64).copy()
        sdf, nx, ny = self.sdf_and_normal(x_arr, y_arr)
        push = sdf + float(margin)
        hit = push > 0.0
        if is_scalar:
            if bool(hit):
                x_out = float(x_arr - (push + 1e-3) * nx)
                y_out = float(y_arr - (push + 1e-3) * ny)
                return x_out, y_out, True, float(nx), float(ny)
            return float(x_arr), float(y_arr), False, float(nx), float(ny)
        if np.any(hit):
            p = push[hit] + 1e-3
            x_arr[hit] -= p * nx[hit]
            y_arr[hit] -= p * ny[hit]
        return x_arr, y_arr, hit, nx, ny

    def reflect_headings(
        self,
        x: np.ndarray,
        y: np.ndarray,
        heading: np.ndarray,
        margin: float = 0.0,
    ):
        """Confine points inside ``sdf <= -margin`` and reflect outward headings."""
        x_new, y_new, hit, nx, ny = self.confine_points(x, y, margin=margin)
        h_new = np.asarray(heading, dtype=np.float64).copy()
        if np.any(hit):
            vx = np.cos(h_new[hit])
            vy = np.sin(h_new[hit])
            vn = vx * nx[hit] + vy * ny[hit]
            outward = vn > 0.0
            if np.any(outward):
                vx_o = vx[outward] - 2.0 * vn[outward] * nx[hit][outward]
                vy_o = vy[outward] - 2.0 * vn[outward] * ny[hit][outward]
                idx_hit = np.flatnonzero(hit)[outward]
                h_new[idx_hit] = np.arctan2(vy_o, vx_o)
        return x_new, y_new, h_new, hit

    def reflect_velocities(
        self,
        x: np.ndarray,
        y: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        margin: float = 0.0,
    ):
        """Confine points inside ``sdf <= -margin`` and reflect outward velocities."""
        x_new, y_new, hit, nx, ny = self.confine_points(x, y, margin=margin)
        vx_new = np.asarray(vx, dtype=np.float64).copy()
        vy_new = np.asarray(vy, dtype=np.float64).copy()
        if np.any(hit):
            vn = vx_new[hit] * nx[hit] + vy_new[hit] * ny[hit]
            outward = vn > 0.0
            if np.any(outward):
                idx = np.flatnonzero(hit)[outward]
                vx_new[idx] -= 2.0 * vn[outward] * nx[idx]
                vy_new[idx] -= 2.0 * vn[outward] * ny[idx]
        return x_new, y_new, vx_new, vy_new, hit

    def sample_inside(
        self,
        rng: np.random.Generator,
        n: int,
        *,
        margin: float = 0.0,
        width: float | None = None,
        height: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rejection-sample ``n`` points strictly inside the well & world bounds."""
        if n <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        lo_x = max(margin, self.center_x - self.half_x + margin)
        hi_x = min(
            (width - margin) if width is not None else float("inf"),
            self.center_x + self.half_x - margin,
        )
        lo_y = max(margin, self.center_y - self.half_y + margin)
        hi_y = min(
            (height - margin) if height is not None else float("inf"),
            self.center_y + self.half_y - margin,
        )
        if lo_x >= hi_x or lo_y >= hi_y:
            return (
                np.full(n, self.center_x, dtype=np.float64),
                np.full(n, self.center_y, dtype=np.float64),
            )
        out_x = np.empty(n, dtype=np.float64)
        out_y = np.empty(n, dtype=np.float64)
        filled = 0
        for _ in range(32):
            need = n - filled
            if need <= 0:
                break
            batch = max(need * 2, 16)
            cx = rng.uniform(lo_x, hi_x, batch)
            cy = rng.uniform(lo_y, hi_y, batch)
            sdf, _, _ = self.sdf_and_normal(cx, cy)
            ok = sdf <= -margin
            if np.any(ok):
                take = min(need, int(np.count_nonzero(ok)))
                out_x[filled:filled + take] = cx[ok][:take]
                out_y[filled:filled + take] = cy[ok][:take]
                filled += take
        if filled < n:
            out_x[filled:] = self.center_x
            out_y[filled:] = self.center_y
        return out_x, out_y


# ── Well cache entry ─────────────────────────────────────────────────────────

class _WellEntry:
    __slots__ = ("well_id", "sim", "t_local")

    def __init__(self, well_id: str, sim: Any, t_local: float):
        self.well_id = well_id
        self.sim = sim
        self.t_local = float(t_local)


# ── WellPlateBridge ──────────────────────────────────────────────────────────

class WellPlateBridge(SimulationBridge):
    """Lazy multi-well SimulationBridge with global clock, catch-up, LRU cache,
    and physical well-wall rendering.

    Key design properties:
      * **O(1) clock stepping**: ``step(dt)`` advances ``self._sim_time`` only.
        Unobserved wells consume zero CPU.
      * **On-demand catch-up**: When ``snap()`` images a well, only that well
        advances across ``self._sim_time - well.t_local`` (bounded by
        ``max_catchup_steps`` so revisiting a well after a long gap never stalls).
      * **Continuous multi-FOV worlds**: Each well instantiates a multi-FOV
        simulation world so organisms/cells crawl continuously across FOVs for
        closed-loop stage tracking.
      * **LRU memory bound**: Keeps at most ``max_cached_wells`` warm in RAM;
        scouting 96 or 384 wells never leaks memory, while a multi-position
        timelapse on a handful of hits runs 100% cache-hot.
    """

    # Optical styling for out-of-focus plastic well walls
    WALL_PLASTIC_BF = 82.0
    WALL_EDGE_BF = 202.0
    WALL_EDGE_UM = 14.0
    WALL_BLUR_UM = 8.0
    FLUO_DARK_FLOOR = 4.0

    def __init__(
        self,
        backend: str,
        plate: str | PlateSpec | Any = "96-well",
        *,
        well_conditions: dict[str, dict[str, Any]] | Callable[[str, int, int], dict[str, Any]] | None = None,
        sim_kwargs: dict[str, Any] | None = None,
        well_world_size: int | None = None,
        max_cached_wells: int = 16,
        max_catchup_steps: int = 60,
        catchup_dt: float | None = None,
        render_well_walls: bool = True,
        seed: int = 0,
    ) -> None:
        if backend in UNSUPPORTED_WELLPLATE_BACKENDS:
            raise ValueError(
                f"Backend {backend!r} is not supported on a wellplate "
                f"(excluded macro/slide/chip backends: {sorted(UNSUPPORTED_WELLPLATE_BACKENDS)})."
            )
        if backend not in list_backends():
            raise ValueError(f"Unknown backend {backend!r}")

        self.backend_name = backend
        self.plate = PlateSpec.coerce(plate)
        self._well_conditions = well_conditions
        self._base_sim_kwargs = dict(sim_kwargs or {})
        self._well_world_size = well_world_size
        self.max_cached_wells = max(1, int(max_cached_wells))
        self.max_catchup_steps = max(1, int(max_catchup_steps))
        self._catchup_dt = catchup_dt
        self.render_well_walls = bool(render_well_walls)
        self._plate_seed = int(seed)

        # Load backend module + create_sim callable
        self._backend_mod = importlib.import_module(f"virtual_microscope.backends.{backend}")
        self._create_sim_fn = getattr(self._backend_mod, "create_sim")
        self._create_sim_sig = inspect.signature(self._create_sim_fn)
        self._backend_info = getattr(self._backend_mod, "BACKEND_INFO", {})
        self.continuous = bool(self._backend_info.get("continuous", False))
        self._tile_monolayer = backend in _TILING_MONOLAYER_BACKENDS

        # Global virtual clock (seconds) and LRU well cache
        self._sim_time: float = 0.0
        self._cache: OrderedDict[str, _WellEntry] = OrderedDict()
        self._device_state: dict[str, dict[str, Any]] = {}
        self._focal_plane: float = 0.0
        self._stage_x, self._stage_y = self.plate.well_center("A1")
        self._active_well_id: str | None = "A1"
        self._bg_rng = np.random.default_rng(self._plate_seed + 77777)

        # Instantiate A1 immediately so camera shape / dtype / pixel size work before first snap
        a1_entry = self._get_or_create_well("A1")
        super().__init__(a1_entry.sim)

    # ── Public inspection helpers ────────────────────────────────────────

    @property
    def sim_time(self) -> float:
        """Global plate simulation clock (seconds)."""
        return self._sim_time

    @property
    def active_well(self) -> str | None:
        """Well name under the current stage center, or None if over inter-well plastic."""
        wname, _, _, sdf = self.plate.nearest_well(self._stage_x, self._stage_y)
        return wname if sdf <= 0.0 else None

    @property
    def cached_wells(self) -> list[str]:
        """Well names currently warm in the LRU cache (oldest -> most recent)."""
        return list(self._cache.keys())

    @property
    def well_names(self) -> list[str]:
        return self.plate.well_names()

    @property
    def well_positions(self) -> dict[str, tuple[float, float]]:
        return self.plate.well_positions

    def well_center(self, well_id: str | tuple[int, int]) -> tuple[float, float]:
        return self.plate.well_center(well_id)

    def get_well_sim(self, well_id: str | tuple[int, int], *, catch_up: bool = True):
        """Return (lazily instantiating if needed) the sim instance for ``well_id``."""
        r, c = self.plate.well_index(well_id)
        wname = self.plate.well_name(r, c)
        entry = self._get_or_create_well(wname)
        if catch_up:
            self._catch_up(entry)
        return entry.sim

    # ── Deterministic per-well instantiation & LRU management ────────────

    def _well_seed(self, well_id: str) -> int:
        h = hashlib.blake2b(
            f"{self._plate_seed}:{self.backend_name}:{well_id}".encode("utf-8"),
            digest_size=4,
        ).digest()
        return int.from_bytes(h, "little") & 0x7FFFFFFF

    def _resolve_well_condition(self, well_id: str) -> dict[str, Any]:
        if self._well_conditions is None:
            return {}
        if callable(self._well_conditions):
            r, c = self.plate.well_index(well_id)
            return dict(self._well_conditions(well_id, r, c) or {})
        return dict(self._well_conditions.get(well_id, {}))

    def _build_well_sim(self, well_id: str) -> Any:
        cond = self._resolve_well_condition(well_id)
        state_overrides = cond.pop("state_devices", None)
        drug_override = cond.pop("drug", None)

        params = dict(self._base_sim_kwargs)
        params.update(cond)

        sig_params = self._create_sim_sig.parameters
        accepts_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        )

        # Deterministic per-well seed unless caller explicitly pinned one in well_conditions
        if "seed" not in params and ("seed" in sig_params or accepts_varkw):
            params["seed"] = self._well_seed(well_id)

        well_min_um = min(self.plate.well_size_um)

        # Configure continuous multi-FOV well sizing tailored to each backend family
        if self.backend_name == "erk_ktr":
            # Single-well OptoErkSim spanning the true physical PlateSpec well size
            # (cells capped for O(1) fast Numba stepping while covering the full well)
            params["n_wells"] = 1
            if "well_size" not in params:
                params["well_size"] = float(
                    self._well_world_size
                    if self._well_world_size is not None
                    else well_min_um
                )
            if "corner_radius" not in params:
                params["corner_radius"] = (
                    params["well_size"] * 0.4999
                    if self.plate.circular
                    else min(self.plate.corner_radius_um, params["well_size"] * 0.49)
                )
            if "max_cells_per_well" not in params and (
                "max_cells_per_well" in sig_params or accepts_varkw
            ):
                params["max_cells_per_well"] = 480
        elif self.backend_name == "celegans":
            # Viewport-direct: span up to 4096 um, strictly clamped <= well_min_um
            # so worms never crawl through small (e.g. 1536-well) plastic walls!
            if "world_size" not in params:
                max_ws = max(512, min(4096, int(math.floor(well_min_um))))
                params["world_size"] = int(
                    self._well_world_size
                    if self._well_world_size is not None
                    else max_ws
                )
        elif self.backend_name in _SCALABLE_VIEWPORT_BACKENDS:
            max_ws, count_param, default_cnt, max_cnt = _SCALABLE_VIEWPORT_BACKENDS[
                self.backend_name
            ]
            target_ws = int(
                self._well_world_size
                if self._well_world_size is not None
                else max(512, min(max_ws, int(math.floor(well_min_um))))
            )
            if "world_size" not in params and ("world_size" in sig_params or accepts_varkw):
                params["world_size"] = target_ws
            if count_param not in params and target_ws > 512:
                scaled_cnt = int(round(default_cnt * (target_ws / 512.0) ** 1.5))
                params[count_param] = max(default_cnt, min(max_cnt, scaled_cnt))
        elif self.backend_name in _EXPANDABLE_WORLD_BACKENDS:
            # Give continuous crawling/colony backends a multi-FOV world (default 1024 um = 4x 10x FOVs)
            target_ws = int(
                self._well_world_size
                if self._well_world_size is not None
                else min(max(512, int(math.floor(well_min_um))), 1024)
            )
            if "world_size" in sig_params and "world_size" not in params:
                default_ws = sig_params["world_size"].default
                params["world_size"] = target_ws
                if isinstance(default_ws, (int, float)) and default_ws > 0 and target_ws > default_ws:
                    area_ratio = (target_ws / float(default_ws)) ** 2
                    for count_key in ("n_cells", "n_neurons"):
                        if count_key in sig_params and count_key not in params:
                            default_n = sig_params[count_key].default
                            if isinstance(default_n, int):
                                params[count_key] = max(
                                    default_n,
                                    int(round(default_n * min(area_ratio, 3.0))),
                                )
                if "internal_scale" in sig_params and "internal_scale" not in params and target_ws >= 1024:
                    params["internal_scale"] = 2
            elif "width" in sig_params and "height" in sig_params and "width" not in params:
                default_w = sig_params["width"].default
                params["width"] = target_ws
                params["height"] = target_ws
                if isinstance(default_w, (int, float)) and default_w > 0 and target_ws > default_w:
                    area_ratio = (target_ws / float(default_w)) ** 2
                    for count_key in ("n_cells", "n_neurons"):
                        if count_key in sig_params and count_key not in params:
                            default_n = sig_params[count_key].default
                            if isinstance(default_n, int):
                                params[count_key] = max(
                                    default_n,
                                    int(round(default_n * min(area_ratio, 3.0))),
                                )
                if "internal_scale" in sig_params and "internal_scale" not in params and target_ws >= 1024:
                    params["internal_scale"] = 2

        # Filter kwargs to those accepted by create_sim
        raw_params = dict(params)
        if not accepts_varkw:
            params = {k: v for k, v in params.items() if k in sig_params}

        sim = self._create_sim_fn(**params)
        # Preserve original auto_step intent (cleavage_furrow, pollen_tube, yeast)
        # before disabling auto_step to prevent double-stepping inside snap_frame().
        if hasattr(sim, "auto_step"):
            sim._was_auto_step = bool(sim.auto_step)
            sim.auto_step = False

        # Scale yeast carrying capacity proportionally when n_cells was scaled for expanded wells
        if self.backend_name == "yeast" and hasattr(sim, "max_cells"):
            sim.max_cells = max(int(sim.max_cells), int(round(sim.n_cells * 3.5)))

        # Suppress erk_ktr's internal well wall renderer so PlateSpec owns the single physical wall
        if self.backend_name == "erk_ktr" and self.render_well_walls and hasattr(sim, "renderer"):
            sim.renderer.draw_walls = False

        # Enable C0-continuous mirror-periodic tiling on non-toroidal monolayer backends
        if self._tile_monolayer and self.backend_name != "reaction_diffusion":
            sim._mirror_tile = True

        # Attach physical PlateSpec well boundary for motile wall-collision confinement
        if self.backend_name != "erk_ktr":
            boundary = WellBoundary.from_plate_spec(self.plate, sim)
            if hasattr(sim, "set_well_boundary"):
                sim.set_well_boundary(boundary)
            else:
                sim._well_boundary = boundary

        # Activate reporter/staining hooks & initial assay geometry (FUCCI, FISH, wound_healing, etc.)
        self._enable_backend_reporters(sim, raw_params)

        # Sync current microscope device state & focus
        if self._device_state:
            sim.state_devices.update(self._device_state)
        if state_overrides:
            sim.state_devices.update(state_overrides)
        if hasattr(sim, "set_focal_plane"):
            sim.set_focal_plane(self._focal_plane)
        if drug_override is not None and hasattr(sim, "apply_drug"):
            sim.apply_drug(drug_override)

        return sim

    def _register_core_reporter_channels(self, core_obj: Any) -> None:
        """Register dynamic reporter Channel configs on ``core_obj`` once."""
        if core_obj is None or getattr(self, "_core_channels_registered", False):
            return
        presets = _CORE_REPORTER_CHANNELS.get(self.backend_name)
        if presets:
            for ch_name, led_label, fw_label in presets:
                core_obj.defineConfig("Channel", ch_name, "LED", "Label", led_label)
                core_obj.defineConfig("Channel", ch_name, "Filter Wheel", "Label", fw_label)
        self._core_channels_registered = True

    def _enable_backend_reporters(self, sim: Any, raw_params: dict[str, Any]) -> None:
        """Invoke post-create reporter hooks (FUCCI, FISH, lipid droplets, wound_healing, etc.)."""
        core_ref = getattr(self, "_core_ref", None)
        core_obj = core_ref() if core_ref is not None else None
        if core_obj is not None and not getattr(self, "_core_channels_registered", False):
            self._register_core_reporter_channels(core_obj)

        # Idempotency guard: never attach reporter hooks or cut wounds twice on the same sim
        if getattr(sim, "_reporters_initialized", False):
            return

        # Merge create_sim signature defaults with caller raw_params so reporters
        # inherit backend-calibrated defaults (e.g. fucci 30/15/10/8 durations).
        merged_params: dict[str, Any] = {
            k: p.default
            for k, p in self._create_sim_sig.parameters.items()
            if p.default is not inspect.Parameter.empty
        }
        merged_params.update(raw_params)

        if self.backend_name == "wound_healing" and hasattr(sim, "create_wound"):
            # Pre-equilibrate slightly and cut a centered scratch wound visible at 10x center
            for _ in range(3):
                sim.step(dt=1.0)
            base_ww = float(merged_params.get("wound_width", 120.0))
            wound_w = min(base_ww, float(sim.width) * 0.35)
            sim.create_wound(
                shape="rectangle",
                center=(sim.width // 2, sim.height // 2),
                size=(wound_w, sim.height),
                jagged=0.5,
            )
            sim._bf_full = None
            sim._nuc_full = None
            sim._mem_full = None
            sim._reporters_initialized = True
            return

        hook_map = {
            "fucci": "enable_fucci_reporter",
            "fish": "enable_fish_probes",
            "lipid_droplet": "enable_lipid_droplets",
            "stress_granule": "enable_stress_granules",
            "viability": "enable_viability_staining",
        }
        fn_name = hook_map.get(self.backend_name)
        if fn_name is None or not hasattr(sim, fn_name):
            return
        fn = getattr(sim, fn_name)
        sig = inspect.signature(fn).parameters
        kw = {k: v for k, v in merged_params.items() if k in sig}
        # Core channels are registered separately via _register_core_reporter_channels
        if "core" in sig:
            kw["core"] = None
        if self.backend_name == "viability":
            kw.setdefault("calcein_intensity", 130.0)
            kw.setdefault("pi_intensity", 160.0)
            kw.setdefault("calcein_dead_fraction", 0.05)
            kw.setdefault("rng_seed", int(merged_params.get("seed", 0)) + 1000)
        fn(**kw)
        sim._reporters_initialized = True

    def _get_or_create_well(self, well_id: str) -> _WellEntry:
        entry = self._cache.get(well_id)
        if entry is not None:
            self._cache.move_to_end(well_id)
            return entry

        sim = self._build_well_sim(well_id)
        entry = _WellEntry(well_id=well_id, sim=sim, t_local=0.0)
        self._cache[well_id] = entry

        # Enforce LRU RAM bound (never evict the newly touched well)
        while len(self._cache) > self.max_cached_wells:
            evict_id, _ = self._cache.popitem(last=False)
            if evict_id == well_id:
                self._cache[well_id] = entry
                break
        return entry

    def _catch_up(self, entry: _WellEntry) -> None:
        """Advance ``entry.sim`` from ``entry.t_local`` to ``self._sim_time``."""
        lag = self._sim_time - entry.t_local
        if lag <= 1e-9:
            return
        sim = entry.sim
        can_step = (
            self.continuous
            or getattr(sim, "continuous", False)
            or getattr(sim, "_was_auto_step", False)
        )
        if not hasattr(sim, "step") or not can_step:
            entry.t_local = self._sim_time
            return

        sim._in_catchup = True
        try:
            if hasattr(sim, "fast_forward"):
                sim.fast_forward(lag)
                entry.t_local = self._sim_time
                return

            base_dt = self._catchup_dt
            if base_dt is None:
                fixed = float(getattr(sim, "fixed_dt", 0.0) or 0.0)
                base_dt = (
                    fixed
                    if fixed > 0.0
                    else _DEFAULT_STEP_DT.get(self.backend_name, 0.25)
                )
            base_dt = max(1e-3, float(base_dt))

            n_steps = int(math.ceil(lag / base_dt))
            if n_steps <= self.max_catchup_steps:
                dt = lag / max(1, n_steps)
                for _ in range(n_steps):
                    sim.step(dt)
            else:
                # Bounded coarse catch-up so revisiting a cold well after a long gap
                # advances smoothly without freezing the microscope UI
                coarse_dt = min(lag / self.max_catchup_steps, base_dt * 10.0)
                for _ in range(self.max_catchup_steps):
                    sim.step(coarse_dt)
            entry.t_local = self._sim_time
        finally:
            sim._in_catchup = False

    # ── Global clock stepping (RealtimeEngine / manual) ──────────────────

    def step(self, dt: float = 0.1) -> None:
        """Advance the global plate simulation clock in O(1).

        Unobserved wells do not step until imaged, keeping CPU usage constant
        whether the plate has 6 or 384 wells.
        """
        if dt > 0.0:
            self._sim_time += float(dt)

    def step_autonomous(self, dt: float = 0.1) -> None:
        self.step(dt)

    # ── Device routing (stage / focus / state / SLM) ─────────────────────

    def set_stage(self, x: float, y: float) -> None:
        self._stage_x = float(x)
        self._stage_y = float(y)
        wname, _, _, sdf = self.plate.nearest_well(self._stage_x, self._stage_y)
        self._active_well_id = wname if sdf <= 0.0 else None

    def set_focus(self, z: float) -> None:
        self._focal_plane = float(z)
        for entry in self._cache.values():
            if hasattr(entry.sim, "set_focal_plane"):
                entry.sim.set_focal_plane(self._focal_plane)

    def update_state(self, dict_state: dict) -> None:
        self._device_state.update(dict_state)
        for entry in self._cache.values():
            entry.sim.state_devices.update(dict_state)
            if any(
                k in dict_state
                for k in (
                    "Modality",
                    "DeformableMirror",
                    "RotationStage",
                    "STEDDepletion",
                    "LightSheetY",
                    "LightSheetTiltX",
                    "LightSheetTiltY",
                )
            ):
                inv = getattr(entry.sim, "_invalidate_render_cache", None)
                if callable(inv):
                    inv()

    def set_slm_mask(self, mask: np.ndarray) -> None:
        self._current_slm_mask = mask
        wname = self._active_well_id
        if wname is None:
            return
        entry = self._get_or_create_well(wname)
        self._sim = entry.sim
        self._apply_local_camera_offset(entry.sim, wname)
        super().set_slm_mask(mask)

    # ── Viewport coordinate mapping & physical well-wall compositing ─────

    def _current_fov_um(self, sim: Any) -> float:
        """Current camera field-of-view width in um based on objective."""
        if hasattr(sim, "fov_um"):
            return float(sim.fov_um)
        obj_label = self._device_state.get("Objective", {}).get("label", "10x")
        try:
            mag = float(str(obj_label).rstrip("xX"))
        except Exception:
            mag = float(getattr(sim, "current_objectiv", 10))
        # Standard virtual-microscope turret: 10x=512, 20x=256, 40x=128, 100x=64
        fov_map = {10: 512.0, 20: 256.0, 40: 128.0, 100: 64.0}
        world_px_um = float(getattr(sim, "world_pixel_size_um", 1.0))
        if int(round(mag)) in fov_map:
            return fov_map[int(round(mag))] * world_px_um
        return (512.0 * 10.0 / max(mag, 1.0)) * world_px_um

    def _apply_local_camera_offset(self, sim: Any, well_id: str) -> tuple[float, float]:
        """Position ``sim`` at the current stage offset relative to ``well_id`` center."""
        wx, wy = self.plate.well_center(well_id)
        ldx = self._stage_x - wx
        ldy = self._stage_y - wy

        # Tiling monolayers pass full (ldx, ldy) directly: reaction_diffusion uses
        # native toroidal PDE wrap, while the 8 other monolayers use C0 mirror-reflection
        # tiling in _crop_fov / viewport renderers (smooth panning at 10x, zero seam at 20x+).
        if self.backend_name == "erk_ktr":
            sim.stage[:] = (ldx, ldy)
        else:
            w_px_um = max(float(getattr(sim, "world_pixel_size_um", 1.0)), 1e-9)
            ldx_px = ldx / w_px_um
            ldy_px = ldy / w_px_um
            half_vw = float(getattr(sim, "viewport_width", 512)) / 2.0
            half_vh = float(getattr(sim, "viewport_height", 512)) / 2.0
            sim.camera_offset = np.array(
                [
                    sim.width / 2.0 + ldx_px - half_vw,
                    sim.height / 2.0 + ldy_px - half_vh,
                ],
                dtype=np.float64,
            )
        return ldx, ldy

    def _is_transmitted_mode(self, sim: Any) -> bool:
        """True if the currently rendered frame is transmitted light (BF/phase/DIC)."""
        if self.backend_name in {"dictyostelium", "spt", "reaction_diffusion"}:
            return False
        if getattr(sim, "mode", 0) != 0:
            return False
        led = self._device_state.get("LED", {}).get("label")
        if led == "BLUE" and self.backend_name == "erk_ktr":
            return False  # CyanStim
        return True

    def _render_plastic_frame(
        self, shape: tuple[int, ...], transmitted: bool, exposure: float, intensity: float
    ) -> np.ndarray:
        """Render pure inter-well plastic (transmitted) or dark floor (fluorescence)."""
        h, w = shape[:2]
        is_rgb = len(shape) == 3
        if transmitted:
            base = self.WALL_PLASTIC_BF * min(max(intensity * (exposure / 50.0), 0.0), 2.0)
            noise = self._bg_rng.normal(0.0, 2.2, (h, w)).astype(np.float32)
            img = np.clip(base + noise, 0.0, 255.0).astype(np.uint8)
        else:
            noise = self._bg_rng.normal(self.FLUO_DARK_FLOOR, 1.8, (h, w)).astype(np.float32)
            img = np.clip(noise, 0.0, 255.0).astype(np.uint8)
        if is_rgb:
            return np.stack([img, img, img], axis=-1)
        return img

    def _composite_well_walls(
        self,
        frame: np.ndarray,
        ldx: float,
        ldy: float,
        fov_um: float,
        transmitted: bool,
        exposure: float,
        intensity: float,
    ) -> np.ndarray:
        """Composite curved/rounded-square well wall & exterior plastic onto ``frame``."""
        h, w = frame.shape[:2]
        px_um = fov_um / float(w)
        # Pixel coordinates relative to well center (um)
        xs = (np.arange(w, dtype=np.float32) - (w - 1) / 2.0) * px_um + float(ldx)
        ys = (np.arange(h, dtype=np.float32) - (h - 1) / 2.0) * px_um + float(ldy)
        sdf = self.plate.well_sdf(xs[None, :], ys[:, None]).astype(np.float32)

        wall_margin = self.WALL_EDGE_UM + 2.5 * self.WALL_BLUR_UM
        if float(sdf.max()) < -wall_margin:
            return frame  # strictly inside well -> zero-cost fast path!

        if float(sdf.min()) > wall_margin:
            return self._render_plastic_frame(frame.shape, transmitted, exposure, intensity)

        # Smooth transition across the physical well boundary (sdf == 0)
        soft_um = max(px_um * 1.5, self.WALL_BLUR_UM)
        outside = np.clip(0.5 + sdf / (2.0 * soft_um), 0.0, 1.0)
        # Smoothstep for optical softness
        outside = outside * outside * (3.0 - 2.0 * outside)

        plastic = self._render_plastic_frame(frame.shape, transmitted, exposure, intensity).astype(np.float32)
        f_img = frame.astype(np.float32)
        if frame.ndim == 3:
            out_w = outside[:, :, None]
        else:
            out_w = outside
        blended = f_img * (1.0 - out_w) + plastic * out_w

        if transmitted:
            # Bright softened Zernike/meniscus edge right at the plastic well rim
            rim = np.exp(-0.5 * (sdf / max(px_um * 1.5, self.WALL_EDGE_UM * 0.5)) ** 2)
            rim_boost = (self.WALL_EDGE_BF - self.WALL_PLASTIC_BF) * 0.72 * min(
                max(intensity * (exposure / 50.0), 0.0), 1.8
            )
            if frame.ndim == 3:
                blended += (rim * rim_boost)[:, :, None]
            else:
                blended += rim * rim_boost

        return np.clip(blended, 0.0, 255.0).astype(np.uint8)

    def _mask_outside_arena(
        self,
        frame: np.ndarray,
        sim: Any,
        ldx: float,
        ldy: float,
        fov_um: float,
        transmitted: bool,
        exposure: float,
        intensity: float,
    ) -> np.ndarray:
        """For non-tiling bounded-world sims, fill areas beyond ``sim.width/height``
        with clean substrate/media instead of repeating clamped edge pixels."""
        if self._tile_monolayer or self.backend_name in _VIEWPORT_DIRECT_BACKENDS:
            return frame
        w_px_um = max(float(getattr(sim, "world_pixel_size_um", 1.0)), 1e-9)
        half_w = float(sim.width) * w_px_um / 2.0
        half_h = float(sim.height) * w_px_um / 2.0
        half_fov = fov_um / 2.0
        # Entire viewport fits inside the sim's world -> nothing to mask!
        if abs(ldx) + half_fov <= half_w and abs(ldy) + half_fov <= half_h:
            return frame

        # Completely outside the specimen's central arena -> clean empty medium/glass
        h, w = frame.shape[:2]
        px_um = fov_um / float(w)
        edge_inset = min(20.0, half_w * 0.15, half_h * 0.15)
        edge_soft = max(px_um * 2.0, min(24.0, half_w * 0.20, half_h * 0.20))
        xs = np.abs((np.arange(w, dtype=np.float32) - (w - 1) / 2.0) * px_um + float(ldx))
        ys = np.abs((np.arange(h, dtype=np.float32) - (h - 1) / 2.0) * px_um + float(ldy))
        out_x = np.clip((xs - (half_w - edge_inset)) / edge_soft, 0.0, 1.0)[None, :]
        out_y = np.clip((ys - (half_h - edge_inset)) / edge_soft, 0.0, 1.0)[:, None]
        out_mask = np.maximum(out_x, out_y)
        if float(out_mask.max()) <= 0.0:
            return frame

        if transmitted:
            bg_val = float(np.median(frame)) if float(out_mask.min()) < 0.5 else 132.0 * min(max(intensity * exposure / 50.0, 0.0), 1.8)
            noise = self._bg_rng.normal(bg_val, 1.8, (h, w)).astype(np.float32)
            bg = np.clip(noise, 0.0, 255.0)
        else:
            bg = np.clip(self._bg_rng.normal(self.FLUO_DARK_FLOOR, 1.5, (h, w)), 0.0, 255.0).astype(np.float32)
        if frame.ndim == 3:
            bg = np.stack([bg, bg, bg], axis=-1)
            out_mask = out_mask[:, :, None]
        out = frame.astype(np.float32) * (1.0 - out_mask) + bg * out_mask
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    # ── Snap pipeline (thread-safe via RealtimeEngine lock on snap_frame) ─

    def snap_frame(
        self,
        mask: np.ndarray | None = None,
        exposure: float = 50.0,
        intensity: float = 1.0,
        **kwargs,
    ) -> np.ndarray:
        """Render the current stage FOV (catching up ONLY the active well)."""
        wname, ldx, ldy, sdf = self.plate.nearest_well(self._stage_x, self._stage_y)
        self._active_well_id = wname if sdf <= 0.0 else None

        # Quick check: if entirely outside all wells (inter-well plastic),
        # return plastic/dark floor immediately without instantiating any well!
        fov_um = self._current_fov_um(self._sim)
        half_diag = fov_um * 0.72
        wall_margin = self.WALL_EDGE_UM + 2.5 * self.WALL_BLUR_UM
        transmitted = self._is_transmitted_mode(self._sim)
        if self.render_well_walls and (sdf - half_diag) > wall_margin:
            shape = (
                (self._sim.viewport_height, self._sim.viewport_width, 3)
                if getattr(self._sim, "rgb_mode", False)
                else (self._sim.viewport_height, self._sim.viewport_width)
            )
            return self._render_plastic_frame(shape, transmitted, exposure, intensity)

        entry = self._get_or_create_well(wname)
        self._sim = entry.sim
        self._catch_up(entry)
        ldx, ldy = self._apply_local_camera_offset(entry.sim, wname)
        fov_um = self._current_fov_um(entry.sim)

        img = entry.sim.snap_frame(
            mask=mask, exposure=exposure, intensity=intensity, **kwargs
        )
        transmitted = self._is_transmitted_mode(entry.sim)
        img = self._mask_outside_arena(
            img, entry.sim, ldx, ldy, fov_um, transmitted, exposure, intensity
        )
        # Composite single unified physical PlateSpec well wall (erk_ktr internal walls are disabled above)
        if self.render_well_walls:
            img = self._composite_well_walls(
                img, ldx, ldy, fov_um, transmitted, exposure, intensity
            )
        return img

    def snap(
        self,
        exposure: float,
        brightness: float,
        gain: float = 1.0,
        pixel_mask: np.ndarray | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Camera-facing snap: routes through ``self.snap_frame`` for thread safety."""
        slm_mask = self.get_slm_mask()
        img = self.snap_frame(
            mask=slm_mask, exposure=exposure, intensity=brightness, **kwargs
        )
        if gain != 1.0:
            img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        if pixel_mask is not None:
            pm = np.asarray(pixel_mask, dtype=bool)
            if img.ndim == 3 and pm.ndim == 2:
                pm = pm[:, :, None]
            img = np.where(pm, img, 0).astype(img.dtype)
        return img

    # ── Reset ────────────────────────────────────────────────────────────

    def reset_simulation(self, seed: int | None = None) -> None:
        if seed is not None:
            self._plate_seed = int(seed)
        self._sim_time = 0.0
        self._cache.clear()
        self._current_slm_mask = None
        a1 = self._get_or_create_well("A1")
        self._sim = a1.sim


# ── High-level loader ────────────────────────────────────────────────────────

def load_wellplate(
    backend: str,
    plate: str | PlateSpec | Any = "96-well",
    *,
    well_conditions: dict[str, dict[str, Any]] | Callable[[str, int, int], dict[str, Any]] | None = None,
    sim_kwargs: dict[str, Any] | None = None,
    well_world_size: int | None = None,
    max_cached_wells: int = 16,
    max_catchup_steps: int = 60,
    catchup_dt: float | None = None,
    render_well_walls: bool = True,
    seed: int = 0,
    realtime: bool | None = None,
    time_scale: float = 1.0,
    tick_hz: int = 10,
    idle_timeout: float = 30.0,
) -> tuple[UniMMCore, WellPlateBridge]:
    """Load any compatible microscopy backend onto a multi-well plate.

    Args:
        backend: Backend name (e.g. ``"celegans"``, ``"erk_ktr"``, ``"fucci"``,
            ``"optogenetic"``, ``"bacteria"``, ``"voronoi"``). See
            :func:`list_wellplate_backends`.
        plate: Preset string (``"6-well"``, ``"24-well"``, ``"96-well"``,
            ``"384-well"``, ``"ibidi-8well"``, etc.), :class:`PlateSpec`,
            ``useq.WellPlate`` / ``useq.WellPlatePlan``, or a PyLabRobot ``Plate``.
        well_conditions: Optional dict ``{"A1": {...}, "B2": {...}}`` or callable
            ``(well_name, row, col) -> dict`` of per-well parameter / drug /
            ``state_devices`` overrides.
        sim_kwargs: Default keyword arguments forwarded to every well's ``create_sim``.
        well_world_size: Optional override for per-well continuous world size (um).
        max_cached_wells: LRU cache cap on simultaneously warm wells (default 16).
        max_catchup_steps: Maximum physics steps executed on a single snap catch-up.
        catchup_dt: Optional fixed dt for catch-up stepping.
        render_well_walls: Render physical curved/rounded well walls & inter-well plastic.
        seed: Master plate seed (each well derives an independent deterministic seed).
        realtime: Whether to start ``RealtimeEngine`` on the O(1) plate clock
            (defaults to backend's ``continuous`` flag).

    Returns:
        ``(core, plate_bridge)`` tuple.
    """
    bridge = WellPlateBridge(
        backend=backend,
        plate=plate,
        well_conditions=well_conditions,
        sim_kwargs=sim_kwargs,
        well_world_size=well_world_size,
        max_cached_wells=max_cached_wells,
        max_catchup_steps=max_catchup_steps,
        catchup_dt=catchup_dt,
        render_well_walls=render_well_walls,
        seed=seed,
    )
    set_global_bridge(bridge)

    pkg_dir = Path(bridge._backend_mod.__file__).parent
    cfg_path = pkg_dir / f"{backend}.cfg"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Expected backend config at {cfg_path}")

    core = UniMMCore()
    core.loadSystemConfiguration(str(cfg_path))
    bridge._core_ref = weakref.ref(core)
    # Register dynamic reporter channels on core without re-initializing well A1 hooks
    bridge._register_core_reporter_channels(core)
    _install_pixel_size(core, bridge._sim)

    # Start stage cleanly at well A1 center
    a1x, a1y = bridge.plate.well_center("A1")
    if core.getXYStageDevice():
        core.setXYPosition(a1x, a1y)

    should_start = realtime if realtime is not None else bridge.continuous
    if should_start:
        from virtual_microscope.engine.realtime import RealtimeEngine

        engine = RealtimeEngine(
            bridge,
            time_scale=time_scale,
            tick_hz=tick_hz,
            idle_timeout=idle_timeout,
            bridge=bridge,
        )
        engine.patch_snap_frame()
        engine.start()
        bridge._engine = engine
        logger.info(
            "RealtimeEngine started for WellPlateBridge(%s on %s, tick_hz=%d)",
            backend,
            bridge.plate.name,
            tick_hz,
        )

    return core, bridge
