# Multi-Well Plates & Multi-FOV Acquisition

`WellPlateBridge` mounts any compatible microscopy backend (25 backends, listed by `list_wellplate_backends()`) onto a physical multi-well plate or chambered coverslip. Every well runs as an independent biological simulation with its own deterministic seed, optional condition overrides (drugs, densities, mutants), a continuous multi-FOV arena, and physical well walls.

![Multi-well plate geometry, lazy WellPlateBridge execution, and 2x2 live/dead dose-response screen of tumour spheroids](wellplates/plate_abstract.png)

*Left: `PlateSpec` physical layouts (96-well SBS, 384-well via PyLabRobot or `useq`, and Ibidi chambered slides). Right: 2x2 live/dead dose-response screen of tumour spheroids (Calcein-AM live green, PI dead red) imaged across wells A1 to B2 while the remaining 92 unobserved wells use 0% CPU.*

---

## How It Works

- **Plate geometry**: `PlateSpec` stores physical plate dimensions, well spacing, cross-section shape (circular or rounded-square), and stage origin in micrometers. Coordinates match `useq.WellPlatePlan` directly (`A1` at `(0, 0)`, columns along `+X`, rows along `-Y`).
- **Performance on large plates**: Unobserved wells are never instantiated and consume zero CPU. Instead of stepping every well in parallel, `RealtimeEngine` advances a single global clock (`sim_time`), and a well catches up on demand (`sim_time - well.t_local`) only when the stage moves over it. A bounded LRU cache (default `max_cached_wells=16`) keeps memory flat during 96-, 384-, or 1536-well scouting while keeping active timelapse wells warm in memory.
- **Multi-FOV wells and physical boundaries**: Motile samples (*C. elegans*, `erk_ktr`, `optogenetic`, `sperm`, and others) inhabit continuous multi-FOV arenas so cells and organisms cross FOV boundaries smoothly during tiled scans or closed-loop stage tracking. A signed distance field (SDF) renders the curved or rounded-square meniscus wall and exterior inter-well plastic in both transmitted light and fluorescence.

---

## Loading Different Plate Formats

`load_wellplate()` accepts built-in preset strings, `useq.WellPlate` or `useq.WellPlatePlan` objects, or any **PyLabRobot** `Plate` instance directly (duck-typed, so PyLabRobot is not a required dependency).

### 1. Built-in SBS and chambered slide presets

Built-in presets cover standard SBS microplates (`"6-well"`, `"12-well"`, `"24-well"`, `"48-well"`, `"96-well"`, `"384-well"`, `"1536-well"`) and live-cell optical formats (`"ibidi-2well"`, `"ibidi-4well"`, `"ibidi-8well"`, `"ibidi-18well"`, `"35mm-dish"`):

```python
from virtual_microscope import load_wellplate

# Live-cell chambered coverslip with a per-well cell density gradient
core, plate = load_wellplate(
    "erk_ktr",
    plate="ibidi-8well",
    well_conditions=lambda well, row, col: {"n_cells": 15 + 10 * col},
    seed=42,
)

core.setXYPosition(*plate.well_center("B2"))
img = core.snap()
```

### 2. From `useq-schema` (`WellPlate` or `WellPlatePlan`)

Pass a `useq.WellPlate` or `useq.WellPlatePlan` directly so stage coordinates, well pitch, and `a1_center_xy` stay locked to your acquisition plan:

```python
import useq
from virtual_microscope import load_wellplate

plan = useq.WellPlatePlan(
    plate="96-well",
    a1_center_xy=(0.0, 0.0),
    selected_wells=(slice(0, 2), slice(0, 2)),  # A1, A2, B1, B2
)

core, plate = load_wellplate(
    "spheroid",
    plate=plan,
    well_conditions={
        "A1": {"necrotic_fraction": 0.15},  # Control
        "A2": {"necrotic_fraction": 0.35},  # Low dose
        "B1": {"necrotic_fraction": 0.55},  # Mid dose
        "B2": {"necrotic_fraction": 0.80},  # High dose
    },
    seed=42,
)

seq = useq.MDASequence(
    stage_positions=plan,
    channels=[
        {"config": "Calcein-AM", "exposure": 60.0},
        {"config": "propidium-iodide", "exposure": 60.0},
    ],
)
core.mda.run(seq)
```

### 3. From PyLabRobot (`pylabrobot.resources.Plate`)

Any plate from [PyLabRobot's](https://github.com/PyLabRobot/pylabrobot) labware catalog (Corning, Greiner, Thermo, Revvity, etc.) can be passed straight to `plate=` or `PlateSpec.from_pylabrobot()`. Well dimensions, pitch, and circular vs. rectangular cross-section are extracted automatically:

```python
from pylabrobot.resources import Cor_384_wellplate_112ul_Fb
from virtual_microscope import load_wellplate

plr_plate = Cor_384_wellplate_112ul_Fb(name="screen_plate")
core, plate = load_wellplate(
    "fucci",
    plate=plr_plate,       # coerced automatically via PlateSpec.from_pylabrobot()
    max_cached_wells=16,
)

# Convert the PyLabRobot plate geometry to a useq.WellPlate for MDA
useq_plate = plate.plate.to_useq_plate()
```

---

## Multi-FOV Tiled Acquisition and Stitching

Because each well exposes a continuous physical coordinate system (`px_um = core.getPixelSizeUm()`), you can tile across a well using `useq.GridRowsColumns` and stitch the returned frames directly from stage coordinates, with seamless cell continuity across FOV boundaries and full physical well walls.

![4x4 tiled acquisition grid, stitched phase-contrast full well, and stitched dual-channel fluorescence of erk_ktr in a 1536-well plate](wellplates/well_stitching.png)

*`erk_ktr` on a `1536-well` plate (`1.63 x 1.63 mm` rounded-square wells). A 4x4 snake grid at 10x (`2.05 x 2.05 mm`) captures the entire well, meniscus walls, and surrounding inter-well plastic in phase-contrast and dual-channel fluorescence (`mScarlet` ERK-KTR and `miRFP` H2B nuclei).*

```python
import numpy as np
import useq
from virtual_microscope import load_wellplate

core, plate = load_wellplate(
    "erk_ktr",
    plate="1536-well",
    sim_kwargs={"n_cells": 90},
    seed=11,
    realtime=False,
)

px_um = core.getPixelSizeUm()  # 1.0 um/px at 10x
fov_um = 512.0 * px_um

# 4x4 grid centered on well A1 covering the full 1.63 mm rounded-square well
plan = useq.WellPlatePlan(
    plate=plate.plate.to_useq_plate(),
    a1_center_xy=(0.0, 0.0),
    selected_wells=((0,), (0,)),
    well_points_plan=useq.GridRowsColumns(
        rows=4, columns=4, fov_width=fov_um, fov_height=fov_um
    ),
)

channels = ["phase-contrast", "mScarlet", "miRFP"]
seq = useq.MDASequence(
    stage_positions=plan,
    channels=[{"config": ch, "exposure": 50.0} for ch in channels],
)

tiles = {ch: [] for ch in channels}
core.mda.events.frameReady.connect(
    lambda img, ev: tiles[ev.channel.config].append((ev.x_pos, ev.y_pos, img.copy()))
)
core.mda.run(seq)

# Stitch tiles directly from stage coordinates
stitched = {}
for ch, items in tiles.items():
    xs = sorted({round(x, 2) for x, _, _ in items})
    ys = sorted({round(y, 2) for _, y, _ in items})
    x0, y0 = xs[0], ys[0]
    h, w = items[0][2].shape[:2]
    canvas = np.zeros(
        (round((ys[-1] - y0) / px_um) + h, round((xs[-1] - x0) / px_um) + w),
        dtype=np.uint8,
    )
    for x, y, img in items:
        cx, cy = round((x - x0) / px_um), round((y - y0) / px_um)
        canvas[cy : cy + h, cx : cx + w] = img
    stitched[ch] = canvas  # (2048, 2048) full-well mosaic
```

---

## Compatible Backends

Call `list_wellplate_backends()` to list all 25 supported backends (cell monolayers, motile cultures, microbes, organoids/spheroids, and whole organisms). The 7 non-wellplate backends (`plate_reader`, `gel_doc`, `colony_counter`, `blood_smear`, `histology`, `microfluidics`, `plant_cell`) represent macro instruments, glass slides, or microfluidic chips and raise a `ValueError` if passed to `load_wellplate()`.
