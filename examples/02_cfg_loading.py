"""Example: Load a backend via .cfg file (requires pymmcore-plus >= 0.17.0).

This demonstrates the napari-micromanager compatible workflow where the
virtual microscope is configured entirely through a .cfg file.
"""

from pathlib import Path
from pymmcore_plus.experimental.unicore import UniMMCore
import virtual_microscope.engine.simulation_bridge as sb

# Find the bacteria cfg
cfg_path = Path(__file__).parent.parent / "src/virtual_microscope/backends/bacteria/bacteria.cfg"
print(f"Loading config: {cfg_path}")

core = UniMMCore()
core.loadSystemConfiguration(str(cfg_path))

# Snap across configured channels
for ch in ("phase-contrast", "GFP", "DAPI"):
    core.setConfig("Channel", ch)
    core.snapImage()
    img = core.getImage()
    print(
        f"  {ch:14s} | LED={core.getProperty('LED', 'Label'):5s} | "
        f"Filter={core.getProperty('Filter Wheel', 'Label'):18s} | "
        f"shape={img.shape}, dtype={img.dtype}"
    )

if sb.GLOBAL_BRIDGE is not None and sb.GLOBAL_BRIDGE._engine is not None:
    sb.GLOBAL_BRIDGE._engine.stop()

print("Done!")
