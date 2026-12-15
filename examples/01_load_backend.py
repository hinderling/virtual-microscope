"""Example: Load a backend programmatically and take snapshots across channels."""

from virtual_microscope import list_backends, load_backend
import virtual_microscope.engine.simulation_bridge as sb

# Show all available backends (36 total)
backends = list_backends()
print(f"Available backends ({len(backends)}):", backends)

# Set up the bacteria microscope via the unified load_backend API
core, sim = load_backend("bacteria", n_cells=30, seed=42)

# Snap in phase-contrast (transmitted WHITE LED + Open filter wheel)
core.setConfig("Channel", "phase-contrast")
core.snapImage()
img = core.getImage()
print(
    f"phase-contrast (LED={core.getProperty('LED', 'Label')}, "
    f"Filter={core.getProperty('Filter Wheel', 'Label')}): "
    f"{img.shape}, dtype={img.dtype}, range=[{img.min()}, {img.max()}]"
)

# Switch to GFP fluorescence (BLUE LED + TagGFP2(483/506) filter)
core.setConfig("Channel", "GFP")
core.snapImage()
img_fl = core.getImage()
print(
    f"GFP (LED={core.getProperty('LED', 'Label')}, "
    f"Filter={core.getProperty('Filter Wheel', 'Label')}): "
    f"{img_fl.shape}, dtype={img_fl.dtype}, range=[{img_fl.min()}, {img_fl.max()}]"
)

# Move stage and snap
core.setXYPosition(300, 256)
core.snapImage()
img_moved = core.getImage()
print(f"Stage-moved image: {img_moved.shape}")

# Cleanly stop background RealtimeEngine before exiting
if sb.GLOBAL_BRIDGE is not None and sb.GLOBAL_BRIDGE._engine is not None:
    sb.GLOBAL_BRIDGE._engine.stop()

print("Done!")
