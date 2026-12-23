#!/usr/bin/env python
"""Generate the figures of docs/wellplates.md with the recipes given on that page.

``well_stitching.png``  4x4 snake grid over one well of a 1536-well plate, stitched from stage coordinates
``plate_abstract.png``  the live/dead dose series of wells A1 to B2 (right half; the plate drawings stay as they are)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import useq
from PIL import Image, ImageDraw
from generate_optics_figures import _font, _stretch

from virtual_microscope import load_wellplate

OUT = Path(__file__).resolve().parent.parent / "docs" / "wellplates"


def _merge(*pairs) -> np.ndarray:
    glow = np.zeros((*pairs[0][0].shape, 3), np.float32)
    for img, colour in pairs:
        glow = 255.0 - (255.0 - glow) * (1.0 - img[..., None] * np.array(colour, np.float32) / 255.0)
    return glow.astype(np.uint8)


def _title(tile: Image.Image, text: str, size: int) -> None:
    font = _font(size)
    x = tile.width - 13 - ImageDraw.Draw(tile).textlength(text, font=font)
    ImageDraw.Draw(tile).text((x, 7), text, font=font, fill=(255, 255, 255))


def well_stitching() -> Image.Image:
    core, plate = load_wellplate("erk_ktr", plate="1536-well", sim_kwargs={"n_cells": 90}, seed=11, realtime=False)
    px_um = core.getPixelSizeUm()
    fov_um = 512.0 * px_um
    plan = useq.WellPlatePlan(
        plate=plate.plate.to_useq_plate(), a1_center_xy=(0.0, 0.0), selected_wells=((0,), (0,)),
        well_points_plan=useq.GridRowsColumns(rows=4, columns=4, fov_width=fov_um, fov_height=fov_um),
    )
    channels = ["phase-contrast", "mScarlet", "miRFP"]
    tiles: dict[str, list] = {ch: [] for ch in channels}
    core.mda.events.frameReady.connect(
        lambda img, ev: tiles[ev.channel.config].append((ev.x_pos, ev.y_pos, img.copy())))
    core.mda.run(useq.MDASequence(stage_positions=plan, channels=[{"config": c, "exposure": 50.0} for c in channels]))
    whole, stops = {}, []
    for ch, items in tiles.items():
        x0, y0 = min(x for x, _, _ in items), min(y for _, y, _ in items)
        canvas = np.zeros((2048, 2048), np.uint8)
        for x, y, img in items:
            cx, cy = round((x - x0) / px_um), round((y - y0) / px_um)
            canvas[cy: cy + 512, cx: cx + 512] = img
            if ch == channels[0]:
                stops.append(((cx + 256) * 600 / 2048, (cy + 256) * 600 / 2048))
        whole[ch] = canvas
    small = Image.Resampling.LANCZOS
    phase = Image.fromarray(whole["phase-contrast"]).convert("RGB").resize((600, 600), small)
    glow = Image.fromarray(_merge((_stretch(whole["mScarlet"], 30, 99.9), (255, 130, 50)),
                                  (_stretch(whole["miRFP"], 30, 99.9), (90, 200, 255)))).resize((600, 600), small)
    grid = phase.copy()
    draw = ImageDraw.Draw(grid)
    for k in (150, 300, 450):
        for a in range(0, 600, 14):
            draw.line((k, a, k, a + 8), fill=(235, 235, 235), width=2)
            draw.line((a, k, a + 8, k), fill=(235, 235, 235), width=2)
    draw.line(stops, fill=(255, 210, 70), width=3)
    for k, (x, y) in enumerate(stops):
        r, c = (7, (255, 90, 90)) if k == 0 else (7, (70, 225, 120)) if k == len(stops) - 1 else (4, (255, 210, 70))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=c)
    sheet = Image.new("RGB", (1800, 600))
    for k, (tile, text) in enumerate(((grid, "4×4 Tile Grid"), (phase, "Stitched Phase"), (glow, "Stitched Fluorescence"))):
        _title(tile, text, 28)
        sheet.paste(tile, (600 * k, 0))
    return sheet


def plate_abstract() -> Image.Image:
    doses = {"A1": 0.15, "A2": 0.35, "B1": 0.55, "B2": 0.80}
    plan = useq.WellPlatePlan(plate="96-well", a1_center_xy=(0.0, 0.0), selected_wells=((0, 0, 1, 1), (0, 1, 0, 1)))
    core, _ = load_wellplate("spheroid", plate=plan, seed=42, realtime=False,
                             well_conditions={w: {"necrotic_fraction": f} for w, f in doses.items()})
    shots: dict[str, list] = {"Calcein-AM": [], "propidium-iodide": []}
    core.mda.events.frameReady.connect(lambda img, ev: shots[ev.channel.config].append(img.astype(np.float32)))
    core.mda.run(useq.MDASequence(stage_positions=plan, channels=[{"config": c, "exposure": 60.0} for c in shots]))
    top = {c: max(np.percentile(i, 99.7) for i in imgs) for c, imgs in shots.items()}
    page = Image.open(OUT / "plate_abstract.png").convert("RGB")
    names = ("A1  Control", "A2  Low", "B1  Mid", "B2  High")
    for k, (name, live, dead) in enumerate(zip(names, *shots.values())):
        live, dead = (np.clip((i - 5.0) / (t - 5.0), 0, 1) for i, t in zip((live, dead), top.values()))
        tile = Image.fromarray(_merge((live, (60, 255, 70)), (dead, (255, 60, 60)))).resize((270, 270), Image.Resampling.LANCZOS)
        _title(tile, name, 22)
        page.paste(tile, (764 + 270 * (k % 2), 56 + 270 * (k // 2)))
    return page


if __name__ == "__main__":
    for figure in (well_stitching, plate_abstract):
        figure().save(OUT / f"{figure.__name__}.png")
        print("wrote", figure.__name__, flush=True)
