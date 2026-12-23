#!/usr/bin/env python
"""Generate the figures of docs/transmitted_optics.md.

One specimen on the ``inverted_widefield`` rig, seen in Brightfield, Phase, DIC, Darkfield and
Fluorescence, plus the graphical abstract that starts from the specimen's optical fields.

Usage:
    python scripts/generate_optics_figures.py [--only wound_healing,cardio_abstract]
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from virtual_microscope import MicroscopeRig

OUT = Path(__file__).resolve().parent.parent / "docs" / "optics"
MODES = ("Brightfield", "Phase", "DIC", "Darkfield")
FONTS = ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")

# backend -> objective, stage position (None: where the sample opens), simulated seconds before the picture, {channel: colour of the composite}
FIGURES = {
    "wound_healing": ("10x", None, 0.0, {"DAPI": (70, 130, 255), "mCherry": (90, 255, 120)}),
    "bacteria": ("40x", None, 0.0, {"GFP": (90, 255, 90), "DAPI": (70, 110, 255)}),
    "volvox": ("10x", None, 0.0, {"Cy5": (255, 60, 50), "mScarlet3": (60, 255, 110)}),
    "histology": ("20x", None, 0.0, {"DAPI": (80, 140, 255), "GFP": (90, 255, 90)}),
    "celegans": ("10x", None, 0.0, {"GFP": (90, 255, 90), "mCherry": (255, 70, 90)}),
}


def _font(size: int):
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _rgb(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    return np.repeat(img[..., None], 3, axis=-1) if img.ndim == 2 else img[..., :3]


def _stretch(img: np.ndarray, lo: float = 1.0, hi: float = 99.8) -> np.ndarray:
    img = np.asarray(img, np.float32)
    a, b = np.percentile(img, (lo, hi))
    return np.clip((img - a) / max(b - a, 1e-6), 0.0, 1.0)


def _label(tile: Image.Image, text: str, size: int = 23) -> None:
    corner = np.asarray(tile.convert("L"))[: size + 16, tile.width // 2:]
    font = _font(size)
    x = tile.width - 12 - ImageDraw.Draw(tile).textlength(text, font=font)
    ImageDraw.Draw(tile).text((x, 6), text, font=font, fill=(17, 20, 24) if corner.mean() > 105 else (255, 255, 255))


def _mounted(name: str, rig: MicroscopeRig, objective: str, xy, seconds: float):
    sim = importlib.import_module(f"virtual_microscope.backends.{name}").create_sim(seed=0)
    core = rig.mount(sim)
    core.setStateLabel("Objective", objective)
    if xy is not None:
        core.setXYPosition(*xy)
    core.waitForSystem()
    if seconds:
        sim.step(seconds)
    return sim


def modality_strip(name: str) -> Image.Image:
    objective, xy, seconds, dyes = FIGURES[name]
    with MicroscopeRig.from_preset("inverted_widefield") as rig:
        _mounted(name, rig, objective, xy, seconds)
        tiles = [_rgb(rig.snap_channel(mode)) for mode in MODES]
        glow = np.zeros(tiles[0].shape, np.float32)
        for channel, colour in dyes.items():
            if channel not in rig.channels:
                continue
            raw = np.asarray(rig.snap_channel(channel), np.float32)
            if np.percentile(raw, 99.8) - np.median(raw) < 6.0 and raw.std() < 3.0:
                continue                                       # this specimen has no such dye
            glow = 255.0 - (255.0 - glow) * (1.0 - _stretch(raw)[..., None] * np.array(colour, np.float32) / 255.0)
        tiles.append(glow.astype(np.uint8))
    sheet = Image.new("RGB", (1800, 360))
    for k, (img, text) in enumerate(zip(tiles, MODES + ("Fluorescence",))):
        tile = Image.fromarray(img.astype(np.uint8)).resize((360, 360), Image.Resampling.LANCZOS)
        _label(tile, text)
        sheet.paste(tile, (360 * k, 0))
    return sheet


def abstract() -> Image.Image:
    """Specimen fields on the left, the four contrast modes made from them on the right."""
    with MicroscopeRig.from_preset("inverted_widefield") as rig:
        sim = _mounted("cardio", rig, "20x", None, 0.4)
        modes = [_rgb(rig.snap_channel(mode)) for mode in MODES]
        field = sim._render_transmitted_fields()
    fields = [(_stretch(getattr(field, a), 1.0, hi) ** 0.7 * 255).astype(np.uint8)
              for a, hi in (("scatter", 99.3), ("absorb", 99.3), ("opd", 97.0))]
    page = Image.new("RGB", (1460, 678), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    draw.text((24, 10), "Sample Optical Fields", font=_font(28), fill=(17, 20, 24))
    draw.text((836, 10), "Synthesized Modalities", font=_font(28), fill=(17, 20, 24))
    for k, (img, text) in enumerate(zip(fields, ("Scatter", "Absorbance", "OPD"))):
        tile = Image.fromarray(_rgb(img)).resize((298, 298), Image.Resampling.LANCZOS)
        _label(tile, text)
        at = (25 + 148 * k, 59 + 148 * k)
        shade = Image.new("L", page.size, 0)
        ImageDraw.Draw(shade).rectangle((at[0] + 5, at[1] + 6, at[0] + 303, at[1] + 304), fill=110)
        page.paste((90, 90, 90), (0, 0), shade.filter(ImageFilter.GaussianBlur(5)))
        page.paste(tile, at)
    draw = ImageDraw.Draw(page)
    draw.multiline_text((654, 288), "Transmitted\nOptics Engine", font=_font(21), fill=(17, 20, 24), spacing=6)
    draw.rectangle((654, 364, 782, 372), fill=(17, 20, 24))
    draw.polygon(((780, 350), (808, 368), (780, 386)), fill=(17, 20, 24))
    for k, (img, text) in enumerate(zip(modes, MODES)):
        tile = Image.fromarray(img.astype(np.uint8)).resize((300, 300), Image.Resampling.LANCZOS)
        _label(tile, text)
        page.paste(tile, (836 + 300 * (k % 2), 56 + 300 * (k // 2)))
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", default=None, help="Comma-separated figures (default: all)")
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args()
    names = args.only.split(",") if args.only else [*FIGURES, "cardio_abstract"]
    for name in names:
        picture = abstract() if name == "cardio_abstract" else modality_strip(name)
        picture.save(Path(args.output_dir) / f"{name}.png")
        print("wrote", name, flush=True)


if __name__ == "__main__":
    main()
