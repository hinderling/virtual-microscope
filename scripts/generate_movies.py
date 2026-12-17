#!/usr/bin/env python
"""Generate short showcase MP4 movies for all virtual-microscope backends.

Each movie is a 4–5 s (80–100 frames @ 20 fps), 512×512 H.264 (yuv420p)
video showcasing realistic dynamics, multicolor fluorescence, 3D Z-stacks,
XY slide scans, or hardware control (SLM, perfusion, temperature, focus).

Usage:
    python scripts/generate_movies.py [--output-dir docs/gallery/movies] [--backends volvox,yeast] [--seed 0]
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Callable

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import cv2
import numpy as np

# Ensure src/ is importable when run directly from repo root
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))


# ── Shared optical LUTs & smooth compositing helpers ─────────────────────────

# Physically calibrated linear emission colors (R, G, B in [0, 1])
LUT_DAPI = (0.18, 0.45, 1.00)        # Royal blue DAPI / Hoechst
LUT_CYAN = (0.15, 0.82, 1.00)        # Calcofluor-White / CFP cyan
LUT_GFP = (0.15, 1.00, 0.25)         # eGFP / GCaMP6f / MitoTracker / Calcein
LUT_MVENUS = (0.48, 1.00, 0.14)      # mVenus / BODIPY yellow-green
LUT_AMBER = (1.00, 0.65, 0.10)       # Pherophorin / warm amber
LUT_ORANGE = (1.00, 0.34, 0.08)      # SpectrumOrange / mScarlet3 / PE
LUT_RED = (1.00, 0.14, 0.12)         # mCherry / PI / EthD-1 / myl7
LUT_MAGENTA = (0.98, 0.16, 0.85)     # E-cadherin / Synaptophysin / LysoTracker


def to_rgb_gray(img: np.ndarray) -> np.ndarray:
    """Convert 2D grayscale or 3D RGB uint8 image to (H, W, 3) uint8 RGB."""
    if img.ndim == 3 and img.shape[2] == 3:
        return img.astype(np.uint8, copy=False)
    g = img[:, :, 0] if img.ndim == 3 else img
    g = np.clip(g, 0, 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


_SCMOS_RNG = np.random.default_rng(1337)


def reset_scmos_rng(seed: int = 1337) -> None:
    """Reset deterministic per-frame sCMOS floor noise generator."""
    global _SCMOS_RNG
    _SCMOS_RNG = np.random.default_rng(int(seed) + 1337)


def add_scmos_floor(
    rgb: np.ndarray,
    pedestal: float = 2.6,
    read_sigma: float = 1.35,
) -> np.ndarray:
    """Preserve a realistic live sCMOS dark pedestal and uncorrelated read noise.

    Real epifluorescence/confocal cameras never output flat digital (0, 0, 0) voids:
    dark background pixels carry a faint ~2-4 ADU offset with temporally
    uncorrelated read noise that subtly shimmers from frame to frame.
    """
    h, w = rgb.shape[:2]
    arr = rgb.astype(np.float32)
    # Only lift truly dark/clipped regions so bright structures are unaffected
    luma = arr.max(axis=-1, keepdims=True)
    dark_w = np.clip(1.0 - luma / 24.0, 0.0, 1.0)
    noise = _SCMOS_RNG.normal(0.0, read_sigma, size=(h, w, 3)).astype(np.float32)
    # Slight neutral/cool sCMOS bias (very dark charcoal-navy ~2-4/255)
    base = np.array([pedestal * 0.85, pedestal * 0.95, pedestal * 1.10], dtype=np.float32)
    out = arr + dark_w * (base + noise)
    return np.clip(out, 1.0, 255.0).astype(np.uint8)


def tint_linear(
    img: np.ndarray,
    color: tuple[float, float, float],
    gain: float = 1.0,
    floor: float = 0.0,
    gamma: float = 1.0,
) -> np.ndarray:
    """Apply a linear (or gentle gamma) fluorescence LUT without hard zero-clipping."""
    g = img[:, :, 0] if img.ndim == 3 else img
    gf = g.astype(np.float32)
    # Softly preserve sub-floor camera read noise instead of crushing it to 0
    if floor > 0.0:
        above = np.maximum(gf - floor, 0.0)
        sub = np.clip(gf / max(floor, 1.0), 0.0, 1.0) * min(floor * 0.25, 2.5)
        f = np.clip((above + sub) * (gain / 255.0), 0.0, 1.0)
    else:
        f = np.clip(gf * (gain / 255.0), 0.0, 1.0)
    if gamma != 1.0:
        f = np.power(f, gamma)
    out = np.empty((*f.shape, 3), dtype=np.uint8)
    out[:, :, 0] = np.clip(f * color[0] * 255.0, 0, 255).astype(np.uint8)
    out[:, :, 1] = np.clip(f * color[1] * 255.0, 0, 255).astype(np.uint8)
    out[:, :, 2] = np.clip(f * color[2] * 255.0, 0, 255).astype(np.uint8)
    return out


def screen_merge(*imgs: np.ndarray, scmos_floor: bool = True) -> np.ndarray:
    """Photographic additive merge with soft highlight roll-off and authentic sCMOS floor."""
    acc = np.zeros((*imgs[0].shape[:2], 3), dtype=np.float32)
    for im in imgs:
        acc += im.astype(np.float32)
    # Gentle photographic highlight compression above 235 to avoid flat pastel clipping
    over = np.maximum(acc - 235.0, 0.0)
    acc = np.minimum(acc, 235.0) + 20.0 * (1.0 - np.exp(-over / 35.0))
    out = np.clip(acc, 0, 255).astype(np.uint8)
    if scmos_floor:
        return add_scmos_floor(out)
    return out


def overlay_fluo_on_bf(
    bf_rgb: np.ndarray,
    fluo_rgb: np.ndarray,
    bf_weight: float = 0.72,
    fluo_weight: float = 0.95,
) -> np.ndarray:
    """Blend fluorescence cleanly onto dimmed phase-contrast / brightfield."""
    out = bf_rgb.astype(np.float32) * bf_weight + fluo_rgb.astype(np.float32) * fluo_weight
    return np.clip(out, 0, 255).astype(np.uint8)


def crossfade(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """Smoothly interpolate between two RGB frames (alpha in [0, 1])."""
    t = float(np.clip(alpha, 0.0, 1.0))
    if t <= 0.0:
        return a
    if t >= 1.0:
        return b
    out = a.astype(np.float32) * (1.0 - t) + b.astype(np.float32) * t
    return np.clip(out, 0, 255).astype(np.uint8)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    """C1-smooth Hermite ramp from 0 to 1 between edge0 and edge1."""
    if edge1 == edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def ensure_512_rgb(frame: np.ndarray) -> np.ndarray:
    """Ensure a frame is contiguous (512, 512, 3) uint8 RGB."""
    rgb = to_rgb_gray(frame)
    if rgb.shape[:2] != (512, 512):
        rgb = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def stop_realtime_engine() -> None:
    """Stop the global RealtimeEngine if running (for deterministic frame stepping)."""
    import virtual_microscope.engine.simulation_bridge as bridge_mod

    bridge = bridge_mod.GLOBAL_BRIDGE
    if bridge is not None and hasattr(bridge, "_engine") and bridge._engine is not None:
        bridge._engine.stop()


def snap_mode(sim, mode: int, exposure: float = 50.0, intensity: float = 1.0) -> np.ndarray:
    """Snap a single channel directly from sim without triggering auto_step."""
    sim.mode = mode
    return sim.snap_frame(exposure=exposure, intensity=intensity)


# ── H.264 MP4 encoder ────────────────────────────────────────────────────────

def write_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 20, crf: int = 20) -> None:
    """Encode a sequence of RGB uint8 frames into a browser-compatible H.264 MP4."""
    if not frames:
        raise ValueError(f"No frames to write for {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = 512, 512
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{w}x{h}",
            "-pix_fmt", "rgb24",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", str(crf),
            "-preset", "medium",
            "-movflags", "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for fr in frames:
                proc.stdin.write(ensure_512_rgb(fr).tobytes())
        finally:
            proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret} for {out_path}")
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
        for fr in frames:
            vw.write(cv2.cvtColor(ensure_512_rgb(fr), cv2.COLOR_RGB2BGR))
        vw.release()


def save_filmstrip(frames: list[np.ndarray], out_path: Path, n_samples: int = 6) -> None:
    """Save a compact horizontal inspection strip of evenly spaced frames."""
    from PIL import Image, ImageDraw

    out_path.parent.mkdir(parents=True, exist_ok=True)
    idxs = np.linspace(0, len(frames) - 1, n_samples).round().astype(int)
    cell = 200
    pad = 4
    lh = 18
    canvas = Image.new("RGB", (n_samples * cell + (n_samples + 1) * pad, cell + lh + 2 * pad), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for k, idx in enumerate(idxs):
        x0 = pad + k * (cell + pad)
        draw.text((x0 + 2, 2), f"f={idx}/{len(frames)-1}", fill=(235, 235, 235))
        im = Image.fromarray(ensure_512_rgb(frames[int(idx)])).resize((cell, cell), Image.BILINEAR)
        canvas.paste(im, (x0, lh + pad))
    canvas.save(out_path)


# ── Recipe discovery ─────────────────────────────────────────────────────────

def get_all_recipes() -> dict[str, Callable[[int], list[np.ndarray]]]:
    """Collect movie recipes from _movies_part1..3."""
    recipes: dict[str, Callable[[int], list[np.ndarray]]] = {}
    for mod_name in ("_movies_part1", "_movies_part2", "_movies_part3"):
        try:
            mod = __import__(mod_name)
            recipes.update(getattr(mod, "RECIPES", {}))
        except ImportError:
            pass
    return recipes


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate showcase MP4 movies for virtual-microscope backends")
    parser.add_argument(
        "--output-dir",
        default=str(_REPO_ROOT / "docs" / "gallery" / "movies"),
        help="Directory to write <backend>.mp4 files",
    )
    parser.add_argument("--backends", default=None, help="Comma-separated list of backends (default: all)")
    parser.add_argument("--fps", type=int, default=20, help="Output framerate (default: 20)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument("--crf", type=int, default=20, help="H.264 CRF quality (default: 20)")
    parser.add_argument("--strip-dir", default=None, help="Optional directory to save 6-frame inspection strips")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    strip_dir = Path(args.strip_dir) if args.strip_dir else None

    recipes = get_all_recipes()
    if args.backends:
        targets = [b.strip() for b in args.backends.split(",") if b.strip()]
        missing = [b for b in targets if b not in recipes]
        if missing:
            print(f"ERROR: no movie recipe for: {missing}")
            sys.exit(1)
    else:
        targets = sorted(recipes.keys())

    ok = 0
    for idx, name in enumerate(targets, 1):
        t0 = time.perf_counter()
        print(f"[{idx}/{len(targets)}] {name}...", flush=True)
        try:
            reset_scmos_rng(args.seed + idx * 97)
            frames = recipes[name](args.seed)
            out_path = out_dir / f"{name}.mp4"
            write_mp4(frames, out_path, fps=args.fps, crf=args.crf)
            if strip_dir is not None:
                save_filmstrip(frames, strip_dir / f"{name}_strip.png")
            kb = out_path.stat().st_size / 1024.0
            dt = time.perf_counter() - t0
            print(f"  OK: {out_path.name} ({len(frames)} frames, {kb:.0f} KB, {dt:.1f}s)", flush=True)
            ok += 1
            del frames
            gc.collect()
        except Exception:
            print(f"  ERROR: {name}", flush=True)
            traceback.print_exc()

    print(f"\nDone: {ok}/{len(targets)} movies written to {out_dir}")


if __name__ == "__main__":
    main()
