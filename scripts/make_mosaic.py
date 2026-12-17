#!/usr/bin/env python
"""Build a tiled grid mosaic MP4 from all backend showcase movies.

Combines all individual 512x512 showcase MP4s in ``docs/gallery/movies/`` into
a single synchronized multi-panel grid video (square by default, or 16:9 wide /
custom cols x rows).

Usage:
    python scripts/make_mosaic.py
    python scripts/make_mosaic.py --layout square --labels
    python scripts/make_mosaic.py --layout wide --output docs/gallery/movies/mosaic_wide.mp4
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _discover_movies(movies_dir: Path) -> list[Path]:
    """Return sorted backend showcase MP4s, skipping generated mosaics."""
    out = []
    for p in sorted(movies_dir.glob("*.mp4")):
        name = p.stem
        if name.startswith("_") or name.startswith("mosaic"):
            continue
        out.append(p)
    return out


def _choose_grid(n: int, layout: str, cols: int | None, rows: int | None) -> tuple[int, int]:
    """Choose (cols, rows) for *n* tiles."""
    if cols is not None and rows is not None:
        return cols, rows
    if cols is not None:
        return cols, math.ceil(n / cols)
    if rows is not None:
        return math.ceil(n / rows), rows

    if layout == "wide":
        target_ar = 16.0 / 9.0
    else:
        target_ar = 1.0

    # Pick (cols, rows) closest to target_ar while strongly preferring exact/full rows
    best = None
    for c in range(1, n + 1):
        r = math.ceil(n / c)
        ar = c / r
        if ar < 1.0 and c < n:
            continue
        waste = (c * r - n) / max(n, 1)
        score = abs(math.log(ar / target_ar)) + 15.0 * waste
        if best is None or score < best[0]:
            best = (score, c, r)
    assert best is not None
    return best[1], best[2]


def _load_video_frames(path: Path, tile_size: int) -> list[np.ndarray]:
    """Read all frames from an MP4 and resize cleanly to (tile_size, tile_size, 3) RGB."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    frames: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if bgr.shape[0] != tile_size or bgr.shape[1] != tile_size:
            bgr = cv2.resize(bgr, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Video had 0 readable frames: {path}")
    return frames


def _load_label_font(size: int):
    """Load a crisp sans-serif font for optional tile labels."""
    from PIL import ImageFont

    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _make_label_overlay(name: str, tile_size: int, font) -> tuple[np.ndarray, np.ndarray]:
    """Pre-render a crisp translucent bottom-left pill label (rgb, alpha) for a tile."""
    from PIL import Image, ImageDraw

    pad_x, pad_y = 6, 3
    margin = 5
    tmp = Image.new("RGBA", (tile_size, tile_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(tmp)
    bbox = draw.textbbox((0, 0), name, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    bw, bh = tw + 2 * pad_x, th + 2 * pad_y
    x0 = margin
    y0 = tile_size - margin - bh
    draw.rounded_rectangle(
        [x0, y0, x0 + bw, y0 + bh],
        radius=4,
        fill=(10, 12, 16, 175),
    )
    draw.text(
        (x0 + pad_x - bbox[0], y0 + pad_y - bbox[1]),
        name,
        font=font,
        fill=(240, 244, 248, 245),
    )
    arr = np.asarray(tmp, dtype=np.float32)
    rgb = arr[..., :3]
    alpha = arr[..., 3:4] / 255.0
    return rgb, alpha


def _write_mp4_stream(
    out_path: Path,
    width: int,
    height: int,
    fps: int,
    crf: int,
    frame_iter,
) -> None:
    """Encode RGB frames to browser-compatible H.264 MP4 via ffmpeg."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{width}x{height}",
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
            for fr in frame_iter:
                proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        finally:
            proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        for fr in frame_iter:
            vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        vw.release()


def build_mosaic(
    movies: list[Path],
    output: Path,
    *,
    layout: str = "square",
    cols: int | None = None,
    rows: int | None = None,
    tile_size: int = 256,
    gap: int = 4,
    margin: int = 6,
    fps: int = 20,
    target_frames: int | None = None,
    crf: int = 18,
    labels: bool = False,
    random_offset: bool = True,
    seed: int = 42,
    bg_color: tuple[int, int, int] = (12, 14, 18),
) -> tuple[int, int, int, int, int]:
    """Assemble *movies* into a synchronized grid MP4.

    Returns ``(cols, rows, canvas_w, canvas_h, n_frames)``.
    """
    n = len(movies)
    if n == 0:
        raise ValueError("No input movies found.")

    c, r = _choose_grid(n, layout, cols, rows)

    canvas_w = 2 * margin + c * tile_size + (c - 1) * gap
    canvas_h = 2 * margin + r * tile_size + (r - 1) * gap
    # Ensure even dimensions for H.264 yuv420p
    pad_w = canvas_w % 2
    pad_h = canvas_h % 2
    canvas_w += pad_w
    canvas_h += pad_h

    print(f"Loading {n} movies at {tile_size}x{tile_size} for {c}x{r} grid ({canvas_w}x{canvas_h})...", flush=True)
    clips: list[tuple[str, list[np.ndarray]]] = []
    for p in movies:
        clips.append((p.stem, _load_video_frames(p, tile_size)))

    if target_frames is None:
        lengths = sorted(len(frames) for _, frames in clips)
        target_frames = lengths[len(lengths) // 2]

    # Precompute tile coordinates; center the final row if it is partially filled
    positions: list[tuple[int, int]] = []
    for idx in range(n):
        row = idx // c
        col = idx % c
        row_count = min(c, n - row * c)
        row_width = row_count * tile_size + (row_count - 1) * gap
        row_x0 = (canvas_w - row_width) // 2
        x = row_x0 + col * (tile_size + gap)
        y = margin + row * (tile_size + gap)
        positions.append((x, y))

    # Optional pre-rendered label overlays
    overlays: list[tuple[np.ndarray, np.ndarray]] | None = None
    if labels:
        font = _load_label_font(max(11, int(round(tile_size * 0.055))))
        overlays = [_make_label_overlay(name, tile_size, font) for name, _ in clips]

    # Staggered random per-tile phase offsets so looping the mosaic never resets all tiles at once
    if random_offset and target_frames > 1:
        rng = np.random.default_rng(seed)
        # Stratified uniform offsets across [0, target_frames) then shuffled so resets are evenly spread
        base_phases = np.linspace(0, target_frames, n, endpoint=False)
        jitter = rng.uniform(0.0, target_frames / max(n, 1), size=n)
        tile_offsets = np.floor((base_phases + jitter) % target_frames).astype(int)
        rng.shuffle(tile_offsets)
    else:
        tile_offsets = np.zeros(n, dtype=int)

    def _frame_gen():
        base = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
        base[:, :] = bg_color
        for f_idx in range(target_frames):
            canvas = base.copy()
            for i, (_name, frames) in enumerate(clips):
                src_n = len(frames)
                ph = (f_idx + int(tile_offsets[i])) % target_frames
                src_i = int(round(ph * (src_n - 1) / max(target_frames - 1, 1)))
                tile = frames[src_i]
                if overlays is not None:
                    l_rgb, l_a = overlays[i]
                    tile = np.clip(
                        tile.astype(np.float32) * (1.0 - l_a) + l_rgb * l_a,
                        0,
                        255,
                    ).astype(np.uint8)
                x, y = positions[i]
                canvas[y : y + tile_size, x : x + tile_size] = tile
            yield canvas

    _write_mp4_stream(output, canvas_w, canvas_h, fps, crf, _frame_gen())
    return c, r, canvas_w, canvas_h, target_frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a grid mosaic MP4 from showcase movies")
    parser.add_argument(
        "--movies-dir",
        default=str(_REPO_ROOT / "docs" / "gallery" / "movies"),
        help="Directory containing individual backend MP4s",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output MP4 path (default: <movies-dir>/mosaic_<layout>.mp4)",
    )
    parser.add_argument(
        "--layout",
        choices=("square", "wide"),
        default="square",
        help="Grid aspect preset: 'square' (~1:1) or 'wide' (~16:9)",
    )
    parser.add_argument("--cols", type=int, default=None, help="Explicit number of columns")
    parser.add_argument("--rows", type=int, default=None, help="Explicit number of rows")
    parser.add_argument("--tile-size", type=int, default=256, help="Width/height of each tile in px (default 256)")
    parser.add_argument("--gap", type=int, default=4, help="Gap between tiles in px (default 4)")
    parser.add_argument("--margin", type=int, default=6, help="Outer border margin in px (default 6)")
    parser.add_argument("--fps", type=int, default=20, help="Output framerate (default 20)")
    parser.add_argument("--frames", type=int, default=None, help="Target frame count (default: median input length)")
    parser.add_argument("--crf", type=int, default=18, help="H.264 CRF quality (default 18)")
    parser.add_argument("--labels", action="store_true", help="Draw subtle backend name pills in each tile")
    parser.add_argument(
        "--no-random-offset",
        action="store_true",
        help="Disable staggered random per-tile loop offsets (sync all tiles to frame 0)",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for staggered loop offsets (default 42)")
    parser.add_argument("--exclude", default="", help="Comma-separated backend names to exclude")
    args = parser.parse_args()

    movies_dir = Path(args.movies_dir)
    movies = _discover_movies(movies_dir)
    if args.exclude:
        excluded = {s.strip() for s in args.exclude.split(",") if s.strip()}
        movies = [m for m in movies if m.stem not in excluded]
    if not movies:
        print(f"ERROR: no backend MP4s found in {movies_dir}", file=sys.stderr)
        sys.exit(1)

    if args.output:
        output = Path(args.output)
    else:
        suffix = "_labeled" if args.labels else ""
        output = movies_dir / f"mosaic_{args.layout}{suffix}.mp4"

    t0 = time.perf_counter()
    c, r, w, h, n_frames = build_mosaic(
        movies,
        output,
        layout=args.layout,
        cols=args.cols,
        rows=args.rows,
        tile_size=args.tile_size,
        gap=args.gap,
        margin=args.margin,
        fps=args.fps,
        target_frames=args.frames,
        crf=args.crf,
        labels=args.labels,
        random_offset=not args.no_random_offset,
        seed=args.seed,
    )
    dt = time.perf_counter() - t0
    mb = output.stat().st_size / (1024.0 * 1024.0)
    print(
        f"Wrote {output} ({len(movies)} videos, {c}x{r} grid, "
        f"{w}x{h}, {n_frames} frames @ {args.fps} fps, {mb:.2f} MB) in {dt:.1f}s"
    )


if __name__ == "__main__":
    main()
