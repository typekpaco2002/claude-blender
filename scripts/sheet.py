"""Build a labelled contact sheet JPG from a folder of PNG frames or an MP4 video."""
from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int = 20):
    for p in [
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def extract_mp4_frames(mp4: Path, step_sec: float, tmp_dir: Path) -> list[tuple[str, Path]]:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(mp4),
        "-vf", f"fps=1/{step_sec}",
        str(tmp_dir / "s_%04d.png"),
    ]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg extract failed on {mp4}")
    out = []
    for i, p in enumerate(sorted(tmp_dir.glob("s_*.png"))):
        t = i * step_sec
        out.append((f"{t:05.1f}s", p))
    return out


def build_sheet(items: list[tuple[str, Path]], out_jpg: Path, cols: int = 4, tile_w: int = 480) -> None:
    if not items:
        raise RuntimeError("No frames to build contact sheet")
    sample = Image.open(items[0][1])
    tile_h = int(round(tile_w * sample.height / sample.width))
    rows = math.ceil(len(items) / cols)
    pad = 8
    sheet = Image.new("RGB", (cols * (tile_w + pad) + pad, rows * (tile_h + pad) + pad), (14, 14, 18))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(20)

    for idx, (label, path) in enumerate(items):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_w + pad)
        y = pad + r * (tile_h + pad)
        im = Image.open(path).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(im, (x, y))
        draw.rectangle([x + 6, y + 6, x + 6 + max(92, len(label) * 13), y + 36], fill=(10, 10, 14))
        draw.text((x + 12, y + 10), label, fill=(255, 224, 190), font=font)

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_jpg, quality=90)
    print(f"[sheet] saved {out_jpg} ({len(items)} tiles, {cols}x{rows})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", help="Directory of PNG frames or an MP4 video file")
    ap.add_argument("out", help="Output contact sheet JPG path")
    ap.add_argument("--step", type=float, default=2.0, help="Seconds between frames (for MP4 input)")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--tile-w", type=int, default=480)
    a = ap.parse_args()

    src = Path(a.source)
    out = Path(a.out)
    if src.is_dir():
        pngs = sorted(src.glob("*.png"))
        items = [(p.stem, p) for p in pngs]
        build_sheet(items, out, cols=a.cols, tile_w=a.tile_w)
    elif src.is_file():
        with tempfile.TemporaryDirectory() as td:
            items = extract_mp4_frames(src, a.step, Path(td))
            build_sheet(items, out, cols=a.cols, tile_w=a.tile_w)
    else:
        raise FileNotFoundError(f"Source not found: {src}")


if __name__ == "__main__":
    main()
