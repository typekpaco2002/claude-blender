"""CLI runner for claude-blender: build .blend, render preview stills, benchmark a 5 s slice,
render full animation headless, and assemble MP4 via ffmpeg."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def find_blender(explicit: str | None = None) -> str:
    if explicit and Path(explicit).is_file():
        return explicit
    env_b = os.environ.get("BLENDER_BIN") or os.environ.get("BLENDER_EXE")
    if env_b and Path(env_b).is_file():
        return env_b
    which = shutil.which("blender")
    if which:
        return which
    raise FileNotFoundError(
        "Blender executable not found. Add blender to PATH or set BLENDER_BIN=/path/to/blender"
    )


def run_cmd(cmd: list[str], cwd: Path | None = None) -> float:
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    elapsed = round(time.time() - t0, 2)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed (exit {r.returncode}, {elapsed}s): {' '.join(cmd)}")
    return elapsed


def encode_mp4(frames_dir: Path, out_mp4: Path, fps: int = 30, crf: int = 18) -> None:
    pngs = sorted(frames_dir.glob("f_*.png"))
    if not pngs:
        pngs = sorted(frames_dir.glob("*.png"))
    if not pngs:
        raise RuntimeError(f"No PNG frames found in {frames_dir}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Use concat demuxer so arbitrary start frame numbering works seamlessly
    lst = frames_dir / "_frames.txt"
    with lst.open("w", encoding="utf-8") as fh:
        for p in pngs:
            fh.write(f"file '{p.resolve().as_posix()}'\n")
            fh.write(f"duration {1.0 / fps:.6f}\n")
        fh.write(f"file '{pngs[-1].resolve().as_posix()}'\n")

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", str(lst),
        "-vf", f"fps={fps},format=yuv420p",
        "-c:v", "libx264", "-crf", str(crf), "-preset", "medium",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    run_cmd(cmd)
    print(f"[render] encoded {out_mp4} ({len(pngs)} frames @ {fps} fps)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Run scene.py to create scene.blend")
    p_build.add_argument("script")
    p_build.add_argument("--gui", action="store_true", help="Open Blender GUI instead of headless -b")
    p_build.add_argument("--blender", default=None)

    p_prev = sub.add_parser("preview", help="Build scene.py and render specific keyframe numbers")
    p_prev.add_argument("script")
    p_prev.add_argument("--blend", default="scene.blend")
    p_prev.add_argument("--frames", required=True, help="Comma-separated frame numbers, e.g. 1,90,180")
    p_prev.add_argument("--out", default="out/preview")
    p_prev.add_argument("--blender", default=None)

    p_ren = sub.add_parser("render", help="Render frame range from .blend headless")
    p_ren.add_argument("blend")
    p_ren.add_argument("--start", type=int, default=None)
    p_ren.add_argument("--end", type=int, default=None)
    p_ren.add_argument("--out", default="out/frames")
    p_ren.add_argument("--mp4", default=None)
    p_ren.add_argument("--fps", type=int, default=30)
    p_ren.add_argument("--blender", default=None)

    a = ap.parse_args()
    blender = find_blender(a.blender)

    if a.cmd == "build":
        cmd = [blender] if a.gui else [blender, "-b"]
        cmd += ["--python-exit-code", "1", "--python", str(Path(a.script).resolve())]
        elapsed = run_cmd(cmd)
        print(f"[render] build finished in {elapsed:.2f}s", flush=True)

    elif a.cmd == "preview":
        script = Path(a.script).resolve()
        out_dir = Path(a.out).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        elapsed_b = run_cmd([blender, "-b", "--python-exit-code", "1", "--python", str(script)])
        blend = Path(a.blend).resolve()
        frames = [f.strip() for f in a.frames.split(",") if f.strip()]
        t0 = time.time()
        cmd = [blender, "-b", str(blend), "-o", str(out_dir / "f_####"), "-F", "PNG"]
        for fr in frames:
            cmd += ["-f", fr]
        run_cmd(cmd)
        elapsed_r = round(time.time() - t0, 2)
        print(f"[render] preview {len(frames)} frames in {elapsed_r}s (build {elapsed_b}s) -> {out_dir}", flush=True)

    elif a.cmd == "render":
        blend = Path(a.blend).resolve()
        out_dir = Path(a.out).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [blender, "-b", str(blend), "-o", str(out_dir / "f_####"), "-F", "PNG"]
        if a.start is not None:
            cmd += ["-s", str(a.start)]
        if a.end is not None:
            cmd += ["-e", str(a.end)]
        cmd += ["-a"]
        elapsed = run_cmd(cmd)
        print(f"[render] headless render done in {elapsed:.2f}s -> {out_dir}", flush=True)
        if a.mp4:
            encode_mp4(out_dir, Path(a.mp4).resolve(), fps=a.fps)


if __name__ == "__main__":
    main()
