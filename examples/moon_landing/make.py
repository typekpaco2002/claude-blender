"""The whole film with one command. Every step can be stopped and started again; frames that exist are not rendered twice.
   python make.py preview [--blender PATH]     one small picture of every shot -> preview/ (minutes)
   python make.py film [--blender PATH] [--pct 100] [--spp 96]     every frame, then moon_landing.mp4 (needs ffmpeg)"""
import argparse, os, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
CUT = [("orbit", 0, 5.6), ("fly", 0, 5.6), ("low", 0, 5.0), ("pad", 0, 4.6), ("foot", 0, 4.0), ("home", 0, 8.0), ("earth_close", 0, 4.0), ("walk", 1.7, 6.2)] # shot, from second, seconds
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("do", choices=["preview", "film"]); a.add_argument("--blender", default=os.environ.get("BLENDER") or shutil.which("blender") or "blender"); a.add_argument("--pct", type=int, default=100); a.add_argument("--spp", type=int, default=96); a = a.parse_args()
if not (HERE / "site/z05.npy").exists(): sys.exit("first: python ../../scripts/nasa.py get moon-landing --out real   and then: python prepare.py")
def blender(shot, out, *more):
    r = subprocess.run([a.blender, "-b", "--factory-startup", "-P", str(HERE / "film.py"), "--", shot, str(out), *map(str, more)], capture_output=True, text=True, errors="replace")
    if "Traceback" in r.stdout + r.stderr or r.returncode: sys.exit((r.stdout + r.stderr)[-3000:])
if a.do == "preview":
    for shot, _, sec in CUT: n = round(sec * 30 * 0.6); blender(shot, HERE / "preview" / shot, n, n, 1, 40, 32); print(shot, "->", HERE / "preview" / shot, flush=True)
    print("look at every picture, then put at least three of them next to real photos with ../../scripts/compare.py")
else:
    lines = []
    for shot, start, sec in CUT:
        out = HERE / "frames" / shot; out.mkdir(parents=True, exist_ok=True); part = out / "clip.mp4"; blender(shot, out, 0, 0, 0, a.pct, a.spp)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", "30", "-start_number", str(1 + round(start * 30)), "-i", str(out / "f_%04d.png"), "-frames:v", str(round(sec * 30)), "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(part)], check=True); lines.append(f"file '{part.as_posix()}'"); print(shot, "done", flush=True)
    (HERE / "frames/list.txt").write_text("\n".join(lines)); subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(HERE / "frames/list.txt"), "-c", "copy", str(HERE / "moon_landing.mp4")], check=True); print("moon_landing.mp4")
