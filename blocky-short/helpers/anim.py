"""Look at and export a 3D film written as Blender code. film.py must define setup(w, h) which builds everything once, and at(t) which poses everything for second t.
  python anim.py shot   film.py 0,2.5,5            PNGs of those seconds in frames/ (half size, quick)
  python anim.py sheet  film.py 4 6 12             12 moments between 4 s and 6 s on one picture (check movement with this)
  options: --size 1920x1080  --pct 50  --spp 24    use --pct 100 --spp 64 to check the final quality"""
import os, subprocess, sys
from pathlib import Path
a = sys.argv[1:]; opt = {"--size": "1920x1080", "--pct": "", "--spp": "24"}
for k in list(opt):
    if k in a: i = a.index(k); opt[k] = a[i + 1]; del a[i:i + 2]
if len(a) < 3 or a[0] not in ("shot", "sheet"): raise SystemExit(__doc__)
kind, film = a[0], a[1]; assert Path(film).exists() and Path(film).suffix == ".py", film
ts = [float(x) for x in a[2].split(",")] if kind == "shot" else [float(a[2]) + (float(a[3]) - float(a[2])) * i / (int(a[4]) - 1) for i in range(int(a[4]))]
pct = opt["--pct"] or ("50" if kind == "shot" else "25"); out = Path("frames"); out.mkdir(exist_ok=True)
r = subprocess.run([os.environ["BLENDER"], "-b", "--factory-startup", "--python-exit-code", "1", "-P", "_inside.py", "--", film, opt["--size"], pct, opt["--spp"], ",".join(f"{t:.3f}" for t in ts), kind], capture_output=True, text=True, encoding="utf-8", errors="replace")
keep = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("film") or "Error" in l or "error" in l or "File \"" in l or l.startswith("    ")]
print("\n".join(l for l in keep if "Draco" not in l)[-3500:])
if r.returncode: raise SystemExit("Blender stopped with an error, see above")
fs = [out / f"{Path(film).stem}_{t:06.2f}s.png" for t in ts] if kind == "shot" else [out / f"_{Path(film).stem}_{i:02d}.png" for i in range(len(ts))]
if kind == "sheet":
    from PIL import Image, ImageDraw
    im = [Image.open(f).convert("RGB") for f in fs]; w, h = im[0].size; c = 4 if w > h else 6; S = Image.new("RGB", (w * c, h * -(-len(im) // c)))
    for i, (x, t) in enumerate(zip(im, ts)): ImageDraw.Draw(x).text((8, 6), f"{t:.2f}", fill="white", stroke_width=2, stroke_fill="black"); S.paste(x, (i % c * w, i // c * h))
    p = out / f"{Path(film).stem}_sheet_{ts[0]:.2f}_{ts[-1]:.2f}.png"; S.save(p); fs = [p]
print("\n".join(f.as_posix() for f in fs))
