"""Render frames of a film.py without a new Blender for each one. Run from the folder that holds film.py:
  blender -b --factory-startup -P render.py -- film.py <out dir> <w> <h> <spp> f0 f1 [step] [fps]   (skips frames that exist, so it can go on after a stop)"""
import sys, os, time, importlib.util
from pathlib import Path
import bpy
A = sys.argv[sys.argv.index("--") + 1:]; F, O = Path(A[0]).resolve(), Path(A[1]).resolve(); W, H, S, a, b = map(int, A[2:7]); st = int(A[7]) if len(A) > 7 else 1; fps = float(A[8]) if len(A) > 8 else 30
O.mkdir(parents=True, exist_ok=True); sys.path.insert(0, str(F.parent)); os.chdir(F.parent)
sp = importlib.util.spec_from_file_location("film", F); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); m.setup(W, H)
r = bpy.context.scene.render; c = bpy.context.scene.cycles; r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100; c.samples = S; r.image_settings.file_format = "PNG"; r.image_settings.compression = 15; t0 = time.time(); n = 0
for f in range(a, b + 1, st):
    p = O / f"{f:05d}.png"
    if p.exists(): continue
    m.at(f / fps); bpy.context.view_layer.update(); r.filepath = str(p); bpy.ops.render.render(write_still=True); n += 1
    if n % 20 == 0: print(f"film {f} {(time.time() - t0) / n:.2f} s/frame", flush=True)
print(f"film done {a}-{b}: {n} frames, {(time.time() - t0) / max(n, 1):.2f} s/frame", flush=True)
