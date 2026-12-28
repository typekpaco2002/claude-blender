import sys, time, importlib.util, os
import bpy
sys.path.insert(0, os.getcwd()); a = sys.argv[sys.argv.index("--") + 1:]; w, h = map(int, a[1].split("x")); t0 = time.time()
sp = importlib.util.spec_from_file_location("film", a[0]); film = importlib.util.module_from_spec(sp); sp.loader.exec_module(film); film.setup(w, h)
sc = bpy.context.scene; sc.render.resolution_percentage = int(a[2]); sc.cycles.samples = int(a[3]); print(f"film built in {time.time() - t0:.0f} s", flush=True)
stem = os.path.splitext(os.path.basename(a[0]))[0]
for i, t in enumerate(map(float, a[4].split(","))):
    t1 = time.time(); film.at(t); sc.render.filepath = os.path.join(os.getcwd(), "frames", f"{stem}_{t:06.2f}s.png" if a[5] == "shot" else f"_{stem}_{i:02d}.png"); bpy.ops.render.render(write_still=True); print(f"film {t:.2f} s rendered in {time.time() - t1:.1f} s", flush=True)
