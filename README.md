# claude-blender

A free Claude Code skill that builds and renders cinematic 3D documentary animations in **Blender 4.2–4.5 LTS** (Eevee Next) directly from Python scripts — with warm directional documentary lighting, procedural crater terrain, smooth camera rigs, automated preview contact sheets, and cloud GPU rendering on RunPod when your PC is weak.

## What it does
1. **Builds the entire 3D scene in Python (`scene.py`):** procedural spacecraft/models, crater terrain with exact ground-height queries, animated lighting, and multi-shot cameras.
2. **Opens live in Blender or renders headless:**
   - `blender --python scene.py` opens the Blender window with the scene built so you can inspect and tweak it live.
   - `blender -b scene.blend -a` renders the full animation headless.
3. **Ships reusable documentary helpers (`scripts/`):**
   - `scripts/lighting.py` — warm coral/amber key light (`#D97757`-inspired), cream rim highlight, deep blue-black shadows, starfield, subtle haze, and Blender 4.5 compositor `FOG_GLOW` bloom.
   - `scripts/terrain.py` — procedural crater terrain with a clear landing zone, scattered boulders, and exact `height_fn(x, y)` queries so nothing clips through the ground.
   - `scripts/camera.py` — smooth documentary push-in, orbit, crane moves, timeline marker shot switcher, and a 9:16 vertical camera pass exporter (`scene_vertical.blend`).
   - `scripts/render.py` & `scripts/sheet.py` — CLI builder, keyframe preview renderer, 5-second slice benchmarker, MP4 encoder, and contact sheet builder for visual QC.

## Install
1. You need [Claude Code](https://claude.com/claude-code) (**Claude Code needs a paid Claude plan**), [Blender 4.5 LTS](https://www.blender.org/download/) (free), Python 3.10+, `ffmpeg`/`ffprobe`, and Pillow (`pip install pillow`).
2. Clone this skill into your project folder:
   ```bash
   git clone https://github.com/typekpaco2002/claude-blender .claude/skills/claude-blender
   ```
3. Run Claude Code in that folder with one prompt, for example:
   > Use the claude-blender skill to build a 25-second cinematic 3D documentary scene of the Apollo 11 lunar landing in Blender.

## Weak PC? Rent a RunPod RTX 4090 GPU
If your laptop or desktop has no fast dedicated GPU, Eevee renders crawl. You can copy your `scene.blend` to a rented **RunPod RTX 4090** pod ($0.89/hour when we used it, billed while the pod runs) and render there headless. Use the same Blender series (4.5) on the pod as on your PC.

What we measured on our Apollo 11 scene (Eevee, 1920x1080, 150 frames = 5 seconds):
- PC with an RTX 3080: 149.6 s
- RunPod RTX 4090: 148.0 s

So for this scene one 4090 was not faster than a 3080: Eevee spends most of each frame preparing the scene, not drawing it. The pod's real win was 48 CPU cores, so we ran 4 Blender processes at once on different frame ranges:
```bash
# On the pod: split the frames across processes, then join with ffmpeg
blender -b scene.blend -o //out16/f_#### -F PNG -s 1 -e 375 -a &
blender -b scene.blend -o //out16/f_#### -F PNG -s 376 -e 750 -a &
blender -b scene_vertical.blend -o //out9/f_#### -F PNG -s 1 -e 375 -a &
blender -b scene_vertical.blend -o //out9/f_#### -F PNG -s 376 -e 750 -a &
wait
ffmpeg -framerate 30 -i out16/f_%04d.png -c:v libx264 -crf 14 -pix_fmt yuv420p scene_16x9.mp4
```
That rendered 25 s in 16:9 plus 25 s in 9:16 (1,500 frames) in 14 min 43 s.

## Real costs (our run)
- **Blender 4.5 LTS:** $0 (free & open source).
- **Claude Code:** needs a paid Claude plan (Pro or Max). Our run took 17 minutes from prompt to finished .blend file.
- **RunPod RTX 4090 (optional):** all pod time for the test and the full render, including setup, was 41.75 min = $0.62.

## Licence & attribution
- MIT Licence (see `LICENSE`).
- Made by Max Teach AI. **Not affiliated with Anthropic.** **Not affiliated with RunPod or the Blender Foundation.**
