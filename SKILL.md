---
name: claude-blender
description: Build and render cinematic 3D documentary animations in Blender (4.2-4.5 LTS, Eevee Next) from a single prompt using Python scene scripts, procedural crater terrain, warm documentary lighting, smooth camera rigs, visual QC contact sheets, and optional RunPod RTX 4090 cloud GPU rendering. Use when the user asks for a 3D Blender animation, cinematic documentary 3D scene, or procedural Blender Python animation with Claude Code.
---

# claude-blender

Create a cinematic 20-30 second 3D documentary animation in Blender purely from Python code:
1. Claude designs a shot-by-shot scene script (`scene.py`) importing the bundled helpers in `scripts/`.
2. Running `blender --python scene.py` opens the Blender GUI window with the entire 3D scene, animation, lighting, and cameras built so you can inspect it live.
3. Running `blender -b scene.blend -a` renders the animation headless (locally in Eevee, or on a rented RunPod RTX 4090 GPU when your PC is weak).
4. Claude renders key preview stills and a contact sheet (`scripts/sheet.py`), inspects every shot for clipping, z-fighting, dark/empty frames, or readability issues, fixes the script, and renders the final 16:9 (`1920x1080`) and optional 9:16 (`1080x1920`) camera passes at 30 fps.

Read `reference/style.md` before writing `scene.py`.

## What the user needs
- Claude Code (requires a paid Claude plan).
- Blender 4.2-4.5 LTS (free, open source; scripts target Blender 4.5 Eevee Next).
- Python 3.10+, `ffmpeg` / `ffprobe` on PATH, and `pillow` (`pip install pillow`) for contact sheets.
- Optional: a RunPod account to rent an RTX 4090 GPU pod if local rendering is slow.

## Core Blender Commands
- **Open live in the Blender window** (builds the scene interactively and saves `scene.blend`):
  ```bash
  blender --python scene.py
  ```
- **Build headless and save `scene.blend`:**
  ```bash
  blender -b --python scene.py
  ```
- **Render headless from `scene.blend`:**
  ```bash
  blender -b scene.blend -a
  ```
- **Render a 5-second test slice (frames 1-150 at 30 fps):**
  ```bash
  blender -b scene.blend -s 1 -e 150 -a
  ```

## Shipped Helpers (`scripts/`)
Import them directly inside `scene.py` by adding the skill's `scripts/` directory to `sys.path`:

- **`scripts/lighting.py`** — Warm documentary lighting & Eevee Next setup:
  - `configure_eevee(scene, width=1920, height=1080, fps=30, samples=32)` — configures `BLENDER_EEVEE_NEXT`, AgX color management (`Medium High Contrast`), raytracing/shadows, and subtle compositor `FOG_GLOW` bloom.
  - `setup_documentary_rig(scene, key_color=(1.0, 0.52, 0.34), key_energy=5.5, rim_color=(1.0, 0.92, 0.80), world_color=(0.008, 0.012, 0.028), add_fog=True)` — builds the low coral/amber sun key light (`#D97757`-inspired), cream rim highlight, subtle cool blue-black fill, deep blue-black space/shadow world, and light atmospheric haze volume (optional, tuned so frames stay bright and crisp, never muddy).
  - `add_starfield(count=500, radius=240.0)` — clean star dome for space/lunar scenes.
- **`scripts/terrain.py`** — Procedural crater terrain with safe surface queries:
  - `create_crater_terrain(name="LunarTerrain", size=140.0, subdivisions=140, seed=42, clear_center=(0.0, 0.0), clear_radius=9.0)` — generates a cratered terrain mesh with realistic raised rims, rolling lunar hills, subtle regolith micro-bump shader, and a guaranteed flat/clear landing zone around `clear_center`. Returns `(obj, height_fn)`.
  - `scatter_boulders(height_fn, area_x=(-38, 38), area_y=(-38, 38), avoid_zones=[(0.0, 0.0, 10.0)], count=65, seed=7)` — scatters crisp angular boulders seated cleanly on `height_fn(x, y)` with zero floating or landing-zone clipping.
- **`scripts/camera.py`** — Smooth documentary camera moves & multi-shot switching:
  - `create_camera(name, lens=38.0)` — creates a camera with clean clip range (`0.1` to `1000.0`).
  - `animate_push_in(cam, target_pos, start_pos, end_pos, f_start, f_end, ease="SINE")`
  - `animate_orbit(cam, center, radius, z_start, z_end, angle_start_deg, angle_end_deg, f_start, f_end)`
  - `animate_crane(cam, target_start, target_end, cam_start, cam_end, f_start, f_end)`
  - `bind_camera_shots(scene, shots)` — binds `[(frame, cam_obj), ...]` via timeline markers so one `.blend` renders an entire multi-shot sequence cleanly.
  - `create_vertical_pass_blend(src_blend, out_blend, width=1080, height=1920, lens_scale=0.78)` — saves a 9:16 vertical camera pass (`scene_vertical.blend`) tuned so the hero subject stays centered and readable in vertical framing.
- **`scripts/render.py`** — CLI runner for build, preview stills, 5 s slice benchmark, full render, and MP4 encoding with ffmpeg.
- **`scripts/sheet.py`** — Builds a labelled contact sheet JPG from rendered PNG frames or an MP4 for rapid 2x visual inspection.

## Workflow

### 1. Design the Scene (`scene.py`)
Plan a clear 20-30 second (600-900 frames at 30 fps) cinematic documentary arc with 4-6 distinct shots:
- Every hero model is built cleanly from beveled procedural primitives with readable silhouettes and clean satin/metallic/emissive materials.
- Never include human faces, copyrighted logos, or real mission patches/insignia.
- Always query `height_fn(x, y)` when placing or landing objects so feet/pads touch the surface with zero ground clipping.
- Keep lighting readable in 1 second: warm coral/amber directional key light, cream edge highlights, deep blue-black shadows, and glowing emissive accents (beacons, thruster glow, cockpit/instrument lights).
- Save both `scene.blend` (16:9 `1920x1080`, 30 fps) and `scene_vertical.blend` (9:16 `1080x1920`, 30 fps) at the end of `scene.py`.

### 2. Build & Render Quick Keyframe Stills First
Before rendering all 600-900 frames, build `scene.blend` and render 8-12 evenly spaced preview frames:
```bash
python -X utf8 .claude/skills/claude-blender/scripts/render.py preview scene.py --frames 1,90,180,270,360,450,540,630,720,750 --out out/preview
python -X utf8 .claude/skills/claude-blender/scripts/sheet.py out/preview out/preview_sheet.jpg
```
Open `out/preview_sheet.jpg` and inspect every single frame:
- Is the hero subject bright, well-lit, and readable in 1 second?
- Is there any black frame, empty sky frame, z-fighting, or object clipping through terrain?
- Does the camera smoothly frame each story beat without clipping into geometry?

Fix any flaw in `scene.py` and re-run preview until every frame passes cleanly.

### 3. Benchmark a 5-Second Slice Before Full Render
Render frames 1-150 (5 seconds at 30 fps) and measure the wall-clock time:
```bash
python -X utf8 .claude/skills/claude-blender/scripts/render.py render scene.blend --start 1 --end 150 --out out/slice_5s
```
Multiply that time by (total frames / 150) to estimate the full render. On our Apollo 11 scene, 5 s took 149.6 s on an RTX 3080 and 148.0 s on a rented RunPod RTX 4090: per process, Eevee is limited by scene preparation more than by the GPU. If the estimate is too long or the PC has no dedicated GPU, render on a rented GPU pod and split the frame range across 3-4 Blender processes (`-s/-e` ranges), which is where a many-core pod wins.

### 4. Full Render (16:9 + 9:16) & MP4 Assembly
Render the full frame range headless and encode cleanly to H.264 MP4 at 30 fps:
```bash
python -X utf8 .claude/skills/claude-blender/scripts/render.py render scene.blend --out out/frames_16x9 --mp4 out/scene_16x9.mp4
python -X utf8 .claude/skills/claude-blender/scripts/render.py render scene_vertical.blend --out out/frames_9x16 --mp4 out/scene_9x16.mp4
python -X utf8 .claude/skills/claude-blender/scripts/sheet.py out/scene_16x9.mp4 out/final_sheet_16x9.jpg --step 2
```
Check `out/final_sheet_16x9.jpg` and verify zero flicker, zero z-fighting, zero ground clipping, and zero black frames.

## Blender 4.5 LTS Gotchas (Avoid These Bugs)
- Render engine identifier is `"BLENDER_EEVEE_NEXT"` (not `"BLENDER_EEVEE"`).
- Eevee Next removed `scene.eevee.use_bloom`: use the Compositor `CompositorNodeGlare` with `glare_type = 'FOG_GLOW'`.
- Mesh `use_auto_smooth` was removed in Blender 4.1+: use smooth shading with weighted normals or `EdgeSplit` / bevel modifiers instead.
- On `Principled BSDF`, emission uses `"Emission Color"` and `"Emission Strength"` (not `"Emission"`), and specular uses `"Specular IOR Level"`.
- For smooth camera/object animation, set keyframe interpolation explicitly (`BEZIER` or `LINEAR` as appropriate) and never leave overlapping coplanar faces (offset decals/panels by at least `0.005 m` to prevent z-fighting).

## Honest Limits
- Claude Code requires a paid Claude plan.
- Procedural Python models excel at spacecraft, vehicles, architecture, terrain, maps, and clean documentary visuals — not photorealistic human faces or organic character sculpting.
- Eevee Next on a weak laptop or integrated GPU can still take minutes for a 25-second 1080p render with volumetrics; renting a RunPod GPU pod solves this for cents per render.
