---
name: claude-blender
description: Build and render realistic, cinematic 3D scenes in Blender 4.5 from one prompt, all in Python. Gets the real thing first (NASA 3D models, photos, height maps, star maps, satellite pictures), builds in small steps and shows a picture after every step, compares its own pictures with real photos before it may say "done", then renders. Use when the user asks for a 3D Blender animation, a space, history, nature or documentary scene, or wants an existing Blender scene to look more real.
---

# claude-blender

For a "what if" 3D cartoon short with toy-like characters, stop here and follow `what-if/SKILL.md` instead.

## Rule 1

**If the real thing exists, get it before you build anything.**

A model somebody measured, a height map, a photo, a sky chart: all of them beat what you remember. Our first Moon landing was built from memory. A viewer who knows 3D saw it at once: the Earth was a sphere with noise on it, the stars were square tiles, the ground had one point every 2 metres, and the engine had a flame it never had. Every one of these exists for free as a real file. Shapes made of code are for things that don't exist.

## The four steps

Copy this list into your plan and tick it off. Don't skip a step because the scene "looks good already".

### 1. Find the real thing
Write down everything that will be in the picture, and next to it the real source. Then get the files.

```bash
S=.claude/skills/claude-blender/scripts
python $S/nasa.py list                                  # what the catalogue has
python $S/nasa.py get moon-landing --out real           # sets and single files
python $S/nasa.py model voyager --get 3 --out real      # search NASA's free 3D models
python $S/nasa.py photos "saturn rings voyager" --get 6 --out real
python $S/nasa.py earth 2026-07-20 --out real           # the whole Earth on that day
```
- Get at least **3 real photos** of the subject for step 3, in the light you want to have. No photo, no judgement.
- Not space? Look for the same things elsewhere: openly licensed models, museum scans, national height maps, photos in the public domain. Read the licence every time. `credits.json` keeps the credit of every NASA file.
- Write down the facts that decide the light: where the Sun stood, what colour it was, whether there was air. No air means black shadows, no haze and no soft edge on the horizon.
- Tell the user what you found, what you could not find, and what you will therefore have to make up.

### 2. Build it, one thing at a time
Order: the ground, the light, the subject, its materials, the camera, the movement, then dust and air. **After each one, render one small picture (40 %, 32 samples, seconds), open it, look at it, show it to the user.** Never build three things and look once.

- **Ground:** put the real heights in, and add detail in layers down to what the camera can see. A camera 2 m above the ground needs a point every 2 to 5 cm near it. Coarse far away, fine up close, in separate sheets.
- **Contact:** measure, don't guess. Cast a ray down at every foot, wheel or leg and compare it with the ground. If you change the ground, measure again. Ours sank by 48 cm because the ground had moved twice after the measuring.
- **Materials:** what a stranger notices first is a surface that is too clean. Foil has creases, metal has panels that are not quite flat, stones are half buried.
- **Camera:** real lenses (24 to 85 mm), somewhere a person or a camera could be. Slow. A tiny shake when an engine runs.

Helpers when there is nothing real to download: `scripts/terrain.py`, `scripts/lighting.py`, `scripts/camera.py` (see below). `examples/moon_landing/kit.py` has the realistic ones: ground from a height map, noise in octaves, craters, half-buried stones, creased foil, panels, dust that shoots away flat, star map, the Earth with air.

### 3. Compare it with real photos
**You are not allowed to say that it's done before this passes.**

```bash
python $S/compare.py add foot --real real/photos/as11-40-5917.jpg --ours out/f_0060.png
python $S/compare.py wrong foot "our foil is smooth like a salad bowl, the real one is wrinkled"
#   ... fix it, render again, add the new picture under the same name ...
python $S/compare.py ok foot "creased foil, black shadow, grit on the rim: only the footprints are missing"
python $S/compare.py check        # fails while a point is open or there are fewer than 3
```
- Same subject, same size, light from the same side. Turn your camera until it matches the photo.
- Open the sheet and write what a **stranger** would see at once, not what you know you built. If you can start a fresh subagent, let it judge: it gets only the sheet and the question "which side is the photo, and what gave it away?"
- Fix the biggest difference first: shape, then light, then surface, then detail.
- Expect 5 to 15 rounds for a good film. One round is what made our first film look cheap.

### 4. Render
1. Render 3 to 5 seconds of the hardest shot at full size. Look for flicker, noise and jumps, and measure seconds per frame.
2. Tell the user how long the whole film will take and what is still made up.
3. Render to PNG frames, so that a stopped render goes on where it ended, then make the MP4 with ffmpeg.

## The example: a whole Moon landing
`examples/moon_landing/` is the complete film from our video as code: the real landing place, the real Sun, NASA's lunar module, 43 seconds in 8 shots. Read `kit.py` and `film.py` before you write a scene of your own; most of what you need is in there. How to run it: `examples/moon_landing/README.md`.

## What the user needs
- Claude Code (needs a paid Claude plan) and Blender 4.5 LTS (free).
- Python 3.10+, `ffmpeg`, `pip install pillow`. The Moon example also needs `pip install numpy opencv-python tifffile imagecodecs`.
- **Cycles** (used by the example) looks real and wants a graphics card. **Eevee** is faster and simpler. On a weak computer rent a GPU by the hour, or render at 50 % first.

## Helpers (`scripts/`)
- `nasa.py`: search and download NASA's models, photos and maps (standard library only).
- `compare.py`: real photo next to our picture, with a list that has to be closed.
- `render.py`: `build | preview | render` for a `scene.py`. `sheet.py`: contact sheet of frames or of an MP4.
- For drawn or invented worlds, Eevee: `lighting.py` (`configure_eevee`, `setup_documentary_rig`, `add_starfield`), `terrain.py` (`create_crater_terrain`, `scatter_boulders`, both with a `height_fn(x, y)`), `camera.py` (`create_camera`, `animate_push_in`, `animate_orbit`, `animate_crane`, `bind_camera_shots`, `create_vertical_pass_blend`). Their look is described in `reference/style.md`.

```bash
blender --python scene.py          # open the scene in the Blender window
blender -b scene.blend -a          # render without a window
```

## What we got wrong, so you don't have to
- **Flames:** the lunar module burned fuel whose flame is almost invisible in a vacuum. Only the inside of the engine glows. Look up what the real one looked like before you add fire, smoke or light.
- **Dust without air** flies away flat along the ground and falls down at once when the engine stops. It makes no clouds and no curtains.
- **Stars:** in a daylight photo from the Moon there are none, the ground is too bright. If you want them for the look, use the real star map, keep it dim, and say so.
- **The Earth** from the Moon is a small, very bright, sharp ball: clouds from a satellite, a thin blue edge, a black night side.
- **Glow, haze, warm light and grain** hide a weak scene for a moment. Take them out and compare again.
- Blender 4.5: Eevee is `"BLENDER_EEVEE_NEXT"`; bloom is a Glare node in the compositor; `use_auto_smooth` is gone; Principled uses `"Emission Color"`, `"Emission Strength"` and `"Specular IOR Level"`; keep decals 5 mm off the surface; put a key on every frame when motion blur is on.

## Honest limits
- Machines, places, planets and buildings work well. People, animals and faces don't.
- A real model from an archive can be low in detail. The Moon example improves NASA's with creased foil and panels. Two surfaces gave it away in our own renders until they were put next to a photo: plates laid out like bricks (real ones are tall, narrow and in straight rows, with rivets along the seams) and foil made only of flat facets (it reads as camouflage; add soft folds with sharp creases). Look at the materials of an imported model one by one: a part with no match in your list stays plain white.
- The example is close to the photos, not equal to them. There are no footprints and no astronauts.
