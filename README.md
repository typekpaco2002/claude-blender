# claude-blender

A free Claude Code skill that builds realistic 3D scenes in **Blender 4.5** from one prompt.

**Rule 1: If the real thing exists, get it before you build anything.**

1. **Finds the real thing.** `scripts/nasa.py` searches and downloads NASA's 3D models, photos, height maps, star map and satellite pictures of the whole Earth.
2. **Builds it one thing at a time** and shows you a picture after every step.
3. **Compares its own pictures with real photos.** `scripts/compare.py` puts them side by side, and the skill may not say "done" while a difference is open.
4. **Renders** on your computer, or on a rented GPU.

`examples/moon_landing/` is a whole Moon landing as code: the real landing place, the real Sun, NASA's lunar module, 43 seconds in 8 shots. How it was built, mistakes included: https://youtu.be/isi4zKk7FhI (Max Teach AI on YouTube).

`what-if/` is a second skill in this repo: a "what if you had eyes on the back of your head" 3D cartoon short, with characters, seven places and all the code of a finished 51-second film. No image files and no video generator. See below.

`one-night/` is a third skill: you write one page in the evening, Claude builds a 3D film while you sleep, and a second Claude that has never seen it plays the strict director after every version. Our night made the film below, the whole code is in there. See below.

`blocky-short/` is a fourth skill: a blocky toy-people short, the style that fills the Shorts feed, with your own town and your own characters. One Claude builds the people, a second one the street, and a third one that has never seen the film says what is wrong. See below.

![Don't wake the street, an 89-second film, only code](blocky-short/example/film.jpg)

![Camera seven, a film made in one night, only code](one-night/example/film.jpg)

![Characters and places, all made by code](what-if/example/cast_and_places.jpg)

## Install
1. You need [Claude Code](https://claude.com/claude-code) (**needs a paid Claude plan**), [Blender 4.5 LTS](https://www.blender.org/download/) (free), Python 3.10+, `ffmpeg` and Pillow (`pip install pillow`).
2. In your project folder:
   ```bash
   git clone https://github.com/typekpaco2002/claude-blender .claude/skills/claude-blender
   ```
3. Start Claude Code there and tell it what you want to see, for example:
   > Use the claude-blender skill. I want to see Voyager 1 flying past the rings of Saturn.

It works best when you look at its pictures and tell it what is wrong.

### The what-if cartoon skill
Copy its folder next to the main skill, so Claude Code finds it by its name:
```bash
cp -r .claude/skills/claude-blender/what-if .claude/skills/what-if
```
Then tell it your idea, for example:
> Use the what-if skill. What if you had a frog's tongue?

It needs an NVIDIA RTX card (about 3 seconds per frame on an RTX 3080). You bring the voice, the music and the sound effects.

### The one-night skill
```bash
cp -r .claude/skills/claude-blender/one-night .claude/skills/one-night
```
Then tell it your story, for example:
> Use the one-night skill. A lighthouse keeper finds out that somebody else is turning the light. I want to start it tonight and stop at 7:00.

It builds the actors and the film, sends in a new director after every fix, and in the morning a blind test picks the best version. Our night was 12 Claude runs, from 2:00 to 8:14, and $63 at API prices, so it eats a lot of a paid plan. Start with one round.

### The blocky-short skill
```bash
cp -r .claude/skills/claude-blender/blocky-short .claude/skills/blocky-short
```
Then finish one sentence, for example:
> Use the blocky-short skill. In my town, nobody is allowed to open the red door.

It writes the one-page story with you, times your voice, builds the people and the street at the same time and then the film, for 16:9 and 9:16 from one file. The whole example film is in there as code (the voice isn't). You need an NVIDIA RTX card and a paid Claude plan. Our night was 12 Claude runs and about $66 at API prices, so on a small plan start with one critic and one fix.

## Weak PC? Rent a RunPod RTX 4090 GPU
If your computer has no fast graphics card, rendering crawls. You can copy your `scene.blend` to a rented **RunPod RTX 4090** pod ($0.89/hour when we used it, billed while the pod runs) and render there headless. Use the same Blender series (4.5) on the pod as on your PC.

What we measured on our first, simpler Apollo 11 scene (Eevee, 1920x1080, 150 frames = 5 seconds):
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

## Real costs (our first film)
- **Blender 4.5 LTS:** $0 (free & open source).
- **Claude Code:** needs a paid Claude plan (Pro or Max). Our run took 17 minutes from prompt to finished .blend file.
- **RunPod RTX 4090 (optional):** all pod time for the test and the full render, including setup, was 41.75 min = $0.62.

## Licence & attribution
- MIT Licence (see `LICENSE`). It covers the code. NASA's files are downloaded from NASA and have their own credits (`credits.json`).
- Made by Max Teach AI. **Not affiliated with Anthropic.** **Not affiliated with NASA, RunPod or the Blender Foundation.**
