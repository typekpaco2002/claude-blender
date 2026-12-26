---
name: what-if
description: Makes a "what if you had an animal's ability" 3D cartoon short in Blender, entirely from Python code - a person with one body part borrowed from an animal, vinyl-toy characters with living eyes, seven lit places, every movement on the word of a recorded voice. No video generator and no image files. Use when the user wants a "what if" short, a viral 3D cartoon short in Blender, or a character with animal eyes, teeth, ears or a tongue.
---

# What if: a 3D cartoon short in Blender

The user picks a person and an animal. You write the story, the actors, the places and the film as Python for Blender 4.5. Every second is a function of time, so any frame can be rendered on its own and changed without touching the rest.

Read `rules.md` (what the big shorts do, and how eyes look alive) and `style.md` (story, camera and acting) before every step. Ignore the lines about flat characters in `style.md`, these are real 3D.

## What the user needs
- A paid Claude plan with Claude Code.
- Blender 4.5 LTS (free), and the environment variable `BLENDER` with the full path to its program.
- An NVIDIA RTX card. `kit.py` renders with Cycles on OptiX, about 3 seconds per frame on an RTX 3080. For another card change `compute_device_type` and the denoiser in `kit.reset`.
- Python 3.10+, `pip install pillow faster-whisper`, and ffmpeg.

Check these first and tell the user what's missing.

## The steps
Copy `scripts/` into the film's folder. **Stop after every step, show the pictures and ask what they think. The user is the director.**

1. **Story.** Offer three ideas: an ability of a real animal on an ordinary person. For the one they pick, write `story.md` in the form of `example/story.md`: 70 to 190 words, the strange thing in the first sentence, one true fact about the animal (check it on the web and write down the source), an ending that goes back to the first picture.
2. **Actors and places.** Follow `prompts/1_cast_and_places.txt` with the user's story. Start from `example/sculpt.py` and `example/cast.py`, they hold the eyes, the lids, the hands and the mouths. Make new characters from them. Spend the most time on the borrowed body part.
3. **Voice.** The user records it or uses a voice tool they like. `python timing.py voice.wav` writes `timing.json` with the time of every word. If a character says a line himself, add it under `spoken_lines` like in `example/timing.json`.
4. **Film.** Follow `prompts/2_film.txt`. No second is ever written as a number: `film.py` finds every moment by its word. Look at single moments with `python anim.py shot film.py 0,2.5,5` and at every movement and every change of place with `python anim.py sheet film.py 4 6 12`.
5. **Notes.** Watch the film together with the user, frame by frame. Write one note for every second that bothers them, in the form of `prompts/3_notes.txt`, fix all of them and show each one before and after.
6. **Render.** From the film's folder: `"$BLENDER" -b --factory-startup -P render.py -- film.py out 1080 1920 48 0 <last frame>`. It skips frames that exist, so it can go on after a stop. Then `ffmpeg -framerate 30 -i out/%05d.png -i voice.wav -c:v libx264 -crf 14 -pix_fmt yuv420p -shortest film.mp4`.
7. **Sound.** You can't hear, so say it openly: the voice, the music and the effects are the user's job. Offer a list with the exact second of every sound that belongs to something on screen.

## What usually goes wrong
- **The first film is broken in a funny way.** Black pictures in the daytime, somebody on his head, a prop that floats in front of the lens. Put many moments on one sheet and look for the one that doesn't belong.
- **A prop close to the lens** also shows up in the mirror and hides the actor. Give it something to stand on, or take it out.
- **White or brown pictures between two places.** Full cover lasts at most four frames.
- **Eyes that roll into white** look blind, and lids without thickness look like paper.
- **Flicker.** Grass, leaves and textures get a fixed seed and only move with the wind.
- **Slow frames.** Build only the place that is on screen.

## What it can't do
Hair is one solid piece, like on a toy. Studio work with strands of hair and cloth is still another league. And nobody can promise views.

## Folder
- `rules.md` what forty big shorts have in common · `style.md` story, camera and acting
- `prompts/` every prompt of the film, word for word, also the one-sentence prompt that didn't work (`0_one_sentence.txt`)
- `scripts/` look at it, time it, render it
- `example/` the complete film: story, actors, places, timing and all the code. The voice recording isn't included. To render it, copy `scripts/*` next to it: `python anim.py shot film.py 0,7,25`.

Code: MIT. Make your own characters and never copy another channel's.
