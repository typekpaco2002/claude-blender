---
name: blocky-short
description: Makes a 3D animated short in the blocky toy-people style that fills the Shorts feed, in Blender and entirely from Python code - the user finishes one sentence ("in my town, nobody is allowed to..."), Claude helps with the one-page story, times the voice, one Claude builds the people while a second one builds the street, then comes the film, and a third Claude that has never seen it says what is wrong. Renders 16:9 and 9:16 from the same file. Use when the user wants a Roblox-style story animation, a blocky 3D short, or a small animated town with its own characters.
---

# Blocky short: your own little town in Blender

You make a finished animated short from one page of text. Every person, house and face is made by code. No game, no video generator, no downloaded models.

**The rule that changed the most for us:** never ask for a film first. One Claude builds only the people, another one only the street, and the film comes when both are good. Our first try from a single sentence took 16 minutes and looked like a cheap game.

## What the user needs
- A paid Claude plan with Claude Code.
- Blender 4.5 LTS (free), and the environment variable `BLENDER` with the full path to its program.
- An NVIDIA RTX card (`kit.py` renders with Cycles on OptiX, about 2 seconds per frame on an RTX 3080). For another card change `compute_device_type` and the denoiser in `helpers/kit.py`.
- Python 3.10+, `pip install pillow faster-whisper`, and ffmpeg.

**First thing you do:** check these, install what's missing after asking, copy `helpers/*` into the film's folder and tell the user what's ready.

## 1. The story (together, ten minutes)
Ask for one sentence and wait for the answer: **"In my town, nobody is allowed to ... ?"** A normal place with one strange rule. Then ask who does it anyway.

Write `story.md` with the user in the form of `example/story.md`: 150 to 200 words a narrator says, who and where, and the moments that have to land. Check it against this list:
- The first picture is strange and clear with the sound off.
- The rule is said in the first ten seconds, and the viewer can guess who will break it.
- One quiet moment, longer than comfortable, right before the big one.
- The big moment turns out differently than everybody feared.
- The last picture flows into the first one.

Their own characters and their own town. If the user asks for characters or a story from somebody else's channel or game, offer an original one instead. YouTube doesn't pay for copies.

## 2. The voice, before any picture
The user records the page or uses a voice tool they like. `python timing.py voice.wav` writes `timing.json` with the start and end of every word. The film never contains a second as a number, it finds every moment by its word. So the ball hits the stairs on "boom", and a new recording only shifts the film.

## 3. The people and the street, at the same time
`prompts/1_people.txt` and `prompts/1_street.txt` are ours, word for word. Write the same two files for the user's story into the film's folder, with the same names. Keep the parts about the files, `python anim.py`, the seconds per frame, the look and "be a strict art director". Change the people, the place and the controls.

Then two Claude Code windows in the same folder, one prompt in each. `night/night.py` does it by itself. Things worth asking for:
- The main character gets the most time. He has to be somebody you love after one second.
- **Feet:** "Measure how far a foot moves while he's standing on it, and fix the walk until it's zero." Sliding feet are what makes these films look cheap.
- The thing that wakes up (our street) must look completely normal while it's asleep.

Look at the test pictures with the user before you go on. Everything that's wrong here is wrong in every shot later.

## 4. The film
`prompts/2_film.txt`, again changed for the user's story. It reads `timing.json`, builds the shots for 16:9 and 9:16 in one file and looks at its own pictures.

## 5. A critic who has never seen it
Open a new window. A Claude that made the film likes the film. `director/critic.txt` goes to a fresh one: it writes the six things that hurt the most, with the exact second and how it should look instead. `director/fix.txt` gives that list back to the first one. Do it again with a new critic every time.

**All of it over night:** `python night/night.py <film folder> --stop 08:00 --dry` checks everything, without `--dry` it runs steps 3 to 5 until the stop time. It can only write files in the film's folder and start `anim.py`. It can't delete, use git or go on the internet. Start with `--rounds 1` on a small plan. The user starts it in their own terminal, so that it goes on when this chat is closed.

## 6. Render and sound
- `"$BLENDER" -b --factory-startup -P render.py -- film.py out 1920 1080 40 0 <last frame>`, and the same with `out9 1080 1920` for the vertical one. It skips frames that exist.
- `ffmpeg -framerate 30 -i out/%05d.png -i voice.wav -c:v libx264 -crf 14 -pix_fmt yuv420p -shortest film.mp4`
- You can't hear, so say it openly: the voice, the music and the effects are the user's job. Offer a list with the exact second of every sound that belongs to something on screen.
- Look at the finished film together, moving. You only see single pictures.

## What one night really took
From 1:21 to 8:40 on our PC (RTX 3080), 12 Claude Opus 5.6 runs, about $66 at API prices. On a monthly plan it used less than a tenth of the weekly limit of the biggest one.

| Run | Time | API price |
|---|---|---|
| film from one sentence (to compare) | 16 min | $3.91 |
| people | 47 min | $6.53 |
| street, at the same time | 68 min | $8.03 |
| film | 77 min | $10.59 |
| 4 critics | 18-43 min each | $1.14-$3.79 each |
| 4 fixes | 34-47 min each | $6.27-$7.70 each |

- All four critics gave 6 out of 10, but their complaints got smaller every time: first "the truck flies into the mouth by itself", at the end "the joke needs half a second more". Read the list, not the number.
- One fix made something worse (for a while the street had no mouth). Keep a copy of every round, `night.py` does that in `rounds/`.
- On a small plan do the people, the street, the film, one critic and one fix. The first list helped the most.
- The film is 89 seconds. The final pictures (2,682 frames, 1920x1080) took about 40 minutes on a rented RTX 4090 with six Blenders at once.


## Folder
- `prompts/` every word we typed · `director/` what the critic gets and what the builder gets back
- `night/` the loop for a whole night and a blind test of two versions · `helpers/` materials, light, camera, pictures, timing, render
- `example/` the whole film "Don't wake the street" as code, with its story, timing and the critics' notes. The voice isn't included. To see it, copy `helpers/*` next to it: `python anim.py shot film.py 0,12,35`

Code: MIT. Not affiliated with Roblox, Blender or Anthropic. Make your own characters and never copy another channel's.
