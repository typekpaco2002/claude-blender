---
name: one-night
description: Makes a short 3D film in Blender overnight, entirely from Python code - you write one page in the evening, Claude builds the actors and the film, a second Claude that has never seen it plays a strict director, the first one fixes what it found, and this repeats until your stop time. In the morning a blind test picks the best version. Use when the user wants an animated 3D short film from a story, wants Claude to work on a film overnight, or wants a blind critic loop for a Blender film.
---

# One night: a 3D film in Blender while you sleep

The user writes one page. You check that everything is there, make the timing file and start the night. The night runs by itself: actors, film, and then a new director after every fix, until the stop time.

**The idea that makes it work:** the one who made the film can't judge it, he already knows how the joke ends. So every director is a fresh Claude without any memory. It never gives only a grade. It writes the six things that hurt the film most, with the exact second, what it sees and how it should look instead.

## What the user needs
- A paid Claude plan with Claude Code. **A night uses a lot.** Ours was 12 runs, $63 at API prices. On a small plan you reach your limit long before the morning, so start with `--rounds 1`.
- Blender 4.5 LTS (free), and the environment variable `BLENDER` with the full path to its program.
- An NVIDIA RTX card (`kit.py` renders with Cycles on OptiX, about 3 seconds per frame on an RTX 3080). For another card change `compute_device_type` and the denoiser in `helpers/kit.py`.
- Python 3.10+, `pip install pillow faster-whisper`, and ffmpeg.
- A computer that doesn't go to sleep.

Check these first and tell the user what's missing.

## The evening (with the user, about an hour)
1. **The page.** Write `story.md` together in the form of `example/story.md`: 70 to 130 words that a narrator says, who and where, and the moments that have to land. One place and one actor is enough for a night. Make your own character, never one from somebody else's film.
2. **The voice.** The user records it or uses a voice tool they like. Copy `helpers/` into the film's folder, then `python timing.py voice.wav` writes `timing.json` with the time of every word. The film hangs on these words, no second is ever written as a number.
3. **The prompts.** `prompts/1_cast.txt` and `prompts/2_film.txt` are ours, word for word, about a night guard called Bob. Write the same two files for the user's story into the film's folder, with the same names. Keep the parts about the files, `python anim.py`, the seconds per frame and "look at it and be strict", and change the actor, the places and the moments. The director's prompts in `director/` fit every film.
4. **Start it.** `python night/night.py <film folder> --stop 08:00 --dry` checks everything, without `--dry` it starts. Tell the user what it may do: write files in the film's folder, look at pictures and start `anim.py`. It can't delete, use git or go on the internet. Let the user start it in their own terminal, so that it goes on when this chat is closed.

## The morning
1. `night.log` has every step with its time and cost, `notes_*.md` is what every director wrote, `rounds/` keeps the code and eight pictures of every round.
2. `python night/blind_test.py <film folder>` shows the first and the last film to five fresh Claudes, in a random order, and asks which one they would release. **Don't trust the grades.** Our directors gave a six to five different versions. In the blind test all five picked the last one.
3. Look at it together with the user, moving. Claude only sees single pictures, so a gesture that comes two seconds late is the user's job. Fix those by hand.
4. **Render:** `"$BLENDER" -b --factory-startup -P render.py -- film.py out 1920 1080 48 0 <last frame>`, it skips frames that exist. Then `ffmpeg -framerate 30 -i out/%05d.png -i voice.wav -c:v libx264 -crf 14 -pix_fmt yuv420p -shortest film.mp4`.
5. **Sound.** You can't hear, so say it openly: the voice, the music and the effects are the user's job. Offer a list with the exact second of every sound that belongs to something on screen.

## What our night looked like
2 o'clock to 8:14, 12 runs, more than 400 looks at its own pictures. The first film was there at 3:39. After that every round of director and fix took between 42 and 69 minutes. `example/night.log` has all of it.

## What usually goes wrong
- **Two bodies in one shot.** If the actor exists twice (a mirror, a screen), the two must never do different things without a reason.
- **A fix breaks the shot next to it.** That's why the fixing prompt asks to check the shot before and after.
- **It gets prettier and stiffer.** Three of our five judges liked the first Bob's acting more. Put "keep him alive" in your page if that matters to you.
- **Slow frames.** The director always wants more light and more detail. The limit of 3 seconds per frame in the prompt holds that back.

## Folder
- `prompts/` every word we typed that evening · `director/` what the second Claude gets, and what the first one gets back
- `night/` the loop and the blind test · `helpers/` materials, light, camera, pictures, timing, render
- `example/` the whole film "Camera seven" as code, with its story, timing, the notes of all five directors and the log of the night. The voice isn't included. To see it, copy `helpers/*` next to it: `python anim.py shot film.py 0,12,35`.

Code: MIT. Make your own characters and never copy another channel's.
