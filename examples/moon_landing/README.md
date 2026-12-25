# The Eagle has landed

43 seconds, 8 shots, all of it code. The landing place, the heights, the Sun, the Earth and the ship come from NASA.

```bash
cd .claude/skills/claude-blender/examples/moon_landing
pip install numpy opencv-python tifffile imagecodecs
python ../../scripts/nasa.py get moon-landing --out real     # about 1.4 GB, once
python prepare.py                                            # cuts the maps, under a minute
python make.py preview --blender "/path/to/blender"          # one small picture of every shot
python make.py film    --blender "/path/to/blender"          # every frame, then moon_landing.mp4
```
You need Blender 4.5 LTS, `ffmpeg` and a graphics card with about 10 GB of memory for the film in full size (`--pct 50` needs less).
A stopped render goes on where it ended. The whole film took 88 minutes to render on one RTX 3080.

| file | what it does |
|---|---|
| `prepare.py` | NASA's 2 m heights + the shadows in the 0.5 m photo = a height map with a point every 0.5 m; one day of weather for the Earth |
| `kit.py` | ground, noise, craters, stones, creased foil, panels, star map, Earth, the lunar module with new surfaces |
| `film.py` | the shots, one function each. Change a camera here and run `make.py preview` |
| `orbit.py` | the first shot: the Earth comes up behind the Moon |
| `make.py` | preview and render |

**What is real:** the landing point (0.67416 N, 23.47314 E), the shape of the ground down to half a metre, the Sun 10.65° above the horizon at touchdown, where the Earth stood in the sky, the shape of the lunar module.
**What is made up:** everything on the ground smaller than half a metre, the wrinkles in the foil, the exact path of the last metres, the clouds where it was night on 20 July 2026, and the stars, which a camera would not have seen.

Files: NASA 3D Resources (lunar module) · NASA/GSFC/Arizona State University (LRO photo map and heights) · NASA's Scientific Visualization Studio (CGI Moon Kit, Deep Star Maps 2020 with data from ESA/Gaia) · NASA Earth Observatory (Blue Marble) · NASA EOSDIS GIBS (NOAA-20 VIIRS, 20 July 2026). None of them is part of this repository. NASA does not endorse this project.
