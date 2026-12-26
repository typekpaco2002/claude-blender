"""Turn a recorded voice into the timing file the film is built on.
  python timing.py voice.wav                 -> timing.json (total length, start and end of every word)
  python timing.py voice.wav --rhubarb PATH  -> also the mouth shapes of the whole recording (free tool: github.com/DanielSWolf/rhubarb-lip-sync)
needs: pip install faster-whisper"""
import json, subprocess, sys, wave
from faster_whisper import WhisperModel
v = sys.argv[1]; rh = sys.argv[sys.argv.index("--rhubarb") + 1] if "--rhubarb" in sys.argv else None
seg, info = WhisperModel("small.en", device="cpu", compute_type="int8").transcribe(v, word_timestamps=True, language="en")
W = [[round(w.start, 2), round(w.end, 2), w.word.strip()] for s in seg for w in s.words]; out = dict(length=round(info.duration + .25, 2), words=W)
if rh:
    subprocess.run([rh, "-q", "-f", "json", "--extendedShapes", "GHX", "-o", "_mouth.json", v], check=True)
    out["mouth"] = [[c["start"], c["value"]] for c in json.load(open("_mouth.json"))["mouthCues"]]
json.dump(out, open("timing.json", "w", encoding="utf-8"), ensure_ascii=False); print("timing.json:", len(W), "words,", out["length"], "s"); print(" ".join(f"{w}@{a}" for a, _, w in W))
