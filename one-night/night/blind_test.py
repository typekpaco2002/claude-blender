"""Is the last film really better than the first one? Fresh Claudes get both without knowing which is newer and pick the one they would release.
Don't trust the grade from 1 to 10: our directors gave a six to five different versions. The question "which one?" gave a clear answer.

  python night/blind_test.py <film folder> [--old 1] [--new 6] [--judges 5] [--every 0.4]

Renders both films small (a picture every 0.4 s), puts them on sheets with the second and the spoken words, and asks. Needs Pillow."""
import argparse, json, os, random, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("folder"); a.add_argument("--old", type=int, default=1); a.add_argument("--new", type=int); a.add_argument("--judges", type=int, default=5); a.add_argument("--every", type=float, default=.4); a.add_argument("--model", default="claude-opus-5-6"); a.add_argument("--use-api-key", action="store_true"); a = a.parse_args()
W = Path(a.folder).resolve(); K = W / "rounds"; new = a.new or max(int(p.name) for p in K.iterdir() if p.name.isdigit()); T = W / "blind"; T.mkdir(exist_ok=True); F = ImageFont.load_default(20)
ENV = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE") and (a.use_api_key or k != "ANTHROPIC_API_KEY")}; ENV["PYTHONUTF8"] = "1"; CLAUDE = os.environ.get("CLAUDE_BIN") or shutil.which("claude")
PROMPT = """You're a film director. story.md is a short script. Two finished versions of the film exist, with the same script and the same voice: one is in the folder A, the other one in the folder B.

Look at every sheet of A and every sheet of B (sheet_01.png, sheet_02.png ... in order of time; under every picture you find the second and the words that are spoken around it). You can't hear the film, you only see pictures.

Then answer one question: only one of them gets released, and it has your name on it. Which one do you take, A or B?

End your answer with exactly this JSON on the last line, nothing after it:
{"pick": "A or B", "sure": "very | a bit | coin flip", "why": "two sentences, with seconds", "other_better": "the one thing the other version does better"}"""
def pictures(v):
    d = K / f"{v:02d}"; J = json.loads((d / "timing.json").read_text(encoding="utf-8")); ts = [i * a.every for i in range(int(J["length"] / a.every))]; [shutil.copy2(W / x, d / x) for x in ("anim.py", "_inside.py") if not (d / x).exists()]
    todo = [t for t in ts if not (d / "frames" / f"film_{t:06.2f}s.png").exists()]
    if todo: print(f"rendering {len(todo)} pictures of round {v}", flush=True); r = subprocess.run([sys.executable, "anim.py", "shot", "film.py", ",".join(f"{t:.2f}" for t in todo), "--pct", "27", "--spp", "24"], cwd=d, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace"); r.returncode and sys.exit(r.stdout + r.stderr)
    return [(t, d / "frames" / f"film_{t:06.2f}s.png") for t in ts], J["words"]
def sheets(P, d):
    fs, words = P; d.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(fs), 9):
        im = Image.new("RGB", (1536, 3 * 326), (16, 16, 16)); dr = ImageDraw.Draw(im)
        for i, (t, f) in enumerate(fs[k:k + 9]): x, y = i % 3 * 512, i // 3 * 326; im.paste(Image.open(f).convert("RGB").resize((512, 288), Image.LANCZOS), (x, y)); dr.text((x + 6, y + 292), f"{t:.1f} s   " + " ".join(w for s, e, w in words if s < t + .35 and e > t - .05), font=F, fill=(230, 230, 230))
        im.save(d / f"sheet_{k // 9 + 1:02d}.png")
def judge(n):
    m = [a.old, new]; random.shuffle(m); D = T / f"judge_{n}"; sheets(PIC[m[0]], D / "A"); sheets(PIC[m[1]], D / "B"); (D / "story.md").write_text((W / "story.md").read_text(encoding="utf-8").split("## Moments")[0], encoding="utf-8")
    r = subprocess.run([CLAUDE, "-p", "--model", a.model, "--setting-sources", "project", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence", "--allowedTools", "Read", "Glob", "--disallowedTools", "Bash", "Write", "Edit", "WebFetch", "WebSearch", "Agent", "--output-format", "json"], cwd=D, env=ENV, input=PROMPT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    q = json.loads(r.stdout); q = next(x for x in reversed(q) if x.get("type") == "result") if isinstance(q, list) else q; s = q["result"]; j = json.loads(s[s.rindex("{"):s.rindex("}") + 1]); return dict(judge=n, picked=m["AB".index(j["pick"].strip()[0])], sure=j["sure"], why=j["why"], other_better=j["other_better"])
PIC = {v: pictures(v) for v in (a.old, new)}
with ThreadPoolExecutor(min(5, a.judges)) as ex: R = list(ex.map(judge, range(1, a.judges + 1)))
(T / "result.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
for r in R: print(f"judge {r['judge']} takes round {r['picked']} ({r['sure']}): {r['why']}\n   the other one is better at: {r['other_better']}")
print(f"\nround {new} was picked by {sum(r['picked'] == new for r in R)} of {len(R)}")
