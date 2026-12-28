"""One night: the people and the street at the same time, by two Claudes -> film -> (a critic who has never seen it -> fix) again and again until your stop time.
Every step is a fresh Claude Code run without a memory of the one before. That is the whole trick: the critic doesn't know how the story ends.

  python night/night.py <film folder> --stop 08:00 [--rounds 8] [--model claude-opus-5-6] [--dry]

The film folder holds story.md and timing.json (helpers/timing.py makes it from your voice). The helpers are copied in by themselves.
A run may only write files, look at pictures and start `python anim.py`. It can't delete, use git or go on the internet.
It goes on after a stop: a step that has a report in runs/ isn't done twice."""
import argparse, json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("folder"); a.add_argument("--stop", default="08:00"); a.add_argument("--rounds", type=int, default=8, help="how many critics at most"); a.add_argument("--model", default="claude-opus-5-6"); a.add_argument("--use-api-key", action="store_true", help="bill ANTHROPIC_API_KEY instead of your Claude plan"); a.add_argument("--dry", action="store_true", help="only check that everything is there"); a = a.parse_args()
W = Path(a.folder).resolve(); RUNS = W / "runs"; KEEP = W / "rounds"; PY = Path(sys.executable).stem.split(".")[0].rstrip("0123456789") or "python"; PY = PY if shutil.which(PY) else "python"
CLAUDE = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or next((str(x) for x in (Path.home() / ".local/bin/claude.exe", Path.home() / ".local/bin/claude") if x.exists()), None); BL = os.environ.get("BLENDER")
missing = [m for m, ok in ((f"{W / 'story.md'} (your one page)", (W / "story.md").exists()), (f"{W / 'timing.json'} (python timing.py voice.wav)", (W / "timing.json").exists()), ("the program claude (Claude Code), or CLAUDE_BIN with its full path", CLAUDE), ("the environment variable BLENDER with the full path to Blender 4.5", BL and Path(BL).exists())) if not ok]
if missing: raise SystemExit("Missing:\n- " + "\n- ".join(missing))
for f in (HERE / "helpers").glob("*.py"):
    if not (W / f.name).exists(): shutil.copy2(f, W / f.name)
RUNS.mkdir(exist_ok=True); KEEP.mkdir(exist_ok=True); now = datetime.now(); STOP = now.replace(hour=int(a.stop[:2]), minute=int(a.stop[3:]), second=0, microsecond=0); STOP += timedelta(days=STOP < now)
ENV = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE") and (a.use_api_key or k != "ANTHROPIC_API_KEY")}; ENV["PYTHONUTF8"] = "1"

def say(s):
    print(s, flush=True)
    with open(W / "night.log", "a", encoding="utf-8") as f: f.write(f"{datetime.now():%H:%M:%S} {s}\n")

def run(name, prompt):
    """one fresh Claude Code run in the film folder; what it did ends up in runs/<name>/"""
    out = RUNS / name
    if (out / "report.json").exists() and json.loads((out / "report.json").read_text(encoding="utf-8")).get("result") == "success": return True
    out.mkdir(exist_ok=True); say(f"start {name}"); t0 = time.time(); res = {}; looks = edits = 0
    cmd = [CLAUDE, "-p", "--model", a.model, "--setting-sources", "project", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence", "--permission-mode", "acceptEdits",
           "--allowedTools", "Read", "Write", "Edit", "Glob", "Grep", f"Bash({PY} anim.py:*)", "Bash(ls:*)", "Bash(cat:*)", "Bash(mkdir:*)", "Bash(head:*)", "Bash(grep:*)",
           "--disallowedTools", "WebFetch", "WebSearch", "Agent", "Bash(rm:*)", "Bash(git:*)", "Bash(curl:*)", "--verbose", "--output-format", "stream-json"]
    p = subprocess.Popen(cmd, cwd=W, env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace"); p.stdin.write(prompt.replace("`python anim.py", f"`{PY} anim.py")); p.stdin.close()
    with open(out / "log.txt", "w", encoding="utf-8") as lf:
        for raw in p.stdout:
            t = time.time() - t0
            try: ev = json.loads(raw)
            except ValueError: lf.write(f"[{t:.0f}] {raw.strip()[:300]}\n"); continue
            for b in (ev.get("message") or {}).get("content") or [] if ev.get("type") == "assistant" else []:
                if b.get("type") == "text" and b["text"].strip(): lf.write(f"[{t:.0f}] CLAUDE: {b['text'].strip()}\n")
                if b.get("type") == "tool_use":
                    i = b["input"]; arg = str(i.get("command") or i.get("file_path") or i.get("pattern") or ""); looks += b["name"] == "Read" and arg.lower().endswith((".png", ".jpg")); edits += b["name"] in ("Edit", "Write"); lf.write(f"[{t:.0f}] {b['name']}: {arg[:220]}\n")
            lf.flush(); res = ev if ev.get("type") == "result" else res
    p.wait(); usd = res.get("total_cost_usd") or 0
    (out / "report.json").write_text(json.dumps(dict(name=name, model=a.model, minutes=round((time.time() - t0) / 60, 1), result=res.get("subtype"), looked_at_pictures=looks, edits=edits, usd_at_api_prices=round(usd, 2), said=str(res.get("result")), prompt=prompt), indent=1, ensure_ascii=False), encoding="utf-8")
    say(f"end   {name}: {(time.time() - t0) / 60:.0f} min, {res.get('subtype')}, looked {looks}x, {edits} edits, ${usd:.2f} at API prices"); return res.get("subtype") == "success"

def keep(n):
    """the code and eight pictures of this round, so that you can see in the morning what changed"""
    d = KEEP / f"{n:02d}"; d.mkdir(exist_ok=True); [shutil.copy2(x, d / x.name) for x in (*W.glob("*.py"), W / "timing.json")]; L = json.loads((W / "timing.json").read_text(encoding="utf-8"))["length"]
    r = subprocess.run([sys.executable, "anim.py", "shot", "film.py", ",".join(f"{L * i / 8:.2f}" for i in range(8))], cwd=W, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace"); fs = [W / x for x in r.stdout.split() if x.endswith(".png")]
    [shutil.copy2(x, d / x.name) for x in fs if x.exists()]; say(f"kept  rounds/{n:02d}: {len(fs)} pictures")

def text(f): return (HERE / f).read_text(encoding="utf-8").strip() if not (W / Path(f).name).exists() else (W / Path(f).name).read_text(encoding="utf-8").strip()          # a prompt with the same name in the film folder wins
need = {f: text(f) for f in ("prompts/1_people.txt", "prompts/1_street.txt", "prompts/2_film.txt", "director/critic.txt", "director/fix.txt")}
say(f"the night begins, stop at {STOP:%d.%m. %H:%M}, at most {a.rounds} critics, {a.model}")
if a.dry: raise SystemExit("Everything is there. Start it without --dry.")
with ThreadPoolExecutor(2) as ex: ok = list(ex.map(lambda k: run(f"01_{k}", need[f"prompts/1_{k}.txt"]), ("people", "street")))      # two builders at once, each has its own file
if not all(ok): raise SystemExit("the people or the street failed, see log.txt in runs/01_people and runs/01_street")
if not run("02_film", need["prompts/2_film.txt"]): raise SystemExit("the film failed, see runs/02_film/log.txt")
keep(1); n = 2
while datetime.now() < STOP and n < a.rounds + 2:                    # a round that has started is always finished
    notes = f"notes_{n}.md"
    if not run(f"{2 * n - 1:02d}_critic", need["director/critic.txt"].replace("{notes}", notes)) or not (W / notes).exists(): say("the critic left no notes, stop"); break
    if not run(f"{2 * n:02d}_fix", need["director/fix.txt"].replace("{notes}", notes)): say("the fix failed, stop: the last good version is in rounds/"); break
    keep(n); n += 1
say("the night is over. Look at rounds/ and then run night/blind_test.py")
