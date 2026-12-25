#!/usr/bin/env python3
"""Put your own picture next to the real photo, before anybody calls it done. Needs pillow.

  python compare.py add foot --real real/photos/as11-40-5920.jpg --ours out/preview/f_0060.png [--real-crop x,y,w,h] [--ours-crop x,y,w,h]
        writes compare/foot.jpg (real on the left, ours on the right, then three details) and opens the point "foot"
  python compare.py wrong foot "our gold is too clean, the real foil is wrinkled"      what a stranger would see at once
  python compare.py ok foot "the foil is dull and wrinkled now, the rest is the light"  only after looking at the NEW picture
  python compare.py check [--least 3]    fails (exit 1) while a point is open or there are fewer than 3 points

Crops are in pixels, or in parts of the picture when all four numbers are 1 or smaller. Choose them so that the same thing has the same size."""
import argparse, json, sys, time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageStat

H = 720
def font(n):
    for p in ("C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        if Path(p).exists(): return ImageFont.truetype(p, n)
    return ImageFont.load_default()
def cut(path, box):
    im = Image.open(path).convert("RGB")
    if box:
        x, y, w, h = map(float, box.split(","))
        if max(x, y, w, h) <= 1: x, y, w, h = x * im.width, y * im.height, w * im.width, h * im.height
        im = im.crop((round(x), round(y), round(x + w), round(y + h)))
    return im
def fit(im, w, h):
    k = max(w / im.width, h / im.height); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS); x, y = (im.width - w) // 2, (im.height - h) // 2; return im.crop((x, y, x + w, y + h))
def numbers(im):
    small = im.resize((256, 256)); g = ImageStat.Stat(small.convert("L")); s = ImageStat.Stat(small.convert("HSV").getchannel("S")); e = small.convert("L").getextrema()
    return {"brightness": round(g.mean[0]), "contrast": round(g.stddev[0]), "colour": round(s.mean[0]), "darkest": e[0], "brightest": e[1]}
def sheet(real, ours, out, name):
    w = round(H * min(1.5, max(0.8, real.width / real.height))); A, B = fit(real, w, H), fit(ours, w, H); d = round((2 * w + 12 - 5 * 12) / 6)
    S = Image.new("RGB", (2 * w + 12, 56 + H + 12 + d), "white"); dr = ImageDraw.Draw(S); f = font(30); dr.text((14, 10), f"{name}: the real thing", "black", f); dr.text((w + 26, 10), "ours", "#C8502F", f); S.paste(A, (0, 56)); S.paste(B, (w + 12, 56))
    for i, (cx, cy) in enumerate(((0.3, 0.35), (0.6, 0.5), (0.45, 0.78))): # the same three places in both, twice as big
        k = round(H * 0.3); x, y = round(cx * w - k / 2), round(cy * H - k / 2)
        for j, im in enumerate((A, B)): S.paste(im.crop((x, y, x + k, y + k)).resize((d, d), Image.LANCZOS), ((2 * i + j) * (d + 12), 56 + H + 12))
    out.parent.mkdir(parents=True, exist_ok=True); S.save(out, quality=92)
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("do", choices=["add", "wrong", "ok", "check"]); ap.add_argument("name", nargs="?"); ap.add_argument("note", nargs="?", default="")
    ap.add_argument("--real"); ap.add_argument("--ours"); ap.add_argument("--real-crop"); ap.add_argument("--ours-crop"); ap.add_argument("--dir", default="compare"); ap.add_argument("--least", type=int, default=3); a = ap.parse_args()
    D = Path(a.dir); book = D / "compare.json"; B = json.loads(book.read_text("utf-8")) if book.exists() else {}; now = time.strftime("%Y-%m-%d %H:%M")
    if a.do == "check":
        bad = [k for k, v in B.items() if v["state"] != "ok"]
        for k, v in B.items(): print(f"{'ok  ' if v['state'] == 'ok' else 'OPEN'}  {k}: {v['log'][-1][1]}")
        if bad or len(B) < a.least: print(f"NOT DONE: {len(bad)} open, {len(B)} of at least {a.least} comparisons"); sys.exit(1)
        print("every point was compared with a real photo"); return
    if not a.name: raise SystemExit("which point? For example: foot")
    if a.do == "add":
        if not (a.real and a.ours): raise SystemExit("add needs --real and --ours")
        r, o = cut(a.real, a.real_crop), cut(a.ours, a.ours_crop); sheet(r, o, D / f"{a.name}.jpg", a.name); nr, no = numbers(r), numbers(o); v = B.setdefault(a.name, {"log": []}); v.update(state="open", real=a.real, ours=a.ours, sheet=str(D / f"{a.name}.jpg")); v["log"].append([now, "new picture, not judged yet"])
        print("real", nr); print("ours", no); print(f"open {D / (a.name + '.jpg')} and write down what a stranger would see at once")
    else:
        if a.name not in B: raise SystemExit(f"no point called {a.name}")
        if len(a.note) < 12: raise SystemExit("say in one sentence what you see")
        if a.do == "ok" and B[a.name]["state"] == "wrong": raise SystemExit("this picture was judged wrong. Fix it, render it again and add the new picture first")
        B[a.name]["state"] = a.do; B[a.name]["log"].append([now, a.note]); print(a.name, a.do)
    D.mkdir(parents=True, exist_ok=True); book.write_text(json.dumps(B, indent=1, ensure_ascii=False), "utf-8")
if __name__ == "__main__": main()
