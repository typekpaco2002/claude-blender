#!/usr/bin/env python3
"""Get the real thing first. Models, photos, maps and heights from NASA, by name or by search. Only the Python standard library.

  python nasa.py list                              what the catalogue has
  python nasa.py get moon-landing --out real       everything the Apollo 11 example needs (about 1.3 GB)
  python nasa.py get lunar-module star-map         single files
  python nasa.py model voyager [--get 1]           search NASA's free 3D models, download one
  python nasa.py photos "saturn rings" [--get 6]   search NASA's photo library, download the first 6 (a photo number works too)
  python nasa.py earth 2026-07-20                  the whole Earth on that day, from a weather satellite

NASA's own material is generally free to use and not copyrighted in the United States, but some pictures in its library belong to
somebody else, and NASA's logo is protected. Read the credit that this script saves next to every file (credits.json)."""
import argparse, json, re, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

HOSTS = ("nasa.gov", "lroc.im-ldi.com", "githubusercontent.com", "api.github.com")
UA = {"User-Agent": "claude-blender-skill/2.0"}
CDN = "https://assets.science.nasa.gov/content/dam/science"
KIT = CDN + "/cds/svs/a000000/a004700/a004720/"
LROC = "https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/"
GIBS = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=VIIRS_NOAA20_CorrectedReflectance_TrueColor&CRS=EPSG:4326&BBOX=-90,-180,90,180&WIDTH=8192&HEIGHT=4096&FORMAT=image/jpeg&TIME="
GH_RAW = "https://raw.githubusercontent.com/nasa/NASA-3D-Resources/master/"
SVS, LRO = "NASA's Scientific Visualization Studio", "NASA/GSFC/Arizona State University"
# name: (file, address, about MB, credit, what it is)
FILES = {
    "lunar-module":   ("lm.glb", GH_RAW + "3D%20Models/Apollo%20Lunar%20Module/Apollo%20Lunar%20Module.glb", 1, "NASA 3D Resources", "the Apollo lunar module, 3D model"),
    "apollo11-photo": ("a11_ortho50.tif", LROC + "EXTRAS/BROWSE/NAC_DTM/APOLLO11/NAC_DTM_APOLLO11_M150368601_50CM.TIF", 472, LRO, "photo map of the Apollo 11 landing site, 0.5 m a pixel"),
    "apollo11-height": ("a11_dtm.tif", LROC + "DATA/SDP/NAC_DTM/APOLLO11/NAC_DTM_APOLLO11.TIF", 118, LRO, "heights of the same place, one point every 2 m"),
    "moon-height":    ("ldem_64_uint.tif", KIT + "ldem_64_uint.tif", 531, SVS + " (CGI Moon Kit)", "heights of the whole Moon, 64 points a degree"),
    "moon-height-small": ("ldem_16_uint.tif", KIT + "ldem_16_uint.tif", 33, SVS + " (CGI Moon Kit)", "heights of the whole Moon, 16 points a degree"),
    "moon-colour":    ("moon_color_16k.tif", KIT + "lroc_color_poles_16k.tif", 187, SVS + " (CGI Moon Kit)", "colour map of the whole Moon, 16k"),
    "moon-colour-small": ("moon_color_8k.tif", KIT + "lroc_color_poles_8k.tif", 51, SVS + " (CGI Moon Kit)", "colour map of the whole Moon, 8k"),
    "star-map":       ("stars_4k.exr", "https://svs.gsfc.nasa.gov/vis/a000000/a004800/a004851/starmap_2020_4k.exr", 36, SVS + ", star data: ESA/Gaia", "the real night sky as a sky picture (Deep Star Maps 2020)"),
    "earth-blue-marble": ("earth_5400.jpg", CDN + "/esd/eo/images/bmng/bmng-topography-bathymetry/december/world.topo.bathy.200412.3x5400x2700.jpg", 3, "NASA Earth Observatory (Blue Marble)", "the Earth without clouds"),
    "earth-day":      ("viirs_0720.jpg", GIBS + "2026-07-20", 8, "NASA EOSDIS GIBS, NOAA-20 VIIRS", "the whole Earth on 20 July 2026, with its clouds"),
}
SETS = {"moon-landing": ["lunar-module", "apollo11-photo", "apollo11-height", "moon-height", "moon-colour", "star-map", "earth-blue-marble", "earth-day"]}

def open_(url, timeout=60):
    host = urllib.parse.urlparse(url).hostname or ""
    if not url.startswith("https://") or not any(host == h or host.endswith("." + h) for h in HOSTS): raise SystemExit(f"not a NASA address: {url}")
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout)

def ask(url):
    try: return json.load(open_(url))
    except urllib.error.HTTPError as e: raise SystemExit(f"NASA has nothing under this name ({e.code})")

def fetch(url, out, credit, what):
    """Download once, continue after a break, note the credit."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 0: print(f"  have {out.name}")
    else:
        part = out.with_name(out.name + ".part"); t0 = time.time()
        for attempt in range(4):
            try:
                with open_(url) as r, open(part, "wb") as f:
                    if "html" in (r.headers.get("Content-Type") or ""): raise OSError("the server sent a web page instead of the file")
                    size = int(r.headers.get("Content-Length") or 0); done = shown = 0
                    while chunk := r.read(1 << 20):
                        f.write(chunk); done += len(chunk)
                        if done - shown > 50e6: shown = done; print(f"  {out.name}  {done / 1e6:.0f}" + (f" of {size / 1e6:.0f} MB" if size else " MB"), flush=True)
                if size and done != size: raise OSError(f"got {done} of {size} bytes")
                part.replace(out); print(f"  got {out.name}  {done / 1e6:.1f} MB in {time.time() - t0:.0f} s"); break
            except OSError as e:
                print(f"  {out.name}: {e}"); time.sleep(3 * (attempt + 1))
        else: raise SystemExit(f"could not download {url}")
    book = out.parent / "credits.json"; c = json.loads(book.read_text("utf-8")) if book.exists() else {}
    c[out.name] = {"what": what, "credit": credit, "from": url}; book.write_text(json.dumps(c, indent=1, ensure_ascii=False), "utf-8")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("do", choices=["list", "get", "model", "photos", "earth"]); ap.add_argument("words", nargs="*"); ap.add_argument("--out", default="real"); ap.add_argument("--get", type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); words = " ".join(a.words)
    if a.do == "list":
        for k, (_, _, mb, credit, what) in FILES.items(): print(f"{k:20s} {mb:4d} MB  {what}  [{credit}]")
        for k, v in SETS.items(): print(f"{k:20s} {sum(FILES[x][2] for x in v):4d} MB  = {', '.join(v)}")
    elif a.do == "get":
        names = [y for x in a.words for y in SETS.get(x, [x])]; bad = [x for x in names if x not in FILES]
        if bad or not names: raise SystemExit(f"unknown: {', '.join(bad) or '(nothing)'}. Try: python nasa.py list")
        for x in names: fn, url, _, credit, what = FILES[x]; fetch(url, out / fn, credit, what)
    elif a.do == "earth":
        if not re.fullmatch(r"\d{4}-\d\d-\d\d", words): raise SystemExit("a day, for example 2026-07-20")
        fetch(GIBS + words, out / f"earth_{words}.jpg", FILES["earth-day"][3], f"the whole Earth on {words}")
    elif a.do == "model":
        tree = ask("https://api.github.com/repos/nasa/NASA-3D-Resources/git/trees/master?recursive=1")["tree"]
        hits = [t for t in tree if t["path"].lower().endswith((".glb", ".blend", ".stl", ".obj", ".fbx", ".3ds")) and all(w.lower() in t["path"].lower() for w in a.words)]
        hits.sort(key=lambda t: ([".glb", ".blend", ".obj", ".fbx", ".3ds", ".stl"].index(t["path"][t["path"].rfind("."):].lower()), t["path"]))
        for i, t in enumerate(hits[:25], 1): print(f"{i:3d}  {t['size'] / 1e6:6.1f} MB  {t['path']}")
        if not hits: print("nothing by that name. Try one word, for example: voyager, hubble, curiosity, saturn")
        if a.get and hits: t = hits[a.get - 1]; fetch(GH_RAW + urllib.parse.quote(t["path"]), out / t["path"].split("/")[-1].replace(" ", "_"), "NASA 3D Resources", t["path"])
    else:
        items = ask("https://images-api.nasa.gov/search?media_type=image&q=" + urllib.parse.quote(words))["collection"]["items"][:max(12, a.get)]
        if not items and re.fullmatch(r"[\w.]+-[\w.-]*\d[\w.-]*", words): items = [{"data": [{"nasa_id": words.lower(), "title": words.upper()}]}] # a photo number, for example AS11-40-5920
        for i, x in enumerate(items, 1):
            d = x["data"][0]; print(f"{i:3d}  {d['nasa_id']}  {d.get('date_created', '')[:10]}  {d['title'][:90]}")
            if i <= a.get:
                links = [q["href"].replace("http://", "https://") for q in ask("https://images-api.nasa.gov/asset/" + urllib.parse.quote(d["nasa_id"]))["collection"]["items"]]
                pick = next((u for size in ("~large.jpg", "~orig.jpg", "~medium.jpg") for u in links if u.endswith(size)), None)
                if pick: fetch(urllib.parse.quote(pick, safe=":/~%"), out / "photos" / (re.sub(r"[^\w-]+", "_", d["nasa_id"]) + ".jpg"), d.get("photographer") or d.get("secondary_creator") or f"NASA/{d.get('center', '')}", d["title"])

if __name__ == "__main__": main()
