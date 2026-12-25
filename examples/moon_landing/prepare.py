"""NASA's files -> what Blender needs (folder site/). Once, about a minute. Needs: pip install numpy opencv-python tifffile imagecodecs
   python prepare.py        reads real/, writes site/ and site/check.jpg (left: NASA's photo, middle: our ground lit from the same side)"""
import math, os
from pathlib import Path
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2 ** 40)
import cv2, numpy as np, tifffile
HERE = Path(__file__).resolve().parent; REAL, SITE = HERE / "real", HERE / "site"; SITE.mkdir(exist_ok=True)
blur = lambda a, s: cv2.GaussianBlur(a.astype("f4"), (0, 0), s)

def cut_map(name, half):
    """Cut `half` metres to every side of the real landing point out of a map (0.67416 N, 23.47314 E)."""
    lat, lon, R = 0.67416, 23.47314, 1737400.0; X = R * math.radians(lon - 180) * math.cos(math.radians(1)); Y = R * math.radians(lat)
    with tifffile.TiffFile(REAL / name) as t:
        p = t.pages[0]; step = p.tags[33550].value[0]; tie = p.tags[33922].value; c, r = (X - tie[3]) / step, (tie[4] - Y) / step; a = p.asarray()
    h = int(half / step); ci, ri = int(round(c)), int(round(r)); r0, c0 = max(0, ri - h), max(0, ci - h); q = a[r0:ri + h, c0:ci + h].copy()
    return q, step, np.array([(c - c0) * step, (r - r0) * step])

def ground():
    """NASA's heights know every 2 metres. The photo knows every half metre, but only as light and shadow. Together they make a fine height map."""
    z, _, (ox, oy) = cut_map("a11_dtm.tif", 1400); z = np.where(z < -1e30, np.nan, z).astype("f4"); np.savez(SITE / "dtm.npz", z=z, step=2.0, origin=np.array([ox, oy])); z = np.where(np.isnan(z), np.nanmedian(z), z).astype("f4")
    I, _, (px, py) = cut_map("a11_ortho50.tif", 1400); I = I if I.ndim == 2 else I[..., 0]
    if I.dtype != np.uint8: lo, hi = np.percentile(I, (0.2, 99.8)); I = np.clip((I - lo) / (hi - lo) * 255, 0, 255)
    I = I.astype("f4"); n = 4096; half = n * 0.25; xs = (np.arange(n) + 0.5) * 0.5 - half; ys = half - (np.arange(n) + 0.5) * 0.5
    at = lambda a, x, y, how: cv2.remap(a, *np.meshgrid(x.astype("f4"), y.astype("f4")), how, borderMode=cv2.BORDER_REFLECT)
    G = at(I, (xs + px) / 0.5 - 0.5, (py - ys) / 0.5 - 0.5, cv2.INTER_LINEAR); Z = at(z, (xs + ox) / 2 - 0.5, (oy - ys) / 2 - 0.5, cv2.INTER_CUBIC); Z -= blur(Z, 30)[n // 2, n // 2]; photo = G.copy()
    m = np.zeros((n, n), "u1"); c = n // 2; m[c - 26:c + 30, c - 22:c + 62] = 255; G = cv2.inpaint(np.clip(G, 0, 255).astype("u1"), m, 9, cv2.INPAINT_TELEA).astype("f4") # the real lander still stands there: take it out, ours lands here
    # shape from shading: the Sun of this photo is in the west, so bright = a slope that looks west
    s = G - blur(G, 24); FX, FY = np.meshgrid(np.fft.fftfreq(n, 0.5), np.fft.fftfreq(n, 0.5)); w = 2j * np.pi * FX; reg = 0.03 * (FX ** 2 + FY ** 2 + 1e-12) * (2 * np.pi) ** 2
    raw = np.real(np.fft.ifft2(np.fft.fft2(s) * np.conj(w) / (np.abs(w) ** 2 + reg + 1e-9))); band = lambda a: (blur(a, 10) - blur(a, 30))[400:-400, 400:-900]
    a, b = band(raw), band(Z); k = float((a * b).sum() / (a * a).sum()); print(f"the shadows agree with NASA's heights: correlation {np.corrcoef(a.ravel(), b.ravel())[0, 1]:.2f}")
    fine = raw * k; out = (blur(Z, 5) + fine - blur(fine, 14)).astype("f4"); np.save(SITE / "z05.npy", out); np.save(SITE / "alb.npy", blur(G, 18))
    def light(z, az, el): az, el = math.radians(az), math.radians(el); gy, gx = np.gradient(z, 0.5); L = (math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)); return np.clip((-gx * L[0] + gy * L[1] + L[2]) / np.sqrt(1 + gx ** 2 + gy ** 2), 0, 1)
    q = slice(c - 700, c + 700); A, B, C = photo[q, q] / 255, light(out, 270, 25)[q, q], light(out, 88.8, 10.65)[q, q]
    cv2.imwrite(str(SITE / "check.jpg"), cv2.resize(np.clip(np.hstack([A, B / B.max() * 1.1, C / np.percentile(C, 99.5) * 0.8]) * 255, 0, 255).astype("u1"), None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA))

def earth():
    """One real day of weather. The dark polar winter and the glare of the Sun on the sea are filled in from a cloudless Earth."""
    V = cv2.imread(str(REAL / "viirs_0720.jpg")).astype("f4") / 255; h, w = V.shape[:2]; B = cv2.resize(cv2.imread(str(REAL / "earth_5400.jpg")), (w, h), interpolation=cv2.INTER_CUBIC).astype("f4") / 255
    dark = cv2.morphologyEx((V.max(2) < 0.02).astype("f4"), cv2.MORPH_OPEN, np.ones((9, 9))); k = blur(cv2.dilate(dark, np.ones((221, 121))), 40)[..., None]; r = int(np.argmax(dark.mean(1) > 0.5)) - 190; M = V.copy(); n = h - r; M[r:] = np.roll(V[r - n:r][::-1], w // 3, 1) # where it was night: the clouds from next door
    cloud = np.clip((M.min(2) - 0.18) / 0.45, 0, 1)[..., None]; out = V * (1 - k) + (B * 1.05 * (1 - cloud) + np.maximum(M, B) * cloud) * k
    low = blur(V, 14); lum = low.mean(2); sea = blur(B[..., 0] > B[..., 2] * 1.35, 6); g = np.clip((lum - 0.13) / 0.12, 0, 1) * np.clip((0.045 - blur(np.abs(V.mean(2) - lum), 14)) / 0.03, 0, 1) * np.clip((0.09 - low.max(2) + low.min(2)) / 0.06, 0, 1) * np.clip((0.50 - lum) / 0.12, 0, 1) * sea * np.clip((45 - np.abs(np.linspace(90, -90, h) - 15)) / 10, 0, 1)[:, None].astype("f4")
    g = blur(g, 10)[..., None] * 0.75; out = np.clip(out * (1 - g) + np.array([0.20, 0.11, 0.05], "f4") * g, 0, 1) ** 1.05; cv2.imwrite(str(SITE / "earth.png"), (out * 255).astype("u1"))

def orbit():
    """The strip of the Moon under the first shot."""
    lo0, lo1, la0, la1 = 58.0, 78.0, -4.6, 8.6
    def strip(name):
        with tifffile.TiffFile(REAL / name) as t: a = t.pages[0].asarray()
        p = a.shape[1] / 360; c, r = int(round((lo0 + 180) * p)), int(round((90 - la1) * p)); return a[r:r + int(round((la1 - la0) * p)), c:c + int(round((lo1 - lo0) * p))].copy()
    np.savez(SITE / "orbit_h.npz", h=strip("ldem_64_uint.tif").astype("f4") * 0.5 - 10000); q = strip("moon_color_16k.tif")[..., :3]; q = q if q.dtype == np.uint8 else (q / 257).astype("u1")
    cv2.imwrite(str(SITE / "orbit_c.png"), cv2.resize(q, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)[..., ::-1])

if __name__ == "__main__":
    for f in (ground, earth, orbit): f(); print(f.__name__, "ready", flush=True)
