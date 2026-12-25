"""The Eagle has landed. blender -b -P film.py -- <shot> <out dir> [first last step] [percent] [samples]   (0 0 0 = all frames that are missing)
   orbit   Earthrise, the Eagle in front of it
   fly     over the real West Crater, towards the real landing point
   low     the last metres, dust running flat over the ground
   pad     the probe and the foot touch down
   foot    one foot on the ground
   home    engine off; the camera goes up from the Eagle and finds the Earth where it really was
   earth_close   the Earth from there, one real day of weather
   walk    around the Eagle"""
import sys, math, time, os
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import bpy, numpy as np
from mathutils import Vector, Matrix
from kit import *
A = sys.argv[sys.argv.index("--") + 1:]; SHOT, OUT = A[0], Path(A[1]).resolve(); OUT.mkdir(parents=True, exist_ok=True); F = [int(x) for x in A[2:5]] if len(A) > 4 and int(A[2]) else None; PCT = int(A[5]) if len(A) > 5 else 100; SPP = int(A[6]) if len(A) > 6 else 96
DUR = dict(orbit=5.6, fly=5.6, low=5.0, pad=4.6, home=8.0, foot=4.0, earth_close=4.0, walk=8.0); NF = round(DUR[SHOT] * FPS)
SUN_AZ, SUN_EL, EARTH_AZ, EARTH_EL = 88.81, 10.65, 272.16, 59.7 # Apollo Lunar Surface Journal, 20 July 1969 20:17 UTC
t0 = time.time(); say = lambda *a: print("[film]", round(time.time() - t0, 1), *a, flush=True)
sc = reset(samples=SPP, exposure=dict(orbit=0.5, fly=0.75, low=1.25, pad=1.75, home=1.25, foot=1.5, earth_close=0.6, walk=1.25)[SHOT]); sc.render.resolution_percentage = PCT; sc.frame_start, sc.frame_end = 1, NF
def direction(az, el): a, e = math.radians(az), math.radians(el); return Vector((math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)))
def key(o, f, **kw):
    for k, v in kw.items(): setattr(o, k, v); o.keyframe_insert(k, frame=f)
def every(fn, step=1):
    """fn(seconds) puts everything where it belongs; keys on every frame, so motion blur is right."""
    for f in range(0, NF + 2, step): fn((f - 1) / FPS, f)
    for a in bpy.data.actions:
        for c in a.fcurves:
            for k in c.keyframe_points: k.interpolation = "LINEAR"

# ---------- the real ground, as fine as this shot needs ----------
KEEP = [(2.93 * SCALE * x, 2.93 * SCALE * y, 1.0) for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1))] + [(0, 0, 2.0)]
def ground(near=None, mid=(220, 0.25), far=(1000, 1.6), fine=0.05, stones=True, seed=3):
    hs = None; rs = np.random.RandomState(seed)
    M_ = regolith("Regolith", None)
    if near:
        half, cx, cy = near; X, Y, Z = real(half, fine, cx, cy); say("near", Z.shape); q = np.hypot(X, Y); w = np.clip((q - 4.5) / 13, 0, 1); w = w * w * (3 - 2 * w); z0 = float(Z[q < 5].mean()); Z = (z0 + (Z - z0) * (0.10 + 0.90 * w)).astype("f4") # they looked for a flat spot
        Z += fbm(X, Y, 3.0, 4, 0.5, 1) * 0.030 + fbm(X, Y, 0.55, 6, 0.55, 2) * 0.018 + fbm(X, Y, 0.17, 5, 0.6, 7) * 0.009; Z = craters(X, Y, Z, int(half * half * 5.5), 0.07, 2.2, 5, KEEP); hs = sample(X, Y, Z); base = float(np.mean([hs(x, y) for x, y, _ in KEEP[:4]])); Z -= base; feet = np.array([[x, y] for x, y, _ in KEEP[:4]]); want = np.array([float(hs(x, y)) for x, y in feet]) - 0.045; G_ = lambda d2: np.exp(-d2 / (2 * 1.9 ** 2)); wt = np.linalg.solve(G_(((feet[:, None] - feet[None]) ** 2).sum(2)), want)
        for (x, y), q in zip(feet, wt): Z -= (q * G_((X - x) ** 2 + (Y - y) ** 2)).astype("f4") # the four feet stand on the ground, not in it
        hs = sample(X, Y, Z); say("feet", [round(float(hs(x, y)), 3) for x, y in feet]); edge = np.maximum(np.abs(X - cx), np.abs(Y - cy)) / half; Z -= np.clip((edge - 0.94) / 0.06, 0, 1) ** 2 * 0.25; hs = sample(X, Y, Z); mesh_grid("Near", X, Y, Z, M_)
    else: base = 0.0; half = cx = cy = 0
    X, Y, Z = real(*mid[:2], *mid[2:]); say("mid", Z.shape); Z += fbm(X, Y, 3.0, 4, 0.5, 1) * 0.05; Z -= base; hm = sample(X, Y, Z)
    if near: # hide the coarse sheet under the fine one
        k = np.maximum(np.abs(X - cx), np.abs(Y - cy)) < half * 0.93; Z = np.where(k, Z - 1.5, Z)
    mesh_grid("Mid", X, Y, Z, M_); X2, Y2, Z2 = real(*far[:2], *far[2:]); mx, my = (mid[2:] or (0, 0)); k = np.maximum(np.abs(X2 - mx), np.abs(Y2 - my)) < mid[0] * 0.97; Z2 = np.where(k, Z2 - 6, Z2) - base; mesh_grid("Far", X2, Y2, Z2.astype("f4"), M_); say("far", Z2.shape)
    # beyond NASA's tile: the same kind of plain, falling away with the curve of the Moon
    n = 1500; s = np.linspace(-1, 1, n); s = (np.sign(s) * (np.abs(s) ** 1.8) * 30000).astype("f4"); XX, YY = np.meshgrid(s, s[::-1]); RR = np.hypot(XX, YY); ZZ = fbm(XX, YY, 2600, 5, 0.45, 9) * 16 + fbm(XX, YY, 330, 5, 0.5, 12) * 4.5 - RR ** 2 / (2 * 1737400.0); inn = np.maximum(np.abs(XX), np.abs(YY)); ZZ = np.where(inn < far[0] * 0.985, -60, ZZ - np.clip((far[0] * 1.6 - inn) / (far[0] * 0.6), 0, 1) * 5); mesh_grid("Beyond", XX, YY, (ZZ - base).astype("f4"), M_)
    if near and stones:
        st = regolith("Stone", None, base=(0.185, 0.180, 0.172), grain=0.35); n1 = int(half * half * 44); ok = lambda p: p[(np.hypot(p[:, 0], p[:, 1]) > 3.0) & (np.min([np.hypot(p[:, 0] - a, p[:, 1] - b) for a, b, _ in KEEP], 0) > 0.75)]
        P = np.stack([rs.uniform(cx - half * .93, cx + half * .93, n1), rs.uniform(cy - half * .93, cy + half * .93, n1), powers(n1, 0.013, 0.55, 2.35, rs)], 1); rocks(hs, ok(P), st, 1, 7, 4); say("stones", len(P))
    return (hs or hm), hm

def dust(h, power, spin=1.0, r0=1.3, r1=34.0, layers=7, thick=1.0):
    """No air on the Moon: the dust doesn't billow, it leaves as flat streaks in straight lines. A few thin cones with streak noise running outwards. power(sec) 0..1"""
    for i in range(layers):
        nr, na = 60, 220; R = r0 + (r1 - r0) * np.linspace(0, 1, nr) ** 1.7; T = np.linspace(0, 2 * np.pi, na); RR, TT = np.meshgrid(R, T); X, Y = RR * np.cos(TT), RR * np.sin(TT); lift = 0.04 + 0.035 * i; ang = math.radians(0.15 + 0.34 * i); Z = np.asarray(h(np.clip(X, -40, 40), np.clip(Y, -40, 40))) * np.exp(-RR / 60) + lift + (RR - r0) * math.tan(ang) * thick
        m, n = mat(f"Dust{i}"); P = n("TexCoord").outputs["Object"]; s = n("SeparateXYZ", Vector=P); th = n.math("ARCTAN2", s.outputs[1], s.outputs[0]); rr = n("VectorMath", operation="LENGTH"); cx = n("CombineXYZ", X=s.outputs[0], Y=s.outputs[1]); n.link(cx.outputs[0], rr.inputs[0]); rad = rr.outputs["Value"]
        clk = n("Value"); clk.name = "clock"; pw = n("Value"); pw.name = "power"; u = n.math("COSINE", th); v = n.math("SINE", th); run = n.math("SUBTRACT", n.math("LOGARITHM", rad, 2.718), clk.outputs[0])
        def streak(fa, fr, off, seed):
            c = n("CombineXYZ", X=n.math("MULTIPLY", u, fa), Y=n.math("MULTIPLY", v, fa), Z=n.math("ADD", n.math("MULTIPLY", run, fr), off)); q = n("TexNoise", Scale=1.0, Detail=5.0, Roughness=0.62, Distortion=0.25, noise_dimensions="4D", W=seed); n.link(c.outputs[0], q.inputs["Vector"]); return q.outputs[0]
        a = streak(16.0 + 3 * i, 1.6, i * 3.1, i * 1.7); b = streak(55.0, 2.6, i * 5.7, 20 + i); c = streak(3.0, 1.0, i * 1.3, 40 + i)
        k = n.math("MULTIPLY", n.ramp(a, [(0.44, 0.0), (0.66, 1.0)]), n.ramp(b, [(0.28, 0.25), (0.75, 1.0)])); k = n.math("MULTIPLY", k, n.ramp(c, [(0.30, 0.15), (0.65, 1.0)])); fall = n.math("MULTIPLY", n.ramp(n.math("DIVIDE", rad, r1), [(0.0, 0.0), (0.06, 0.9), (0.28, 0.75), (1.0, 0.0)]), pw.outputs[0]); k = n.math("MULTIPLY", n.math("MULTIPLY", k, fall), 0.75, clamp=True)
        nf = n("MapRange", i0=n("CameraData").outputs["View Distance"], i1=1.0, i2=4.5, i3=0.0, i4=1.0); nf.interpolation_type = "SMOOTHERSTEP"; k = n.math("MULTIPLY", k, nf.outputs[0]) # never right in front of the lens: a shaking camera would jump through the sheet
        tr = n("BsdfTransparent"); d = n("BsdfDiffuse", Color=(0.56, 0.53, 0.49, 1)); tl = n("BsdfTranslucent", Color=(0.56, 0.53, 0.49, 1)); ad = n("MixShader", i0=0.5); n.link(d.outputs[0], ad.inputs[1]); n.link(tl.outputs[0], ad.inputs[2]); mx = n("MixShader"); n.link(k, mx.inputs[0]); n.link(tr.outputs[0], mx.inputs[1]); n.link(ad.outputs[0], mx.inputs[2]); o = n("OutputMaterial"); n.link(mx.outputs[0], o.inputs[0])
        ob = mesh_grid(f"Dust{i}", X, Y, Z.astype("f4"), m); ob.visible_shadow = i < 2
        acc = 0.0
        for f in range(0, NF + 2):
            p = power((f - 1) / FPS); clk.outputs[0].default_value = acc + 7.0 * i; clk.outputs[0].keyframe_insert("default_value", frame=f); pw.outputs[0].default_value = p * (0.95 - 0.07 * i); pw.outputs[0].keyframe_insert("default_value", frame=f); acc += spin * (0.030 + 0.045 * p)
        for a_ in (m.node_tree.animation_data.action,):
            for q in a_.fcurves:
                for kk in q.keyframe_points: kk.interpolation = "LINEAR"

def glow(root, power):
    """The flame of this engine is almost invisible in a vacuum. Only the inside of the bell shines."""
    L = bpy.data.lights.new("Bell", "SPOT"); L.color = (1.0, 0.72, 0.48); L.spot_size = math.radians(110); L.spot_blend = 1.0; L.shadow_soft_size = 0.4; o = link(bpy.data.objects.new("Bell", L), root); o.location = (0, 0, 0.55 * SCALE)
    m, n = mat("BellFire"); e = n("Emission", Color=(1.0, 0.66, 0.40, 1)); q = n("OutputMaterial"); n.link(e.outputs[0], q.inputs[0]); bpy.ops.mesh.primitive_circle_add(vertices=48, radius=0.34 * SCALE, fill_type="NGON"); d = bpy.context.object; d.parent = root; d.location = (0, 0, 0.80 * SCALE); d.data.materials.append(m)
    for f in range(0, NF + 2, 1):
        p = power((f - 1) / FPS) * (1 + 0.04 * math.sin(f * 2.3) + 0.03 * math.sin(f * 5.1)); L.energy = 900 * p; L.keyframe_insert("energy", frame=f); e.inputs["Strength"].default_value = 26 * p; e.inputs["Strength"].keyframe_insert("default_value", frame=f)

# ---------- the shots ----------
def low():
    sun(SUN_AZ, SUN_EL, 11.0); stars(0.05, fill=(0.0026, 0.0024, 0.0030)); h, _ = ground(near=(34, 0, 0)); e = eagle(); alt = lambda t: 1.75 + 6.8 * (1 - smooth(t / 5.6)) ** 1.25; pw = lambda t: 0.25 + 0.75 * smooth((t - 0.2) / 3.2); dust(h, pw); glow(e, lambda t: 1.0)
    cam = camera(25, 8.0, 17)
    def at(t, f):
        z = alt(t); e.location = (3.2 * (1 - smooth(t / 5.2)), 0.0, z); e.rotation_euler = (math.radians(1.2 * math.sin(t * 1.3)), math.radians(-5.5 * (1 - smooth(t / 4.2))), math.radians(2.5 * (1 - smooth(t / 5)))); e.keyframe_insert("location", frame=f); e.keyframe_insert("rotation_euler", frame=f)
        s = smooth(t / DUR["low"]); p = lv((13.5, -17.0, 4.2), (10.4, -14.6, 3.0), s); p = (p[0], p[1], p[2] + float(h(p[0], p[1]))); j = pw(t) * 0.016; aim(cam, p, (e.location.x * 0.6, 0, z * 0.72 + 1.55), 0.3 * math.sin(t * 0.8)); cam.location.x += j * math.sin(t * 41); cam.location.z += j * math.sin(t * 53 + 1); cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f)
    every(at)

def fly():
    sun(SUN_AZ, SUN_EL, 10.0); stars(0.10, fill=(0.0020, 0.0022, 0.0028)); _, h = ground(near=None, mid=(380, 0.30, 330, -60), far=(1000, 1.6)); e = eagle(); glow(e, lambda t: 1.0); cam = camera(28)
    rs = np.random.RandomState(4); n1 = 4200; an = rs.uniform(0, 2 * np.pi, n1); d = 78 + rs.exponential(75, n1); P = np.stack([542 + d * np.cos(an), -110 + d * np.sin(an), powers(n1, 0.8, 6.0, 2.7, rs)], 1); P = P[(P[:, 0] > -30) & (P[:, 0] < 690) & (P[:, 1] < 300) & (P[:, 1] > -420)]; rocks(h, P, regolith("Boulder", None, base=(0.17, 0.165, 0.155), grain=0.5), 2, 7, 3)
    def at(t, f):
        s = t / DUR["fly"]; x = lerp(640, 330, s); y = lerp(-40, -45, s); z = lerp(150, 118, s); e.location = (x, y, z); e.rotation_euler = (0, math.radians(lerp(-16, -9, smooth(s))), math.radians(3)); e.keyframe_insert("location", frame=f); e.keyframe_insert("rotation_euler", frame=f)
        c = lv((x + 25, y + 15, z + 13.5), (x + 21, y + 18, z + 10.5), smooth(s)); aim(cam, c, (x - 16, y - 12, z - 11), 1.5 * math.sin(t * 0.5)); cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f)
    every(at)

def pad():
    sun(SUN_AZ, SUN_EL, 11.0); stars(0.06, fill=(0.0034, 0.0036, 0.0032)); h, _ = ground(near=(17, 0, 0), fine=0.018); e = eagle(); T = 1.35; D = 2.75; r = 2.93 * SCALE
    def z(t): return 1.70 + 1.05 * (1 - t / T) if t < T else (1.70 * (1 - min(1, (t - T) / (D - T)) ** 1.35) if t < D else -0.035 * math.exp(-(t - D) * 5) * math.sin((t - D) * 16))
    pw = lambda t: 1.0 - 0.92 * smooth((t - D + 0.15) / 0.9); dust(h, pw, 1.4); glow(e, lambda t: 1.0 - smooth((t - D) / 0.45)); cam = camera(40, 3.2, 5.5)
    for ax, ay in ((1, 0), (0, 1), (0, -1)): # the probe bends away when the ground stops it
        o = bpy.data.objects[f"Probe{ax}{ay}"]
        for f in range(0, NF + 2): zz = max(0.0, 1.70 - max(0, z((f - 1) / FPS))); o.scale = (1, 1, max(0.03, 1 - zz / 1.70)); o.keyframe_insert("scale", frame=f)
    def at(t, f):
        e.location = (0, 0, z(t)); e.rotation_euler = (0, math.radians(0.8 * (1 - smooth(t / D))), 0); e.keyframe_insert("location", frame=f); e.keyframe_insert("rotation_euler", frame=f)
        s = smooth(t / DUR["pad"]); p = lv((-3.6, -9.6, 0.62), (-2.9, -9.0, 0.50), s); g = float(h(p[0], p[1])); j = pw(t) * 0.010; aim(cam, (p[0], p[1], p[2] + g), (0.2, -r, 0.55 + 0.35 * max(0, z(t)) * 0.7), 0); cam.location.x += j * math.sin(t * 47); cam.location.z += j * math.sin(t * 59); cam.data.dof.focus_distance = (Vector((0, -r, 0.3)) - cam.location).length; cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f); cam.data.dof.keyframe_insert("focus_distance", frame=f)
    every(at)

def home():
    sun(SUN_AZ, SUN_EL, 11.0); w = stars(0.05, fill=(0.0024, 0.0028, 0.0038)); h, _ = ground(near=(40, 0, 0), fine=0.055); e = eagle(); d = direction(EARTH_AZ, EARTH_EL); dist = 384400.0; earth(d * dist, 6371.0, (-56.1, -4.4), (0, 1, 0), (0, 0, 0)); cam = camera(24)
    for ax, ay in ((1, 0), (0, 1), (0, -1)): bpy.data.objects[f"Probe{ax}{ay}"].scale = (1, 1, 0.03)
    sky = [n for n in w.node_tree.nodes if n.type == "BACKGROUND" and n.inputs["Color"].is_linked][0].inputs["Strength"]
    def at(t, f):
        s = smooth((t - 1.2) / 5.6); a = smooth(t / 7.2); az = math.radians(lerp(158, 122, a)); r = lerp(17.0, 10.4, a); p = (r * math.sin(az), r * math.cos(az), lerp(1.5, 0.75, a)); g = float(h(p[0], p[1])); P = Vector((p[0], p[1], p[2] + g)); v0 = (Vector((-0.5, 0.0, 2.9)) - P).normalized(); v1 = direction(287, 42.0); v = v0.slerp(v1, s); aim(cam, P, P + v * 10); cam.data.lens = lerp(26, 20, s)
        sky.default_value = lerp(0.045, 0.12, s); sky.keyframe_insert("default_value", frame=f); cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f); cam.data.keyframe_insert("lens", frame=f)
    every(at)

# ---------- the shots after the landing ----------
def landed(dz=0.0):
    e = eagle(); e.location = (0, 0, dz)
    for ax, ay in ((1, 0), (0, 1), (0, -1)): bpy.data.objects[f"Probe{ax}{ay}"].scale = (1, 1, 0.03)
    return e
def shoot(cam, fn, focus=None):
    def at(t, f):
        p, l, lens = fn(t); aim(cam, p, l, 0.25 * math.sin(t * 0.7)); cam.data.lens = lens; cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f); cam.data.keyframe_insert("lens", frame=f)
        if focus: cam.data.dof.focus_distance = max(0.1, (Vector(focus(t)) - Vector(p)).length); cam.data.dof.keyframe_insert("focus_distance", frame=f)
    every(at)
def polar(az, r, z): a = math.radians(az); return (r * math.sin(a), r * math.cos(a), z)
E3 = lambda t, d: (lambda k: k * k * (3 - 2 * k))(min(1, max(0, t / d)))
def walk():
    sun(SUN_AZ, SUN_EL, 11.0); stars(0.05, fill=(0.0026, 0.0028, 0.0034)); h, _ = ground(near=(40, 0, 0), fine=0.055); landed(); cam = camera(30)
    def fn(t): k = lerp(t / 8.0, E3(t, 8.0), 0.5); az = lerp(196, 98, k); p = polar(az, lerp(13.6, 10.6, k), 0); return ((p[0], p[1], lerp(1.55, 1.9, k) + float(h(p[0], p[1]))), (0, 0, lerp(3.1, 3.3, k)), lerp(28, 30, k))
    shoot(cam, fn)
def foot():
    sun(SUN_AZ, SUN_EL, 11.0); stars(0.05, fill=(0.0032, 0.0034, 0.0032)); r = 2.93 * SCALE; h, _ = ground(near=(17, 0, 0), fine=0.018); landed(); cam = camera(55, 3.2, 3)
    def fn(t): k = E3(t, 4.4); p = (lerp(2.9, 1.9, k), -r - lerp(3.1, 2.3, k)); return ((p[0], p[1], lerp(0.62, 0.42, k) + float(h(*p))), (0.0, -r, 0.20), 50)
    shoot(cam, fn, lambda t: (0.25, -r - 0.35, 0.12))
def earth_close():
    sun(SUN_AZ, SUN_EL, 11.0); stars(0.0); d = direction(EARTH_AZ, EARTH_EL); earth(d * 384400.0, 6371.0, (-56.1, -4.4), (0, 1, 0), (0, 0, 0)); cam = camera(300); sc.render.use_motion_blur = False
    def at(t, f): aim(cam, (0, 0, 0), d * 10, 0); cam.data.lens = lerp(470, 600, t / 4.0); cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f); cam.data.keyframe_insert("lens", frame=f)
    every(at)

{"low": low, "fly": fly, "pad": pad, "home": home, "foot": foot, "earth_close": earth_close, "walk": walk}.get(SHOT, lambda: __import__("orbit").orbit(globals()))(); say("built")
if os.environ.get("PICK"): # what is at this pixel? PICK="frame:x,y;x,y" in 1920x1080
    fr, pts = os.environ["PICK"].split(":"); sc.frame_set(int(fr)); dg = bpy.context.evaluated_depsgraph_get(); c = sc.camera; W2 = c.data.sensor_width / c.data.lens / 2
    for q in pts.split(";"):
        x, y = map(float, q.split(",")); d = c.matrix_world.to_3x3() @ Vector(((x / 960 - 1) * W2, (1 - y / 540) * W2 * 1080 / 1920, -1)); ok, loc, nn, idx, ob, _ = sc.ray_cast(dg, c.matrix_world.translation + d.normalized() * 0.2, d.normalized()); ev = ob.evaluated_get(dg) if ok else None; say("PICK", q, ob.name if ok else None, ev.data.materials[ev.data.polygons[idx].material_index].name if ok and ev.data.materials else None)
    sys.exit()
for f in (range(F[0], F[1] + 1, F[2]) if F else range(1, NF + 1)):
    p = OUT / f"f_{f:04d}.png"
    if p.exists() and not F: continue
    sc.frame_set(f); sc.render.filepath = str(p); bpy.ops.render.render(write_still=True); say("frame", f)
