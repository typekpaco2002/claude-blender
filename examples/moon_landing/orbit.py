"""Earthrise: the real Moon from orbit (NASA CGI Moon Kit: height at 474 m, colour at 660 m a pixel), the real Earth behind it, the Eagle in between.
   The Eagle is in metres; the Moon is the same picture at 1:100, because from this far only angles matter."""
import bpy, math, os, numpy as np
from mathutils import Vector, Matrix, Quaternion
def orbit(G):
    g = globals(); g.update({k: v for k, v in G.items() if not k.startswith("__")})
    R, H, LON0, LAT0, K = 1737400.0, 112000.0, 82.0, 2.0, 0.01
    PPD = 64; lo0, lo1, la0, la1 = 58.0, 78.0, -4.6, 8.6; hz = np.load(SITE / "orbit_h.npz"); hm, cm = hz["h"], SITE / "orbit_c.png"
    nx, ny = 3600, 2300; lon = np.linspace(lo0, lo1, nx, dtype="f8"); lat = np.linspace(la1, la0, ny, dtype="f8"); LN, LT = np.meshgrid(lon, lat)
    u = (LN - lo0) * PPD - 0.5; v = (la1 - LT) * PPD - 0.5
    h = cubic(hm.astype("f4"), u, v)
    X = ((LN - lo0) * math.pi / 180 * R).astype("f4"); Y = ((LT - la0) * math.pi / 180 * R).astype("f4"); h += fbm(X, Y, 5200, 6, 0.55, 4) * 90; pass; say("orbit field", h.shape)
    r = R + h; a, b = np.radians(LN - LON0), np.radians(LT - LAT0) # local frame at the camera: z up, -x west, y north
    PX = r * np.cos(b) * np.sin(a) * K; PY = r * np.sin(b) * K; PZ = (r * np.cos(b) * np.cos(a)) * K
    m, n = mat("MoonColor"); uv = n("UVMap"); t = n("TexImage", Vector=uv.outputs[0]); t.image = image(cm); t.interpolation = "Cubic"; P = n("TexCoord").outputs["Object"]; fine = n("TexNoise", Vector=P, Scale=0.05, Detail=8.0, Roughness=0.7).outputs[0]
    col = n.mix(1.0, n.mix(1.0, t.outputs[0], (0.545, 0.535, 0.52), "MULTIPLY"), n.ramp(fine, [(0.25, 0.82), (0.75, 1.15)]), "MULTIPLY"); bp = n("Bump", Strength=0.7, Distance=1.0, Height=n.math("MULTIPLY", fine, 5.0)); d = n("BsdfDiffuse", Color=col, Roughness=1.0, Normal=bp.outputs[0]); o = n("OutputMaterial"); n.link(d.outputs[0], o.inputs[0])
    ob = mesh_grid("MoonPatch", PX.astype("f4"), PY.astype("f4"), PZ.astype("f4"), m); me = ob.data; ul = me.uv_layers.new(name="UVMap"); idx = np.empty(len(me.loops), "i4"); me.loops.foreach_get("vertex_index", idx); U = np.stack([(LN.ravel() - lo0) / (lo1 - lo0), (LT.ravel() - la0) / (la1 - la0)], 1).astype("f4"); ul.data.foreach_set("uv", U[idx].ravel())
    zc = -(R + H) * K; dip = math.degrees(math.acos(R / (R + H))); say("limb", round(dip, 2), "deg down")
    sun(20, 25, 7.2); stars(0.0, fill=(0.004, 0.005, 0.007)); e = eagle(probes=True); cam = camera(150)
    ear = bpy.data.objects.new("EarthRig", None); link(ear); before = set(bpy.data.objects); earth(Vector((0, 3.844e6, 0)), 63710.0, (-56.1, -4.4), (0, 0.18, 0.98), (0, 0, 0))
    for o_ in set(bpy.data.objects) - before:
        if o_.parent is None: o_.parent = ear
    ob.rotation_mode = "XYZ"; ob.location = (0, 0, zc); D = DUR["orbit"]; ear.rotation_mode = "QUATERNION"
    def at(t, f): # one minute and a half of the real orbit in five and a half seconds
        s = t / D; ob.rotation_euler = (0, math.radians(4.2 * (s - 0.35)), 0); ob.keyframe_insert("rotation_euler", frame=f)
        eel = -dip + lerp(-0.55, 2.35, s); eaz = 270 + 2.35; ear.rotation_quaternion = Quaternion((0, 0, 1), -math.radians(eaz)) @ Quaternion((1, 0, 0), math.radians(eel)); ear.keyframe_insert("rotation_quaternion", frame=f)
        look = direction(270 - 0.1 + 0.3 * s, -dip + 0.55 + 0.45 * s); aim(cam, (0, 0, 0), look * 100, 0.0); cam.keyframe_insert("rotation_quaternion", frame=f); cam.keyframe_insert("location", frame=f)
        q = direction(270 - 3.7 + 1.1 * s, -dip + 0.75 + 0.75 * s) * (186 - 42 * s); e.location = q; e.rotation_euler = (math.radians(-14 + 6 * s), math.radians(11 - 8 * s), math.radians(108 + 38 * s)); e.keyframe_insert("location", frame=f); e.keyframe_insert("rotation_euler", frame=f)
    every(at)
