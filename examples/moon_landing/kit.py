"""Blender 4.5 / Cycles kit for the Apollo 11 film: NASA's own files instead of made-up shapes.
World: x = east, y = north, z = up, metres, the real landing point at (0,0,0)."""
import bpy, math, numpy as np, random
from mathutils import Vector, Matrix
from pathlib import Path
HERE = Path(__file__).resolve().parent; NASA = HERE / "real"; SITE = HERE / "site"
FPS = 30

# ---------- scene ----------
def reset(w=1920, h=1080, samples=96, exposure=0.0, look="AgX - Medium High Contrast"):
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
    sc.render.engine = "CYCLES"; pr = bpy.context.preferences.addons["cycles"].preferences; kind = None
    for t in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"): # the fastest thing this computer has
        try: pr.compute_device_type = t
        except TypeError: continue
        pr.get_devices(); gpu = [d for d in pr.devices if d.type == t]
        if gpu: kind = t; break
    for d in pr.devices: d.use = d.type == kind
    print("[kit] rendering on", kind or "the processor (slow)", flush=True)
    c = sc.cycles; c.device = "GPU" if kind else "CPU"; c.samples = samples; c.use_adaptive_sampling = True; c.adaptive_threshold = 0.015
    c.use_denoising = True; c.denoiser = "OPTIX" if kind == "OPTIX" else "OPENIMAGEDENOISE"; c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.max_bounces = 5; c.diffuse_bounces = 2; c.glossy_bounces = 3; c.transparent_max_bounces = 48; c.transmission_bounces = 2; c.sample_clamp_indirect = 4; c.caustics_reflective = False; c.caustics_refractive = False
    sc.render.resolution_x, sc.render.resolution_y, sc.render.fps = w, h, FPS; sc.render.film_transparent = False; sc.render.use_persistent_data = True
    sc.view_settings.view_transform = "AgX"; sc.view_settings.look = look; sc.view_settings.exposure = exposure
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.compression = 15; sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = 0.5
    return sc

def link(o, parent=None):
    bpy.context.scene.collection.objects.link(o); o.parent = parent; return o

def mesh_grid(name, X, Y, Z, mat, smooth=True):
    """A height field straight from numpy (fast, any resolution)."""
    ny, nx = Z.shape; co = np.empty((ny * nx, 3), "f4"); co[:, 0] = X.ravel(); co[:, 1] = Y.ravel(); co[:, 2] = Z.ravel()
    i = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    up = (Y[-1, 0] > Y[0, 0]) == (X[0, -1] > X[0, 0])
    q = np.stack([i, i + 1, i + nx + 1, i + nx] if up else [i, i + nx, i + nx + 1, i + 1], 1).astype("i4")
    me = bpy.data.meshes.new(name); me.vertices.add(len(co)); me.vertices.foreach_set("co", co.ravel()); me.loops.add(q.size); me.loops.foreach_set("vertex_index", q.ravel())
    me.polygons.add(len(q)); me.polygons.foreach_set("loop_start", np.arange(0, q.size, 4, dtype="i4")); me.polygons.foreach_set("use_smooth", np.full(len(q), smooth)); me.update(calc_edges=True); me.materials.append(mat)
    return link(bpy.data.objects.new(name, me))

# ---------- nodes ----------
class N:
    """tiny node helper: n('TexNoise', Scale=3)(socket)"""
    def __init__(s, tree): s.t = tree; s.t.nodes.clear()
    def __call__(s, kind, _in=None, **kw):
        d = s.t.nodes.new(kind if kind.startswith("Shader") else "ShaderNode" + kind)
        for k, v in kw.items():
            if hasattr(d, k) and k[0].islower(): setattr(d, k, v)
            else:
                sk = d.inputs[int(k[1:])] if k[0] == "i" and k[1:].isdigit() else d.inputs[k.replace("_", " ")]
                if hasattr(v, "is_output") or isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sk)
                else: sk.default_value = v
        return d
    def link(s, a, b): s.t.links.new(a, b)
    def math(s, op, a, b=None, c=None, clamp=False):
        d = s.t.nodes.new("ShaderNodeMath"); d.operation = op; d.use_clamp = clamp
        for i, v in enumerate((a, b, c)):
            if v is None: continue
            if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, d.inputs[i])
            else: d.inputs[i].default_value = v
        return d.outputs[0]
    def ramp(s, fac, stops):
        d = s.t.nodes.new("ShaderNodeValToRGB"); s.t.links.new(fac, d.inputs[0]); e = d.color_ramp.elements
        while len(e) < len(stops): e.new(0.5)
        for q, (p, c) in zip(e, stops): q.position = p; q.color = (c, c, c, 1) if isinstance(c, (int, float)) else (*c, 1)
        return d.outputs[0]
    def mix(s, f, a, b, mode="MIX"):
        d = s.t.nodes.new("ShaderNodeMix"); d.data_type = "RGBA"; d.blend_type = mode
        for i, v in ((0, f), (6, a), (7, b)):
            if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, d.inputs[i])
            else: d.inputs[i].default_value = v if i == 0 else ((v, v, v, 1) if isinstance(v, (int, float)) else (*v[:3], 1))
        return d.outputs[2]

def mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; return m, N(m.node_tree)

def image(path, noncolor=False):
    im = bpy.data.images.load(str(path), check_existing=True)
    if noncolor: im.colorspace_settings.name = "Non-Color"
    return im

def regolith(name="Regolith", albedo=None, half=1024.0, grain=1.0, base=(0.112, 0.108, 0.102)):
    """Moon dust: dark, completely matte, slightly brown; the grain is bump at three sizes."""
    m, n = mat(name); g = n("NewGeometry"); P = g.outputs["Position"]
    a = n("TexNoise", Vector=P, Scale=0.35, Detail=9.0, Roughness=0.62).outputs[0]; b = n("TexNoise", Vector=P, Scale=9.0, Detail=8.0, Roughness=0.7).outputs[0]; c = n("TexNoise", Vector=P, Scale=70.0, Detail=4.0, Roughness=0.7).outputs[0]
    v = n.mix(1.0, n.ramp(a, [(0.25, 0.80), (0.75, 1.18)]), n.ramp(b, [(0.25, 0.82), (0.8, 1.15)]), "MULTIPLY"); col = n.mix(1.0, v, base, "MULTIPLY")
    if albedo is not None:
        mp = n("Mapping", Vector=P); mp.inputs["Location"].default_value = (0.5, 0.5, 0); mp.inputs["Scale"].default_value = (0.5 / half, 0.5 / half, 1)
        t = n("TexImage", Vector=mp.outputs[0]); t.image = albedo; t.extension = "EXTEND"; col = n.mix(1.0, col, t.outputs[0], "MULTIPLY")
    h = n.math("ADD", n.math("MULTIPLY", b, 0.080 * grain), n.math("MULTIPLY", c, 0.016 * grain))
    bp = n("Bump", Strength=0.9, Distance=1.0, Height=h); d = n("BsdfDiffuse", Color=col, Roughness=1.0, Normal=bp.outputs[0]); o = n("OutputMaterial"); n.link(d.outputs[0], o.inputs[0]); return m

ROOT = [None] # every skin is measured in metres from the lander, so foil and plates have one size everywhere
FOLD = 1.0
def foil(name, color, rough=0.2, scale=9.0, tilt=0.55, dark=0.45, metal=1.0, spec=0.5, sharp=0.0):
    """Crinkled Kapton: tilted facets plus soft folds with sharp creases. Flat facets alone look like camouflage, folds alone look like liquid gold. sharp = 0..1: small stiff wraps (feet, legs) want more facets."""
    m, n = mat(name); scale /= 1.35; tc = n("TexCoord", object=ROOT[0]).outputs["Object"]; g = n("NewGeometry"); w = n("TexNoise", Vector=tc, Scale=scale * 0.5, Detail=3.0)
    def warp(k):
        d = n("VectorMath", operation="SCALE"); n.link(w.outputs["Color"], d.inputs[0]); d.inputs["Scale"].default_value = k; e = n("VectorMath", operation="ADD"); n.link(tc, e.inputs[0]); n.link(d.outputs[0], e.inputs[1]); return e.outputs[0]
    acc = g.outputs["Normal"]
    for sc, k in (((scale, tilt * 0.75), (scale * 2.7, tilt * 0.55), (scale * 7, tilt * 0.30)) if sharp else ((scale * 0.36, tilt * 0.50), (scale * 1.0, tilt * 0.34), (scale * 3.2, tilt * 0.12))):
        v = n("TexVoronoi", Vector=warp(0.35 / scale * 2), Scale=sc); s = n("VectorMath", operation="SUBTRACT"); n.link(v.outputs["Color"], s.inputs[0]); s.inputs[1].default_value = (0.5, 0.5, 0.5)
        q = n("VectorMath", operation="SCALE"); n.link(s.outputs[0], q.inputs[0]); q.inputs["Scale"].default_value = k; e = n("VectorMath", operation="ADD"); n.link(acc, e.inputs[0]); n.link(q.outputs[0], e.inputs[1]); acc = e.outputs[0]
    n0 = n("VectorMath", operation="NORMALIZE"); n.link(acc, n0.inputs[0])
    hs = None # sheet folds: soft billows with sharp creases between them, so a facet has a gradient instead of one flat tone
    for sc, k in ((scale * 0.13, 1.0), (scale * 0.34, 0.38), (scale * 0.95, 0.085)):
        z = n("TexNoise", Vector=warp(0.5 / scale), Scale=sc, Detail=1.0, Roughness=0.4, Distortion=0.8).outputs[0]; rg = n.math("MULTIPLY", n.math("ABSOLUTE", n.math("SUBTRACT", z, 0.5)), k); hs = rg if hs is None else n.math("ADD", hs, rg)
    nn = n("Bump", Strength=1.0, Distance=FOLD * tilt / scale * (11 * (1.0 - sharp) + 1.0), Height=hs, Normal=n0.outputs[0])
    big = n("TexNoise", Vector=tc, Scale=2.2, Detail=5.0, Roughness=0.6).outputs[0]; col = n.mix(n.ramp(big, [(0.35, 0.0), (0.68, 1.0)]), tuple(c * dark for c in color), color)
    b = n("BsdfPrincipled", Base_Color=col, Metallic=metal, Roughness=rough, Specular_IOR_Level=spec, Normal=nn.outputs[0]); o = n("OutputMaterial"); n.link(b.outputs[0], o.inputs[0]); return m

def panel(name, color, rough=0.42, metal=0.75, size=0.42, var=0.35, buckle=0.05, black=0.0):
    """Thin aluminium plates: seams, rivets, every plate a little different and slightly buckled."""
    m, n = mat(name); T = n("TexCoord", object=ROOT[0]); tc = T.outputs["Object"]; sx = n("SeparateXYZ", Vector=tc); g = n("NewGeometry"); nr = n("SeparateXYZ", Vector=g.outputs["True Normal"])
    side = n.math("GREATER_THAN", n.math("ABSOLUTE", nr.outputs[0]), n.math("ABSOLUTE", nr.outputs[1])); u = n.math("ADD", n.math("MULTIPLY", sx.outputs[1], side), n.math("MULTIPLY", sx.outputs[0], n.math("SUBTRACT", 1.0, side))); flat = n.math("GREATER_THAN", n.math("ABSOLUTE", nr.outputs[2]), 0.75); vv = n.math("ADD", n.math("MULTIPLY", sx.outputs[2], n.math("SUBTRACT", 1.0, flat)), n.math("MULTIPLY", sx.outputs[1], flat)); cv = n("CombineXYZ", X=u, Y=vv)
    W, H, Z0 = size * 1.08, size * 3.1, size * 0.72 # tall narrow plates in straight rows, like on the photos (AS11-40-5927), not a brick wall
    cv = n("CombineXYZ", X=u, Y=n.math("ADD", vv, Z0)); br = n("TexBrick", Vector=cv.outputs[0], Scale=1.0, Mortar_Size=0.006, Mortar_Smooth=0.2, Bias=0.0, Brick_Width=W, Row_Height=H, Color1=(0, 0, 0, 1), Color2=(1, 1, 1, 1), Mortar=(0.5, 0.5, 0.5, 1)); br.offset = 0.0; br.squash = 1.0; fac = br.outputs["Fac"]
    fr = lambda x, p, o: n.math("MULTIPLY", n.math("ABSOLUTE", n.math("SUBTRACT", n.math("FRACT", n.math("ADD", n.math("DIVIDE", x, p), o)), 0.5)), p); du = n.math("SUBTRACT", fr(u, W, 0.5), 0.026); dv = n.math("SUBTRACT", 0.055, fr(vv, 0.11, 0.0)) # rivets: a row on each side of a seam
    rv = n.ramp(n.math("SQRT", n.math("ADD", n.math("MULTIPLY", du, du), n.math("MULTIPLY", dv, dv))), [(0.0070, 1.0), (0.0105, 0.0)])
    ns = n("TexNoise", Vector=tc, Scale=2.1, Detail=1.2, Roughness=0.35, Distortion=0.6).outputs[0]; dirt = n("TexNoise", Vector=tc, Scale=14.0, Detail=6.0, Roughness=0.75).outputs[0]
    bw = n("RGBToBW", Color=br.outputs["Color"]).outputs[0]; k = n.math("ADD", n.math("MULTIPLY", bw, var), 1.0 - var * 0.6); col = n.mix(1.0, color, k, "MULTIPLY"); col = n.mix(n.math("LESS_THAN", bw, black), col, (0.030, 0.029, 0.028)) if black else col; col = n.mix(n.math("ADD", n.math("MULTIPLY", fac, 0.7), n.math("MULTIPLY", rv, 0.62), clamp=True), col, (0.03, 0.03, 0.032)); col = n.mix(1.0, col, n.ramp(dirt, [(0.3, 0.82), (0.7, 1.05)]), "MULTIPLY")
    h = n.math("ADD", n.math("MULTIPLY", ns, buckle * 1.3), n.math("ADD", n.math("MULTIPLY", fac, -0.02), n.math("MULTIPLY", rv, 0.006))); bp = n("Bump", Strength=0.7, Distance=1.0, Height=h)
    ro = n.math("ADD", n.math("MULTIPLY", dirt, 0.14), rough - 0.12); b = n("BsdfPrincipled", Base_Color=col, Metallic=metal, Roughness=ro, Normal=bp.outputs[0]); o = n("OutputMaterial"); n.link(b.outputs[0], o.inputs[0]); return m

def plain(name, color, rough=0.5, metal=0.0, emit=0.0):
    m, n = mat(name); b = n("BsdfPrincipled", Base_Color=(*color, 1), Metallic=metal, Roughness=rough); o = n("OutputMaterial"); n.link(b.outputs[0], o.inputs[0])
    if emit: b.inputs["Emission Color"].default_value = (*color, 1); b.inputs["Emission Strength"].default_value = emit
    return m

# ---------- light ----------
def sun(az, el, strength=9.0, color=(1.0, 0.965, 0.91), size=0.53):
    """az from north towards east, el above the horizon: where the Sun IS."""
    L = bpy.data.lights.new("Sun", "SUN"); L.energy = strength; L.color = color; L.angle = math.radians(size); o = link(bpy.data.objects.new("Sun", L)); a, e = math.radians(az), math.radians(el)
    d = Vector((math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e))); o.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); return o

def stars(strength=0.6, rot=(0.4, 0.2, 1.3), fill=(0.0, 0.0, 0.0), gamma=1.0):
    """NASA's Deep Star Maps 2020 behind everything the camera sees; a separate, tiny fill for the light."""
    w = bpy.data.worlds.new("Sky"); bpy.context.scene.world = w; w.use_nodes = True; n = N(w.node_tree); mp = n("Mapping", Vector=n("TexCoord").outputs["Generated"]); mp.inputs["Rotation"].default_value = rot
    t = n("TexEnvironment", Vector=mp.outputs[0]); t.image = image(NASA / "stars_4k.exr"); t.interpolation = "Cubic"; g = n("Gamma", Color=t.outputs[0], Gamma=gamma)
    a = n("Background", Color=g.outputs[0], Strength=strength); b = n("Background", Color=(*fill, 1), Strength=1.0); m = n("MixShader"); lp = n("LightPath"); n.link(lp.outputs["Is Camera Ray"], m.inputs[0]); n.link(b.outputs[0], m.inputs[1]); n.link(a.outputs[0], m.inputs[2]); o = n("OutputWorld"); n.link(m.outputs[0], o.inputs[0]); return w

# ---------- Earth ----------
def earth(center, radius, facing=(-54.0, 0.0), north=(0, 0, 1), toward=None, strength=1.0, seg=256):
    """A sphere with a real satellite photo of the whole Earth, turned so that `facing` (lon, lat) looks at `toward`; thin blue air on the lit rim."""
    toward = Vector(toward or (0, 0, 0)); f = (toward - Vector(center)).normalized(); up = Vector(north); up = (up - f * up.dot(f)).normalized(); e = up.cross(f)
    M = Matrix((e, up, f)).transposed().to_4x4() # columns: east, north, out
    lon, lat = map(math.radians, facing); R = Matrix.Rotation(lat, 4, "X") @ Matrix.Rotation(-lon, 4, "Y")
    nu, nv = seg, seg // 2; L = np.linspace(-math.pi, math.pi, nu + 1); B = np.linspace(-math.pi / 2, math.pi / 2, nv + 1); LL, BB = np.meshgrid(L, B)
    X, Y, Z = np.cos(BB) * np.sin(LL), np.sin(BB), np.cos(BB) * np.cos(LL)
    m, n = mat("Earth"); uv = n("UVMap"); t = n("TexImage", Vector=uv.outputs[0]); t.image = image(SITE / "earth.png"); t.interpolation = "Cubic"; lw = n("LayerWeight", Blend=0.5).outputs["Facing"]
    d = n("BsdfDiffuse", Color=t.outputs[0], Roughness=0.0); air = n("BsdfDiffuse", Color=(0.32, 0.56, 1.0, 1)); mx = n("MixShader"); n.link(n.ramp(lw, [(0.45, 0.02), (0.80, 0.16), (0.97, 0.62)]), mx.inputs[0]); n.link(d.outputs[0], mx.inputs[1]); n.link(air.outputs[0], mx.inputs[2]); o = n("OutputMaterial"); n.link(mx.outputs[0], o.inputs[0])
    ob = mesh_grid("Earth", X, Y, Z, m); me = ob.data; ul = me.uv_layers.new(name="UVMap"); idx = np.empty(len(me.loops), "i4"); me.loops.foreach_get("vertex_index", idx); U = np.stack([(LL.ravel() + math.pi) / (2 * math.pi), (BB.ravel() + math.pi / 2) / math.pi], 1).astype("f4"); ul.data.foreach_set("uv", U[idx].ravel())
    ob.matrix_world = Matrix.Translation(center) @ M @ R @ Matrix.Scale(radius, 4)
    a, k = mat("Air"); lw2 = k("LayerWeight", Blend=0.5).outputs["Facing"]; tr = k("BsdfTransparent"); dd = k("BsdfDiffuse", Color=(0.35, 0.60, 1.0, 1)); mm = k("MixShader"); lit = [x for x in bpy.data.objects if x.type == "LIGHT" and x.data.type == "SUN"]; sd = lit[0].rotation_euler.to_matrix() @ Vector((0, 0, 1)) if lit else f; ps = k("VectorMath", operation="SUBTRACT"); k.link(k("NewGeometry").outputs["Position"], ps.inputs[0]); ps.inputs[1].default_value = tuple(center); dt = k("VectorMath", operation="DOT_PRODUCT"); k.link(ps.outputs[0], dt.inputs[0]); dt.inputs[1].default_value = tuple(Vector(sd) / (radius * 1.022)); day = k.ramp(k.math("ADD", dt.outputs["Value"], 0.5), [(0.47, 0.0), (0.66, 1.0)]) # the air fades out towards the night, no hook at the terminator
    k.link(k.math("MULTIPLY", k.ramp(lw2, [(0.0, 0.0), (0.62, 0.10), (0.80, 0.20), (0.985, 0.0)]), day), mm.inputs[0]); k.link(tr.outputs[0], mm.inputs[1]); k.link(dd.outputs[0], mm.inputs[2]); oo = k("OutputMaterial"); k.link(mm.outputs[0], oo.inputs[0])
    sh = mesh_grid("Air", X, Y, Z, a); sh.matrix_world = Matrix.Translation(center) @ M @ R @ Matrix.Scale(radius * 1.022, 4); sh.visible_shadow = sh.visible_diffuse = False # the air must not light the night side
    return ob

# ---------- the Eagle ----------
SCALE = 1.43
def eagle(probes=True):
    """NASA's Apollo Lunar Module (NASA 3D Resources), with real-looking skins. Returns the empty that moves it; its origin is on the ground between the pads, the ladder leg points west (-x)."""
    before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=str(NASA / "lm.glb")); new = [o for o in bpy.data.objects if o not in before]
    root = link(bpy.data.objects.new('Eagle', None)); ROOT[0] = root
    amber = foil("FoilAmber", (0.92, 0.50, 0.13), 0.20, 7.0, 0.62, 0.35); gold = foil("FoilGold", (0.96, 0.52, 0.15), 0.16, 8.0, 0.55, 0.45); black = foil("FoilBlack", (0.020, 0.020, 0.023), 0.55, 7.0, 0.36, 0.7, 0.0, 0.16)
    cabin = panel("Cabin", (0.40, 0.39, 0.37), 0.50, 0.45, 0.50, 0.60, 0.13, 0.22); cabin2 = panel("Cabin2", (0.30, 0.29, 0.27), 0.46, 0.55, 0.55, 0.7, 0.12, 0.38); dark = plain("Dark", (0.035, 0.035, 0.038), 0.45, 0.5); silver = plain("Silver", (0.62, 0.62, 0.63), 0.33, 0.95); strut = foil("Strut", (0.74, 0.30, 0.09), 0.26, 13.0, 0.50, 0.28, sharp=0.6); tank = panel("Tank", (0.47, 0.46, 0.445), 0.55, 0.12, 0.62, 0.16, 0.16); wrap = foil("FoilPad", (0.98, 0.66, 0.22), 0.15, 5.2, 0.85, 0.40, sharp=0.65); rod = plain("Rod", (0.62, 0.60, 0.56), 0.35, 0.9); nozzle = plain("Nozzle", (0.20, 0.18, 0.17), 0.42, 0.9); glass = plain("Glass", (0.02, 0.03, 0.05), 0.08, 0.6); white = plain("White", (0.75, 0.75, 0.74), 0.55)
    bell = plain("BellMetal", (0.050, 0.044, 0.040), 0.52, 0.55); MAP = {"blinn5SG": bell, "blinn1SG": gold, "blinn4SG": strut, "blinn2SG": nozzle, "blinn6SG": dark, "initialShadingGr": cabin, "blinn9SG": amber, "blinn3SG": cabin2, "blinn7SG": silver, "blinn10SG": white}
    inner = link(bpy.data.objects.new("EagleTurn", None), root); inner.rotation_euler = (0, 0, math.radians(-90)); inner.scale = (SCALE,) * 3; inner.location = (0, 0, -0.10 * SCALE)
    for o in new:
        if o.type != "MESH": continue
        mw = o.matrix_world.copy(); o.parent = inner; o.matrix_parent_inverse = Matrix.Identity(4); o.matrix_basis = mw; nm = o.name.split(".")[0]
        for s in o.material_slots:
            k = s.material.name.split(".")[0] if s.material else ""
            if k in MAP: s.material = MAP[k]
            if nm == 'pCylinder9' and k == 'initialShadingGr': s.material = cabin2
            if nm == 'pCube2' and k == 'blinn2SG': s.material = tank
        if nm == "pCylinder1": o.data.materials.clear(); [o.data.materials.append(q) for q in (amber, black, gold)]; descent(o)
        if nm.startswith("pPlane"): o.hide_render = True
        if len(o.data.polygons) < 1300:
            b = o.modifiers.new("Bevel", "BEVEL"); b.width = 0.008; b.segments = 2; b.limit_method = "ANGLE"; b.angle_limit = math.radians(28); b.harden_normals = nm not in ('pCylinder9', 'pCylinde10', 'polySurfac', 'pCube2', 'pCylinder1')
        flat = nm in ('pCylinder9', 'pCylinde10', 'polySurfac', 'pCube2', 'pCylinder1')
        for p in o.data.polygons: p.use_smooth = not flat
        zs = [(o.matrix_basis @ v.co).z for v in o.data.vertices]
        if max(zs) - min(zs) < 0.20 and max(zs) < 0.30: # the four footpads: hand-wrapped foil, not a salad bowl
            o.data.materials.clear(); o.data.materials.append(wrap); sb = o.modifiers.new("Fine", "SUBSURF"); sb.subdivision_type = "SIMPLE"; sb.levels = sb.render_levels = 3; tx = bpy.data.textures.get("Crinkle") or bpy.data.textures.new("Crinkle", "VORONOI"); tx.noise_scale = 0.085; tx.distance_metric = "DISTANCE"; dm = o.modifiers.new("Crinkle", "DISPLACE"); dm.texture = tx; dm.texture_coords = "LOCAL"; dm.strength = 0.045; dm.mid_level = 0.35
        try: o.data.set_sharp_from_angle(angle=math.radians(32))
        except Exception: pass
    for o in new:
        if o.type != "MESH": bpy.data.objects.remove(o)
    if probes: # 1.7 m contact probes under three pads, none under the ladder
        for ax, ay in ((1, 0), (0, 1), (0, -1)):
            c = bpy.data.curves.new("Probe", "CURVE"); c.dimensions = "3D"; c.bevel_depth = 0.022; s = c.splines.new("POLY"); s.points.add(1); r = 2.93 * SCALE; s.points[0].co = (ax * r, ay * r, 0.05, 1); s.points[1].co = (ax * r, ay * r, -1.70, 1); o = link(bpy.data.objects.new(f"Probe{ax}{ay}", c), root); c.materials.append(rod)
    return root

def descent(o):
    """The octagon of the descent stage: amber foil, two black plates, gold on the small sides, as on the real one."""
    for p in o.data.polygons:
        a = math.degrees(math.atan2(p.center.y, p.center.x)) % 360; k = int(((a + 22.5) % 360) // 45)
        p.material_index = 0 if abs(p.normal.z) > 0.7 else (1 if k in (2, 6) else 2 if k % 2 else 0)

# ---------- ground ----------
def real(half, step, cx=0.0, cy=0.0):
    """The real height field cut to a window and resampled: X, Y, Z arrays."""
    z = np.load(SITE / "z05.npy", mmap_mode="r"); n = z.shape[0]; H = n * 0.25; m = int(round(2 * half / step)) + 1; xs = np.linspace(cx - half, cx + half, m, dtype="f4"); ys = np.linspace(cy + half, cy - half, m, dtype="f4"); X, Y = np.meshgrid(xs, ys)
    u = np.clip((X + H) / 0.5 - 0.5, 0, n - 1.001); v = np.clip((H - Y) / 0.5 - 0.5, 0, n - 1.001); a = np.asarray(z)
    # Catmull-Rom so that metre-sized shapes stay round when the grid is finer than the data
    def cr(p0, p1, p2, p3, t): return p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)))
    iu, iv = u.astype("i4"), v.astype("i4"); fu, fv = u - iu, v - iv; g = lambda q: np.clip(q, 0, n - 1)
    rows = [cr(*[a[g(iv + j), g(iu + i)] for i in (-1, 0, 1, 2)], fu) for j in (-1, 0, 1, 2)]; return X, Y, cr(*rows, fv).astype("f4")

def cubic(a, u, v):
    """Catmull-Rom lookup of a[v, u] (float pixel coordinates)."""
    def cr(p0, p1, p2, p3, t): return p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)))
    ny, nx = a.shape; u, v = np.clip(u, 0, nx - 1.001), np.clip(v, 0, ny - 1.001); iu, iv = u.astype("i4"), v.astype("i4"); fu, fv = (u - iu).astype("f4"), (v - iv).astype("f4"); gx = lambda q: np.clip(q, 0, nx - 1); gy = lambda q: np.clip(q, 0, ny - 1)
    return cr(*[cr(*[a[gy(iv + j), gx(iu + i)] for i in (-1, 0, 1, 2)], fu) for j in (-1, 0, 1, 2)], fv).astype("f4")

def fbm(X, Y, scale, octaves=6, gain=0.5, seed=0):
    """Value noise, the simple kind, at enough resolution."""
    rs = np.random.RandomState(seed); out = np.zeros_like(X); amp = 1.0; f = 1.0 / scale
    for k in range(octaves):
        T = rs.rand(256, 256).astype("f4") * 2 - 1; u, v = X * f + 17.3 * k, Y * f - 9.1 * k; iu, iv = np.floor(u).astype("i4"), np.floor(v).astype("i4"); fu, fv = (u - iu).astype("f4"), (v - iv).astype("f4"); fu = fu * fu * fu * (fu * (fu * 6 - 15) + 10); fv = fv * fv * fv * (fv * (fv * 6 - 15) + 10); g = lambda i, j: T[(iv + j) & 255, (iu + i) & 255]
        out += amp * ((g(0, 0) * (1 - fu) + g(1, 0) * fu) * (1 - fv) + (g(0, 1) * (1 - fu) + g(1, 1) * fu) * fv); amp *= gain; f *= 2.03
    return out

def craters(X, Y, Z, n, rmin, rmax, seed=0, keep=None, depth=0.20, slope=2.2):
    """Small craters the satellite can't see: many small, few big, soft old rims."""
    rs = np.random.RandomState(seed); x0, x1, y0, y1 = X.min(), X.max(), Y.min(), Y.max(); st = abs(X[0, 1] - X[0, 0]); W = X.shape[1]; H = X.shape[0]
    r = (rmin ** -slope + rs.rand(n) * (rmax ** -slope - rmin ** -slope)) ** (-1 / slope); cx = rs.uniform(x0, x1, n); cy = rs.uniform(y0, y1, n); age = rs.uniform(0.25, 1.0, n)
    for R, a, b, g in zip(r, cx, cy, age):
        if keep and any(math.hypot(a - kx, b - ky) < kr + R for kx, ky, kr in keep): continue
        k = R * 2.2; i0, i1 = max(0, int((a - k - x0) / st)), min(W, int((a + k - x0) / st) + 2); j0, j1 = max(0, int((y1 - b - k) / st)), min(H, int((y1 - b + k) / st) + 2)
        if i1 - i0 < 3 or j1 - j0 < 3: continue
        d = np.hypot(X[j0:j1, i0:i1] - a, Y[j0:j1, i0:i1] - b) / R; q = np.where(d < 1, -(1 - d * d) ** 1.4, 0) + 0.26 * np.exp(-((d - 1.03) / (0.16 + 0.22 * (1 - g))) ** 2); Z[j0:j1, i0:i1] += (R * depth * g * q).astype("f4")
    return Z

def sample(X, Y, Z):
    x0, y1, st = X[0, 0], Y[0, 0], X[0, 1] - X[0, 0]
    def h(x, y):
        u, v = np.clip((np.asarray(x) - x0) / st, 0, Z.shape[1] - 1.001), np.clip((y1 - np.asarray(y)) / st, 0, Z.shape[0] - 1.001); i, j = np.clip(np.floor(u).astype(int), 0, Z.shape[1] - 2), np.clip(np.floor(v).astype(int), 0, Z.shape[0] - 2); fu, fv = u - i, v - j
        return (Z[j, i] * (1 - fu) + Z[j, i + 1] * fu) * (1 - fv) + (Z[j + 1, i] * (1 - fu) + Z[j + 1, i + 1] * fu) * fv
    return h

def rock_proto(name, seed, m, sub=4):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=1); o = bpy.context.object; o.name = name; me = o.data; n = len(me.vertices); co = np.empty(n * 3, "f4"); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3); rs = np.random.RandomState(seed)
    for _ in range(9): # chop flat faces off a ball, then roughen it: broken rock, not a potato
        d = rs.normal(size=3); d /= np.linalg.norm(d); lim = rs.uniform(0.45, 0.85); s = co @ d; co -= np.where(s > lim, s - lim, 0)[:, None] * d
    nr = co / np.linalg.norm(co, axis=1, keepdims=True); f = fbm(co[:, 0:1] * 1.0 + co[:, 2:3] * 0.7, co[:, 1:2] - co[:, 2:3] * 0.6, 0.55, 5, 0.55, seed)[:, 0]; co += nr * (f * 0.10)[:, None]; co *= rs.uniform(0.7, 1.15, 3) * np.array([1, 1, 0.72]); me.vertices.foreach_set("co", co.astype("f4").ravel()); me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool)); me.materials.clear(); me.materials.append(m)
    try: me.set_sharp_from_angle(angle=math.radians(34))
    except Exception: pass
    me.update(); return o

def rocks(h, pts, m, seed=0, kinds=7, sub=4):
    """Instances on faces: thousands of stones for the memory of seven. pts = (x, y, size)."""
    pts = np.asarray(pts, "f4"); rs = np.random.RandomState(seed); pick = rs.randint(0, kinds, len(pts))
    for k in range(kinds):
        P = pts[pick == k]
        if not len(P): continue
        a = rs.uniform(0, 2 * np.pi, len(P)); s = P[:, 2]; z = h(P[:, 0], P[:, 1]) + s * 0.16; tilt = rs.normal(0, 0.18, (len(P), 2)); ux, uy = np.cos(a), np.sin(a); q = np.empty((len(P), 4, 3), "f4"); half = s * 0.5
        for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            dx, dy = (sx * ux - sy * uy) * half, (sx * uy + sy * ux) * half; q[:, i, 0] = P[:, 0] + dx; q[:, i, 1] = P[:, 1] + dy; q[:, i, 2] = z + dx * tilt[:, 0] + dy * tilt[:, 1]
        me = bpy.data.meshes.new(f"RockSpots{k}"); nn = len(P); me.vertices.add(nn * 4); me.vertices.foreach_set("co", q.ravel()); me.loops.add(nn * 4); me.loops.foreach_set("vertex_index", np.arange(nn * 4, dtype="i4")); me.polygons.add(nn); me.polygons.foreach_set("loop_start", np.arange(0, nn * 4, 4, dtype="i4")); me.update(calc_edges=True)
        o = link(bpy.data.objects.new(f"RockSpots{k}", me)); o.instance_type = "FACES"; o.use_instance_faces_scale = True; o.show_instancer_for_render = False; p = rock_proto(f"Rock{k}", seed * 100 + k, m, sub); p.scale = (0.5,) * 3; p.parent = o

def powers(n, smin, smax, slope, rs): return (smin ** -slope + rs.rand(n) * (smax ** -slope - smin ** -slope)) ** (-1 / slope)

# ---------- camera ----------
def camera(lens=35.0, fstop=None, focus=None):
    c = bpy.data.cameras.new("Cam"); c.lens = lens; c.clip_start = 0.02; c.clip_end = 1e7; o = link(bpy.data.objects.new("Cam", c)); bpy.context.scene.camera = o
    if fstop: c.dof.use_dof = True; c.dof.aperture_fstop = fstop; c.dof.focus_distance = focus or 10
    return o

def aim(cam, p, t, roll=0.0):
    p, t = Vector(p), Vector(t); cam.location = p; q = (t - p).to_track_quat("-Z", "Y"); cam.rotation_mode = "QUATERNION"; cam.rotation_quaternion = q @ Matrix.Rotation(math.radians(roll), 3, "Z").to_quaternion()

def smooth(t): t = min(1.0, max(0.0, t)); return t * t * t * (t * (t * 6 - 15) + 10)
def lerp(a, b, t): return a + (b - a) * t
def lv(a, b, t): return tuple(lerp(x, y, t) for x, y in zip(a, b))
