"""Small Blender 4.5 / Cycles helper kit. Import it with `import kit`. World: x right, y away from the camera, z up, metres."""
import bpy, math, numpy as np, random
from mathutils import Vector, Matrix
from pathlib import Path
FPS = 30

# ---------- scene ----------
def reset(w=1920, h=1080, samples=96, exposure=0.0, look="AgX - Medium High Contrast"):
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
    sc.render.engine = "CYCLES"; pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.get_devices()
    for d in pr.devices: d.use = d.type == "OPTIX"
    c = sc.cycles; c.device = "GPU"; c.samples = samples; c.use_adaptive_sampling = True; c.adaptive_threshold = 0.015
    c.use_denoising = True; c.denoiser = "OPTIX"; c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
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


def plain(name, color, rough=0.5, metal=0.0, emit=0.0):
    m, n = mat(name); b = n("BsdfPrincipled", Base_Color=(*color, 1), Metallic=metal, Roughness=rough); o = n("OutputMaterial"); n.link(b.outputs[0], o.inputs[0])
    if emit: b.inputs["Emission Color"].default_value = (*color, 1); b.inputs["Emission Strength"].default_value = emit
    return m

# ---------- light ----------
def sun(az, el, strength=9.0, color=(1.0, 0.965, 0.91), size=0.53):
    """az from north towards east, el above the horizon: where the Sun IS."""
    L = bpy.data.lights.new("Sun", "SUN"); L.energy = strength; L.color = color; L.angle = math.radians(size); o = link(bpy.data.objects.new("Sun", L)); a, e = math.radians(az), math.radians(el)
    d = Vector((math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e))); o.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); return o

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
