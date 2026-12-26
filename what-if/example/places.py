"""The places. One function per place: savanna() seaside() classroom() garden() bedroom() barbershop() meadow().
Each builds set, light and sky in its own collection around the origin and returns a Place:

    p = places.savanna(); p.show(True)     # switches the set, its lights and its sky on; p.show(False) off
    p.o["name"]                            # props that act (fries, chair, hawk ...)
Look towards +Y: every place is composed for a camera on the -Y side. Only one place should be on at a time (places.only(p, all))."""
import bpy, math, numpy as np, kit
from mathutils import Vector, Matrix
import sculpt
from sculpt import hx, ell, box, tube, bez, solid, put, sweep, memo, new, attr, out, cloth, gloss, rot, A, COLL
from cast import m4

class Place:
    def __init__(s, name):
        s.name, s.o = name, {}; s.coll = bpy.data.collections.new(name); bpy.context.scene.collection.children.link(s.coll); s.world = None; COLL[0] = s.coll; s.exposure = 0.
    def done(s): COLL[0] = None; sculpt.quiet(); return s
    def show(s, on):
        s.coll.hide_render = s.coll.hide_viewport = not on
        if on: sculpt.tune(s.name in ("savanna", "seaside", "garden", "meadow")); bpy.context.scene.world = s.world; bpy.context.scene.view_settings.exposure = s.exposure
def only(p, every):
    for q in every: q.show(False)
    p.show(True)

# ---------- materials ----------
def haze(n, sh, col, a, b, mx=.9):
    """aerial perspective: colour of the air grows with distance from the lens"""
    d = n("CameraData").outputs["View Distance"]; f = n("MapRange", Value=d, From_Min=a, From_Max=b, To_Max=mx, interpolation_type="SMOOTHSTEP").outputs[0]; f = n.math("MULTIPLY", f, n("LightPath").outputs["Is Camera Ray"])
    return n("MixShader", Fac=f, i1=sh, i2=n("Emission", Color=(*col, 1), Strength=1.).outputs[0]).outputs[0]
@memo
def paint(h, rough=.5, var=.12, scale=3., bump=.15, sheen=0., coat=0., emit=0., metal=0., h2=None):
    """painted surface with a little life in it"""
    m, n = kit.mat("paint" + h); tc = n("TexCoord").outputs["Object"]; f = n("TexNoise", Vector=tc, Scale=scale, Detail=4.).outputs["Fac"]; c = hx(h); c2 = hx(h2) if h2 else tuple(v * (1 - 2.2 * var) for v in c)
    col = n.mix(n.ramp(f, [(.35, 0.), (.68, 1.)]), c2, c); b = n("BsdfPrincipled", Base_Color=col, Roughness=rough, Metallic=metal, Coat_Weight=coat, Sheen_Weight=sheen, Specular_IOR_Level=.35, Normal=n("Bump", Strength=bump, Distance=.01, Height=n("TexNoise", Vector=tc, Scale=scale * 14, Detail=2.).outputs["Fac"]).outputs[0])
    if emit: n.link(col, b.inputs["Emission Color"]); b.inputs["Emission Strength"].default_value = emit
    out(n, b.outputs[0]); return m
@memo
def wood(h, h2, axis=0, scale=1., rough=.45, coat=.15):
    m, n = kit.mat("wood" + h); s = [14., 14., 14.]; s[axis] = .9; v = n("Mapping", Vector=n("TexCoord").outputs["Object"], Scale=tuple(x * scale for x in s)).outputs[0]; rnd = n("ObjectInfo").outputs["Random"]; v = n("VectorMath", operation="ADD", i0=v, i1=n("CombineXYZ", i0=n.math("MULTIPLY", rnd, 40.), i1=n.math("MULTIPLY", rnd, 17.), i2=rnd).outputs[0]).outputs[0]
    f = n("TexNoise", Vector=v, Scale=1., Detail=5., Roughness=.6, Distortion=.6).outputs["Fac"]; c = n.mix(n.ramp(f, [(.36, 0.), (.66, 1.)]), hx(h2), hx(h)); c = n.mix(n.math("MULTIPLY", rnd, .35), c, n.mix(1., c, (.72, .62, .56), "MULTIPLY"))
    out(n, n("BsdfPrincipled", Base_Color=c, Roughness=rough, Coat_Weight=coat, Coat_Roughness=.25, Specular_IOR_Level=.35, Normal=n("Bump", Strength=.25, Distance=.006, Height=f).outputs[0]).outputs[0]); return m
@memo
def leafmat(name, hz=None, trans=.4, up=.55, var=.3):
    """grass and leaves: light shines through, normals lean up so that a lawn reads as one soft surface"""
    m, n = kit.mat("leaf" + name); c = attr(n, "col").outputs["Color"]; r = n("ObjectInfo").outputs["Random"]; big = n("TexNoise", Vector=n("NewGeometry").outputs["Position"], Scale=.55, Detail=2.).outputs["Fac"]
    c = n.mix(n.math("MULTIPLY", r, var), c, n.mix(1., c, (1.5, 1.12, .55), "MULTIPLY")); c = n.mix(n.ramp(big, [(.35, .45), (.62, 0.)]), c, n.mix(1., c, (.62, .70, .62), "MULTIPLY"))
    g = n("NewGeometry"); nm = n("VectorMath", operation="NORMALIZE", i0=n("VectorMath", operation="ADD", i0=n("VectorMath", operation="SCALE", i0=g.outputs["Normal"], Scale=1 - up).outputs[0], i1=(0, 0, up)).outputs[0]).outputs[0]
    b = n("BsdfPrincipled", Base_Color=c, Roughness=.55, Specular_IOR_Level=.22, Normal=nm); t = n("BsdfTranslucent", Color=n.mix(1., c, (1.25, 1.2, .8), "MULTIPLY"), Normal=nm); sh = n("MixShader", Fac=trans, i1=b.outputs[0], i2=t.outputs[0]).outputs[0]
    out(n, haze(n, sh, *hz) if hz else sh); return m
@memo
def ground(name, h, h2, hz=None, scale=.7, bump=.4):
    m, n = kit.mat("ground" + name); p = n("NewGeometry").outputs["Position"]; f = n("TexNoise", Vector=p, Scale=scale, Detail=6., Roughness=.6).outputs["Fac"]; c = n.mix(n.ramp(f, [(.35, 0.), (.65, 1.)]), hx(h2), hx(h))
    sh = n("BsdfPrincipled", Base_Color=c, Roughness=.9, Specular_IOR_Level=.1, Normal=n("Bump", Strength=bump, Distance=.05, Height=n("TexNoise", Vector=p, Scale=scale * 22, Detail=5.).outputs["Fac"]).outputs[0]).outputs[0]; out(n, haze(n, sh, *hz) if hz else sh); return m
@memo
def glow(h, e, name=""): m, n = kit.mat("glow" + h + name); out(n, n("Emission", Color=(*hx(h), 1), Strength=e).outputs[0]); return m
@memo
def puff(h, h2, e=.25):
    """cloud"""
    m, n = kit.mat("cloud"); z = n("SeparateXYZ", Vector=n("NewGeometry").outputs["Normal"]).outputs[2]; c = n.mix(n.ramp(z, [(.1, 0.), (.75, 1.)]), hx(h2), hx(h)); out(n, n("BsdfPrincipled", Base_Color=c, Roughness=1., Specular_IOR_Level=0., Emission_Color=c, Emission_Strength=e).outputs[0]); return m

# ---------- building blocks ----------
def bx(name, c, s, mt, bev=.012, R=(0, 0, 0), parent=None):
    """bevelled box: centre, full size"""
    x, y, z = (v / 2 for v in s); V = [(i * x, j * y, k * z) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]; me = bpy.data.meshes.new(name); me.from_pydata(V, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]); me.update(); o = new(name, mt, parent, me); o.location = c; o.rotation_euler = [math.radians(v) for v in R]
    if bev: b = o.modifiers.new("b", "BEVEL"); b.width = min(bev, min(s) * .49); b.segments = 3; b.harden_normals = True; me.polygons.foreach_set("use_smooth", [True] * 6)
    return o
def lathe(name, prof, mt, c=(0, 0, 0), n=40, R=(0, 0, 0), parent=None, col=(1, 1, 1)):
    """turned shape from (radius, height) points"""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); V = np.array([(r * math.cos(t), r * math.sin(t), z) for r, z in prof for t in a]); i = np.arange(len(prof) - 1)[:, None] * n; j = np.arange(n)[None]; F = np.stack([i + j, i + (j + 1) % n, i + n + (j + 1) % n, i + n + j], -1).reshape(-1, 4)
    o = new(name, mt, parent); put(o, V, F, np.tile(A(col), (len(V), 1)), V.astype("f4")); o.data.set_sharp_from_angle(angle=math.radians(42)); o.location = c; o.rotation_euler = [math.radians(v) for v in R]; return o
def cyl(name, c, r, h, mt, bev=.01, R=(0, 0, 0), r2=None, n=40, parent=None): r2 = r if r2 is None else r2; b = min(bev, r * .5, h * .4); return lathe(name, [(0, 0), (r - b, 0), (r - b * .3, b * .3), (r, b), (r2, h - b), (r2 - b * .3, h - b * .3), (r2 - b, h), (0, h)], mt, c, n, R, parent)
def pipe(name, P, r, mt, parent=None, n=14): o = new(name, mt, parent); V, F = sweep(P, r, n); return put(o, V, F, np.ones((len(V), 3), "f4"), V.astype("f4"))
def text(s, c, size, mt, R=(90, 0, 0), ext=.004):
    cu = bpy.data.curves.new("text", "FONT"); cu.body = s; cu.size = size; cu.align_x = "CENTER"; cu.align_y = "CENTER"; cu.extrude = ext; cu.materials.append(mt); o = bpy.data.objects.new("text", cu); COLL[0].objects.link(o); o.location = c; o.rotation_euler = [math.radians(v) for v in R]; return o
def area(name, p, t, e, size, col, sy=None, spread=180, spec=1., gl=None):
    l = bpy.data.lights.new(name, "AREA"); l.energy, l.size, l.color, l.spread, l.specular_factor = e, size, col, math.radians(spread), spec
    if sy: l.shape = "RECTANGLE"; l.size_y = sy
    o = bpy.data.objects.new(name, l); COLL[0].objects.link(o); kit.aim(o, p, t); o.visible_camera = False; o.visible_glossy = p_glossy[0] if gl is None else gl; return o
p_glossy = [True]     # False while a room with a mirror is built
def lamp(name, p, e, r, col): l = bpy.data.lights.new(name, "POINT"); l.energy, l.shadow_soft_size, l.color = e, r, col; o = bpy.data.objects.new(name, l); COLL[0].objects.link(o); o.location = p; o.visible_camera = False; return o
def sun(az, el, e, col, size=2.):
    o = kit.sun(az, el, e, col, size); bpy.context.scene.collection.objects.unlink(o); COLL[0].objects.link(o); return o
def sky(p, zen, mid, hor, low, light=1., sunat=None, suncol=(1, .8, .5), disc=0., glow_=.0, stars=False):
    """gradient sky with a glow and a round sun; light = how strongly it lights the set"""
    w = bpy.data.worlds.new(p.name); w.use_nodes = True; n = kit.N(w.node_tree); d = n("TexCoord").outputs["Generated"]; z = n("SeparateXYZ", Vector=d).outputs[2]; c = n.ramp(n.math("ADD", n.math("MULTIPLY", z, .5), .5), [(.44, low), (.505, hor), (.57, mid), (.78, zen)])
    if sunat:
        a, e = (math.radians(v) for v in sunat); v = (math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)); k = n("VectorMath", operation="DOT_PRODUCT", i0=d, i1=v).outputs["Value"]; g = n.math("POWER", n.math("MAXIMUM", k, 0.), 26.); c = n.mix(n.math("MULTIPLY", g, glow_), c, suncol); g2 = n("MapRange", Value=k, From_Min=math.cos(math.radians(disc)) - .0006, From_Max=math.cos(math.radians(disc)) + .0006, interpolation_type="SMOOTHSTEP").outputs[0]
        if disc: c = n.mix(g2, c, tuple(v * 1.0 for v in (3.2, 2.7, 1.7)))
    if stars: s = n("TexVoronoi", Vector=d, Scale=55.).outputs[0]; c = n.mix(n.ramp(s, [(.045, 1.), (.075, 0.)]), c, (1.6, 1.7, 2.))
    lp = n("LightPath").outputs["Is Camera Ray"]; o = n("OutputWorld"); n.link(n("Background", Color=c, Strength=n.math("ADD", n.math("MULTIPLY", lp, 1.05 - light), light)).outputs[0], o.inputs[0]); w.cycles.sampling_method = "MANUAL"; w.cycles.sample_map_resolution = 256; p.world = w

# ---------- things that grow ----------
def blades(n, h, w, spread, lean, seed, c0, c1, seg=4):
    """one tuft of grass"""
    r = np.random.default_rng(seed); a = r.uniform(0, 2 * np.pi, n); q = spread * np.sqrt(r.uniform(0, 1, n)); B = np.stack([q * np.cos(a), q * np.sin(a), np.zeros(n)], 1); d = a + r.normal(0, .9, n); D = np.stack([np.cos(d), np.sin(d), np.zeros(n)], 1); S = np.stack([-np.sin(d), np.cos(d), np.zeros(n)], 1); H = h * r.uniform(.55, 1.1, n); L = lean * r.uniform(.3, 1.3, n)
    t = np.linspace(0, 1, seg + 1); C = B[:, None] + D[:, None] * (L * H)[:, None, None] * (t ** 2)[None, :, None] + np.array([0, 0, 1.]) * (H[:, None] * (t - .22 * L[:, None] * t ** 3))[..., None]; W = S[:, None] * (w * r.uniform(.7, 1.3, n))[:, None, None] * ((1 - t ** 1.8) * .92 + .06)[None, :, None]
    V = np.stack([C - W, C + W], 2).reshape(-1, 3); b = np.arange(n)[:, None] * (seg + 1) * 2 + np.arange(seg)[None] * 2; F = np.stack([b, b + 1, b + 3, b + 2], -1).reshape(-1, 4); v = r.uniform(.82, 1.15, n)[:, None, None]; K = (A(c0) * (1 - t[:, None]) + A(c1) * t[:, None])[None] * v; return V, F, np.repeat(K, 2, 1).reshape(-1, 3)
def leaves(n, size, seed, c0, c1, R=.10):
    """one bunch of rounded leaves"""
    r = np.random.default_rng(seed); V, F, K = [], [], []
    for i in range(n):
        d = r.normal(0, 1, 3); d[2] = abs(d[2]) * .8 + .25; d /= np.linalg.norm(d); s = np.cross(d, r.normal(0, 1, 3)); s /= np.linalg.norm(s); u = np.cross(s, d); L = size * r.uniform(.75, 1.25); p0 = d * R * r.uniform(.1, .8); b = len(V); c = A(c0) + (A(c1) - A(c0)) * r.uniform(0, 1)
        for t, w in ((0, .06), (.3, .42), (.62, .46), (.88, .24), (1, .02)):
            for q in (-1, 0, 1): V.append(p0 + d * L * t + s * q * w * L + u * (.12 * abs(q) * w * L * 2 - .25 * t * t * L)); K.append(c * (.75 + .35 * t))
        F += [(b + 3 * i_ + j, b + 3 * i_ + j + 1, b + 3 * i_ + j + 4, b + 3 * i_ + j + 3) for i_ in range(4) for j in range(2)]
    return np.array(V), np.array(F), np.array(K)
def flower(col, eye, n=9, r=.034, h=.24, stem="4C9A3A"):
    V, F, K = [], [], []
    def add(v, f, c): b = len(V); V.extend(v); F.extend([tuple(b + i for i in q) for q in f]); K.extend([hx(c)] * len(v))
    P = bez([(0, 0, 0), (.012, 0, h * .5), (0, 0, h)], 3); v, f = sweep(P, .0045, 5, 1, (0, 1, .1)); add(v, f, stem)
    for i in range(n):
        a = 2 * math.pi * i / n; d, s = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0]); w = r * 2.6 / n * 1.25; add([np.array([0, 0, h]) + d * r * t + s * q * w * k + np.array([0, 0, .35 * r * t * t + .1 * r * abs(q)]) for t, k in ((.15, .3), (.6, 1), (.92, .8), (1.05, .1)) for q in (-1, 0, 1)], [(3 * i_ + j, 3 * i_ + j + 1, 3 * i_ + j + 4, 3 * i_ + j + 3) for i_ in range(3) for j in range(2)], col)
    a = np.linspace(0, 2 * np.pi, 10, endpoint=False); v = [(q * math.cos(t), q * math.sin(t), h + z) for q, z in ((r * .42, .001), (r * .32, r * .28), (.0004, r * .36)) for t in a]; add(np.array(v), [(i * 10 + j, i * 10 + (j + 1) % 10, i * 10 + 10 + (j + 1) % 10, i * 10 + 10 + j) for i in range(2) for j in range(10)], eye); return np.array(V), np.array(F), np.array(K)
def sources(name, meshes, mt):
    c = bpy.data.collections.new(name + "_src"); old, COLL[0] = COLL[0], c
    for i, (V, F, K) in enumerate(meshes): put(new(f"{name}{i}", mt), V, F, K.astype("f4"))
    COLL[0] = old; return c
_tree = [None]
def scatter(name, src, P, S, R=None, seed=0):
    """instances of a random member of src on points"""
    r = np.random.default_rng(seed); P = np.asarray(P, "f4"); k = len(P); me = bpy.data.meshes.new(name); me.vertices.add(k); me.vertices.foreach_set("co", P.ravel()); R = np.stack([r.normal(0, .08, k), r.normal(0, .08, k), r.uniform(0, 6.283, k)], 1) if R is None else R
    for nm, v, ty, f in (("rot", R, "FLOAT_VECTOR", "vector"), ("scl", np.broadcast_to(S, (k,)), "FLOAT", "value"), ("idx", r.integers(0, 1000, k), "INT", "value")): me.attributes.new(nm, ty, "POINT").data.foreach_set(f, np.asarray(v, "i4" if ty == "INT" else "f4").ravel())
    o = new(name, None, None, me); g = bpy.data.node_groups.new("scatter", "GeometryNodeTree"); g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"); g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"); N_ = g.nodes.new; L = g.links.new
    i, q, ci, ip, e = N_("NodeGroupInput"), N_("NodeGroupOutput"), N_("GeometryNodeCollectionInfo"), N_("GeometryNodeInstanceOnPoints"), N_("FunctionNodeEulerToRotation"); ci.inputs[0].default_value = src; ci.inputs["Separate Children"].default_value = True; ci.inputs["Reset Children"].default_value = True; ip.inputs["Pick Instance"].default_value = True; at = {}
    for nm, ty in (("rot", "FLOAT_VECTOR"), ("scl", "FLOAT"), ("idx", "INT")): a = N_("GeometryNodeInputNamedAttribute"); a.data_type = ty; a.inputs["Name"].default_value = nm; at[nm] = a.outputs[0]
    L(i.outputs[0], ip.inputs["Points"]); L(ci.outputs[0], ip.inputs["Instance"]); L(at["rot"], e.inputs[0]); L(e.outputs[0], ip.inputs["Rotation"]); L(at["scl"], ip.inputs["Scale"]); L(at["idx"], ip.inputs["Instance Index"]); L(ip.outputs[0], q.inputs[0]); m = o.modifiers.new("scatter", "NODES"); m.node_group = g; return o
def disc_pts(n, r0, r1, pw, seed, h=None, keep=None, c=(0, 0)):
    """points round c, denser in the middle"""
    r = np.random.default_rng(seed); q = r0 + (r1 - r0) * r.uniform(0, 1, n) ** pw; a = r.uniform(0, 2 * np.pi, n); x, y = c[0] + q * np.cos(a), c[1] + q * np.sin(a); m = np.ones(n, bool) if keep is None else keep(x, y); x, y = x[m], y[m]; return np.stack([x, y, h(x, y) if h else x * 0], 1)
def canopy(name, blobs, n, src, core, s=1., seed=0, k=.15, vox=.06, low=-.75):
    """a crown or bush: dark core, bunches of leaves all over it"""
    solid(name + "_core", [ell(c, np.array(r) * .90 if not np.isscalar(r) else r * .90, col=hx("FFFFFF"), k=k) for c, r in blobs], core, None, vox); rg = np.random.default_rng(seed); P, R = [], []; w = np.array([np.prod(np.broadcast_to(r, 3)) ** (2 / 3) for _, r in blobs]); cnt = (n * w / w.sum()).astype(int)
    for i, (c, r) in enumerate(blobs):
        d = rg.normal(0, 1, (cnt[i], 3)); d /= np.linalg.norm(d, axis=1)[:, None]; d = d[d[:, 2] > low]; r3 = np.broadcast_to(r, 3); p = np.array(c) + d * r3 * rg.uniform(.9, 1.03, (len(d), 1)); ok = np.ones(len(p), bool)
        for j, (c2, r2) in enumerate(blobs):
            if j != i: ok &= (((p - np.array(c2)) / np.broadcast_to(r2, 3)) ** 2).sum(1) > .80
        P.append(p[ok]); nr = d[ok] / r3; nr /= np.linalg.norm(nr, axis=1)[:, None]; R += [tuple(Vector(v).to_track_quat("Z", "Y").to_euler()) for v in nr + rg.normal(0, .28, nr.shape)]
    P = np.vstack(P); return scatter(name, src, P, rg.uniform(.75, 1.25, len(P)) * s, np.array(R), seed)
def clouds(spec, mt):
    for i, (c, s) in enumerate(spec):
        r = np.random.default_rng(i + 11); o = solid(f"cloud{i}", [ell((x, r.uniform(-.2, .2), (.10 + .34 * (1 - abs(x) / 1.5)) * r.uniform(.7, 1.1)), (r.uniform(.34, .5), .36, r.uniform(.30, .48) * (1.25 - abs(x) / 1.7)), k=.10) for x in np.linspace(-1.25, 1.25, 7)] + [box((0, 0, -.45), (3, 2, .45), .01, op="sub", k=.16, col=None)], mt, None, .06); o.location = c; o.scale = (s, s, s * .85); o.visible_shadow = False
def field_mesh(name, fn, mt, size=90, n=260, near=2.2):
    """ground that is fine in the middle and coarse far away"""
    u = np.linspace(-1, 1, n); g = np.sign(u) * np.abs(u) ** near * size; X, Y = np.meshgrid(g, g); o = kit.mesh_grid(name, X, Y, fn(X, Y), mt); bpy.context.scene.collection.objects.unlink(o); COLL[0].objects.link(o); return o
def ridge(name, y, h, w, mt, seed, base=-1., rough=1.):
    x = np.linspace(-w, w, 240); r = np.random.default_rng(seed); z = sum(a * np.sin(x / w * f * 3 + p) for a, f, p in zip((.5, .3, .16, .07 * rough), (1.3, 2.9, 6.1, 15), r.uniform(0, 6, 4))); z = h * (.62 + .5 * z); t = np.linspace(0, 1, 16)[:, None]; X = np.repeat(x[None], 16, 0); Y = y + t * w * .16 * np.ones_like(X); Z = base + z * np.sin(t * math.pi / 2) ** .8; o = kit.mesh_grid(name, X, Y, Z, mt); bpy.context.scene.collection.objects.unlink(o); COLL[0].objects.link(o); return o

# ================= 1 savanna =================
def savanna():
    p = Place("savanna"); p.exposure = .1; HZ = (hx("F7A968"), 14, 150, .82)
    sky(p, hx("4A55C0"), hx("F0708A"), hx("FFA63E"), hx("E8893A"), .9, (3.5, 6.0), (1.35, .80, .28), 3.4, .85)
    g = lambda x, y: .16 * np.sin(x * .21 + 1) * np.cos(y * .17) + .05 * np.sin(x * .9 + y * .6) * np.clip((np.hypot(x, y) - 2) / 4, 0, 1) - .10 - .0 * x + .10 * np.exp(-(x * x + y * y) / 9)
    field_mesh("ground", g, ground("sav", "D08A3C", "9C5A26", HZ))
    c0, c1 = hx("8A4F16"), hx("F7BE4A"); src = sources("gold", [blades(34, .62, .0085, .15, .55, i, c0, c1) for i in range(4)] + [blades(26, .80, .0075, .12, .42, 9, c0, hx("FFD979"))], leafmat("gold", HZ, .5, .5))
    cl = lambda x, y: (np.hypot((x - .15) / 1.35, (y + .1) / .75) > 1) & ~((np.abs(x) < .8 + .16 * np.abs(y + 3)) & (y < -.6) & (y > -4.6))
    scatter("grass_near", src, disc_pts(9000, .5, 11, .62, 1, g, cl), .82); P = disc_pts(15000, 9, 75, .75, 2, g); scatter("grass_far", src, P, 1.0 + np.hypot(P[:, 0], P[:, 1]) * .022, seed=3)
    short = sources("short", [blades(26, .20, .007, .16, .9, 20 + i, c0, c1) for i in range(3)], leafmat("gold", HZ, .5, .5)); scatter("grass_short", short, disc_pts(2600, 0, 4.6, .6, 5, g), .9)
    bark = wood("8A5A3C", "4E2F22", 2, .5, .8, 0.); P = [tube(bez([(0, 0, -.3), (.10, 0, 1.0), (-.12, .05, 2.0), (.15, 0, 2.9)], 5), np.interp(np.linspace(0, 1, 16), [0, .25, 1], [.36, .22, .17]), k=.1)]
    for x, y, z in ((-2.3, .2, 4.3), (-1.0, -.7, 4.55), (.5, .6, 4.75), (1.6, -.5, 4.5), (2.8, .3, 4.2)): P.append(tube(bez([(.05, 0, 2.3), (x * .35, y * .5, 3.2), (x, y, z)], 5), np.linspace(.16, .06, 11), k=.12))
    t = solid("acacia", P, bark, None, .045); t.location = (7.2, 21, -.1); t.scale = (1.35,) * 3; old = COLL[0]; lv = sources("acl", [leaves(11, .17, i, hx("5E7A24"), hx("B9A63A"), .16) for i in range(4)], leafmat("acacia", HZ, .35, .3)); B = [((7.2 + 1.35 * x, 21 + 1.35 * y, -.1 + 1.35 * z), (1.35 * a, 1.35 * a * .8, .55)) for x, y, z, a in ((-2.4, .2, 4.5, 1.15), (-1.0, -.6, 4.85, 1.3), (.5, .5, 5.05, 1.45), (1.7, -.5, 4.8, 1.2), (2.9, .3, 4.45, 1.0))]; canopy("acacia_crown", B, 5200, lv, ground("core", "4A5A1E", "39461A", HZ), 1.5, 4, .3, .12)
    for i, (x, y, s) in enumerate(((-26, 62, 1.3), (-15, 78, 1.4), (31, 70, 1.4), (13, 95, 1.6))): q = bpy.data.objects.new("acacia_far", t.data); COLL[0].objects.link(q); q.location = (x, y, 0); q.scale = (s,) * 3; solid(f"farcrown{i}", [ell((x + s * a, y, s * b), (s * 1.7, s * 1.4, s * .42), k=.3) for a, b in ((-1.9, 4.5), (0, 4.95), (1.9, 4.5))], ground("core", "4A5A1E", "39461A", HZ), None, .14)
    for y, h, w, a, b, sd in ((85, 7, 120, "C9803F", "B56E3A", 3), (135, 17, 190, "B5735A", "A5654F", 8), (200, 32, 260, "9A6F86", "8A6480", 5)): ridge("hill", y, h, w, ground("hill" + a, a, b, (hx("F6A56C"), 60, 330, .72)), sd)
    clouds([((-44, 190, 33), 13), ((52, 190, 44), 14), ((-6, 195, 52), 9), ((88, 190, 27), 12), ((-95, 190, 48), 15), ((22, 195, 24), 6)], puff("FFD9A8", "F0808A", .45))
    r = np.random.default_rng(6); dust = np.stack([r.uniform(-2.6, 2.8, 170), r.uniform(-1.6, 3.4, 170), r.uniform(.15, 2.1, 170)], 1); V, F, _, _ = sculpt.mesh_parts([ell((0, 0, 0), .5)], .25); scatter("dust", sources("mote", [(V, F, np.ones((len(V), 3)))], glow("FFDFA0", 1.6)), dust, r.uniform(.003, .010, 170))
    rock = paint("A8744E", .85, .2, 2., .6); [setattr(solid(f"rock{i}", [ell((0, 0, 0), (.3 * s, .24 * s, .2 * s), k=.05), ell((.14 * s, .05, .02), (.2 * s, .2 * s, .13 * s), k=.05)], rock, None, .02), "location", (x, y, -.02)) for i, (x, y, s) in enumerate(((2.5, 1.5, 1.2), (-2.9, 2.6, 1.5), (2.95, 1.1, .6)))]
    fl = sources("redf", [flower("F0503C", "FFD24A", 8, .042, .30, "7E8A2C")], leafmat("flower", None, .3, .4, .1)); p.o["flower"] = scatter("flower", fl, [(1.42, -.42, 0), (1.5, -.30, 0), (-1.5, -.2, 0)], [1., .8, .9])
    sun(-32, 15, 7.5, (1, .56, .24), 1.5); area("key", (-3.4, -4.2, 3.4), (0, 0, .9), 330, 2.0, (1, .80, .58)); area("rim", (3.6, 2.6, 2.6), (.3, 0, .9), 170, 1.2, (1, .48, .34)); area("cool", (3.4, -3.4, 1.8), (.3, 0, .9), 38, 2.5, (.62, .70, 1)); return p.done()

# ================= 2 the sea =================
@memo
def water():
    m, n = kit.mat("sea"); P = n("NewGeometry").outputs["Position"]; y = n("SeparateXYZ", Vector=P).outputs[1]; v = n("Mapping", Vector=P, Scale=(.35, 1., 1.)).outputs[0]; a = n("TexNoise", Vector=v, Scale=.9, Detail=4., Distortion=.4).outputs["Fac"]; b = n("TexNoise", Vector=v, Scale=.16, Detail=2.).outputs["Fac"]
    c = n.ramp(n("MapRange", Value=y, From_Min=3., From_Max=70.).outputs[0], [(0, hx("4FD3C4")), (.18, hx("1FA6B8")), (.55, hx("1578A8")), (1, hx("2A86BC"))]); c = n.mix(n.ramp(a, [(.62, 0.), (.70, .85)]), c, hx("E9FBF6")); c = n.mix(n.ramp(b, [(.4, .35), (.6, 0.)]), c, hx("0E6A94"))
    out(n, haze(n, n("BsdfPrincipled", Base_Color=c, Roughness=.30, Specular_IOR_Level=.4, Normal=n("Bump", Strength=.45, Distance=.18, Height=a).outputs[0]).outputs[0], hx("BFE4F2"), 60, 320, .8)); return m
def fries_bag(p, loc, turn=0, s=1.):
    """a paper bag of fries, returns its empty"""
    e = sculpt.empty("fries"); e.location = loc; e.rotation_euler = (0, 0, math.radians(turn)); e.scale = (s, s, s); t = np.linspace(0, 1, 14); a = np.linspace(0, 2 * np.pi, 64, endpoint=False); V, K = [], []
    for z in np.concatenate([t, t[::-1]]):
        inn = len(V) >= 64 * 14; w, d = .072 + .022 * z - .004 * inn, .046 + .018 * z - .004 * inn
        for b in a: c, q = math.cos(b), math.sin(b); f = (abs(c) ** 5 + abs(q) ** 5) ** (-.2); zz = z * (.190 + (.010 if int(b * 64 / 6.283) % 4 < 2 else 0) * (z > .95)); V.append((w * c * f + .003 * math.sin(z * 9 + b * 3), d * q * f, zz)); K.append(hx("F4483C") if int((b + .05) / 6.2832 * 16) % 2 else hx("FFF7E8"))
    m, n_ = 28, 64; i = np.arange(m - 1)[:, None] * n_; j = np.arange(n_)[None]; F = np.stack([i + j, i + (j + 1) % n_, i + n_ + (j + 1) % n_, i + n_ + j], -1).reshape(-1, 4); put(new("bag", cloth("paper", .3, sheen=0., knit=0.), e), np.array(V), F, A(K), A(V)); r = np.random.default_rng(4); P = []
    for k in range(26): x, y = r.uniform(-.062, .062), r.uniform(-.034, .034); L = r.uniform(.12, .17); P.append(box((x * 1.15, y * 1.1, .19 + r.uniform(-.02, .035)), (.0085, .0085, L / 2), .003, rot(-y * 420 + r.uniform(-8, 8), x * 330 + r.uniform(-8, 8), r.uniform(0, 90)), col=hx(("FFC93C", "FFD65E", "F6AE2B")[k % 3]), k=.001))
    solid("fry", P, gloss("fry", .5, .15), e, .0045); return e
def seaside():
    p = Place("seaside"); sky(p, hx("1C6FE0"), hx("4FB0F5"), hx("C4ECFF"), hx("9FD6E6"), .9); wd, wd2 = wood("E0B27C", "B07C4C", 0, .8), wood("D9A56C", "A87246", 1, .8)
    X, Y = np.meshgrid(np.linspace(-260, 260, 60), np.concatenate([np.linspace(2.3, 40, 120), np.linspace(42, 420, 60)])); o = kit.mesh_grid("sea", X, Y, -.9 + .05 * np.sin(Y * 1.3 + X * .2) * (Y < 60), water()); bpy.context.scene.collection.objects.unlink(o); COLL[0].objects.link(o)
    for i in range(44): bx("plank", (-5.4 + i * .25, -.6, -.03), (.238, 5.2, .06), wd2, .008)
    bx("beam", (0, 2.0, -.16), (11.2, .14, .22), wood("B98352", "855633", 0), .01)
    wh = paint("FBF6EA", .4, .05, 4., .05, coat=.2)
    for i in range(9): x = -5 + i * 1.25; cyl("post", (x, 1.86, 0), .045, .86, wh, .012); lathe("knob", [(0, 0), (.03, .0), (.058, .04), (.058, .07), (.03, .105), (0, .11)], paint("F4483C", .35, .05, 4., .05, coat=.4), (x, 1.86, .86))
    for z, r_ in ((.80, .030), (.45, .018)): pipe("rail", bez([(-5.2 + i * 1.3, 1.86, z) for i in range(9)], 2), r_, wh)
    # bench: back rest towards us
    teal = wood("38B2A6", "23877F", 0, .7, .4, .3); iron = paint("2C3E50", .35, .05, 4., .1, metal=.4)
    for i in range(4): bx("seat", (.18, .30 + .125 * i, .415 - .006 * i), (2.05, .108, .038), teal, .014)
    for i, (z, y) in enumerate(((.56, .165), (.70, .135))): bx("back", (.18, y, z), (2.05, .034, .108), teal, .014, (-12, 0, 0))
    for x in (-.70, 1.06): pipe("leg", bez([(x, .10, .0), (x, .15, .30), (x, .20, .40), (x, .135, .735)], 6), .021, iron); pipe("legf", bez([(x, .20, .385), (x, .55, .385), (x, .72, .37), (x, .76, .0)], 6), .021, iron); pipe("arm", bez([(x, .15, .60), (x, .40, .63), (x, .66, .61), (x, .70, .40)], 6), .018, iron)
    p.o["fries"] = fries_bag(p, (.56, .40, .434), 12, 1.25)
    # lighthouse on its rock, boats
    IX, IY, k_ = 5.2, 62, .60
    for i in range(4): z0 = i * 1.6 * k_; r0 = (1.5 - .16 * i) * k_; cyl("lh", (IX, IY, z0 - .2), r0, 1.6 * k_, (paint("F4483C", .5, .06), paint("FFF7E8", .5, .05))[i % 2], .02, r2=r0 - .15 * k_)
    cyl("lhg", (IX, IY, 6.2 * k_), 1.25 * k_, .2 * k_, wh, .05); cyl("lhl", (IX, IY, 6.4 * k_), .62 * k_, 1.1 * k_, glow("FFE9A8", 1.6), .05); lathe("lhr", [(1.05 * k_, 0), (.95 * k_, .15 * k_), (.1, .95 * k_), (0, 1.25 * k_)], paint("F4483C", .5, .06), (IX, IY, 7.45 * k_)); solid("isle", [ell((0, 0, 0), (5.0, 3, 1.5), k=.5), ell((-2.9, 0, .1), (2.4, 2, 1.1), k=.5), ell((2.8, .5, .2), (2.4, 2.4, 1.6), k=.5)], ground("isle", "6DB14F", "A08B62", (hx("BFE4F2"), 60, 320, .8), .5), None, .16).location = (IX, IY, -1.3)
    for x, y, s, c in ((-9.5, 30, 1.3, "FFB90A"), (-17, 62, 1.6, "F4483C"), (3.0, 75, 1.5, "7B4FC9")):
        solid("hull", [ell((0, 0, .35), (1.3, .48, .55), col=hx("FFF7E8")), box((0, 0, 1.15), (2, 1, .7), .01, op="sub", k=.03, col=hx("C98B55"))], gloss("hullm", .4, .3), None, .05).location = (x, y, -1.0); cyl("mast", (x, y, -.6), .035, 3.2, wh); V = np.array([(x + .08, y, 0.0), (x + 1.25, y, .05), (x + .65, y + .16, .9), (x + .08, y, 2.4), (x - .08, y, .1), (x - .9, y, .12), (x - .45, y + .14, .8), (x - .08, y, 2.0)]); q = new("sail", paint(c, .8, .05, 2., 0., .2)); me = q.data; me.from_pydata([tuple(v) for v in V], [], [(0, 1, 2), (0, 2, 3), (1, 3, 2), (4, 6, 5), (4, 7, 6), (5, 6, 7)]); me.update()
    clouds([((-88, 300, 17), 15), ((-22, 310, 23), 13), ((38, 300, 13), 11), ((104, 300, 26), 19), ((-165, 300, 30), 20)], puff("FFFFFF", "A9CBE8", .42))
    # street furniture so that no corner is empty
    lp = (-1.75, 1.15); cyl("lampfoot", (*lp, 0), .10, .16, iron, .03, r2=.06); pipe("lamppost", bez([(lp[0], lp[1], .1), (lp[0], lp[1], 1.5), (lp[0], lp[1], 2.5)], 4), .032, iron); lathe("lamphead", [(0, 0), (.09, .0), (.15, .30), (.19, .31), (.10, .42), (.03, .47), (0, .53)], paint("FFF3CF", .3, .02, 4., 0., emit=.25), (*lp, 2.48))
    pot = lathe("pot", [(0, 0), (.20, 0), (.27, .34), (.30, .34), (.30, .40), (.25, .40), (.23, .33), (0, .33)], paint("E2725B", .7, .1), (1.95, .75, 0)); lv = sources("potl", [leaves(9, .11, i, hx("2F8A4A"), hx("7CC75A"), .08) for i in range(3)], leafmat("green")); canopy("potbush", [((1.95, .75, .52), (.29, .27, .24)), ((2.1, .72, .66), (.17, .17, .16))], 420, lv, ground("corg", "2C6A35", "24552C"), .85, 3, .05, .03); r = np.random.default_rng(1); scatter("potflowers", sources("pf", [flower("FF6FA0", "FFE08A", 7, .05, .10), flower("FFFFFF", "FFC23C", 8, .045, .10)], leafmat("flower", None, .3, .4, .1)), [(1.95 + .26 * math.cos(a) * q, .75 + .24 * math.sin(a) * q, .62 + .14 * (1 - q)) for a, q in zip(r.uniform(0, 6.28, 26), r.uniform(.2, 1, 26))], 1., np.stack([r.normal(.45, .3, 26), r.normal(0, .4, 26), r.uniform(0, 6, 26)], 1))
    sun(-128, 42, 5.2, (1, .93, .80), 1.5); area("rim", (3.2, 3.4, 3.2), (.2, .3, 1), 150, 1.6, (1, .86, .66)); area("fill", (2.6, -3.8, 1.8), (.2, .2, .9), 85, 2.6, (1, .91, .80)); return p.done()

# ================= 3 the classroom =================
def beam(P0, P1, w, col, e):
    """a soft shaft of light: a card that only adds light"""
    m, n = kit.mat("beam"); u = n("SeparateXYZ", Vector=attr(n, "rest").outputs["Vector"]); a = n.math("MULTIPLY", n.ramp(u.outputs[0], [(0, 0.), (.3, 1.), (.7, 1.), (1, 0.)]), n.ramp(u.outputs[1], [(0, .85), (.7, .3), (1, 0.)])); a = n.math("MULTIPLY", n.math("MULTIPLY", a, e), n("LightPath").outputs["Is Camera Ray"]); out(n, n("AddShader", i0=n("BsdfTransparent").outputs[0], i1=n("Emission", Color=(*col, 1), Strength=a).outputs[0]).outputs[0])
    a_, b = np.array(P0), np.array(P1); W = np.array([w / 2, 0, 0]); o = new("beam", m); put(o, [a_ - W, a_ + W, b + W * 1.15, b - W * 1.15], [(0, 1, 2, 3)], np.ones((4, 3), "f4"), A([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])); o.visible_shadow = False; o.visible_diffuse = False; o.visible_glossy = False; return o
def desk(x, y, turn=0, top=("E9B878", "BC8248"), chair="3E8FC4", ch=True):
    e = sculpt.empty("desk"); e.location = (x, y, 0); e.rotation_euler = (0, 0, math.radians(turn)); st = paint("5B6B7C", .35, .05, 4., .05, metal=.5); bx("top", (0, 0, .665), (.92, .56, .035), wood(*top, 0, .8), .014, parent=e); bx("tray", (0, .0, .60), (.80, .44, .07), paint(chair, .5, .06), .014, parent=e)
    for q in (-1, 1): pipe("dl", bez([(q * .38, -.20, .62), (q * .40, -.22, .30), (q * .41, -.24, .012)], 3), .017, st, e); pipe("dl", bez([(q * .38, .20, .62), (q * .40, .22, .30), (q * .41, .24, .012)], 3), .017, st, e)
    if ch: chair_(0, .62, e, chair)
    return e
def chair_(x, y, e, c):
    st = paint("5B6B7C", .35, .05, 4., .05, metal=.5); m = paint(c, .4, .05, 4., .05, coat=.2); bx("cs", (x, y, .385), (.38, .36, .03), m, .014, parent=e); bx("cb", (x, y + .20, .66), (.36, .028, .18), m, .013, (-6, 0, 0), parent=e)
    for q in (-1, 1): pipe("cl", bez([(x + q * .16, y - .15, .375), (x + q * .17, y - .17, .01)], 3), .013, st, e); pipe("cl", bez([(x + q * .16, y + .20, .01), (x + q * .16, y + .17, .38), (x + q * .15, y + .21, .72)], 5), .013, st, e)
def classroom():
    p = Place("classroom"); sky(p, hx("4FB0F5"), hx("8FD2FA"), hx("DDF5FF"), hx("CFE6C8"), .8); wall = paint("F3D9A4", .85, .05, 1.2, .08); low = paint("3FA79B", .6, .06, 1.5, .08); trim = paint("FFF6E3", .5, .04, 3., .05)
    m, n = kit.mat("parquet"); P = n("NewGeometry").outputs["Position"]; b = n("TexBrick", Vector=P, Scale=1.6, Color1=(*hx("D99B5C"), 1), Color2=(*hx("C07F45"), 1), Mortar=(*hx("8A5530"), 1), Mortar_Size=.006, Brick_Width=.75, Row_Height=.13); nz = n("TexNoise", Vector=n("Mapping", Vector=P, Scale=(2, 22, 1)).outputs[0], Scale=2., Detail=4.).outputs["Fac"]; out(n, n("BsdfPrincipled", Base_Color=n.mix(n.ramp(nz, [(.35, .35), (.65, 0.)]), b.outputs[0], hx("8A5530")), Roughness=.32, Coat_Weight=.2, Coat_Roughness=.15).outputs[0]); bx("floor", (0, -.6, -.05), (9, 7.2, .1), m, 0)
    yb, W, H = 2.55, 1.02, 2.15; xs = (-2.55, -1.05, 1.95, 3.45); z0 = .86; bx("panel", (.45, yb + .1, 1.95), (1.1, .2, 2.2), wall, 0)
    bx("under", (0, yb + .1, .42), (9, .2, .84), low, 0); bx("over", (0, yb + .1, 3.45), (9, .2, .9), wall, 0); bx("sill", (0, yb - .05, .86), (9, .30, .05), trim, .015); bx("ceil", (0, -.6, 3.9), (9, 7.2, .1), trim, 0)
    for i in range(6): x = -3.3 + i * 1.5; bx("pier", (x, yb + .1, 1.95), (.48, .2, 2.2), wall, 0)
    for x in xs:
        for dx in (-.5, 0, .5): bx("fr", (x + dx, yb + .02, z0 + H / 2), (.045, .06, H), trim, .01)
        for z in (z0 + .03, z0 + H * .62, z0 + H - .02): bx("fr", (x, yb + .02, z), (1.04, .06, .05), trim, .01)
    bx("left", (-3.75, -.6, 2), (.1, 7.2, 4), wall, 0); bx("leftlow", (-3.69, -.6, .42), (.04, 7.2, .84), low, 0); bx("leftrail", (-3.67, -.6, .86), (.05, 7.2, .05), trim, .012); bx("right", (4.4, -.6, 2), (.1, 7.2, 4), wall, 0)
    # blackboard between the windows with the joke of the room
    bc = (.30, yb - .02, 1.70); bx("board", bc, (1.42, .04, 1.16), paint("1F5B4C", .75, .12, 1.4, .1), .008); [bx("bf", (bc[0], yb - .035, bc[2] + z), (1.52, .07, .065), wood("C98B4E", "9A6233", 0), .012) for z in (-.60, .60)]; [bx("bf", (bc[0] + x, yb - .035, bc[2]), (.065, .07, 1.22), wood("C98B4E", "9A6233", 2), .012) for x in (-.73, .73)]; ck = paint("F7F4E8", .95, .1, 30., 0., emit=.25); text("EYES\nON YOUR\nOWN PAPER!", (bc[0], yb - .045, bc[2] + .02), .225, ck, (90, 0, 0), .001); bx("chalk", (.72, yb - .08, 1.145), (.09, .02, .02), ck, .008)
    # outside: sunlit trees and hill, bright like a real window
    lv = sources("cl", [leaves(9, .22, i, hx("4E9A3E"), hx("A8D65A"), .16) for i in range(3)], leafmat("outside", (hx("D3F2B8"), 2, 16, .78))); canopy("outtree", [((-3.6, 7.5, .7), 1.5), ((-1.6, 8.6, .2), 1.3), ((2.4, 8, .4), 1.5), ((4.8, 9, 1.0), 1.7), ((.6, 9.5, .0), 1.3)], 3000, lv, ground("corgo", "2C6A35", "24552C", (hx("B8E29A"), 2, 16, .78)), 1.4, 7, .2, .12); bx("lawn", (0, 12, -.4), (40, 18, .1), ground("lawn", "7CC75A", "5DA947"), 0)
    # things: desks behind, shelf, globe, plants, bunting, papers, bags
    for x, y, c in ((-2.35, 1.35, "E2725B"), (-.75, 1.45, "3E8FC4"), (.95, 1.40, "FFB43A"), (2.6, 1.35, "3E8FC4")): desk(x, y, 90 if 0 else -90 + 180, chair=c)
    wsh = wood("D9A05E", "A86F3A", 0);
    for z in (.02, .42, .82): bx("shelf", (3.2, 2.18, z + .02), (1.7, .36, .03), wsh, .008)
    r = np.random.default_rng(5); cols = ("E8443A", "FFB43A", "3E8FC4", "7B4FC9", "35B27C", "FFF1D6")
    for z in (.055, .455):
        x = 2.42
        while x < 3.95: w = r.uniform(.03, .06); h = r.uniform(.20, .31); bx("book", (x + w / 2, 2.15, z + h / 2), (w * .94, .22, h), paint(cols[r.integers(6)], .6, .05), .006, (0, r.normal(0, 1.5), 0)); x += w + .003
    lathe("globefoot", [(0, 0), (.09, 0), (.08, .02), (.02, .04), (.015, .10), (0, .10)], wood("8A5530", "5E3820", 2), (2.75, 2.12, .885)); m, n = kit.mat("globe"); f = n("TexNoise", Vector=n("TexCoord").outputs["Object"], Scale=7., Detail=3.).outputs["Fac"]; out(n, n("BsdfPrincipled", Base_Color=n.ramp(f, [(.50, hx("2C86C9")), (.52, hx("6FBF5A")), (.62, hx("D9C066"))]), Roughness=.25, Coat_Weight=.5).outputs[0]); solid("globe", [ell((0, 0, 0), .145)], m, None, .012).location = (2.75, 2.12, 1.13)
    for x in (-1.75, 1.62): lathe("pot", [(0, 0), (.075, 0), (.10, .14), (.11, .14), (.11, .17), (.09, .17), (.08, .13), (0, .13)], paint("E2725B", .7, .1), (x, 2.44, .885)); canopy("plant%d" % x, [((x, 2.44, 1.16), (.15, .14, .15))], 90, lv, ground("corg", "2C6A35", "24552C"), .42, 3, .04, .03)
    for i in range(19): x = -3.6 + i * .42; z = 3.02 - .16 * math.sin((i % 6) / 6 * math.pi); q = new("flag", paint(cols[i % 5], .8, .04)); q.data.from_pydata([(x - .13, 2.30, z), (x + .13, 2.30, z), (x, 2.28, z - .26)], [], [(0, 1, 2)]); q.data.update()
    pipe("string", bez([(-3.65 + i * .42, 2.30, 3.02 - .16 * math.sin((i % 6) / 6 * math.pi)) for i in range(19)], 2), .006, trim)
    p.o["deskA"] = desk(-1.02, -.05, -90, chair="E2725B"); p.o["deskB"] = desk(.62, -.05, -90, chair="3E8FC4")
    pp = paint("FFFDF5", .8, .02, 4., 0.); ink = paint("3B5BA9", .8, .02)
    for x, y, t, nm in ((-1.06, -.10, 82, "paperA"), (.60, -.06, 94, "paperB")):
        q = bx(nm, (x, y, .6845), (.24, .33, .003), pp, 0, (0, 0, t - 90)); p.o[nm] = q
        for i in range(9 if nm == "paperB" else 2): bx("line", (0, .12 - .028 * i, .0022), (.18 - .05 * (i % 3 == 2), .0075, .0008), ink, 0, parent=q)
    for x, y, a in ((-1.10, .22, 20), (.40, .20, -30)): cyl("pencil", (x, y, .6935), .0065, .17, paint("FFB43A", .4, .03, coat=.3), .002, (90, 0, a), n=8)
    bx("eraser", (.45, -.27, .694), (.055, .03, .02), paint("FF7FA0", .6, .03), .007, (0, 0, 20)); [bx("bk", (-1.28 + .01 * i, .16 + .015 * i, .70 + .032 * i), (.20, .27, .030), paint(c, .55, .05), .006, (0, 0, 6 - 9 * i)) for i, c in enumerate(("7B4FC9", "35B27C"))]
    for x, y, c, c2 in ((-.60, -.62, "35B27C", "247D57"), (1.9, .55, "F4483C", "B5302A")): solid("bag" + c, [box((0, 0, .20), (.155, .095, .20), .075, col=hx(c)), box((0, -.095, .12), (.115, .045, .085), .035, col=hx(c2), k=.008), box((0, -.060, .315), (.158, .052, .075), .035, col=hx(c2), k=.006), box((0, -.118, .245), (.020, .010, .030), .006, col=hx("FFC23C"), k=.002), tube(bez([(-.05, .02, .38), (0, .02, .46), (.05, .02, .38)], 6), .014, col=hx(c2), k=.01)], cloth("bagc", 1.), None, .012).location = (x, y, 0)
    sun(24, 34, 9., (1, .87, .66), 1.2)
    for x in xs[:3]: beam((x, 2.45, 2.75), (x - 1.30, -.55, .30), .95, (1, .86, .60), .30)
    for x in xs[:3]: area("win", (x, 2.4, 2.0), (x * .5, 0, .6), 60, 1.0, (.86, .94, 1), 2.0)
    area("key", (1.6, -3.4, 2.9), (-.2, 0, .9), 150, 1.8, (1, .90, .76)); area("fill", (-2.9, -2.8, 2.0), (-.2, 0, .8), 45, 2.4, (.80, .88, 1)); return p.done()

# ================= 4 the garden =================
def green_src(name, h, seed=0, c=("2F7A32", "9BD85A"), hz=None, n=30, w=.0075, lean=.8): return sources(name, [blades(n, h, w, .13, lean, seed + i, hx(c[0]), hx(c[1])) for i in range(4)], leafmat("lawn" + name, hz, .4, .62, .35))
def garden():
    p = Place("garden"); p.exposure = .1; HZ = (hx("CFEAF2"), 14, 90, .7); sky(p, hx("1F78E4"), hx("58B6F6"), hx("C9EEFF"), hx("BFE3C0"), .9); g = lambda x, y: .06 * np.sin(x * .5) * np.cos(y * .4) - .02 + .35 * np.clip((y - 5) / 9, 0, 1) ** 2
    field_mesh("ground", g, ground("lawn2", "5DA947", "3F7F36", HZ), 45); src = green_src("lawn", .115, hz=HZ); tr = (-.75, 1.15); cl = lambda x, y: np.hypot(x - tr[0], y - tr[1]) > .55
    scatter("lawn", src, disc_pts(15000, 0, 8.5, .62, 1, g, cl), 1.); scatter("lawnfar", src, disc_pts(6000, 8, 24, .8, 2, g), 2.1); r = np.random.default_rng(2); fl = sources("gf", [flower("FFFFFF", "FFC23C", 11, .030, .15), flower("FF7FA8", "FFE08A", 8, .032, .17), flower("FFD23C", "F08A2A", 9, .027, .13)], leafmat("flower", None, .3, .4, .1)); scatter("flowers", fl, disc_pts(420, .9, 7.5, .7, 3, g, cl), r.uniform(.8, 1.2, len(disc_pts(420, .9, 7.5, .7, 3, g, cl))))
    # the tree
    bk, n = kit.mat("bark"); P = n("TexCoord").outputs["Object"]; f = n("TexNoise", Vector=n("Mapping", Vector=P, Scale=(6, 6, .9)).outputs[0], Scale=1.6, Detail=5., Distortion=1.2).outputs["Fac"]; out(n, n("BsdfPrincipled", Base_Color=n.ramp(f, [(.32, hx("5A3524")), (.52, hx("9A6440")), (.72, hx("C08A5A"))]), Roughness=.8, Specular_IOR_Level=.2, Normal=n("Bump", Strength=.8, Distance=.05, Height=f).outputs[0]).outputs[0]); T = [tube(bez([(0, 0, -.2), (.02, .02, .7), (-.02, .05, 1.7), (.06, .1, 2.9)], 5), np.interp(np.linspace(0, 1, 16), [0, .25, .6, 1], [.52, .40, .36, .34]), k=.1)]
    for i in range(7): a = i * .9 + .3; T.append(tube(bez([(.22 * math.cos(a), .22 * math.sin(a), .42), (.52 * math.cos(a), .52 * math.sin(a), .10), (.95 * math.cos(a + .15), .95 * math.sin(a + .15), -.06)], 5), np.linspace(.17, .05, 11), k=.14))
    for x, y, z, r_ in ((-1.9, .1, 3.6, .17), (1.8, .4, 3.7, .18), (.3, 1.6, 4.2, .16), (-.9, -.5, 4.3, .15), (1.0, -.7, 4.3, .14)): T.append(tube(bez([(.02, .06, 2.2), (x * .45, y * .5, 3.0), (x, y, z)], 5), np.linspace(r_ * 1.35, r_ * .7, 11), k=.14))
    T.append(ell((.10, -.40, 1.75), (.085, .10, .115), op="sub", k=.05)); t = solid("tree", T, bk, None, .03); t.location = (*tr, 0); lv = sources("tl", [leaves(10, .17, i, hx("3E8F35"), hx("A5DB55"), .14) for i in range(4)], leafmat("tree", None, .45, .3)); core = ground("corg", "2C6A35", "24552C")
    canopy("crown", [((tr[0] + x, tr[1] + y, z), r_) for x, y, z, r_ in ((-2.0, .2, 3.9, 1.05), (-1.0, -.5, 4.5, 1.1), (.2, .4, 5.0, 1.3), (1.2, -.6, 4.5, 1.1), (2.1, .4, 3.9, 1.05), (.3, 1.7, 4.4, 1.2))], 7000, lv, core, 1.25, 1, .2, .08)
    canopy("lowbranch", [((1.0, .75, 2.62), (.75, .5, .30)), ((1.85, .95, 2.52), (.60, .5, .30)), ((-2.3, .9, 2.66), (.8, .5, .30)), ((-3.1, 1.2, 2.55), (.6, .5, .3))], 900, lv, core, .85, 14, .1, .06)
    # hedge, bushes, fence, house corner, laundry
    canopy("hedge", [((x, 6.6 + .25 * math.sin(x), .75), (.95, .6, .85)) for x in np.arange(-8, 9, 1.15)], 6500, lv, core, 1.05, 5, .2, .08); canopy("bushA", [((1.75, 1.75, .34), (.52, .42, .44)), ((2.30, 1.85, .30), (.46, .40, .40)), ((1.35, 1.95, .24), (.34, .32, .30))], 1700, lv, core, .72, 6, .08, .04); canopy("bushC", [((-3.3, 2.7, .45), (.75, .6, .6)), ((-4.2, 2.9, .4), (.7, .6, .55))], 1500, lv, core, .85, 8, .1, .05)
    r = np.random.default_rng(3); B = [((1.75, 1.75, .34), (.52, .42, .44)), ((2.30, 1.85, .30), (.46, .40, .40))]; P, R = [], []
    for c, q in B:
        for _ in range(16): d = np.array([r.uniform(-.8, .8), -abs(r.uniform(.3, 1)), r.uniform(0, 1)]); d /= np.linalg.norm(d); P.append(np.array(c) + d * np.array(q) * 1.0); R.append(tuple(Vector(d).to_track_quat("Z", "Y").to_euler()))
    scatter("roses", sources("ro", [flower("FF5A78", "FFD24A", 7, .055, .09)], leafmat("flower", None, .3, .4, .1)), P, 1., np.array(R)); wh = paint("FFF9EC", .5, .05, 4., .08)
    for i in range(46): x = -7.9 + i * .35; q = solid("picket", [box((0, 0, .42), (.075, .018, .42), .012), ell((0, 0, .84), (.075, .018, .10), k=.02)], wh, None, .014, "picket"); q.location = (x, 5.35, .02 + .0)
    for z in (.28, .66): bx("frail", (0, 5.39, z), (16.2, .035, .08), wh, .01)
    hs = (5.6, 9.2); bx("house", (hs[0], hs[1], 1.7), (4.6, 3, 3.6), paint("F7C873", .85, .05, 1., .1), .02); [bx("roof", (hs[0] + q * 1.32, hs[1], 4.25), (3.35, 3.7, .16), paint("D9533F", .7, .12, 3., .3), .03, (0, q * 34, 0)) for q in (-1, 1)]; gb = new("gable", paint("F7C873", .85, .05, 1., .1)); gb.data.from_pydata([(hs[0] - 2.3, hs[1] - 1.49, 3.5), (hs[0] + 2.3, hs[1] - 1.49, 3.5), (hs[0], hs[1] - 1.49, 5.05)], [], [(0, 1, 2)]); gb.data.update()
    for x in (-1.1, 1.0): bx("wf", (hs[0] + x, hs[1] - 1.5, 2.35), (1.05, .10, 1.15), wh, .02); bx("wg", (hs[0] + x, hs[1] - 1.54, 2.35), (.86, .06, .96), paint("8CCBF2", .08, .1, 1., 0., coat=.5), .01); bx("wm", (hs[0] + x, hs[1] - 1.58, 2.35), (.05, .04, .96), wh, .01); bx("wm", (hs[0] + x, hs[1] - 1.58, 2.35), (.86, .04, .05), wh, .01); bx("wb", (hs[0] + x, hs[1] - 1.62, 1.72), (1.1, .22, .18), paint("3FA79B", .6, .05), .02)
    pw = wood("B98352", "855633", 2); [cyl("lp", (x, 3.55, 0), .035, 1.75, pw, .01) for x in (-5.0, -1.9)]; pipe("line", bez([(-5.0, 3.55, 1.68), (-3.45, 3.55, 1.60), (-1.9, 3.55, 1.68)], 8), .008, wh)
    for x, w, h, c in ((-4.35, .85, .95, "FFFFFF"), (-3.40, .75, .80, "FF8FA8"), (-2.52, .70, .95, "7CC4F0")): u = np.linspace(-.5, .5, 26); v = np.linspace(0, 1, 18); U, V_ = np.meshgrid(u, v); o = kit.mesh_grid("sheet", x + U * w, 3.55 + .05 * np.sin(U * 17 + x) * V_ + .03 * np.sin(V_ * 5 + U * 4), 1.62 - V_ * h, paint(c, .9, .04, 2., .05, .3)); bpy.context.scene.collection.objects.unlink(o); COLL[0].objects.link(o)
    sw = (.95, 1.55); [pipe("rope", [(sw[0] + q * .20, sw[1], .52), (sw[0] + q * .19, sw[1], 2.0), (sw[0] + q * .17, sw[1], 3.6)], .010, paint("E8D3A6", .9, .1)) for q in (-1, 1)] if 0 else None
    bc = (-2.15, .95); st = wood("C98B4E", "8E5C34", 2, .8); lathe("barrel", [(0, .02), (.25, .02), (.30, .22), (.315, .37), (.30, .52), (.25, .72), (.22, .72), (.22, .66), (0, .66)], st, (*bc, 0)); [lathe("hoop", [(r_ + .004, z - .022), (r_ + .012, z - .02), (r_ + .012, z + .02), (r_ + .004, z + .022)], paint("5B6B7C", .35, .05, 4., .05, metal=.7), (*bc, 0)) for r_, z in ((.285, .15), (.285, .59))]
    solid("ball", [ell((0, 0, 0), .16)], cloth("ballc", .2, stripe=hx("FFFFFF"), period=.10, sheen=0., knit=0.) if 0 else paint("F4483C", .35, .03, 2., 0., coat=.5), None, .014).location = (.62, -.35, .15); clouds([((-46, 150, 27), 11), ((22, 150, 25), 10), ((62, 150, 30), 11), ((-92, 150, 32), 13)], puff("FFFFFF", "B5D3EA", .42)); ridge("hill", 40, 6, 60, ground("ghill", "6DB14F", "4F9040", HZ), 4)
    sun(-142, 46, 5.4, (1, .91, .74), 1.6); area("key", (-2.4, -3.8, 2.6), (.1, .5, .9), 120, 1.8, (1, .90, .72)); area("rim", (3.4, 4.2, 3.0), (.2, .6, .9), 170, 1.6, (1, .88, .62)); area("fill", (3.4, -3.2, 1.6), (.4, .6, .8), 34, 2.4, (.72, .86, 1)); return p.done()

# ================= 5 the bedroom =================
def bedroom():
    p = Place("bedroom"); p.exposure = .35; sky(p, hx("16205A"), hx("2A3A8C"), hx("4A5AB8"), hx("2A3A8C"), .35, stars=True); wall = paint("3F55A8", .9, .06, 1.2, 0., h2="37499A"); yb = 2.05
    bx("wallB", (-2.75, yb + .1, 1.6), (1.5, .2, 3.4), wall, 0); bx("wallB", (1.35, yb + .1, 1.6), (4.5, .2, 3.4), wall, 0); bx("wallBu", (-1.45, yb + .102, .45), (1.3, .2, 1.1), wall, 0); bx("wallBo", (-1.45, yb + .102, 2.95), (1.3, .2, .7), wall, 0); bx("wallL", (-3.1, 0, 1.6), (.1, 6, 3.4), wall, 0); bx("wallR", (3.1, 0, 1.6), (.1, 6, 3.4), wall, 0); bx("skirt", (0, yb - .02, .06), (6.2, .04, .12), paint("6F86D0", .6, .05), .01)
    bx("subfloor", (0, -.4, -.10), (7, 6, .06), paint("2A1C34", .9, .05), 0)
    for i in range(26): bx("fl", (-3.05 + i * .245, -.4, -.03), (.236, 5.2, .06), wood("7C5A72", "573E58", 1, .8, .4), .006)
    tr = paint("8FA6E8", .5, .04); [bx("wf", (x, yb + .02, 1.80), (.06, .10, 1.66), tr, .012) for x in (-2.03, -1.45, -.87)]; [bx("wf", (-1.45, yb + .02, z), (1.2, .10, .06), tr, .012) for z in (1.0, 1.85, 2.60)]; bx("sill", (-1.45, yb - .06, .985), (1.35, .22, .05), tr, .015)
    m, n = kit.mat("moon"); f = n("TexVoronoi", Vector=n("TexCoord").outputs["Object"], Scale=2.2).outputs[0]; out(n, n("Emission", Color=n.ramp(f, [(.18, hx("E6DDB0")), (.32, hx("FFF8DC"))]), Strength=1.9).outputs[0]); q = solid("moon", [ell((0, 0, 0), 1.0)], m, None, .08); q.location = (-8.3, 12.5, 3.5); q.scale = (.62,) * 3
    ridge("nighthill", 20, 3.4, 26, glow("1B2766", 1.), 4); bx("nightground", (0, 23, -1.1), (90, 40, .1), glow("16205A", 1.), 0)
    for q in (-1, 1): x = -1.52 + q * .76; u = np.linspace(-.5, .5, 120); v = np.linspace(0, 1, 14); U, V_ = np.meshgrid(u, v); o = kit.mesh_grid("curtain", x + U * .42 * (1 - .22 * np.sin(V_ * math.pi)), yb - .16 + .045 * np.sin(U * 38), 2.86 - V_ * 1.92, paint("7B4FC9", .9, .06, 2., .05, .4)); bpy.context.scene.collection.objects.unlink(o); COLL[0].objects.link(o)
    pipe("rod", [(-2.55, yb - .16, 2.88), (-1.4, yb - .16, 2.88), (-.35, yb - .16, 2.88)], .018, paint("FFC23C", .3, .03, metal=.6))
    # bed: head end at the wall
    wd = wood("C98253", "8E5236", 0, .8); bw = 1.28; bx("frame", (0, .72, .27), (bw + .10, 2.36, .22), wd, .03); [cyl("bp", (q * (bw / 2 + .03), y, 0), .05, h, wd, .02) for q in (-1, 1) for y, h in ((-.44, .50), (1.90, 1.0))]; solid("head", [box((0, 0, .72), (bw / 2 + .02, .035, .30), .03), box((0, 0, 1.0), (.36, .030, .055), .02, k=.03), box((0, 0, 1.03), (.20, .030, .080), .02, k=.03), tube(bez([(-.60, 0, .99), (-.34, 0, 1.06), (0, 0, 1.12), (.34, 0, 1.06), (.60, 0, .99)], 8), .036, k=.02)], wd, None, .009).location = (0, 1.92, 0); solid("matt", [box((0, 0, 0), (bw / 2, 1.13, .11), .07, col=hx("F4F1FF"))], cloth("sheet", .5, sheen=.3), None, .02).location = (0, .74, .44)
    # pillow with a dent for the head
    def pil(d): return [box((0, 0, 0), (.41, .27, .085), .075, col=hx("FFF6F0"), k=.05), ell((0, 0, .035), (.33, .20, .095), col=hx("FFF6F0"), k=.05)] + [tube([(a, b, 0), (a * 1.08, b * 1.10, .0)], [.05, .012], col=hx("FFF6F0"), k=.05) for a in (-.38, .38) for b in (-.24, .24)] + ([ell((0, -.03, .34), (.33, .30, .31), op="sub", k=.07, col=None)] if d else [])
    p.o["pillow"] = solid("pillow", pil(True), cloth("pillow", .5, sheen=.3), None, .014); p.o["pillow"].location = (0, 1.52, .62)
    # quilt draped over the sleeper
    X, Y = np.meshgrid(np.linspace(-.86, .86, 170), np.linspace(-.52, 1.12, 160)); body = lambda y: np.interp(y, [-.5, -.42, -.12, .0, .5, .85, 1.12], [.02, .06, .27, .30, .33, .40, .42]); bz = np.sqrt(np.clip(1 - (X / (.30 + body(Y) * .35)) ** 2, 0, 1)) ** 1.2 * body(Y) * 1.05; e = np.abs(X) - bw / 2; Z = .575 + bz + .010 * np.sin(X * 23 + Y * 9) * np.sin(Y * 17) + .012 * np.sin(Y * 31 + X * 6) * (np.abs(X) < .5); Z = np.where(e > -.04, Z - np.clip(e + .04, 0, 1) ** 1.3 * 2.3, Z); Z = np.maximum(Z, .22 + .02 * np.sin(Y * 14)); X2 = np.where(e > .02, np.sign(X) * (bw / 2 + .055 + .022 * np.sin(Y * 15)), X); Z[-1] -= .035; Z[-2] -= .012; Y2 = Y.copy(); Z[0] -= .22; Z[1] -= .12; Z[2] -= .04
    m, n = kit.mat("quilt"); u = n("SeparateXYZ", Vector=n("TexCoord").outputs["Object"]); M = n.math; ix, iy = M("FLOOR", M("DIVIDE", u.outputs[0], .215)), M("FLOOR", M("DIVIDE", u.outputs[1], .215)); w = n("TexWhiteNoise", noise_dimensions="2D", Vector=n("CombineXYZ", i0=ix, i1=iy).outputs[0]).outputs["Value"]; rp = n("ValToRGB"); c = n.ramp(w, [(0, hx("F2A03C")), (.2, hx("E2604C")), (.4, hx("F6D27A")), (.6, hx("3FA79B")), (.8, hx("F7EBD6"))]); [setattr(x.color_ramp, "interpolation", "CONSTANT") for x in m.node_tree.nodes if x.bl_idname == "ShaderNodeValToRGB"]
    def seam(o_): f_ = M("FRACT", M("DIVIDE", o_, .215)); return M("MINIMUM", f_, M("SUBTRACT", 1., f_))
    s = n("MapRange", Value=M("MINIMUM", seam(u.outputs[0]), seam(u.outputs[1])), From_Max=.16, interpolation_type="SMOOTHSTEP").outputs[0]; out(n, n("BsdfPrincipled", Base_Color=c, Roughness=.9, Sheen_Weight=.4, Normal=n("Bump", Strength=.8, Distance=.02, Height=s).outputs[0]).outputs[0]); o = kit.mesh_grid("quilt", X2, Y2, Z, m); bpy.context.scene.collection.objects.unlink(o); COLL[0].objects.link(o); sd = o.modifiers.new("t", "SOLIDIFY"); sd.thickness = .035; sd.offset = 1; p.o["quilt"] = o
    # bedside: table, warm lamp, clock, book
    tb = (1.13, 1.55); bx("tbtop", (*tb, .56), (.52, .46, .04), wd, .015); bx("tbbody", (*tb, .38), (.46, .40, .30), wd, .02); cyl("knob", (tb[0], tb[1] - .20, .40), .022, .03, paint("FFC23C", .3, .03, metal=.6), .008, (90, 0, 0)); [cyl("tl", (tb[0] + a, tb[1] + b, 0), .02, .25, wd, .005) for a in (-.19, .19) for b in (-.15, .15)]
    lx, ly = tb[0] + .06, tb[1] + .05; lathe("lampb", [(0, 0), (.085, 0), (.09, .02), (.05, .06), (.085, .13), (.06, .22), (.02, .25), (.016, .32), (0, .32)], paint("E2604C", .3, .04, 4., 0., coat=.5), (lx, ly, .58)); sh, n = kit.mat("shade"); out(n, n("AddShader", i0=n("BsdfTranslucent", Color=(*hx("FFDDA0"), 1)).outputs[0], i1=n("Emission", Color=(*hx("FFB45A"), 1), Strength=1.5).outputs[0]).outputs[0]); lathe("shade", [(.17, 0), (.10, .20)], sh, (lx, ly, .84)); lathe("shr", [(.172, -.004), (.176, 0), (.172, .008), (.166, 0)], paint("E2604C", .5, .03), (lx, ly, .84))
    lamp("bulb", (lx, ly, .93), 26, .05, (1, .60, .26)); q = solid("clock", [ell((0, 0, .062), (.06, .035, .06), col=hx("3FA79B")), ell((0, -.030, .062), (.047, .012, .047), col=hx("FFFBEA"), k=.002), ell((-.035, 0, .125), (.022, .02, .018), col=hx("FFC23C"), k=.004), ell((.035, 0, .125), (.022, .02, .018), col=hx("FFC23C"), k=.004), tube([(0, -.044, .062), (0, -.044, .092)], .003, col=hx("2A1712"), k=.001), tube([(0, -.044, .062), (.022, -.044, .055)], .003, col=hx("2A1712"), k=.001)], gloss("gloss"), None, .004); q.location = (tb[0] - .15, tb[1] - .10, .58); [bx("bbook", (tb[0] - .13 + .0 * i, tb[1] - .06, .0), (.01, .01, .01), wd, 0) for i in ()]
    # rug, slippers, poster, toy box, stars on the wall
    m, n = kit.mat("rug"); d = n("VectorMath", operation="LENGTH", i0=n("TexCoord").outputs["Object"]).outputs["Value"]; out(n, n("BsdfPrincipled", Base_Color=n.mix(n("MapRange", Value=n.math("PINGPONG", d, .16), From_Min=.075, From_Max=.085).outputs[0], hx("E2604C"), hx("F6D27A")), Roughness=1., Sheen_Weight=.5, Normal=n("Bump", Strength=.6, Distance=.02, Height=n("TexNoise", Vector=n("TexCoord").outputs["Object"], Scale=60.).outputs["Fac"]).outputs[0]).outputs[0]); lathe("rug", [(0, .022), (.80, .022), (.84, .010), (.84, 0)], m, (1.45, -.25, 0), 64)
    for x, a in ((1.05, 12), (1.27, -8)): q = solid("slip", [ell((0, 0, .03), (.055, .12, .032), col=hx("35B27C")), ell((0, -.05, .06), (.056, .07, .042), col=hx("35B27C"), k=.02), ell((0, .06, .085), (.040, .085, .045), op="sub", col=hx("FFF6E0"), k=.012), ell((0, -.07, .105), .020, col=hx("FFF6E0"), k=.004)], cloth("slipc", 1.), None, .008, "slip"); q.location = (x, .12, .02); q.rotation_euler = (0, 0, math.radians(a))
    bx("poster", (.05, yb - .01, 2.05), (.72, .02, .92), paint("F6D27A", .8, .04), .004); solid("rocket", [ell((0, 0, 0), (.10, .012, .25), col=hx("E2604C")), ell((0, -.008, .06), (.045, .012, .045), col=hx("7CC4F0"), k=.004), ell((.10, 0, -.18), (.06, .012, .09), rot(y=-25), col=hx("3F55A8"), k=.01), ell((-.10, 0, -.18), (.06, .012, .09), rot(y=25), col=hx("3F55A8"), k=.01), ell((0, 0, -.29), (.045, .010, .09), col=hx("F2A03C"), k=.01)], gloss("gloss"), None, .007).location = (.05, yb - .03, 2.10)
    r = np.random.default_rng(8); st = glow("CFF7C0", .55); [solid("star", [tube([(0, 0, 0), (.05 * math.sin(a), 0, .05 * math.cos(a))], [.022, .006], k=.012) for a in np.arange(5) * 1.2566], st, None, .006, "star").__setattr__("location", (r.uniform(.75, 2.9), yb - .005, r.uniform(1.65, 2.9))) for _ in range(9)]
    sun(-42, 36, 3.2, (.55, .70, 1), 1.0); area("moonkey", (-2.3, .2, 3.6), (0, 1.1, .7), 105, 1.1, (.50, .64, 1)); area("moonwin", (-1.45, yb + .5, 2.2), (.2, .3, .4), 120, 1.0, (.50, .64, 1), 1.5); area("fill", (.6, -3.2, 3.2), (0, .8, .6), 40, 3.0, (.42, .48, 1)); area("bedside", (-2.4, .7, .85), (0, 1.4, .85), 14, .7, (.70, .78, 1)); return p.done()

# ================= 6 the barber shop =================
def barbershop():
    p = Place("barbershop"); p_glossy[0] = False; sky(p, hx("58B6F6"), hx("9ED9FA"), hx("E9F8FF"), hx("D9C8A8"), .7); ym = 1.15; mint = paint("7FCDB8", .7, .05, 1.5, .06); cream = paint("FFF3DC", .6, .04, 2., .05); red = paint("D8322F", .35, .05, 3., .03, coat=.4); gold = paint("F2B84A", .25, .04, 5., 0., metal=.85); chrome = paint("DDE4EA", .12, .02, 5., 0., metal=1.)
    m, n = kit.mat("tiles"); ck = n("TexChecker", Vector=n("Mapping", Vector=n("NewGeometry").outputs["Position"], Rotation=(0, 0, math.radians(45))).outputs[0], Scale=2.6, Color1=(*hx("FFF6E6"), 1), Color2=(*hx("2F6F73"), 1)); out(n, n("BsdfPrincipled", Base_Color=ck.outputs[0], Roughness=.14, Coat_Weight=.4).outputs[0]); bx("floor", (0, -1.6, -.05), (8, 6, .1), m, 0)
    bx("wallB", (0, ym + .12, 1.7), (8, .2, 3.6), mint, 0); bx("wallL", (-3.3, -1.6, 1.7), (.1, 6, 3.6), mint, 0); bx("wallR", (3.4, -1.6, 1.7), (.1, 6, 3.6), mint, 0); bx("ceil", (0, -1.6, 3.45), (8, 6, .1), cream, 0)
    # wall behind the camera, seen in the mirror: door, window, sign
    yr = -4.4; bx("rearA", (-2.6, yr, 1.7), (1.9, .1, 3.6), mint, 0); bx("rearB", (2.55, yr, 1.7), (1.9, .1, 3.6), mint, 0); bx("rearC", (0, yr, .35), (3.4, .1, .7), red, 0); bx("rearD", (0, yr, 3.1), (3.4, .1, .8), mint, 0); [bx("rw", (x, yr, 1.7), (.07, .12, 2.0), cream, .01) for x in (-1.65, -.55, .55, 1.6)]; bx("road", (0, -9, -.3), (30, 8, .1), paint("B9B4C4", .9, .05, 1., 0., emit=.5), 0)
    for i, (x, w_, h, c) in enumerate(((-5.6, 2.6, 4.2, "FF9A6B"), (-3.0, 2.4, 3.3, "FFD27A"), (-.5, 2.4, 4.6, "7FCFE0"), (2.0, 2.4, 3.6, "FF8FA0"), (4.6, 2.6, 4.4, "A8D88A"))):
        bx("house", (x, -12, h / 2), (w_ * .97, .6, h), paint(c, .9, .04, 1., 0., emit=.55), .03); [bx("hw", (x + dx, -11.68, z), (.42, .06, .60), paint("FFF6E0", .6, .02, 1., 0., emit=.9), .01) for dx in (-.6, .6) for z in np.arange(1.2, h - .4, 1.05)]
    text("HAIR & THERE", (-.55, yr + .08, 2.88), .30, red, (90, 0, 180), .02)
    # mirror wall
    mr, n = kit.mat("mirror"); out(n, n("BsdfGlossy", Color=(.93, .96, .96, 1), Roughness=0.).outputs[0]); mx, mw, mz, mh = .10, 4.5, 1.78, 1.70; bx("mirror", (mx, ym, mz), (mw, .02, mh), mr, 0)
    for z in (mz - mh / 2 - .03, mz + mh / 2 + .03): bx("mf", (mx, ym - .01, z), (mw + .20, .08, .09), gold, .02)
    for x in (mx - mw / 2 - .04, mx + mw / 2 + .04): bx("mf", (x, ym - .01, mz), (.09, .08, mh + .10), gold, .02)
    b = glow("FFE2A8", 5.);
    for i in range(12): x = mx - 2.2 + i * .40; solid("bulb", [ell((0, 0, 0), .048)], b, None, .009, "bulb").location = (x, ym - .09, mz + mh / 2 + .04); cyl("bs", (x, ym - .03, mz + mh / 2 + .04), .028, .03, chrome, .005, (90, 0, 0))
    bx("counter", (mx, ym - .19, .80), (4.7, .42, .06), paint("FFF9F0", .15, .03, 3., 0., coat=.5), .02); bx("cab", (mx, ym - .13, .39), (4.6, .30, .76), red, .02); [bx("door", (mx - 1.9 + i * .76, ym - .29, .40), (.70, .02, .62), paint("C22A2A", .35, .05, 3., .03, coat=.4), .02) for i in range(6)]; [cyl("kn", (mx - 1.66 + i * .76, ym - .30, .52), .018, .025, gold, .006, (90, 0, 0)) for i in range(6)]
    r = np.random.default_rng(12); bc = ("3E8FC4", "FFB43A", "E2604C", "35B27C", "7B4FC9", "FF8FA8")
    for i, x in enumerate((-1.95, -1.80, -1.62, -1.40, -.98, 1.02, 1.20, 1.36, 1.62, 1.80, 1.98)): h = r.uniform(.11, .20); w = r.uniform(.035, .052); lathe("bottle", [(0, 0), (w, 0), (w, h * .7), (w * .85, h * .82), (w * .35, h * .9), (w * .35, h * 1.05), (0, h * 1.05)], paint(bc[i % 6], .12, .05, 3., 0., coat=.6), (x, ym - .20 + r.uniform(-.06, .04), .83)); cyl("capb", (x, ym - .2, .83), .001, .01, gold) if 0 else None
    lathe("jar", [(0, 0), (.06, 0), (.06, .16), (.055, .165), (.055, .01), (0, .01)], paint("7CC4F0", .05, .03, 3., 0., coat=.8), (-1.18, ym - .18, .83)); [pipe("comb", [(-1.18 + d, ym - .18, .85), (-1.18 + d * 2.2, ym - .18, 1.07)], .007, paint(c, .4, .03)) for d, c in ((-.02, "D8322F"), (.005, "2A1712"), (.025, "FFB43A"))]
    # barber pole
    m, n = kit.mat("pole"); u = n("SeparateXYZ", Vector=n("TexCoord").outputs["Object"]); an = n.math("DIVIDE", n.math("ARCTAN2", u.outputs[1], u.outputs[0]), 6.28318); v = n.math("FRACT", n.math("ADD", an, n.math("MULTIPLY", u.outputs[2], 2.6))); c = n.ramp(v, [(0, hx("FFF9F0")), (.30, hx("D8322F")), (.55, hx("FFF9F0")), (.75, hx("2F64B5"))]); [setattr(x.color_ramp, "interpolation", "CONSTANT") for x in m.node_tree.nodes if x.bl_idname == "ShaderNodeValToRGB"]; out(n, n("BsdfPrincipled", Base_Color=c, Roughness=.15, Coat_Weight=.6, Emission_Color=c, Emission_Strength=.35).outputs[0]); px, py = -2.72, .55; cyl("pole", (px, py, 1.35), .095, .80, m, .01); [lathe("pcap", [(0, 0), (.12, 0), (.125, .03), (.10, .06), (.06, .12), (0, .15)], gold, (px, py, z), R=(a, 0, 0)) for z, a in ((2.15, 0), (1.35, 180))]; bx("parm", (px - .3, py, 1.3), (.5, .05, .05), gold, .01); bx("parm", (px - .3, py, 2.2), (.5, .05, .05), gold, .01)
    # poster + plant + second chair
    bx("price", (2.95, ym - .0, 1.75), (.62, .03, .88), cream, .01); text("BACK\nAND FRONT\n2x PRICE", (2.95, ym - .03, 1.80), .125, red, (90, 0, 0), .003); lathe("pot", [(0, 0), (.17, 0), (.22, .32), (.24, .32), (.24, .38), (.19, .38), (.18, .3), (0, .3)], gold, (2.72, .42, 0)); lv = sources("bl", [leaves(7, .26, i, hx("2F8A4A"), hx("7CC75A"), .10) for i in range(3)], leafmat("green", None, .4, .3)); canopy("bplant", [((2.72, .42, .72), (.22, .22, .26))], 90, lv, ground("corg", "2C6A35", "24552C"), 1., 3, .04, .04)
    # the red chair, p.o["chair"] turns with the customer
    e = sculpt.empty("chair"); e.location = (-.45, 0, 0); p.o["chair"] = e; lea = cloth("leather", .1, sheen=.0, knit=0.) if 0 else paint("D8322F", .32, .10, 5., .12, coat=.35)
    cyl("base", (0, 0, 0), .30, .05, chrome, .02, parent=e); cyl("col", (0, 0, .04), .055, .30, chrome, .01, parent=e); solid("seat", [box((0, .0, .42), (.27, .26, .075), .06)], lea, e, .016); solid("back", [box((0, .285, .78), (.25, .055, .30), .05, rot(x=-6))], lea, e, .016); bx("trim", (0, 0, .335), (.52, .50, .03), chrome, .012, parent=e)
    for q in (-1, 1): solid("arm", [box((q * .315, -.02, .66), (.045, .19, .032), .03)], lea, e, .012); pipe("armp", bez([(q * .30, .16, .36), (q * .33, .18, .52), (q * .315, .10, .63)], 5), .016, chrome, e); pipe("armq", bez([(q * .30, -.16, .36), (q * .33, -.17, .52), (q * .315, -.12, .63)], 5), .016, chrome, e)
    bx("foot", (0, -.40, .16), (.36, .18, .025), chrome, .012, (18, 0, 0), parent=e); pipe("footp", bez([(0, -.10, .30), (0, -.26, .28), (0, -.38, .17)], 5), .018, chrome, e)
    # the cape: a bell of striped cloth from the neck over the knees
    a = np.linspace(0, 2 * np.pi, 160); t = np.linspace(0, 1, 60); T_, A_ = np.meshgrid(t, a, indexing="ij"); s_ = np.sin(A_); co = np.cos(A_); front = np.clip(-s_, 0, 1); rr = .080 + (.27 + .10 * front) * np.sin(np.clip(T_ * 1.25, 0, 1) * math.pi / 2) ** .9 + .05 * T_ + .018 * np.sin(A_ * 11) * T_ ** 1.6; Z = 1.005 - .055 * np.sin(np.clip(T_ * 3, 0, 1) * math.pi / 2) - T_ ** 1.9 * (.62 - .02 * np.sin(A_ * 11)) - .06 * np.exp(-((T_ - .3) / .15) ** 2) * front * .3; X = rr * co * 1.12; Y = rr * s_ * 1.0 - .02 * front * T_
    m, n = kit.mat("cape"); r_ = n("SeparateXYZ", Vector=n("TexCoord").outputs["Object"]); st = n.math("PINGPONG", r_.outputs[0], .055); c = n.mix(n("MapRange", Value=st, From_Min=.026, From_Max=.029).outputs[0], hx("5FB8E0"), hx("FFFAF0")); out(n, n("BsdfPrincipled", Base_Color=c, Roughness=.6, Sheen_Weight=.4, Subsurface_Weight=.1, Subsurface_Scale=.03).outputs[0]); o = kit.mesh_grid("cape", X, Y, Z, m); bpy.context.scene.collection.objects.unlink(o); COLL[0].objects.link(o); o.parent = e; sd = o.modifiers.new("t", "SOLIDIFY"); sd.thickness = .010; p.o["cape"] = o; solid("collar", [tube([(.098 * math.cos(q), .092 * math.sin(q), 1.005) for q in np.linspace(0, 2 * math.pi, 30)], .022, col=hx("FFFAF0"))], cloth("bow", 1.5), e, .009)
    # tools: scissors and comb, parent them to a hand
    sc = sculpt.empty("scissors"); p.o["scissors"] = sc
    for q in (-1, 1): h = sculpt.empty("half", sc); h.rotation_euler = (math.radians(q * 14), 0, 0); solid("blade", [tube([(0, 0, 0), (0, q * .010, -.10), (0, 0, -.175)], [.012, .012, .002], col=hx("DDE4EA"))], paint("DDE4EA", .15, .02, 5., 0., metal=1.), h, .0045, "blade%d" % q); solid("grip", [tube([(0, 0, 0), (0, -q * .02, .05)], .008, col=hx("FFB43A"))] + [tube([(0, -q * .036 + .026 * math.cos(b), .080 + .030 * math.sin(b)) for b in np.linspace(0, 2 * math.pi, 20)], .0085, col=hx("FFB43A"), k=.004)], gloss("gloss"), h, .0045, "grip%d" % q)
    cb = sculpt.empty("comb"); p.o["comb"] = cb; solid("combm", [box((0, 0, -.08), (.004, .010, .10), .003, col=hx("2A1712"))] + [box((0, .020, -.17 + .012 * i), (.003, .016, .0032), .0015, col=hx("2A1712"), k=.001) for i in range(16)], gloss("gloss"), cb, .003)
    r = np.random.default_rng(4); [solid("tuft", [tube(bez([(-.03, 0, 0), (0, .012, .008), (.03, 0, 0)], 4), [.002, .006, .009, .010, .010, .008, .006, .004, .002], col=hx("3E2219"))], sculpt.hairmat("hair"), None, .004, "cut").__setattr__("matrix_basis", Matrix.Translation((-.45 + r.normal(0, .45), r.uniform(-.8, .3), .008)) @ Matrix.Rotation(r.uniform(0, 6), 4, "Z")) for _ in range(16)]
    area("key", (-2.6, -3.4, 3.0), (-.3, 0, 1.1), 210, 1.5, (1, .90, .74)); area("ceil", (.4, -.8, 3.3), (.1, .1, 0), 90, 2.2, (1, .92, .80)); area("vanity", (mx, ym - .2, 2.62), (-.2, -.5, .9), 60, 3.6, (1, .80, .52), .2, gl=True); area("rim", (2.9, .3, 2.6), (-.4, 0, 1.1), 90, .9, (.66, .84, 1), gl=True); area("back", (.5, .75, 2.75), (-.45, .1, 1.35), 42, .6, (1, .93, .84), gl=True); p_glossy[0] = True; return p.done()

# ================= 7 the meadow =================
def meadow():
    p = Place("meadow"); p.exposure = .1; HZ = (hx("CDEBF5"), 16, 170, .78); sky(p, hx("1F78E4"), hx("58B6F6"), hx("C9EEFF"), hx("BFE3B0"), .9); mound = lambda x, y: np.exp(-(((x + 2.3) / 1.75) ** 2 + ((y - 5.6) / 1.6) ** 2) ** 1.5)
    g = lambda x, y: .10 * np.sin(x * .33 + .6) * np.cos(y * .27) - .06 + 1.6 * np.clip((y - 7) / 30, 0, 1) ** 1.4 + .06 * np.exp(-(x * x + y * y) / 4) + 1.15 * mound(x, y)
    field_mesh("ground", g, ground("mead", "5FB040", "3C8434", HZ), 90); src = green_src("mead", .20, 5, ("2C7F2E", "A9E25A"), HZ, 32, .008, .7); bl = lambda x, y: np.hypot(x / .36, (y + .0) / .32) > 1; P = disc_pts(19000, 0, 13, .62, 1, g, bl); scatter("grass", src, P, .85 - .55 * mound(P[:, 0], P[:, 1]) + .5 * np.clip((np.hypot(P[:, 0], P[:, 1]) - 7) / 6, 0, 1)); P = disc_pts(16000, 9, 60, .85, 2, g); scatter("grassfar", src, P, 1.5 + np.hypot(P[:, 0], P[:, 1]) * .035, seed=2); P = disc_pts(5200, 0, 2.3, .55, 7, g, lambda x, y: mound(x, y) > .12, (-2.3, 5.2)); scatter("grassmound", src, P, .26, seed=8)
    fl = sources("mf", [flower("FFFFFF", "FFC23C", 12, .038, .26), flower("FF5648", "3A1A20", 6, .046, .30), flower("FFD23C", "F08A2A", 10, .034, .24), flower("8F7BFF", "FFE08A", 8, .034, .27)], leafmat("flower", None, .3, .4, .1)); far = lambda x, y: (np.hypot(x, y) > .75) & (mound(x, y) < .1) & ~((np.abs(x) < .55) & (y < 0) & (y > -2.2)); scatter("flowers", fl, disc_pts(1300, .7, 13, .75, 3, g, far), 1.); scatter("flowersfar", fl, disc_pts(1600, 12, 42, .8, 4, g), 2.4)
    for y, h, w, a, b, sd in ((52, 7, 80, "6DBB4A", "4F9E40", 2), (85, 15, 130, "5AA860", "468F55", 6), (135, 27, 200, "6FA8A8", "5F98A0", 9)): ridge("hill", y, h, w, ground("mh" + a, a, b, HZ), sd)
    lv = sources("ml", [leaves(10, .17, i, hx("3E8F35"), hx("A5DB55"), .14) for i in range(4)], leafmat("tree", None, .45, .3)); core = ground("corg", "2C6A35", "24552C"); bk = wood("9A6440", "5A3524", 2, .5, .8, 0.)
    canopy("bush", [((2.05, 1.35, .42), (.62, .5, .52)), ((2.80, 1.45, .36), (.55, .5, .46)), ((1.55, 1.55, .28), (.40, .36, .34))], 2100, lv, core, .75, 6, .08, .045)
    for i, (x, y, s) in enumerate(((-7.5, 15, 1.2), (9.5, 19, 1.4), (-14, 27, 1.6), (19, 34, 1.8), (-3.5, 33, 1.5))): z = float(g(np.array(x), np.array(y))); solid(f"trunk{i}", [tube([(0, 0, -.3), (.06, 0, 2.2)], [.24, .15])], bk, None, .05, "mtrunk").matrix_basis = Matrix.Translation((x, y, z)) @ Matrix.Scale(s, 4); canopy(f"mtree{i}", [((x + s * a, y + s * b, z + s * c), s * r_) for a, b, c, r_ in ((-.7, 0, 2.3, .85), (.7, .1, 2.3, .85), (0, -.1, 3.1, .95))], 1100, lv, core, 1.25 * s, i, .2, .12)
    # danger, hidden in plain sight: fox tail, snake, hawk
    fx = [tube(bez([(0, .12, .10), (.02, .02, .42), (-.10, -.04, .72), (-.06, -.02, .98), (.06, 0, 1.14)], 6), np.interp(np.linspace(0, 1, 25), [0, .25, .6, .82, 1], [.045, .10, .135, .10, .008]), col=hx("E8530E"), k=.02), tube(bez([(-.085, -.025, .90), (-.05, -.02, 1.02), (.065, 0, 1.17)], 6), np.interp(np.linspace(0, 1, 13), [0, .4, 1], [.106, .092, .006]), col=hx("FFF3DF"), k=.03)]; q = solid("foxtail", fx, sculpt.skin("foxfur", fur=1.2), None, .012); q.location = (1.52, 1.62, .18); q.rotation_euler = (0, math.radians(-12), 0); p.o["foxtail"] = q; [setattr(solid("foxear", [ell((0, 0, 0), (.07, .035, .13), col=hx("EE6A22")), ell((0, -.03, -.01), (.04, .02, .085), col=hx("3A1A20"), k=.01), ell((0, 0, .11), (.022, .02, .04), col=hx("3A1A20"), k=.02)], sculpt.skin("foxfur", fur=1.2), None, .009, "foxear"), "location", (x, 1.60, .98)) for x in (2.08, 2.30)]
    s = bez([(-2.25, .95, .06), (-1.95, .45, .07), (-1.55, .55, .07), (-1.35, .10, .07), (-1.72, -.25, .07), (-1.45, -.58, .08), (-1.12, -.46, .13), (-1.02, -.42, .30), (-1.05, -.52, .42)], 8); t = np.linspace(0, 1, len(s)); sn = [tube(s, np.interp(t, [0, .3, .8, 1], [.012, .058, .060, .046]), col=hx("3FA63A"), k=.01), ell(s[-1] + np.array([.03, -.045, .025]), (.062, .088, .050), rot(z=25), col=hx("3FA63A"), k=.03)]; m, n = kit.mat("snake"); rz = n("SeparateXYZ", Vector=attr(n, "rest").outputs["Vector"]); f = n.math("PINGPONG", rz.outputs[2], .085); c = n.mix(n("MapRange", Value=f, From_Min=.052, From_Max=.056).outputs[0], hx("43A83E"), hx("F2D23C")); vo = n("TexVoronoi", Vector=n("TexCoord").outputs["Object"], Scale=46.).outputs[0]; out(n, n("BsdfPrincipled", Base_Color=c, Roughness=.3, Coat_Weight=.3, Normal=n("Bump", Strength=.35, Distance=.006, Height=vo).outputs[0]).outputs[0]); q = solid("snake", sn, m, None, .010); p.o["snake"] = q; q.location = (.22, .0, .02)
    hd = s[-1] + np.array([.25, -.045, .045]); ey = [sculpt.Eye("snake_eye%d" % i, None, tuple(hd + np.array([d, -.045, .035])), (.026, .022, .029), 12 * sg, hx("2F8A2E"), (hx("3E1905"), hx("E8A21A"), hx("FFE45A")), sg, .06) for i, (d, sg) in enumerate(((.052, 1), (-.004, -1)))]; [e.set((38, 6), .62, .8, 12, 0, 1, 0, .3) for e in ey]; pipe("tongue", bez([tuple(hd + np.array([.05, -.105, -.035])), tuple(hd + np.array([.07, -.15, -.045])), tuple(hd + np.array([.10, -.18, -.035]))], 4), .0045, paint("F4483C", .4, .03)); p.o["snake_eyes"] = ey
    sz = [(0, .55), (.10, .42), (.16, .20), (.5, .30), (.95, .22), (1.35, -.08), (1.42, -.22), (1.18, -.12), (1.12, -.26), (.90, -.10), (.80, -.24), (.55, -.08), (.22, -.12), (.16, -.42), (.30, -.72), (0, -.66)]; V = [(x, y, 0) for x, y in sz] + [(-x, y, 0) for x, y in sz[-2:0:-1]]; hw = new("hawk", paint("5A3524", .8, .05)); hw.data.from_pydata(V, [], [tuple(range(len(V)))]); hw.data.update(); hw.visible_camera = False; hw.visible_diffuse = False; hw.visible_glossy = False; az, el = math.radians(-138), math.radians(50); d = Vector((math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el))); hw.location = Vector((-2.2, 4.55, .62)) + d * 4; hw.rotation_mode = "QUATERNION"; wx = (Vector((1, 0, 0)) - d * d.x).normalized(); hw.rotation_quaternion = Matrix((wx, d.cross(wx), d)).transposed().to_quaternion(); hw.scale = (.86, .72, .8)   # wings lie level on the hill for the camera
    p.o["hawk"] = hw
    clouds([((-52, 200, 47), 14), ((14, 200, 38), 12), ((78, 200, 50), 14), ((-125, 200, 46), 17)], puff("FFFFFF", "B5D3EA", .42)); r = np.random.default_rng(3); V, F, _, _ = sculpt.mesh_parts([ell((0, 0, 0), .5)], .25); scatter("pollen", sources("pol", [(V, F, np.ones((len(V), 3)))], glow("FFFBE0", 1.4)), np.stack([r.uniform(-2.5, 2.5, 80), r.uniform(-1.2, 3, 80), r.uniform(.3, 1.9, 80)], 1), r.uniform(.004, .010, 80)).visible_shadow = False
    sun(-138, 50, 5.6, (1, .92, .76), .7); area("rim", (3.2, 3.4, 3.0), (0, 0, .7), 190, 1.4, (1, .88, .60)); area("rim2", (-3.4, 3.0, 2.4), (0, 0, .7), 90, 1.2, (.75, .90, 1)); area("fill", (3.0, -3.6, 1.6), (0, 0, .6), 38, 2.4, (.74, .88, 1)); return p.done()

ALL = dict(savanna=savanna, seaside=seaside, classroom=classroom, garden=garden, bedroom=bedroom, barbershop=barbershop, meadow=meadow)
