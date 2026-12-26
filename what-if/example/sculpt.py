"""Sculpting core: soft shapes as blended distance fields, meshed with OpenVDB, plus the shared materials.
A shape is a list of parts (ell, tube, box); every part has a colour and a blend radius k, and melts into the ones before it."""
import bpy, math, numpy as np, kit
from mathutils import Vector, Matrix
import openvdb as vdb

def hx(s):
    """'F5B82E' -> linear rgb"""
    c = [int(s[i:i + 2], 16) / 255 for i in (0, 2, 4)]; return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c)
def A(v): return np.asarray(v, "f4")
def grade(view="Khronos PBR Neutral"):
    """the one colour look of the film; call it right after kit.reset"""
    v = bpy.context.scene.view_settings; v.look = "None"; v.view_transform = view; tune()
def tune(fast=False):
    """render settings that keep a frame near 3 s. fast = the sky stands in for bounced light (outdoors); rooms keep one real bounce"""
    sc = bpy.context.scene; c = sc.cycles; sc.render.use_motion_blur = False; c.use_light_tree = False; c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 4, 1, 2; c.adaptive_threshold, c.adaptive_min_samples = .11, 8; c.use_fast_gi = fast; c.fast_gi_method = "REPLACE"; c.ao_bounces_render = 1
def quiet():
    """glowing materials are for the eye only: never sample their triangles as lamps"""
    for m in bpy.data.materials: m.cycles.emission_sampling = "NONE"
def rot(x=0, y=0, z=0):
    """degrees, applied x then y then z -> 3x3 numpy"""
    return np.array(Matrix.Rotation(math.radians(z), 3, "Z") @ Matrix.Rotation(math.radians(y), 3, "Y") @ Matrix.Rotation(math.radians(x), 3, "X"), "f4")

# ---------- parts ----------
class Part:
    k = .03; op = "add"; col = (1, 1, 1)
    def opt(s, col=(1, 1, 1), k=.03, op="add", off=0.0):
        s.col, s.k, s.op, s.off = col, k, op, off; return s
class ell(Part):
    def __init__(s, c, r, R=None, **kw):
        s.c, s.r = A(c), A((r, r, r) if np.isscalar(r) else r); s.R = None if R is None else A(R); s.opt(**kw)
        e = s.r if R is None else np.abs(s.R) @ s.r; s.lo, s.hi = s.c - e, s.c + e
    def local(s, x, y, z):
        x, y, z = x - s.c[0], y - s.c[1], z - s.c[2]
        if s.R is None: return x, y, z
        R = s.R; return tuple(R[0, i] * x + R[1, i] * y + R[2, i] * z for i in range(3))
    def d(s, x, y, z):
        x, y, z = s.local(x, y, z); a, b, c = s.r
        k0 = np.sqrt((x / a) ** 2 + (y / b) ** 2 + (z / c) ** 2); k1 = np.sqrt((x / a / a) ** 2 + (y / b / b) ** 2 + (z / c / c) ** 2); return k0 * (k0 - 1) / np.maximum(k1, 1e-6)
    def rest(s, V): return np.stack(s.local(*V.T), 1)
class box(Part):
    def __init__(s, c, h, r=.01, R=None, **kw):
        s.c, s.h, s.rd = A(c), A(h) - r, r; s.R = None if R is None else A(R); s.opt(**kw); e = A(h) if R is None else np.abs(s.R) @ A(h); s.lo, s.hi = s.c - e, s.c + e
    local = ell.local; rest = ell.rest
    def d(s, x, y, z):
        q = [np.abs(v) - h for v, h in zip(s.local(x, y, z), s.h)]
        return np.sqrt(sum(np.maximum(v, 0) ** 2 for v in q)) + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0) - s.rd
class tube(Part):
    """round tube through points, radius per point"""
    def __init__(s, P, r, ref=(1, 0, 0), s0=0., mute=False, **kw):
        s.s0, s.mute = s0, mute     # s0: where the stripes start counting, mute: no stripes on this part
        s.P = A(P); s.r = np.broadcast_to(A(r), (len(s.P),)).copy(); s.ref = A(ref); s.opt(**kw)
        s.lo, s.hi = (s.P - s.r[:, None]).min(0), (s.P + s.r[:, None]).max(0)
    def d(s, x, y, z):
        best = None
        for a, b, ra, rb in zip(s.P[:-1], s.P[1:], s.r[:-1], s.r[1:]):
            e = b - a; L = max(float(e @ e), 1e-9); px, py, pz = x - a[0], y - a[1], z - a[2]; t = np.clip((px * e[0] + py * e[1] + pz * e[2]) / L, 0, 1)
            d = np.sqrt((px - t * e[0]) ** 2 + (py - t * e[1]) ** 2 + (pz - t * e[2]) ** 2) - (ra + (rb - ra) * t); best = d if best is None else np.minimum(best, d)
        return best
    def rest(s, V):
        best = np.full(len(V), 9e9, "f4"); out = np.zeros((len(V), 3), "f4"); L0 = 0.; e = s.P[1] - s.P[0]; X = s.ref if abs(e @ s.ref) < .9 * float(np.linalg.norm(e)) else A((0, 1, 0))
        for a, b in zip(s.P[:-1], s.P[1:]):
            e = b - a; L = max(float(np.linalg.norm(e)), 1e-5); u = e / L; X = X - u * (X @ u); X /= max(np.linalg.norm(X), 1e-5); Y = np.cross(u, X); p = V - a; t = np.clip(p @ u, 0, L); w = p - t[:, None] * u; d = (w * w).sum(1); m = d < best
            best[m] = d[m]; out[m] = np.stack([w @ X, w @ Y, L0 + t], 1)[m]; L0 += L
        out[:, 2] = 0. if s.mute else out[:, 2] + s.s0; return out

class within(Part):
    """the inside of a whole other sculpt, for op='int'"""
    def __init__(s, parts, off=0., **kw): s.parts = parts; s.lo = np.min([p.lo for p in parts], 0); s.hi = np.max([p.hi for p in parts], 0); s.opt(**kw); s.off = off
    def d(s, x, y, z): X = np.broadcast_arrays(x, y, z); return field(s.parts, np.stack([v.ravel() for v in X], 1)).reshape(X[0].shape)
    def rest(s, V): return V * 0

def bez(pts, n=8):
    """Catmull-Rom through points"""
    P = np.asarray(pts, float); Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for i in range(len(P) - 1):
        a, b, c, d = Q[i:i + 4]
        for t in np.linspace(0, 1, n, endpoint=False): out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [P[-1]])

def smin(a, b, k):
    if k <= 1e-6: return np.minimum(a, b), (a < b).astype("f4")
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h), h

def field(parts, V, attrs=False):
    """distance (and colour, rest position) at points V (n x 3)"""
    V = A(V); D = np.full(len(V), 1., "f4"); C = np.ones((len(V), 3), "f4") * A(parts[0].col); Rz = np.zeros((len(V), 3), "f4")
    for p in parts:
        m = np.all((V > p.lo - p.k * 1.5 - .06) & (V < p.hi + p.k * 1.5 + .06), 1) if len(V) > 64 else np.ones(len(V), bool)
        if not m.any(): continue
        W = V[m]; d = p.d(*W.T) - p.off
        if p.op == "add":
            hs = np.clip(.5 + .5 * (d - D[m]) / max(p.k * .06, 1e-4), 0, 1)[:, None]   # patterns meet in a seam, only the shape and colour melt
            D[m], h = smin(D[m], d, p.k)
            if attrs: h = h[:, None]; C[m] = A(p.col) * (1 - h) + C[m] * h; Rz[m] = p.rest(W) * (1 - hs) + Rz[m] * hs
        else:
            n, h = smin(-D[m], d if p.op == "sub" else -d, p.k); D[m] = -n
            if attrs and p.col is not None: h = h[:, None]; C[m] = A(p.col) * (1 - h) + C[m] * h
    return (D, C, Rz) if attrs else D

def mesh_parts(parts, vox=.01):
    """-> verts, quads, colours, rest"""
    add = [p for p in parts if p.op == "add"]; pad = 3 * vox + .012 + min(.05, .004 * len(add)); lo = np.min([p.lo for p in add], 0) - pad; hi = np.max([p.hi for p in add], 0) + pad   # many blends swell a little
    lo = np.floor(lo / vox) * vox; n = np.ceil((hi - lo) / vox).astype(int) + 1; ax = [(lo[i] + vox * np.arange(n[i])).astype("f4") for i in range(3)]; D = np.full(n, 1., "f4")
    for p in parts:
        m = p.k * 1.5 + 4 * vox; a = np.clip(np.floor((p.lo - m - lo) / vox).astype(int), 0, n); b = np.clip(np.ceil((p.hi + m - lo) / vox).astype(int) + 1, 0, n)
        if np.any(b <= a): continue
        s = tuple(slice(i, j) for i, j in zip(a, b)); d = p.d(ax[0][s[0]][:, None, None], ax[1][s[1]][None, :, None], ax[2][s[2]][None, None, :]) - p.off
        D[s] = smin(D[s], d, p.k)[0] if p.op == "add" else -smin(-D[s], d if p.op == "sub" else -d, p.k)[0]
    G = vdb.FloatGrid(1.0); G.copyFromArray(D); V, F = G.convertToQuads(0.0); V = (V * vox + lo).astype("f4"); a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; F = F if (np.cross(b - a, c - a) * (a - V.mean(0))).sum() > 0 else F[:, ::-1]; _, C, R = field(parts, V, True); return V, F.astype("i4"), C, R

def put(ob, V, F, col=None, rest=None):
    """write verts and quads into the object's mesh, reuse the topology when it did not change"""
    me = ob.data; V = np.asarray(V, "f4"); F = np.asarray(F, "i4")
    if len(me.vertices) == len(V) and len(me.polygons) == len(F) and col is None: me.vertices.foreach_set("co", V.ravel()); me.update(); return ob
    me.clear_geometry(); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel()); me.loops.add(F.size); me.loops.foreach_set("vertex_index", F.ravel()); me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, F.shape[1], dtype="i4")); me.update(calc_edges=True); me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    for nm, v, ty in (("col", col, "FLOAT_COLOR"), ("rest", rest, "FLOAT_VECTOR")):
        if v is None: continue
        at = me.attributes.get(nm) or me.attributes.new(nm, ty, "POINT")
        if ty == "FLOAT_COLOR": at.data.foreach_set("color", np.hstack([v, np.ones((len(v), 1), "f4")]).astype("f4").ravel())
        else: at.data.foreach_set("vector", v.astype("f4").ravel())
    return ob

COLL = [None]     # collection new things go into
def new(name, mat, parent=None, data=None):
    me = data or bpy.data.meshes.new(name)
    if mat is not None and not me.materials: me.materials.append(mat)
    o = bpy.data.objects.new(name, me); (COLL[0] or bpy.context.scene.collection).objects.link(o); o.parent = parent; return o
def empty(name, parent=None):
    o = bpy.data.objects.new(name, None); (COLL[0] or bpy.context.scene.collection).objects.link(o); o.parent = parent; return o
_cache = {}
def reset_cache(): _cache.clear(); COLL[0] = None
def solid(name, parts, mat, parent=None, vox=.01, key=None, bowl=False):
    """a sculpted object; key = share the mesh with everything built under the same key; bowl = open towards -y"""
    if key and key in _cache: return new(name, None, parent, _cache[key])
    o = new(name, mat, parent); V, F, C, R = mesh_parts(parts() if callable(parts) else parts, vox)
    if bowl: a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; nr = np.cross(b - a, c - a); nr /= np.maximum(np.linalg.norm(nr, axis=1), 1e-12)[:, None]; F = F[nr[:, 1] > -.12]
    put(o, V, F, C, R)
    if key: _cache[key] = o.data
    return o

def sweep(P, r, n=12, flat=1.0, up=None):
    """tube mesh along points; r per point; flat squeezes it along up. up may be one vector per point, None = carried along without twist"""
    P = np.asarray(P, float); m = len(P); r = np.broadcast_to(np.asarray(r, float), (m,)); T = np.gradient(P, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]
    if up is None:
        u = np.eye(3)[int(np.argmin(np.abs(T[0])))]; up = []
        for t in T: u = u - t * (u @ t); u = u / max(np.linalg.norm(u), 1e-9); up.append(u)
    U = np.broadcast_to(np.asarray(up, float), (m, 3))
    S = np.cross(T, U); S /= np.maximum(np.linalg.norm(S, axis=1), 1e-9)[:, None]; U = np.cross(S, T); a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = P[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * S[:, None] + flat * np.sin(a)[None, :, None] * U[:, None]); i = np.arange(m - 1)[:, None] * n; j = np.arange(n)[None]; j2 = (j + 1) % n
    F = np.stack([i + j, i + n + j, i + n + j2, i + j2], -1).reshape(-1, 4)[:, ::-1]; c0, c1 = m * n, m * n + 1; k = np.arange(n); k2 = (k + 1) % n; e = (m - 1) * n
    return np.vstack([V.reshape(-1, 3), P[:1], P[-1:]]), np.vstack([F, np.stack([np.full(n, c0), k, k2, np.full(n, c0)], 1)[:, [0, 1, 2, 2]], np.stack([np.full(n, c1), e + k2, e + k, e + k], 1)])

# ---------- materials ----------
def memo(f):
    def g(*a, **kw):
        k = (f.__name__, a, tuple(sorted(kw.items())))
        if k not in _cache: _cache[k] = f(*a, **kw)
        return _cache[k]
    return g
def attr(n, name, kind="GEOMETRY"): return n("Attribute", attribute_name=name, attribute_type=kind)
def out(n, s, disp=None): o = n("OutputMaterial"); n.link(s, o.inputs[0]); return o

@memo
def skin(name="skin", mouth=False, fur=0.0, rough=.42, sss=.22, tint=(1., .32, .18)):
    """soft vinyl skin or short fur, colour from the sculpt. mouth=True cuts a crisp mouth hole that is driven by object properties m1 m2"""
    m, n = kit.mat(name); c = attr(n, "col").outputs["Color"]; tc = n("TexCoord").outputs["Object"]; rest = attr(n, "rest").outputs["Vector"]
    if fur:
        fine = n("TexNoise", Vector=n("Mapping", Vector=rest, Scale=(1, 1, .16)).outputs[0], Scale=230., Detail=2.).outputs["Fac"]; big = n("TexNoise", Vector=rest, Scale=14., Detail=2.).outputs["Fac"]
        h = n.math("ADD", n.math("MULTIPLY", fine, .5), big); c = n.mix(n.ramp(fine, [(.3, 0.), (.75, .5)]), c, n.mix(1., c, (1.35, 1.28, 1.2), "MULTIPLY")); c = n.mix(n.ramp(big, [(.35, .28), (.6, 0.)]), c, n.mix(1., c, (.78, .66, .6), "MULTIPLY"))
        bump = n("Bump", Strength=.32 * fur, Distance=.006, Height=h)
    else: bump = n("Bump", Strength=.05, Distance=.002, Height=n("TexNoise", Vector=tc, Scale=170., Detail=1.).outputs["Fac"])
    hole = None
    if mouth:
        s = n("SeparateXYZ", Vector=tc); m1 = n("SeparateXYZ", Vector=attr(n, "m1", "OBJECT").outputs["Vector"]); m2 = n("SeparateXYZ", Vector=attr(n, "m2", "OBJECT").outputs["Vector"]); m3 = n("SeparateXYZ", Vector=attr(n, "m3", "OBJECT").outputs["Vector"]); M = n.math
        x, y, z = s.outputs; w, t, b = m1.outputs; cur, pw, cz = m2.outputs; x = M("SUBTRACT", x, m3.outputs[0]); ax = M("ABSOLUTE", x); u = M("DIVIDE", ax, w); uc = M("MINIMUM", u, 1.)
        z = M("SUBTRACT", M("SUBTRACT", z, cz), M("ADD", M("MULTIPLY", cur, M("MULTIPLY", uc, uc)), M("MULTIPLY", x, m3.outputs[1])))
        env = M("SQRT", M("MAXIMUM", M("SUBTRACT", 1.0001, M("POWER", uc, pw)), 0.)); f = M("MAXIMUM", M("SUBTRACT", z, M("MULTIPLY", t, env)), M("SUBTRACT", M("MULTIPLY", M("MULTIPLY", b, env), -1.), z))
        front = M("LESS_THAN", y, -.02); ex = M("MAXIMUM", M("SUBTRACT", ax, w), 0.); fp = M("MAXIMUM", f, 0.); dist = M("SQRT", M("ADD", M("MULTIPLY", ex, ex), M("MULTIPLY", fp, fp)))
        lip = n("MapRange", Value=dist, From_Min=0., From_Max=.016, interpolation_type="SMOOTHSTEP").outputs[0]; lip = M("MAXIMUM", lip, M("SUBTRACT", 1., front))
        bump = n("Bump", Strength=.9, Distance=.009, Height=lip, Normal=bump.outputs[0]); c = n.mix(lip, n.mix(1., c, (.74, .42, .38), "MULTIPLY"), c); hole = M("MULTIPLY", M("MULTIPLY", M("LESS_THAN", f, 0.), M("LESS_THAN", u, 1.)), front)
    b = n("BsdfPrincipled", Base_Color=c, Roughness=rough + (.25 if fur else 0), Normal=bump.outputs[0], Subsurface_Weight=sss, Subsurface_Radius=tint, Subsurface_Scale=.045, Sheen_Weight=.35 if fur else .08, Sheen_Roughness=.35, Sheen_Tint=(1, .9, .78, 1), Coat_Weight=0. if fur else .12, Coat_Roughness=.3, Specular_IOR_Level=.35).outputs[0]
    if hole is not None: b = n("ShaderMixShader" if False else "MixShader", Fac=hole, i1=b, i2=n("BsdfTransparent").outputs[0]).outputs[0]
    out(n, b); return m

@memo
def cloth(name="cloth", scale=1.0, stripe=None, period=.1, sheen=.45, knit=1.0):
    """soft fabric: colour from the sculpt, woven bump that follows the body, optional crisp stripes along the limb"""
    m, n = kit.mat(name); c = attr(n, "col").outputs["Color"]; r = attr(n, "rest").outputs["Vector"]; s = n("SeparateXYZ", Vector=r)
    if stripe: c = n.mix(n.ramp(n.math("PINGPONG", s.outputs[2], period), [(.46 * period, 0.), (.54 * period, 1.)]), c, stripe)
    wv = n.math("MULTIPLY", n.math("SINE", n.math("MULTIPLY", s.outputs[2], 900. * scale)), n.math("SINE", n.math("MULTIPLY", n.math("ADD", s.outputs[0], s.outputs[1]), 620. * scale))); big = n("TexNoise", Vector=r, Scale=9., Detail=3., Roughness=.5).outputs["Fac"]
    c = n.mix(n.ramp(big, [(.35, .3), (.65, 0.)]), c, n.mix(1., c, (.8, .72, .74), "MULTIPLY"))
    h = n.math("ADD", n.math("MULTIPLY", wv, .022 * knit), n.math("MULTIPLY", big, 1.2)); b = n("BsdfPrincipled", Base_Color=c, Roughness=.82, Normal=n("Bump", Strength=.4, Distance=.012, Height=h).outputs[0], Subsurface_Weight=.08, Subsurface_Radius=(1, .6, .4), Subsurface_Scale=.03, Sheen_Weight=sheen, Sheen_Roughness=.4, Specular_IOR_Level=.2)
    out(n, b.outputs[0]); return m

@memo
def gloss(name="gloss", rough=.28, coat=.5, metal=0.):
    """painted toy plastic, wood lacquer, shoes, noses: colour from the sculpt"""
    m, n = kit.mat(name); out(n, n("BsdfPrincipled", Base_Color=attr(n, "col").outputs["Color"], Roughness=rough, Metallic=metal, Coat_Weight=coat, Coat_Roughness=.12, Specular_IOR_Level=.4).outputs[0]); return m

@memo
def hairmat(name="hair"):
    m, n = kit.mat(name); c = attr(n, "col").outputs["Color"]; r = attr(n, "rest").outputs["Vector"]
    st = n("TexNoise", Vector=n("Mapping", Vector=r, Scale=(1, 1, .03)).outputs[0], Scale=110., Detail=2.).outputs["Fac"]; c = n.mix(n.ramp(st, [(.3, 0.), (.75, 1.)]), n.mix(1., c, (.74, .68, .68), "MULTIPLY"), n.mix(1., c, (1.28, 1.22, 1.15), "MULTIPLY"))
    out(n, n("BsdfPrincipled", Base_Color=c, Roughness=.52, Normal=n("Bump", Strength=.5, Distance=.005, Height=st).outputs[0], Subsurface_Weight=.05, Subsurface_Scale=.02, Sheen_Weight=.2, Specular_IOR_Level=.35, Coat_Weight=.05, Coat_Roughness=.4).outputs[0]); return m

@memo
def mouth_inside():
    """the bag behind the mouth"""
    m, n = kit.mat("mouth_in"); d = n("BsdfPrincipled", Base_Color=(*hx("8E2130"), 1), Roughness=.35, Emission_Color=(*hx("8A1A2A"), 1), Emission_Strength=.40)
    out(n, d.outputs[0]); return m

# ---------- eyes ----------
IR = .60      # iris radius on the unit eye
@memo
def sclera():
    m, n = kit.mat("sclera"); s = n("SeparateXYZ", Vector=n("TexCoord").outputs["Object"]); r = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", s.outputs[0], s.outputs[0]), n.math("MULTIPLY", s.outputs[2], s.outputs[2])))
    vein = n("TexVoronoi", feature="DISTANCE_TO_EDGE", Vector=n("TexCoord").outputs["Object"], Scale=3.4).outputs[0]; c = n.ramp(r, [(.62, hx("FBF7F0")), (.86, hx("F6E6DE")), (.99, hx("E9B9AC"))]); c = n.mix(n.math("MULTIPLY", n.ramp(vein, [(.0, 1.), (.025, 0.)]), n.ramp(r, [(.78, 0.), (1., .22)])), c, hx("D8574F"))
    out(n, n("BsdfPrincipled", Base_Color=c, Roughness=.3, Subsurface_Weight=.12, Subsurface_Radius=(1, .5, .4), Subsurface_Scale=.05, Emission_Color=c, Emission_Strength=.045).outputs[0]); return m
@memo
def iris(dark, mid, light):
    m, n = kit.mat("iris"); s = n("SeparateXYZ", Vector=n("TexCoord").outputs["Object"]); M = n.math; x, z = s.outputs[0], s.outputs[2]; r = M("MAXIMUM", M("SQRT", M("ADD", M("MULTIPLY", x, x), M("MULTIPLY", z, z))), 1e-4); f = M("DIVIDE", r, IR)
    fib = n("TexNoise", Vector=n("CombineXYZ", i0=M("MULTIPLY", M("DIVIDE", x, r), 6.), i1=M("MULTIPLY", M("DIVIDE", z, r), 6.), i2=M("MULTIPLY", r, 2.2)).outputs[0], Scale=1.9, Detail=3.).outputs["Fac"]
    ff = M("ADD", f, M("MULTIPLY", M("SUBTRACT", fib, .5), .34)); c = n.ramp(ff, [(.36, light), (.56, mid), (.80, mid), (.97, dark)]); c = n.mix(n.ramp(fib, [(.52, 0.), (.72, .55)]), c, light)
    low = n.ramp(M("ADD", M("MULTIPLY", z, -1.), .3), [(.1, 0.), (.85, 1.)]); c = n.mix(low, n.mix(1., c, (.50, .52, .62), "MULTIPLY"), n.mix(1., c, (1.35, 1.35, 1.25), "MULTIPLY"))
    pup = attr(n, "pupil", "OBJECT").outputs["Fac"]; k = n("MapRange", Value=f, From_Min=M("SUBTRACT", pup, .035), From_Max=M("ADD", pup, .035), interpolation_type="SMOOTHSTEP").outputs[0]; c = n.mix(n.ramp(f, [(.93, 0.), (1., .85)]), c, tuple(v * .22 for v in dark)); c = n.mix(k, (.002, .002, .004), c)
    out(n, n("BsdfPrincipled", Base_Color=c, Roughness=.45, Specular_IOR_Level=.15, Emission_Color=c, Emission_Strength=.30).outputs[0]); return m
SHINE = [2.6]
@memo
def cornea():
    """clear wet shell: real reflections plus two catchlights that always sit upper left and lower right of the lens axis"""
    m, n = kit.mat("cornea"); M = n.math; nr = n("VectorTransform", vector_type="NORMAL", convert_from="WORLD", convert_to="CAMERA", Vector=n("NewGeometry").outputs["Normal"]); s = n("SeparateXYZ", Vector=nr.outputs[0]); x, y = s.outputs[0], s.outputs[1]
    def disc(cx, cy, rx, ry, soft, p=3.):
        a = M("POWER", M("ABSOLUTE", M("DIVIDE", M("SUBTRACT", x, cx), rx)), p); b = M("POWER", M("ABSOLUTE", M("DIVIDE", M("SUBTRACT", y, cy), ry)), p); return n("MapRange", Value=M("ADD", a, b), From_Min=1 - soft, From_Max=1 + soft, To_Min=1., To_Max=0., interpolation_type="SMOOTHSTEP").outputs[0]
    k = M("ADD", disc(-.26, .35, .125, .15, .25, 2.6), M("MULTIPLY", disc(.27, -.30, .065, .065, .4, 2.), .6), clamp=True)
    fr = n("LayerWeight", Blend=.12).outputs["Fresnel"]; wet = n("MixShader", Fac=M("MULTIPLY", M("MAXIMUM", M("SUBTRACT", fr, .02), 0.), .8), i1=n("BsdfTransparent").outputs[0], i2=n("BsdfGlossy", Roughness=.04).outputs[0]).outputs[0]
    cam = n("LightPath"); v = M("MAXIMUM", cam.outputs["Is Camera Ray"], cam.outputs["Is Glossy Ray"]); k = M("MULTIPLY", k, v); e = n("Emission", Color=(1, .985, .95, 1), Strength=SHINE[0]); e.name = "shine"
    out(n, n("MixShader", Fac=k, i1=wet, i2=e.outputs[0]).outputs[0]); return m
def set_shine(v):
    """catchlight strength, lower at night"""
    SHINE[0] = v
    for m in bpy.data.materials:
        if m.name.startswith("cornea"): m.node_tree.nodes["shine"].inputs[1].default_value = v

def ball_mesh(dark, mid, light):
    """unit eye looking to -y: white, a rounded edge, and a real hollow iris"""
    k = ("ball", dark, mid, light)
    if k in _cache: return _cache[k]
    a0 = math.asin(IR); th = np.concatenate([np.linspace(math.pi, a0 + .03, 30)]); pr = [(math.sin(t), -math.cos(t)) for t in th] + [(IR, -math.cos(a0) + .012)]; ni = len(pr) - 1
    for f in np.linspace(1, 0, 14)[1:]: pr.append((IR * f, -math.cos(a0) + .012 + .15 * (1 - f * f) ** .8 * 1.0))
    n = 48; a = np.linspace(0, 2 * np.pi, n, endpoint=False); V = np.array([[r * math.cos(t), y, r * math.sin(t)] for r, y in pr for t in a]); i = np.arange(len(pr) - 1)[:, None] * n; j = np.arange(n)[None]; F = np.stack([i + j, i + (j + 1) % n, i + n + (j + 1) % n, i + n + j], -1).reshape(-1, 4)[:, ::-1]
    me = bpy.data.meshes.new("ball"); o = bpy.data.objects.new("tmp", me); put(o, V, F); bpy.data.objects.remove(o); me.materials.append(sclera()); me.materials.append(iris(dark, mid, light)); mi = np.zeros(len(F), "i4"); mi[ni * n:] = 1; me.polygons.foreach_set("material_index", mi); _cache[k] = me; return me
def cornea_mesh():
    if "corn" in _cache: return _cache["corn"]
    a0 = math.asin(IR) * 1.12; n = 48; a = np.linspace(0, 2 * np.pi, n, endpoint=False); V = []
    for t in np.linspace(math.pi * .62, .0001, 34):
        r = 1.012 + .022 * kit.smooth((a0 * 1.25 - t) / (a0 * 1.25)); V += [[r * math.sin(t) * math.cos(b), -r * math.cos(t), r * math.sin(t) * math.sin(b)] for b in a]
    i = np.arange(33)[:, None] * n; j = np.arange(n)[None]; F = np.stack([i + j, i + (j + 1) % n, i + n + (j + 1) % n, i + n + j], -1).reshape(-1, 4)[:, ::-1]
    me = bpy.data.meshes.new("cornea"); o = bpy.data.objects.new("tmp", me); put(o, np.array(V), F); bpy.data.objects.remove(o); me.materials.append(cornea()); _cache["corn"] = me; return me
@memo
def lidmat(c):
    m, n = kit.mat("lid"); out(n, n("BsdfPrincipled", Base_Color=(*c, 1), Roughness=.4, Subsurface_Weight=.22, Subsurface_Radius=(1, .32, .18), Subsurface_Scale=.04, Coat_Weight=.2, Coat_Roughness=.25, Specular_IOR_Level=.4).outputs[0]); return m

class Eye:
    """One eye with its own lids. pos and rad in head space, yaw/pitch = where it faces at rest (0 = front, 180 = back)."""
    def __init__(s, name, parent, pos, rad, yaw, lid, colors, side, lash=.034, pitch=0, lashcol="2A1712"):
        s.e = empty(name, parent); s.pos, s.rad, s.side = Vector(pos), Vector(rad), side; s.R = Matrix.Rotation(math.radians(yaw), 4, "Z") @ Matrix.Rotation(math.radians(pitch), 4, "X"); s.lashr = lash
        s.ball = new(name + "_ball", None, s.e, ball_mesh(*colors)); s.wet = new(name + "_wet", None, s.e, cornea_mesh()); s.wet.visible_shadow = False
        s.up = new(name + "_lidU", lidmat(lid), s.e); s.lo = new(name + "_lidL", lidmat(lid), s.e); s.la = new(name + "_lash", kit_plain(lashcol), s.e) if lash else None; s.ball["pupil"] = .45; s.last = None
    def matrix(s, pop=1., squash=0.): r = s.rad * pop; return Matrix.Translation(s.pos) @ s.R @ Matrix.Diagonal((r.x * (1 + .16 * squash), r.y * (1 - .30 * squash), r.z * (1 + .10 * squash), 1))
    def lid(s, ob, edge, back, ro=1.10, ri=1.02):
        u = np.linspace(.0, np.pi, 36); sg = 1 if back > 0 else -1; E = edge(u); rr = np.concatenate([np.full(9, ro), (ro + ri) / 2 + (ro - ri) / 2 * np.cos(np.linspace(0, np.pi, 7))[1:], [ri]]); da = np.sin(np.linspace(0, np.pi, 7))[1:] * (ro - ri) / 2
        ph = np.array([np.concatenate([np.linspace(back, e, 9), e - sg * da, [e + sg * .5]]) for e in E]); tp = np.minimum(1, np.sin(u) * 1.7)[:, None] ** .8; rr2 = .985 + (rr[None] - .985) * tp; X = rr2 * np.cos(u)[:, None]; S = rr2 * np.sin(u)[:, None]; V = np.stack([X, -S * np.cos(ph), S * np.sin(ph)], -1).reshape(-1, 3); m = len(rr); i = np.arange(35)[:, None] * m; j = np.arange(m - 1)[None]
        F = np.stack([i + j, i + j + 1, i + m + j + 1, i + m + j], -1).reshape(-1, 4); put(ob, V, F if sg > 0 else F[:, ::-1])
    def set(s, gaze=(0, 0), up=1., low=1., slant=0., cheek=0., pop=1., squash=0., pupil=.45):
        """up/low: 0 closed, 1 relaxed open, 1.35 wide. slant >0 angry, <0 sad. cheek pushes the lower lid up in the middle"""
        s.e.matrix_basis = s.matrix(pop, squash); q = Matrix.Rotation(math.radians(gaze[0]), 4, "Z") @ Matrix.Rotation(math.radians(-gaze[1]), 4, "X"); s.ball.matrix_basis = q; s.wet.matrix_basis = q
        if abs(s.ball["pupil"] - pupil) > 1e-4: s.ball["pupil"] = float(pupil); s.ball.update_tag()
        k = tuple(round(v, 4) for v in (up, low, slant, cheek))
        if k == s.last: return
        s.last = k; mid = math.radians(-20); sd = s.side; ue = mid + (math.radians(52) - mid) * up; le = mid + (math.radians(-54) - mid) * low
        def U(u): return np.maximum(ue + math.radians(slant) * np.cos(u) * sd * (.35 + .65 * min(up, 1)), mid + .012 + (le - mid) * 0)
        def L(u): return np.minimum(le + math.radians(cheek) * np.sin(u) ** 2, U(u) - .02)
        s.lid(s.up, U, math.radians(165)); s.lid(s.lo, L, math.radians(-165))
        if s.la:
            u = np.linspace(.10, np.pi - .10, 30); e = U(u) - .035; r = 1.095; P = np.stack([r * np.cos(u), -r * np.sin(u) * np.cos(e), r * np.sin(u) * np.sin(e)], 1); put(s.la, *sweep(P, s.lashr * (np.sin(np.linspace(.12, np.pi - .12, 30)) ** .55), 8, 1., P))
@memo
def kit_plain(h, rough=.5): return kit.plain("p" + h, hx(h), rough)
