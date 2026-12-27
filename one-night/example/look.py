"""Shared mesh builders and surface materials for bob.py and office.py. Everything is numpy + nodes, no files."""
import bpy, math, numpy as np
from mathutils import Vector, Matrix, Euler
import kit

TAU = 2 * math.pi
def ss(a, b, x):
    x = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)

def wob(p, scale=1.0, seed=0, oct=3):
    """cheap smooth noise in about -1..1 for (n,3) points: a sum of warped sines"""
    r = np.random.RandomState(seed); p = np.asarray(p, float) * scale; out = 0; amp = 1.0; tot = 0
    for o in range(oct):
        a = 0
        for k in range(4):
            d = r.normal(size=3); d /= np.linalg.norm(d); e = r.normal(size=3); e /= np.linalg.norm(e)
            a = a + np.sin((p @ d) * 2 ** o + r.rand() * TAU + 1.3 * np.sin((p @ e) * 1.7 * 2 ** o + r.rand() * TAU))
        out = out + a * amp / 2.4; tot += amp; amp *= .5
    return out / tot

def rot(rx=0, ry=0, rz=0):
    return np.array(Euler((math.radians(rx), math.radians(ry), math.radians(rz))).to_matrix())

# ---------- objects ----------
def empty(name, parent=None, loc=(0, 0, 0), rotd=(0, 0, 0)):
    o = kit.link(bpy.data.objects.new(name, None), parent); o.location = loc; o.rotation_euler = [math.radians(a) for a in rotd]; return o

def grid_faces(nr, nc, wrap=True, flip=False):
    """nr rows of nc verts; wrap closes the row"""
    c = np.arange(nc if wrap else nc - 1); r = np.arange(nr - 1); R, C = np.meshgrid(r, c, indexing="ij"); D = (C + 1) % nc
    q = np.stack([R * nc + C, R * nc + D, (R + 1) * nc + D, (R + 1) * nc + C], -1).reshape(-1, 4)
    return q[:, ::-1] if flip else q

def mesh(name, co, faces, mat=None, parent=None, smooth=True, attrs=None, link=True):
    co = np.asarray(co, "f4").reshape(-1, 3); me = bpy.data.meshes.new(name); me.vertices.add(len(co)); me.vertices.foreach_set("co", co.ravel())
    if isinstance(faces, np.ndarray): sizes = np.full(len(faces), faces.shape[1], "i4"); idx = faces.astype("i4").ravel()
    else: sizes = np.array([len(f) for f in faces], "i4"); idx = np.array([i for f in faces for i in f], "i4")
    me.loops.add(len(idx)); me.loops.foreach_set("vertex_index", idx); me.polygons.add(len(sizes))
    me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype("i4")); me.polygons.foreach_set("use_smooth", np.full(len(sizes), smooth))
    me.update(calc_edges=True)
    if mat: me.materials.append(mat)
    for k, v in (attrs or {}).items(): attr(me, k, v)
    if not link: return me
    return kit.link(bpy.data.objects.new(name, me), parent)

def attr(me, k, v):
    v = np.asarray(v, "f4"); vec = v.ndim == 2; a = me.attributes.get(k) or me.attributes.new(k, "FLOAT_VECTOR" if vec else "FLOAT", "POINT"); a.data.foreach_set("vector" if vec else "value", v.ravel())

def setv(o, co):
    me = o.data; me.vertices.foreach_set("co", np.asarray(co, "f4").ravel()); me.update()

def normals(co, faces):
    n = np.zeros_like(co); a, b, c, d = (co[faces[:, i]] for i in range(4)); f = np.cross(c - a, d - b)
    for i in range(4):
        for k in range(3): n[:, k] += np.bincount(faces[:, i], f[:, k], len(co))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

class Hair:
    """strands: pts (n, k, 3), radius per point"""
    def __init__(s, name, n, k, mat, parent, r0=.0003, r1=.00005):
        s.n, s.k = n, k; cu = bpy.data.hair_curves.new(name); cu.add_curves([k] * n); cu.materials.append(mat); s.o = kit.link(bpy.data.objects.new(name, cu), parent)
        a = cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT"); t = np.linspace(0, 1, k); a.data.foreach_set("value", np.tile(r0 + (r1 - r0) * t ** 1.5, n).astype("f4"))
    def set(s, pts):
        s.o.data.attributes["position"].data.foreach_set("vector", np.asarray(pts, "f4").ravel()); s.o.data.update_tag()

def box(name, size, mat, parent=None, loc=(0, 0, 0), rotd=(0, 0, 0), bev=.004, seg=2, wear=None, room=False):
    """rounded box; the rounded edges can carry a second, worn material"""
    import bmesh
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1); bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if bev: bmesh.ops.bevel(bm, geom=bm.edges[:], offset=min(bev, min(size) * .45), segments=seg, profile=.5, affect="EDGES")
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); me.materials.append(mat)
    ar = np.empty(len(me.polygons)); me.polygons.foreach_get("area", ar); big = np.argsort(ar)[-6:]; sm = np.ones(len(ar), bool); sm[big] = False
    me.polygons.foreach_set("use_smooth", sm)                          # flat sides, round edges
    if wear: me.materials.append(wear); me.polygons.foreach_set("material_index", sm.astype("i4"))
    o = kit.link(bpy.data.objects.new(name, me), parent); T = Matrix.LocRotScale(Vector(loc), Euler([math.radians(a) for a in rotd]), None)
    if room: me.transform(T)                                            # textures in room coordinates (walls, floor, desk)
    else: o.matrix_basis = T
    return o

def lathe(name, prof, mat, parent=None, loc=(0, 0, 0), rotd=(0, 0, 0), n=64, smooth=True):
    """prof: list of (r, z), from the bottom up; outside is outside"""
    p = np.array(prof, float); a = np.arange(n) / n * TAU
    co = np.stack([p[:, 0:1] * np.cos(a), p[:, 0:1] * np.sin(a), np.repeat(p[:, 1:2], n, 1)], -1); o = mesh(name, co, grid_faces(len(p), n), mat, parent, smooth)
    o.location = loc; o.rotation_euler = [math.radians(x) for x in rotd]; return o

def soft(prof, r=.002, k=4):
    """round the corners of a lathe profile"""
    P = [np.array(p, float) for p in prof]; out = [P[0]]
    for a, b, c in zip(P, P[1:], P[2:]):
        u, v = a - b, c - b; lu, lv = np.linalg.norm(u), np.linalg.norm(v); d = min(r, lu * .45, lv * .45); s, e = b + u / max(lu, 1e-9) * d, b + v / max(lv, 1e-9) * d
        out += [(1 - t) ** 2 * s + 2 * t * (1 - t) * b + t * t * e for t in np.linspace(0, 1, k)]
    return out + [P[-1]]

def frames(P, ref=None):
    """tangent and two normals along a polyline (parallel transport)"""
    P = np.asarray(P, float); T = np.gradient(P, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    n = np.array(ref if ref is not None else ((0, 0, 1) if abs(T[0][2]) < .9 else (1, 0, 0)), float); A = np.empty_like(P)
    for i, t in enumerate(T): n = n - t * (n @ t); n /= max(np.linalg.norm(n), 1e-9); A[i] = n
    return T, A, np.cross(T, A)

def tube_co(P, r, n=10, ref=None):
    T, A, B = frames(P, ref); a = np.arange(n) / n * TAU; r = np.broadcast_to(np.asarray(r, float), (len(P),))
    return P[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * A[:, None] + np.sin(a)[None, :, None] * B[:, None])

def tube(name, P, r, mat, parent=None, n=10, ref=None):
    P = np.asarray(P, float); return mesh(name, tube_co(P, r, n, ref), grid_faces(len(P), n), mat, parent)

def spline(pts, n=40):
    """Catmull-Rom through points"""
    p = np.asarray(pts, float); p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); m = len(p) - 3; u = np.linspace(0, m - 1e-6, n); i = u.astype(int); t = (u - i)[:, None]
    a, b, c, d = p[i], p[i + 1], p[i + 2], p[i + 3]; return .5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)

def sheet(name, w, h, mat, parent=None, loc=(0, 0, 0), rotd=(0, 0, 0), curl=.004, seed=0, n=14, thick=.0003):
    """a sheet of paper that never lies quite flat; uv attribute 'pg' 0..1"""
    u, v = np.meshgrid(np.linspace(-.5, .5, n), np.linspace(-.5, .5, n)); r = np.random.RandomState(seed); s = r.rand(4)
    z = curl * (ss(.2, .5, u * np.sign(s[0] - .5)) * ss(-.3, .5, v * np.sign(s[1] - .5)) * 2 + .25 * np.sin(u * 5 + s[2] * 6) * np.sin(v * 4 + s[3] * 6) + .25)
    co = np.stack([u * w, v * h, z], -1).reshape(-1, 3); F = grid_faces(n, n, False); i = np.concatenate([np.arange(n - 1), (n - 1) + n * np.arange(n - 1), n * n - 1 - np.arange(n - 1), n * (n - 1) - n * np.arange(n - 1)]); j = np.roll(i, -1); k = n * n; pg = np.stack([u + .5, v + .5, u * 0 + r.rand()], -1).reshape(-1, 3)
    co = np.concatenate([co, co - (0, 0, thick)]); F = np.concatenate([F, F[:, ::-1] + k, np.stack([i + k, j + k, j, i], 1)]); o = mesh(name, co, F, mat, parent, attrs={"pg": np.concatenate([pg, pg])}); sm = np.ones(len(F), bool); sm[-len(i):] = False; o.data.polygons.foreach_set("use_smooth", sm)
    o.location = loc; o.rotation_euler = [math.radians(a) for a in rotd]; return o

# ---------- blended solids ----------
def nets(f, org, h):
    """surface nets: a smooth quad mesh of f = 0 (f < 0 inside)"""
    s = f < 0; nx, ny, nz = f.shape; c = np.zeros((nx - 1, ny - 1, nz - 1), "i4")
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1): c += s[i:nx - 1 + i, j:ny - 1 + j, k:nz - 1 + k]
    act = np.argwhere((c > 0) & (c < 8)); idx = np.full(c.shape, -1, "i4"); idx[tuple(act.T)] = np.arange(len(act)); acc = np.zeros((len(act), 3)); cnt = np.zeros(len(act))
    for ax in range(3):
        for p in (0, 1):
            for q in (0, 1):
                o = np.zeros(3, int); b = [k for k in range(3) if k != ax]; o[b[0]], o[b[1]] = p, q; e = o.copy(); e[ax] = 1
                A = f[tuple((act + o).T)]; B = f[tuple((act + e).T)]; m = (A < 0) != (B < 0); t = np.where(m, A / np.where(m, A - B, 1), 0); P = np.repeat(o[None].astype(float), len(act), 0); P[:, ax] = t; acc += P * m[:, None]; cnt += m
    co = (act + acc / cnt[:, None]) * h + org; F = []
    for ax in range(3):
        b = [(ax + 1) % 3, (ax + 2) % 3]; a0 = np.take(s, range(f.shape[ax] - 1), ax); a1 = np.take(s, range(1, f.shape[ax]), ax); e = np.argwhere(a0 != a1); e = e[(e[:, b[0]] > 0) & (e[:, b[1]] > 0) & (e[:, b[0]] < f.shape[b[0]] - 1) & (e[:, b[1]] < f.shape[b[1]] - 1)]
        d = []
        for p, q in ((1, 1), (0, 1), (0, 0), (1, 0)): x = e.copy(); x[:, b[0]] -= p; x[:, b[1]] -= q; d.append(idx[tuple(x.T)])
        q = np.stack(d, 1); fl = ~a0[tuple(e.T)]; q[fl] = q[fl][:, ::-1]; F.append(q)
    return co, np.concatenate(F)

def smin(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)
def cone(P, a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; t = np.clip(((P - a) @ d) / max(d @ d, 1e-12), 0, 1); return np.linalg.norm(P - a - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)
def ell(P, c, r, R=None):
    q = P - np.asarray(c, float); q = q @ R if R is not None else q; r = np.asarray(r, float); k0 = np.linalg.norm(q / r, axis=-1); k1 = np.linalg.norm(q / r ** 2, axis=-1); return k0 * (k0 - 1) / np.maximum(k1, 1e-9)
def rbox(P, c, s, r, R=None):
    q = P - np.asarray(c, float); q = q @ R if R is not None else q; q = np.abs(q) - (np.asarray(s, float) - r); return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - r
def field(lo, hi, h):
    lo = np.asarray(lo, float); n = np.ceil((np.asarray(hi) - lo) / h).astype(int) + 1; return np.stack(np.meshgrid(*[lo[i] + np.arange(n[i]) * h for i in range(3)], indexing="ij"), -1), lo

# ---------- pixel letters ----------
_F = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:-./ ", """0e11111f111111 1e11111e11111e 0e11101010110e 1e11111111111e 1f10101e10101f 1f10101e101010 0e11101713110f 1111111f111111 0e04040404040e 0702020202120c 11121418141211 1010101010101f 111b1515111111 11191513111111 0e11111111110e 1e11111e101010 0e11111115120d 1e11111e141211 0f10100e01011e 1f040404040404 1111111111110e 11111111110a04 11111115151b11 11110a040a1111 11110a04040404 1f01020408101f 0e11131519110e 040c040404040e 0e11010204081f 1f02040201110e 02060a121f0202 1f101e0101110e 0608101e11110e 1f010204080808 0e11110e11110e 0e11110f01020c 000404000404 0000001f0000 00000000000c0c 01010204081010 00""".split()))
def text_co(s, px=.001, center=True, gap=.12):
    V = []; x = 0
    for ch in s.upper():
        g = _F.get(ch, "00"); g = g.ljust(14, "0")
        for r in range(7):
            b = int(g[r * 2:r * 2 + 2], 16)
            for c in range(5):
                if b >> (4 - c) & 1: X, Y = x + c, 6 - r; V += [(X, Y, 0), (X + 1 - gap, Y, 0), (X + 1 - gap, Y + 1 - gap, 0), (X, Y + 1 - gap, 0)]
        x += 6
    V = np.array(V or [(0, 0, 0)] * 4, float)
    if center: V -= ((x - 1) / 2, 3.5, 0)
    return V * px
def text(name, s, px, mat, parent=None, loc=(0, 0, 0), rotd=(0, 0, 0), center=True, gap=.0):
    V = text_co(s, px, center, gap); o = mesh(name, V, np.arange(len(V)).reshape(-1, 4), mat, parent, False); o.location = loc; o.rotation_euler = [math.radians(a) for a in rotd]; return o
def retext(o, s, px, center=True, gap=.0):
    old = o.data; m = old.materials[0]; V = text_co(s, px, center, gap); o.data = mesh("txt", V, np.arange(len(V)).reshape(-1, 4), m, link=False); bpy.data.meshes.remove(old)

# ---------- many small things -> few objects (a scene of 5,000 objects costs 2 seconds per picture before the first ray) ----------
def _tree(o, M0, stop, out):
    for c in o.children:
        if c in stop: continue
        T = M0 @ c.matrix_basis
        if c.type == "MESH" and not c.modifiers and c.visible_shadow and c.visible_diffuse: out.append((c, T))
        if c.type in ("MESH", "EMPTY"): _tree(c, T, stop, out)
def merge(root, name, stop=(), keep=()):
    """bakes every still mesh below root into one object; the old local coordinates stay in the attribute 'op' for the textures"""
    X = []; _tree(root, Matrix(), set(stop), X); X = [(o, T) for o, T in X if o not in keep]
    if not X: return None
    CO, OP, LV, LS, MI, SM, mats = [], [], [], [], [], [], {}; AT = dict(pg=[], uvk=[]); nv = nl = 0
    def get(col, prop, n, t): a = np.empty(n, t); col.foreach_get(prop, a); return a
    for o, T in X:
        me = o.data; n, l, p = len(me.vertices), len(me.loops), len(me.polygons); co = get(me.vertices, "co", n * 3, "f4").reshape(-1, 3); mi = get(me.polygons, "material_index", p, "i4")
        A = np.array(T); CO.append(co @ A[:3, :3].T + A[:3, 3]); OP.append(co); LV.append(get(me.loops, "vertex_index", l, "i4") + nv); LS.append(get(me.polygons, "loop_start", p, "i4") + nl); SM.append(get(me.polygons, "use_smooth", p, bool))
        mp = np.array([mats.setdefault(m, len(mats)) for m in me.materials] or [0]); MI.append(mp[np.clip(mi, 0, len(mp) - 1)])
        for k, a in AT.items(): b = me.attributes.get(k); a.append(get(b.data, "vector", n * 3, "f4").reshape(-1, 3) if b else np.zeros((n, 3), "f4"))
        nv += n; nl += l
    me = bpy.data.meshes.new(name); me.vertices.add(nv); me.vertices.foreach_set("co", np.concatenate(CO).astype("f4").ravel()); me.loops.add(nl); me.loops.foreach_set("vertex_index", np.concatenate(LV)); st = np.concatenate(LS); me.polygons.add(len(st)); me.polygons.foreach_set("loop_start", st); me.polygons.foreach_set("use_smooth", np.concatenate(SM))
    for m in mats: me.materials.append(m)
    me.polygons.foreach_set("material_index", np.concatenate(MI).astype("i4")); me.update(calc_edges=True); attr(me, "op", np.concatenate(OP))
    for k, a in AT.items(): attr(me, k, np.concatenate(a))
    r = kit.link(bpy.data.objects.new(name, me), root); old = {o.data for o, _ in X}
    for o, _ in X:
        for c in list(o.children): c.matrix_basis = o.matrix_basis @ c.matrix_basis; c.parent = o.parent
    bpy.data.batch_remove([o for o, _ in X]); bpy.data.batch_remove([m for m in old if m.users == 0]); return r

# ---------- materials ----------
class Mat:
    """a Principled material under construction. m.p = object coords in metres, m.noise(scale) etc."""
    baked = False                                                       # True while office.py makes its materials: coordinates come from the attribute 'op'
    def __init__(s, name, coords="Object"):
        s.m, s.n = kit.mat(name); n = s.n; s.b = n("BsdfPrincipled"); s.out = n("OutputMaterial"); n.link(s.b.outputs[0], s.out.inputs[0]); s.h = None
        s.p = n("Attribute", attribute_name="op").outputs["Vector"] if Mat.baked else n("TexCoord").outputs[coords]
    def at(s, name, vec=False): a = s.n("Attribute", attribute_name=name); return a.outputs["Vector" if vec else "Fac"]
    def noise(s, scale, det=4, rough=.55, stretch=None, off=0, vec=None, dist=0.0):
        v = vec or s.p
        if stretch or off: v = s.n("Mapping", Vector=v, Location=(off, off * .7, off * .3), Scale=stretch or (1, 1, 1)).outputs[0]
        return s.n("TexNoise", Vector=v, Scale=float(scale), Detail=float(det), Roughness=rough, Distortion=float(dist)).outputs[0]
    def rand(s): return s.n("ObjectInfo").outputs["Random"]
    def m2(s, op, a, b=None, c=None, clamp=False): return s.n.math(op, a, b, c, clamp)
    def step(s, x, a, b, lo=0.0, hi=1.0):
        d = s.n("MapRange", interpolation_type="SMOOTHSTEP"); s.n.link(x, d.inputs[0])
        for i, v in zip((1, 2, 3, 4), (a, b, lo, hi)): d.inputs[i].default_value = v
        return d.outputs[0]
    def bump(s, h, dist=.001, k=1.0):
        d = s.n("Bump", Height=h, Distance=dist, Strength=k)
        if s.h: s.n.link(s.h, d.inputs["Normal"])
        s.h = d.outputs[0]; s.n.link(s.h, s.b.inputs["Normal"])
    def lite(s, col, metal=False):
        """bounced light sees one flat colour instead of the whole texture: same light in the room, a third less work"""
        lp = s.n("LightPath"); d = s.n("BsdfDiffuse", Color=(*[x * (.4 if metal else .9) for x in col], 1)); m = s.n("MixShader"); s.n.link(lp.outputs["Is Diffuse Ray"], m.inputs[0]); s.n.link(s.b.outputs[0], m.inputs[1]); s.n.link(d.outputs[0], m.inputs[2]); s.n.link(m.outputs[0], s.out.inputs[0]); return s.m
    def set(s, **k):
        for a, v in k.items():
            i = s.b.inputs[a.replace("_", " ")]
            if isinstance(v, bpy.types.NodeSocket): s.n.link(v, i)
            else: i.default_value = (*v, 1) if isinstance(v, tuple) and len(v) == 3 and i.type == "RGBA" else v
        return s
    def scratches(s, scale=30, amount=.04, seed=0):
        """thin straight lines in a few directions"""
        r = np.random.RandomState(seed); out = None; mask = s.step(s.noise(scale * .22, 1, off=seed + 1), .48, .62)
        for k in range(3):
            d = r.normal(size=3); d /= np.linalg.norm(d); e = np.cross(d, r.normal(size=3)); e /= np.linalg.norm(e); dot = lambda w, f: s.n("VectorMath", operation="DOT_PRODUCT", i0=s.p, i1=tuple(w * f)).outputs["Value"]
            x = dot(d, scale * 5.); i = s.m2("FLOOR", x); h = s.n("TexWhiteNoise", noise_dimensions="1D", W=s.m2("ADD", i, k * 71.3)); f = s.m2("SUBTRACT", s.m2("FRACT", x), s.m2("ADD", s.m2("MULTIPLY", h.outputs[0], .6), .2)); y = s.m2("FRACT", s.m2("ADD", dot(e, scale * .55), s.m2("MULTIPLY", h.outputs[0], 97.)))
            g = s.m2("MULTIPLY", s.step(s.m2("ABSOLUTE", f), 0, amount * 1.6, 1, 0), s.m2("MULTIPLY", s.step(s.m2("ABSOLUTE", s.m2("SUBTRACT", y, .5)), .05, .30, 1, 0), s.m2("GREATER_THAN", s.m2("FRACT", s.m2("MULTIPLY", h.outputs[0], 13.7)), .72))); out = g if out is None else s.m2("MAXIMUM", out, g)
        return s.m2("MULTIPLY", out, mask)

def plastic(name, col, rough=.45, grime=.5, scr=.5, grain=.00025, spec=.5, coat=0.0):
    m = Mat(name); n = m.n; big = m.noise(5, 5, .6); fine = m.noise(60, 4); dirt = m.step(big, .45, .72); s = m.scratches(26)
    c = n.mix(m.m2("MULTIPLY", dirt, grime), col, tuple(x * .55 + .01 * w for x, w in zip(col, (1.4, 1, .6)))); c = n.mix(m.m2("MULTIPLY", s, scr * .6), c, tuple(min(1, x * 1.5 + .06) for x in col))
    m.set(Base_Color=c, Roughness=m.m2("ADD", m.m2("MULTIPLY", m.m2("ADD", fine, big), .28), rough - .26), Specular_IOR_Level=spec, Coat_Weight=coat, Coat_Roughness=.2)
    if grain: m.bump(m.noise(900, 2), grain)
    m.bump(m.m2("MULTIPLY", s, -1.0), .0003 * scr + 1e-6); return m.lite(col)

def painted(name, col, metal=(.45, .44, .42), rough=.42, chips=.5, rust=0.0, hammer=.0002):
    m = Mat(name); n = m.n; ch = m.noise(22, 8, .68); c = m.step(ch, .70 - .1 * chips, .72 - .1 * chips); s = m.scratches(16, .05, 3); bare = m.m2("MAXIMUM", c, m.m2("MULTIPLY", s, .7)); big = m.noise(3, 5); streak = m.noise(9, 4, .6, (1, 1, .12))
    b = n.mix(m.m2("MULTIPLY", m.step(streak, .45, .75), .45), col, tuple(x * .5 for x in col)); b = n.mix(m.m2("MULTIPLY", m.step(big, .4, .7), .3), b, tuple(min(1, x * 1.25) for x in col))
    mt = n.mix(rust, metal, (.22, .08, .03)); m.set(Base_Color=n.mix(bare, b, mt), Metallic=m.m2("MULTIPLY", bare, 1 - rust * .8), Roughness=m.m2("ADD", m.m2("MULTIPLY", big, .3), rough - .12)); m.bump(m.m2("MULTIPLY", c, -1.0), .0004); m.bump(m.noise(260, 2), hammer); return m.lite(col)

def metal(name, col=(.62, .61, .59), rough=.3, brushed=None):
    m = Mat(name); n = m.n; s = m.scratches(40, .06, 5); f = m.noise(8, 5); r = m.m2("ADD", m.m2("MULTIPLY", f, .35), rough - .15); r = m.m2("ADD", r, m.m2("MULTIPLY", s, .15))
    m.set(Base_Color=n.mix(m.step(f, .4, .75), col, tuple(x * .55 for x in col)), Metallic=1.0, Roughness=r); m.bump(m.noise(300, 2, .5, brushed) if brushed else m.noise(200, 2), .00012); m.bump(m.m2("MULTIPLY", s, -1.0), .0002); return m.lite(col, True)

def paper(name, col=(.78, .76, .70), lines=26, ink=(.05, .06, .12), stain=True, ruled=False, head=None):
    """printed page: 'pg' runs 0..1 over the sheet, z is a random number of the page"""
    m = Mat(name); n = m.n; pg = m.at("pg", True); s = n("SeparateXYZ", Vector=pg); u, v, w = s.outputs; row = m.m2("MULTIPLY", v, float(lines)); ri = m.m2("FLOOR", row); rf = m.m2("FRACT", row)
    if ruled: tx = m.step(m.m2("ABSOLUTE", m.m2("SUBTRACT", rf, .5)), .42, .47); inkm = m.m2("MULTIPLY", tx, .35)
    else:
        cv = n("CombineXYZ", X=m.m2("MULTIPLY", u, lines * 2.2), Y=m.m2("ADD", ri, m.m2("MULTIPLY", w, 90.0)), Z=0.0).outputs[0]
        wd = m.step(n("TexNoise", Vector=cv, Scale=1.4, Detail=0.0).outputs[0], .43, .47); lt = m.step(n("TexNoise", Vector=n("CombineXYZ", X=m.m2("MULTIPLY", u, lines * 11.), Y=m.m2("MULTIPLY", v, lines * 3.3), Z=m.m2("MULTIPLY", w, 50.)).outputs[0], Scale=1.0, Detail=1.0).outputs[0], .43, .51)
        body = m.m2("MULTIPLY", m.step(m.m2("ABSOLUTE", m.m2("SUBTRACT", rf, .5)), .18, .30, 1, 0), m.m2("MULTIPLY", wd, lt)); mg = m.m2("MULTIPLY", m.step(m.m2("ABSOLUTE", m.m2("SUBTRACT", u, .5)), .39, .40, 1, 0), m.step(m.m2("ABSOLUTE", m.m2("SUBTRACT", v, .5)), .42, .425, 1, 0)); inkm = m.m2("MULTIPLY", body, m.m2("MULTIPLY", mg, .85))
        if head: inkm = m.m2("MAXIMUM", inkm, m.m2("MULTIPLY", m.step(v, .90, .905), .0))
    fib = m.noise(180, 3); age = m.noise(9, 4); c = n.mix(m.m2("MULTIPLY", m.step(age, .45, .75), .35), col, tuple(a * b for a, b in zip(col, (.85, .72, .5)))); c = n.mix(m.m2("MULTIPLY", fib, .12), c, .4); c = n.mix(inkm, c, ink)
    if stain:
        d = n("VectorMath", operation="DISTANCE", i0=n("CombineXYZ", X=u, Y=m.m2("MULTIPLY", v, 1.4)).outputs[0], i1=(.68, .42, 0)).outputs["Value"]; d = m.m2("ADD", d, m.m2("MULTIPLY", m.noise(30, 3), .02)); ring = m.step(m.m2("ABSOLUTE", m.m2("SUBTRACT", d, .2)), .004, .014, 1, 0); ring = m.m2("MULTIPLY", ring, m.step(m.noise(22, 3), .35, .6)); c = n.mix(m.m2("MULTIPLY", ring, m.m2("MULTIPLY", m.m2("GREATER_THAN", w, .55), .75)), c, (.16, .07, .025))
    m.set(Base_Color=c, Roughness=.75, Specular_IOR_Level=.25); m.bump(fib, .00015); m.bump(m.noise(25, 3), .0008); return m.lite(col)

def cloth(name, col, col2=None, weave=.0011, rough=.85, sheen=.25, uv=True):
    """fine woven fabric; needs the 'uvk' attribute (metres) or uses object coords"""
    m = Mat(name); n = m.n; s = n("SeparateXYZ", Vector=m.at("uvk", True) if uv else m.p); a = m.m2("SINE", m.m2("MULTIPLY", m.m2("ADD", s.outputs[0], s.outputs[1]), TAU / weave / 1.4)); b = m.m2("SINE", m.m2("MULTIPLY", m.m2("SUBTRACT", s.outputs[0], m.m2("ADD", s.outputs[1], s.outputs[2])), TAU / weave / 5))
    w = m.m2("ADD", m.m2("MULTIPLY", a, .4), m.m2("MULTIPLY", b, .1)); big = m.noise(7, 4); c = n.mix(m.m2("ADD", m.m2("MULTIPLY", w, .3), .4, clamp=True), tuple(x * .72 for x in col), col2 or tuple(x * 1.25 for x in col)); c = n.mix(m.m2("MULTIPLY", m.step(big, .4, .7), .25), c, tuple(x * .6 for x in col))
    lint = m.step(m.noise(420, 1), .74, .78); c = n.mix(m.m2("MULTIPLY", lint, .05), c, (.5, .5, .5)); m.set(Base_Color=c, Roughness=rough, Sheen_Weight=sheen, Sheen_Roughness=.4, Specular_IOR_Level=.2); m.bump(w, .00025); m.bump(m.noise(60, 4), .0008); return m.lite(col)

def glow(name, col, s, sample=False):
    m, n = kit.mat(name); e = n("Emission", Color=(*col, 1), Strength=s); n.link(e.outputs[0], n("OutputMaterial").inputs[0])
    if not sample: m.cycles.emission_sampling = "NONE"
    return m
