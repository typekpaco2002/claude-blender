"""The people of "Don't wake the street". Blender 4.5, only code.

    import people
    milo = people.milo();  ball = people.bowling_ball()
    def at(t):                                             # every call starts from a clean pose, so any second can be rendered in any order
        milo.set(milo.walk(t, 2, 5, [(0, 0), (1, -2)]),    # helpers return controls; later ones win
                 milo.carry(ball),
                 face=("calm", "scared", kit.smooth(t - 3)), blink=people.blinks(t), look_at=(0, -5, 1))

A person at turn=0 looks towards -y (at the camera). Left and right are the person's OWN. Angles are degrees, lengths metres.

CONTROLS for set()
  pos (x,y,z)  turn             where the person stands (z = height of the ground there) and which way
  hip (x,y,z)                   moves the hips, the feet stay where they are: (0,0,-.1) is a crouch
  lean side twist breath        upper body forward / to the left / turned; breath 0..1
  head_turn head_nod head_tilt  + is to the left / down / towards the left shoulder
  arm_l arm_r                   dict(swing= forward, out= sideways, elbow=, twist=)
  hand_l hand_r                 or a target for the hand: dict(at=(x,y,z), space="world"|"body"|"chest"|"head", f=finger direction, p=palm direction, pole=where the elbow goes, point="palm"|"tip")
  fingers_l fingers_r           relax open fist point grip, or (index, others, thumb) 0..1
  foot_l foot_r                 dict(at=(x,y,z) on the ground in world space, yaw, lift, pitch= heel up, load 0..1 = how squashed the pillow is)
  leg_l leg_r                   or angles: dict(swing, out, knee) for sitting and jumping
  face                          a name from MOODS or MOUTHS, a dict of FACE values, or (a, b, 0..1) for a mix
  mouth                         the same, but only the mouth changes
  blink blink_l blink_r         0 open .. 1 closed
  look (x,y) | look_at (x,y,z)  eyes: -1..1 to the person's left / up, or a point in the world
  brow brow_angle               added to the mood: -1..1
  pillow_l pillow_r             True / False
HELPERS  walk tiptoe run push carry wave shh idle speak   (methods)    blinks  Faces  (functions)"""
import bpy, math, numpy as np
from mathutils import Matrix
from kit import N, mat, plain, link, smooth

# ============================================================ maths
def C(h): return tuple(((int(h[i:i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4 if int(h[i:i + 2], 16) > 10 else int(h[i:i + 2], 16) / 3294 for i in (1, 3, 5))
def V(*a): return np.array(a, float)
def nrm(v): v = np.asarray(v, float); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def bell(x, s): return np.exp(-(np.asarray(x, float) / s) ** 2)
def lerp(a, b, t): return a + (b - a) * t
def _rot(i, d):
    a = math.radians(d); c, s = math.cos(a), math.sin(a); m = np.eye(4); j, k = [(1, 2), (2, 0), (0, 1)][i]; m[j, j] = m[k, k] = c; m[j, k] = -s; m[k, j] = s; return m
def RX(d): return _rot(0, d)
def RY(d): return _rot(1, d)
def RZ(d): return _rot(2, d)
def TR(x, y=None, z=None): m = np.eye(4); m[:3, 3] = x if y is None else (x, y, z); return m
def ap(m, p): return np.asarray(p, float) @ m[:3, :3].T + m[:3, 3]
def dr(m, d): return np.asarray(d, float) @ m[:3, :3].T
def direction(al, ph):
    """al degrees down from the top of the head, ph degrees around it (0 = front, 90 = the person's left, 180 = back)"""
    al, ph = np.radians(al), np.radians(ph); return np.stack([np.sin(al) * np.sin(ph), -np.sin(al) * np.cos(ph), np.cos(al) * np.ones_like(ph)], -1)
def slerp(a, b, t):
    w = math.acos(max(-1, min(1, float(a @ b)))) or 1e-6; t = np.asarray(t)[:, None]; return (np.sin((1 - t) * w) * a + np.sin(t * w) * b) / math.sin(w)

_sec = {}
def section(n, asp, M):
    """M evenly spaced points on a rounded rectangle (superellipse) 1 wide and asp deep, starting at the back; and its circumference"""
    key = (round(n, 2), round(asp, 2), M)
    if key not in _sec:
        a = np.linspace(0, 2 * np.pi, 4001) + np.pi / 2; c, s = np.cos(a), np.sin(a); x = np.sign(c) * abs(c) ** (2 / n); y = np.sign(s) * abs(s) ** (2 / n)
        d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), asp * np.diff(y)))]); q = np.linspace(0, d[-1], M + 1)[:-1]; _sec[key] = np.interp(q, d, x), np.interp(q, d, y), d[-1]
    return _sec[key]

def folds(P, seed, amt=(1, 1, 1), n=5):
    """cloth folds as a field in space: soft hills with narrow valleys, about -1..1"""
    r = np.random.RandomState(seed); P = np.asarray(P, float); w = P + 0.012 * np.sin(P[..., [1, 2, 0]] * 31 + seed); f = 0
    for i in range(n):
        k = r.normal(size=3) * V(*amt); k = k / np.linalg.norm(k) * r.uniform(28, 62) * (1 + 0.35 * i); f = f + (1 - 2 * np.abs(np.sin(w @ k + r.uniform(0, 6)))) / (1 + 0.45 * i)
    return f / n * 1.6

# ============================================================ meshes
class Geo:
    """collects grids of points and turns them into one mesh"""
    def __init__(s): s.v, s.f, s.uv, s.m, s.c, s.n = [], [], [], [], [], 0
    def grid(s, P, m=0, closed=False, uv=None, c=0.0, out=None):
        P = np.asarray(P, float); K, M = P.shape[:2]; i, j = np.meshgrid(np.arange(K - 1), np.arange(M if closed else M - 1), indexing="ij"); j2 = (j + 1) % M
        q = np.stack([i * M + j, i * M + j2, (i + 1) * M + j2, (i + 1) * M + j], -1).reshape(-1, 4)
        if uv is None: uv = np.stack(np.meshgrid(np.linspace(0, 1, K), np.linspace(0, 1, M + closed), indexing="ij")[::-1], -1)
        l = np.stack([uv[i, j], uv[i, j + 1], uv[i + 1, j + 1], uv[i + 1, j]], -2).reshape(-1, 4, 2); p = P.reshape(-1, 3); a, b, d = p[q[:, 0]], p[q[:, 1]], p[q[:, 2]]; e = p[q[:, 3]]; nn = np.cross(d - a, e - b)
        side = np.sum((a - p.mean(0)) * nn) if out is None else np.sum(nn @ np.asarray(out, float))
        if side < 0: q, l = q[:, ::-1], l[:, ::-1]
        s.f.append(q + s.n); s.v.append(p); s.uv.append(l); s.m.append(np.full(len(q), m, "i4")); s.c.append(np.broadcast_to(np.asarray(c, float), (K, M)).reshape(-1)); s.n += len(p); return s
    def make(s, name, mats, parent=None):
        v, f, uv = np.concatenate(s.v), np.concatenate(s.f).astype("i4"), np.concatenate(s.uv); me = bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set("co", v.astype("f4").ravel())
        me.loops.add(f.size); me.loops.foreach_set("vertex_index", f.ravel()); me.polygons.add(len(f)); me.polygons.foreach_set("loop_start", np.arange(0, f.size, 4, dtype="i4")); me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
        for x in mats: me.materials.append(x)
        me.polygons.foreach_set("material_index", np.concatenate(s.m)); me.update(calc_edges=True)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype("f4").ravel()); me.attributes.new("tint", "FLOAT", "POINT").data.foreach_set("value", np.concatenate(s.c).astype("f4"))
        o = link(bpy.data.objects.new(name, me), parent); return o

def move(o, *parts):
    """give a mesh new point positions"""
    o.data.vertices.foreach_set("co", np.concatenate([np.asarray(p).reshape(-1, 3) for p in parts]).astype("f4").ravel()); o.data.update()

def cube_sphere(n):
    t = np.tan(np.linspace(-1, 1, n) * np.pi / 4); a, b = np.meshgrid(t, t, indexing="ij"); o = np.ones_like(a); return [nrm(np.stack(x, -1)) for x in ((a, b, o), (a, b, -o), (a, o, b), (a, -o, b), (o, a, b), (-o, a, b))]
def ball_grid(c, r, K=9, M=12, turn=None):
    al = np.linspace(0.5, 179.5, K)[:, None]; P = direction(al, np.linspace(0, 360, M + 1)[None, :-1] * np.ones_like(al)) * r; return (P if turn is None else P @ turn[:3, :3].T) + c
def rbox(h, r, n=9):
    h = V(*h); out = []
    for d in cube_sphere(n): p = d / np.abs(d).max(-1, keepdims=True) * h; q = np.clip(p, -(h - r), h - r); out.append(q + r * nrm(p - q + 1e-9 * d))
    return out
def ribbon(P, U, w, h=None, M=8, ends=True):
    """a soft strip along the points P lying on a surface with normals U; w, h = half width and half height"""
    P, U = np.asarray(P, float), nrm(U); K = len(P); T = nrm(np.gradient(P, axis=0)); B = nrm(np.cross(T, U)); w = np.broadcast_to(np.asarray(w, float), (K,)).copy(); h = w.copy() if h is None else np.broadcast_to(np.asarray(h, float), (K,)).copy()
    if ends: w[[0, -1]] *= 0.05; h[[0, -1]] *= 0.05
    a = np.linspace(0, 2 * np.pi, M + 1)[:-1]; return P[:, None] + (w[:, None] * np.cos(a))[..., None] * B[:, None] + (h[:, None] * np.sin(a))[..., None] * U[:, None]
def resample(p, n):
    p = np.asarray(p, float); d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); q = np.linspace(0, d[-1], n); return np.stack([np.interp(q, d, p[:, i]) for i in range(p.shape[1])], 1)
def rounded(p, n=48, it=3, closed=True):
    """cuts the corners of a polygon until it is soft"""
    p = np.asarray(p, float)
    for _ in range(it):
        q = np.roll(p, -1, 0) if closed else p[1:]; a = p if closed else p[:-1]; m = np.stack([a * 0.78 + q * 0.22, a * 0.22 + q * 0.78], 1).reshape(-1, p.shape[1]); p = m if closed else np.concatenate([p[:1], m, p[-1:]])
    return resample(np.concatenate([p, p[:1]]), n + 1)[:-1] if closed else resample(p, n)
def disc(x, z, rx, rz=None, n=20): a = np.linspace(0, 2 * np.pi, n + 1)[:-1]; return np.stack([x + rx * np.cos(a), z + (rz or rx) * np.sin(a)], 1)

class Surf:
    """a front that things can be laid on: y as a function of x and z"""
    def __init__(s, f): s.f = f
    def __call__(s, x, z, off=0.0, normal=False):
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float)); e = 1.5e-3; y = s.f(x, z); U = nrm(np.stack([(s.f(x + e, z) - s.f(x - e, z)) / (2 * e), -np.ones_like(x), (s.f(x, z + e) - s.f(x, z - e)) / (2 * e)], -1))
        P = np.stack([x, y, z], -1) + U * np.asarray(off, float)[..., None]; return (P, U) if normal else P
    def patch(s, g, outline, thick, m, c=0.0, rings=(0.02, 0.35, 0.65, 0.85, 0.95, 1, 1.012), prof=(1, 1, 1, 0.97, 0.8, 0.4, -0.6), base=0.0):
        o = np.asarray(outline, float); k = o.mean(0); r = np.array(rings)[:, None, None]; q = k + (o - k)[None] * r; uv = np.concatenate([q, q[:, :1]], 1)
        g.grid(s(q[..., 0], q[..., 1], base + thick * np.array(prof)[:, None] * np.ones(len(o))), m, True, uv, c, out=(0, -1, 0))
    def line(s, g, pts, r, m, off=None, closed=False, h=None, c=0.0):
        p = np.asarray(pts, float); p = np.concatenate([p, p[:1]]) if closed else p; P, U = s(p[:, 0], p[:, 1], r * 0.5 if off is None else off, True); g.grid(ribbon(P, U, r, h, 6, not closed), m, True, c=c)
    def stitches(s, g, pts, m, off, closed=False, gap=0.0085):
        p = np.asarray(pts, float); p = np.concatenate([p, p[:1]]) if closed else p; L = np.linalg.norm(np.diff(p, axis=0), axis=1).sum(); n = max(2, int(L / gap)); q = resample(p, n * 4 + 1)
        for i in range(n): s.line(g, q[i * 4:i * 4 + 4], 0.0009, m, off)

# ============================================================ materials
def attr(n, name="tint"): return n("Attribute", attribute_name=name).outputs["Fac"]
def finish(n, b, bump=None, dist=0.001, strength=0.5):
    if bump is not None: n.link(n("Bump", Strength=strength, Distance=dist, Height=bump).outputs[0], b.inputs["Normal"])
    n.link(b.outputs[0], n("OutputMaterial").inputs[0])

def m_skin(c, blush):
    m, n = mat("skin"); o = n("TexCoord").outputs["Object"]
    big = n("TexNoise", Scale=8.0, Detail=3.0, Vector=o).outputs[0]; pores = n("TexNoise", Scale=420.0, Detail=1.0, Vector=o).outputs[0]
    col = n.mix(n.ramp(big, [(0.3, 0.0), (0.75, 0.22)]), c, tuple(x * 0.78 for x in c)); col = n.mix(attr(n), col, blush)
    b = n("BsdfPrincipled", Base_Color=col, Roughness=0.47, Subsurface_Weight=0.14, Subsurface_Radius=(1.0, 0.35, 0.2), Subsurface_Scale=0.02, Coat_Weight=0.12, Coat_Roughness=0.35); b.inputs["Specular IOR Level"].default_value = 0.42
    finish(n, b, pores, 0.0004, 0.35); return m

def m_cloth(kind, c1, c2=(1, 1, 1), c3=None, period=0.036, hem=0.017, weave=1.0):
    """uv = metres around / metres up from the hem. plain stripes check dots flowers knit"""
    m, n = mat("cloth_" + kind); uv = n("UVMap", uv_map="UVMap").outputs[0]; s = n("SeparateXYZ", Vector=uv).outputs; u, v = s[0], s[1]; M = n.math
    wob = M("MULTIPLY", M("SUBTRACT", n("TexNoise", Scale=22.0, Detail=1.0, Vector=uv).outputs[0], 0.5), 0.004)
    def tri(x, p): return M("MULTIPLY", M("PINGPONG", M("DIVIDE", M("ADD", x, wob), p), 0.5), 2.0)
    def edge(x, a, w=0.05): return n.ramp(x, [(max(0, a - w), 0.0), (min(1, a + w), 1.0)])
    if kind == "stripes":
        t = tri(u, period); col = n.mix(edge(t, 0.52), c1, c2); thin = M("MULTIPLY", edge(t, 0.68, 0.03), M("SUBTRACT", 1.0, edge(t, 0.78, 0.03))); col = n.mix(M("MULTIPLY", thin, 0.65), col, c3 or c1)
    elif kind == "check":
        a, b_ = edge(tri(u, period), 0.55, 0.04), edge(tri(v, period), 0.55, 0.04); col = n.mix(M("MULTIPLY", M("ADD", a, b_), 0.5), c1, c2); l = M("MAXIMUM", edge(tri(u, period * 2), 0.94, 0.03), edge(tri(v, period * 2), 0.94, 0.03)); col = n.mix(l, col, c3 or c2)
    elif kind in ("dots", "flowers"):
        vo = n("TexVoronoi", Scale=1 / period, Randomness=0.35 if kind == "dots" else 0.8, Vector=uv); d = vo.outputs["Distance"]
        if kind == "flowers":
            pet = n("TexNoise", Scale=5.0 / period, Detail=0.0, Vector=uv).outputs[0]; d2 = M("ADD", d, M("MULTIPLY", M("SUBTRACT", pet, 0.5), 0.55)); col = n.mix(edge(d2, 0.27, 0.03), c2, c1); col = n.mix(edge(d, 0.10, 0.02), c3 or c1, col)
        else: col = n.mix(edge(d, 0.27, 0.02), c2, c1)
    else: col = n.mix(0.0, c1, c1)
    dirt = n("TexNoise", Scale=6.0, Detail=4.0, Vector=uv).outputs[0]; col = n.mix(n.ramp(dirt, [(0.35, 0.0), (0.8, 0.3)]), col, tuple(x * 0.6 for x in c1))
    st = M("MULTIPLY", M("LESS_THAN", M("ABSOLUTE", M("SUBTRACT", v, hem)), 0.0011), M("LESS_THAN", M("FRACT", M("DIVIDE", u, 0.0085)), 0.58)); col = n.mix(M("MULTIPLY", st, 0.75), col, tuple(min(1, 0.55 + x * 0.5) for x in c2))
    if kind == "knit": wv = M("MULTIPLY", tri(M("ADD", u, M("MULTIPLY", tri(v, 0.008), 0.0022)), 0.007), 1.0); dist, stg = 0.0022, 0.8; col = n.mix(M("MULTIPLY", M("SUBTRACT", 1.0, wv), 0.45), col, tuple(x * 0.35 for x in c1))
    else: wv = M("MULTIPLY", M("ADD", M("SINE", M("MULTIPLY", u, 2900.0)), M("SINE", M("MULTIPLY", v, 2900.0))), 0.25); dist, stg = 0.0005, 0.4 * weave
    h = M("ADD", wv, M("MULTIPLY", st, 3.0)); b = n("BsdfPrincipled", Base_Color=col, Roughness=0.78, Sheen_Weight=0.35, Sheen_Roughness=0.4); b.inputs["Specular IOR Level"].default_value = 0.3; b.inputs["Sheen Tint"].default_value = (*[0.5 + 0.5 * x for x in c1], 1)
    finish(n, b, h, dist, stg); return m

def m_hair(c, shine=0.36, grey=0.0):
    """strands run along v; every lock has its own shade"""
    m, n = mat("hair"); uv = n("UVMap", uv_map="UVMap").outputs[0]; t = attr(n); mp = n("Mapping", Vector=uv, Scale=(1.0, 3.0, 1.0)).outputs[0]
    fine = n("TexNoise", Scale=1.0, Detail=3.0, Roughness=0.65, Vector=n("Mapping", Vector=uv, Scale=(34.0, 2.2, 1.0)).outputs[0]).outputs[0]; wide = n("TexNoise", Scale=1.0, Detail=1.0, Vector=n("Mapping", Vector=uv, Scale=(9.0, 1.1, 1.0)).outputs[0]).outputs[0]
    hi = tuple(min(1, x * 2.3 + 0.012) for x in c); lo = tuple(x * 0.34 for x in c); k = n.math("ADD", n.math("MULTIPLY", fine, 0.75), n.math("MULTIPLY", t, 0.42)); col = n.mix(n.ramp(k, [(0.30, 0.0), (0.82, 1.0)]), lo, hi)
    if grey: col = n.mix(n.ramp(fine, [(0.5, 0.0), (0.62, grey)]), col, (0.75, 0.74, 0.72))
    b = n("BsdfPrincipled", Base_Color=col, Roughness=shine + .06, Anisotropic=0.5); b.inputs["Specular IOR Level"].default_value = 0.36; b.inputs["Specular Tint"].default_value = (*[.55 + .45 * min(1, x * 2.5) for x in c], 1)
    finish(n, b, n.math("ADD", fine, n.math("MULTIPLY", wide, 0.8)), 0.0022, 0.75); return m

def m_eye(iris):
    """UVMap = place on the eye with the iris as the unit circle, loc = place on the eyeball, aux = (pupil size, 0 lower lid .. 1 upper lid)"""
    m, n = mat("eye"); M = n.math; g = n("SeparateXYZ", Vector=n("UVMap", uv_map="UVMap").outputs[0]).outputs; l = n("SeparateXYZ", Vector=n("UVMap", uv_map="loc").outputs[0]).outputs; a = n("SeparateXYZ", Vector=n("UVMap", uv_map="aux").outputs[0]).outputs
    def dist(o, x, y, sx=1.0, sy=1.0): return M("SQRT", M("ADD", M("POWER", M("DIVIDE", M("SUBTRACT", o[0], x), sx), 2.0), M("POWER", M("DIVIDE", M("SUBTRACT", o[1], y), sy), 2.0)))
    def inside(d, r, w): return M("DIVIDE", M("SUBTRACT", M("ADD", r, w), d) if not isinstance(r, float) else M("SUBTRACT", r + w, d), 2 * w, clamp=True)
    r = dist(g, 0.0, 0.0); ang = M("ARCTAN2", g[1], g[0]); fib = n("TexNoise", Scale=1.0, Detail=2.0, Vector=n("CombineXYZ", X=M("MULTIPLY", ang, 7.0), Y=M("MULTIPLY", r, 1.6)).outputs[0]).outputs[0]
    lo, hi = tuple(x * 0.22 for x in iris), tuple(min(1, x * 1.9 + 0.03) for x in iris)
    below = M("MULTIPLY_ADD", g[1], -0.55, 0.42, clamp=True); col = n.mix(M("ADD", M("MULTIPLY", below, 0.8), M("MULTIPLY", M("SUBTRACT", fib, 0.45), 1.5), clamp=True), tuple(x * 0.6 for x in iris), hi)
    col = n.mix(n.ramp(r, [(0.74, 0.0), (0.98, 1.0)]), col, lo); col = n.mix(inside(r, a[0], 0.035), col, (0.004, 0.003, 0.005))
    veins = n("TexNoise", Scale=2.2, Detail=2.0, Vector=n("UVMap", uv_map="loc").outputs[0]).outputs[0]; edge = n.ramp(dist(l, 0.0, 0.0), [(0.6, 0.0), (1.0, 0.55)]); white = n.mix(edge, (0.86, 0.85, 0.82), (0.62, 0.50, 0.47)); col = n.mix(inside(r, 1.0, 0.035), white, col)
    col = n.mix(n.ramp(a[1], [(0.62, 0.0), (1.0, 0.62)]), col, (0.05, 0.035, 0.05), "MIX")
    s1 = inside(dist(l, -0.27, 0.36, 1.0, 1.15), 0.185, 0.03); s2 = inside(dist(l, 0.30, -0.36), 0.085, 0.03); glow = M("MULTIPLY", inside(dist(g, 0.05, -0.5, 1.5, 0.9), 0.32, 0.30), inside(r, 0.92, 0.06))
    sh = M("ADD", s1, M("MULTIPLY", s2, 0.75), clamp=True); col = n.mix(sh, col, (1, 1, 1))
    b = n("BsdfPrincipled", Base_Color=col, Roughness=0.6, Coat_Weight=1.0, Coat_Roughness=0.02, Emission_Color=n.mix(sh, hi, (0.95, 0.97, 1.0)), Emission_Strength=M("ADD", M("MULTIPLY", sh, 0.75), M("MULTIPLY", glow, 0.045))); n.link(b.outputs[0], n("OutputMaterial").inputs[0]); return m

def m_glass():
    m, n = mat("glasses"); f = n("LayerWeight", Blend=0.25).outputs[0]; s = n("MixShader", i0=n.math("MULTIPLY_ADD", f, 0.5, 0.03)); n.link(n("BsdfTransparent").outputs[0], s.inputs[1]); n.link(n("BsdfGlossy", Roughness=0.03).outputs[0], s.inputs[2]); n.link(s.outputs[0], n("OutputMaterial").inputs[0]); return m

def m_ball():
    m, n = mat("bowling_ball"); M = n.math; o = n("TexCoord").outputs["Object"]; w = n("TexNoise", Scale=8.0, Detail=1.0, Vector=o); p = n("VectorMath", operation="ADD", i0=o, i1=n("VectorMath", operation="SCALE", i0=w.outputs[1], Scale=0.05).outputs[0]).outputs[0]
    q = n("SeparateXYZ", Vector=n("Mapping", Vector=p, Rotation=(0.9, 0.35, 0.0)).outputs[0]).outputs; tw = M("ADD", M("ARCTAN2", q[1], q[0]), M("ADD", M("MULTIPLY", q[2], 52.0), M("MULTIPLY", w.outputs[0], 5.5))); wave = M("MULTIPLY_ADD", M("SINE", tw), 0.5, 0.5); thin = M("MULTIPLY_ADD", M("SINE", M("MULTIPLY_ADD", tw, 3.0, 0.8)), 0.5, 0.5)  # one ribbon that winds around the ball like cream in coffee
    fog = n("TexNoise", Scale=16.0, Detail=5.0, Vector=p).outputs[0]; col = n.mix(n.ramp(wave, [(0.45, 0.0), (0.95, 1.0)]), C("#0a1a55"), C("#1c50b8")); col = n.mix(M("MULTIPLY", n.ramp(wave, [(0.80, 0.0), (0.99, 0.9)]), n.ramp(thin, [(0.25, 0.15), (0.8, 1.0)])), col, C("#8cc4f0")); col = n.mix(n.ramp(fog, [(0.54, 0.0), (0.75, 0.45)]), col, C("#43207e")); col = n.mix(attr(n), col, (0.002, 0.002, 0.004))
    scr = n("TexNoise", Scale=1.0, Detail=2.0, Vector=n("Mapping", Vector=o, Scale=(260.0, 14.0, 60.0), Rotation=(0.4, 0.9, 0.2)).outputs[0]).outputs[0]; ro = n.math("ADD", n.ramp(scr, [(0.60, 0.06), (0.75, 0.24)]), M("MULTIPLY", attr(n), 0.5))
    b = n("BsdfPrincipled", Base_Color=col, Roughness=ro, Coat_Weight=1.0, Coat_Roughness=0.035); n.link(b.outputs[0], n("OutputMaterial").inputs[0]); return m

# ============================================================ faces
#  mouth: mw half width, mu / md opening up / down, ms smile, mq squareness, mt teeth, ml lower teeth, mg tongue, mx mz place, wob trembling, skew
#  eyes:  o open, la outer corner hangs, lo lower lid, arc closed line (-1 sleeping, 1 laughing), tight, es size, pu pupil, ir iris
#  brows: bh height, ba inner end up, bc bow, bs one higher than the other
FACE = dict(mw=.030, mu=0., md=0., ms=.35, mq=0., mt=0., ml=0., mg=0., mx=0., mz=0., wob=0., skew=0., o=.92, la=0., lo=.07, arc=-1., tight=0., es=1., pu=.50, ir=1., bh=0., ba=.05, bc=.35, bs=0.)
MOODS = {
    "calm": {},
    "scared": dict(mw=.027, mu=.003, md=.005, ms=-.55, wob=.6, mt=.4, o=1, es=1.07, pu=.40, ir=.93, bh=.45, ba=.75, bc=.15),
    "terrified": dict(mw=.043, mu=.010, md=.021, ms=-.50, mq=.8, wob=.55, mt=1, ml=.8, o=1, es=1.18, pu=.24, ir=.76, bh=.95, ba=.95, bc=.1),
    "sleepy": dict(mw=.020, ms=.05, mu=.002, md=.004, o=.40, la=.16, lo=.10, pu=.56, bh=.25, ba=.25, bc=.5),
    "whisper": dict(mw=.0135, mu=.006, md=.007, ms=0, mg=.0, o=.80, lo=.08, pu=.55, bh=.45, ba=.35, bc=.45),
    "smile": dict(mw=.040, ms=.95, o=.95, lo=.16, pu=.58, bh=.22, ba=.12, bc=.5),
    "laugh": dict(mw=.056, mu=.006, md=.052, ms=.62, mt=1, mg=1, o=0, arc=1, bh=.55, ba=.15, bc=.75),
    "shout": dict(mw=.046, mu=.020, md=.050, ms=.12, mq=.5, mt=1, ml=.6, mg=.9, o=.86, lo=.2, pu=.44, bh=.35, ba=-.35, bc=.45),
    "shut_tight": dict(mw=.034, mu=.0, md=.0, ms=-.38, wob=1.0, o=0, tight=1, arc=-.2, bh=-.62, ba=.35, bc=.0),
    "surprised": dict(mw=.0175, mu=.017, md=.021, ms=0, o=1, es=1.13, pu=.42, ir=.92, bh=1.0, ba=.15, bc=.8),
    "awe": dict(mw=.021, mu=.007, md=.012, ms=.35, mt=.6, o=1, es=1.10, pu=.68, ir=1.06, bh=.65, ba=.40, bc=.6),
    "grin": dict(mw=.050, mu=.006, md=.020, ms=.80, mt=1, o=.90, lo=.26, pu=.56, bh=.35, ba=.05, bc=.6),
    "sad": dict(mw=.028, ms=-.75, o=.84, la=.16, pu=.58, bh=.25, ba=.95, bc=.05),
    "puzzled": dict(mw=.024, ms=-.15, skew=.22, mx=.006, o=.90, pu=.48, bh=.20, bs=.6, ba=.1, bc=.4),
    "guilty": dict(mw=.036, ms=-.30, mu=.004, md=.006, mq=1, mt=1, ml=1, o=.95, pu=.42, bh=.5, ba=.7, bc=.2),
    "careful": dict(mw=.020, ms=.1, skew=.12, mu=.001, md=.004, mg=1.6, o=.72, lo=.22, pu=.5, bh=-.25, ba=-.15, bc=.25),
    "kind": dict(mw=.040, ms=.85, o=.74, lo=.30, la=.06, pu=.60, bh=.35, ba=.35, bc=.65),
    "cross": dict(mw=.026, ms=-.55, o=.74, lo=.12, pu=.44, bh=-.55, ba=-.85, bc=.1),
    "sleeping": dict(mw=.018, ms=.35, o=0, arc=-1, bh=.10, ba=.25, bc=.5)}
MOUTHS = {  # the letters in timing.json
    "X": dict(mw=.030, mu=0, md=0, ms=.35), "A": dict(mw=.027, mu=0, md=0, ms=.12), "B": dict(mw=.033, mu=.004, md=.006, ms=.2, mt=1, ml=1, mq=.7), "C": dict(mw=.031, mu=.007, md=.016, ms=.2, mt=.9, mg=.7), "D": dict(mw=.036, mu=.010, md=.034, ms=.2, mt=1, mg=1),
    "E": dict(mw=.022, mu=.009, md=.016, ms=0, mt=.4, mg=.6), "F": dict(mw=.0125, mu=.007, md=.009, ms=0), "G": dict(mw=.028, mu=.004, md=.003, ms=.1, mt=1.4), "H": dict(mw=.030, mu=.008, md=.018, ms=.15, mt=.8, mg=1.5)}
_MK = ("mw", "mu", "md", "ms", "mq", "mt", "ml", "mg", "mx", "mz", "wob", "skew")
def face(x):
    """name, dict or (a, b, 0..1) -> all face values"""
    if isinstance(x, tuple): a, b = face(x[0]), face(x[1]); return {k: lerp(a[k], b[k], x[2]) for k in FACE}
    if isinstance(x, str): x = MOODS[x] if x in MOODS else {**{k: FACE[k] for k in _MK}, **MOUTHS[x]}
    return {**FACE, **x}
class Faces:
    """Faces([(0, "calm"), (3.2, "surprised", 0), (5, "smile", .4)])(t): at 3.2 s it snaps, from 5 s it takes 0.4 s"""
    def __init__(s, keys): s.k = [(k[0], k[1], k[2] if len(k) > 2 else 0.25) for k in keys]
    def __call__(s, t):
        f = face(s.k[0][1])
        for t0, x, d in s.k[1:]:
            if t >= t0: f = face((f, x, 1.0 if d <= 0 else smooth((t - t0) / d)))
        return f
def blinks(t, seed=0, every=3.1):
    """a quiet, irregular blink, now and then a double one"""
    b = 0.0; i = int(t // every)
    for j in (i - 1, i, i + 1):
        r = np.random.RandomState((j * 7919 + seed * 104729) & 0x7fffffff); t0 = (j + r.uniform(0.15, 0.85)) * every
        for q in ([t0, t0 + 0.32] if r.rand() < 0.22 else [t0]): x = t - q; b = max(b, smooth(x / 0.07) if x < 0.09 else 1 - smooth((x - 0.09) / 0.15) if x > 0 else 0)
    return b

# ============================================================ a person
SIZES = {
    "child": dict(leg=(.165, .165), hipw=.066, legr=(.066, .061), th=.315, a=(.150, .138, .128), b=(.098, .092, .082), belly=.010, arm=(.150, .135), armr=(.050, .046), hand=1.0, foot=1.0, head=(.205, .178, .188), hn=2.9, neck=.047, face=1.0),
    "small": dict(leg=(.115, .115), hipw=.056, legr=(.056, .054), th=.245, a=(.130, .118, .106), b=(.088, .082, .070), belly=.010, arm=(.115, .105), armr=(.043, .040), hand=.86, foot=.86, head=(.192, .170, .178), hn=2.7, neck=.040, face=.95),
    "slim": dict(leg=(.300, .300), hipw=.074, legr=(.070, .060), th=.44, a=(.146, .138, .158), b=(.092, .086, .088), belly=.0, arm=(.215, .205), armr=(.050, .044), hand=1.18, foot=1.25, head=(.190, .175, .205), hn=2.8, neck=.050, face=.98),
    "adult": dict(leg=(.265, .265), hipw=.086, legr=(.080, .070), th=.46, a=(.178, .172, .180), b=(.122, .118, .110), belly=.030, arm=(.205, .190), armr=(.058, .051), hand=1.25, foot=1.3, head=(.205, .185, .200), hn=3.0, neck=.056, face=1.0),
    "big": dict(leg=(.255, .255), hipw=.108, legr=(.098, .086), th=.52, a=(.232, .240, .222), b=(.168, .170, .138), belly=.055, arm=(.225, .205), armr=(.074, .064), hand=1.5, foot=1.5, head=(.215, .195, .200), hn=3.4, neck=.075, face=1.02),
    "old": dict(leg=(.215, .215), hipw=.078, legr=(.074, .064), th=.40, a=(.170, .158, .146), b=(.118, .110, .096), belly=.018, arm=(.175, .165), armr=(.054, .048), hand=1.1, foot=1.2, head=(.198, .180, .186), hn=2.7, neck=.046, face=.98)}
FINGERS = dict(relax=(.30, .42, .3), open=(.02, .04, .0), fist=(1, 1, .9), point=(.0, 1, .9), grip=(.55, .55, .35), droop=(.42, .55, .2))

class Person:
    def __init__(s, name, size="child", skin="#e8b08c", blush=None, lips="#7d3a33", iris="#7a4a1e", hair=("messy", "#2a1a12"), top=None, trousers=None, pillow="#f3efe6", socks="#e0a63a", sock2="#f2e6cf", shoes=None, extras=(), eyes={}, brows={}, nose=1.0, ears=1.0, seed=1, face="calm", freckles=False, dims={}):
        s.name, s.d, s.seed, s.home, s.extras = name, {**SIZES[size], **dims}, seed, face, dict(extras); d = s.d; s.rng = np.random.RandomState(seed); s.fold = {}
        s.root = link(bpy.data.objects.new(name, None)); s.root.empty_display_size = 0.2; s.k = d["face"]
        s.eye = {**dict(x=.079, z=-.014, w=.049, h=.060, dome=.010, lash=1.0), **eyes}; s.bro = {**dict(x=.080, z=.074, w=.036, r=.0075), **brows}
        sk = C(skin); s.m = dict(skin=m_skin(sk, C(blush) if blush else (min(1, sk[0] * 1.02), sk[1] * 0.50, sk[2] * 0.46)), hair=m_hair(C(hair[1]), grey=hair[2] if len(hair) > 2 else 0.0), eye=m_eye(C(iris)), line=plain(name + "_line", tuple(x * 0.30 for x in C(lips)), 0.45), mouth=plain("mouth", (0.075, 0.010, 0.013), 0.35), teeth=plain("teeth", (0.83, 0.79, 0.70), 0.2), tongue=plain("tongue", C("#d8606a"), 0.28), crease=plain("crease", tuple(a * b for a, b in zip(sk, (.62, .42, .38))), 0.6), string=plain("string", C("#c79a5b"), 0.8))
        s.nose, s.ears = nose, ears; s.leg = sum(d["leg"]); s.ank = 0.068 * d["foot"]
        top = {**dict(kind="pyjama", cloth=("stripes", "#1c8a88", "#d9ece0", "#0d5a62"), trim="#f4ecd8", buttons="#f3e6c4", **({} if top else dict(collar="#0f6a70"))), **(top or {})}; s.top = top
        def cl(x, **k): return m_cloth(x[0], *[C(q) for q in x[1:] if isinstance(q, str)], **{**k, **next((q for q in x if isinstance(q, dict)), {})})
        s.m.update(top=cl(top["cloth"]), leg=cl(trousers or top["cloth"]), trim=m_cloth("plain", C(top["trim"]), C(top["trim"])), button=plain("button", C(top["buttons"]), 0.25), thread=plain("thread", tuple(x * 0.8 for x in C(top["trim"])), 0.8), pillow=m_cloth("plain", C(pillow), C(pillow), hem=-1.0, weave=.7), sock=m_cloth("knit", C(socks), hem=-1.0), sock2=m_cloth("knit", C(sock2), hem=-1.0), shoe=plain("shoe", C(shoes or "#5a3a2a"), 0.38), sole=plain("sole", C("#d9cbb0"), 0.6))
        s.parts = []; s._head(freckles); s._hair(hair[0]); s._torso(); s._limbs(); s._feet(); s._skirts(); s._extras(); s.set()

    def add(s, o): s.parts.append(o); return o
    def show(s, on=True):
        for o in s.parts: o.hide_render = o.hide_viewport = not on
        s.visible = on

    # ---------------------------------------------------- head
    def _head(s, freckles):
        d = s.d; a, b, c = d["head"]; n = d["hn"]; k = s.k; e = s.eye; no = s.nose
        def tap(z): return 1 + 0.055 * np.sin(np.clip(-z / c, -1, 1) * 1.7)
        def bumps(x, z):
            y = 0.017 * no * bell(np.hypot(x / 1.12, z + .056 * k), .0165 * k * (0.8 + 0.2 * no)); y = y + .005 * (bell(np.hypot(x - .112 * k, z + .078 * k), .040) + bell(np.hypot(x + .112 * k, z + .078 * k), .040)) + .0035 * bell(z + .122 * k, .02) * bell(x, .05)
            return y - .0045 * (bell(np.hypot(x - e["x"] * k, z - e["z"] * k), .052) + bell(np.hypot(x + e["x"] * k, z - e["z"] * k), .052))
        def front(x, z): q = np.clip(1 - np.abs(x / (a * tap(z))) ** n - np.abs(z / c) ** n, 1e-4, 1); return -b * q ** (1 / n) - bumps(x, z)
        s.S = Surf(front)
        def surf(D): D = np.asarray(D, float); r = (np.abs(D[..., 0] / a) ** n + np.abs(D[..., 1] / b) ** n + np.abs(D[..., 2] / c) ** n) ** (-1 / n); P = D * r[..., None]; P[..., 0] *= tap(P[..., 2]); return P
        s.surf = surf; g = Geo()
        for D in cube_sphere(66):
            P = surf(D); w = ss(.25, .6, -D[..., 1]); P[..., 1] -= bumps(P[..., 0], P[..., 2]) * w; x, z = np.abs(P[..., 0]), P[..., 2]
            t = .62 * bell(np.hypot((x - .125 * k) / 1.25, z + .076 * k), .034) * w + .26 * bell(np.hypot(x, z + .056 * k), .020) * w; g.grid(P, 0, c=t)
        for sd in (-1, 1):  # ears, with a hollow
            D = direction(np.linspace(1, 179, 26)[:, None], np.linspace(0, 360, 33)[None, :-1]); r = V(.017, .030, .038) * s.ears; P = D * r; out = P[..., 0] * sd; q = np.hypot(P[..., 1] + .003, P[..., 2] - .003) / (.030 * s.ears); dent = .021 * s.ears * (1 - ss(.35, .85, q)) * (out > 0)
            P[..., 0] -= sd * dent; P = P @ RZ(sd * -22)[:3, :3].T @ RY(sd * 8)[:3, :3].T + V(sd * (a * 1.012), .012, -.022 * k); g.grid(P, 0, True, c=.55 * (dent > .008) + .16)
        z = np.linspace(-c * .75, -c - .075, 8)[:, None]; th = np.linspace(0, 2 * np.pi, 29)[None, :-1]; g.grid(np.stack([d["neck"] * np.cos(th) * np.ones_like(z), d["neck"] * .95 * np.sin(th) + .010 * np.ones_like(z), z * np.ones_like(th)], -1), 0, True, c=.10)
        s.head = s.add(g.make(s.name + "_head", [s.m["skin"]], s.root)); s.headz = c * .97 + .004
        if freckles:
            g = Geo(); r = np.random.RandomState(4)
            for sd in (-1, 1):
                for i in range(9): x = sd * k * (.042 + .0155 * (i // 2) + .008 * (i % 2) + .004 * r.uniform(-1, 1)); z = k * (-.083 - .017 * (i % 2) + .005 * r.uniform(-1, 1)); s.S.patch(g, disc(x, z, .0014 + .0011 * r.rand(), n=12), .0004, 0, rings=(.02, .6, 1), prof=(1, 1, .3))
            s.add(g.make(s.name + "_freckles", [plain("freckle", tuple(x * y for x, y in zip(C("#e8b08c"), (.55, .36, .28))), .6)], s.head))
        P, uv, loc, aux, G = s._facemesh(face("calm"), (0, 0), (0, 0)); g = Geo()
        for q, m, closed in G: g.grid(q, m, closed, out=(0, -1, 0) if not closed else None)
        s.fo = s.add(g.make(s.name + "_face", [s.m[x] for x in ("eye", "skin", "line", "mouth", "teeth", "tongue", "hair", "crease")], s.head)); me = s.fo.data; me.uv_layers.new(name="loc"); me.uv_layers.new(name="aux"); li = np.empty(len(me.loops), "i4"); me.loops.foreach_get("vertex_index", li); s.li = li

    def _facemesh(s, f, gaze, blink):
        """draws the whole face for these values on the head: same mesh every time, only the points move"""
        S, k, e, br = s.S, s.k, s.eye, s.bro; G, UV, LO, AU = [], [], [], []
        def put(P, m, closed=False, uv=None, lo=None, au=None):
            sh = P.shape[:2]; G.append((P, m, closed)); z = np.zeros((*sh, 2)); UV.append((np.stack(np.meshgrid(np.linspace(0, 3, sh[1]), np.linspace(0, .6, sh[0])), -1) if uv is None else uv).reshape(-1, 2)); LO.append((z if lo is None else lo).reshape(-1, 2)); AU.append((z if au is None else au).reshape(-1, 2))
        def strip(x, z, off, w, h, m, M=8): P, U = S(x, z, off, True); put(ribbon(P, U, w, h, M), m, True)
        sc = f["es"]; ew, eh = e["w"] * k * sc, e["h"] * k * sc; dome = e["dome"]
        xi = np.sin(np.linspace(-1, 1, 29) * np.pi / 2) * .9995; full = eh * (1 - np.abs(xi) ** 2.25) ** (1 / 2.25)
        for i, sd in enumerate((1, -1)):
            o = f["o"] * (1 - blink[i]); arc = f["arc"] if f["o"] < .5 else -1; bow = 1 - xi ** 2; yc = eh * (-.22 + arc * (.30 if arc < 0 else .46) * bow); cx, cz = e["x"] * k * sd, e["z"] * k
            up = lerp(yc, full, min(1, o)) - f["la"] * eh * (xi + .35) * min(1, o * 2); w = (1 - min(1, o)) ** 3; lowl = lerp(-full, yc, np.maximum(w, f["lo"] * (1 - .3 * bow))); up = np.minimum(up, full); lowl = np.minimum(lowl, up)
            def on(x, y, off): X = cx + sd * ew * x; D = dome * np.sqrt(np.clip(1 - x ** 2 - (y / eh) ** 2, 0, 1)); return S(X, cz + y, D + off)
            r = np.linspace(0, 1, 17)[:, None]; X = np.broadcast_to(xi, (17, 29)); Y = lowl + (up - lowl) * r; R = ew * .85 * f["ir"]; gx, gy = gaze[i] if isinstance(gaze[0], tuple) else gaze
            lx = sd * ew * X; put(on(X, Y, .0012), 0, uv=np.stack([(lx - gx * ew * .46) / R, (Y - gy * eh * .42 + eh * .03) / R], -1), lo=np.stack([lx / ew, Y / eh], -1), au=np.stack([np.full_like(Y, f["pu"]), np.broadcast_to(r, Y.shape)], -1))
            r = np.linspace(0, 1, 9)[:, None]; X = np.broadcast_to(xi, (9, 29)); lift = np.array([.0032, .0036, .0034, .003, .0026, .002, .0012, .0002, -.0015])[:, None]
            put(on(X, up + (full * 1.02 - up) * r, lift), 1); put(on(X, lowl + (-full * 1.02 - lowl) * r, lift * .8), 1)
            # the line of the lashes; it turns into > < when the eyes are squeezed
            q = np.linspace(-1.02, 1.07, 25); y = np.interp(q, xi, up) + np.where(q > .8, (q - .8) * eh * .30 * (1 if arc < 0 else -.6), 0); ch = np.stack([np.interp(np.abs(np.linspace(-1, 1, 25)), [0, 1], [-.72, .80]), np.linspace(.40, -.52, 25) * eh], 0); ti = f["tight"]; qx, qy = lerp(q, ch[0], ti), lerp(y, ch[1], ti)
            D = dome * np.sqrt(np.clip(1 - qx ** 2 - (qy / eh) ** 2, 0, 1)); wd = (.0036 + .0016 * ss(-1, 1, q) * (1 - ti)) * k * e["lash"] * np.interp(np.abs(q), [0, .82, 1.07], [1, .9, .35]); strip(cx + sd * ew * qx, cz + qy, D + .0030, wd, .0028, 2)
            q = np.linspace(-.72, .86, 15); y = np.interp(q, xi, full) * 1.0 + eh * (.15 - .10 * (1 - min(1, o))); strip(cx + sd * ew * q, cz + y, .0004, .0013 * k * np.sin(np.linspace(.15, 3.0, 15)), .0010, 7, 6)
            for j in range(3): a0 = (.28, .0, -.28)[j]; q = np.linspace(0, 1, 6); strip(cx + sd * ew * (1.06 + .26 * q), cz + eh * (a0 * (1 + .9 * q) - .05), .0006, .0016 * k * ti + 1e-5, .0012 * ti + 1e-5, 7, 6)
            # brow
            q = np.sin(np.linspace(-1, 1, 25) * np.pi / 2); z = (br["z"] + .024 * f["bh"] + .016 * f["bs"] * sd) * k + br["w"] * k * (-.34 * f["ba"] * q + .42 * f["bc"] * (1 - q ** 2) - .06); x = sd * k * (br["x"] + br["w"] * q - .006 * max(0, -f["bh"])); rr = br["r"] * k * (.95 - .55 * ss(-.1, 1, q)) * (1 - np.abs(q) ** 7) ** .5; P, U = S(x, z, .003, True); put(ribbon(P, U, rr, .0052, 10), 6, True)
        # mouth
        x = np.sin(np.linspace(-1, 1, 41) * np.pi / 2); p = 2 + 2.2 * f["mq"]; pr = (1 - np.abs(x) ** p) ** (1 / p); mw = f["mw"] * k; cz = (-.106 + f["mz"]) * k; y0 = f["ms"] * .52 * mw * (x ** 2 - .35) + f["wob"] * .0036 * k * np.sin(x * 9.4) * np.sqrt(pr) + f["skew"] * mw * x; up = y0 + f["mu"] * k * pr; low = y0 - f["md"] * k * pr; X = f["mx"] * k + mw * x; op = min(1, (f["mu"] + f["md"]) / .006)
        r = np.linspace(0, 1, 9)[:, None]; put(S(np.broadcast_to(X, (9, 41)), cz + low + (up - low) * r, .0008 * np.ones((9, 41))), 3)
        def teeth(top, h):
            edge = np.maximum(up - h, low) if top else np.minimum(low + h, up); r = np.linspace(0, 1, 5)[:, None]; b_ = up if top else low; put(S(np.broadcast_to(X, (5, 41)), cz + b_ + (edge - b_) * r, (np.array([.0014, .0022, .0026, .0022, .0009])[:, None] * op - .004 * (1 - op)) * np.ones(41)), 4)
        teeth(True, f["mt"] * .0125 * k * pr ** .5); teeth(False, f["ml"] * .0060 * k * pr ** .5)
        t = np.clip(1 - (x / .74) ** 2, 0, 1) ** .5; tg = np.minimum(low + f["mg"] * k * min(.018, .5 * (f["mu"] + f["md"]) + .002) * t, up); r = np.linspace(0, 1, 7)[:, None]; put(S(np.broadcast_to(X * .97, (7, 41)), cz + low + (tg - low) * r, (np.array([.0013, .0024, .0030, .0032, .003, .0022, .0009])[:, None] * op - .004 * (1 - op)) * np.ones(41)), 5)
        gap = s.extras.get("gap", 0) * min(1, f["mt"]) * op; q = np.linspace(0, 1, 5); zt = np.interp(.03, x, up); strip(f["mx"] * k + .0004 * q, cz + zt - q * min(.0120 * k, max(0., float(np.interp(0, x, up - low)))) * min(1, f["mt"]), .0026 * op, .0011 * gap + 1e-6, .0005 * gap + 1e-6, 3, 6)
        th = np.concatenate([np.stack([X, up], 1), np.stack([X, low], 1)[::-1][1:]]); wd = .0023 * k * np.concatenate([np.full(41, 1.12), np.full(40, .95)]); P, U = S(th[:, 0], cz + th[:, 1], .0014, True); put(ribbon(P, U, wd, .0019, 8, False), 2, True)
        for sd in (-1, 1): q = np.linspace(-1, 1, 9); a = max(0, f["ms"] - .5) * min(1, mw / .03 / k); yy = y0[-1 if sd > 0 else 0]; strip(X[-1 if sd > 0 else 0] + sd * (.003 + .003 * (1 - q ** 2)) * k, cz + yy + q * .0085 * k * min(1, a * 1.4), .0006, .0018 * k * min(1, a * 1.5) * np.sqrt(1.02 - q ** 2) + 1e-6, .0012 * min(1, a) + 1e-6, 7, 6)
        return [g[0] for g in G], np.concatenate(UV), np.concatenate(LO), np.concatenate(AU), G

    # ---------------------------------------------------- hair
    def lock(s, g, d0, d1, w, h, lift=(.012, .02, .0), tail=(0, 0, 0), K=16, m=0, twist=0.0, grooves=.16, M=14, tip=.10, bend=0.0):
        """one lock from direction d0 to d1 over the skull. lift = above the skin at the root, in the middle, at the tip"""
        r = s.rng; t = np.linspace(0, 1, K); D = slerp(nrm(d0), nrm(d1), t); P = s.surf(D); U = nrm(P / V(*s.d["head"]) ** 2); side = nrm(np.cross(nrm(d0), nrm(d1))); P = P + U * (lift[0] * (1 - t) + lift[1] * np.sin(np.pi * t) + lift[2] * t ** 2.2)[:, None] + np.asarray(tail, float) * (t ** 2)[:, None] + side * (bend * np.sin(np.pi * t * .9) * t)[:, None]
        T = nrm(np.gradient(P, axis=0)); B = nrm(np.cross(T, U)); Nn = np.cross(B, T); wp = w * (.35 + .65 * ss(0, .4, t)) * (tip + (1 - tip) * np.sqrt(1 - ss(.35, 1.0, t) ** 1.5)); hp = h * np.interp(t, [0, .15, .5, .85, 1], [.5, .9, 1, .7, tip]); a = np.linspace(0, 2 * np.pi, M + 1)[:-1]
        tw = twist * t[:, None]; gr = 1 + grooves * np.cos(a * 5 + r.uniform(0, 6)) * np.sin(np.pi * np.clip(t * 1.1, 0, 1))[:, None] * r.uniform(.6, 1.2); ca, sa = np.cos(a + tw) * gr, np.sin(a + tw) * gr
        L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); uv = np.stack(np.meshgrid(np.linspace(0, 2 * (w / .02) ** .5, M + 1) + r.uniform(0, 50), t * L * 6 + r.uniform(0, 50)), -1); g.grid(P[:, None] + (wp[:, None] * np.cos(a) * gr)[..., None] * B[:, None] + (hp[:, None] * np.sin(a) * gr)[..., None] * Nn[:, None], m, True, uv, r.uniform(0, 1)); return P

    def cap(s, g, line, off=.008, start=.5, c=.1):
        ph = np.linspace(0, 360, 73)[:-1]; t = np.linspace(0, 1, 22)[:, None]; P = s.surf(direction(start + (line(ph) - start) * t, ph * np.ones_like(t))); U = nrm(P / V(*s.d["head"]) ** 2); uv = np.stack(np.meshgrid(np.linspace(0, 24, 73), np.linspace(0, 1.4, 22)), -1); g.grid(P + U * (off * np.interp(t, [0, .85, 1], [1, 1, -.4]))[..., None], 0, True, uv, c)

    def _hair(s, kind):
        g = Geo(); r = s.rng; a, b, c = s.d["head"]; mats = [s.m["hair"]]
        def line(front=52, side=84, back=122): return lambda ph: np.interp(np.abs((np.asarray(ph) + 180) % 360 - 180), [0, 38, 62, 88, 115, 180], [front, front + 3, side - 6, side, back - 8, back])
        if kind == "messy":  # Milo: layers of locks from one whorl, a fringe that does what it wants and a cowlick
            L = line(54, 88, 124); s.cap(g, line(46, 80, 120), .012); wh = direction(17, 205)
            for i in range(17): ph = lerp(-58, 58, i / 16) + r.uniform(-3, 3); s.lock(g, direction(24, ph * .6 - 14), direction(57 + r.uniform(-2, 6) + 5 * (abs(ph) > 36), ph + 15 + r.uniform(-5, 5)), r.uniform(.028, .038), .009, (.012, .020, .005), K=20, bend=r.uniform(-.004, .012), grooves=.10, M=18)
            for i in range(58): ph = i / 58 * 360 + r.uniform(-4, 4); f = abs((ph + 180) % 360 - 180); fr = f < 50; s.lock(g, slerp(wh, direction(40, ph), [r.uniform(.15, .5)])[0], direction(L(ph) + (r.uniform(-2, 9) if fr else r.uniform(-4, 9)), ph + r.uniform(-11, 11) + (17 if fr else 4)), r.uniform(.022, .036), r.uniform(.009, .013), (.010, r.uniform(.018, .030), r.uniform(.006, .020) if fr else r.uniform(.004, .026)), bend=r.uniform(-.016, .016), K=20)
            for i in range(74): ph = i / 74 * 360 + r.uniform(-5, 5); s.lock(g, slerp(wh, direction(30, ph), [r.uniform(.0, .3)])[0], direction(L(ph) * r.uniform(.66, 1.02), ph + 12 + r.uniform(-16, 16)), r.uniform(.011, .021), r.uniform(.008, .011), (.022, r.uniform(.026, .036), r.uniform(.012, .034)), bend=r.uniform(-.026, .026), K=20)
            for i in range(17): ph = r.uniform(0, 360); s.lock(g, slerp(wh, direction(24, ph), [.3])[0], direction(r.uniform(26, 48), ph), r.uniform(.013, .019), .009, (.028, .040, r.uniform(.045, .075)), bend=r.uniform(-.02, .02))
            for q, (ph, ln) in enumerate(((150, .088), (185, .108), (222, .080))): s.lock(g, direction(10 + q * 3, 190), direction(34, ph), .013, .009, (.026, .050, ln), K=20)
            for i in range(46): ph = r.uniform(0, 360); s.lock(g, direction(r.uniform(15, 50), ph), direction(min(L(ph), r.uniform(45, 100)), ph + r.uniform(-14, 14)), .0009, .0009, (.026, .040, r.uniform(.016, .036)), M=4, grooves=0, K=12, bend=r.uniform(-.03, .03))
        elif kind == "bun":
            L = line(47, 80, 120); s.cap(g, L, .010); bn = direction(34, 180)
            for i in range(52): ph = i / 52 * 360 + r.uniform(-2, 2); s.lock(g, direction(L(ph) + r.uniform(-1, 3), ph), slerp(direction(L(ph), ph), bn, [.93])[0], r.uniform(.017, .023), .010, (.004, .016, .014), tip=.5, bend=r.uniform(-.006, .006))
            o = s.surf(bn) + V(0, .018, .040);
            for i in range(15): an = i / 15 * 2 * np.pi; t = np.linspace(0, 1, 16); q = an + t * 2.4; P = o + np.stack([np.cos(q) * .062 * np.sin(np.pi * (.08 + .84 * t)), np.sin(q) * .056 * np.sin(np.pi * (.08 + .84 * t)), -.05 + .105 * t], 1); g.grid(ribbon(P, P - o, .019, .012, 10), 0, True, np.stack(np.meshgrid(np.linspace(0, 2, 11) + i, t * .6), -1), r.uniform(0, 1))
            for i in range(9): ph = r.choice([-1, 1]) * r.uniform(30, 100); s.lock(g, direction(L(ph) - 8, ph), direction(L(ph) + r.uniform(8, 22), ph + 8), .0022, .002, (.012, .02, .022), M=5, grooves=0, K=12)
        elif kind == "afro":
            L = line(50, 84, 120); s.cap(g, L, .045)
            for i in range(620):
                al = math.degrees(math.acos(1 - (i + .5) / 620 * 1.72)); ph = i * 137.508;
                if al > L(ph) + 3: continue
                D = direction(al, ph); U = nrm(D); o = s.surf(D) + U * (.052 * min(1, (L(ph) + 8 - al) / 26) + r.uniform(-.004, .012)); q = np.linspace(0, r.uniform(9, 14), 22); T = nrm(np.cross(U, r.normal(size=3))); W = np.cross(U, T); R = r.uniform(.011, .016) * np.interp(q, [0, 3, 14], [.6, 1, .75]); P = o + np.cos(q)[:, None] * R[:, None] * T + np.sin(q)[:, None] * R[:, None] * W + U * (np.linspace(-.012, .016, 22))[:, None]; g.grid(ribbon(P, U + 0 * P, .0044, None, 5), 0, True, np.stack(np.meshgrid(np.linspace(0, 1, 6) + i, q * .03), -1), r.uniform(0, 1))
        elif kind in ("pigtails", "curtain"):
            L = line(50, 92 if kind == "pigtails" else 108, 126); s.cap(g, L, .010); pig = kind == "pigtails"
            for i in range(46):
                sd = 1 if i % 2 else -1; q = (i // 2) / 22; st = direction(abs(48 - 118 * q), sd * 4 if q < .41 else sd * 176)
                if pig: s.lock(g, st, direction(84 + r.uniform(-3, 3), sd * lerp(84, 104, q)), r.uniform(.021, .028), .011, (.012, .020, .016), tip=.5)
                else: ph = sd * lerp(46, 172, q); s.lock(g, st, direction(L(ph) + r.uniform(0, 12), ph), r.uniform(.020, .028), .011, (.014, .030, r.uniform(.010, .024)), bend=sd * r.uniform(.0, .014), tail=(0, 0, -.018))
            for i in range(9 if pig else 7): ph = (i - (4 if pig else 3)) * 11; s.lock(g, direction(28, ph), direction((63 if pig else 66) + r.uniform(-3, 4), ph * 1.1 + (0 if pig else np.sign(ph) * 9)), .020, .010, (.02, .026, .012))
            if pig:
                for sd in (-1, 1):
                    o = s.surf(direction(84, sd * 95)) + V(sd * .018, 0, 0)
                    for i in range(13): an = i / 13 * 2 * np.pi; t = np.linspace(0, 1, 16); sp = .034 * np.sin(np.pi * np.clip(t * .82 + .06, 0, 1)); P = o + np.stack([sd * (.062 * np.sin(t * 1.9)) + np.cos(an) * sp, np.sin(an) * sp, .012 * np.sin(t * 3) - .135 * t ** 1.4 + .02 * r.rand() * t], 1); g.grid(ribbon(P, P - o - V(sd * .04, 0, -.06), .015 * np.interp(t, [0, .3, .8, 1], [.6, 1, .7, .15]), .010, 9), 0, True, np.stack(np.meshgrid(np.linspace(0, 1.6, 10) + i, t), -1), r.uniform(0, 1))
        elif kind == "curlers":
            L = line(48, 86, 122); s.cap(g, L, .014); mats.append(plain("curler", C("#ff8fb0"), .35)); mats.append(plain("curler_pin", C("#f8e9c9"), .3))
            for i in range(60): ph = i * 6 + r.uniform(-2, 2); s.lock(g, direction(8, ph), direction(L(ph) + r.uniform(-1, 4), ph + r.uniform(-4, 4)), .020, .008, (.012, .014, .003), tip=.4)
            spots = [(al, ph, 0) for al, phs in ((8, (0,)), (36, (0, 60, 120, 180, 240, 300)), (62, (28, 72, 110, 145, 180, 215, 250, 288, 332)), (88, (98, 130, 164, 196, 230, 262))) for ph in phs]
            for al, ph, _ in spots:
                D = direction(al, ph); U = nrm(D); o = s.surf(D) + U * .026; ax = nrm(np.cross(U, V(0, 0, 1)) + V(1e-3, 0, 0)) if al > 10 else V(1, 0, 0); W = np.cross(U, ax); th = np.linspace(0, 2 * np.pi, 25)[:-1]; rr = (np.cos(th)[:, None] * U + np.sin(th)[:, None] * W); hw = .040
                q = np.linspace(-1, 1, 16); R = .0235 + .003 * np.abs(np.sin(q * 11)); R = R * np.interp(np.abs(q), [0, .92, 1], [1, .93, .55]); g.grid(o + q[:, None, None] * hw * .74 * ax + R[:, None, None] * rr, 0, True, np.stack(np.meshgrid(np.linspace(0, .5, 25), q * 4 + al), -1), r.uniform(0, 1))
                for R0, R1, x0, x1 in ((.0165, .0165, -hw, hw),): q = np.array([-.86, -.99, -1, -1, -.96, .96, 1, 1, .99, .86]); R = np.array([.010, .0105, .012, .017, .0185, .0185, .017, .012, .0105, .010]); g.grid(o + q[:, None, None] * hw * ax + R[:, None, None] * rr, 1, True)
                P = o + U * .0265 + np.linspace(-1, 1, 7)[:, None] * W * .016 - U * (np.linspace(-1, 1, 7) ** 2 * .010)[:, None]; g.grid(ribbon(P, U + 0 * P, .0028, .002, 6), 2, True)
        elif kind in ("sides", "short"):
            L = line(44, 82, 118);
            if kind == "short": s.cap(g, L, .010)
            for i in range(86 if kind == "short" else 64):
                ph = (i / 86 * 360 if kind == "short" else lerp(56, 304, i / 64)) + r.uniform(-3, 3); lo = L(ph); hi = lo * r.uniform(.45, .75) if kind == "short" else r.uniform(66, 80)
                if s.extras.get("hat"):  # nothing may come through the cap
                    if abs((ph + 180) % 360 - 180) < 58: continue
                    hi = 60
                s.lock(g, direction(hi, ph - 6), direction(lo + r.uniform(-2, 8), ph + r.uniform(-4, 10)), r.uniform(.015, .021), .009, (.004, .007 if s.extras.get("hat") else .016, r.uniform(.006, .014 if s.extras.get("hat") else .022)), K=12)
        if s.extras.get("beard"):
            for i in range(74): q = i / 73; ph = lerp(-92, 92, q) + r.uniform(-3, 3); f = abs(ph); st = np.interp(f, [0, 16, 26, 60, 92], [131, 129, 116, 108, 92]) + r.uniform(0, 8); s.lock(g, direction(st, ph), direction(st + r.uniform(24, 38), ph * .8), r.uniform(.017, .024), .012, (.004, .024, .022), tail=(0, -.012, -.050 * (1 - f / 120)), K=14, bend=r.uniform(-.01, .01))
        if s.extras.get("moustache"):
            w = s.extras["moustache"]
            for sd in (-1, 1):
                for i in range(6): t = np.linspace(0, 1, 14); x = sd * s.k * (-.002 + (.047 + .004 * i) * w * t); z = s.k * (-.079 - .0030 * i + .004 * np.sin(t * 3) - .014 * t + .022 * t ** 3 * (w > .9)); P, U = s.S(x, z, .006 + .003 * np.sin(t * 3), True); g.grid(ribbon(P, U, .0062 * (.30 + .75 * ss(0, .3, t)) * (1 - .88 * ss(.3, 1, t)), .0062 * (.5 + .5 * ss(0, .25, t)), 10), 0, True, np.stack(np.meshgrid(np.linspace(0, .7, 11) + i, t * .5), -1), r.uniform(0, 1))
        if g.n: s.ho = s.add(g.make(s.name + "_hair", mats, s.head))

    # ---------------------------------------------------- body
    def _torso(s):
        d = s.d; H = d["th"]; hem = -.066 if s.top["kind"] in ("pyjama", "hoodie", "shirt") else -.01; s.hem = hem; Z = np.linspace(hem, H, 240); q = (Z - hem) / (H - hem); f = lambda x: np.interp(q, [0, .12, .45, .8, 1], [x[0] * 1.03, x[0], x[1], x[2], x[2]]); sm = lambda y: np.convolve(np.pad(y, 14, "edge"), np.ones(29) / 29, "valid")
        zr = H - d["b"][2] * .92; rnd = np.clip(1 - np.clip((Z - zr) / (H - zr), 0, 1) ** 2.3, 0, 1) ** (1 / 2.3); A, B = np.maximum(sm(f(d["a"])) * (.52 + .48 * rnd) * (.3 + .7 * rnd ** .35), d["neck"] * 1.22), np.maximum(sm(f(d["b"])) * rnd, d["neck"] * 1.12); cy = -d["belly"] * bell(q - .32, .3); n = 3.6; fs = s.seed + 10; big = d["th"] / .315
        def disp(x, y, z): z1 = (z - hem) / (H - hem); P = np.stack(np.broadcast_arrays(x, y, z), -1) / big; return .0072 * big ** .8 * (folds(P, fs, (1, 1, .25)) * (.35 + .9 * (1 - ss(0, .6, z1))) + .55 * folds(P, fs + 1, (.4, .4, 1)) * bell(z1 - .42, .34) + .5 * folds(P + V(0, 0, .3), fs + 2,(1, .3, .9)) * bell(z1 - .85, .25)) * (1 - ss(.90, 1, z1) * .8)
        def front(x, z): a, b, c = np.interp(z, Z, A), np.interp(z, Z, B), np.interp(z, Z, cy); y = c - b * (1 - np.clip(np.abs(x) / a, 0, .992) ** n) ** (1 / n); return y - disp(x, y, z) * 1.0
        s.F = Surf(front); s.width = lambda z: np.interp(z, Z, A); s.depth = lambda z: np.interp(z, Z, B) - np.interp(z, Z, cy); g = Geo(); M = 112; sx, sy, per = section(n, d["b"][1] / d["a"][1], M)
        zz = np.concatenate([[hem + .02, hem + .004, hem], np.linspace(hem + .002, H, 74)]); sh = np.concatenate([[.90, .92, .975], np.interp(np.linspace(0, 1, 74), [0, .02, .055, .06, 1], [1.0, 1.02, 1.018, 1, 1])]); a, b, c = (np.interp(zz, Z, y)[:, None] for y in (A, B, cy)); x, y = sx * a, c + sy * b; di = disp(x, y, zz[:, None]); u = nrm(np.stack([sx / a, sy / b, 0 * x], -1)); P = np.stack([x * sh[:, None], c + (y - c) * sh[:, None], zz[:, None] * np.ones_like(x)], -1) + u * di[..., None]
        uv = np.stack([np.broadcast_to((np.linspace(0, 1, M + 1) - .5) * per * d["a"][1], (len(zz), M + 1)), np.broadcast_to((zz - hem)[:, None], (len(zz), M + 1))], -1); g.grid(P, 0, True, uv)
        F, k, nk = s.F, s.top["kind"], d["neck"]; T, BT, ST = 1, 2, 3; mats = [s.m["top"], s.m["trim"], s.m["button"], s.m["thread"], s.m["mouth"], m_cloth("plain", C(s.top.get("collar", s.top["cloth"][1])), hem=-1.0)]
        zt = H - .012; w = d["a"][2]
        if k in ("pyjama", "shirt", "robe"):
            deep = .085 * big if k != "robe" else .20 * big; zb = zt - deep
            if k != "robe":
                px = .013 * big; F.patch(g, rounded([(-px, zb + .012), (px, zb + .012), (px, hem + .003), (-px, hem + .003)], 60, 2), .0022, 0, rings=(.02, .5, .9, 1, 1.0), prof=(1, 1, 1, .6, -1))
                for x in (-px * .72, px * .72): F.stitches(g, [(x, zb), (x, hem + .02)], ST, .0026)
                for i in range(4 if big < 1.3 else 5):  # buttons: rim, dish, four holes, thread
                    z = lerp(zb - .008, hem + .040, i / (3 if big < 1.3 else 4)); r = .0098 * big ** .5; F.patch(g, disc(0, z, r, n=22), .0062, BT, rings=(.02, .45, .62, .72, .86, .96, 1, 1), prof=(.70, .70, .74, 1, 1, .85, .5, 0))
                    for hx, hz in ((-1, -1), (1, -1), (1, 1), (-1, 1)): F.patch(g, disc(hx * r * .24, z + hz * r * .24, r * .11, n=8), .0050, 4, rings=(.02, .7, 1), prof=(1, 1, .8))
                    F.line(g, [(-r * .24, z - r * .24), (r * .24, z + r * .24)], .0008, ST, .0052); F.line(g, [(r * .24, z - r * .24), (-r * .24, z + r * .24)], .0008, ST, .0056)
            for sd in (-1, 1):  # collar
                if k == "robe": o = [(nk * .95, H - .004), (nk * 1.55, H - .012), (.075 * big, zt - .08 * big), (.040 * big, zb + .03), (.006, zb - .012), (.004, zb + .03), (.030 * big, zt - .09 * big)]
                else: o = [(nk * .90, H - .003), (nk * 1.50, H - .010), (w * .60, zt - .050 * big), (w * .54, zt - .066 * big), (.034 * big, zb + .026 * big), (.004, zb), (.010 * big, zb + .030 * big), (nk * .62, zt - .012)]
                o = rounded([(sd * x, z) for x, z in o], 56, 2); F.patch(g, o, .0075, 1 if k == "robe" else 5, rings=(.02, .4, .75, .93, .99, 1, 1), prof=(1, 1, 1, .95, .7, .3, -.8)); F.line(g, o, .0021, T, .0052, True);
                if k != "robe": F.stitches(g, (o - o.mean(0)) * .88 + o.mean(0), ST, .0078, True)
            t = np.linspace(-.60, .60, 26) * np.pi; P = np.stack([np.sin(t) * nk * 1.24, .006 + np.cos(t) * nk * 1.20, H + .004 + .012 * np.cos(t)], 1); U = nrm(np.stack([np.sin(t), np.cos(t), .35 + 0 * t], 1)); g.grid(ribbon(P, U, .017, .007, 10), 1 if k == "robe" else 5, True)
        if k in ("pyjama", "robe"):  # breast pocket with a little moon sewn on
            x0, z0, pw, ph = .068 * big, H * .56, .030 * big, .034 * big; o = rounded([(x0 - pw, z0 + ph), (x0 + pw, z0 + ph), (x0 + pw, z0 - ph * .7), (x0 + pw * .5, z0 - ph), (x0 - pw * .5, z0 - ph), (x0 - pw, z0 - ph * .7)], 56, 2); F.patch(g, o, .0040, 0); F.stitches(g, (o - (x0, z0)) * .90 + (x0, z0), ST, .0044, True); F.line(g, [(x0 - pw, z0 + ph * .88), (x0 + pw, z0 + ph * .88)], .0034, T, .0045, h=.0022)
            a = np.linspace(.6, 5.0, 16); m0 = np.concatenate([np.stack([np.cos(a), np.sin(a)], 1), np.stack([.42 + .72 * np.cos(a[::-1]) * 1.02, .06 + .72 * np.sin(a[::-1])], 1)]) * .0105 * big; q = resample(np.stack([np.cos(a) * .82 + .1, np.sin(a) * .82], 1) * .0105 * big, 16) + (x0, z0 - .003); wd = .0034 * big * np.sin(np.linspace(.12, np.pi - .12, 16)); P, U = F(q[:, 0], q[:, 1], .0048, True); g.grid(ribbon(P, U, wd, .0016, 8), BT, True)
        if k == "hoodie":
            t = np.linspace(0, 2 * np.pi, 41); P = np.stack([np.sin(t) * nk * 1.75, .022 + np.cos(t) * nk * (1.55 + .5 * (np.cos(t) > 0) * np.cos(t)), H - .012 + .034 * np.cos(t)], 1); U = nrm(np.stack([np.sin(t), np.cos(t), .8 + 0 * t], 1)); g.grid(ribbon(P, U, .036, .020, 14, False), 0, True)
            for sd in (-1, 1): F.line(g, [(sd * .030 + .002 * math.sin(i), zt - .035 - .011 * i) for i in range(11)], .0032, T, .005); z = zt - .150; F.patch(g, disc(sd * .030, z, .0045, .008, 10), .007, T)
            o = rounded([(-.085, .16), (.085, .16), (.125, .055), (.118, .012), (-.118, .012), (-.125, .055)], 60, 2); F.patch(g, o, .008, 0); F.stitches(g, (o - o.mean(0)) * .93 + o.mean(0), ST, .0082, True)
        if k == "gown":
            t = np.linspace(0, 2 * np.pi, 121); fr = .006 * np.sin(t * 22); P = np.stack([np.sin(t) * (nk * 1.55 + fr), .004 + np.cos(t) * (nk * 1.5 + fr), H - .016 + .004 * np.sin(t * 22 + 1)], 1); U = nrm(np.stack([np.sin(t), np.cos(t), 1 + 0 * t], 1)); g.grid(ribbon(P, U, .017, .004, 8, False), 1, True); F.line(g, [(-.016, zt - .052), (-.004, zt - .046), (.004, zt - .046), (.016, zt - .052)], .006, BT, .006)
        s.torso = s.add(g.make(s.name + "_top", mats, s.root)); s.co0 = np.concatenate(g.v); s.hemi = np.nonzero(s.co0[:, 2] < .075)[0]; s.hem0 = s.co0[s.hemi].copy(); s.hemo = np.where(s.hemi < 2 * M, -.007, np.where(s.hemi >= len(zz) * M, .003, 0.)); g = Geo()  # seat of the trousers
        for P in rbox((d["hipw"] + d["legr"][0] * .80, d["b"][0] * .80, .062 * big ** .5), .040, 14): g.grid(P + V(0, 0, -.004), 0, uv=P[..., [0, 2]] + V(.0, .3))
        s.pelvis = s.add(g.make(s.name + "_seat", [s.m["leg"]], s.root))

    def _tube(s, name, L, r, mat_, hemw, seed, M=44, K=50, open_=False):
        """a sleeve or trouser leg. everything that doesn't depend on the pose"""
        L1, L2 = L; LL = L1 + L2; q = np.linspace(0, 1, K); dome = V(0, .06, .2, .42, .7); S_ = np.concatenate([dome * r[0], r[0] + (LL - r[0]) * q, [LL + .001, LL - .008, LL - .030]]); R = np.interp(S_, [0, L1, LL], [r[0], lerp(*r, .55), r[1]]); R[5:] *= .84 + .16 * ss(r[0], r[0] + .45 * L1, S_[5:]) if name[0] == "a" else 1; R[:5] = R[5] * np.sqrt(1 - (1 - dome) ** 2) + 1e-4; hz = LL - S_[5:-3]; R[5:-3] += .0032 * (ss(hemw + .003, hemw, hz)) + .004 * bell(hz - .05, .035); R[-3:] = R[-4] * V(.955, .86, .80)
        sx, sy, per = section(4.2, 1.0, M); T = dict(L1=L1, LL=LL, s=S_, r=R, sx=sx, sy=sy, name=name, ex=.55 * r[0] if name[0] == "a" else 0.); a = S_[:, None] * np.ones(M); P0 = np.stack([sx * r[0] + 0 * a, sy * r[0] + 0 * a, a], -1); big = (r[0] / .05); e = (1 - ss(LL - .028, LL - .015, S_))[:, None] * ss(0, .04, S_)[:, None]
        T["f"] = e * .0060 * big ** .6 * (folds(P0 / big ** .5, seed, (.55, .55, 1)) * (.45 + bell(S_ - LL + .055, .06) + .5 * bell(S_ - L1, .06))[:, None] + .5 * folds(P0 / big ** .5, seed + 5, (1, 1, .2))); T["w"] = (bell(S_ - L1, .050 * big ** .5) * np.sin((S_ - L1) * 2 * np.pi / (.021 * big ** .5)))[:, None] * np.clip(-sy, 0, 1)
        uv = np.stack([np.broadcast_to(np.linspace(0, 1, M + 1) * per * r[0], (len(S_), M + 1)), np.broadcast_to((LL - S_)[:, None], (len(S_), M + 1))], -1); g = Geo(); g.grid(P0, 0, True, uv); T["o"] = s.add(g.make(s.name + "_" + name, [mat_], s.root)); return T
    def _bend(s, T, A, E, W, B):
        """sweeps the tube through shoulder A, elbow E and wrist W; B = axis of the joint"""
        l1, l2 = np.linalg.norm(E - A), np.linalg.norm(W - E); d1, d2 = (E - A) / l1, (W - E) / l2; co = float(np.clip(d1 @ d2, -1, 1)); bend = math.acos(co) / math.pi; q = T["s"]; x = np.where(q < T["L1"], q * (l1 + T["ex"]) / T["L1"] - T["ex"],l1 + (q - T["L1"]) * l2 / (T["LL"] - T["L1"])); R = min(.9 * min(l1, l2), T["r"][10] * (.55 + 1.3 * bend)); u = np.clip((x - l1 + R) / (2 * R), 0, 1)[:, None]
        P = np.where(x[:, None] < l1 - R, A + d1 * x[:, None], np.where(x[:, None] > l1 + R, E + d2 * (x[:, None] - l1), (1 - u) ** 2 * (E - d1 * R) + 2 * u * (1 - u) * E + u ** 2 * (E + d2 * R))); t = nrm(d1 * (1 - u) + d2 * u); Nn = nrm(np.cross(t, B)); r = T["r"][:, None] + T["f"] * (1 + 1.2 * bend) + T["w"] * .013 * bend * (T["r"][10] / .05)
        if (d2 - d1) @ Nn[len(Nn) // 2] > 0: Nn = -Nn  # -sy is always the inside of the elbow
        move(T["o"], P[:, None] + (r * T["sx"])[..., None] * B + (r * T["sy"])[..., None] * Nn[:, None])

    def _limbs(s):
        d = s.d; s.T = {}; ho = .021
        for sd, x in ((1, "l"), (-1, "r")): s.T["arm_" + x] = s._tube("arm_" + x, d["arm"], d["armr"], s.m["top"], ho, s.seed + 20 + sd); s.T["leg_" + x] = s._tube("leg_" + x, d["leg"], d["legr"], s.m["leg"], ho, s.seed + 30 + sd, M=52)
        s.hand = {}
        for sd, x in ((1, "l"), (-1, "r")):
            g = Geo(); [g.grid(P, 0) for P in s._handmesh(sd, FINGERS["relax"])[:6]]; [g.grid(P, 0, True, c=c) for P, c in zip(s._handmesh(sd, FINGERS["relax"])[6:], (0, .15, .15, .15, .15))]; s.hand[x] = s.add(g.make(s.name + "_hand_" + x, [s.m["skin"]], s.root)); s.hand[x]["c"] = FINGERS["relax"]
    def _handmesh(s, sd, cu):
        """four chunky fingers; the fingers point to -z, the thumb to -y, the palm looks towards the body"""
        k = s.d["hand"]; out = [P * k + V(0, 0, -.031) * k for P in rbox((.0165, .0305, .029), .0145, 9)]; th = np.linspace(0, 2 * np.pi, 17)[:-1]; z = V(.030, .029, .024, .014, .0, -.014)[:, None]; q = V(.05, .55, .88, 1, 1, 1)[:, None]; out.append(np.stack([.0195 * np.cos(th) * q, .0215 * np.sin(th) * q, z * np.ones_like(th)], -1) * k)
        t = np.concatenate([np.linspace(0, .78, 9), [.84, .89, .955, .988, 1]]); dt = np.diff(t, prepend=0)[:, None]; prof = np.array([.9, 1, 1, .98, .97, .96, .96, .97, .98, .97, .88, .62, .33, .04])
        for y, L, r, c in ((-.0205, .047, .0106, cu[0]), (.0, .050, .0108, cu[1]), (.0205, .044, .0102, min(1, cu[1] * 1.08))): an = c * (.55 + 3.1 * t); st = np.cumsum(np.stack([-sd * np.sin(an), 0 * t - .0, -np.cos(an)], 1) * dt, 0) * L; P = V(0, y, -.054) + st; U = np.stack([np.cos(an) * -sd, 0 * t, np.sin(an)], 1); out.append(ribbon(P, U, r * prof, r * prof, 12, False) * k)
        c = cu[2]; an = .75 - 1.0 * c; P = V(0, -.022, -.018) + np.stack([-sd * (.006 + .026 * c) * t ** 1.2, -.034 * t * math.cos(1 - an) * (1 - .45 * c), -.030 * t], 1); out.append(ribbon(P, V(0, .7, -.7) + 0 * P, .0112 * prof, .0112 * prof, 12, False) * k); return out

    # ---------------------------------------------------- feet and pillows
    def _feet(s):
        k = s.d["foot"]; s.foot, s.pil, s.str, s.loose = {}, {}, {}, {}; shoe = "shoes" in s.extras
        for sd, x in ((1, "l"), (-1, "r")):
            g = Geo(); al = np.linspace(1, 179, 26)[:, None]; D = direction(al, np.linspace(0, 360, 41)[None, :-1]); P = np.sign(D) * np.abs(D) ** V(.72, .80, .80) * V(.043, .084, .036); P[..., 2] += .012 * ss(-.03, .06, P[..., 1]) * (P[..., 2] > 0) - .003 * ss(.0, -.07, P[..., 1]) * (P[..., 2] > 0); P[..., 0] *= 1 + .16 * ss(.02, -.05, P[..., 1]); P[..., 2] = np.maximum(P[..., 2], -.031); P = (P + V(0, -.030, -.037)) * k; toe = P[..., 1] < -.075 * k
            uv = np.stack(np.broadcast_arrays(np.linspace(0, .26, 41), np.linspace(0, .15, 26)[:, None]), -1); g.grid(P, 0, True, uv); z = np.linspace(-.035, .050, 12)[:, None]; th = np.linspace(0, 2 * np.pi, 25)[:-1]; g.grid(np.stack([.031 * np.cos(th) * np.ones_like(z), .033 * np.sin(th) * np.ones_like(z), z * np.ones_like(th)], -1) * k, 3, True, np.stack(np.broadcast_arrays(np.linspace(0, .2, 25), z), -1))
            if shoe:
                o = np.stack([np.cos(th) * .047 * (1 + .14 * (np.sin(th) < 0)), -.030 + .088 * np.sin(th)], 1); g.grid(np.stack([np.concatenate([o * q, np.full((24, 1), zz)], 1) for q, zz in ((.05, -.070), (.95, -.070), (1.02, -.066), (1.02, -.054), (.97, -.051), (.4, -.050))]) * k, 2, True)
            else:  # toe cap in the second colour
                D = direction(np.linspace(.03, 88, 12)[:, None], np.linspace(0, 360, 33)[None, :-1]); Q = np.stack([D[..., 0], -D[..., 2], D[..., 1]], -1); Q = np.sign(Q) * np.abs(Q) ** V(.72, .8, .8) * V(.0505, .034, .0365); g.grid((Q + V(0, -.082, -.0375)) * k, 1, True, np.concatenate([Q, Q[:, :1]], 1)[..., [0, 2]])
            s.foot[x] = s.add(g.make(s.name + "_foot_" + x, [s.m["shoe" if shoe else "sock"], s.m["sock2"], s.m["sole"], s.m["sock"]], s.root))
            top, bot, st = s._pillow(sd, 0.6); g = Geo(); n = len(top); uv = np.stack(np.meshgrid(np.linspace(0, .3, n), np.linspace(0, .36, n)), -1) + V(.5, .5); g.grid(top, 0, uv=uv, out=(0, 0, 1)); g.grid(bot, 0, uv=uv, out=(0, 0, -1)); g.grid(st[0], 1, True); s.pil[x] = s.add(g.make(s.name + "_pillow_" + x, [s.m["pillow"], s.m["trim"]], s.root)); g = Geo(); [g.grid(q, 0, True) for q in st[1:]]; s.str[x] = s.add(g.make(s.name + "_string_" + x, [s.m["string"]], s.root))
            g = Geo(); q = np.linspace(0, 1, 50); a = q * 4 * np.pi; g.grid(ribbon(np.stack([.0375 * np.cos(a), .0395 * np.sin(a), .004 + .008 * q], 1) * k, np.stack([np.cos(a), np.sin(a), 0 * a], 1), .0026, None, 6), 0, True); q = np.linspace(0, 1, 30)  # what is left of the string when a pillow is gone
            for e in (-1, 1): P = np.stack([sd * (.038 + .062 * q + .010 * np.sin(q * 9 * e)), -.012 + e * .045 * q + .012 * np.sin(q * 7), .008 - .072 * ss(0, .45, q) + 0 * q], 1) * k; g.grid(ribbon(P, V(0, 0, 1) + V(sd, 0, 0) + 0 * P, .0026, None, 6), 0, True)
            s.loose[x] = s.add(g.make(s.name + "_loose_" + x, [s.m["string"]], s.root))
    def _solez(s, load): return s.d["foot"] * lerp(.088, .050, load)  # the height of the sole in the pillow
    def _pillow(s, sd, load, heel=0.0):
        """origin on the ground under the middle of the pillow. load 0 = plump, 1 = all the weight on it"""
        k = s.d["foot"]; n = 41; t = np.sin(np.linspace(-1, 1, n) * np.pi / 2); U, W = np.meshgrid(t, t); wide = 1 + .13 * load; H = lerp(.150, .108, load); zs = H * lerp(.47, .40, load); r = np.hypot(U, W)
        x = .090 * wide * U * (1 - .11 * (1 - W ** 2)); y = .128 * (1 + .09 * load) * W * (1 - .08 * (1 - U ** 2)); e = np.clip((1 - np.abs(U) ** 2.7) * (1 - np.abs(W) ** 2.7), 0, 1); an = np.arctan2(W, U)
        wr = np.sin(an * 17 + 3 * np.sin(an * 3 + sd) + r * 3) * e ** .5 * (1 - e ** 1.5) * .0060 * (1 + .9 * load) + folds(np.stack([x * .7, y * .7, 0 * x + sd], -1), 77 + sd, (1, 1, 0)) * .0024 * e
        sole = lerp(.088, .050, load) + heel * np.clip(y + .055, 0, 1) * .5; foot = np.exp(-((np.abs(x) / .052) ** 4) - (np.abs((y - .005) / .092) ** 4)); T = zs + (H - zs) * e ** .42 + wr; T = T - foot * np.maximum(0, T - sole - .003) * .93; B = zs * (1 - np.minimum(1, e * 1.35) ** .40) + np.abs(wr) * (1 - np.clip(e * 1.4, 0, 1)); B = np.maximum(B, 0); B[e <= 0] = T[e <= 0]
        top, bot = np.stack([x, y, T], -1), np.stack([x, y, B], -1); ed = np.concatenate([top[0], top[1:, -1], top[-1, ::-1][1:], top[::-1, 0][1:]]); ed = np.concatenate([ed[:-1], ed[:1]]); pip = ribbon(ed, V(0, 0, 1) + 0 * ed, .0034, None, 6, False); out = [pip * k]; ti = []
        fz = lambda x_, y_: np.where(np.abs(x_) < .043, lerp(.088, .050, load) + heel * np.clip(y_ + .055, 0, 1) * .5 + .071 * np.sqrt(np.clip(1 - (np.abs(x_) / .046) ** 3, 0, 1)) * np.interp(y_, [-.11, -.06, .0, .06], [.6, .82, 1.02, 1.1]), -1)
        from_i = lambda px, py: (int(np.argmin(np.abs(t - np.clip(py / (.128 * (1 + .09 * load)), -1, 1)))), int(np.argmin(np.abs(t - np.clip(px / (.090 * wide), -1, 1)))))
        for y0, y1 in ((-.072, .022), (.022, -.072)):  # two strings, pulled tight over pillow and foot
            px = np.linspace(-.068 * wide, .068 * wide, 45); py = np.interp(px, [-.1, .1], [y0, y1]); z = np.array([T[from_i(a, b)] for a, b in zip(px, py)]); z = np.convolve(np.pad(z, 2, "edge"), np.ones(5) / 5, "valid"); z = np.maximum(z, fz(px, py)); hull = [0]
            for i in range(1, 45):
                while len(hull) > 1 and (z[hull[-1]] - z[hull[-2]]) * (i - hull[-2]) <= (z[i] - z[hull[-2]]) * (hull[-1] - hull[-2]): hull.pop()
                hull.append(i)
            z = np.maximum(z, np.interp(np.arange(45), hull, z[hull])) + .0022; en = np.stack([px, py, z], 1); sm = .0815 * wide; lo = lambda p, sg: rounded([p, (sg * sm * .97, p[1], lerp(zs, p[2], .55)), (sg * (sm + .003), p[1], zs + .002), (sg * (sm - .006), p[1], zs * .55), (sg * (sm - .026), p[1], .003)], 12, 2, False)[1:]; P = np.concatenate([lo(en[0], -1)[::-1], en, lo(en[-1], 1)]); ti.append(en[22]); out.append(ribbon(P, np.stack([P[:, 0] * 4, 0 * P[:, 0], .3 + 0 * P[:, 0]], 1), .0027, None, 6) * k)
        o = (ti[0] + ti[1]) / 2 + V(0, -.002, .004); q = np.linspace(0, 1, 22)  # the bow
        for e in (-1, 1): a = q * 2 * np.pi; P = o + np.stack([e * .030 * (1 - np.cos(a)) * .62, -.010 * np.sin(a) - .010 * (1 - np.cos(a)), .012 * np.sin(a * .5) + .003 * np.sin(a)], 1); out.append(ribbon(P, V(0, -.3, 1) + 0 * P, .0026, None, 6) * k); P = o + np.stack([e * (.004 + .024 * q), -.040 * q, .006 * np.sin(q * 3) - .020 * q ** 2], 1); out.append(ribbon(P, V(0, -.3, 1) + 0 * P, .0026, None, 6) * k)
        out.append(ball_grid(o, .0062, 7, 10) * k); return top * k, bot * k, out

    # ---------------------------------------------------- skirts, aprons and things to wear
    def _skirts(s):
        s.sk = []; k = s.top["kind"]
        if k in ("robe", "gown"): s.sk.append(dict(o=s._skirt("skirt", s.m["top"], 1.0), full=True, len=s.top.get("length", .80), off=.0, fl=.18))
        if "apron" in s.extras: s.m["apron"] = m_cloth("stripes", *[C(x) for x in s.extras["apron"]], period=.040, hem=.02); s.sk.append(dict(o=s._skirt("apron", s.m["apron"], .36), full=False, len=.62, off=.013, fl=.05))
    def _skirt(s, name, m, part, K=34, M=132):
        g = Geo(); per = 5.2 * s.d["a"][0]; uv = np.stack([np.broadcast_to(np.linspace(-.5, .5, M + (part == 1)) * per * part, (K + 2, M + (part == 1))), np.broadcast_to(np.concatenate([np.linspace(s.leg * .8, 0, K), [0, .02]])[:, None], (K + 2, M + (part == 1)))], -1)
        x = np.linspace(0, 6.28, M + 1)[:-1]; g.grid(np.stack(np.broadcast_arrays(np.sin(x), np.cos(x), np.linspace(1, 0, K + 2)[:, None]), -1), 0, part == 1, uv); return s.add(g.make(s.name + "_" + name, [m], s.root))
    def _pose_skirt(s, q, PL, hipm, legs):
        """hangs from the hips and always goes around both legs, wherever they are"""
        d = s.d; K, M = 34, 132; v = np.linspace(0, 1, K); z0 = PL[2] + (.018 if q["full"] else .052); z1 = PL[2] - s.leg * q["len"]; z = lerp(z0, z1, v); a0, b0 = d["a"][0] * 1.035 + q["off"], d["b"][0] * 1.035 + q["off"]; lo, hi = np.full((K, 2), 9.), np.full((K, 2), -9.)
        for A, E, W in legs:
            P = np.concatenate([resample([A, E], 14), resample([E, W], 14)[1:]]); o = np.argsort(P[:, 2]); r = lerp(d["legr"][0], d["legr"][1], v) * 1.10 + .010 + q["off"]
            for i in (0, 1): c = np.interp(z, P[o, 2], P[o, i]); lo[:, i] = np.minimum(lo[:, i], c - r); hi[:, i] = np.maximum(hi[:, i], c + r)
            for i in (0, 1): lo[:, i] = np.minimum(lo[:, i], np.where(z > E[2] - .05, np.interp(z, [E[2] - .05, E[2] + .10], [E[i] - r[0], 9]), 9)); hi[:, i] = np.maximum(hi[:, i], np.where(z > E[2] - .05, np.interp(z, [E[2] - .05, E[2] + .10], [E[i] + r[0], -9]), -9))
        fl = 1 + q["fl"] * v; mid = PL[None, :2] * (1 - v[:, None]) + v[:, None] * (lo + hi) / 2; be = .0 - d["belly"] * (1 - v) * .9; lo = np.minimum(lo, mid - np.stack([a0 * fl, b0 * fl - be], 1)); hi = np.maximum(hi, mid + np.stack([a0 * fl, b0 * fl], 1)); sm = lambda y: np.stack([np.convolve(np.pad(y[:, i], 4, "edge"), np.ones(9) / 9, "valid") for i in (0, 1)], 1); lo, hi = sm(lo), sm(hi); c, h = (lo + hi) / 2, (hi - lo) / 2
        if q["full"]: sx, sy, _ = section(3.2, d["b"][0] / d["a"][0], M)
        else: X = np.linspace(-.93, .93, M); sx, sy = X, -(1 - np.abs(X) ** 3.2) ** (1 / 3.2)
        a = np.arctan2(sx, -sy); pl = (np.sin(a * 13 + 1.3 * np.sin(a * 2 + 1)) * .6 + .4 * np.sin(a * 23 + 2)) * .0105 * ss(.05, 1, v)[:, None] * (d["a"][0] / .15) * (1 if q["full"] else .7); n_ = nrm(np.stack([sx, sy], 1)); P = np.zeros((K, M, 3)); P[..., 0] = c[:, :1] + h[:, :1] * sx + pl * n_[:, 0]; P[..., 1] = c[:, 1:] + h[:, 1:] * sy + pl * n_[:, 1]; P[..., 2] = z[:, None]; P[..., 2] -= .006 * np.sin(a * 5 + 1) * v[:, None]
        # the cloth lies over the legs: in every direction it is at least as far out as the leg that is there at this height, plus a gap. Bent knees lift it instead of coming through
        L_ = np.concatenate([np.concatenate([resample([A, E], 16), resample([E, W], 16)[1:]]) for A, E, W in legs]); R_ = np.tile(np.interp(np.arange(31), [0, 30], [d["legr"][0], d["legr"][1]]), len(legs)) * 1.20 + .014 + q["off"]
        rel = P[..., :2] - c[:, None]; rad = np.maximum(np.linalg.norm(rel, axis=2), 1e-6); un = rel / rad[..., None]; dz = z[:, None] - L_[None, :, 2]; r2 = R_[None] ** 2 - dz ** 2; m_ = L_[None, :, :2] - c[:, None]; al = np.einsum("kmi,kji->kmj", un, m_); ac = un[..., :1] * m_[:, None, :, 1] - un[..., 1:] * m_[:, None, :, 0]
        s2 = r2[:, None] - ac ** 2; need = np.where((r2[:, None] > 0) & (s2 > 0), al + np.sqrt(np.maximum(s2, 0)), 0).max(2); grow = np.maximum(0, need - rad)
        for i in range(1, K): grow[i] = np.maximum(grow[i], grow[i - 1] * .93)   # below the knee it falls straight down, it doesn't cling
        sm2 = np.maximum(grow, np.stack([np.convolve(np.pad(g_, 5, "wrap" if q["full"] else "edge"), np.ones(11) / 11, "valid") for g_ in grow])); P[..., :2] += un * sm2[..., None]
        e = P[-1:].copy(); cc = np.array([*c[-1], z[-1]]); inn = cc + (e - cc) * .965; inn[..., 2] = e[..., 2] - .001; in2 = cc + (e - cc) * .95; in2[..., 2] = e[..., 2] + .03; move(q["o"], P, inn, in2)

    def _extras(s):
        d, S, F, k, e = s.d, s.S, s.F, s.k, s.extras; a, b, c = d["head"]
        if "glasses" in e:
            g = Geo(); r = e.get("rim", .060) * k; off = .024; t = np.linspace(0, 2 * np.pi, 49)
            for sd in (-1, 1):
                cx, cz = sd * s.eye["x"] * 1.0 * k, s.eye["z"] * k; o = S(cx, cz, off); ax = nrm(V(sd * .16, -1, .04)); u = nrm(np.cross(V(0, 0, 1), ax)); w = np.cross(ax, u); P = o + (np.cos(t)[:, None] * u * 1.04 + np.sin(t)[:, None] * w) * r; g.grid(ribbon(P, ax + 0 * P, .0040, .0040, 10, False), 0, True); q = np.linspace(.02, 1, 7)[:, None, None]; g.grid(o + q * (P[:-1] - o) + ax * (.007 * (1 - q ** 2)), 1, True, out=(0, -1, 0))
                p0 = o + u * r * 1.04 * (1 if (u[0] > 0) == (sd > 0) else -1); P = resample([p0, V(sd * (a + .012), -b * .55, .006), V(sd * (a + .015), .010, .010), V(sd * (a + .012), .040, -.02)], 20); g.grid(ribbon(P, V(sd, 0, 0) + 0 * P, .0040, .0028, 8), 0, True)
            x = np.linspace(-1, 1, 11); w = max(.003, s.eye["x"] * k - r * .98); P = S(x * w, s.eye["z"] * k + .012 - .006 * x ** 2 + .004, off - .002); g.grid(ribbon(P, V(0, -1, 0) + 0 * P, .0036, None, 8), 0, True); s.add(g.make(s.name + "_glasses", [plain("rims", C(e["glasses"]), .22), m_glass()], s.head))
            if e.get("chain"): g = Geo(); [g.grid(ball_grid(V(sd * (a * .98 + .018 - .055 * t_ + .02 * math.sin(t_ * 3)), -.02 + .07 * t_, -.02 - .19 * math.sin(t_ * 1.57)), .0038, 5, 8), 0, True) for sd in (-1, 1) for t_ in np.linspace(0, 1, 24)]; s.add(g.make(s.name + "_chain", [plain("pearls", C("#f2dcc0"), .18)], s.head))
        if "hat" in e:  # soft white cap with a stitched band, a little askew
            g = Geo(); th = np.linspace(0, 2 * np.pi, 97)[:-1]; prof = [(.985, .000), (1.03, .000), (1.045, .006), (1.045, .056), (1.03, .062), (1.05, .070), (1.13, .092), (1.15, .118), (1.08, .142), (.86, .158), (.5, .164), (.03, .163)]; pr = resample(prof, 44); z = pr[:, 1][:, None]; pu = ss(.066, .10, z); R = pr[:, 0][:, None] * (1 + .020 * pu * np.sin(th * 19 + np.sin(th * 3)) * (1 - ss(.12, .16, z))); al = V(0, 0, .085); w = 2.7
            cs, sn = np.cos(th), np.sin(th); sh = np.stack([np.sign(cs) * abs(cs) ** (2 / w) * a * .985, np.sign(sn) * abs(sn) ** (2 / w) * b * 1.01], 1); P = np.stack([R * sh[:, 0], R * sh[:, 1], z * np.ones_like(th)], -1); P[..., 2] += .012 * np.sin(th * 2 + 1) * ss(.09, .16, z); M4 = TR(.006, .004, .088) @ RY(-6) @ RX(-7); uv = np.stack(np.broadcast_arrays(np.linspace(0, 1.2, 97), z + 0.0), -1); g.grid(ap(M4, P[:-1]), 0, True, uv[:-1])
            for z_, r_, m in ((.030, .0105, 1), (.012, .0022, 2), (.049, .0022, 2)): t = np.linspace(0, 2 * np.pi, 97); q = np.concatenate([sh, sh[:1]]) * 1.047; Q = np.concatenate([q, np.full((97, 1), z_)], 1); g.grid(ap(M4, ribbon(Q, np.concatenate([q, 0 * q[:, :1]], 1), r_, .0024, 8, False)), m, True)
            s.add(g.make(s.name + "_hat", [m_cloth("plain", C("#f6f2ea"), C("#f6f2ea"), hem=-1), plain("band", C("#f07f9f"), .5), plain("seam", C("#d9a7b0"), .7)], s.head))
        if "apron" in e:  # bib, straps, bow at the back, a pocket with a scoop in it
            g = Geo(); H = d["th"]; w = d["a"][1] * .60; o = rounded([(-w * .74, H * .80), (w * .74, H * .80), (w * .92, H * .45), (w * 1.12, .03), (-w * 1.12, .03), (-w * .92, H * .45)], 72, 2); F.patch(g, o, .0095, 0, rings=(.02, .3, .6, .85, .97, 1, 1), prof=(1, 1, 1, 1, .9, .5, -.6)); F.line(g, o, .0034, 1, .0092, True); F.stitches(g, (o - o.mean(0)) * .955 + o.mean(0), 1, .0104, True)
            for sd in (-1, 1): F.line(g, resample([(sd * w * .70, H * .78), (sd * w * .62, H * .88), (sd * d["neck"] * 1.55, H - .004)], 14), .0085, 1, .0095, h=.0022); F.patch(g, disc(sd * w * .68, H * .775, .0095), .0145, 2)
            t = np.linspace(-1, 1, 90) * np.pi; hw, hd = s.width(.035) * 1.02, s.depth(.035); n = 3.4; cs, sn = np.cos(t - np.pi / 2), np.sin(t - np.pi / 2); P = np.stack([np.sign(cs) * abs(cs) ** (2 / n) * hw, np.sign(sn) * abs(sn) ** (2 / n) * np.where(sn < 0, hd, d["b"][0]) * 1.0, .035 + 0 * t], 1); U = nrm(P * V(1, 1, 0)); g.grid(ribbon(P + U * .010, U, .0135, .0036, 8, False), 1, True)
            z0, pw, ph = H * .34, .056, .040; o = rounded([(-pw, z0 + ph), (pw, z0 + ph), (pw * .95, z0 - ph), (-pw * .95, z0 - ph)], 60, 2); F.patch(g, o, .0145, 0); F.stitches(g, (o - (0, z0)) * .92 + (0, z0), 1, .0150, True); F.line(g, [(-pw, z0 + ph * .93), (pw, z0 + ph * .93)], .0045, 1, .0148, h=.002)
            P = F(np.linspace(.020, .032, 8), np.linspace(z0 + .02, z0 + .085, 8), .012); g.grid(ribbon(P, V(0, -1, 0) + 0 * P, .0062, None, 10), 3, True); g.grid(ball_grid(P[-1] + V(.002, 0, .008), .0165, 11, 16), 3, True)
            for sd in (-1, 1): q = np.linspace(0, 2 * np.pi, 30); P = V(0, d["b"][0] + .016, .036) + np.stack([sd * .052 * (1 - np.cos(q)) * .6, .010 * np.sin(q * .5), .026 * np.sin(q) + .004], 1); g.grid(ribbon(P, V(0, 1, 0) + 0 * P, .009, .0022, 8, False), 1, True); q = np.linspace(0, 1, 14); P = V(0, d["b"][0] + .018, .034) + np.stack([sd * .045 * q, .012 * q, -.12 * q], 1); g.grid(ribbon(P, V(0, 1, 0) + 0 * P, .010, .002, 8), 1, True)
            s.add(g.make(s.name + "_apron_bib", [s.m["apron"], s.m["trim"], s.m["button"], plain("scoop", (.75, .74, .72), .18, 1.0)], s.torso))
        if s.top["kind"] == "robe":  # belt with a knot
            g = Geo(); t = np.linspace(-1, 1, 90) * np.pi; hw, hd = s.width(.03) * 1.035, s.depth(.03) * 1.03; n = 3.5; cs, sn = np.cos(t - np.pi / 2), np.sin(t - np.pi / 2); P = np.stack([np.sign(cs) * abs(cs) ** (2 / n) * hw, np.sign(sn) * abs(sn) ** (2 / n) * np.where(sn < 0, hd, d["b"][0] * 1.03), .030 + .004 * np.sin(t * 3)], 1); U = nrm(P * V(1, 1, 0)); g.grid(ribbon(P + U * .005, U, .019, .0065, 10, False), 0, True); y = -hd - .008
            [g.grid(P * 1.0 + V(.012, y, .03), 0) for P in rbox((.021, .013, .019), .012, 7)]
            for sd, L in ((-1, .17), (1, .21)): q = np.linspace(0, 1, 18); P = V(.012, y - .008, .024) + np.stack([sd * (.010 + .034 * q ** .7), -.012 * np.sin(q * 3), -L * q], 1); g.grid(ribbon(P, V(0, -1, 0) + 0 * P, .0145 + .003 * q, .004, 8), 0, True)
            F.line(g, resample([(.004, d["th"] - .012 - .20 * d["th"] / .315), (.010, .05)], 10), .004, 0, .003); s.add(g.make(s.name + "_belt", [s.m["trim"]], s.torso))
        if "mask" in e:  # sleep mask pushed up on the forehead
            g = Geo(); z0 = .118 * k; o = np.concatenate([[(x, z0 + .031 - .004 * math.cos(x * 60)) for x in np.linspace(-.098, .098, 24)], [(x, z0 - .034 + .020 * math.exp(-(x / .022) ** 2)) for x in np.linspace(.098, -.098, 24)]]); o = rounded(o, 90, 2); S.patch(g, o, .016, 0, rings=(.02, .4, .75, .93, .99, 1, 1)); S.line(g, o, .0036, 1, .010, True)
            for sd in (-1, 1): q = np.linspace(-1, 1, 14); x = sd * .048 + .026 * q; S.line(g, np.stack([x, z0 - .002 - .013 * (1 - q ** 2)], 1), .0026, 1, .0170); [S.line(g, resample([(sd * .048 + .026 * j, z0 - .002 - .013 * (1 - j ** 2)), (sd * .048 + .034 * j, z0 - .012 - .013 * (1 - j ** 2))], 5), .0018, 1, .0170) for j in (-.7, 0, .7)]
            ph = np.linspace(38, 322, 60); P = s.surf(direction(np.interp(ph, [38, 90, 270, 322], [57, 68, 68, 57]), ph)); g.grid(ribbon(P + nrm(P) * .006, P, .011, .003, 8), 0, True); s.add(g.make(s.name + "_mask", [m_cloth("plain", C(e["mask"]), C(e["mask"]), hem=-1), plain("mask_trim", C("#f1d9a0"), .5)], s.head))
        if "phones" in e:  # big soft headphones round the neck
            g = Geo(); H = d["th"]; t = np.linspace(-.80, .80, 40) * np.pi; P = np.stack([np.sin(t) * .098, .030 + np.cos(t) * .078, H + .022 + .018 * np.cos(t)], 1); g.grid(ribbon(P, np.stack([np.sin(t), np.cos(t), 0 * t], 1), .010, .006, 10), 0, True)
            for sd in (-1, 1): o = V(sd * .066, -.066, H - .004); ax = nrm(V(sd * .35, -.55, .55)); u = nrm(np.cross(ax, V(0, 0, 1))); w = np.cross(ax, u); q = np.linspace(0, 2 * np.pi, 33)[:-1]; ci = np.cos(q)[:, None] * u + np.sin(q)[:, None] * w * 1.15; [g.grid(np.stack([o + ax * h + ci * r_ for r_, h in pp]), m, True) for m, pp in ((1, ((.03, -.018), (.036, -.014), (.038, -.004), (.034, .002))), (0, ((.036, 0), (.037, .008), (.032, .014), (.012, .016), (.001, .016))))]
            s.add(g.make(s.name + "_phones", [plain("phones", C(e["phones"]), .28), plain("cushion", C("#2a2430"), .6)], s.torso))
        if "ribbons" in e:
            g = Geo()
            for sd in (-1, 1):
                o = s.surf(direction(84, sd * 95)) + V(sd * .030, -.012, .012); g.grid(ball_grid(o, .012, 9, 12), 0, True)
                for q in (-1, 1): t = np.linspace(0, 1, 16); P = o + np.stack([sd * .010 * t, q * .040 * t, .030 * t * (1 - .2 * t)], 1); g.grid(ribbon(P, V(sd, 0, .2) + 0 * P, .020 * np.sin(np.pi * np.clip(t * .85 + .1, 0, 1)) ** .7, .005, 10), 0, True)
            s.add(g.make(s.name + "_ribbons", [m_cloth("dots", C(e["ribbons"]), (1, .95, .9), period=.012, hem=-1)], s.head))
        if "headband" in e: g = Geo(); ph = np.linspace(-112, 112, 80); al = np.interp(np.abs(ph), [0, 50, 112], [47, 60, 88]); P = s.surf(direction(al, ph)); U = nrm(P / V(a, b, c) ** 2); g.grid(ribbon(P + U * (.018 + .004 * np.sin(ph * .4)[:, None]), U, .019, .012, 12), 0, True, np.stack(np.meshgrid(np.linspace(0, .08, 13), np.linspace(0, .5, 80)), -1)); [g.grid(ribbon(s.surf(direction(50, 14)) + V(.004, -.02, .012) + np.linspace(0, 1, 12)[:, None] * V(q * .034, -.006, .040), V(0, -1, .2) + np.zeros((12, 3)), .015 * np.sin(np.linspace(.4, 2.8, 12)), .006, 10), 0, True) for q in (-1, 1)]; s.add(g.make(s.name + "_band", [m_cloth("dots", C(e["headband"]), (1, .93, .8), period=.018, hem=-1)], s.head))
        if "nightcap" in e:
            g = Geo(); q = np.linspace(0, 1, 40); x = .02 + .150 * q ** 1.5; P = np.stack([x + .035 * np.sin(q * 3), .01 + .05 * q, .100 + .150 * np.sin(q * 2.35) * (1 - .25 * q)], 1); T = nrm(np.gradient(P, axis=0)); T[0] = (0, 0, 1); T[:8] = nrm(lerp(V(0, 0, 1), T[:8], np.linspace(0, 1, 8)[:, None])); u = nrm(np.cross(T, V(0, 1, 0))); w = np.cross(u, T); th = np.linspace(0, 2 * np.pi, 49)[:-1]; R = np.interp(q, [0, .12, .5, 1], [1.05, 1.02, .52, .10])[:, None]; cs, sn = np.cos(th), np.sin(th); sq = lambda v_: np.sign(v_) * np.abs(v_) ** .76; rr = 1 + .02 * np.sin(q * 60)[:, None] * ss(.15, .5, q)[:, None]
            G = P[:, None] + (R * rr * sq(cs) * a)[..., None] * u[:, None] + (R * rr * sq(sn) * b)[..., None] * w[:, None]; G[0] -= V(.02, 0, 0) * 1; uv = np.stack(np.broadcast_arrays(np.linspace(0, .5, 49), q[:, None] * .4), -1); uv = uv[..., ::-1]; g.grid(G, 0, True, uv); t = np.linspace(0, 2 * np.pi, 60); Q = np.stack([sq(np.cos(t)) * a * 1.05, .008 + sq(np.sin(t)) * b * 1.05, .098 + 0 * t], 1); g.grid(ribbon(Q, Q * V(1, 1, 0), .021, .013, 12, False), 1, True, np.stack(np.meshgrid(np.linspace(0, .08, 13), np.linspace(0, 1.2, 60)), -1)); r = s.rng
            [g.grid(ball_grid(P[-1] + nrm(r.normal(size=3)) * .017, .013, 6, 9), 1, True) for _ in range(26)]; s.add(g.make(s.name + "_nightcap", [m_cloth("stripes", C(e["nightcap"][0]), C(e["nightcap"][1]), period=.045, hem=-1), m_cloth("knit", C(e["nightcap"][1]), hem=-1)], s.head))
        if "plaster" in e:  # a sticking plaster on the forehead side
            g = Geo(); a0 = math.radians(24); R = lambda p, o: [(o[0] + x * math.cos(a0) - y * math.sin(a0), o[1] + x * math.sin(a0) + y * math.cos(a0)) for x, y in p]; o = e["plaster"]; S.patch(g, rounded(R([(-.019, -.0068), (.019, -.0068), (.019, .0068), (-.019, .0068)], o), 40, 2), .0016, 0); S.patch(g, rounded(R([(-.0068, -.0058), (.0068, -.0058), (.0068, .0058), (-.0068, .0058)], o), 24, 1), .0024, 1); [S.patch(g, disc(*R([(x, y)], o)[0], .0009, n=7), .0019, 2, rings=(.02, .7, 1), prof=(1, 1, .6)) for x in (-.015, -.011, .011, .015) for y in (-.003, .003)]
            s.add(g.make(s.name + "_plaster", [plain("plaster", C("#e79a6b"), .55), plain("plaster2", C("#f3c49c"), .7), plain("plaster3", C("#a8643f"), .7)], s.head))

    # ============================================================ posing
    DEF = dict(pos=(0, 0, 0), turn=0., hip=(0, 0, 0), lean=0., side=0., twist=0., breath=0., head_turn=0., head_nod=0., head_tilt=0., arm_l=dict(swing=5, out=11, elbow=16), arm_r=dict(swing=5, out=11, elbow=16), hand_l=None, hand_r=None, fingers_l="relax", fingers_r="relax", foot_l=None, foot_r=None, leg_l=None, leg_r=None, face=None, mouth=None, blink=0., blink_l=0., blink_r=0., look=(0, 0), look_at=None, brow=0., brow_angle=0., pillow_l=True, pillow_r=True, hold=None)
    def stand(s, side, pos=(0, 0, 0), turn=0.):
        """where a foot is when the person just stands"""
        sd = 1 if side == "l" else -1; p = ap(TR(pos) @ RZ(turn), (sd * s.d["hipw"] * 1.72, -.055 * s.d["foot"], 0)); return dict(at=tuple(p), yaw=turn + sd * 9, lift=0., pitch=0., load=1.)
    def set(s, *dicts, **kw):
        c = {**s.DEF, "pillow_l": s.extras.get("pillow_l", True), "pillow_r": s.extras.get("pillow_r", True)}
        for q in (*dicts, kw):
            bad = set(q) - set(s.DEF)
            if bad: raise KeyError(f"{s.name}: no such control: {', '.join(bad)}")
            c.update(q)
            for x in "lr":  # a new arm replaces an older hand target and the other way round
                if q.get("arm_" + x): c["hand_" + x] = q.get("hand_" + x)
        s.c = c; d = s.d; RM = TR(c["pos"]) @ RZ(c["turn"]); RI = np.linalg.inv(RM); s.M = dict(world=RM); s.root.matrix_basis = Matrix(RM.tolist()); loc = lambda o, m: setattr(o, "matrix_basis", Matrix(m.tolist()))
        # feet first: they are nailed to the ground, the hips go where the legs let them
        an, top = {}, 9.; k = d["foot"]; ball = V(0, -.055 * k, -.068 * k); pl = {x: bool(c["pillow_" + x]) for x in "lr"}; hx, hy, hz = c["hip"]; base = s.leg * .992 + s.ank + (s._solez(1) if pl["l"] or pl["r"] else 0) + hz
        for sd, x in ((1, "l"), (-1, "r")):
            if c["leg_" + x]: continue
            f = {**dict(yaw=c["turn"], lift=0., pitch=0., load=1.), **(c["foot_" + x] or s.stand(x, c["pos"], c["turn"]))}; Rf = RZ(f["yaw"] - c["turn"]) @ RX(f["pitch"]); so = s._solez(f["load"]) if pl[x] else 0.; g = ap(RI, f["at"]); A = g + V(0, 0, so + f["lift"]) - dr(Rf, ball); an[x] = (A, Rf, f, g); h = V(sd * d["hipw"] + hx, hy, 0); reach = (s.leg * .998) ** 2 - np.sum((A - h)[:2] ** 2); top = min(top, A[2] + math.sqrt(max(reach, .02 * s.leg ** 2)) + 3 * f["lift"])
        PL = V(hx, hy, min(base, top)); s.hipz = PL[2]; legs = []
        for sd, x in ((1, "l"), (-1, "r")):
            H = PL + V(sd * d["hipw"], 0, 0)
            if c["leg_" + x]:
                q = {**dict(swing=0, out=2, knee=5, pitch=0), **c["leg_" + x]}; m = RY(-sd * q["out"]) @ RX(-q["swing"]); E = H + dr(m, (0, 0, -d["leg"][0])); m2 = m @ RX(q["knee"]); A = E + dr(m2, (0, 0, -d["leg"][1])); Rf = m2 @ RX(q["pitch"]); an[x] = (A, Rf, dict(lift=1, load=0, yaw=0, pitch=q["pitch"]), None); B = dr(m, (-1, 0, 0))
            else:
                A, Rf = an[x][:2]; ax = A - H; D = np.linalg.norm(ax)
                if D > s.leg and an[x][2]["lift"] > 0: A = H + ax / D * s.leg; an[x] = (A, Rf, *an[x][2:]); D = s.leg
                E, B = s._ik(H, A, *d["leg"], V(math.sin(math.radians((an[x][2]["yaw"] - c["turn"]) * .8)) + sd * .10, -1, 0))
            legs.append((H, E, A)); s._bend(s.T["leg_" + x], H + V(0, 0, .015), E, A + nrm(E - A) * .012 * k, B); FM = TR(A) @ Rf; loc(s.foot[x], FM); f = an[x][2]; s.pil[x].hide_render = s.str[x].hide_render = not pl[x] or not getattr(s, "visible", True); s.loose[x].hide_render = pl[x] or not s.extras.get("loose_string") or not getattr(s, "visible", True)
            loc(s.loose[x], FM)
            if pl[x]:
                w = min(1., max(0., f["lift"] / .05)); heel = max(0., math.tan(math.radians(f["pitch"]))) * (1 - w); so = s._solez(f["load"]); a, b, st = s._pillow(sd, f["load"], heel); move(s.pil[x], a, b, st[0]); move(s.str[x], *st[1:]); q = FM @ TR(ball); q = TR(q[:3, 3]) @ (Rf if an[x][3] is None else RZ(f["yaw"] - c["turn"]) @ RX(f["pitch"] * w)) @ TR(0, .030 * k, -so); loc(s.pil[x], q); loc(s.str[x], q)
        loc(s.pelvis, TR(PL) @ RZ(c["twist"] * .3) @ RX(c["lean"] * .35) @ RY(c["side"] * .35))
        CM = TR(PL) @ RZ(c["twist"]) @ RX(c["lean"]) @ RY(c["side"]); br = c["breath"]; loc(s.torso, CM @ np.diag([1 + .010 * br, 1 + .028 * br, 1 + .012 * br, 1])); HM = CM @ TR(0, 0, d["th"] + .004 * br) @ RZ(c["head_turn"]) @ RX(c["head_nod"]) @ RY(c["head_tilt"]) @ TR(0, -.006, s.headz); loc(s.head, HM); s.M.update(body=RM, chest=RM @ CM, head=RM @ HM); s.M["foot_l"], s.M["foot_r"] = (RM @ TR(an[x][0]) @ an[x][1] for x in "lr")
        CI = np.linalg.inv(CM); P = s.hem0.copy()  # a raised knee lifts the hem of the shirt instead of coming through it
        for H, E, _ in legs:
            H, E = ap(CI, H), ap(CI, E); ax = E - H; u = np.clip((P - H) @ ax / (ax @ ax), 0, 1)[:, None]; q = P - (H + ax * u); D = np.linalg.norm(q, axis=1, keepdims=True); r = d["legr"][0] * 1.16 + .006 + s.hemo[:, None]; P = P + q / np.maximum(D, 1e-4) * np.maximum(0, r - D) * ss(.075, .02, s.hem0[:, 2:]) * (P[:, 1:2] < .02)
        s.co0[s.hemi] = P; move(s.torso, s.co0)
        for q in s.sk: s._pose_skirt(q, PL, CM, legs)
        if c["hold"]: o, p = c["hold"]; BM = s.M["chest"] @ TR(p); o.matrix_world = Matrix((BM @ RY(-14) @ RX(-16)).tolist())
        # arms
        L1, L2 = d["arm"]; hk = d["hand"]
        for sd, x in ((1, "l"), (-1, "r")):
            A = ap(CM, (sd * (s.width(d["th"] - d["armr"][0] * 1.5) - d["armr"][0] * .02), .002, d["th"] - d["armr"][0] * 1.38 + .004 * br)); t = c["hand_" + x]
            if t is None:
                q = {**dict(swing=0, out=8, elbow=10, twist=0, wrist=0), **c["arm_" + x]}; m = CM @ RY(-sd * q["out"]) @ RX(-q["swing"]) @ RZ(sd * q["twist"]); E = A + dr(m, (0, 0, -L1)); m2 = m @ RX(-q["elbow"]); W = E + dr(m2, (0, 0, -L2)); f = dr(m2 @ RX(-q["wrist"]), (0, 0, -1)); B = dr(m, (1, 0, 0)); p = -sd * B
            else:
                sp = t.get("space", "body"); m = {"world": RI, "body": np.eye(4), "chest": CM, "head": HM}[sp]; T = ap(m, t["at"]); pole = dr(CM, t.get("pole", (sd * .55, .55, -.75)))
                if "f" in t:
                    f = nrm(dr(m, t["f"])); p = dr(m, t.get("p", (-sd, 0, 0))); p = nrm(p - f * (p @ f)); R = s._handrot(sd, f, p); T = T - R @ (V(0, -.0205, -.094) if t.get("point") == "tip" else V(0, 0, -.034)) * hk; D = T - A; n = np.linalg.norm(D); T = A + D / n * min(n, (L1 + L2) * .999); E, B = s._ik(A, T, L1, L2, pole); W = T
                else: E, B = s._ik(A, T, L1, L2 + .034 * hk, pole); f = nrm(T - E); W = E + f * L2; p = -sd * B; p = nrm(p - f * (p @ f))
            s._bend(s.T["arm_" + x], A, E, W, B); m = np.eye(4); m[:3, :3] = s._handrot(sd, f, p); m[:3, 3] = W; loc(s.hand[x], m); s.M["hand_" + x] = RM @ m; cu = c["fingers_" + x]; cu = FINGERS[cu] if isinstance(cu, str) else tuple(cu)
            if tuple(s.hand[x]["c"]) != cu: move(s.hand[x], *s._handmesh(sd, cu)); s.hand[x]["c"] = cu
        # face
        f = face(c["face"] or s.home)
        if c["mouth"]: q = face(c["mouth"]); f.update({k_: q[k_] for k_ in _MK})
        f["bh"] += c["brow"]; f["ba"] += c["brow_angle"]; gz = [tuple(c["look"])] * 2
        if c["look_at"] is not None:
            p = ap(np.linalg.inv(s.M["head"]), c["look_at"]); gz = []
            for sd in (1, -1): v = p - V(sd * s.eye["x"] * s.k, -d["head"][1], s.eye["z"] * s.k); v[1] = min(v[1], -.05); q = V(v[0], v[2]) / -v[1] / .62; n = np.linalg.norm(q); gz.append(tuple(q / max(n, 1e-6) * math.tanh(n)))
        P, uv, lo, au, _ = s._facemesh(f, gz, [max(c["blink"], c["blink_l"]), max(c["blink"], c["blink_r"])]); move(s.fo, *P); u = s.fo.data.uv_layers
        for n_, q in (("UVMap", uv), ("loc", lo), ("aux", au)): u[n_].data.foreach_set("uv", q[s.li].astype("f4").ravel())
        return s
    @staticmethod
    def _handrot(sd, f, p): X, Z = -sd * p, -f; return np.stack([X, np.cross(Z, X), Z], 1)
    @staticmethod
    def _ik(A, T, l1, l2, pole):
        D = T - A; n = max(np.linalg.norm(D), 1e-5); ax = D / n; m = min(max(n, abs(l1 - l2) + .02), 1e9); pe = pole - ax * (pole @ ax); pe = nrm(pe)
        if m >= l1 + l2: return A + D * l1 / (l1 + l2), np.cross(ax, pe)
        q = (l1 ** 2 - l2 ** 2 + m ** 2) / (2 * m); return A + ax * q + pe * math.sqrt(max(l1 ** 2 - q ** 2, 0)), np.cross(ax, pe)

    # ============================================================ helpers: each returns controls for set()
    GAIT = dict(  # step in leg lengths; w = part of a step the foot waits (minus: both feet leave the ground); lift; heel at push off, landing, standing; bob; width; lean
        walk=dict(step=1.10, w=.13, lift=.055, off=30, on=-12, rest=0, bob=.012, width=.95, lean=2, sway=.35),
        tiptoe=dict(step=.92, w=.16, lift=.125, off=34, on=26, rest=13, bob=.020, width=.72, lean=9, sway=.55),
        run=dict(step=2.05, w=-.30, lift=.115, off=40, on=-8, rest=0, bob=.045, width=.60, lean=25, sway=.12),
        push=dict(step=.80, w=.17, lift=.040, off=38, on=4, rest=6, bob=.008, width=1.05, lean=30, sway=.30),
        carry=dict(step=.62, w=.18, lift=.045, off=20, on=-4, rest=0, bob=.014, width=1.30, lean=-5, sway=.60))
    def _path(s, path):
        p = np.asarray(path, float)[:, :2]; p = resample(rounded(p, 200, 3, False) if len(p) > 2 else p, 200); D = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); return p, D
    def steps(s, t0, t1, path, style="walk", step=None):
        """the seconds at which a foot lands (for sounds): [(second, "l"/"r", (x, y))]"""
        g = s.GAIT[style]; p, D = s._path(path); n = max(2, round(D[-1] / ((step or g["step"] * s.leg))) + 1); return [(t0 + (t1 - t0) * min(n, k - g["w"]) / n, "l" if k % 2 else "r", tuple(np.interp(min(1, k / (n - 1)) * D[-1], D, p[:, i]) for i in (0, 1))) for k in range(1, n + 1)]
    def walk(s, t, t0, t1, path, style="walk", step=None, ground=None, backwards=False):
        """goes along path [(x,y), ...] from second t0 to t1, starting and ending in a normal stance. Every foot stands on one spot of the world until it is lifted. ground(x, y) -> height, for the breathing road"""
        g = s.GAIT[style]; p, D = s._path(path); L = D[-1]; gz = ground or (lambda x, y: 0.0); n = max(2, round(L / (step or g["step"] * s.leg)) + 1); st = L / (n - 1); dt = (t1 - t0) / n; ph = n * min(1., max(0., (t - t0) / (t1 - t0))); w = g["w"]
        at = lambda q: V(*(np.interp(q, D, p[:, i]) for i in (0, 1)))
        def yaw(q): e = min(.06 + .15 * s.leg, L / 2); q = min(max(q, e), L - e); v = at(q + e) - at(q - e); return math.degrees(math.atan2(v[0], -v[1])) + (180 if backwards else 0)
        kx = np.concatenate([[-9, .5], np.arange(1, n) + .5, [n + 9]]); ky = np.concatenate([[0, 0], st * np.arange(1, n), [L]]); q = float(np.mean(np.interp(ph + np.linspace(-.45, .45, 15), kx, ky))); pos = at(q); Y0 = yaw(q); env = smooth(min(ph, n - ph) / .9); out = {}
        def plant(k, x):
            sd = 1 if x == "l" else -1; u = min(L, max(0, k) * st); y = yaw(u); wd = 1.72 if k <= 0 or k >= n - 1 else g["width"]; xy = at(u) + (RZ(y) @ V(sd * s.d["hipw"] * wd, -.055 * s.d["foot"], 0, 1))[:2]; return V(*xy, gz(*xy)), y + sd * 9 * (1 if k <= 0 or k >= n - 1 else .5)
        for x, par in (("l", 1), ("r", 0)):
            ks = [k for k in range(1, n + 1) if k % 2 == par]; a = {k: max(0., k - 1 + w) for k in ks}; b = {k: min(float(n), k - w) for k in ks}; cur = max([k for k in ks if ph >= b[k]], default=par - 2); nxt = next((k for k in ks if k > cur), None); at0, y0 = plant(cur, x); since = (ph - b[cur]) * dt if cur > 0 else 9.
            rest = g["rest"] * (1 if nxt else 0 if cur >= n else 1) * env; ld = 1 - math.exp(-since * 17) * math.cos(since * 24); pi = lerp(g["on"], rest, smooth(since / .16)) if cur > 0 else rest
            if nxt is None or ph <= a[nxt]:
                if nxt: u = smooth((ph - a[nxt] + .42) / .42) if a[nxt] > 0 else 0.; pi = lerp(pi, g["off"], u); ld = lerp(ld, .55, u)
                out["foot_" + x] = dict(at=tuple(at0), yaw=y0, lift=0., pitch=pi, load=min(1.12, ld))
            else:
                u = (ph - a[nxt]) / (b[nxt] - a[nxt]); at1, y1 = plant(nxt, x); e = u * u * (3 - 2 * u); lf = g["lift"] * s.leg / .33 * (math.sin(math.pi * u ** .85) ** 1.25); o0 = g["off"] if a[nxt] > 0 else 0.
                out["foot_" + x] = dict(at=tuple(lerp(at0, at1, e)), yaw=lerp(y0, y1, e), lift=lf, pitch=lerp(o0, g["on"], ss(0, 1, u)) + (8 * math.sin(math.pi * u) if style == "run" else 0), load=.55 * (1 - ss(0, .3, u)) if a[nxt] > 0 else 1 - ss(0, .3, u))
        r = s.leg / .33; wv = math.sin(math.pi * (ph - 0.0)); c2 = math.cos(2 * math.pi * ph); up = g["bob"] * r * (c2 if style == "run" else -c2) * env; sw = wv * env  # sw > 0: the right foot carries... then the left
        out.update(pos=(*pos, gz(*pos)), turn=Y0, hip=(-g["sway"] * s.d["hipw"] * sw, 0, up - (.055 * r * env if style in ("tiptoe", "push") else .030 * r * env if style == "run" else .012 * r * env)), lean=g["lean"] * env, side=0., twist=0.)
        sg = math.cos(math.pi * ph) * env  # +1 when the left foot is behind and about to swing
        if style == "run": out.update(arm_l=dict(swing=lerp(5, 8 + 58 * sg, env), out=lerp(11, 17, env), elbow=lerp(16, 92, env)), arm_r=dict(swing=lerp(5, 8 - 58 * sg, env), out=lerp(11, 17, env), elbow=lerp(16, 92, env)), twist=-11 * sg, head_nod=-10 * env, fingers_l="fist", fingers_r="fist", head_turn=8 * sg)
        elif style == "tiptoe": out.update(arm_l=dict(swing=lerp(5, 26 + 9 * sg, env), out=lerp(11, 27, env), elbow=lerp(16, 98 - 6 * c2, env), wrist=-34 * env), arm_r=dict(swing=lerp(5, 26 - 9 * sg, env), out=lerp(11, 27, env), elbow=lerp(16, 98 - 6 * c2, env), wrist=-34 * env), fingers_l=tuple(lerp(a, b, env) for a, b in zip(FINGERS["relax"], FINGERS["droop"])), fingers_r=tuple(lerp(a, b, env) for a, b in zip(FINGERS["relax"], FINGERS["droop"])), twist=-5 * sg, side=3.5 * sw, head_nod=-4 * env, head_tilt=-3 * sw)
        else: out.update(arm_l=dict(swing=5 + 24 * sg, out=11, elbow=16 + 10 * env), arm_r=dict(swing=5 - 24 * sg, out=11, elbow=16 + 10 * env), twist=-5 * sg, side=2 * sw)
        return out
    def tiptoe(s, t, t0, t1, path, **k): return s.walk(t, t0, t1, path, "tiptoe", **k)
    def run(s, t, t0, t1, path, **k): return s.walk(t, t0, t1, path, "run", **k)
    def push(s, t, t0, t1, path, height=None, reach=None, wide=None, **k):
        """walks bent forward with both hands flat on something that moves along with the person. The hands are at `reach` in front of pos, `height` above it"""
        o = s.walk(t, t0, t1, path, "push", **k); o["lean"] = 34.; big = s.d["th"] / .315; o["head_nod"] = -24.; o["hip"] = (o["hip"][0], .02 * big, -.10 * s.leg / .33); h, r, w = height or s.leg + .17 * big, reach or .33 * big, wide or .115 * big
        for sd, x in ((1, "l"), (-1, "r")): o["hand_" + x] = dict(at=(sd * w, -r, h), space="body", f=(-sd * .12, -.25, 1), p=(0, -1, -.1), pole=(sd * .8, .2, -.6)); o["fingers_" + x] = "open"
        return o
    def carry(s, ball=None, r=None, height=None, tight=1.0):
        """both arms around a ball in front of the belly; the ball goes where the chest goes"""
        r = r or (ball.get("r", .108) if ball else .108); H = s.d["th"]; z = height if height is not None else H * .40; p = V(0, -float(s.depth(z)) - r - .012, z); o = {}
        for sd, x in ((1, "l"), (-1, "r")): u = nrm(V(sd * .74, -.34, -.58)); o["hand_" + x] = dict(at=tuple(p + u * (r + .0175 * s.d["hand"])), space="chest", f=(-sd * .55, -.80, -.10), p=tuple(-u), pole=(sd * .85, .55, -.45)); o["fingers_" + x] = (.17, .19, .05)
        if ball: o["hold"] = (ball, tuple(p))
        return o
    def wave(s, t, side="r", speed=1.6, size=1.0):
        """a wave with a loose wrist"""
        sd = 1 if side == "l" else -1; big = s.d["arm"][0] / .15; a = math.sin(t * speed * 2 * math.pi); b = math.sin(t * speed * 2 * math.pi - .7); H = s.d["th"]; x = s.d["a"][2] + .150 * big
        return {"hand_" + side: dict(at=(sd * (x + .045 * big * a * size), -.085 * big, H + .165 * big + .012 * abs(a)), space="chest", f=(sd * (.10 + .42 * b * size), -.08, 1), p=(0, -1, 0), pole=(sd * 1, .1, -.8)), "fingers_" + side: "open"}
    def shh(s, side="r", k=1.0):
        """one finger on the lips"""
        sd = 1 if side == "l" else -1; p = s.S(sd * .002, -.103 * s.k, .013 * s.d["hand"]); return {"hand_" + side: dict(at=(float(p[0]), float(p[1]) - .10 * (1 - k), float(p[2]) + .016 - .10 * (1 - k)), space="head", f=(-sd * .16, .02, 1), p=(-sd, .10, 0), pole=(sd * .9, -.1, -.8), point="tip"), "fingers_" + side: "point"}
    def idle(s, t, amount=1.0):
        """breathing, small shifts of weight, blinking: nobody is ever frozen"""
        q = t * 2 * math.pi + s.seed * 1.7; return dict(breath=amount * (.5 + .5 * math.sin(q * .27)), hip=(amount * .007 * math.sin(q * .11), 0, -.004), side=amount * .8 * math.sin(q * .11 + .4), head_tilt=amount * 1.8 * math.sin(q * .083), head_turn=amount * 2.2 * math.sin(q * .061 + 1), blink=blinks(t, s.seed))
    def speak(s, t, line, mood="whisper"):
        """line = one of spoken_lines in timing.json: the mouth for second t"""
        ks = line["mouth"]; m = face(mood); q = ks[0][1]
        for i, (a, x) in enumerate(ks):
            if t >= a: m = face((ks[i - 1][1] if i else mood, x, smooth((t - a) / .07)))
        return dict(face=mood, mouth=m) if ks[0][0] <= t <= ks[-1][0] + .1 else dict(face=mood)

# ============================================================ the cast
def milo(missing=None):
    """missing="r": he has lost the right pillow, only the string is left"""
    return Person("MILO", "child", skin="#efb592", iris="#8a5220", hair=("messy", "#4c2a17"), pillow="#f7f3ea", socks="#e8a92e", sock2="#f5ead2", freckles=True, seed=3,
                  extras=dict(gap=1, plaster=(-.128, .052), loose_string=True, **({"pillow_" + missing: False} if missing else {})))
def ice_cream_man():
    return Person("ICE_CREAM_MAN", "adult", skin="#f0b795", iris="#3f78a8", hair=("short", "#c98a45"), top=dict(kind="shirt", cloth=("plain", "#f5ecdc"), trim="#fbf5ea", buttons="#f07f9f"), trousers=("plain", "#5f7fa6"), pillow="#ffe3e6", shoes="#a8553c", seed=11, face="kind", nose=1.45, dims=dict(belly=.050),
                  eyes=dict(w=.040, h=.050, x=.076), brows=dict(r=.0088, z=.066), extras=dict(shoes=1, hat=1, apron=("#ef7d9b", "#fff3ea", "#d85c80"), moustache=1.25))
def mrs_olsen():
    return Person("MRS_OLSEN", "old", skin="#f1c3a8", iris="#5d86a0", hair=("bun", "#9a9aa2", .7), top=dict(kind="robe", cloth=("flowers", "#a78bd0", "#e9dcf7", "#f3cf6b", dict(period=.052)), trim="#d9c8f0", buttons="#f3cf6b", length=.86), trousers=("plain", "#e9e0f2"), pillow="#eee6fa", socks="#e58aa0", sock2="#f7e9ee", seed=21, face="smile", nose=1.1,
                  eyes=dict(w=.036, h=.043, x=.078, lash=1.15), brows=dict(r=.0052, z=.062, w=.030), extras=dict(glasses="#8c3f5e", rim=.055, chain=True))
def bruno():
    return Person("BRUNO", "big", skin="#e2a07c", iris="#4a7a4c", hair=("sides", "#b4501c"), top=dict(cloth=("check", "#d99a2b", "#8d4a22", "#f5e0a8", dict(period=.052)), trim="#f3dfb0", buttons="#6b3a22"), pillow="#e9dfc8", socks="#6c4a7e", sock2="#d9c3e2", seed=31, nose=1.7, eyes=dict(w=.034, h=.041, x=.070), brows=dict(r=.0115, z=.056, w=.038), extras=dict(beard=1, moustache=.85, mask="#3b4f8f"))
def ida():
    return Person("IDA", "slim", skin="#7a4526", blush="#a04a34", lips="#7a2a30", iris="#5a3214", hair=("afro", "#241612"), top=dict(cloth=("dots", "#ee6a4f", "#ffe3c2", dict(period=.030)), trim="#ffe9cf", buttons="#ffd9a0"), pillow="#ffe9d6", socks="#2f8f86", sock2="#bfe6da", seed=41, face="smile", eyes=dict(w=.040, h=.050, x=.075, lash=1.45), brows=dict(r=.0060, z=.068), extras=dict(headband="#f2b531"))
def june():
    return Person("JUNE", "small", skin="#f7c9ac", iris="#3f8a5a", hair=("pigtails", "#c8481c"), top=dict(kind="gown", cloth=("dots", "#f6cf4a", "#fff6dc", dict(period=.026)), trim="#fff4d6", buttons="#ef6f6c", length=.62), trousers=("plain", "#fff1cf"), pillow="#fdf3d2", socks="#ef6f6c", sock2="#fff0e6", freckles=True, seed=51, face="grin", eyes=dict(w=.044, h=.053, x=.076), brows=dict(r=.0055, z=.066, w=.028), extras=dict(gap=1, ribbons="#3f9fb8"))
def mr_park():
    return Person("MR_PARK", "old", skin="#e6bd94", iris="#3a2414", hair=("sides", "#d8d6d0"), top=dict(kind="robe", cloth=("plain", "#24386b"), trim="#b8424a", buttons="#e0b04a", length=.80), trousers=("stripes", "#dfe6ef", "#8fa5c4", "#5c7296", dict(period=.026)), pillow="#dde6f2", socks="#b8424a", sock2="#f0dcd0", seed=61, dims=dict(leg=(.245, .245), th=.42, a=(.142, .136, .136), b=(.096, .090, .086), belly=.004, head=(.182, .172, .198)), nose=1.35, ears=1.22, eyes=dict(w=.032, h=.034, x=.069, dome=.008), brows=dict(r=.0105, z=.052, w=.032), extras=dict(nightcap=("#24386b", "#e9e3d4"), moustache=.78))
def teo():
    return Person("TEO", "slim", skin="#b9794e", iris="#2f1c10", hair=("curtain", "#1b1a22"), top=dict(kind="hoodie", cloth=("plain", "#4d8f4f"), trim="#e9f0d8", buttons="#e9f0d8"), trousers=("check", "#39425c", "#6f7fa8", "#d8dcea", dict(period=.040)), pillow="#cfd8e6", socks="#f0f0ea", sock2="#d2503c", seed=71, face="sleepy", dims=dict(leg=(.270, .270), a=(.160, .152, .158), b=(.108, .104, .096)), eyes=dict(w=.040, h=.045, x=.074), brows=dict(r=.0082, z=.062, w=.034), extras=dict(phones="#e9573f"))
def mrs_abbott():
    return Person("MRS_ABBOTT", "adult", skin="#d99a78", lips="#a02a3c", iris="#4a5a2a", hair=("curlers", "#6b3a22"), top=dict(kind="robe", cloth=("flowers", "#2f8d7c", "#f7c6c0", "#fff0c0", dict(period=.060)), trim="#f4a3ae", buttons="#fff0c0", length=.74), trousers=("plain", "#f6d9d3"), pillow="#ffd9d6", socks="#f4a3ae", sock2="#fff0ec", seed=81, face="surprised", dims=dict(leg=(.215, .215), a=(.212, .206, .172), b=(.150, .146, .112), belly=.030, head=(.212, .188, .188)), nose=1.0, eyes=dict(w=.042, h=.049, x=.080, lash=1.6), brows=dict(r=.0048, z=.070, w=.032))
NEIGHBOURS = (bruno, ida, june, mr_park, teo, mrs_abbott)
def neighbours(): return [f() for f in NEIGHBOURS]

def bowling_ball(r=.108):
    """origin in the middle; the holes look towards -y and up a little. roll it with ball.rotation_euler"""
    H = [nrm(V(*p)) for p in ((-.115, -.90, .42), (.115, -.90, .42), (.0, -.985, .15))]; R = (.105, .105, .125); g = Geo()
    for D in cube_sphere(150):
        q = np.zeros(D.shape[:2]); c = np.zeros(D.shape[:2])
        for h, w in zip(H, R): a = np.arccos(np.clip(D @ h, -1, 1)); q = np.maximum(q, 1 - ss(w * .80, w * 1.06, a)); c = np.maximum(c, 1 - ss(w * .84, w * .96, a))
        g.grid(D * r * (1 - .30 * q)[..., None], 0, c=c)
    o = g.make("BOWLING_BALL", [m_ball()]); o["r"] = r; return o
