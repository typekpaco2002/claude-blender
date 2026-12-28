"""The street. `t = town.build()` builds everything once, `t.set(name=value, ...)` poses it for one frame. See Town.set for all controls.

World: x right, y along the road (away from the camera), z up, metres. The road is 6.4 wide (x -3.2..3.2) and runs from y=-24 to the gate of
number nine at y=14. The zebra crossing (mouth) is at y=0, the two manhole covers (eyes) at x=+-1.5, y=4.
Odd houses stand on the left, even ones on the right, nine closes the street. Milo lives in number 3 (left of the crossing)."""
import bpy, math, random, numpy as np
from mathutils import Vector, Matrix, Euler
import kit
from kit import link, mat, N, lerp

PI = math.pi
def ss(a, b, x): t = np.clip((np.asarray(x, "f8") - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def rgb(h): return tuple(((int(h[i:i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4 for i in (0, 2, 4))

# =====================================================================================================================
#  geometry: every part is (verts, faces, normals or None)
# =====================================================================================================================
def T(x=0, y=0, z=0, rx=0, ry=0, rz=0, s=1):
    s = (s, s, s) if isinstance(s, (int, float)) else s
    return np.array(Matrix.LocRotScale(Vector((x, y, z)), Euler((rx, ry, rz)), Vector(s)))

_TM = {}
def _tmpl(k):
    if k not in _TM:
        a = np.linspace(0, PI / 4, k); t = np.tan(np.concatenate([-a[::-1], a])); sg = np.repeat([-1.0, 1.0], k); m = 2 * k; D, S, F = [], [], []
        for ax in range(3):
            for s in (-1, 1):
                u, v = (ax + 1) % 3, (ax + 2) % 3; d = np.zeros((m, m, 3)); g = np.zeros((m, m, 3)); d[..., ax] = g[..., ax] = s
                d[..., u] = t[:, None]; d[..., v] = t[None]; g[..., u] = sg[:, None]; g[..., v] = sg[None]
                i, j = [q.ravel() for q in np.meshgrid(range(m - 1), range(m - 1), indexing="ij")]; o = len(D) * m * m
                q = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1], 1) + o
                D.append(d.reshape(-1, 3)); S.append(g.reshape(-1, 3)); F.append(q if s > 0 else q[:, ::-1])
        D = np.concatenate(D); D /= np.linalg.norm(D, axis=1)[:, None]; S = np.concatenate(S)
        _, ix, inv = np.unique(np.round(np.hstack([D, S]), 4), axis=0, return_index=True, return_inverse=True); _TM[k] = D[ix], S[ix], inv.ravel()[np.concatenate(F)]
    return _TM[k]

def rbox(x, y, z, r=0.02, k=2):
    """box with round edges, centred"""
    D, S, F = _tmpl(k); h = np.array([x, y, z]) / 2; r = min(r, *(h * 0.999)); return S * (h - r) + D * r, F, D

def sheet(P, closed=False):
    """grid of points (rows, cols, 3); the surface looks along cols x rows"""
    m, n = P.shape[:2]; i, j = [q.ravel() for q in np.meshgrid(range(m - 1), range(n if closed else n - 1), indexing="ij")]; k = (j + 1) % n
    return P.reshape(-1, 3), np.stack([i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j], 1), None

def lathe(prof, seg=24):
    a = np.arange(seg) * 2 * PI / seg; p = np.array(prof, "f8"); P = np.empty((len(p), seg, 3))
    P[..., 0] = np.maximum(p[:, 0:1], 1e-4) * np.cos(a); P[..., 1] = np.maximum(p[:, 0:1], 1e-4) * np.sin(a); P[..., 2] = p[:, 1:2]; return sheet(P, True)

def tube(pts, r, seg=8, caps=True):
    p = np.array(pts, "f8"); r = np.broadcast_to(np.asarray(r, "f8"), (len(p),)).copy()
    if caps:
        a, b = p[0] - p[1], p[-1] - p[-2]; a /= np.linalg.norm(a) + 1e-9; b /= np.linalg.norm(b) + 1e-9
        p = np.vstack([p[0] + a * r[0] * .75, p[0] + a * r[0] * .5, p, p[-1] + b * r[-1] * .5, p[-1] + b * r[-1] * .75]); r = np.concatenate([[1e-4, r[0] * .75], r, [r[-1] * .75, 1e-4]])
    t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; u = np.cross(t[0], (0, 0, 1) if abs(t[0][2]) < .9 else (1, 0, 0)); P = np.empty((len(p), seg, 3)); a = np.arange(seg) * 2 * PI / seg
    for i in range(len(p)):
        u = u - t[i] * (u @ t[i]); u /= np.linalg.norm(u) + 1e-9; v = np.cross(t[i], u); P[i] = p[i] + r[i] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
    return sheet(P, True)

def curve(pts, n=24):
    """smooth line through a few points"""
    p = np.array(pts, "f8"); p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); out = []
    for t in np.linspace(0, len(pts) - 1 - 1e-6, n):
        i = int(t); f = t - i; a, b, c, d = p[i:i + 4]; out.append(.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f ** 3))
    return np.array(out)

def _pw(v, e): return np.sign(v) * np.abs(v) ** e
def soap(a, b, c, e1=.4, e2=.4, nu=48, nv=24, taper=0.0, lean=0.0):
    """superellipsoid: a bar of soap, the mother of all toy cars"""
    u = np.arange(nu) * 2 * PI / nu; v = np.linspace(-PI / 2, PI / 2, nv)[:, None]; cv = _pw(np.cos(v), e1); z = _pw(np.sin(v), e1); k = 1 - taper * (z * .5 + .5); P = np.empty((nv, nu, 3))
    P[..., 0] = a * cv * _pw(np.cos(u), e2) * k; P[..., 1] = b * cv * _pw(np.sin(u), e2) * k + lean * (z * .5 + .5); P[..., 2] = c * z; return P

def ball(r, seg=20): a = np.linspace(-PI / 2, PI / 2, seg // 2 + 1); return lathe([(math.cos(q) * r, math.sin(q) * r) for q in a], seg)
def quad(a, b, c, d): return np.array([a, b, c, d], "f8"), np.array([[0, 1, 2, 3]]), None

_TX = {}
def text(s, size=.2, depth=.012, bevel=.003):
    k = s, size, depth
    if k not in _TX:
        c = bpy.data.curves.new("t", "FONT"); c.body = s; c.size = size; c.extrude = depth; c.bevel_depth = bevel; c.bevel_resolution = 1; c.align_x = "CENTER"; c.align_y = "CENTER"; c.resolution_u = 4
        o = link(bpy.data.objects.new("t", c)); bpy.context.view_layer.update(); me = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); me.calc_loop_triangles()
        v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); f = np.empty(len(me.loop_triangles) * 3, "i4"); me.loop_triangles.foreach_get("vertices", f)
        v = v.reshape(-1, 3); f = f.reshape(-1, 3); v = v[f.ravel()]; f = np.arange(len(v)).reshape(-1, 3); _TX[k] = v, f, None; bpy.data.objects.remove(o); bpy.data.curves.remove(c)
    return _TX[k]

class B:
    """collects parts and makes one mesh; attributes: Col (colour + a random number per part), rest (position before anything moves)"""
    def __init__(s): s.v, s.f, s.n, s.c, s.m, s.mats, s.k = [], [], [], [], [], [], 0
    def _mi(s, name):
        if name not in s.mats: s.mats.append(name)
        return s.mats.index(name)
    def add(s, part, m="paint", col=(.8, .8, .8), M=None, seed=None):
        v, f, n = part; v = np.asarray(v, "f8"); f = np.asarray(f)
        if n is None:
            e = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, -1]] - v[f[:, 1]]) if f.shape[1] == 4 else np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); n = np.zeros_like(v)
            for i in range(f.shape[1]): np.add.at(n, f[:, i], e)
        if M is not None:
            M = np.asarray(M); A = M[:3, :3]; v = v @ A.T + M[:3, 3]; n = n @ np.linalg.inv(A)
            if np.linalg.det(A) < 0: f = f[:, ::-1]
        n = n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12); c = np.empty((len(v), 4)); c[:, :3] = col; c[:, 3] = random.random() if seed is None else seed
        s.v.append(v); s.n.append(n); s.c.append(c); s.f.append(f + s.k); s.m.append(np.full(len(f), s._mi(m), "i4")); s.k += len(v); return s
    def many(s, part, Ms, cols, m="paint", nrm=None):
        """the same part many times: Ms (k,4,4), cols (k,3)"""
        v, f, n = part; Ms = np.asarray(Ms); k = len(Ms); v = np.asarray(v); A = Ms[:, :3, :3]
        V = np.einsum("kij,vj->kvi", A, v) + Ms[:, None, :3, 3]; Nn = np.einsum("kij,vj->kvi", A, n) if nrm is None else np.repeat(np.asarray(nrm)[:, None], len(v), 1)
        Nn = Nn / (np.linalg.norm(Nn, axis=2)[..., None] + 1e-12); C = np.empty((k, len(v), 4)); C[..., :3] = np.asarray(cols)[:, None]; C[..., 3] = np.random.rand(k)[:, None]
        F = f[None] + (np.arange(k) * len(v))[:, None, None] + s.k; s.v.append(V.reshape(-1, 3)); s.n.append(Nn.reshape(-1, 3)); s.c.append(C.reshape(-1, 4)); s.f.append(F.reshape(-1, f.shape[1])); s.m.append(np.full(k * len(f), s._mi(m), "i4")); s.k += k * len(v); return s
    def obj(s, name, parent=None, M=None):
        v = np.concatenate(s.v).astype("f4"); me = mesh(name, v, s.f, np.concatenate(s.m), [MATS[q] for q in s.mats], np.concatenate(s.n))
        a = me.attributes.new("Col", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", np.concatenate(s.c).astype("f4").ravel())
        a = me.attributes.new("rest", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", v.ravel()); o = link(bpy.data.objects.new(name, me), parent)
        if M is not None: o.matrix_world = Matrix(np.asarray(M).tolist())
        return o

def mesh(name, v, fs, mi, mats, nrm=None):
    me = bpy.data.meshes.new(name); lt = np.concatenate([np.full(len(f), f.shape[1], "i4") for f in fs]); vi = np.concatenate([f.ravel() for f in fs]).astype("i4")
    me.vertices.add(len(v)); me.vertices.foreach_set("co", np.asarray(v, "f4").ravel()); me.loops.add(len(vi)); me.loops.foreach_set("vertex_index", vi); me.polygons.add(len(lt)); me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(lt)[:-1]]).astype("i4"))
    me.polygons.foreach_set("material_index", np.asarray(mi, "i4")); me.polygons.foreach_set("use_smooth", np.ones(len(lt), bool)); me.update(calc_edges=True)
    for q in mats: me.materials.append(q)
    if nrm is not None: a = me.attributes.new("custom_normal", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", np.asarray(nrm, "f4").ravel())
    return me

def move(o, v): me = o.data; me.vertices.foreach_set("co", np.asarray(v, "f4").ravel()); me.update()
def empty(name, parent=None): return link(bpy.data.objects.new(name, None), parent)
def hide(o, h): o.hide_render = o.hide_viewport = bool(h)

# =====================================================================================================================
#  materials
# =====================================================================================================================
MATS, KNOB = {}, {}
def knob(n, name, v=0.0):
    d = n("Value"); d.outputs[0].default_value = v; KNOB.setdefault(name, []).append(d.outputs[0]); return d.outputs[0]
def turn(name, v):
    for s in KNOB.get(name, []):
        if abs(s.default_value - v) > 1e-5: s.default_value = v
def _no(n, v, sc, det=3, ro=.5, di=0): return n("TexNoise", Vector=v, Scale=sc, Detail=det, Roughness=ro, Distortion=di).outputs[0]
def _map(n, v, sc): return n("VectorMath", operation="MULTIPLY", i0=v, i1=sc).outputs[0]
def _rest(n): return n("Attribute", attribute_name="rest").outputs["Vector"]
def _col(n): a = n("Attribute", attribute_name="Col"); return a.outputs["Color"], a.outputs["Alpha"]
def _bump(n, h, d, st=1.0, nm=None):
    b = n("Bump", Height=h, Distance=d, Strength=st)
    if nm is not None: n.link(nm, b.inputs["Normal"])
    return b.outputs[0]
def _out(n, sh): o = n("OutputMaterial"); n.link(sh, o.inputs[0])

def _paint(name, ro=(.3, .5), bump=.0012, stretch=(1, 1, 1), chips=True, coat=.25, metal=0.0, sheen=0.0, dirt=.5, scale=1.0, sss=0.0):
    m, n = mat(name); v = _map(n, _rest(n), stretch); c, a = _col(n); big = _no(n, v, 1.6 * scale, 3, .6); fine = _no(n, v, 42 * scale, 1.5, .65)
    tone = n.math("ADD", n.ramp(big, [(.28, .74), (.72, 1.08)]), n.math("MULTIPLY", n.math("SUBTRACT", a, .5), .16)); c = n.mix(1, c, tone, "MULTIPLY")
    if chips: ch = n.ramp(_no(n, v, 9 * scale, 3.5, .74), [(.665, 0), (.69, 1)]); c = n.mix(n.math("MULTIPLY", ch, .55), c, n.mix(.5, c, (.35, .29, .22)))
    z = n("SeparateXYZ", Vector=_rest(n)).outputs[2]; g = n.math("MULTIPLY", n.ramp(n.math("ADD", z, n.math("MULTIPLY", big, .5)), [(.1, 1), (.95, 0)]), dirt); c = n.mix(g, c, n.mix(.75, c, (.07, .055, .045)))
    r = n("MapRange", Value=n.math("ADD", n.math("MULTIPLY", big, .5), n.math("MULTIPLY", fine, .5)), i1=.3, i2=.7, i3=ro[0], i4=ro[1]).outputs[0]
    b = n("BsdfPrincipled", Base_Color=c, Roughness=r, Metallic=metal, Normal=_bump(n, fine, bump)); b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = .22; b.inputs["Sheen Weight"].default_value = sheen; b.inputs["Sheen Roughness"].default_value = .4
    if sss: b.inputs["Subsurface Weight"].default_value = sss; b.inputs["Subsurface Scale"].default_value = .05; b.inputs["Subsurface Radius"].default_value = (1, .35, .25)
    _out(n, b.outputs[0]); MATS[name] = m; return m, n, b

def _asphalt(name="road"):
    """wet road: stones in tar, square repairs with shiny seams, cracks, puddles. Texture sits on `rest`, so it stretches with the skin.
    "lid" is the same road for the eyelids: awake it sits on `rest2`, the shape of the closed lid, so a shut eye is cracked asphalt and not a smear"""
    lid = name == "lid"; m, n = mat(name); v = _rest(n)
    if lid: r2 = n("Attribute", attribute_name="rest2").outputs["Vector"]; v = n("VectorMath", operation="ADD", i0=v, i1=n("VectorMath", operation="SCALE", i0=n("VectorMath", operation="SUBTRACT", i0=r2, i1=v).outputs[0], Scale=knob(n, "awake")).outputs[0]).outputs[0]
    s = n("SeparateXYZ", Vector=v); x, y = s.outputs[0], s.outputs[1]; M = n.math
    w1 = n("TexNoise", Vector=v, Scale=1.3, Detail=3.5); wob = n("VectorMath", operation="SCALE", i0=n("VectorMath", operation="SUBTRACT", i0=w1.outputs[1], i1=(.5, .5, .5)).outputs[0], Scale=.55).outputs[0]
    vw = n("VectorMath", operation="ADD", i0=v, i1=wob).outputs[0]; big = _no(n, v, .55, 4, .6)
    # small stones of uneven size, most of them sunk into the tar: a stone shows as much of itself as its own random number allows
    st = n("TexVoronoi", Vector=v, Scale=105, Randomness=1.0); cell = n("SeparateColor", Color=st.outputs[1]); grit = _no(n, v, 60, 3, .75)
    stone = M("MULTIPLY", M("SUBTRACT", M("SUBTRACT", M("MULTIPLY", cell.outputs[1], .86), .14), st.outputs[0]), 5.0, clamp=True)
    grey = n.ramp(cell.outputs[0], [(0, (.030, .032, .038)), (.5, (.075, .076, .080)), (.88, (.135, .130, .122)), (1, (.23, .215, .19))])
    c = n.mix(1, (.0185, .0195, .023), n.ramp(grit, [(.3, .45), (.7, 1.55)]), "MULTIPLY"); c = n.mix(M("MULTIPLY", stone, .85), c, grey); c = n.mix(1, c, n.ramp(big, [(.3, .58), (.7, 1.45)]), "MULTIPLY")
    # two lanes, worn pale and smooth by wheels that are pushed
    track = M("MULTIPLY", n.ramp(M("ABSOLUTE", M("SUBTRACT", M("ABSOLUTE", M("ADD", x, M("MULTIPLY", M("SUBTRACT", big, .5), .5))), 1.50)), [(.10, 1), (.46, 0)]), n.ramp(_no(n, v, .9, 3), [(.32, .35), (.62, 1)])); c = n.mix(1, c, n.mix(track, .93, 1.42), "MULTIPLY")
    # square repairs
    sd = None
    for cx, cy, hx, hy in ((-1.9, -4.6, .85, 1.3), (1.0, -8.6, 1.5, .75), (.1, 7.4, .8, 1.1), (2.35, 2.0, .55, .42), (-2.45, 2.15, .5, .6), (-.35, 10.6, 1.7, .6), (.25, -14, 1.2, 1.6)):
        q = M("MAXIMUM", M("SUBTRACT", M("ABSOLUTE", M("SUBTRACT", x, cx)), hx), M("SUBTRACT", M("ABSOLUTE", M("SUBTRACT", y, cy)), hy)); sd = q if sd is None else M("MINIMUM", sd, q)
    sd = M("ADD", sd, M("MULTIPLY", M("SUBTRACT", _no(n, v, 7, 3), .5), .09)); rep = n.ramp(M("ADD", M("MULTIPLY", sd, -8), .5), [(.4, 0), (.6, 1)]); c = n.mix(M("MULTIPLY", rep, .62), c, n.mix(1, c, (.42, .45, .52), "MULTIPLY"))
    seam = n.ramp(M("ABSOLUTE", sd), [(.018, 1), (.034, 0)])
    # tar lines: two old ones, and one that nobody ever wonders about (it's where the lips meet)
    lip = n.ramp(M("ADD", M("ABSOLUTE", M("SUBTRACT", y, M("MULTIPLY", M("SUBTRACT", _no(n, v, 5, 2), .5), .022))), M("GREATER_THAN", M("ABSOLUTE", x), knob(n, "seam", 2.93))), [(.006, 1), (.022, 0)])
    e1 = n("TexVoronoi", Vector=vw, Scale=.33, feature="DISTANCE_TO_EDGE").outputs[0]; line = n.ramp(e1, [(.007, 1), (.0125, 0)]); seam = M("MAXIMUM", seam, M("MAXIMUM", lip, line))
    # cracks
    e2 = n("TexVoronoi", Vector=vw, Scale=1.15, feature="DISTANCE_TO_EDGE").outputs[0]; e3 = n("TexVoronoi", Vector=vw, Scale=5.0, feature="DISTANCE_TO_EDGE").outputs[0]; awake = knob(n, "awake"); mk = _no(n, v, .42, 3)
    burst = knob(n, "cracks"); dull = M("MULTIPLY", knob(n, "dull"), n.ramp(M("MULTIPLY", x, .4), [(.06, 0), (.40, 1)]))   # cracks: they open before it rises. dull: its right cheek doesn't mirror the moon
    k2 = n.ramp(M("DIVIDE", e2, M("ADD", M("ADD", .5, M("MULTIPLY", awake, .7)), M("MULTIPLY", burst, 2.2))), [(.005, 1), (.022, 0)]); k2 = M("MULTIPLY", k2, n.ramp(M("ADD", mk, M("ADD", M("MULTIPLY", awake, .1), M("MULTIPLY", burst, .16))), [(.43, 0), (.56, 1)]))
    k3 = M("MULTIPLY", n.ramp(e3, [(.012, 1), (.05, 0)]), n.ramp(_no(n, v, .8, 3), [(.56, 0), (.66, 1)])); crack = M("MAXIMUM", k2, M("MULTIPLY", k3, .8)); c = n.mix(1, c, n.mix(awake, (1.15, 1.15, 1.15), n.mix(_col(n)[0], (2.3, 2.2, 2.1), (3.4, 3.3, 3.2)) if lid else (2.3, 2.2, 2.1)), "MULTIPLY"); c = n.mix(crack, c, (.004, .004, .006)); c = n.mix(seam, c, (.009, .009, .012))
    # water
    wet = knob(n, "wet", 1.0); edge = M("MULTIPLY", M("MULTIPLY", x, x), .0125); pud = n.ramp(M("ADD", M("ADD", _no(n, vw, .62, 3, .45), edge), M("MULTIPLY", M("SUBTRACT", wet, awake), .1)), [(.655, 0), (.70, 1)]); dry = M("SUBTRACT", 1, M("MULTIPLY", pud, M("SUBTRACT", 1, dull))); c = n.mix(M("MULTIPLY", pud, .6), c, (.006, .008, .012))
    # wet shine only where water stands: in puddles, seams and cracks. The rest is damp and matt, a little smoother in the wheel tracks
    damp = M("SUBTRACT", n.ramp(big, [(.3, .74), (.7, .56)]), M("MULTIPLY", wet, .11)); damp = M("SUBTRACT", M("ADD", damp, M("MULTIPLY", M("SUBTRACT", grit, .5), .22)), M("MULTIPLY", track, .06)); r = n.mix(M("MAXIMUM", seam, M("MULTIPLY", crack, .7)), damp, .2); r = n.mix(pud, r, .13)
    h = M("SUBTRACT", M("ADD", M("MULTIPLY", stone, .42), M("MULTIPLY", grit, 1.5)), M("MULTIPLY", M("MAXIMUM", crack, 0), 2.6)); h = M("MULTIPLY", h, M("SUBTRACT", 1, M("MULTIPLY", seam, .8)))
    # awake it is skin: soft folds run round the eyes and round the mouth
    wv = M("MULTIPLY", M("SUBTRACT", big, .5), 5.0); ex, ey = M("SUBTRACT", M("ABSOLUTE", x), 1.5), M("SUBTRACT", y, 4.0); de = M("SQRT", M("ADD", M("MULTIPLY", ex, ex), M("MULTIPLY", ey, ey))); mx, my = M("DIVIDE", x, 3.0), M("DIVIDE", y, 1.9); dm = M("SQRT", M("ADD", M("MULTIPLY", mx, mx), M("MULTIPLY", my, my)))
    fold = M("ADD", M("MULTIPLY", M("SINE", M("ADD", M("MULTIPLY", de, 25), wv)), n.ramp(M("DIVIDE", de, 4), [(.30, 0), (.42, 1), (.62, 0)])), M("MULTIPLY", M("SINE", M("ADD", M("MULTIPLY", dm, 40), wv)), n.ramp(M("DIVIDE", dm, 3), [(.24, 0), (.36, 1), (.56, 0)]))); h = M("ADD", h, M("MULTIPLY", M("MULTIPLY", fold, awake), .95))
    b = n("BsdfPrincipled", Base_Color=c, Roughness=M("ADD", M("ADD", r, M("MULTIPLY", dull, .30)), M("MULTIPLY", awake, M("ADD", .12, M("MULTIPLY", _col(n)[0], .2)) if lid else .12)), Normal=_bump(n, h, .008, M("ADD", M("MULTIPLY", dry, .9), .04))); n.link(M("SUBTRACT", .55, M("MULTIPLY", dull, .38)), b.inputs["Specular IOR Level"]); _out(n, b.outputs[0]); MATS[name] = m

def _teeth():
    m, n = mat("tooth"); v = _rest(n); M = n.math; op = knob(n, "open"); st = n("TexVoronoi", Vector=v, Scale=130); wear = M("ADD", M("MULTIPLY", _no(n, v, 3.2, 7, .72), .75), M("MULTIPLY", st.outputs[0], .25))
    wear = n.ramp(M("SUBTRACT", wear, M("MULTIPLY", op, .10)), [(.535, 0), (.585, 1)]); yy = M("ABSOLUTE", n("SeparateXYZ", Vector=v).outputs[1]); tone = _no(n, v, 1.4, 4)
    c = n.mix(n.ramp(tone, [(.3, 0), (.7, 1)]), (.80, .77, .70), (.62, .58, .50)); c = n.mix(M("MULTIPLY", n.ramp(yy, [(.55, 0), (1.2, 1)]), M("MULTIPLY", op, .55)), c, (.52, .40, .23)); c = n.mix(n.ramp(n("TexVoronoi", Vector=n("VectorMath", operation="ADD", i0=v, i1=_map(n, n("TexNoise", Vector=v, Scale=2.0).outputs[1], (.5, .5, .5))).outputs[0], Scale=2.4, feature="DISTANCE_TO_EDGE").outputs[0], [(.004, .40), (.014, 0)]), c, (.10, .085, .07))
    c = n.mix(wear, c, (.035, .036, .042)); h = M("ADD", M("MULTIPLY", wear, -.8), M("MULTIPLY", st.outputs[0], -.35))
    b = n("BsdfPrincipled", Base_Color=c, Roughness=n.mix(op, .42, .2), Normal=_bump(n, h, .005, .8)); b.inputs["Coat Weight"].default_value = .3; b.inputs["Coat Roughness"].default_value = .08; b.inputs["Subsurface Weight"].default_value = .0
    # "paint" 0..1: the teeth come back as paint on the road, flake by flake, never all at once
    fl = M("ADD", M("MULTIPLY", _no(n, v, 5, 4, .6), .7), M("MULTIPLY", st.outputs[0], .3)); x = n("MixShader", i0=M("DIVIDE", M("SUBTRACT", M("MULTIPLY", knob(n, "paint", 1.0), 1.4), fl), .42, clamp=True), i1=n("BsdfTransparent").outputs[0], i2=b.outputs[0]); _out(n, x.outputs[0]); MATS["tooth"] = m

IRIS = math.radians(36)
def _eye():
    """white with veins, honey iris with fibres; the pupil is a knob. Local +z looks."""
    m, n = mat("eye"); M = n.math; o = n("TexCoord").outputs["Object"]; u = n("VectorMath", operation="NORMALIZE", i0=o).outputs[0]; s = n("SeparateXYZ", Vector=u); ang = M("ARCCOSINE", s.outputs[2]); q = M("DIVIDE", ang, IRIS); az = M("ARCTAN2", s.outputs[1], s.outputs[0])
    ring = n("CombineXYZ", X=M("COSINE", az), Y=M("SINE", az), Z=0.0).outputs[0]; pup = knob(n, "pupil", .4)
    # iris
    fv = n("VectorMath", operation="ADD", i0=_map(n, ring, (5.5, 5.5, 1)), i1=n("CombineXYZ", X=0.0, Y=0.0, Z=M("MULTIPLY", q, 1.1)).outputs[0]).outputs[0]; f1 = _no(n, fv, 2.6, 5, .65, .35); f2 = _no(n, fv, 7.0, 3, .6)
    k = M("DIVIDE", M("SUBTRACT", q, pup), M("SUBTRACT", 1.0, pup), clamp=True); kk = M("ADD", k, M("MULTIPLY", M("SUBTRACT", f1, .5), .55))
    ic = n.ramp(kk, [(0, (.26, .055, .008)), (.17, (.80, .21, .015)), (.42, (1.0, .43, .045)), (.68, (.66, .31, .045)), (.88, (.13, .13, .05)), (1.0, (.02, .03, .03))])
    ic = n.mix(1, ic, n.ramp(f2, [(.3, .45), (.52, 1.0), (.74, 1.75)]), "MULTIPLY"); limb = n.ramp(q, [(.86, 0), (.985, 1)]); ic = n.mix(limb, ic, (.012, .014, .018)); pe = n.ramp(M("ADD", M("SUBTRACT", q, pup), M("MULTIPLY", M("SUBTRACT", f1, .5), .035)), [(.0, 0), (.022, 1)]); ic = n.mix(pe, (.0015, .0015, .003), ic)
    # white
    wn = n("TexNoise", Vector=u, Scale=2.2, Detail=4); wv = n("VectorMath", operation="ADD", i0=u, i1=_map(n, n("VectorMath", operation="SUBTRACT", i0=wn.outputs[1], i1=(.5, .5, .5)).outputs[0], (.55, .55, .55))).outputs[0]
    def vein(sc, wd, off): # contour lines of a noise that is stretched away from the iris: they wander and fork like veins
        p = n("CombineXYZ", X=M("MULTIPLY", M("COSINE", az), sc), Y=M("MULTIPLY", M("SINE", az), sc), Z=M("ADD", M("MULTIPLY", ang, sc * .42), off)).outputs[0]; p = n("VectorMath", operation="ADD", i0=p, i1=_map(n, wn.outputs[1], (sc * .5,) * 3)).outputs[0]
        r = M("ABSOLUTE", M("SUBTRACT", _no(n, p, 1.0, 4, .55), .5)); return n.ramp(M("DIVIDE", r, wd), [(.25, 1), (1.0, 0)])
    Q = M("MULTIPLY", q, .4) # ramps end at 1, the white goes on to 2
    far = n.ramp(M("ADD", Q, M("MULTIPLY", _no(n, u, 3, 2), .28)), [(.56, 0), (.76, 1)]); red = knob(n, "red", 1.0)
    v1 = M("MULTIPLY", vein(3.0, .017, 0), far); v2 = M("MULTIPLY", vein(7.0, .032, 4), M("MULTIPLY", far, n.ramp(_no(n, u, 2.6, 2), [(.42, 0), (.6, .8)])))
    sc = n.mix(M("MULTIPLY", n.ramp(Q, [(.42, 0), (.80, 1)]), M("ADD", .15, M("MULTIPLY", red, .85))), (.80, .77, .70), (.60, .33, .28)); sc = n.mix(M("MULTIPLY", M("MULTIPLY", _no(n, u, 5, 4), .22), red), sc, (.72, .55, .42)); vv = M("MULTIPLY", M("MAXIMUM", v1, M("MULTIPLY", v2, .75)), red); sc = n.mix(M("MULTIPLY", vv, .85), sc, (.46, .035, .03))
    sc = n.mix(n.ramp(Q, [(.40, .6), (.47, 0)]), sc, (.22, .16, .12)); isi = n.ramp(Q, [(.394, 1), (.408, 0)]); c = n.mix(isi, sc, ic); glow = knob(n, "glow", 1.0)
    b = n("BsdfPrincipled", Base_Color=n.mix(1, c, n.mix(isi, .78, .42), "MULTIPLY"), Roughness=.35, Specular_IOR_Level=M("MULTIPLY", M("SUBTRACT", 1, isi), .4), Normal=_bump(n, M("ADD", M("MULTIPLY", vv, .5), M("MULTIPLY", M("MULTIPLY", f1, isi), 1.2)), .012)); n.link(n.mix(isi, n.mix(1, sc, (.62, .80, 1.0), "MULTIPLY"), ic), b.inputs["Emission Color"]); n.link(M("MULTIPLY", n.mix(isi, .10, .85), glow), b.inputs["Emission Strength"])
    b.inputs["Subsurface Weight"].default_value = 0; _out(n, b.outputs[0]); MATS["eye"] = m
    # the wet film: clear; the sky, the moon and a row of lamps are added by direction so they are always sharp. Nothing here is left to chance:
    # a real mirror is hit by one sample in twenty, and that was the grid of white dots in the pupils
    m, n = mat("cornea"); M = n.math; fr = n("Fresnel", IOR=1.42).outputs[0]; tc = n("TexCoord"); tr = n("BsdfTransparent"); rf = tc.outputs["Reflection"]
    ob = n("VectorMath", operation="NORMALIZE", i0=tc.outputs["Object"]).outputs[0]; clean = knob(n, "clean")
    def spot(d, deg, soft, src=None): d = Vector(d).normalized(); a = M("ARCCOSINE", n("VectorMath", operation="DOT_PRODUCT", i0=src or rf, i1=tuple(d)).outputs["Value"]); return n.ramp(M("DIVIDE", a, math.radians(deg)), [(1 - soft, 1), (1, 0)])
    moon = spot((.42, -.62, .66), 9.0, .12); cr = n.ramp(_no(n, rf, 7, 4), [(.38, .55), (.6, 1)]); halo = spot((.42, -.62, .66), 30, .95); lam = None
    for d, a in (((-.75, -.62, .20), 3.0), ((-.58, -.80, .15), 2.0), ((-.45, -.89, .12), 1.35), ((.80, -.58, .13), 2.3), ((.62, -.78, .10), 1.5)): q = spot(d, a, .5); lam = q if lam is None else M("ADD", lam, q)
    ni = knob(n, "night", 1.0); em = n("Emission", Color=n.mix(M("MINIMUM", lam, 1), n.mix(1, (.80, .90, 1.0), cr, "MULTIPLY"), (1.0, .60, .24)), Strength=M("MULTIPLY", M("ADD", M("ADD", M("MULTIPLY", moon, 5.0), M("MULTIPLY", halo, .05)), M("MULTIPLY", lam, 7.0)), M("MULTIPLY", ni, M("SUBTRACT", 1, clean))))
    up = n("SeparateXYZ", Vector=rf).outputs[2]; sky_ = n.mix(ni, n.ramp(up, [(0, (.30, .24, .18)), (.12, (.75, .70, .62)), (.6, (.32, .50, .78))]), n.ramp(up, [(0, (.012, .013, .018)), (.10, (.055, .085, .16)), (.6, (.012, .025, .07))]))
    big = M("ADD", spot((-.24, .27, .93), 7.5, .10, ob), M("MULTIPLY", spot((.25, .02, .96), 3.0, .15, ob), .8)) # a puppy has one big light in the eye and one small one, in both eyes at the same place
    e2 = n("Emission", Color=sky_, Strength=M("MULTIPLY", fr, M("SUBTRACT", 1, M("MULTIPLY", M("MULTIPLY", clean, M("SUBTRACT", 1, ni)), .8)))); e3 = n("Emission", Color=(1, .97, .92, 1), Strength=M("MULTIPLY", M("MULTIPLY", big, clean), M("SUBTRACT", 5.0, M("MULTIPLY", ni, 2.0))))
    ad = n("AddShader", i0=n("AddShader", i0=n("AddShader", i0=tr.outputs[0], i1=em.outputs[0]).outputs[0], i1=e2.outputs[0]).outputs[0], i1=e3.outputs[0]); _out(n, ad.outputs[0]); MATS["cornea"] = m

def _flesh(name, c1, c2, bump, scale, rough, sss=.25, emit=0.0):
    m, n = mat(name); v = _rest(n); c, a = _col(n); q = _no(n, v, scale, 4, .6); d = n("TexVoronoi", Vector=v, Scale=scale * 9).outputs[0]; k = n.mix(1, n.mix(q, c1, c2), c, "MULTIPLY")
    b = n("BsdfPrincipled", Base_Color=k, Roughness=rough, Normal=_bump(n, n.math("ADD", n.math("MULTIPLY", q, 1.6), n.math("MULTIPLY", d, -.7)), bump)); b.inputs["Coat Weight"].default_value = .8; b.inputs["Coat Roughness"].default_value = .06; b.inputs["Subsurface Weight"].default_value = sss; b.inputs["Subsurface Scale"].default_value = .09; b.inputs["Subsurface Radius"].default_value = (1, .3, .22)
    if emit: n.link(k, b.inputs["Emission Color"]); b.inputs["Emission Strength"].default_value = emit
    _out(n, b.outputs[0]); MATS[name] = m

def _deep():
    """by day the tongue is wine red, so that it never melts into a pink truck, and the groove down its middle is darker still. At night it is as it was"""
    n = N.__new__(N); n.t = MATS["tongue"].node_tree; M = n.math; b = next(q for q in n.t.nodes if q.type == "BSDF_PRINCIPLED"); k = b.inputs["Base Color"].links[0].from_socket; d = knob(n, "deep"); x = M("ABSOLUTE", n("SeparateXYZ", Vector=_rest(n)).outputs[0])
    g = n.mix(n.ramp(x, [(.03, 1), (.20, 0)]), n.mix(1, k, (.30, .13, .145), "MULTIPLY"), (.075, .010, .014)); c = n.mix(d, k, g); back = n.ramp(M("MULTIPLY", n("SeparateXYZ", Vector=_rest(n)).outputs[1], -.4167), [(.02, .05), (.34, 1)]); c = n.mix(1, c, n.mix(d, 1.0, back), "MULTIPLY"); n.link(c, b.inputs["Base Color"]); n.link(c, b.inputs["Emission Color"]); n.link(M("ADD", .26, M("MULTIPLY", d, .40)), b.inputs["Roughness"])   # it comes out of the dark; by day it is matt, wet only in spots
    f = N.__new__(N); f.t = MATS["throat"].node_tree; fb = next(q for q in f.t.nodes if q.type == "BSDF_PRINCIPLED"); fc = f.mix(knob(f, "deep"), fb.inputs["Base Color"].links[0].from_socket, f.mix(1, fb.inputs["Base Color"].links[0].from_socket, (.22, .13, .15), "MULTIPLY")); f.link(fc, fb.inputs["Base Color"]); f.link(f.math("SUBTRACT", .8, f.math("MULTIPLY", knob(f, "deep"), .8)), fb.inputs["Coat Weight"]); f.link(f.math("ADD", .22, f.math("MULTIPLY", knob(f, "deep"), .5)), fb.inputs["Roughness"])   # the low sun looks right into the mouth: it stays a dark hole
    bu = next(q for q in n.t.nodes if q.type == "BUMP"); n.link(M("ADD", .006, M("MULTIPLY", d, .016)), bu.inputs["Distance"]); n.link(M("ADD", .06, M("MULTIPLY", d, .08)), b.inputs["Coat Roughness"]); spots = n.ramp(_no(n, _rest(n), 4.2, 3, .55), [(.54, 0), (.63, 1)]); n.link(M("SUBTRACT", .8, M("MULTIPLY", d, M("SUBTRACT", .8, M("MULTIPLY", spots, .5)))), b.inputs["Coat Weight"]); n.link(M("SUBTRACT", .3, M("MULTIPLY", d, .22)), b.inputs["Subsurface Weight"])   # rough skin under a wet film

def _glass(name="glass", tint=(.9, .95, 1), ior=1.45, ro=.02):
    m, n = mat(name); v = _rest(n); nz = _bump(n, _no(n, v, 1.7, 2), .02, .35); fr = n("Fresnel", IOR=ior).outputs[0]; g = n("BsdfGlossy", Color=(1, 1, 1, 1), Roughness=ro, Normal=nz); t = n("BsdfTransparent", Color=(*tint, 1)); sm = n.ramp(_no(n, v, 3, 5, .7), [(.5, 0), (.8, .04)])
    d = n("BsdfDiffuse", Color=(.5, .5, .5, 1)); a = n("MixShader", i0=sm, i1=t.outputs[0], i2=d.outputs[0]); x = n("MixShader", i0=n.math("ADD", fr, .03, clamp=True), i1=a.outputs[0], i2=g.outputs[0]); _out(n, x.outputs[0]); MATS[name] = m

def materials():
    MATS.clear(); KNOB.clear(); _asphalt(); _asphalt("lid"); _teeth(); _eye(); _glass(); _glass("carglass", (.55, .66, .68), 1.5)
    _paint("paint"); _paint("satin", (.22, .36), .0004, chips=False, coat=.45, dirt=.35); _paint("wood", (.38, .6), .0035, (1.2, 1.2, 9)); _paint("woodv", (.35, .55), .0030, (9, 9, .9)); _paint("floor", (.25, .5), .002, (1.2, 14, 9), dirt=0); _paint("plaster", (.6, .85), .006, coat=0, scale=.8)
    _paint("brick", (.6, .85), .005, coat=0, chips=False); _paint("tile", (.34, .6), .004, coat=.2, scale=1.3, dirt=0); _paint("stone", (.32, .62), .005, coat=0, chips=False, dirt=0, scale=1.4); _paint("cloth", (.75, .95), .004, coat=0, chips=False, sheen=.35, dirt=.15, scale=1.6); _paint("iron", (.28, .5), .0016, coat=.15, metal=.55, chips=True, dirt=.2)
    _paint("chrome", (.10, .24), .0003, coat=0, metal=1, chips=False, dirt=.2); _paint("brass", (.13, .28), .0006, coat=0, metal=1, chips=False, dirt=0); _paint("rubber", (.55, .8), .002, coat=0, chips=False, dirt=.6); _paint("earth", (.7, .95), .03, coat=0, chips=False, dirt=0, scale=.8); _paint("bark", (.6, .9), .012, (5, 5, 1), coat=0, chips=False)
    _flesh("rim", (.10, .040, .036), (.26, .105, .092), .012, 5, .10, 0); _flesh("tongue", (.80, .20, .24), (.95, .38, .40), .006, 6, .26, .3, .03); _flesh("throat", (.42, .06, .07), (.60, .12, .11), .03, 2.5, .22, 0); _deep()
    # leaves let light through
    m, n = mat("leaf"); c, a = _col(n); c = n.mix(1, c, n.ramp(a, [(0, .55), (1, 1.35)]), "MULTIPLY"); p = n("BsdfPrincipled", Base_Color=c, Roughness=.62); t = n("BsdfTranslucent", Color=n.mix(1, c, (1.3, 1.35, .6), "MULTIPLY")); x = n("MixShader", i0=.28, i1=p.outputs[0], i2=t.outputs[0]); _out(n, x.outputs[0]); MATS["leaf"] = m
    # things behind a window: light is painted into Col, the switch is the object's colour (alpha = how bright)
    m, n = mat("room"); c, a = _col(n); oi = n("ObjectInfo"); b = n("BsdfPrincipled", Base_Color=n.mix(1, c, .55, "MULTIPLY"), Roughness=.7); n.link(n.mix(1, c, oi.outputs["Color"], "MULTIPLY"), b.inputs["Emission Color"]); n.link(n.math("MULTIPLY", oi.outputs["Alpha"], 1.0), b.inputs["Emission Strength"]); _out(n, b.outputs[0]); MATS["room"] = m
    m, n = mat("bulb"); c, a = _col(n); oi = n("ObjectInfo"); b = n("BsdfPrincipled", Base_Color=c, Roughness=.2); n.link(oi.outputs["Color"], b.inputs["Emission Color"]); n.link(n.math("MULTIPLY", oi.outputs["Alpha"], 26), b.inputs["Emission Strength"]); _out(n, b.outputs[0]); MATS["bulb"] = m
    # light you can see in the air under a lamp
    m, n = mat("beam"); M = n.math; oi = n("ObjectInfo"); z = n("SeparateXYZ", Vector=_rest(n)).outputs[2]; f = n("LayerWeight", Blend=.5).outputs["Facing"]; k = M("POWER", M("SUBTRACT", 1, f), 2.2); k = M("MULTIPLY", k, n.ramp(M("DIVIDE", M("ADD", z, 3.0), 3.0), [(0, 0), (1, 1)])); e = n("Emission", Color=(1, .62, .28, 1), Strength=M("MULTIPLY", M("MULTIPLY", k, oi.outputs["Alpha"]), .085)); ad = n("AddShader", i0=n("BsdfTransparent").outputs[0], i1=e.outputs[0]); _out(n, ad.outputs[0]); MATS["beam"] = m

# =====================================================================================================================
#  the road and its face
# =====================================================================================================================
EX, EY, WM = 1.5, 4.0, 2.86     # eyes at x=+-EX, y=EY; the mouth is 2*WM wide and lies on y=0
CAR_X = 2.2
MOOD = dict( # wake: how far the face rises. up/low: lids. tilt>0: worried. narrow: O-shaped mouth. pupil 0..1 of the iris
    asleep=dict(wake=0, covers=0, up=0, low=0, tilt=0, pupil=.4, open=0, smile=0, narrow=0, tongue=0, glow=0, cheek=0, chewx=0),
    awake=dict(wake=1, covers=1, up=.80, low=1.0, tilt=.12, pupil=.36, open=.66, smile=.0, narrow=0, tongue=.12, glow=1, cheek=0, chewx=0),
    puppy=dict(wake=.92, covers=1, up=.74, low=.90, tilt=1.45, pupil=.84, open=.26, smile=.55, narrow=1.05, tongue=.9, glow=.85, cheek=.25, chewx=0, cute=1, tip=9, clean=1),
    happy=dict(wake=1, covers=1, up=.92, low=.86, tilt=1.15, pupil=.72, open=.50, smile=.95, narrow=.62, tongue=.95, glow=1, cheek=.60, chewx=0, cute=1, tip=6.5, clean=1, side=.55),   # by day it keeps the face it had when it asked for Friday
    chew=dict(wake=.97, covers=1, up=.90, low=.84, tilt=1.15, pupil=.72, open=.07, smile=.8, narrow=.85, tongue=0, glow=.9, cheek=1.8, chewx=0, cute=1, tip=6.5, clean=1),
    burp=dict(wake=1, covers=1, up=.22, low=.70, tilt=.45, pupil=.45, open=.74, smile=-.25, narrow=.8, tongue=.05, glow=.9, cheek=.5, chewx=0))
# cute: a small mouth with three lower teeth, the other teeth slip back into the asphalt. tip: degrees the head leans to one side. clean: two simple lights in the pupil. side: the tongue hangs out to the left (-1) or right (1)
for _m in MOOD.values(): [_m.setdefault(q, 0) for q in ("cute", "tip", "clean", "side")]

class Skin:
    """height of everything: the breath, the face that rises, its folds"""
    def __init__(s): s.phase, s.strength, s.c = 0.0, 1.0, dict(MOOD["asleep"]); s.chew = 0.0
    def disp(s, x, y):
        x, y = np.asarray(x, "f8"), np.asarray(y, "f8"); ax = np.abs(x); p = (s.phase - .012 * np.abs(y - 1)) % 1.0; b = np.where(p < .42, .5 - .5 * np.cos(PI * p / .42), .5 + .5 * np.cos(PI * (p - .42) / .58))
        X = 1 - ss(1.0, 5.5, ax); d = s.strength * .34 * b * X * (.4 + .6 * ss(-14, -3, y) * (1 - ss(6, 13, y))) * (1 - ss(10.5, 13.2, y)) * ss(-26, -18, y); w = s.c["wake"]; L = s.c.get("lump")
        if L and abs(L[1]) > 1e-4: d = d + L[1] * np.exp(-((y - L[0]) / L[2]) ** 2) * (1 - ss(2.2, 4.9, ax))   # something travels under the road: (y, height, length)
        if w > 1e-4:
            Sy = ss(-2.7, 5.1, y) * (1 - ss(5.4, 9.6, y)); d = d + w * 2.05 * (1 - ss(1.7, 4.75, ax)) * Sy
            d = d + w * .55 * np.exp(-(x / 1.35) ** 4) * ss(3.0, 4.7, y) * (1 - ss(5.2, 8.0, y))                                                     # forehead between the eyes
            d = d + w * .034 * np.sin(y * 11 + 1.3 * np.sin(x * 5) + 4 * ax) * np.exp(-(x / .42) ** 2) * ss(2.6, 3.3, y) * (1 - ss(4.9, 6.0, y))       # frown
            q = np.sqrt((x / 3.0) ** 2 + (y / 2.0) ** 2); d = d + w * .035 * np.sin(q * 30 + 1.1 * np.sin(x * 4)) * np.exp(-((q - 1.25) / .2) ** 2) * (1 - ss(2.9, 3.2, ax))        # around the mouth
            d = d + w * .030 * np.sin((y - .18 * x * x) * 15) * ss(5.5, 6.0, y) * (1 - ss(6.8, 8.6, y)) * (1 - ss(2.2, 3.1, ax))                    # forehead
            if abs(s.c["tip"]) > 1e-3: d = d + w * math.tan(math.radians(s.c["tip"])) * x * (1 - ss(1.9, 4.6, ax)) * ss(-2.7, 2.5, y) * (1 - ss(5.4, 9.6, y))   # the head leans
            ch = s.c["cheek"] * w; side = math.sin(s.chew * PI * 2) * .5 * (1 if s.c["chewx"] else 0)
            if ch > 1e-4:
                for g in (-1, 1): d = d + ch * .30 * (1 + g * side * 1.6) * np.exp(-((x - g * 2.25) / .62) ** 2 - ((y - 1.35) / .75) ** 2)
        return d
    @staticmethod
    def prof(x, y):
        ax = np.abs(np.asarray(x, "f8")); y = np.asarray(y, "f8"); r = .05 * (1 - (ax / 3.2) ** 2) - .02 * np.exp(-((ax - 3.12) / .1) ** 2); return np.where((ax < 3.2) & (y < 12.9), r, .11 + .02 * ss(4.4, 4.7, ax))
    def z(s, x, y): return s.prof(x, y) + s.disp(x, y)

def _smooth_noise(shape, cells, seed):
    r = np.random.default_rng(seed); g = r.random((cells[0] + 1, cells[1] + 1)); a = np.linspace(0, cells[0] - 1e-6, shape[0]); b = np.linspace(0, cells[1] - 1e-6, shape[1]); i, j = a.astype(int), b.astype(int); u, v = ss(0, 1, a - i)[:, None], ss(0, 1, b - j)[None]
    return (g[i][:, j] * (1 - u) * (1 - v) + g[i + 1][:, j] * u * (1 - v) + g[i][:, j + 1] * (1 - u) * v + g[i + 1][:, j + 1] * u * v) * 2 - 1

class Face:
    HX, HY, OY = 1.485, 1.74, 1.98
    def __init__(s, skin):
        s.k = skin; s.eyes = []; s._road(); s._mouth()
        for g in (-1, 1): s._eye(g)
        L = bpy.data.lights.new("lidmoon", "AREA"); L.shape = "DISK"; L.size = 3; L.color = (.62, .76, 1.0); s.lm = link(bpy.data.objects.new("lidmoon", L)); s.lm.visible_camera = s.lm.visible_glossy = False; col = bpy.data.collections.new("face"); [col.objects.link(o) for o in [e["lid"] for e in s.eyes] + [s.road] + [q[1] for q in s.lips]]; s.lm.light_linking.receiver_collection = col # moonlight for eyes that are shut
        L = bpy.data.lights.new("faceglow", "POINT"); L.color = (1, .66, .34); L.shadow_soft_size = .7; s.fg = link(bpy.data.objects.new("faceglow", L)); s.fg.visible_camera = s.fg.visible_glossy = False # the eyes light their own face
    # ---- the plain road, with holes where the patches are
    def _road(s):
        x = np.linspace(-3.22, 3.22, 141); y = np.concatenate([np.arange(-24, -8, .16), np.arange(-8, 10, .046), np.arange(10, 12.96, .1)]); X, Y = np.meshgrid(x, y); s.rx, s.ry = X.ravel(), Y.ravel(); P = np.stack([X, Y, X * 0], -1); v, f, _ = sheet(P)
        cx, cy = s.rx[f].mean(1), s.ry[f].mean(1); hole = (np.abs(cx) < 2.98) & (np.abs(cy) < s.OY - .1)
        for g in (-1, 1): hole |= (np.abs((cx - g * EX) / s.HX) ** 2.6 + np.abs((cy - EY) / s.HY) ** 2.6) < .90
        s.road = s._skin_obj("road", v, f[~hole], ["road"], v)
    def _skin_obj(s, name, v, f, mats, rest, mi=None, col=None):
        me = mesh(name, v, [f], np.zeros(len(f)) if mi is None else mi, [MATS[m] for m in mats]); a = me.attributes.new("rest", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", np.asarray(rest, "f4").ravel())
        c = np.ones((len(v), 4), "f4")
        if col is not None: c[:, :3] = col
        a = me.attributes.new("Col", "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", c.ravel()); return link(bpy.data.objects.new(name, me))
    # ---- one eye
    def _eye(s, g):
        nu, nv, nr = 192, 84, 7; ph = np.arange(nu) * 2 * PI / nu; q = np.linspace(0, 1, nv) ** 1.25; c, sn = np.cos(ph), np.sin(ph); e = dict(g=g, c=c, s=sn, ph=ph, q=q[:, None], nr=nr, nu=nu)
        se = (np.abs(c) ** 2.6 + np.abs(sn) ** 2.6) ** (-1 / 2.6); e["ox"], e["oy"] = c * se * s.HX, sn * se * s.HY; rr = np.concatenate([np.linspace(.22, .295, nr), .30 + .70 * q])[:, None]; rest = np.zeros((nv + nr, nu, 3)); rest[..., 0] = g * EX + e["ox"] * rr; rest[..., 1] = EY + e["oy"] * rr
        e["n1"] = _smooth_noise((nv, nu), (9, 26), 5 + g); e["n2"] = _smooth_noise((nv, nu), (26, 70), 9 + g); e["n1"][:, -8:] = e["n1"][:, -8:] * np.linspace(1, 0, 8) + e["n1"][:, :1] * np.linspace(0, 1, 8); e["n2"][:, -4:] = e["n2"][:, -4:] * np.linspace(1, 0, 4) + e["n2"][:, :1] * np.linspace(0, 1, 4)
        v, f, _ = sheet(rest, True); mi = (f[:, 0] // nu < nr - 3).astype("i4"); e["lid"] = s._skin_obj(f"lid{g}", v, f, ["lid", "rim"], v, mi, np.repeat(1 - np.concatenate([np.zeros(nr), ss(.30, .85, q)]), nu)[:, None])
        # ball: dished iris, clear film with a bulge
        a = np.concatenate([np.linspace(0, IRIS, 26), np.linspace(IRIS * 1.02, PI, 46)]); r = np.where(a < IRIS, np.cos(IRIS) / np.maximum(np.cos(a), .2), 1.0); dish = np.where(a < IRIS, .10 * (1 - (a / IRIS) ** 2), 0); e["ball"] = B().add(lathe([(math.sin(t) * k, math.cos(t) * k - d) for t, k, d in zip(a, r, dish)][::-1], 96), "eye").obj(f"eye{g}")
        a = np.linspace(0, 2.3, 60); r = 1.008 + .055 * (1 - ss(IRIS * .55, IRIS * 1.25, a)); e["film"] = B().add(lathe([(math.sin(t) * k, math.cos(t) * k) for t, k in zip(a, r)][::-1], 96), "cornea").obj(f"film{g}", e["ball"]); e["film"].visible_shadow = False
        e["pink"] = B().add(ball(1, 28), "rim", (1.3, 1.0, 1.0)).obj(f"pink{g}")
        L = bpy.data.lights.new("eyelight", "AREA"); L.shape = "DISK"; L.size = 1.7; L.color = (1.0, .66, .30); e["light"] = link(bpy.data.objects.new("eyelight", L)); e["light"].visible_camera = False; e["light"].visible_glossy = False
        # the cover: cast iron, ribs, two holes, worn bright on the high parts, dirt in the low ones
        b = B(); R = .60; dk, md = (.045, .045, .05), (.115, .11, .108); b.add(lathe([(0, -.05), (R - .02, -.05), (R, -.03), (R, -.006), (R - .012, .0), (0, .0)], 64), "iron", dk); b.add(lathe([(R + .012, -.06), (R + .085, -.06), (R + .09, -.004), (R + .075, .006), (R + .022, .006), (R + .012, -.006), (R + .012, -.06)], 64), "iron", md)
        for r0 in (.52, .30): b.add(lathe([(r0 - .022, -.002), (r0 - .014, .009), (r0 + .014, .009), (r0 + .022, -.002)], 64), "iron", md)
        for i in range(20): a = i * PI / 10; b.add(rbox(.15, .04, .02, .008), "iron", md, T(math.cos(a) * .41, math.sin(a) * .41, 0, rz=a))
        for i in range(-2, 3):
            for j in range(-2, 3):
                if math.hypot(i, j) < 2.6 and (i, j) not in ((-2, 0), (2, 0)): b.add(rbox(.062, .062, .02, .008), "iron", md, T(i * .1, j * .1, 0, rz=PI / 4))
        for i in (-1, 1): b.add(lathe([(0, .0015), (.026, .0015)], 16), "rubber", (.004, .004, .005), T(i * .2, 0, 0))
        e["cover"] = b.obj(f"cover{g}"); s.eyes.append(e)
        # where the skin of the lid is when the eye is shut: that is where its asphalt is not stretched
        k = s.k; c0 = k.c; k.c = {**MOOD["awake"], "blink": 1.0}; s.pose_eye(e, (0, -9, 1)); me = e["lid"].data; P = np.empty(len(me.vertices) * 3, "f4"); me.vertices.foreach_get("co", P); P = P.reshape(-1, 3); w = np.repeat(np.concatenate([np.zeros(nr), ss(.35, 1, q)]), nu); P[:, 2] -= k.z(P[:, 0], P[:, 1]) * w; k.c = c0; a = me.attributes.new("rest2", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", P.ravel())
    def pose_eye(s, e, look):
        k, m, g = s.k, s.k.c, e["g"]; pk = m.get("peek")
        if pk: m = {**m, "wake": pk[1]} if g == pk[0] else {**m, "covers": 0.0}   # peek = (side, how far): one single eye comes up out of a road that sleeps on
        if m.get("lids"): m = {**m, "up": m["lids"][g > 0]}                          # lids = (left, right): one hangs lower than the other
        w = m["wake"]; W = ss(0, 1, w); el = math.radians(lerp(90, 14, float(W))); f = np.array([0, -math.cos(el), math.sin(el)]); U = np.array([0, math.sin(el), math.cos(el)]); X = np.array([1.0, 0, 0]); tp = math.radians(m["tip"]) * float(W); X, U = math.cos(tp) * X + math.sin(tp) * U, math.cos(tp) * U - math.sin(tp) * X; R = lerp(.50, 1.13, float(W))
        C = np.array([g * EX, EY, float(k.z(g * EX, EY)) + lerp(-.61, .46, float(W))]); d2r = PI / 180; bc = -8 * float(W); bl = m.get("blink", 0); up, low = m["up"] * (1 - bl), m["low"] * (1 - bl) if m["low"] > 0 else m["low"]
        c, sn, q = e["c"], e["s"], e["q"]; A = lerp(58, 68, float(W)); bu, bd = bc + up * 50, bc - low * 36; top = sn >= 0; am = A * c * (1 - .06 * np.abs(sn)); bm = np.where(top, bc + (bu - bc) * np.abs(sn) ** .72, bc + (bd - bc) * np.abs(sn) ** .80); bm = np.where(top, np.maximum(bm, bc + (bd - bc) * np.abs(sn) ** .80 + .3), bm)
        tl = -m["tilt"] * g * c * 20 * np.where(top, 1 - .5 * bl, .35 + .15 * bl) * W; ao = lerp(56, 92, float(W)) * c; bo = np.where(top, lerp(56, 122, float(W)), lerp(56, 50, float(W))) * sn
        a = am + (ao - am) * q; b = bm + tl + (bo - bm - tl) * q; th = np.hypot(a, b) * d2r; fi = np.arctan2(b, a)
        def D(th, fi): return np.cos(th)[..., None] * f + np.sin(th)[..., None] * (np.cos(fi)[..., None] * X + np.sin(fi)[..., None] * U)
        cor = np.exp(-((np.abs(np.angle(np.exp(1j * (e["ph"] - (0 if g > 0 else PI))))) - .0) / .62) ** 2); r = 1.055 + W * (.050 * np.exp(-(q / .05) ** 2) - .060 * np.exp(-((q - .135 - .02 * e["n1"]) / .030) ** 2) * np.where(top, 1, .75) + .035 * np.exp(-((q - .20) / .05) ** 2))
        r = r + W * (.022 * np.sin(q * 62 + 2.2 * e["n1"]) * np.exp(-q * 2.6) * (q > .16) + .030 * np.sin(fi * 34 + 3 * e["n1"]) * cor * ss(.08, .2, q) * (1 - ss(.45, .8, q)) + .018 * e["n1"] * ss(0, .2, q) + .010 * e["n2"] * ss(.05, .2, q))
        S = C + R * r[..., None] * D(th, fi); ro = lerp(.30, .58, float(W)); ro = ro + (1 - ro) * q; Gx, Gy = g * EX + e["ox"] * ro, EY + e["oy"] * ro; G = np.stack([Gx, Gy, k.z(Gx, Gy) + .0025 - .007 * ss(.9, 1, q)], -1); wt = ss(lerp(.0, .34, float(W)), lerp(.15, 1.0, float(W)), q)[..., None]; P = S * (1 - wt) + G * wt
        if W > .02: v = P - C; l = np.linalg.norm(v, axis=2); mn = R * lerp(.99, 1.045 + .012 * e["n1"], float(ss(.02, .4, W))); P = C + v * (np.maximum(l, mn) / l)[..., None] # skin stays outside the ball, also at the back
        t = np.linspace(0, 1, e["nr"])[:, None]; an = np.maximum(np.hypot(am, bm + tl) - lerp(0, 2.6, float(W)) * np.sin(t * PI / 2 + PI / 2) * .5 - 1.1 * np.sin(t * PI), 0) * d2r; rr = .975 + (r[0] - .975) * (1 - np.cos(t * PI / 2)) ** .8; fm = np.arctan2(bm + tl, am) * np.ones_like(t); P = np.concatenate([C + R * rr[..., None] * D(an, fm), P]); move(e["lid"], P)
        on = m["covers"] > 1e-3; [hide(e[q], not on or (q == "film" and up < .05)) for q in ("ball", "film", "pink")]; e["film"].scale = (1 - .04 * bl,) * 3; hide(e["light"], not (on and m["glow"] > .01 and up > .02 and s.night > .02))
        d = Vector(look) - Vector(C); d.normalize(); F = Vector(f); an = d.angle(F, 0.0); lim = math.radians(34); d = F.slerp(d, lim / an) if an > lim else d
        if w < .4: d = F.slerp(d, w / .4) if d.angle(F, 0) > 1e-3 else d
        z = d; x = Vector((0, 0, 1)).cross(z); x = Vector((1, 0, 0)) if x.length < 1e-3 else x.normalized(); y = z.cross(x); Mx = Matrix((x, y, z)).transposed().to_4x4(); e["ball"].matrix_world = Matrix.Translation(C) @ Mx @ Matrix.Scale(R * .985, 4); e["C"], e["R"], e["f"] = Vector(C), R, F
        ia = np.array(-g * A * .985 * d2r); p = C + R * .955 * D(np.abs(ia), np.array(0.0 if ia > 0 else PI)) + U * R * math.sin(bc * d2r); sc = R * .075 * min(1, max(up, 0) * 2); e["pink"].matrix_world = Matrix.Translation(p) @ Matrix([(float(X[i]), float(U[i]), float(f[i])) for i in range(3)]).to_4x4() @ Matrix.Diagonal((sc * 1.5, sc * 1.1, sc * .8, 1))
        e["light"].location = Vector(C) + F * R * 1.12; e["light"].rotation_euler = (-(F + d * .6)).to_track_quat("Z", "Y").to_euler(); e["light"].rotation_euler = (F + d * .6).to_track_quat("-Z", "Y").to_euler(); e["light"].data.energy = 34 * m["glow"] * min(1.2, max(up, 0)) * s.night * float(W)
        # cover: lift, slide out, lie against the kerb like a raised eyebrow
        cv = m["covers"]; a = float(ss(0, .18, cv)); q = float(ss(.1, 1, cv)); x = g * lerp(EX, lerp(2.72, 3.12, float(W)), q); y = lerp(EY, lerp(EY + .1, EY - 1.05, float(W)), q); z = float(k.z(x, y)); nn = Vector((-(float(k.disp(x + .3, y)) - float(k.disp(x - .3, y))) / .6, -(float(k.disp(x, y + .3)) - float(k.disp(x, y - .3))) / .6, 1)).normalized()
        nn = (nn + Vector((0, -.55 * q * float(W), 0)) + Vector((-g * .10 * q, 0, 0))).normalized(); e["cover"].matrix_world = Matrix.Translation((x, y, z + .004 + a * .05 + q * (.05 + .16 * float(W)))) @ nn.to_track_quat("Z", "Y").to_matrix().to_4x4() @ Matrix.Rotation(g * q * 1.9 + .3 * g, 4, "Z")
    # ---- the mouth: two half sheets (lips), teeth, tongue, throat
    def _mouth(s):
        a = np.linspace(-PI / 2, PI / 2, 121); x = np.sin(a) * WM; x = np.unique(np.concatenate([[-3.06, -3.0, -2.94, -2.89], x, [2.89, 2.94, 3.0, 3.06]])); s.mx = x; s.nr = 9; q = np.linspace(0, 1, 44) ** 1.5; s.mq = q[:, None]; s.lips = []
        for g in (1, -1):
            rest = np.zeros((s.nr + len(q), len(x), 3)); rest[..., 0] = x; rest[s.nr:, :, 1] = g * q[:, None] * s.OY; rest[:s.nr, :, 1] = g * -.02 * np.linspace(4, .2, s.nr)[:, None]; v, f, _ = sheet(rest); f = f if g > 0 else f[:, ::-1]; row = f.min(1) // len(x); mi = (row < 5).astype("i4"); s.rims = [mi, (row < s.nr - 3).astype("i4")]; s.soft = 0; s.lips.append((g, s._skin_obj(f"lip{g}", v, f, ["road", "rim"], v, mi, np.repeat(np.concatenate([lerp(.06, 1, np.linspace(0, 1, s.nr) ** 1.6), np.ones(len(q))]), len(x))[:, None])))   # the inside of the lip gets dark towards the throat
        D, S, F = _tmpl(4); s.tD, s.tS = D, S; V, Fs, R = [], [], []; s.tx = np.array([(i - 3) * .77 for i in range(7)]); k = 0
        # teeth are grids: across x along x around
        s.tn = (26, 32); nl, na = s.tn; Pv = np.zeros((nl, na, 3)); v0, f0, _ = sheet(Pv, True); s.tt = np.linspace(0, 1, nl); s.ta = np.arange(na) * 2 * PI / na
        for g in (1, -1):
            for i in range(7): Fs.append((f0 if g > 0 else f0[:, ::-1]) + k); k += nl * na
        s.teeth = None; s.tf = np.concatenate(Fs); v = s._teeth_v(0, None, True); s.teeth = s._skin_obj("teeth", v, s.tf, ["tooth"], v)
        nk, nt = 18, 64; s.th = (nk, nt); v, f, _ = sheet(np.zeros((nk, nt, 3)), True); col = np.repeat(np.clip(1.0 - np.linspace(0, 1, nk) * 1.5, .015, 1) ** 1.6, nt)[:, None] * np.ones(3); r = np.zeros((nk, nt, 3)); a = np.arange(nt) * 2 * PI / nt; r[..., 0] = np.cos(a) * 2.8; r[..., 1] = np.sin(a) * 1.2; r[..., 2] = -np.linspace(0, 2.2, nk)[:, None]; s.throat = s._skin_obj("throat", v, f[:, ::-1], ["throat"], r.reshape(-1, 3), col=col)
        nl, na = 54, 44; s.tg = (nl, na); v, f, _ = sheet(np.zeros((nl, na, 3)), True); r = np.zeros((nl, na, 3)); a = np.arange(na) * 2 * PI / na; r[..., 0] = np.cos(a) * .8; r[..., 1] = -np.linspace(0, 2.4, nl)[:, None]; r[..., 2] = np.sin(a) * .2; s.tongue = s._skin_obj("tongue", v, f, ["tongue"], r.reshape(-1, 3))
        L = bpy.data.lights.new("mouthlight", "POINT"); L.color = (1, .42, .30); L.shadow_soft_size = .35; s.ml = link(bpy.data.objects.new("mouthlight", L)); s.ml.visible_glossy = False; s.ml.visible_camera = False
    def _lip(s, x, g):
        """where the edge of the lip is at x, its middle line, how open it is there (0..1)"""
        m = s.k.c; hw = WM * (1 - .52 * m["narrow"]); ar = np.clip(1 - (np.abs(x) / hw) ** 2.3, 0, 1) ** .55; w0 = np.clip(m["open"], 0, 1.3); yc = m["smile"] * (.98 * np.minimum(np.abs(x) / lerp(WM, hw, m["cute"]), lerp(1.1, 1.0, m["cute"])) ** 2 * lerp(1, .7, m["cute"]) - .24) * ss(0, .12, m["wake"]) * (1 - ss(2.86, 3.02, np.abs(x))); return yc + g * w0 * (1.16 if g > 0 else 1.08) * ar, yc, ar * w0
    def _lipz(s, x, q, g, op):
        if g > 0: l = .62 * op * (1 - q) ** 2 + .13 * np.minimum(op * 2.5, 1) * np.exp(-((q - .10) / .13) ** 2)
        else: l = -.14 * op * (1 - q) ** 2 + .15 * np.minimum(op * 2.5, 1) * np.exp(-((q - .13) / .14) ** 2)
        m = s.k.c; pf = m["cute"] * min(1, m["wake"])
        if pf > 1e-3: l = l + pf * (1 - ss(.78, 1.10, np.abs(x) / (WM * (1 - .52 * m["narrow"])))) * (.115 * np.exp(-((q - .060) / .050) ** 2) - .028 * np.exp(-((q - .20) / .06) ** 2))   # the puppy has real lips: two soft rolls of asphalt, also when the mouth is shut
        return l
    def _teeth_v(s, o, _, flat=False):
        nl, na = s.tn; out = []; t = s.tt; pr = np.array([(math.cos(a), math.sin(a)) for a in s.ta]); k = s.k; op = k.c["open"]
        for g in (1, -1):
            for i, x0 in enumerate(s.tx):
                L = 1.24; rnd = lerp(.012, .15, min(1, op * 2.5)); u = np.concatenate([1 - np.cos(np.linspace(0, PI / 2, 9)), np.linspace(1, L / rnd - 1, nl - 14 + 0)[1:], L / rnd - 1 + np.sin(np.linspace(0, PI / 2, 7))[1:]])[:nl] * rnd; u[-1] = L
                ed = np.minimum(u, rnd); hw = .215 - rnd + np.sqrt(np.maximum(rnd ** 2 - (rnd - ed) ** 2, 0)); big = 1 + .07 * math.sin(i * 2.3 + g) * min(1, op * 2.5); th = lerp(.03, .085, min(1, op * 2.5)); tk = th * np.sqrt(np.clip(ed / rnd, 0, 1)); tk[-1] = 0; root = .21 * min(1, op * 3) * ss(L - .55, L - .04, u)[:, None]
                cx = np.sign(pr[:, 0]) * np.abs(pr[:, 0]) ** .28; cz = np.sign(pr[:, 1]) * np.abs(pr[:, 1]) ** .45; X = x0 + (hw * big)[:, None] * cx; Zl = tk[:, None] * (cz - 1)
                if flat: Y = g * u; zz = k.z(X, np.broadcast_to(Y[:, None], X.shape)) + .004
                else:
                    _, yc, oa = s._lip(np.array(x0), g); yc, oa = float(yc), float(oa); ye, _, ov = s._lip(X, g); chx = k.c["chewx"] * math.sin(k.chew * 2 * PI) * .16 if g < 0 else 0
                    ct = k.c.get("gums", k.c["cute"]); gone = ct * (g > 0 or abs(i - 3) > 1); stand = ct - gone; keep = 0; Y = yc + g * (u * (1 - .52 * keep) + oa * (.40 + .05 * math.sin(i * 4.1 + g)) - .14 * keep * min(1, oa * 5) + gone * (.85 * oa + .06)); Yb = np.broadcast_to(Y[:, None], X.shape); out_ = np.maximum(g * (ye - Yb), 0); Ys = np.where(out_ > 0, ye, Yb); q = np.clip(g * (Ys - ye) / (s.OY - g * ye), 0, 1); base = k.z(X, Ys) + s._lipz(X, q, g, ov)
                    slope = float(k.disp(x0, .5) - k.disp(x0, -.5)); zz = base + .004 + (-(g * out_ * slope) - (.42 if g > 0 else -.10) * out_ ** 1.6); X = X + chx
                    zz = zz + min(1, oa * 3) * .02 + .014 * k.c["wake"] - root * min(1, oa * 3) - .24 * gone - .24 * keep * (1 - min(1, op * 12)) # they grow out of the asphalt; when the small mouth is shut, the lips are over them
                    if stand > 1e-3:   # the puppy's three teeth stand upright in the gum behind the lower lip. Shut, the lips cover them; the tongue pushes the middle one down
                        c_ = k.c; fit = min(1, WM * (1 - .52 * c_["narrow"]) * .60 / .77); xc = x0 * fit; Xs = xc + chx + ((hw * big) * .90 * fit ** .5)[:, None] * cx; yl, _, ol = s._lip(np.array(xc), g); yl = float(yl); zl = k.z(Xs, np.full(Xs.shape, yl)) + float(s._lipz(np.array(xc), 0.0, g, ol))
                        top = lerp(-.20, .235 + .028 * math.sin(i * 2.6), float(ss(.05, .24, op))) - .34 * (i == 3) * float(ss(.22, .55, c_["tongue"])); Zs = zl + top - .40 * u[:, None]; Ys = yl + .10 + .10 * u[:, None] - .80 * tk[:, None] * cz
                        X = lerp(X, Xs, stand); Y = lerp(np.broadcast_to(Y[:, None], X.shape), Ys, stand); zz = lerp(zz + Zl, Zs, stand); out.append(np.stack([X, Y, zz], -1).reshape(-1, 3)); continue
                out.append(np.stack([X, np.broadcast_to(Y[:, None], X.shape), zz + Zl], -1).reshape(-1, 3))
        return np.concatenate(out)
    def pose_mouth(s):
        k, m = s.k, s.k.c; x, q = s.mx, s.mq; soft = int(m["cute"] > 0)
        if soft != s.soft: s.soft = soft; [(o.data.polygons.foreach_set("material_index", s.rims[soft]), o.data.update()) for _, o in s.lips]   # the puppy has soft gums right up to the edge, the monster has asphalt there
        chx = m["chewx"] * math.sin(k.chew * 2 * PI) * .16; ring = {}
        for g, o in s.lips:
            ye, yc, oa = s._lip(x, g); Y = ye + (g * s.OY - ye) * q; X = x + (chx * (1 - q) * (1 - (x / 3.06) ** 2) if g < 0 else 0) + np.zeros_like(Y); Z = k.z(X, Y) + s._lipz(x, q, g, oa) + .0025 - .007 * ss(.93, 1, q) - .007 * ss(3.0, 3.05, np.abs(x)); ring[g] = np.stack([X[0], Y[0], Z[0]], -1)
            r = np.linspace(1, 0, s.nr)[:, None][:-1]; an = r * PI * .62; bk = np.minimum(oa * 3, 1); Yr = Y[0] + g * bk * (-.10 * np.sin(an * 1.6) + .16 * r ** 2); Zr = Z[0] - .30 * (1 - np.cos(an)) * (.4 + .6 * bk) - .01 * r
            r0 = np.stack([np.broadcast_to(X[0], Yr.shape), Yr, Zr], -1); P = np.concatenate([r0, np.stack([X[:1], Y[:1], Z[:1]], -1), np.stack([X, Y, Z], -1)[1:]]); P = np.concatenate([P[:1], P]) if len(P) < s.nr + len(q) else P; move(o, P)
        move(s.teeth, s._teeth_v(m["open"], None)); op = m["open"]; on = op > .012; hide(s.throat, not on); hide(s.tongue, op < (.012 if m["tongue"] > .05 else .09)); hide(s.ml, not on); s.ml.data.energy = 0
        if not on: return
        nk, nt = s.th; a = np.arange(nt) * 2 * PI / nt; hw = WM * (1 - .52 * m["narrow"]); cx = np.cos(a) * hw * 1.0; up = np.interp(cx, x, ring[1][:, 1]), np.interp(cx, x, ring[1][:, 2]); lo = np.interp(cx, x, ring[-1][:, 1]), np.interp(cx, x, ring[-1][:, 2]); f = np.sin(a) >= 0; oy, oz = np.where(f, up[0], lo[0]), np.where(f, up[1], lo[1])
        t = np.linspace(0, 1, nk)[:, None]; P = np.empty((nk, nt, 3)); cy = .15; zc = float(k.z(0, .2)); sc = 1.06 + .10 * np.sin(t * PI) - .75 * t ** 2; P[..., 0] = cx * sc; P[..., 1] = cy + (oy + np.where(f, .16, -.16) - cy) * sc + 1.15 * t ** 1.5; P[..., 2] = oz - .20 - 1.9 * t ** .9 * (1 - .35 * t); P[..., 2] = P[..., 2] * (1 - t * .5) + (zc - 2.0) * t * .5; move(s.throat, P)
        # tongue: from the throat over the lower teeth; tongue=1 hangs out over the lip
        nl, na = s.tg; tg = m["tongue"]; lo = ring[-1]; il = len(x) // 2; ly, lz = lo[il, 1], lo[il, 2]; p0 = np.array([0, 1.25, zc - 1.15]); p1 = np.array([0, .75, zc - .10 + .25 * op]); tipy = lerp(ly + .55, ly - .62, float(ss(0, .8, tg))); p2 = np.array([0, lerp(.1, ly + .25, tg), lz + lerp(-.22, .20, tg)]); p3 = np.array([0, tipy, lz + lerp(-.34, -.23, tg) - .02])
        p3 = p3 + np.array([0, 0, .36 * float(ss(.15, .35, tg) * (1 - ss(.65, .92, tg)))])   # on its way out it goes over the lip, not through it
        if tg > .3: p2 = p2 + np.array([0, 0, .06 * tg])
        cv = curve([p0, p1, p2, p3], nl); lick = m.get("lick"); tt = np.linspace(0, 1, nl)
        if lick and lick[0] > 1e-3: cv = s.lick_path(lick, (0, 1.35, zc - 1.6), (0, .70, zc - .38), ly, lz, nl)   # the root is deep down in the dark
        wd =lerp(1.0, .62, min(1, tg)) * np.minimum(.84, hw * .52) * (.70 + .38 * np.sin(np.clip(tt * 1.1, 0, 1) * PI * .75)) * np.sqrt(np.clip(1 - ((tt - .80) / .2).clip(0, 1) ** 2.4, 0, 1)); th = lerp(.19, .13, min(1, tg)) * np.sqrt(np.clip(1 - ((tt - .86) / .14).clip(0, 1) ** 2, 0, 1)); a = np.arange(na) * 2 * PI / na; tn = np.gradient(cv, axis=0); tn /= np.linalg.norm(tn, axis=1)[:, None]; nm = np.stack([tn[:, 0] * 0, tn[:, 2], -tn[:, 1]], 1); sd = np.tile([1.0, 0, 0], (nl, 1))
        if lick and lick[0] > 1e-3: # it bends sideways now, so its own left and right travel along with it
            q = np.array([1.0, 0, 0])
            for i in range(nl): q = q - tn[i] * (q @ tn[i]); q /= np.linalg.norm(q); sd[i] = q
            # past the lip it turns onto its edge, so that it can lie flat against the thing it wraps round, with the groove outside
            hi = np.array([0, 0, 1.0]) - tn * tn[:, 2:3]; hi /= np.maximum(np.linalg.norm(hi, axis=1), 1e-3)[:, None]; tw = np.maximum.accumulate(ss(.10, 1.10, ly - cv[:, 1]))[:, None]; sd = (1 - tw) * sd + tw * hi; sd = sd - tn * (sd * tn).sum(1)[:, None]; sd /= np.linalg.norm(sd, axis=1)[:, None]
            nm = np.cross(tn, sd); wd = np.minimum(.84, hw * .52) * lerp(.72, .50, tt) * (1 - .55 * ss(.62, 1, tt)) * np.sqrt(np.clip(1 - ((tt - .88) / .12).clip(0, 1) ** 2.2, 0, 1)); th = lerp(.12, .055, ss(.25, .8, tt)) * np.sqrt(np.clip(1 - ((tt - .93) / .07).clip(0, 1) ** 2, 0, 1)); fold = -.17 * tw[:, 0]   # wide and flat, thinner towards the tip; where it lies against the thing, its edges fold round it
        else: fold = np.zeros(nl)
        c, sn = np.cos(a), np.sin(a); X = wd[:, None] * _pw(c, .8); gr = np.where(sn > 0, 1 - .42 * np.exp(-(c / .16) ** 2) * ss(.1, .3, tt)[:, None] * (1 - ss(.62, .88, tt)[:, None]), 1.0); hh = th[:, None] * _pw(sn, .8) * gr + (.10 * (1 - ss(.55, .85, tt)) - .10 * ss(.6, .95, tt) + fold)[:, None] * (np.abs(c) ** 2) * wd[:, None]; P = cv[:, None] + hh[..., None] * nm[:, None] + X[..., None] * sd[:, None]; P[..., 0] += chx * .5 + m["side"] * (1 - min(1, lick[0] * 4) if lick else 1) * (.95 * ss(.35, 1, tt) ** 1.3)[:, None]; s.tongue.visible_shadow = True; move(s.tongue, P)
        s.ml.location = (0, .55, zc - .25 + .2 * op); s.ml.data.energy = 7 * op * (.35 + .65 * s.night)
    @staticmethod
    def lick_path(lick, p0, p1, ly, lz, n):
        """lick = (how far out 0..1, then points x, y, z it goes through after the lip, the last one is where the tip lands)"""
        q = np.array(lick[1:], "f8").reshape(-1, 3); full = curve([p0, p1, (0, ly + .25, lz + .24), *q], 260); d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))]); i = int(np.argmin(np.linalg.norm(full - np.array([0, ly + .25, lz + .24]), axis=1)))
        u = np.linspace(0, lerp(d[i], d[-1], min(1, lick[0])), n); return np.stack([np.interp(u, d, full[:, j]) for j in range(3)], 1)
    night = 1.0
    def pose(s, look):
        r = s.k; z = r.z(np.clip(s.rx, -3.199, 3.199), np.minimum(s.ry, 12.89)); move(s.road, np.stack([s.rx, s.ry, z], 1))
        for e in s.eyes: s.pose_eye(e, look)
        c = r.c; v = c["glow"] * c["wake"] * min(1, max(0, c["up"]) * 1.6) * (1 - .9 * c.get("blink", 0)) * s.night; hide(s.fg, v < .01); s.fg.location = (0, 1.2, float(r.z(0, EY)) + 1.5); s.fg.data.energy = 95 * v
        v = c.get("blink", 0) * c["covers"] * min(1, c["wake"]) * s.night; hide(s.lm, v < .01); p, q = Vector((-3.2, -2.2, 6.2)), Vector((0, 4, float(r.z(0, EY)) + .2)); s.lm.location = p; s.lm.rotation_euler = (p - q).to_track_quat("Z", "Y").to_euler(); s.lm.data.energy = 330 * v
        turn("clean", c["clean"] * min(1, c["wake"])); turn("red", 1 - c["clean"] * min(1, c["wake"])); turn("seam", lerp(2.93, WM * (1 - .52 * c["narrow"]) + .04, c["cute"] * min(1, c["wake"])))
        s.pose_mouth(); pt = c.get("paint", 1.0); turn("paint", pt); hide(s.teeth, pt <= 0); turn("awake", min(1, r.c["wake"])); turn("pupil", max(.05, min(.93, r.c["pupil"]))); turn("glow", r.c["glow"] * (.25 + .75 * s.night)); turn("open", min(1, r.c["open"] * 2.5))

# =====================================================================================================================
#  small parts everybody uses
# =====================================================================================================================
RNG = random.Random(7)
WHITE, CREAM, DARK, OAK, BRASSC, GREEN = rgb("e9e2d2"), rgb("efdcb4"), (.03, .032, .036), rgb("8a5a34"), (.78, .50, .16), rgb("4f7a35")
def jit(c, a=.12): k = 1 + RNG.uniform(-a, a); return tuple(min(1, max(0, q * k * (1 + RNG.uniform(-a, a) * .35))) for q in c)
def basis(x, y, z, o): m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, o; return m
def beam(b, p, q, w, h, m="wood", col=WHITE, up=(0, 0, 1), r=.012):
    p, q = np.array(p, "f8"), np.array(q, "f8"); d = q - p; L = np.linalg.norm(d); x = d / L; y = np.cross(up, x); y /= np.linalg.norm(y); b.add(rbox(L, w, h, r), m, col, basis(x, y, np.cross(x, y), (p + q) / 2))
LEAF = np.array([[0, 0, 0], [.36, .5, .10], [0, 1, 0], [-.36, .5, .10]]), np.array([[0, 1, 2, 3]]), np.array([[0, 0, 1.0]] * 4)
def leaves(b, P, Nr, size, col, var=.35, loose=.9):
    r = np.random.default_rng(len(P) + int(abs(P[0]).sum() * 1000)); k = len(P); z = Nr + r.normal(size=(k, 3)) * loose; z /= np.linalg.norm(z, axis=1)[:, None]; x = np.cross(r.normal(size=(k, 3)), z); x /= np.linalg.norm(x, axis=1)[:, None]; sz = size * r.uniform(.65, 1.35, k)[:, None]
    M = np.zeros((k, 4, 4)); M[:, 3, 3] = 1; M[:, :3, 0] = x * sz; M[:, :3, 1] = np.cross(z, x) * sz; M[:, :3, 2] = z * sz; M[:, :3, 3] = P; c = np.array(col) * (1 + r.uniform(-var, var, k))[:, None]; c[:, 0] *= 1 + r.uniform(-.2, .5, k); b.many(LEAF, M, c.clip(0, 1), "leaf", nrm=Nr * .8 + z * .45)
def blob(b, c, rad, n, size, col=GREEN, core=True):
    r = np.random.default_rng(int(abs(sum(c)) * 977) + n); d = r.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; w = 1 + .16 * np.sin(d[:, :1] * 7 + c[0]) * np.cos(d[:, 2:] * 6 + c[1]); P = np.array(c) + d * np.array(rad) * w * r.uniform(.84, 1.06, (n, 1)); leaves(b, P, d, size, col)
    if core: v, f, _ = ball(1, 16); b.add((v * np.array(rad) * .84, f, None), "leaf", tuple(q * .28 for q in col), T(*c))
def hedge(b, x, y, z, lx, ly, lz, col=GREEN, flowers=None):
    n = int(620 * (lx * ly + 2 * lz * (lx + ly))); r = np.random.default_rng(int(abs(x * 31 + y * 77) * 10) + 3); h = np.array([lx, ly, lz]) / 2; d = r.uniform(-1, 1, (n, 3)); a = r.choice(3, n, p=np.array([ly * lz, lx * lz, lx * ly]) / (ly * lz + lx * lz + lx * ly)); d[np.arange(n), a] = np.sign(d[np.arange(n), a]); q = np.sign(d) * np.abs(d) ** 5 ; q /= np.linalg.norm(q, axis=1)[:, None]
    P = d * h * (1 - .07 * (np.abs(d) > .85).sum(1, keepdims=True)) + r.normal(size=(n, 3)) * .018 + np.array([x, y, z + lz / 2]); P[:, 2] += .03 * np.sin(P[:, 1] * 4 + x); leaves(b, P, q, .062, col); b.add(rbox(lx * .92, ly * .95, lz * .94, .08), "leaf", tuple(c * .25 for c in col), T(x, y, z + lz / 2))
    if flowers: flower(b, P[(q[:, 2] > .3)][::9][:60], flowers)
def flower(b, P, col, r=.024):
    v, f, _ = ball(1, 8)
    for p in P: k = r * RNG.uniform(.7, 1.3); b.add((v * (k, k, k * .7), f, None), "satin", jit(col, .2), T(*p))
def bush_pot(b, x, y, z, s=1, col=None, flowers=None, pot=None):
    b.add(lathe([(0, 0), (.09, 0), (.13, .17), (.15, .175), (.15, .21), (.125, .21), (.12, .18), (0, .18)], 24), "stone", pot or jit(rgb("b5603c")), T(x, y, z, s=s)); c = (x, y, z + .32 * s); blob(b, c, (.17 * s, .17 * s, .17 * s), 170, .06 * s, col or GREEN)
    if flowers: a = np.random.default_rng(int(abs(x * y) * 99)).normal(size=(14, 3)); a[:, 2] = abs(a[:, 2]); a /= np.linalg.norm(a, axis=1)[:, None]; flower(b, np.array(c) + a * .18 * s, flowers, .026 * s)

# =====================================================================================================================
#  houses. Built around their own origin: the front looks to -y, the door side is y=0
# =====================================================================================================================
def spans(a, c, holes): # interval minus holes
    out = [(a, c)]
    for h0, h1 in holes: out = [q for (p0, p1) in out for q in ((p0, min(p1, h0)), (max(p0, h1), p1)) if q[1] - q[0] > .012]
    return out
def facade(b, M, w, H, rise, holes, style, col, z0=.3):
    M = np.asarray(M); hw = lambda z: w / 2 if z <= H or not rise else w / 2 * max(0, 1 - (z - H) / rise); hs = [(x - ww / 2, x + ww / 2, z - h / 2, z + h / 2) for x, z, ww, h in holes]; top = H + (rise or 0); zs = sorted({z0, H, top} | {q for h in hs for q in h[2:]}); back = {"board": ("woodv", tuple(q * .45 for q in col)), "brick": ("plaster", (.40, .36, .31)), "plaster": ("plaster", col)}[style]
    for a, c in zip(zs, zs[1:]):
        if c - a < .004: continue
        k0, k1 = hw(a), hw(c)
        for p, q in spans(-k0, k0, [h[:2] for h in hs if h[2] < (a + c) / 2 < h[3]]): b.add(quad((p, 0, a), (q, 0, a), (k1 if q == k0 else q, 0, c), (-k1 if p == -k0 else p, 0, c)), back[0], back[1], M, seed=.5)
    if style == "board":
        ph = .165; n = int((top - z0) / ph)
        for i in range(n):
            z = z0 + (i + .5) * ph; k = hw(z + ph * .35)
            if k < .1: continue
            for p, q in spans(-k, k, [h[:2] for h in hs if h[2] - .02 < z < h[3] + .02]):
                cut = [p, q] if q - p < 1.6 else [p, p + (q - p) * RNG.uniform(.3, .7), q]
                for u, v in zip(cut, cut[1:]): b.add(rbox(v - u - .004, .036, ph + .022, .010), "wood", jit(col, .06), M @ T((u + v) / 2, -.016 + RNG.uniform(-.002, .002), z, rx=-.10, ry=RNG.uniform(-.002, .002)))
    if style == "brick":
        Ms, C = [], []; ph, pl = .118, .27
        for i in range(int((top - z0) / ph)):
            z = z0 + (i + .5) * ph; k = hw(z + .05)
            for p, q in spans(-k, k, [h[:2] for h in hs if h[2] - .03 < z < h[3] + .03]):
                x = p - (pl / 2 if i % 2 else 0) + .0
                while x < q:
                    u, v = max(p, x), min(q, x + pl)
                    if v - u > .05: Ms.append(M @ T((u + v) / 2, -.008 + RNG.uniform(-.007, .005), z, ry=RNG.uniform(-.012, .012), s=((v - u) / pl, 1, 1))); C.append(jit(col, .22))
                    x += pl
        b.many(rbox(pl - .016, .06, ph - .015, .012), Ms, C, "brick")
    if style == "plaster": # places where it came off
        for _ in range(2):
            x, z = RNG.uniform(-w * .42, w * .42), RNG.uniform(z0 + .25, z0 + .7)
            if any(h[0] - .35 < x < h[1] + .35 and h[2] - .2 < z < h[3] + .2 for h in hs): continue
            for i in range(-2, 3):
                for j in range(-2, 3):
                    if i * i + j * j < 4.5: b.add(rbox(.19, .05, .085, .012), "brick", jit(rgb("a4553a"), .2), M @ T(x + i * .2 + (j % 2) * .1, -.008, z + j * .1))
def panel(b, O, U, V, Lu, Lv, col):
    O, U, V = [np.array(q, "f8") for q in (O, U, V)]; Nn = np.cross(U, V); v, f, n = rbox(.292, .37, .042, .018); v = v.copy(); low = v[:, 1] < 0; v[low, 1] -= .05 * (1 - (v[low, 0] / .146) ** 2); R = basis(U, V, Nn, (0, 0, 0)); Ms, C = [], []; nu = max(1, round(Lu / .30)); nv = max(1, round(Lv / .25)); du, dv = Lu / nu, Lv / nv
    b.add(rbox(Lu, Lv, .07, .01), "wood", (.09, .06, .045), basis(U, V, Nn, O + U * Lu / 2 + V * Lv / 2 - Nn * .03))
    for j in range(nv):
        for i in range(nu + j % 2):
            u = (i + (0 if j % 2 else .5)) * du; wd = 1.0
            if j % 2 and i in (0, nu): u = du * .25 if i == 0 else Lu - du * .25; wd = .5
            m = R @ T(0, 0, 0, rx=.12 + RNG.uniform(-.02, .02), rz=RNG.uniform(-.03, .03), s=(wd * du / .30, 1, 1)); m[:3, 3] = O + U * u + V * ((j + .5) * dv) + Nn * (.038 + RNG.uniform(0, .006)); Ms.append(m); C.append(jit(col, .25))
    b.many((v, f, n), Ms, C, "tile")
def ridge(b, p, q, col):
    p, q = np.array(p, "f8"), np.array(q, "f8"); n = max(1, round(np.linalg.norm(q - p) / .3))
    for i in range(n): a, c = p + (q - p) * i / n, p + (q - p) * (i + 1.12) / n; b.add(tube([a, c], .075, 12), "tile", jit(col, .2))

class Win: pass
WARM = [(1.0, .56, .22), (1.0, .64, .30), (1.0, .48, .18), (1.0, .70, .40), (1.0, .60, .34)]
LOOSE = {}   # the shutter of number nine that hangs on one nail
def window(b, M, w, h, frame=WHITE, shutter=None, box=None, seed=0, room=True, style=0, loose=False):
    M = np.asarray(M); t = .075
    for x in (-1, 1): b.add(rbox(t, .13, h + 2 * t, .014), "woodv", frame, M @ T(x * (w / 2 + t / 2), -.02, 0))
    b.add(rbox(w + 2 * t + .06, .15, t + .02, .016), "wood", frame, M @ T(0, -.03, h / 2 + t / 2 + .01)); b.add(rbox(w + 2 * t + .14, .20, .05, .018), "wood", frame, M @ T(0, -.06, -h / 2 - .03))
    for x in (-1, 1): b.add(rbox(.045, .04, h, .01), "woodv", frame, M @ T(x * (w / 2 - .02), .015, 0)); b.add(rbox(w, .04, .045, .01), "wood", frame, M @ T(0, .015, x * (h / 2 - .02)))
    b.add(rbox(.032, .035, h, .009), "woodv", frame, M @ T(0, .012, 0)); b.add(rbox(w, .03, .028, .008), "wood", frame, M @ T(0, .012, h * .12)); b.add(quad((-w / 2, .02, -h / 2), (w / 2, .02, -h / 2), (w / 2, .02, h / 2), (-w / 2, .02, h / 2)), "glass", (1, 1, 1), M)
    if shutter:
        for x in (-1, 1):
            S = M @ T(x * (w / 2 + t + .19), -.05, 0, rz=x * .10); q = b
            if loose and x > 0: q = B(); LOOSE["at"] = S; LOOSE["b"] = q; S = np.eye(4)
            q.add(rbox(.32, .035, h + .08, .012), "woodv", shutter, S)
            for i in range(int(h / .10)): q.add(rbox(.24, .02, .062, .007), "wood", jit(shutter, .08), S @ T(0, -.022, -h / 2 + .09 + i * .10, rx=.45))
    if box:
        b.add(rbox(w + .05, .19, .15, .02), "wood", jit(rgb("7d5a3c"), .2), M @ T(0, -.19, -h / 2 - .13)); r = np.random.default_rng(seed + 5); n = 130; P = np.stack([r.uniform(-w / 2, w / 2, n), -.19 + r.normal(size=n) * .06, -h / 2 - .02 + abs(r.normal(size=n)) * .07], 1); Nr = np.tile([0, -.5, .85], (n, 1)); R = M[:3, :3]; P = P @ R.T + M[:3, 3]; leaves(b, P, Nr @ R.T, .075, GREEN); flower(b, P[::5] + (0, 0, .03), box, .03)
    if not room: return None
    r = random.Random(seed * 13 + 1); rb = B(); W, D = w + .5, .62; Hh = h + .24; lamp = np.array([r.uniform(-.3, .3) * w, .42, r.choice([-.12, .18]) * h]); wall = r.choice([(.95, .62, .36), (.80, .70, .45), (.75, .55, .50), (.62, .68, .52), (.90, .50, .36)])
    def put(part, col, m=None, k=1.0, fl=.30):
        v, f, _ = part; v = np.asarray(v); v = v if m is None else v @ m[:3, :3].T + m[:3, 3]; q = fl + 1.0 * np.exp(-((v - lamp) ** 2).sum(1) / .16) + .16 * np.exp(-((v - lamp) ** 2).sum(1) / .9); rb.add((v, f, None), "room", np.array(col)[None] * q[:, None] * k)
    gx, gz = np.meshgrid(np.linspace(-W / 2, W / 2, 15), np.linspace(-Hh / 2, Hh / 2, 13)); put(sheet(np.stack([gx, gx * 0 + D, gz], -1)), wall)
    for i in range(7): put(rbox(.018, .01, Hh, .004), tuple(q * .72 for q in wall), T(-W / 2 + (i + .5) * W / 7, D - .005, 0))
    g, k = np.meshgrid(np.linspace(.08, D, 5), np.linspace(-Hh / 2, Hh / 2, 9))
    for x in (-1, 1): put(sheet(np.stack([g * 0 + x * W / 2, g, k], -1)), tuple(q * .7 for q in wall))
    g, k = np.meshgrid(np.linspace(-W / 2, W / 2, 9), np.linspace(.08, D, 5)); put(sheet(np.stack([g, k, g * 0 - Hh / 2], -1)), (.45, .25, .13)); put(sheet(np.stack([g, k, g * 0 + Hh / 2], -1)), (.9, .8, .65))
    put(lathe([(.10, -.06), (.055, .07)], 20), (2.2, 1.7, 1.0), T(*lamp), 1.4); put(tube([lamp + (0, 0, -.07), lamp + (0, 0, -.30)], .012, 8), (.3, .2, .1)); put(rbox(.5, .25, .04, .01), (.35, .2, .1), T(lamp[0], .45, lamp[2] - .31)); put(rbox(.42, .2, .5, .01), (.28, .15, .08), T(lamp[0], .45, lamp[2] - .58))
    s = -1 if lamp[0] > 0 else 1; kind = (seed + style) % 5
    if kind in (0, 3): # books
        for j in range(3):
            z = -h * .3 + j * .27; put(rbox(.5, .14, .02, .005), (.4, .24, .12), T(s * w * .32, D - .08, z)); x = -.22
            while x < .2: q = r.uniform(.022, .05); hh = r.uniform(.12, .2); put(rbox(q, .11, hh, .004), r.choice([(.8, .2, .12), (.15, .35, .45), (.85, .7, .4), (.3, .5, .25), (.6, .3, .5)]), T(s * w * .32 + x + q / 2, D - .08, z + .012 + hh / 2, ry=r.uniform(-.06, .06)), 1.3); x += q + .004
    if kind in (1, 4): # a picture and a clock
        put(rbox(.3, .02, .24, .008), (.5, .3, .1), T(s * w * .28, D - .02, .1)); put(rbox(.25, .02, .19, .004), (.35, .6, .75), T(s * w * .28, D - .028, .1)); put(ball(.045, 12), (1, .85, .3), T(s * w * .28 + .05, D - .03, .13, s=(1, .2, 1)))
    if kind in (0, 2): # a cat on the sill, looking out
        c = (.07, .05, .05) if seed % 2 else (.42, .19, .06); x = s * w * .18; z = -h / 2 + .02; put(ball(.09, 28), c, T(x, .11, z + .10, s=(.8, .7, 1.15)), 1, .12); put(ball(.062, 28), c, T(x + .01, .10, z + .245), 1, .12); [put(lathe([(.024, 0), (.002, .045)], 8), c, T(x + .01 + q * .035, .10, z + .285, ry=q * .25), 1, .12) for q in (-1, 1)]; put(tube(curve([(x, .12, z + .03), (x + .12, .1, z + .02), (x + .17, .1, z + .08)], 14), .014, 10), c, None, 1, .12)
    if kind in (1, 3): # a plant on the sill
        x = s * w * .24; z = -h / 2 + .02; put(lathe([(0, 0), (.04, 0), (.055, .09), (0, .09)], 14), (.7, .3, .18), T(x, .12, z), 1, .4)
        for i in range(9): a = i * 2.4; put(tube(curve([(x, .12, z + .08), (x + math.cos(a) * .05, .12 + math.sin(a) * .02, z + .2), (x + math.cos(a) * .12, .12 + math.sin(a) * .04, z + .19 + .015 * (i % 4))], 7), [.004, .010, .018, .022, .018, .010, .002], 6), (.12, .28, .08), None, 1, .35)
    cc = r.choice([(.95, .78, .55), (.85, .42, .30), (.55, .62, .50), (.90, .65, .30)]); op = r.uniform(.17, .30)
    for x in (-1, 1): # curtains, and the light that shines through them
        u, v = np.meshgrid(np.linspace(0, 1, 34), np.linspace(0, 1, 12)); wd = w * op * (.62 + .38 * np.abs(v - .32) ** .8 * 1.4); put(sheet(np.stack([x * (w / 2 + .03 - u * wd), .085 + .018 * np.sin(u * 26 + v * 1.2) * (1.1 - .5 * v), -h / 2 - .02 + v * (h + .06)], -1)[:, ::x]), cc, None, 1, .24)
    if kind == 4: v, u = np.meshgrid(np.linspace(h * .22, h / 2 + .02, 6), np.linspace(-w / 2, w / 2, 20), indexing="ij"); put(sheet(np.stack([u, .07 + u * 0, v + .012 * np.cos(u * 40) * (v < h * .24)], -1)), (.95, .85, .62), None, 1, .35)
    q = Win(); q.room = rb; q.M = M; q.w, q.h = w, h; q.tint = r.choice(WARM); return q
def door(b, M, col, w=.84, h=1.78, leaf=True, canopy=0, roofcol=(.3, .1, .08)):
    M = np.asarray(M)
    for x in (-1, 1): b.add(rbox(.10, .16, h + .1, .016), "woodv", WHITE, M @ T(x * (w / 2 + .05), -.02, h / 2 + .03))
    b.add(rbox(w + .30, .19, .12, .02), "wood", WHITE, M @ T(0, -.03, h + .09))
    for i, (d, z) in enumerate(((.36, -.06), (.70, -.18))): b.add(rbox(w + .3 + i * .3, d, .12, .025), "stone", rgb("a89f92"), M @ T(0, -d / 2 + .02, z))
    b.add(rbox(.62, .28, .025, .01), "cloth", rgb("8a6a42"), M @ T(0, -.19, .012, rz=.05))
    if leaf: door_leaf(b, M @ T(0, .04, 0), col, w, h)
    if canopy:
        for x in (-1, 1): b.add(tube(curve([(x * w * .62, -.02, h - .12), (x * w * .62, -.25, h - .02), (x * w * .62, -.44, h + .20)], 10), .022, 8), "iron", DARK, M)
        c, q = math.cos(.5), math.sin(.5); R = M[:3, :3]; panel(b, M[:3, 3] + R @ np.array([-w * .85, -.52, h + .18]), R @ np.array([1, 0, 0]), R @ np.array([0, c, q]), w * 1.7, .62, roofcol)
def door_leaf(b, M, col, w=.84, h=1.78):
    M = np.asarray(M); b.add(rbox(w, .06, h, .014), "woodv", col, M @ T(0, 0, h / 2))
    for x in (-1, 1):
        for z, k in ((.40, .5), (.92, .32)): b.add(rbox(w * .34, .03, k, .012), "woodv", jit(col, .1), M @ T(x * w * .22, -.028, z))
    b.add(rbox(w * .72, .035, .46, .02), "woodv", WHITE, M @ T(0, -.02, h - .36)); b.add(rbox(w * .64, .04, .38, .016), "bulb", (.75, .52, .30), M @ T(0, -.022, h - .36)); b.add(rbox(.025, .05, .4, .006), "woodv", WHITE, M @ T(0, -.026, h - .36))
    b.add(ball(.034, 16), "brass", BRASSC, M @ T(w * .38, -.075, .88)); b.add(rbox(.2, .02, .05, .006), "brass", BRASSC, M @ T(0, -.036, 1.18)); b.add(lathe([(.02, 0), (.045, .01), (.02, .025)], 16), "brass", BRASSC, M @ T(w * .38, -.03, .88, rx=PI / 2))
def number(b, M, s, k=1.0): b.add(lathe([(0, .014), (.115, .014), (.13, .008), (.13, -.01), (0, -.01)], 32), "satin", CREAM, M @ T(0, 0, 0, rx=PI / 2, s=k)); b.add(text(s, .19, .006), "satin", (.03, .05, .11), M @ T(0, -.02 * k, 0, rx=PI / 2, s=k))
def chimney(b, x, y, z, h, col):
    Ms, C = [], []
    for i in range(int(h / .11)):
        for j in range(8): a = [(-.13, -.19, 0), (.13, -.19, 0), (.19, -.0, 1), (.19, .0, 1), (.13, .19, 0), (-.13, .19, 0), (-.19, .0, 1), (-.19, 0, 1)][j]; Ms.append(T(x + a[0], y + a[1], z + (i + .5) * .11, rz=a[2] * PI / 2 + RNG.uniform(-.03, .03))); C.append(jit(col, .25))
    b.many(rbox(.25, .10, .098, .012), Ms, C, "brick"); b.add(rbox(.32, .32, h, .01), "plaster", (.3, .27, .24), T(x, y, z + h / 2)); b.add(rbox(.58, .58, .08, .025), "stone", rgb("9a8f82"), T(x, y, z + h + .02))
    for q in (-.12, .12): b.add(lathe([(.075, 0), (.085, .05), (.065, .2), (.082, .23), (.082, .26), (.05, .26), (.05, .1)], 20), "tile", rgb("b4613c"), T(x + q, y, z + h + .05))

# id: (x of the middle, y, turn), w, d, storeys end, roof, walls, colours, door x, windows (x, z, w, h)
SPEC = {
 1: dict(at=(-5.8, -5.0), w=4.5, d=4.6, H=4.35, roof="front", rise=2.0, style="board", col=rgb("d9a23c"), rc=rgb("6d3b2e"), door=1.35, dc=rgb("2f5d62"), sh=rgb("38666b"), wins=[(-.75, 1.55, 1.25, 1.05), (-1.1, 3.45, .8, 1.0), (1.05, 3.45, .8, 1.0), (0, 5.2, .55, .6)], fl=rgb("d8412f")),
 2: dict(at=(5.8, -4.9), w=4.7, d=4.4, H=4.3, roof="side", rise=1.75, style="plaster", col=rgb("dd7f60"), rc=rgb("4b5560"), door=-1.45, dc=rgb("f0d9a0"), sh=rgb("f1e3c4"), wins=[(.55, 1.5, .85, 1.0), (1.65, 1.5, .85, 1.0), (-1.3, 3.4, .8, .95), (.05, 3.4, .8, .95), (1.45, 3.4, .8, .95)], fl=rgb("f3e6d0"), dormer=[.0]),
 3: dict(at=(-5.8, .2), w=4.7, d=5.2, H=4.65, roof="front", rise=2.0, style="board", col=rgb("6fa3ad"), rc=rgb("8c4632"), door=-1.7, dc=rgb("c8472f"), sh=rgb("e6d6b0"), wins=[(.65, 1.5, 1.2, 1.05), (.55, 3.62, 1.2, 1.12), (-1.70, 3.62, .55, .85), (0, 5.5, .5, .55)], fl=rgb("f2c23a")),
 4: dict(at=(5.8, .1), w=4.6, d=4.6, H=4.4, roof="side", rise=1.9, style="brick", col=rgb("b0533a"), rc=rgb("3f4a45"), door=1.4, dc=rgb("e2b23c"), sh=None, wins=[(-1.45, 1.5, .85, 1.05), (-.25, 1.5, .85, 1.05), (-1.35, 3.45, .85, 1.0), (.05, 3.45, .85, 1.0), (1.4, 3.45, .75, 1.0)], fl=rgb("e27f9a"), dormer=[-1.0, 1.0]),
 5: dict(at=(-5.8, 5.4), w=4.6, d=4.4, H=4.2, roof="side", rise=1.9, style="plaster", col=rgb("e3a7a0"), rc=rgb("7a3a33"), door=1.4, dc=rgb("5a7a4e"), sh=rgb("7d9a6a"), wins=[(-1.2, 1.5, 1.3, 1.0), (-1.45, 3.35, .8, .95), (0, 3.35, .8, .95), (1.45, 3.35, .8, .95)], fl=rgb("f4efe2"), dormer=[.0]),
 6: dict(at=(5.8, 5.3), w=4.5, d=4.8, H=4.3, roof="front", rise=2.2, style="board", col=rgb("d8773a"), rc=rgb("51403c"), door=-1.3, dc=rgb("2e4a63"), sh=None, wins=[(.75, 1.5, 1.35, 1.05), (-.95, 3.45, .8, 1.0), (.95, 3.45, .8, 1.0), (0, 5.2, .6, .65)], fl=rgb("e8c33a")),
 7: dict(at=(-5.8, 10.5), w=4.7, d=4.6, H=4.5, roof="front", rise=2.1, style="plaster", col=rgb("e6c376"), rc=rgb("66483a"), door=-1.4, dc=rgb("8c3a34"), sh=rgb("8c3a34"), wins=[(.75, 1.5, 1.25, 1.05), (-1.0, 3.5, .8, 1.0), (1.0, 3.5, .8, 1.0), (0, 5.4, .55, .6)], fl=rgb("c94a6a")),
 8: dict(at=(5.8, 10.4), w=4.6, d=4.6, H=4.35, roof="side", rise=1.9, style="board", col=rgb("a8b27c"), rc=rgb("7c4030"), door=1.4, dc=rgb("d9813a"), sh=rgb("f0e4c8"), wins=[(-1.1, 1.5, 1.25, 1.05), (-1.45, 3.4, .8, 1.0), (0, 3.4, .8, 1.0), (1.45, 3.4, .8, 1.0)], fl=rgb("e05a35"), dormer=[.0]),
 9: dict(at=(0, 16.4), w=4.9, d=4.6, H=4.35, roof="front", rise=2.3, style="board", col=rgb("b79ac4"), rc=rgb("5b4a66"), door=0, dc=rgb("f0dfb8"), sh=rgb("f3ecdc"), wins=[(-1.6, 1.5, .85, 1.05), (1.6, 1.5, .85, 1.05), (-1.15, 3.45, .85, 1.0), (1.15, 3.45, .85, 1.0), (0, 5.3, .65, .7)], fl=rgb("e9b0c8"))}

def house(i, sp):
    w, d, H, rise = sp["w"], sp["d"], sp["H"], sp["rise"]; f, b = B(), B(); dx = sp["door"]; holes = [(dx, .3 + .89, .84, 1.78)] + [q[:4] for q in sp["wins"]]; fr = sp["roof"] == "front"; col, rc = sp["col"], sp["rc"]; wins = []
    facade(f, np.eye(4), w, H, rise if fr else 0, holes, sp["style"], col); st = "plaster" if sp["style"] == "brick" else sp["style"]
    for q, x in ((-1, -w / 2), (1, w / 2)): facade(b, T(x, d / 2, 0, rz=q * PI / 2), d, H, 0 if fr else rise, [], sp["style"], col)
    b.add(quad((w / 2, d, .1), (-w / 2, d, .1), (-w / 2, d, H), (w / 2, d, H)), "plaster", col)
    if fr: b.add((np.array([(w / 2, d, H), (-w / 2, d, H), (0, d, H + rise)]), np.array([[0, 1, 2]]), None), "plaster", col)
    x = -w / 2 # plinth of big stones
    while x < w / 2 - .05:
        L = min(RNG.uniform(.35, .6), w / 2 - x)
        if abs(x + L / 2 - dx) > .42 + L / 2 or i == 3 and False: f.add(rbox(L - .015, .16, .34, .03), "stone", jit(rgb("8d857b"), .15), T(x + L / 2, -.02, .14))
        else: f.add(rbox(L - .015, .10, .30, .03), "stone", jit(rgb("8d857b"), .15), T(x + L / 2, .02, .12))
        x += L
    for q in (-1, 1):
        f.add(rbox(.13, .13, H - .3, .018), "woodv", WHITE, T(q * (w / 2), .02, .3 + (H - .3) / 2)); b.add(rbox(.12, d, .34, .03), "stone", rgb("8d857b"), T(q * w / 2, d / 2, .14))
    f.add(tube(curve([(w / 2 - .12, -.16, H - .05), (w / 2 - .12, -.09, H - .25), (w / 2 - .12, -.09, 1.5), (w / 2 - .12, -.09, .35), (w / 2 - .12, -.22, .22)], 24), .04, 10), "iron", jit((.16, .15, .14)))
    for z in (1.0, 2.6): f.add(rbox(.13, .03, .04, .008), "iron", DARK, T(w / 2 - .12, -.07, z))
    ov = .30
    if fr:
        L = math.hypot(w / 2, rise); c, q = w / 2 / L, rise / L; e = .28; panel(b, (-w / 2 - c * e, d + .1, H - q * e + .04), (0, -1, 0), (c, 0, q), d + .1 + ov, L + e, rc); panel(b, (w / 2 + c * e, -ov, H - q * e + .04), (0, 1, 0), (-c, 0, q), d + .1 + ov, L + e, rc); ridge(b, (0, -ov, H + rise + .09), (0, d + .1, H + rise + .09), rc)
        for k in (-1, 1): beam(b, (k * (w / 2 + c * e), -ov + .01, H - q * e - .02), (0, -ov + .01, H + rise - .02), .05, .20, "wood", WHITE, up=(0, -1, 0)) if False else beam(b, (k * (w / 2 + c * e), -ov + .02, H - q * e - .03), (k * .02, -ov + .02, H + rise - .03), .055, .19, "wood", WHITE)
        b.add(lathe([(0, -.16), (.05, -.10), (.03, 0), (.045, .06), (0, .22)], 14), "satin", WHITE, T(0, -ov + .0, H + rise + .04)); f.add(rbox(w + .1, .07, .12, .02), "wood", WHITE, T(0, -.03, H - .02))
        for k in (-1, 1): b.add(tube([(k * (w / 2 + c * e + .03), -ov, H - q * e + .02), (k * (w / 2 + c * e + .03), d, H - q * e + .02)], .055, 10), "iron", (.17, .16, .15))
    else:
        L = math.hypot(d / 2, rise); c, q = d / 2 / L, rise / L; e = .34; panel(b, (-w / 2 - .22, -c * e, H - q * e + .04), (1, 0, 0), (0, c, q), w + .44, L + e, rc); panel(b, (w / 2 + .22, d + c * e, H - q * e + .04), (-1, 0, 0), (0, -c, q), w + .44, L + e, rc); ridge(b, (-w / 2 - .22, d / 2, H + rise + .09), (w / 2 + .22, d / 2, H + rise + .09), rc)
        for k in (-1, 1):
            for y0 in (-c * e, d + c * e): beam(b, (k * (w / 2 + .20), y0, H - q * e - .03), (k * (w / 2 + .20), d / 2, H + rise - .03), .055, .17, "wood", WHITE)
        b.add(tube([(-w / 2 - .25, -c * e - .05, H - q * e + .02), (w / 2 + .25, -c * e - .05, H - q * e + .02)], .06, 10), "iron", (.17, .16, .15)); f.add(rbox(w + .05, .08, .16, .02), "wood", WHITE, T(0, -.04, H - .1))
        for x in sp.get("dormer", []):
            y = .55; z = H + .42; dw = .98; dh = .92; D = T(x, y, 0); facade(b, D, dw, z + dh, .42, [(x * 0, z + .46, .56, .62)], "board" if st == "board" else "plaster", WHITE, z - .35); k = window(b, D @ T(0, 0, z + .46), .56, .62, WHITE, seed=i * 7 + 3); wins.append(k)
            for g in (-1, 1): b.add(quad(*[(x + g * dw / 2, y + a, zz) for a, zz in ((0, z - .35), (1.3, z - .35), (1.3, z + dh), (0, z + dh))][::g]), "plaster", WHITE); l2 = math.hypot(dw / 2, .42); cc, qq = dw / 2 / l2, .42 / l2; panel(b, (x - cc * (l2 + .12), y + 1.35, z + dh + .42 - qq * (l2 + .12) + .03), (0, -1, 0), (cc, 0, qq), 1.5, l2 + .12, rc) if g < 0 else panel(b, (x + cc * (l2 + .12), y - .15, z + dh + .42 - qq * (l2 + .12) + .03), (0, 1, 0), (-cc, 0, qq), 1.5, l2 + .12, rc)
            ridge(b, (x, y - .15, z + dh + .48), (x, y + 1.3, z + dh + .48), rc)
    cx = w * .27 * (1 if i % 2 else -1); chimney(b, cx, d * .62, H + rise * .35, rise * .65 + .55, rgb("9c5440"))
    for k, (x, z, ww, h) in enumerate(sp["wins"]):
        real = i == 3 and k in (1, 2); q = window(f, T(x, 0, z), ww, h, WHITE, sp["sh"] if z > 2.4 and z < 4.5 and ww < 1.0 and not (i == 3) else None, sp["fl"] if (z < 2.4 or i in (3, 9, 5)) and z < 4.6 and ww > .6 else None, seed=i * 7 + k, room=not real, loose=i == 9 and k == 3)
        if real: q = Win(); q.room = None; q.M = T(x, 0, z); q.w, q.h = ww, h; q.tint = WARM[1]
        wins.insert(k, q)
    door(f, T(dx, 0, .3), sp["dc"], leaf=i != 3, canopy=i % 2, roofcol=rc); s = -1 if dx > 0 else 1; number(f, T(dx + s * .70, -.05, 1.62), str(i))
    f.add(rbox(.05, .10, .05, .01), "iron", DARK, T(dx - s * .62, -.08, 1.86)); f.add(lathe([(0, .16), (.09, .10), (.02, .10)], 12), "iron", DARK, T(dx - s * .62, -.17, 1.74)); f.add(ball(.052, 14), "bulb", (.9, .75, .5), T(dx - s * .62, -.17, 1.79)); f.add(lathe([(.05, .0), (.03, -.02)], 12), "iron", DARK, T(dx - s * .62, -.17, 1.74))
    bush_pot(f, dx - s * .72, -.34, .12, 1.15, flowers=sp["fl"])
    if i % 2 == 0: bush_pot(f, dx + s * .75, -.30, .12, .8, flowers=rgb("f0d060"))
    if i in (1, 4, 7): # ivy climbs the corner
        r = np.random.default_rng(i); n = 1500; h = r.uniform(0, 1, n) ** 1.5 * 3.4; wd = .55 * (1 - h / 3.9) + .06; g = -1 if dx > 0 else 1; P = np.stack([-g * -1 * (w / 2) * -1 + g * -abs(r.normal(size=n)) * wd * -1 * -1, -.07 - r.uniform(0, .05, n), .2 + h], 1); P[:, 0] = np.clip(P[:, 0], -w / 2 - .02, w / 2 + .02); leaves(f, P, np.tile([0, -1.0, .25], (n, 1)), .085, rgb("3f6a34"), loose=.5)
    return f, b, wins

# =====================================================================================================================
#  things that stand on the road
# =====================================================================================================================
def lamp():
    b = B(); c = (.055, .075, .07); b.add(lathe([(0, 0), (.15, 0), (.15, .06), (.11, .10), (.10, .32), (.12, .36), (.07, .42), (.055, .5)], 24), "iron", c); b.add(tube(curve([(0, 0, .45), (0, 0, 1.6), (0, 0, 2.75), (.10, 0, 3.12), (.42, 0, 3.26), (.70, 0, 3.10)], 40), np.linspace(.052, .030, 40), 14), "iron", c)
    for z in (.95, 2.45): b.add(lathe([(.045, -.04), (.075, 0), (.045, .04)], 20), "iron", c, T(0, 0, z))
    b.add(tube(curve([(.02, 0, 2.5), (.2, 0, 2.62), (.30, 0, 2.86), (.22, 0, 2.98), (.15, 0, 2.90)], 20), .016, 8), "iron", c); b.add(lathe([(.03, .10), (.06, .05), (.07, .01), (.20, -.07), (.23, -.12), (.215, -.12), (.18, -.07), (.05, -.01)], 32), "satin", rgb("2f5a4f"), T(.70, 0, 3.02)); b.add(ball(.085, 20), "bulb", (.95, .85, .65), T(.70, 0, 2.93)); o = b.obj("lamp")
    L = bpy.data.lights.new("lamp", "SPOT"); L.color = (1, .58, .25); L.spot_size = math.radians(150); L.spot_blend = .9; L.shadow_soft_size = .09; l = link(bpy.data.objects.new("lamplight", L), o); l.location = (.70, 0, 2.86); l.visible_camera = False
    k = B().add(lathe([(1.45, -2.86), (.17, -.03)], 48), "beam").obj("beam", o); k.location = (.70, 0, 2.95); k.visible_shadow = k.visible_diffuse = k.visible_glossy = False; return o, L, k
def letterbox(b, x, y, z, col, turn): M = T(x, y, z, rz=turn); b.add(rbox(.07, .07, .78, .012), "woodv", jit(rgb("d8cbb0")), M @ T(0, 0, .37)); v, f, n = rbox(.19, .34, .20, .05, 3); b.add((v, f, n), "satin", col, M @ T(0, 0, .86)); b.add(rbox(.02, .20, .02, .004), "satin", DARK, M @ T(.093, 0, .90)); b.add(rbox(.015, .03, .16, .005), "satin", rgb("d23c2a"), M @ T(.03, .182, .93)); b.add(rbox(.05, .02, .05, .005), "satin", rgb("d23c2a"), M @ T(.05, .184, 1.0))

def wheel(R=.27, W=.17, hub=CREAM):
    b = B(); b.add(lathe([(R * .55, -W / 2), (R * .86, -W / 2), (R * .97, -W * .38), (R, -W * .18), (R, W * .18), (R * .97, W * .38), (R * .86, W / 2), (R * .55, W / 2)], 36), "rubber", (.022, .022, .025), T(0, 0, 0, ry=PI / 2))
    for s in (-1, 1): b.add(lathe([(R * .80, 0), (R * .76, .012), (R * .62, .012), (R * .60, .0)], 32), "rubber", (.72, .68, .60), T(s * W * .47, 0, 0, ry=s * PI / 2)); b.add(lathe([(0, .045), (R * .16, .04), (R * .30, .018), (R * .58, .004), (R * .62, -.02)], 32), "chrome", hub, T(s * W * .46, 0, 0, ry=s * PI / 2)); [b.add(ball(.018, 8), "chrome", (.7, .7, .7), T(s * (W * .46 + .015), math.cos(i * PI / 2.5) * R * .4, math.sin(i * PI / 2.5) * R * .4)) for i in range(5)]
    return b
def pillow(b, M, w=.62, h=.42, t=.17, col=WHITE):
    u, v = np.meshgrid(np.linspace(-1, 1, 20), np.linspace(-1, 1, 16)); pin = 1 - .10 * (u ** 2) * (1 - v ** 2) ; q = t * ((1 - u ** 4) * (1 - v ** 4)) ** .5 * (1 + .10 * np.sin(u * 5 + v * 3)); X = u * w / 2 * (1 - .10 * (1 - v ** 2)); Y = v * h / 2 * (1 - .12 * (1 - u ** 2))
    b.add(sheet(np.stack([X, Y, q / 2], -1)), "cloth", col, M); b.add(sheet(np.stack([X, Y, -q / 2], -1)[:, ::-1]), "cloth", col, M)
class Car: pass
def car(name, col, col2, long=1.0, plate="SHH 1"):
    """looks along +y"""
    c = Car(); c.root = empty(name); b = B(); L = 1.28 * long; P = soap(.62, L, .25, .55, .42, 80, 30); P[..., 2] += .43; y = P[..., 1]; P[..., 2] += np.where(P[..., 2] > .43, .055 * np.cos(y / L * 2.6) + .02 * np.exp(-(P[..., 0] / .08) ** 2), 0); b.add(sheet(P, True), "satin", col)
    cab = soap(.545, .70 * long, .36, .5, .42, 96, 40, taper=.24, lean=-.03); cab[..., 2] += .86; cab[..., 1] -= .14; nv, nu = cab.shape[:2]; f0 = sheet(cab, True)[1]; k = f0[:, 0]; row, cu = k // nu, k % nu; z = cab[row, cu, 2]; an = (cu + .5) / nu * 360; pil = np.zeros(len(k), bool)
    for a in (0, 38, 142, 180, 218, 322): q = (an - a + 180) % 360 - 180; pil |= (np.abs(q) < 4.5) if a not in (0, 180) else ((q > 0) & (q < 3) if a else (q < 0) & (q > -3))
    top = z > 1.085; low = z < .70; shell = top | low | pil; pts = cab.reshape(-1, 3); b.add((pts, f0[shell], None), "satin", col2); b.add((pts * (.985, .985, .995) + (0, -.002, .003), f0[~shell & (z >= .69)], None), "carglass")
    r1 = np.argmax(cab[:, 0, 2] > 1.085); ring = cab[r1]; b.add(tube(np.vstack([ring, ring[:2]]) * (1.012, 1.012, 1) + (0, .002, -.004), .013, 8, False), "chrome", (.75, .75, .75))
    for sy in (.16, -.52): b.add(rbox(.86, .16, .36, .05), "cloth", rgb("9a5b3c"), T(0, sy - .12, .74, rx=-.15)); b.add(rbox(.86, .34, .12, .04), "cloth", rgb("9a5b3c"), T(0, sy + .06, .58))
    b.add(tube([(-.25 + .13 * math.cos(a), .32 + .05 * math.sin(a), .80 + .12 * math.sin(a)) for a in np.linspace(0, 2 * PI, 20)], .012, 8, False), "rubber", DARK)
    for sx in (-1, 1): # wings, lights, doors, mirrors
        for sy in (-1, 1): e = soap(.148, .40, .27, .7, .8, 40, 20); e[..., 0] += sx * .55; e[..., 1] += sy * .76 * long; e[..., 2] += .38; b.add(sheet(e, True), "satin", col2 if name != "car2" else col); b.add(lathe([(0, .0), (.315, 0), (.315, -.05), (0, -.05)], 32), "rubber", (.008, .008, .01), T(sx * .705, sy * .76 * long, .27, ry=sx * PI / 2)) ; b.add(tube([(sx * .715, sy * .76 * long + math.cos(a) * .315, .27 + math.sin(a) * .315) for a in np.linspace(-.1, PI + .1, 24)], .018, 8), "chrome", (.7, .7, .7))
        hl = T(sx * .42, L * .955, .53, rx=-PI / 2); b.add(lathe([(.0, .09), (.05, .085), (.09, .06), (.10, .03)], 24), "bulb", (.75, .74, .66), hl); b.add(lathe([(.098, .05), (.118, .035), (.118, -.02), (.09, -.12)], 24), "chrome", (.75, .75, .75), hl); b.add(ball(.05, 16), "satin", (.55, .02, .015), T(sx * .46, -L * .965, .50, s=(1, .5, 1)))
        for yy in (.34, -.42): b.add(tube(curve([(sx * .63, yy, .66), (sx * .637, yy, .5), (sx * .61, yy, .27)], 10), .006, 6), "rubber", (.01, .01, .01))
        b.add(rbox(.02, .12, .022, .008), "chrome", (.8, .8, .8), T(sx * .645, -.28, .60)); b.add(tube([(sx * .60, .43, .72), (sx * .70, .45, .80)], .009, 6), "chrome", (.7, .7, .7)); b.add(ball(.05, 14), "chrome", (.7, .7, .7), T(sx * .72, .45, .82, s=(1, .5, .8))); b.add(rbox(.012, 1.35 * long, .022, .005), "chrome", (.8, .8, .8), T(sx * .632, 0, .50))
    for sy in (-1, 1): b.add(tube(curve([(-.60, sy * L * .84, .30), (-.50, sy * L * 1.0, .30), (0, sy * L * 1.055, .30), (.50, sy * L * 1.0, .30), (.60, sy * L * .84, .30)], 30), .040, 12), "chrome", (.75, .75, .74))
    for i in range(6): b.add(rbox(.36 - .03 * abs(i - 2.5), .02, .014, .005), "chrome", (.8, .8, .8), T(0, L * .995, .40 + i * .026))
    for sy in (-1, 1): b.add(rbox(.34, .015, .10, .006), "satin", CREAM, T(0, sy * (L * 1.055 + .035), .30)); b.add(text(plate, .085, .003, 0), "satin", (.03, .04, .08), T(0, sy * (L * 1.055 + .046), .30, rx=PI / 2, rz=PI if sy > 0 else 0))
    pillow(b, T(.0, -L * 1.02, .60, rx=PI / 2 - .12), .60, .36, .18, rgb("e8dcc6")); [b.add(tube(curve([(x, -L * .95, .755), (x, -L * 1.02, .775), (x, -L * 1.095, .60), (x, -L * 1.0, .40)], 14), .008, 6), "cloth", rgb("a98a5a")) for x in (-.18, .18)]
    c.body = b.obj(name + "_body", c.root); c.wheels = []; W = wheel(.27, .17, col2)
    for sx in (-1, 1):
        for sy in (-1, 1): w = W.obj(name + "_wheel", c.root); w.location = (sx * .63, sy * .76 * long, .27); c.wheels.append(w)
    c.base, c.R = .76 * long, .27; c.body.color = (1, .8, .5, 0); return c

def truck():
    """the ice cream truck; looks along +y, the hatch is on its left side (-x)"""
    c = Car(); c.root = empty("truck"); b = B(); pk, cr, mint = rgb("ef8fa6"), rgb("f6e5c3"), rgb("8fc7b2"); W, y0, y1, zf, zt = 1.42, -1.35, .72, .42, 2.02; h0, h1, hz0, hz1 = -1.05, .32, 1.12, 1.74; my = (y0 + y1) / 2; Ln = y1 - y0
    b.add(rbox(W, Ln, .07, .03), "satin", pk, T(0, my, zf)); v, f, n = rbox(W + .06, Ln + .06, .16, .075, 4); b.add((v, f, n), "satin", pk, T(0, my, zt + .03)); b.add(rbox(.07, Ln, zt - zf, .03), "satin", cr, T(W / 2 - .035, my, (zt + zf) / 2))
    for y in (y0 + .035, y1 - .035): b.add(rbox(W, .07, zt - zf, .034, 3), "satin", cr, T(0, y, (zt + zf) / 2))
    x = -W / 2 + .035; b.add(rbox(.07, Ln, hz0 - zf, .03), "satin", cr, T(x, my, (hz0 + zf) / 2)); b.add(rbox(.07, Ln, zt - hz1, .03), "satin", cr, T(x, my, (zt + hz1) / 2)); b.add(rbox(.07, h0 - y0, zt - zf, .03), "satin", cr, T(x, (h0 + y0) / 2, (zt + zf) / 2)); b.add(rbox(.07, y1 - h1, zt - zf, .03), "satin", cr, T(x, (h1 + y1) / 2, (zt + zf) / 2))
    for sx in (-1, 1): # pink skirt with scallops, stripe
        b.add(rbox(.05, Ln + .02, .34, .022), "satin", pk, T(sx * (W / 2 + .005), my, zf + .17)); [b.add(ball(.105, 16), "satin", pk, T(sx * (W / 2 + .003), y0 + .115 + i * .204, zf + .34, s=(.24, 1, 1))) for i in range(10)]; b.add(rbox(.02, Ln, .035, .008), "chrome", (.8, .78, .74), T(sx * (W / 2 + .03), my, zf + .05))
    for y in (y0 - .012,): b.add(rbox(W * .98, .04, .34, .02), "satin", pk, T(0, y, zf + .17)); b.add(rbox(.5, .03, .62, .04), "satin", pk, T(0, y - .01, 1.35)); b.add(text("Ice\nCream", .17, .008), "satin", cr, T(0, y - .032, 1.36, rx=PI / 2))
    b.add(text("Ice Cream", .27, .012), "satin", rgb("c94f6d"), T(W / 2 + .012, my, 1.48, rx=PI / 2, rz=PI / 2)); b.add(rbox(.02, .9, .02, .006), "satin", mint, T(W / 2 + .01, my, 1.28))
    b.add(rbox(.40, h1 - h0 + .1, .045, .02), "wood", rgb("c99a62"), T(-W / 2 - .10, (h0 + h1) / 2, hz0)); hy = (h0 + h1) / 2; n = 9
    for i in range(n): # striped awning
        yy = h0 - .04 + (i + .5) * (h1 - h0 + .08) / n; ww = (h1 - h0 + .08) / n; u = np.linspace(0, 1, 7); P = np.array([[(-W / 2 - .02 - q * .50, yy + s * ww / 2, hz1 + .16 - .26 * q ** 1.4) for s in (1, -1)] for q in u]); cc = pk if i % 2 else rgb("fbf1dc"); b.add(sheet(P), "cloth", cc); b.add(sheet(P[::-1] - (0, 0, .012)), "cloth", cc); b.add(ball(ww / 2, 12), "cloth", cc, T(-W / 2 - .52, yy, hz1 - .10, s=(.12, 1, 1)))
    # inside: light wall, shelf with cones and jars, tubs
    b.add(rbox(.02, Ln - .12, .9, .008), "satin", rgb("f3d9b2"), T(W / 2 - .09, my, 1.55)); b.add(rbox(.22, Ln - .3, .03, .008), "wood", rgb("c99a62"), T(W / 2 - .20, my, 1.45))
    for i in range(7): y = h0 + .08 + i * .19; cc = [pk, mint, rgb("7a4a2c"), rgb("f2d27a"), rgb("d85a4a"), cr, rgb("a88bc4")][i]; b.add(lathe([(0, 0), (.055, 0), (.055, .13), (.04, .15), (.04, .17), (0, .17)], 16), "satin", cc, T(W / 2 - .2, y, 1.465)); b.add(lathe([(0, 0), (.075, 0), (.075, .06), (.065, .06)], 16), "chrome", (.7, .7, .7), T(-W / 2 + .14, y, hz0 + .02)); b.add(ball(.068, 14), "satin", cc, T(-W / 2 + .14, y, hz0 + .07, s=(1, 1, .6)))
    for i in range(3): b.add(lathe([(.0, 0), (.045, .16)], 12), "satin", rgb("d49a55"), T(-W / 2 - .16, h1 - .10 - i * .10, hz0 + .025 + i * .0)); b.add(ball(.052, 14), "satin", [pk, cr, mint][i], T(-W / 2 - .16, h1 - .10 - i * .10, hz0 + .20))
    b.add(ball(.07, 14), "bulb", (.95, .8, .6), T(0, my, zt - .12))
    # nose with cabin
    N_ = soap(.60, .46, .36, .6, .5, 64, 28); N_[..., 1] += 1.02; N_[..., 2] += .66; b.add(sheet(N_, True), "satin", pk); G = soap(.56, .36, .42, .5, .45, 72, 30, taper=.16, lean=-.04); G[..., 1] += 1.06; G[..., 2] += 1.22; f0 = sheet(G, True)[1]; k = f0[:, 0]; z = G[k // 72, k % 72, 2]; an = (k % 72 + .5) * 5; pil = np.zeros(len(k), bool)
    for a in (0, 40, 140, 180): pil |= np.abs((an - a + 180) % 360 - 180) < 6
    sh = (z > 1.47) | (z < .98) | pil; b.add((G.reshape(-1, 3), f0[sh], None), "satin", cr); b.add((G.reshape(-1, 3) * (.985, .995, 1), f0[~sh], None), "carglass"); b.add(tube([(-.22 + .12 * math.cos(a), 1.02, 1.05 + .12 * math.sin(a)) for a in np.linspace(0, 2 * PI, 18)], .011, 8, False), "rubber", DARK)
    for sx in (-1, 1):
        hl = T(sx * .36, 1.475, .72, rx=-PI / 2); b.add(lathe([(0, .085), (.05, .08), (.085, .055), (.095, .02)], 24), "bulb", (.78, .76, .68), hl); b.add(lathe([(.094, .04), (.115, .025), (.115, -.02), (.08, -.14)], 24), "chrome", (.8, .8, .8), hl)
        for y in (.98, -.85): # round wings over the wheels, with a cream lip
            a = np.linspace(-.12, PI + .12, 30)[:, None]; u = np.linspace(0, 1, 9)[None]; q = .30 + .075 * np.sin(u * PI / 2); P = np.stack([sx * (.775 - .20 * (1 - np.cos(u * PI / 2))) + 0 * a, y + np.cos(a) * q, .25 + np.sin(a) * q], -1); b.add(sheet(P if sx < 0 else P[:, ::-1]), "satin", pk); b.add(tube([(sx * .775, y + math.cos(t) * .30, .25 + math.sin(t) * .30) for t in a[:, 0]], .018, 10), "satin", cr); P2 = np.stack([np.stack([sx * .575 + 0 * a[:, 0], y + np.cos(a[:, 0]) * .375, .25 + np.sin(a[:, 0]) * .375], -1), np.stack([sx * .40 + 0 * a[:, 0], y + np.cos(a[:, 0]) * .375, .25 + np.sin(a[:, 0]) * .375], -1)], 1); b.add(sheet(P2 if sx < 0 else P2[:, ::-1]), "satin", pk); b.add(lathe([(0, 0), (.29, 0), (.29, -.05), (0, -.05)], 28), "rubber", (.01, .01, .012), T(sx * .745, y, .25, ry=sx * PI / 2))
        b.add(ball(.04, 12), "satin", (.55, .02, .015), T(sx * .58, y0 - .03, .62, s=(1, .5, 1)))
    for y, q in ((1.56, .09), (y0 - .10, -.09)): b.add(tube(curve([(-.62, y - q * 1.3, .34), (-.4, y, .34), (.4, y, .34), (.62, y - q * 1.3, .34)], 24), .04, 12), "chrome", (.75, .75, .74))
    for i in range(6): b.add(rbox(.40 - .05 * abs(i - 2.5), .05, .020, .008), "chrome", (.8, .8, .8), T(0, 1.478, .52 + i * .046))
    b.add(tube([(.235 * math.cos(a), 1.482, .635 + .165 * math.sin(a)) for a in np.linspace(0, 2 * PI, 40)], .013, 8, False), "chrome", (.8, .8, .8)); b.add(rbox(.36, .02, .10, .01), "satin", cr, T(0, 1.605, .345)); b.add(text("FRIDAY", .075, .003, 0), "satin", rgb("c94f6d"), T(0, 1.617, .345, rx=PI / 2, rz=PI)); b.add(tube([(0, 1.44, .985), (0, 1.12, 1.02)], .008, 6), "chrome", (.8, .8, .8))
    for sx in (-1, 1): b.add(tube([(sx * .20, 1.40, .985), (sx * .06, 1.375, 1.20)], .007, 6), "rubber", DARK)
    # the big cone on the roof
    M = T(.18, -.72, zt + .10, rx=.05, ry=.08); b.add(lathe([(0, 0), (.05, .0), (.21, .50), (.235, .52), (.235, .57), (0, .57)], 28), "satin", rgb("d49a55"), M)
    for i in range(12): a = i * PI / 6; [b.add(tube([(math.cos(a + g * t * 1.3) * (.05 + .165 * t), math.sin(a + g * t * 1.3) * (.05 + .165 * t), .5 * t) for t in np.linspace(0, 1, 9)], .008, 5), "satin", rgb("b97b3b"), M) for g in (-1, 1)]
    for (x, y, z, r, cc) in ((-.09, .02, .66, .19, pk), (.10, .02, .68, .18, cr), (0, 0, .90, .17, mint)): b.add(ball(r, 28), "satin", cc, M @ T(x, y, z)); [b.add(ball(.035, 8), "satin", cc, M @ T(x + math.cos(a) * r * .93, y + math.sin(a) * r * .93, z - .09)) for a in np.linspace(0, 6, 14)]
    b.add(ball(.055, 16), "satin", rgb("c4202c"), M @ T(0, 0, 1.09)); r = random.Random(3); [b.add(rbox(.012, .045, .012, .005), "satin", r.choice([pk, cr, mint, rgb("f2c23a"), rgb("d85a4a")]), M @ T(.172 * math.cos(a) * math.cos(q), .172 * math.sin(a) * math.cos(q), .90 + .172 * math.sin(q), rx=r.random() * 3, rz=r.random() * 6)) for a, q in ((r.uniform(0, 6.3), r.uniform(.1, 1.3)) for _ in range(34))]
    # bell bracket, at the front corner of the roof on the hatch side
    bx, by, bz = -.42, .60, zt + .62; b.add(tube(curve([(bx, by - .28, zt + .05), (bx, by - .28, zt + .40), (bx, by - .22, bz + .02), (bx, by, bz + .05), (bx, by + .08, bz + .02)], 24), .024, 10), "iron", DARK); c.body = b.obj("truck_body", c.root); c.body.color = (1, .72, .42, 0)
    c.bell = empty("bell", c.root); c.bell.location = (bx, by, bz + .03); q = B(); q.add(lathe(curve([(0, -.045), (.045, -.050), (.088, -.080), (.108, -.15), (.125, -.25), (.158, -.335), (.192, -.372), (.197, -.385), (.180, -.385), (.12, -.27), (.10, -.16), (.0, -.09)], 70), 64), "brass", BRASSC); q.add(tube([(math.cos(a) * .03, 0, -.025 + math.sin(a) * .03) for a in np.linspace(0, 2 * PI, 16)], .010, 8, False), "brass", BRASSC); q.add(lathe([(.122, -.225), (.13, -.232), (.126, -.24)], 48), "brass", BRASSC); q.add(tube([(0, 0, -.41), (.0, .0, -.62)], .009, 8), "cloth", rgb("c94f6d")); q.add(ball(.022, 10), "cloth", rgb("c94f6d"), T(0, 0, -.63)); q.obj("bell_cup", c.bell)
    c.clap = B().add(tube([(0, 0, -.09), (0, 0, -.34)], .010, 8), "iron", DARK).add(ball(.036, 14), "brass", BRASSC, T(0, 0, -.375)).obj("clapper", c.bell); c.wheels = []; Wh = wheel(.25, .16, cr)
    for sx in (-1, 1):
        for y in (.98, -.85): w = Wh.obj("truck_wheel", c.root); w.location = (sx * .66, y, .25); c.wheels.append(w)
    c.base, c.R = .9, .25; return c

# =====================================================================================================================
#  Milo's room, the landing and the stairs. Same local space as house 3. Walls can only be seen from inside, so a camera may stand outside.
# =====================================================================================================================
RM = dict(x0=-1.13, x1=2.27, y0=.09, y1=4.05, z0=2.55, z1=4.62, sx0=-2.27, step0=1.35, rise=.225, going=.27)
SHELF = ((1.95, 3.86), (.02, 3.70))   # the shelf hangs on the back wall, x and z of the high and the low end
def onesided(name):
    m = MATS[name].copy(); m.name = name + "_in"; t = m.node_tree
    for q in t.nodes:
        if q.type == "BUMP": q.inputs["Distance"].default_value = .0008 # paper, not plaster
    t = m.node_tree; o = next(q for q in t.nodes if q.type == "OUTPUT_MATERIAL"); src = o.inputs[0].links[0].from_socket; n = N.__new__(N); n.t = t; g = n("NewGeometry").outputs["Backfacing"]; c = n("LightPath").outputs[0]; x = n("MixShader", i0=n.math("MULTIPLY", g, c), i1=src, i2=n("BsdfTransparent").outputs[0]); t.links.new(x.outputs[0], o.inputs[0]); MATS[name + "_in"] = m
def star(r, k=.45): a = np.arange(10) * PI / 5 + PI / 2; q = np.where(np.arange(10) % 2, r * k, r); v = np.vstack([[0, 0, .004], np.stack([np.cos(a) * q, np.sin(a) * q, a * 0], 1)]); return v, np.array([[0, i + 1, (i + 1) % 10 + 1] for i in range(10)]), None
def interior():
    b = B(); R = RM; x0, x1, y0, y1, z0, z1, s0 = [R[k] for k in ("x0", "x1", "y0", "y1", "z0", "z1", "sx0")]; r = random.Random(11); onesided("plaster")
    def wall(p, q, za, zb, c1, c2, holes=(), st=.17): # p->q on the floor plan, seen from the left of p->q ... holes (u0,u1,z0,z1)
        p, q = np.array(p), np.array(q); L = np.linalg.norm(q - p); d = (q - p) / L; us = sorted(set(np.arange(0, L, st)) | {L} | {h for k in holes for h in k[:2]}); zs = sorted({za, zb} | {h for k in holes for h in k[2:]})
        for i, (u, v) in enumerate(zip(us, us[1:])):
            for a, c in zip(zs, zs[1:]):
                if v - u > 1e-4 and not any(h[0] < (u + v) / 2 < h[1] and h[2] < (a + c) / 2 < h[3] for h in holes): P, Q = p + d * u, p + d * v; b.add(quad((*P, a), (*Q, a), (*Q, c), (*P, c)), "plaster_in", c1 if int((u + .001) / st) % 2 else c2, seed=.5)
    A1, A2 = rgb("36586b"), rgb("3f6478"); H1, H2 = rgb("c99a62"), rgb("d4aa74"); wx, wz, ww, wh = SPEC[3]["wins"][1]
    # Milo's room: front (window), right, back (door), left
    wall((x1, y0), (x0, y0), z0, z1, A1, A2, [(x1 - wx - ww / 2, x1 - wx + ww / 2, wz - wh / 2, wz + wh / 2)]); wall((x1, y1), (x1, y0), z0, z1, A1, A2); wall((x0, y1), (x1, y1), z0, z1, A1, A2, [(.12, .90, z0, z0 + 1.62)]); wall((x0, y0), (x0, y1), z0, z1, A1, A2)
    b.add(quad((x0, y1, z1), (x1, y1, z1), (x1, y0, z1), (x0, y0, z1)), "plaster_in", rgb("d9cdb4"))
    for i in range(17): L = (x1 - x0) / 17; b.add(rbox(L - .006, y1 - y0, .05, .006), "floor", jit(rgb("a8703f"), .2), T(x0 + (i + .5) * L, (y0 + y1) / 2, z0 - .025))
    for p, q in (((x1, y0 + .015), (x0, y0 + .015)), ((x1 - .015, y0), (x1 - .015, y1)), ((x0 + .015, y0), (x0 + .015, y1)), ((x0 + .92, y1 - .015), (x1, y1 - .015))): beam(b, (*p, z0 + .06), (*q, z0 + .06), .03, .12, "wood", WHITE)
    for i in range(26): x, z = r.uniform(x0 + .1, x1 - .1), r.uniform(z0 + 1.35, z1 - .1); (abs(x - wx) > .75) and b.add(star(r.uniform(.025, .05)), "satin", rgb("f2dc9a"), T(x, y0 + .006, z, rx=-PI / 2, ry=0, rz=0) @ T(rz=r.random())); y = r.uniform(.3, 3.8); b.add(star(r.uniform(.025, .05)), "satin", rgb("f2dc9a"), T(x1 - .008, y, z, rz=-PI / 2) @ T(rx=PI / 2) @ T(rz=r.random()))
    # window from inside
    for x in (-1, 1): b.add(rbox(.07, .05, wh + .14, .012), "woodv", WHITE, T(wx + x * (ww / 2 + .035), y0 + .01, wz))
    b.add(rbox(ww + .3, .18, .045, .015), "wood", WHITE, T(wx, y0 + .06, wz - wh / 2 - .02)); b.add(tube([(wx - ww * .72, y0 + .10, wz + wh / 2 + .12), (wx + ww * .72, y0 + .10, wz + wh / 2 + .12)], .014, 10), "brass", BRASSC)
    for x in (-1, 1): u, v = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 14)); P = np.stack([wx + x * (ww * .70 - u * (.30 - .10 * np.sin(v * PI))), y0 + .10 + .026 * np.sin(u * 32) * (1 - .4 * v), wz - wh / 2 - .22 + v * (wh + .34)], -1); b.add(sheet(P[:, ::-x]), "cloth", rgb("d8b45c")); b.add(sheet(P[:, ::x]), "cloth", rgb("d8b45c"))
    # bed along the right wall
    bx, by, L, W = x1 - .50, 1.30, 1.72, .92; bw = rgb("b0713c")
    for y, h in ((by - L / 2, .62), (by + L / 2, .86)):
        [b.add(rbox(.07, .07, h, .02), "woodv", bw, T(bx + s * W / 2, y, z0 + h / 2)) for s in (-1, 1)]; [b.add(ball(.05, 14), "satin", bw, T(bx + s * W / 2, y, z0 + h + .02)) for s in (-1, 1)]; [b.add(rbox(W, .045, .10, .014), "wood", jit(bw), T(bx, y, z0 + .28 + k * .15)) for k in range(int((h - .2) / .15))]
    [b.add(rbox(.04, L, .14, .012), "wood", bw, T(bx + s * W / 2, by, z0 + .27)) for s in (-1, 1)]; b.add(rbox(W - .06, L - .06, .20, .06, 3), "cloth", rgb("efe6d2"), T(bx, by, z0 + .40)); pillow(b, T(bx + .02, by + L / 2 - .24, z0 + .575, rx=.18, rz=.08), .66, .40, .19)
    u, v = np.meshgrid(np.linspace(0, 1, 61), np.linspace(0, 1, 66)); xx = bx - W / 2 - .07 + u * (W + .08); yy = by - L / 2 + .05 + v * 1.24; dr = np.clip((.10 - u) / .10, 0, 1); zz = z0 + .535 - .26 * dr ** 1.3 + .022 * np.sin(xx * 11 + 2 * np.sin(yy * 4)) * np.sin(yy * 9) + .06 * np.exp(-((v - .93) / .06) ** 2) * (dr < 1); P = np.stack([xx, yy, zz], -1); QC = [rgb(c) for c in ("c8553d", "e6b655", "4f8f8b", "ead9b5", "7a5a8c", "e08a4a")] # quilt
    for i in range(6):
        for j in range(6): b.add(sheet(P[j * 11:(j + 1) * 11, i * 10:(i + 1) * 10 + 1] if j < 5 else P[j * 11 - 0:, i * 10:(i + 1) * 10 + 1]), "cloth", jit(QC[(i * 2 + j * 5 + (i * j) % 3) % 6], .1)); j and b.add(tube(P[j * 11 - 1:j * 11 + 1, i * 10 + 5] + (0, 0, .001), .004, 5), "cloth", WHITE)
    for j in range(1, 6): b.add(tube(P[j * 11 - 1, ::4] * .5 + P[j * 11, ::4] * .5, .010, 6), "cloth", rgb("efe6d2"))
    # a bear on the bed
    B0 = T(bx - .12, by + .30, z0 + .60, rz=-.5); br = rgb("a5703e")
    for (x, y, z, q, sc) in ((0, 0, .08, .10, (1, .85, 1.1)), (0, -.01, .24, .078, (1, .95, .95)), (-.06, 0, .31, .028, 1), (.06, 0, .31, .028, 1), (0, -.07, .225, .034, 1), (-.10, -.04, .12, .036, (1, 1, 1.5)), (.10, -.04, .12, .036, (1, 1, 1.5)), (-.06, -.12, .02, .042, (1, 1.5, 1)), (.06, -.12, .02, .042, (1, 1.5, 1))): b.add(ball(q, 18), "cloth", br, B0 @ T(x, y, z, s=sc))
    [b.add(ball(.010, 10), "satin", (.01, .01, .01), B0 @ T(x, y, z)) for x, y, z in ((-.028, -.078, .262), (.028, -.078, .262), (0, -.104, .235))]
    # the shelf that isn't straight; the left half is free for a bowling ball
    (sx1, sz1), (sx0, sz0) = SHELF; an = math.atan2(sz1 - sz0, sx1 - sx0); S = T((sx0 + sx1) / 2, y1 - .15, (sz0 + sz1) / 2, ry=-an); SL = math.hypot(sx1 - sx0, sz1 - sz0); b.add(rbox(SL, .28, .04, .012), "wood", rgb("9a6236"), S)
    for x in (-.62, .62): b.add(rbox(.035, .22, .035, .008), "wood", rgb("7d4d2a"), S @ T(x, .02, -.04)); b.add(rbox(.035, .03, .22, .008), "wood", rgb("7d4d2a"), S @ T(x, .12, -.13)); beam(b, (S @ np.array([x, -.07, -.04, 1]))[:3], (S @ np.array([x, .11, -.21, 1]))[:3], .022, .022, "wood", rgb("7d4d2a"))
    x = .90
    for i in range(7): q = r.uniform(.03, .055); h = r.uniform(.17, .25); b.add(rbox(q, .16, h, .006), "satin", jit(QC[i % 6]), S @ T(x - q / 2, .03, .02 + h / 2, ry=-.0 if i < 6 else .22)); x -= q + .003
    # robot, tower of blocks, globe
    q = S @ T(.40, 0, .02); tc = rgb("58a19a"); b.add(rbox(.12, .09, .13, .02, 3), "satin", tc, q @ T(0, 0, .115)); b.add(rbox(.10, .08, .08, .02, 3), "satin", rgb("e6b655"), q @ T(0, 0, .225)); [b.add(rbox(.035, .05, .05, .01), "satin", rgb("c8553d"), q @ T(s * .035, 0, .025)) for s in (-1, 1)]; [b.add(tube(curve([(s * .06, 0, .16), (s * .09, -.02, .13), (s * .085, -.05, .09)], 8), .012, 8), "satin", rgb("e6b655"), q) for s in (-1, 1)]; [b.add(ball(.013, 10), "satin", (.02, .02, .02), q @ T(s * .024, -.041, .235)) for s in (-1, 1)]; b.add(tube([(0, 0, .265), (0, 0, .30)], .004, 6), "chrome", (.7, .7, .7), q); b.add(ball(.012, 10), "satin", rgb("c8553d"), q @ T(0, 0, .305))
    q = S @ T(.18, .02, .02); [b.add(rbox(.075, .075, .075, .01), "wood", QC[i + 1], q @ T(.004 * i, 0, .04 + .077 * i, rz=.3 * i)) for i in range(3)]
    # poster-size paintings (ours): a moon asleep, a rocket; string of lights
    for (y, z, w, h, c) in ((1.0, z0 + 1.35, .40, .52, rgb("1f3350")), (1.62, z0 + 1.28, .34, .42, rgb("e6b655"))): F = T(x1 - .012, y, z, rz=-PI / 2, ry=0) @ T(ry=r.uniform(-.05, .05)); b.add(rbox(w, .008, h, .002), "cloth", c, F); (c[0] < .1) and (b.add(ball(.12, 24), "satin", rgb("f0dca0"), F @ T(0, -.006, .04, s=(1, .05, 1))), b.add(ball(.11, 24), "satin", c, F @ T(.055, -.010, .07, s=(1, .05, 1))), [b.add(star(.022), "satin", rgb("f0dca0"), F @ T(a, -.008, e, rx=PI / 2)) for a, e in ((.12, -.12), (-.12, -.16), (.13, .18), (-.13, .2))]); (c[0] > .1) and (b.add(ball(.05, 18), "satin", rgb("c8553d"), F @ T(0, -.006, .03, s=(1, .06, 2.4))), b.add(ball(.018, 12), "satin", rgb("dff0ee"), F @ T(0, -.010, .06, s=(1, .06, 1))))
    c = curve([(x0 + .02, y0 + .05, z1 - .15), (x0 + 1.0, y0 + .05, z1 - .32), (x0 + 2.2, y0 + .05, z1 - .16), (x1 - .03, y0 + .4, z1 - .16), (x1 - .03, 2.2, z1 - .34), (x1 - .03, 3.9, z1 - .15)], 80); b.add(tube(c, .005, 6), "rubber", (.05, .1, .07)); L_ = B(); [L_.add(ball(.026, 12), "bulb", [(1, .75, .35), (1, .45, .25), (.6, .9, .7), (1, .85, .6)][i % 4], T(*(c[i * 4 + 2] - (0, 0, .03)))) for i in range(19)]
    # rug, box the ball came in, paper and ribbon, blocks, train, slippers of pillow
    for i in range(7): q = .62 - i * .085; b.add(lathe([(0, .012 + i * .0012), (q - .02, .012 + i * .0012), (q, .004)], 48), "cloth", [rgb("c8553d"), rgb("ead9b5"), rgb("4f8f8b"), rgb("e6b655")][i % 4], T(.35, 2.05, z0))
    g = T(.10, 2.9, z0, rz=.35); [b.add(rbox(*q[:3], .008), "wood", rgb("d9584a"), g @ T(*q[3:])) for q in ((.40, .02, .30, 0, -.19, .15), (.40, .02, .30, 0, .19, .15), (.02, .40, .30, -.19, 0, .15), (.02, .40, .30, .19, 0, .15), (.38, .38, .02, 0, 0, .01))]; b.add(rbox(.43, .43, .07, .012), "wood", rgb("d9584a"), T(.52, 3.12, z0 + .22, rx=1.15, rz=.6)); b.add(rbox(.06, .43, .072, .01), "cloth", rgb("f0dca0"), T(.52, 3.12, z0 + .223, rx=1.15, rz=.6))
    for i in range(26): a, q = r.uniform(0, 6.3), r.uniform(.25, .60); b.add(tube(curve([(0, 0, .01), (.03, .02, .04), (.06, -.01, .02), (.09, .02, .035)], 8), .006, 4), "cloth", jit(rgb("ead9b5")), T(.10 + math.cos(a) * q, 2.9 + math.sin(a) * q, z0, rz=a * 3))
    b.add(tube(curve([(-.1, 2.55, z0 + .012), (.1, 2.45, z0 + .03), (.3, 2.6, z0 + .012), (.45, 2.45, z0 + .05), (.6, 2.62, z0 + .012)], 40), .012, 6), "cloth", rgb("e6b655"))
    for x, y, rz, k in ((.95, 2.45, .3, 0), (1.05, 2.28, 1.1, 1), (.82, 2.32, .7, 2), (-.55, 1.0, .2, 3), (-.62, 1.16, .9, 4)): b.add(rbox(.095, .095, .095, .012), "wood", QC[k], T(x, y, z0 + .05, rz=rz)); b.add(text("MILOZ"[k], .075, .003), "satin", WHITE, T(x, y, z0 + .098, rz=rz))
    a = np.linspace(0, 2 * PI, 60); [b.add(tube([(.35 + q * math.cos(t), 1.35 + q * .72 * math.sin(t), z0 + .022) for t in a], .007, 6, False), "chrome", (.6, .6, .6)) for q in (.60, .53)]; [b.add(rbox(.12, .025, .012, .003), "wood", (.12, .07, .04), T(.35 + .565 * math.cos(t), 1.35 + .565 * .72 * math.sin(t), z0 + .012, rz=math.atan2(.72 * math.sin(t), math.cos(t)))) for t in a[::2]]
    for k, t in enumerate((3.9, 4.25, 4.6)): m = T(.35 + .565 * math.cos(t), 1.35 + .565 * .72 * math.sin(t), z0 + .03, rz=t + PI / 2); b.add(rbox(.15, .085, .07, .015), "satin", [tc, rgb("c8553d"), rgb("e6b655")][k], m @ T(0, 0, .06)); (k == 2) and (b.add(lathe([(.035, 0), (.035, .06), (0, .06)], 12), "satin", tc, m @ T(.03, 0, .09)), b.add(rbox(.06, .08, .07, .01), "satin", tc, m @ T(-.04, 0, .12))); [b.add(lathe([(0, .006), (.022, .006), (.025, 0), (0, 0)], 12), "satin", DARK, m @ T(q, s * .043, .025, rx=-s * PI / 2)) for q in (-.045, .045) for s in (-1, 1)]
    # table with lamp at the head of the bed, chest under the window
    q = T(bx - .70, by + L / 2 + .16, z0); b.add(lathe([(0, .44), (.19, .44), (.20, .43), (.20, .41), (0, .41)], 32), "wood", bw, q); [b.add(tube([(.12 * math.cos(a), .12 * math.sin(a), .41), (.16 * math.cos(a), .16 * math.sin(a), .0)], .015, 8), "woodv", bw, q) for a in (0, 2.1, 4.2)]; b.add(lathe([(0, .0), (.07, .0), (.075, .02), (.02, .05), (.03, .12), (.012, .18)], 20), "satin", tc, q @ T(0, 0, .44)); L_.add(lathe([(.125, .16), (.075, .32)], 28), "bulb", (.50, .32, .15), q @ T(0, 0, .44)); b.add(rbox(.13, .10, .03, .005), "satin", rgb("7a5a8c"), q @ T(.0, -.13, .455, rz=.4)); rl = (bx - .70, by + L / 2 + .16, z0 + .70)
    q = T(wx + .02, y0 + .24, z0); b.add(rbox(.92, .36, .34, .02), "wood", rgb("5f8f7c"), q @ T(0, 0, .17)); b.add(rbox(.96, .40, .05, .02), "wood", rgb("6ea08c"), q @ T(0, 0, .365)); b.add(star(.07), "satin", rgb("f2dc9a"), q @ T(0, .19, .18, rx=-PI / 2)); b.add(ball(.10, 24), "satin", rgb("4a86a8"), q @ T(-.30, 0, .55)); b.add(lathe([(0, 0), (.07, 0), (.03, .03), (.012, .06)], 16), "brass", BRASSC, q @ T(-.30, 0, .39)); [b.add(ball(.05, 12), "satin", rgb("7ea35c"), q @ T(-.30 + dx, dy, .55 + dz, s=(1, .6, .8))) for dx, dy, dz in ((.03, .068, .02), (-.05, .05, -.02), (0, -.06, .03))]
    bush_pot(b, wx + .34, y0 + .24, z0 + .39, .62)
    # ---- landing, stair, hall
    wall((s0, y0), (s0, 5.1), .30, z1, H1, H2, st=.13); wall((x0 - .04, y1), (x0 - .04, y0), .30, z1, H1, H2, st=.13); w2 = SPEC[3]["wins"][2]; wall((x0 - .04, y0), (s0, y0), .30, z1, H1, H2, [((x0 - .04) - (SPEC[3]["door"] + .42), (x0 - .04) - (SPEC[3]["door"] - .42), .30, 2.08), ((x0 - .04) - (w2[0] + w2[2] / 2), (x0 - .04) - (w2[0] - w2[2] / 2), w2[1] - w2[3] / 2, w2[1] + w2[3] / 2)], st=.13)
    wall((s0, 5.1), (x1, 5.1), z0, z1, H1, H2, st=.13); wall((x1, y1 + .05), (x0, y1 + .05), z0, z1, H1, H2, [(x1 - x0 - .90, x1 - x0 - .12, z0, z0 + 1.62)], st=.13); b.add(quad((s0, 5.1, z1), (x1, 5.1, z1), (x1, y1, z1), (s0, y1, z1)), "plaster_in", rgb("e4d8be")); b.add(quad((s0, y1, z1), (x0, y1, z1), (x0, y0, z1), (s0, y0, z1)), "plaster_in", rgb("e4d8be"))
    for x in (x0 + .12 - .035, x0 + .90 + .035): b.add(rbox(.07, .12, 1.66, .014), "woodv", WHITE, T(x, y1 + .025, z0 + .83))
    b.add(rbox(.95, .12, .08, .014), "wood", WHITE, T(x0 + .51, y1 + .025, z0 + 1.66)); door_leaf(b, T(x0 + .90, y1 + .08, z0, rz=-1.42) @ T(-.38, 0, 0, s=(.90, 1, .90)), rgb("e8d9b4"))
    for i in range(5): b.add(rbox(x1 - s0, .20, .05, .006), "floor", jit(rgb("94602f"), .2), T((x1 + s0) / 2, y1 + .105 + i * .21, z0 - .025));
    for i in range(6): b.add(rbox(x0 - s0, .205, .05, .006), "floor", jit(rgb("94602f"), .2), T((x0 + s0) / 2, y0 + .10 + i * .21, .275))
    cx = (s0 + x0 - .04) / 2; wd = x0 - .04 - s0; run = []
    for i in range(10):
        y = R["step0"] + i * R["going"]; z = .30 + (i + 1) * R["rise"]; b.add(rbox(wd, R["going"] + .045, .045, .016), "floor", jit(rgb("9a6233"), .12), T(cx, y + R["going"] / 2 - .02, z - .0225)); b.add(rbox(wd, .03, R["rise"] - .03, .006), "wood", WHITE, T(cx, y + .015, z - .045 - (R["rise"] - .045) / 2)); run += [(y - .032, z - .10), (y - .044, z - .02), (y - .034, z + .006), (y + R["going"] - .02, z + .006)]; b.add(tube([(cx - .30, y + R["going"] - .012, z + .016), (cx + .30, y + R["going"] - .012, z + .016)], .009, 8), "brass", BRASSC)
    run = [(run[0][0], .31)] + run + [(y1 + .9, z0 + .006)]; P = np.array([[(cx + u, y, z + .004) for u in np.linspace(-.27, .27, 7)] for y, z in run]); [b.add(sheet(P[:, a:c]), "cloth", q) for a, c, q in ((0, 2, rgb("e0b04e")), (1, 6, rgb("a8392f")), (5, 7, rgb("e0b04e")))]
    for x in (s0 + .06, x0 - .10): b.add(tube(curve([(x, R["step0"] - .25, 1.02), (x, R["step0"] + .1, 1.24), (x, y1 - .15, 3.42), (x, y1 + .05, 3.45)], 30), .024, 10), "satin", rgb("7d4727")); [b.add(tube([(x + (.05 if x > cx else -.05), y, 1.13 + (y - 1.35) * .835), (x, y, 1.18 + (y - 1.35) * .835)], .010, 6), "brass", BRASSC) for y in (1.6, 2.6, 3.6)]
    for x in (s0 + .012, x0 - .052): beam(b, (x, R["step0"] - .10, .50), (x, y1, z0 + .20), .02, .20, "wood", WHITE)
    for i, (y, w, h, c) in enumerate(((1.55, .30, .36, rgb("7fae9d")), (2.2, .36, .30, rgb("e3a35c")), (2.85, .28, .34, rgb("8d6aa0")), (3.45, .32, .26, rgb("d9705a")))): # family pictures climb with the steps
        F = T(s0 + .02, y, 1.95 + (y - 1.55) * .75, rz=PI / 2) @ T(ry=r.uniform(-.06, .06)); b.add(rbox(w, .03, h, .01), "wood", [rgb("5d3a20"), BRASSC][i % 2], F); b.add(rbox(w - .06, .034, h - .06, .004), "satin", c, F); b.add(ball(.05, 16), "satin", rgb("e0ac86"), F @ T(0, -.017, .03, s=(1, .12, 1.05))); b.add(ball(.075, 16), "satin", QC[i], F @ T(0, -.017, -.075, s=(1, .1, .8))); b.add(ball(.053, 16), "satin", [(.8, .8, .78), (.12, .06, .03), (.5, .2, .06), (.05, .04, .04)][i], F @ T(0, -.0155, .055, s=(1, .1, .8)))
    b.add(rbox(.72, .48, .02, .008), "cloth", rgb("6d7f5a"), T(cx, .62, .31)); b.add(rbox(.03, .62, .10, .012), "wood", WHITE, T(x0 - .055, .72, 1.55)) # coats, and a crate with everybody's pillow shoes
    for i, c in enumerate((rgb("d8a23a"), rgb("3f6f73"), rgb("b4483a"))):
        y = .50 + i * .21; b.add(ball(.018, 10), "brass", BRASSC, T(x0 - .10, y, 1.56)); u, v = np.meshgrid(np.arange(20) * PI / 10, np.linspace(0, 1, 9)); q = .035 + .075 * v ** .7 + .010 * np.sin(u * 5) * v; b.add(sheet(np.stack([x0 - .115 + np.cos(u) * q * .55, y + np.sin(u) * q, 1.53 - v * (.52 + .08 * (i % 2))], -1)[::-1], True), "cloth", c)
    b.add(rbox(.24, .56, .05, .012), "wood", rgb("8a5a34"), T(x0 - .18, .78, .345)); [pillow(b, T(x0 - .19 - .01 * (i % 2), .60 + .12 * (i % 4), .42 + .07 * (i // 4), rz=PI / 2 + .1 * i), .22, .13, .08, [WHITE, rgb("dfe7ea"), rgb("f0dcc8")][i % 3]) for i in range(7)]
    b.add(lathe([(0, 0), (.09, 0), (.11, .36), (.10, .36), (.08, .02)], 20), "satin", rgb("4a86a8"), T(s0 + .16, .32, .30)); b.add(tube(curve([(s0 + .17, .33, .34), (s0 + .15, .30, .95), (s0 + .12, .28, 1.02), (s0 + .16, .27, 1.05)], 14), .012, 8), "wood", OAK)
    H_ = B(); hl = (cx, 2.4, 4.15); b.add(tube([(cx, 2.4, z1), (cx, 2.4, 4.30)], .006, 6), "rubber", DARK); H_.add(ball(.15, 28), "bulb", (.42, .30, .17), T(*hl)); H_.add(ball(.06, 16), "bulb", (.6, .42, .22), T(x0 - .12, 1.12, 1.98)); b.add(lathe([(.02, 0), (.06, .05)], 14), "brass", BRASSC, T(x0 - .12, 1.12, 1.91))
    return b, L_, H_, rl, hl

# =====================================================================================================================
#  ground, hills, sky
# =====================================================================================================================
def ground_parts():
    """everything between the road and the houses, in one mesh that breathes along"""
    b = B(); Ms, C = [], []
    for g in (-1, 1):
        y = -24.0
        while y < 12.9: L = min(RNG.uniform(.7, .95), 12.98 - y); b.add(rbox(.19, L - .012, .26, .035, 3), "stone", jit(rgb("8e8a86"), .12), T(g * 3.295 + RNG.uniform(-.008, .008), y + L / 2, -.015 + RNG.uniform(-.006, .006), ry=RNG.uniform(-.02, .02))); y += L
        for i in range(int(37.8 / .37)):
            for j in range(3): Ms.append(T(g * (3.575 + j * .365), -24 + (i + .5) * .37, .072 + RNG.uniform(-.006, .006), rx=RNG.uniform(-.012, .012), ry=RNG.uniform(-.012, .012), rz=RNG.uniform(-.01, .01))); C.append(jit(rgb("8b8178"), .16))
        X, Y = np.meshgrid(np.linspace(4.44, 5.9, 12) * g, np.linspace(-24, 14, 200)[::g]); r = np.random.default_rng(5); b.add(sheet(np.stack([X, Y, .115 + .02 * r.random(X.shape) + .03 * ss(4.44, 4.7, abs(X))], -1)), "earth", rgb("3d3a22"))
        n = 15000; P = np.stack([g * r.uniform(4.47, 5.78, n), r.uniform(-24, 13.9, n), np.full(n, .13)], 1); Nr = np.tile([0, 0, 1.0], (n, 1)); k = r.normal(size=(n, 3)) * (1, 1, 0); k /= np.linalg.norm(k, axis=1)[:, None]; up = np.array([0, 0, 1.0]) + k * .35; sd = np.cross(up, r.normal(size=(n, 3))); sd /= np.linalg.norm(sd, axis=1)[:, None]; h = r.uniform(.05, .13, n)[:, None]; M = np.zeros((n, 4, 4)); M[:, 3, 3] = 1; M[:, :3, 0] = sd * .035; M[:, :3, 1] = up * h; M[:, :3, 2] = np.cross(sd, up) * h; M[:, :3, 3] = P; c = np.array(rgb("5f7d36")) * r.uniform(.6, 1.35, n)[:, None]; b.many(LEAF, M, c.clip(0, 1), "leaf", nrm=Nr + k * .3)
    for i in range(18): Ms.append(T(-3.1 + i * .365, 13.12, .072)); C.append(jit(rgb("8b8178"), .16)); Ms.append(T(-3.1 + i * .365, 13.49, .072)); C.append(jit(rgb("8b8178"), .16))
    b.many(rbox(.352, .357, .09, .018), Ms, C, "stone"); x = -3.2
    while x < 3.2: b.add(rbox(.8, .19, .26, .035, 3), "stone", jit(rgb("8e8a86"), .12), T(x + .4, 12.98, -.015)); x += .81
    fences = {1: "f", 2: "h", 4: "f", 5: "h", 6: "f", 7: "h", 8: "h", 3: "f"}; fc = {1: rgb("e9e2d2"), 4: rgb("d9cdb4"), 6: rgb("e9e2d2"), 3: rgb("f0e6cf")}
    for i, sp in SPEC.items():
        if i == 9: continue
        x, y = sp["at"]; g = -1 if x < 0 else 1; dy = y + (sp["door"] if g < 0 else -sp["door"]); lo, hi = y - sp["w"] / 2 - .12, y + sp["w"] / 2 + .12; fx = g * 4.66
        for a, c in ((lo, dy - .48), (dy + .48, hi)):
            if c - a < .3: continue
            if fences[i] == "h": hedge(b, fx + g * .08, (a + c) / 2, .10, .34, c - a, .62 + .05 * math.sin(i * 9), jit(rgb("4a7434"), .15), sp["fl"] if i in (5, 7) else None)
            else:
                n = int((c - a) / .135); w = B
                for k in range(n + 1): b.add(rbox(.022, .078, .56, .012), "woodv", jit(fc[i], .08), T(fx, a + k * (c - a) / n, .39 + RNG.uniform(-.008, .008), rx=RNG.uniform(-.03, .03))); b.add(ball(.036, 8), "woodv", fc[i], T(fx, a + k * (c - a) / n, .68, s=(.4, 1, 1)))
                for z in (.27, .53): beam(b, (fx + g * .025, a, z), (fx + g * .025, c, z), .022, .05, "wood", fc[i])
                for k in range(int((c - a) / .5)): bush_y = a + .3 + k * .5; blob(b, (g * 5.05, bush_y, .28), (.20, .24, .20), 200, .07, jit(rgb("4f7a35"), .2)); flower(b, np.array([(g * 5.05 + RNG.uniform(-.2, .15), bush_y + RNG.uniform(-.2, .2), .42 + RNG.uniform(0, .08)) for _ in range(9)]), RNG.choice([sp["fl"], rgb("f0e6d0"), rgb("e27f9a")]), .03)
        for s in (-1, 1): b.add(rbox(.11, .11, .82, .02), "woodv", WHITE, T(fx, dy + s * .48, .50)); b.add(ball(.07, 16), "satin", WHITE, T(fx, dy + s * .48, .96))
        for k in range(3): b.add(rbox(.40, .62, .07, .03), "stone", jit(rgb("9c9186"), .15), T(g * (4.74 + k * .40), dy + RNG.uniform(-.03, .03), .135, rz=RNG.uniform(-.06, .06)))
        letterbox(b, g * 4.42, dy + .70 * (1 if i % 3 else -1), .11, [rgb("c8472f"), rgb("3f7f86"), rgb("e0ab3c"), rgb("7d9a5a")][i % 4], 0 if g < 0 else PI)
    # the gate of number nine: the only thing that's left of it
    for s in (-1, 1):
        b.add(rbox(.24, .24, 1.12, .035, 3), "stone", rgb("a89f92"), T(s * .66, 13.95, .66)); b.add(rbox(.32, .32, .07, .025), "stone", rgb("b5ab9d"), T(s * .66, 13.95, 1.25)); b.add(ball(.13, 24), "stone", rgb("b5ab9d"), T(s * .66, 13.95, 1.40))
        beam(b, (s * .80, 13.95, .38), (s * 3.3, 13.95, .38), .03, .06, "wood", rgb("d9cfe0")); beam(b, (s * .80, 13.95, .68), (s * 3.3, 13.95, .68), .03, .06, "wood", rgb("d9cfe0")); [b.add(rbox(.085, .025, .66, .012), "woodv", jit(rgb("d9cfe0"), .1), T(s * (.90 + k * .155), 13.925, .46 + (-.05 if k == 7 else 0), ry=(.16 if k == 7 and s > 0 else RNG.uniform(-.02, .02)))) for k in range(16)]
    r = np.random.default_rng(8); n = 420; P = np.stack([np.where(r.random(n) < .8, np.sign(r.random(n) - .5) * r.normal(3.02, .12, n).clip(2.6, 3.17), r.uniform(-3, 3, n)), r.uniform(-20, 12.6, n), r.uniform(.0, .012, n)], 1); P[:, 2] += .05 * (1 - (P[:, 0] / 3.2) ** 2) + .008; k = (np.abs(P[:, 0]) > 2.9) | ((np.abs(P[:, 1]) > 2) & (np.abs(P[:, 1] - 4) > 2)); P = P[k]; leaves(b, P, np.tile([0, 0, 1.0], (len(P), 1)), .085, (.42, .20, .05), .5, .25)
    n = 900; P = np.stack([r.uniform(-3.1, 3.1, n), r.uniform(-14, 12, n), np.zeros(n)], 1); k = (np.abs(P[:, 1]) > 1.9) & (np.abs(P[:, 1] - 4) > 1.8); P = P[k]; P[:, 2] = .05 * (1 - (P[:, 0] / 3.2) ** 2) + .003; b.many(rbox(.022, .017, .012, .006), [T(*p, rz=q, s=s) for p, q, s in zip(P, r.uniform(0, 6, len(P)), r.uniform(.4, 1.5, len(P)) * .5)], np.array([(.12, .115, .11)]) * r.uniform(.4, 2, len(P))[:, None], "stone")
    close_ground(b); return b
def close_ground(b):
    """earth under every joint: between pavement and grass, under the fence of number nine, and where the road runs out into a dark meadow. Without it the sky shines through"""
    st = random.getstate(), np.random.get_state(); r = np.random.default_rng(31); e = rgb("3d3a22")
    def grass(x0, x1, y0, y1, n, z, big=1.0):
        P = np.stack([r.uniform(x0, x1, n), r.uniform(y0, y1, n), np.full(n, z)], 1); k = r.normal(size=(n, 3)) * (1, 1, 0); k /= np.linalg.norm(k, axis=1)[:, None]; up = np.array([0, 0, 1.0]) + k * .35; sd = np.cross(up, r.normal(size=(n, 3))); sd /= np.linalg.norm(sd, axis=1)[:, None]; h = big * r.uniform(.05, .13, n)[:, None]
        M = np.zeros((n, 4, 4)); M[:, 3, 3] = 1; M[:, :3, 0] = sd * .035 * big; M[:, :3, 1] = up * h; M[:, :3, 2] = np.cross(sd, up) * h; M[:, :3, 3] = P; b.many(LEAF, M, (np.array(rgb("5f7d36")) * r.uniform(.6, 1.35, n)[:, None]).clip(0, 1), "leaf", nrm=np.tile([0, 0, 1.0], (n, 1)) + k * .3)
    for g in (-1, 1): X, Y = np.meshgrid(np.linspace(3.30, 5.0, 14) * g, np.linspace(-26, 14.3, 212)[::g]); b.add(sheet(np.stack([X, Y, np.where(abs(X) > 4.3, .104, .02)], -1)), "earth", e, seed=.5)
    X, Y = np.meshgrid(np.linspace(-6, 6, 60), np.linspace(13.3, 14.4, 9)); b.add(sheet(np.stack([X, Y, np.full(X.shape, .100)], -1)), "earth", e, seed=.5); grass(-4.4, 4.4, 13.70, 14.05, 1500, .10)
    X, Y = np.meshgrid(np.linspace(-6, 6, 50), np.linspace(-27.5, -23.6, 24)); b.add(sheet(np.stack([X, Y, -.03 + .20 * ss(-23.7, -24.5, Y) + .02 * r.random(X.shape)], -1)), "earth", e, seed=.5); grass(-5, 5, -27.5, -23.9, 3200, .12, 1.9)
    random.setstate(st[0]); np.random.set_state(st[1])
def nine_gate():
    b = B(); lil = rgb("a98bbb")
    for x in np.linspace(-.44, .44, 8): h = .86 + .16 * math.cos(x * 3.2); b.add(rbox(.075, .03, h, .014), "woodv", jit(lil, .08), T(x, 0, h / 2 + .10))
    for z in (.32, .82): b.add(rbox(1.02, .03, .07, .012), "wood", lil, T(0, .028, z))
    b.add(ball(.03, 12), "brass", BRASSC, T(.42, -.03, .66)); M = T(0, -.035, .66); b.add(lathe([(0, .016), (.19, .016), (.215, .008), (.215, -.012), (0, -.012)], 48), "satin", CREAM, M @ T(rx=PI / 2)); b.add(lathe([(.18, .017), (.19, .022), (.20, .017)], 48), "satin", rgb("4d3a63"), M @ T(rx=PI / 2)); b.add(text("9", .34, .008), "satin", rgb("4d3a63"), M @ T(0, -.022, 0, rx=PI / 2)); return b.obj("gate9")
def empty_plot():
    """number nine is gone: a clean print in the grass, a path to nowhere, one pot"""
    b = B(); r = np.random.default_rng(4); b.add(rbox(4.9, 4.6, .06, .02), "earth", rgb("5b4632"), T(0, 18.7, .15))
    for q in range(26): a = RNG.uniform(0, 1); s = RNG.choice([-1, 1]); p = (s * 2.45, 16.4 + a * 4.6) if RNG.random() < .5 else (RNG.uniform(-2.4, 2.4), 16.4 if s > 0 else 21.0); b.add(rbox(RNG.uniform(.2, .4), .22, .16, .04), "stone", jit(rgb("8d857b"), .2), T(*p, .18, rz=RNG.uniform(-.3, .3)))
    for k in range(3): b.add(rbox(.9 - .1 * k, .3, .12, .025), "stone", rgb("a89f92"), T(0, 15.85 + .3 * k, .16 + .10 * k))
    bush_pot(b, .85, 16.0, .13, 1.1, flowers=rgb("e9b0c8")); return b.obj("plot9")
def tree(seed, col, h=3.6):
    b = B(); r = random.Random(seed); top = np.array([r.uniform(-.2, .2), r.uniform(-.2, .2), h * .55]); b.add(tube(curve([(0, 0, -.2), (.03, .02, h * .2), top * (.6, .6, .75), top], 20), np.linspace(.17, .07, 20), 12), "bark", rgb("5b4433"))
    for i in range(7): a = i * 2.4 + r.random(); q = r.uniform(.3, .95) if i else 0; c = np.array([math.cos(a) * q, math.sin(a) * q, h * .62 + r.uniform(0, .9) * h * .3]); b.add(tube(curve([top * (.8, .8, .8), (c + top) / 2, c], 8), np.linspace(.05, .015, 8), 8), "bark", rgb("5b4433")); k = r.uniform(.55, .85); blob(b, tuple(c), (k, k, k * .82), 1000, .13, jit(col, .15))
    return b
def terrain():
    x = np.concatenate([np.linspace(-90, -14, 40), np.linspace(-13, -5.85, 14), np.linspace(-5, 5, 9), np.linspace(5.85, 13, 14), np.linspace(14, 90, 40)]); y = np.concatenate([np.linspace(-90, -25, 34), np.linspace(-24, 13.96, 30), np.linspace(14.2, 24, 12), np.linspace(25, 110, 46)]); X, Y = np.meshgrid(x, y); d = np.maximum(np.maximum(np.abs(X) - 13, 0), np.maximum(Y - 24, np.maximum(-26 - Y, 0))); Z = .12 + (6.5 * (1 - np.exp(-(d / 42) ** 2))) * (.72 + .30 * np.sin(X * .061 + 1) * np.cos(Y * .047)) + .5 * np.sin(X * .21) * np.cos(Y * .17) * ss(4, 20, d)
    v, f, _ = sheet(np.stack([X, Y, Z], -1)); c = v[f].mean(1); f = f[~((np.abs(c[:, 0]) < 5.8) & (c[:, 1] > -24.2) & (c[:, 1] < 14.0))]; b = B(); b.add((v, f, None), "earth", rgb("4a5a2a")); r = np.random.default_rng(3); q = B(); lights = B()
    def hz(x, y): i = np.argmin(abs(y - globals()["_ty"])); j = np.argmin(abs(x - globals()["_tx"])); return Z[i, j]
    globals()["_ty"], globals()["_tx"] = y, x; gr = 9000; P = np.stack([r.uniform(-12, 12, gr), r.uniform(14.2, 27, gr), np.full(gr, .12)], 1); P = P[~((np.abs(P[:, 0]) < 2.4) & (P[:, 1] > 16.4) & (P[:, 1] < 21))]; leaves(b, P, np.tile([0, 0, 1.0], (len(P), 1)), .16, rgb("5f7d36"), .4, .9)
    for i in range(24): # other people live far away
        a = r.uniform(-1, 1) * 1.1 + (0 if i < 16 else PI); R = r.uniform(38, 74); hx, hy = math.sin(a) * R, math.cos(a) * R + 8; z = hz(hx, hy); M = T(hx, hy, z, rz=r.uniform(-.5, .5), s=r.uniform(.8, 1.2)); c = jit(list(SPEC.values())[i % 9]["col"], .2); q.add(rbox(3.4, 3.2, 2.8, .1), "plaster", c, M @ T(0, 0, 1.3)); v2 = np.array([(-2, -1.9, 2.6), (2, -1.9, 2.6), (2, 1.9, 2.6), (-2, 1.9, 2.6), (0, -1.9, 4.6), (0, 1.9, 4.6)]); q.add((v2, np.array([[1, 2, 5, 4], [3, 0, 4, 5]]), None), "tile", jit(rgb("7a3f31"), .2), M); q.add((v2, np.array([[0, 1, 4], [2, 3, 5]]), None), "plaster", c, M); g = -1 if hy > 0 else 1
        for (wx, wz) in ((-.8, .9), (.8, .9), (-.8, 2.1), (.8, 2.1)): (r.random() < .55) and lights.add(rbox(.62, .06, .72, .02), "bulb", (1, .6, .3), M @ T(wx, g * 1.62, wz))
    return b.obj("land"), q.obj("far"), lights.obj("farlights"), hz

SUN_NIGHT, SUN_DAY = (24, 38), (197, 27)   # by day it stands low, down at the front end of the street and a little to the left: on every face
def sky():
    W = bpy.data.worlds.new("sky"); bpy.context.scene.world = W; W.use_nodes = True; n = N(W.node_tree); M = n.math; d = n("TexCoord").outputs["Generated"]; s = n("SeparateXYZ", Vector=d); z = s.outputs[2]; day = knob(n, "day"); lp = n("LightPath").outputs[0]
    cv = n("VectorMath", operation="DIVIDE", i0=d, i1=n("CombineXYZ", X=M("ADD", M("MAXIMUM", z, 0), .16), Y=M("ADD", M("MAXIMUM", z, 0), .16), Z=1.0).outputs[0]).outputs[0]; cl = n.ramp(n("TexNoise", Vector=cv, Scale=1.15, Detail=7, Roughness=.58, Distortion=.4).outputs[0], [(.46, 0), (.72, 1)])
    nt = n.ramp(z, [(0, (.070, .112, .215)), (.10, (.036, .066, .155)), (.35, (.013, .027, .080)), (1, (.005, .011, .040))]); dy = n.ramp(z, [(0, (1.0, .66, .34)), (.07, (.86, .70, .52)), (.20, (.26, .48, .80)), (.45, (.09, .26, .66)), (1, (.03, .13, .48))])
    a, e = math.radians(5.0), math.radians(11.5); md = (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)); g = M("ARCCOSINE", n("VectorMath", operation="DOT_PRODUCT", i0=n("VectorMath", operation="NORMALIZE", i0=d).outputs[0], i1=md).outputs["Value"]); disc = n.ramp(M("DIVIDE", g, math.radians(2.7)), [(.955, 1), (1, 0)]); halo = M("POWER", n.ramp(M("DIVIDE", g, math.radians(38)), [(0, 1), (1, 0)]), 3.0)
    nt = n.mix(M("MULTIPLY", cl, .55), nt, n.mix(halo, (.045, .068, .125), (.42, .50, .62))); st = n("TexVoronoi", Vector=d, Scale=95); br = n("SeparateColor", Color=st.outputs[1]).outputs[0]; stars = M("MULTIPLY", M("MULTIPLY", n.ramp(st.outputs[0], [(.035, 1), (.085, 0)]), M("POWER", br, 4)), M("MULTIPLY", M("SUBTRACT", 1, cl), M("GREATER_THAN", z, .02))); nt = n.mix(1, nt, n.mix(stars, (0, 0, 0), (1.6, 1.7, 2.0)), "ADD")
    nt = n.mix(1, nt, n.mix(halo, (0, 0, 0), (.24, .30, .42)), "ADD"); cr = n.ramp(n("TexNoise", Vector=d, Scale=46, Detail=5).outputs[0], [(.36, .50), (.60, 1)]); nt = n.mix(disc, nt, n.mix(1, (4.6, 4.3, 3.6), cr, "MULTIPLY")); dy = n.mix(M("MULTIPLY", cl, .55), dy, (1.0, .80, .60)); c = n.mix(day, nt, dy)
    b1 = n("Background", Color=c, Strength=1.0); b2 = n("Background", Color=n.mix(day, n.ramp(z, [(0, (.075, .125, .26)), (1, (.040, .075, .19))]), dy), Strength=n.math("ADD", .50, n.math("MULTIPLY", day, .25))); gl = n("LightPath").outputs["Is Glossy Ray"]; x = n("MixShader", i0=M("MAXIMUM", lp, gl), i1=b2.outputs[0], i2=b1.outputs[0]); o = n("OutputWorld"); n.link(x.outputs[0], o.inputs[0]); W.cycles.sampling_method = "MANUAL"; W.cycles.sample_map_resolution = 128; W.mist_settings.start = 6; W.mist_settings.depth = 85; W.mist_settings.falloff = "LINEAR"; return W

def grade(sc):
    """haze that grows with distance, light that blooms in a real lens"""
    sc.view_layers[0].use_pass_mist = True; sc.use_nodes = True; t = sc.node_tree; t.nodes.clear(); R = t.nodes.new("CompositorNodeRLayers"); mx = t.nodes.new("CompositorNodeMixRGB"); m = t.nodes.new("CompositorNodeMath"); m.operation = "MULTIPLY"; m.use_clamp = True; t.links.new(R.outputs["Mist"], m.inputs[0]); m.inputs[1].default_value = .9; t.links.new(m.outputs[0], mx.inputs[0]); t.links.new(R.outputs["Image"], mx.inputs[1]); mx.inputs[2].default_value = (.05, .085, .17, 1)
    g = t.nodes.new("CompositorNodeGlare"); g.glare_type = "BLOOM"; g.quality = "MEDIUM"
    for k, v in (("Threshold", 1.0), ("Smoothness", .5), ("Strength", .35), ("Size", .55), ("Maximum", 12.0)):
        if k in g.inputs: g.inputs[k].default_value = v
    t.links.new(mx.outputs[0], g.inputs["Image"]); o = t.nodes.new("CompositorNodeComposite"); t.links.new(g.outputs["Image"], o.inputs[0]); return dict(mix=mx, amount=m.inputs[1], glare=g)

# =====================================================================================================================
#  the town
# =====================================================================================================================
LAMPS = [(-3.52, -7.2, 0), (3.52, -2.75, 1), (-3.52, 6.0, 0), (3.52, 7.7, 1), (-3.52, 11.6, 0), (3.52, 12.3, 1)]
CARS = [(2.25, -4.6, 0.0), (-2.25, 8.9, PI), (2.25, 10.4, .02)]
TRUCK = (-2.05, -9.6, 0.0)

def tune(sc):
    """2,600 pictures have to be rendered. What glows (rooms, bulbs, eyes) is not sampled as a lamp: every one of them has a real lamp next to it. Saves 40 %."""
    for m in MATS.values(): m.cycles.emission_sampling = "NONE"
    c = sc.cycles; c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transparent_max_bounces = 4, 1, 2, 16; c.use_light_tree = False; c.light_sampling_threshold = .04; c.adaptive_threshold = .07; c.adaptive_min_samples = 8; c.denoising_prefilter = "FAST"; sc.render.use_motion_blur = False; sc.render.compositor_device = "GPU"

class Town:
    """height(x, y)    where feet are.   normal(x, y)   which way is up there.
    windows           list of ids like "3.1" (house 3, window 1); "3.1" is Milo's room, "3.2" the stairs, "3.room" the same as "3.1".
    step(i), shelf(u), room(x, y, z)   world points: stair i (0 = lowest), the shelf from its high end (0) to its low end (1), any point in the house of Milo"""
    def __init__(s, haze=True):
        random.seed(3); np.random.seed(3); RNG.seed(7); _TX.clear(); materials(); s.sc = bpy.context.scene; s.skin = Skin(); s.face = Face(s.skin); s._last = None; s._g = None; s.win = {}; s.lit = {}; s.world = sky(); s.look = grade(s.sc) if haze else None
        s.ground = ground_parts().obj("ground"); s.gv = np.empty(len(s.ground.data.vertices) * 3, "f4"); s.ground.data.vertices.foreach_get("co", s.gv); s.gv = s.gv.reshape(-1, 3).astype("f8"); s.land, s.far, s.farlights, hz = terrain()
        s.houses = {}
        for i, sp in SPEC.items():
            x, y = sp["at"]; M = T(x, y, 0, rz=0 if i == 9 else (PI / 2 if x < 0 else -PI / 2)); root = empty(f"house{i}"); root.matrix_world = Matrix(M.tolist()); f, b, wins = house(i, sp); h = Car(); h.root = root; h.front = f.obj(f"front{i}", root); h.body = b.obj(f"body{i}", root); h.front.color = (1, .62, .3, .05); s.houses[i] = h; k = 0
            for k, w in enumerate(wins):
                L = bpy.data.lights.new("window", "AREA"); L.shape = "RECTANGLE"; L.size, L.size_y = w.w, w.h; L.color = tuple(q ** 1.5 for q in w.tint); l = link(bpy.data.objects.new("window", L), root); l.matrix_local = Matrix((w.M @ T(0, -.14, 0, rx=PI / 2)).tolist()); l.rotation_euler.x = PI / 2; l.visible_camera = l.visible_glossy = False; L.spread = math.radians(150); r = w.room.obj("room", root) if w.room else None
                if r: r.matrix_local = Matrix(w.M.tolist())
                s.win[f"{i}.{k}"] = (r, L, w)
        s.windows = list(s.win); M3 = s.houses[3].root; b, L1, H1, rl, hl = interior(); s.inside = b.obj("inside3", M3); s.roomlights, s.halllights = L1.obj("roomlights", M3), H1.obj("halllights", M3); s.M3 = np.array(M3.matrix_world)
        def pt(p, e, size, col): L = bpy.data.lights.new("in", "POINT"); L.color = col; L.shadow_soft_size = size; o = link(bpy.data.objects.new("in", L), M3); o.location = p; o.visible_camera = o.visible_glossy = False; return L, e
        s.inlights = {"3.1": [pt(rl, 42, .09, (1, .58, .27)), pt((.4, 1.9, 4.35), 48, .35, (1, .74, .48))], "3.2": [pt(hl, 85, .15, (1, .70, .40)), pt((RM["x0"] - .22, 1.12, 1.98), 26, .07, (1, .62, .30))]}; s.inside.color = (1, .7, .4, .015); d = SPEC[3]; b = B(); door_leaf(b, T(.42, 0, 0), d["dc"]); s.door3 = b.obj("door3", M3); s.door3.color = (1, .7, .4, .04); s.door3.location = (d["door"] - .42, .04, .3)
        s.shutter = LOOSE["b"].obj("shutter9", s.houses[9].root); s.gate = nine_gate();s.gate.location = (0, 13.95, .02); s.plot = empty_plot(); s.lamps = []
        for x, y, r in LAMPS: o, L, k = lamp(); s.lamps.append((o, L, k, x, y, PI * r))
        s.cars = [car("car0", rgb("c9483a"), CREAM, 1.0, "SHH 1"), car("car1", rgb("4f8a8c"), rgb("dfe6d8"), 1.06, "ZZZ 7"), car("car2", rgb("e0a63a"), rgb("7a4a30"), .94, "PSST 3")]; s.truck = truck(); s.truck_light = pt((0, 0, 0), 1, .1, (1, .7, .4))[0]; o = next(q for q in bpy.data.objects if q.data == s.truck_light); o.parent = s.truck.root; o.location = (0, -.35, 1.78)
        tr = [tree(1, rgb("5d8040")), tree(2, rgb("8a7a30"), 4.4), tree(3, rgb("a8612c"), 3.9)]; tr = [q.obj("tree") for q in tr]; r = random.Random(5); [setattr(q, "hide_render", True) for q in tr]
        spots = [(-7.4, 14.6, 1.0), (7.5, 14.8, 1.1), (-4.9, 24.5, 1.5), (4.6, 26, 1.6), (9, 21, 1.6), (-9.5, 20, 1.5), (-5.2, -9.3, .95), (5.3, -9.9, 1.0), (-5.6, -13.5, 1.15), (5.5, -14.2, 1.1), (-6.3, -18.5, 1.3), (6.4, -19.5, 1.3), (-2, -27, 1.4), (2.6, -28, 1.6), (0.2, -31, 1.5)] + [(g * r.uniform(12.3, 17), y + r.uniform(-1, 1), r.uniform(1.3, 1.9)) for g in (-1, 1) for y in range(-22, 24, 5)] + [(math.sin(a) * R, math.cos(a) * R + 10, r.uniform(1.2, 2.2)) for a, R in ((r.uniform(-1.25, 1.25), r.uniform(26, 72)) for _ in range(46))]
        for k, (x, y, q) in enumerate(spots): o = link(bpy.data.objects.new("tree", tr[k % 3].data)); o.location = (x, y, float(hz(x, y)) - .05 if abs(x) > 5.9 or y > 14 or y < -24.2 else .1); o.scale = (q,) * 3; o.rotation_euler.z = r.uniform(0, 6)
        s._line(); s.moon = kit.sun(*SUN_NIGHT, .55, (.55, .72, 1.0), 1.2); s.sun = kit.sun(*SUN_DAY, 4, (1.0, .70, .40), 1.4); s.bounce = None; col = bpy.data.collections.new("no moon shadow"); col.objects.link(s.lamps[3][0]); s.moon.light_linking.blocker_collection = col; col.collection_objects[0].light_linking.link_state = "EXCLUDE"   # its head lay as a smudge on the right manhole
        tune(s.sc); s.set()
    def _line(s): # pillow cases and socks dry between number 3 and 4; at the south end the road is closed with a sign
        b = B(); c = curve([(-5.7, 2.3, 5.0), (-2.5, 2.2, 4.62), (0, 2.1, 4.5), (2.6, 2.05, 4.62), (5.7, 2.0, 5.0)], 60); b.add(tube(c, .008, 6), "cloth", rgb("d9cdb4"))
        for i, (x, k) in enumerate(((-3.9, 0), (-3.1, 1), (-2.75, 1), (-1.9, 0), (-.9, 2), (.2, 0), (1.05, 1), (1.4, 1), (2.2, 2), (3.2, 0))):
            j = np.argmin(abs(c[:, 0] - x)); p = c[j]; col = [WHITE, rgb("e9c7b4"), rgb("bcd3d6"), rgb("f0dca0"), rgb("c8553d")][(i * 2 + k) % 5]; w, h = ((.62, .46), (.15, .34), (.42, .6))[k]; u, v = np.meshgrid(np.linspace(-.5, .5, 14), np.linspace(0, 1, 9)); P = np.stack([p[0] + u * w * (1 - .05 * v) + (.10 * (v > .7) * (k == 1)), p[1] + .03 * np.sin(u * 9 + i) * v + .05 * v, p[2] - v * h], -1); b.add(sheet(P), "cloth", col); b.add(sheet(P[:, ::-1] + (0, .012, 0)), "cloth", col); [b.add(rbox(.02, .035, .07, .006), "wood", rgb("c99a62"), T(p[0] + g * w * .4, p[1], p[2] + .012)) for g in (-1, 1)]
        s.line = b.obj("line"); s.line.visible_shadow = False   # a dark patch on the road with nothing above it looks like a hole
        b = B(); x, y = 4.0, -8.3; b.add(rbox(.08, .08, 1.5, .015), "woodv", rgb("cbbd9d"), T(x, y, .85)); M = T(x, y - .05, 1.62, rz=.10); b.add(rbox(.92, .05, .52, .03, 3), "wood", rgb("35566b"), M); b.add(text("Shhh...", .25, .008), "satin", CREAM, M @ T(0, -.028, .04, rx=PI / 2)); b.add(text("the street is asleep", .068, .004), "satin", CREAM, M @ T(0, -.028, -.16, rx=PI / 2)); s.sign = b.obj("sign"); s.signat = (x, y)
    # ---------- questions
    def height(s, x, y): z = s.skin.z(x, y); return float(z) if np.ndim(z) == 0 else z
    def normal(s, x, y, e=.12): d = s.skin.disp; return Vector((-(float(d(x + e, y)) - float(d(x - e, y))) / (2 * e), -(float(d(x, y + e)) - float(d(x, y - e))) / (2 * e), 1)).normalized()
    def room(s, x, y, z): return Vector((s.M3 @ np.array([x, y, z, 1.0]))[:3])
    def step(s, i): return s.room((RM["sx0"] + RM["x0"] - .04) / 2, RM["step0"] + (i + .5) * RM["going"], .306 + (i + 1) * RM["rise"])
    def shelf(s, u): (a, b), (c, d) = SHELF; return s.room(lerp(a, c, u), RM["y1"] - .17, lerp(b, d, u) + .02)
    # ---------- controls
    def set(s, phase=0.0, strength=1.0, mood="asleep", covers=None, look=(0, -3.2, 1.0), blink=0.0, chew=0.0, face=None, time=0.0, windows=None, lamps=1.0, nine=0.0, cars=None, truck=None, bell=0.0, clapper=None, door=0.0, exposure=0.0, jump=(0, 0), shutter=0.0):
        """jump      number nine: metres above its place, degrees it leans[, degrees it tips forward, metres it stands further back]; shutter 0 hangs .. 1 lies in the grass
        phase    the breath, 0..1 is one breath in and out (keep it still and the breath is held); strength 0..1.5
        mood      "asleep" "awake" "puppy" "happy" "chew" "burp", or a mix like {"awake": .3, "puppy": .7}
        covers    0..1 the manhole covers alone (else the mood decides); face = {"open": .5, "pupil": .8, ...} changes single values of MOOD
        look      point the eyes look at; blink 0..1; chew: counts chews (1.0 = left and right once), used by the mood "chew"
        time      0 deep night .. 1 golden Friday afternoon
        windows   one number for all, or {"3.1": 1, ...} (all others are off); lamps: one number or a list of 6
        nine      0 gone (gate and number) .. 1 there (between: it stands in the ground, always at its full size)
        cars      list of 3 (x, y, turn); truck (x, y, turn) or a dict(x, y, turn, z, pitch, scale). bell: degrees it swings; door 0..1 the door of Milo's house"""
        w = {mood: 1.0} if isinstance(mood, str) else mood; t = sum(w.values()) or 1; c = {k: sum(MOOD[m][k] * q for m, q in w.items()) / t for k in MOOD["awake"]}
        if covers is not None: c["covers"] = covers
        c["blink"] = blink; c.update(face or {}); sk = s.skin
        if w.get("chew"): q = abs(math.sin(chew * 2 * PI)); c["open"] += .20 * q * w["chew"] / t; c["chewx"] = w["chew"] / t
        sk.c = c; sk.phase, sk.strength, sk.chew = phase, strength, chew; night = 1 - float(ss(.10, .75, time)); day = float(ss(.15, 1.0, time)); s.face.night = night; key = (phase, strength, chew, tuple(c.items()), tuple(look), night)
        if key != s._last: s._last = key; s.face.pose(look)
        g = (phase, strength, c["wake"], c["cheek"], chew if c["chewx"] else 0, c["tip"], c.get("lump"))
        if g != s._g: v = s.gv.copy(); v[:, 2] += sk.disp(v[:, 0], v[:, 1]); move(s.ground, v); s._g = g
        # light
        turn("day", day); turn("night", night); turn("wet", lerp(1.0, -.6, day)); turn("deep", day); [setattr(q[0], "visible_shadow", day < .5) for q in s.lamps[::2]]; s.moon.data.energy = 1.15 * night; s.sun.data.energy = 9.5 * day; hide(s.moon, night < .01); hide(s.sun, day < .01); s.sc.view_settings.exposure = lerp(.55, -.22, day) + exposure
        if s.look: s.look["mix"].inputs[2].default_value = (lerp(.060, .95, day), lerp(.100, .66, day), lerp(.205, .42, day), 1); s.look["amount"].default_value = lerp(.85, .30, day)
        d = windows if isinstance(windows, dict) else {k: (0 if windows is None else windows) for k in s.windows}; d = {("3.1" if k == "3.room" else k): v for k, v in d.items()}; dim = lerp(1, .30, day)
        for k, (r, L, q) in s.win.items():
            v = float(d.get(k, 0)); gone = k[0] == "9" and nine < .5; L.energy = 0 if gone else 7.5 * v * q.w * q.h * dim; hide(next(o for o in s._lamp_objs() if o.data == L), v < .01 or gone or k in s.inlights)
            if r: r.color = (*q.tint, max(v * lerp(1, 1.6, day), .02 * night + .32 * day))
        for k, ls in s.inlights.items():
            for L, e in ls: L.energy = 1.6 * e * float(d.get(k, 0))
        s.roomlights.color = (1, .66, .34, .16 * float(d.get("3.1", 0))); s.halllights.color = (1, .66, .34, .16 * float(d.get("3.2", 0))); s.farlights.color = (1, .6, .3, .16 * night)
        for h in s.houses.values(): h.front.color = (1, .58, .26, .045 * night)
        ls = [lamps] * 6 if isinstance(lamps, (int, float)) else lamps
        for (o, L, k, x, y, r), v in zip(s.lamps, ls):
            n = s.normal(x, y); n = Vector((n.x * .3, n.y * .3, 1)).normalized(); o.matrix_world = Matrix.Translation((x, y, s.height(x, y))) @ n.to_track_quat("Z", "Y").to_matrix().to_4x4() @ Matrix.Rotation(r, 4, "Z"); L.energy = 210 * v * lerp(1, .15, day); o.color = (1, .62, .28, v * lerp(1, .25, day)); k.color = (1, 1, 1, v * night); hide(k, v * night < .02)
        x, y = s.signat; s.sign.location.z = float(sk.disp(x, y)); s.gate.location.z = .05 + float(sk.disp(0, 13.9)); h = s.houses[9]; q = max(nine, .001); hide(s.plot, nine > .02); [hide(o, nine < .02) for o in [h.front, h.body, s.shutter] + [s.win[k][0] for k in s.windows if k[0] == "9"]]; jx = (*jump, 0, 0)[:4]; h.root.location = (SPEC[9]["at"][0], SPEC[9]["at"][1] + jx[3], -7.9 * (1 - q) + jx[0]); h.root.rotation_euler = (math.radians(jx[2]), math.radians(jx[1]), 0)
        a, d_ = float(ss(0, .45, shutter)), max(0, (shutter - .45) / .55); S = LOOSE["at"]; s.shutter.matrix_local = Matrix.Translation((S[0, 3] + .10 * a + .25 * d_, S[1, 3] - .55 * d_, lerp(S[2, 3] - .06 * a, .72, d_ ** 2))) @ Matrix.Rotation(math.radians(24 * a - 14 * d_), 4, "Y") @ Matrix.Rotation(math.radians(-16 * d_), 4, "X") @ Matrix.Rotation(.10, 4, "Z")
        for i, k in enumerate(s.cars): x, y, r = (cars or CARS)[i][:3]; s._ride(k, x, y, r, home=CARS[i])
        q = truck if isinstance(truck, dict) else dict(zip(("x", "y", "turn"), truck or TRUCK)); s._ride(s.truck, q["x"], q["y"], q.get("turn", 0), q.get("z"), q.get("pitch", 0), q.get("scale", 1), TRUCK); s.truck.bell.rotation_euler = (0, math.radians(bell), 0); s.truck.clap.rotation_euler = (0, math.radians(-bell * .55 if clapper is None else clapper), 0); s.truck.body.color = (1, .72, .42, .35 * night); s.truck_light.energy = 14 * night + 45 * day
        s.door3.rotation_euler.z = -1.9 * -door
    def _lamp_objs(s):
        if not hasattr(s, "_lo"): s._lo = [o for o in bpy.data.objects if o.type == "LIGHT" and o.name.startswith("window")]
        return s._lo
    def _ride(s, k, x, y, r, z=None, pitch=0, scale=1, home=(0, 0, 0)):
        f = Vector((-math.sin(r), math.cos(r), 0)); sd = Vector((f.y, -f.x, 0)); h = lambda a, b: s.height(*(Vector((x, y, 0)) + f * a + sd * b).xy); F, Bk, Rr, Lf = [(h(a, .6) + h(a, -.6)) / 2 for a in (k.base, -k.base)] + [(h(k.base, a) + h(-k.base, a)) / 2 for a in (.6, -.6)]
        fw = (f * 2 * k.base + Vector((0, 0, F - Bk))).normalized(); rt = (sd * 1.2 + Vector((0, 0, Rr - Lf))).normalized(); up = rt.cross(fw).normalized(); rt = fw.cross(up); M = Matrix((rt, fw, up)).transposed().to_4x4(); k.root.matrix_world = Matrix.Translation((x, y, (F + Bk) / 2 if z is None else z)) @ M @ Matrix.Rotation(pitch, 4, "X") @ Matrix.Scale(scale, 4); d = (x - home[0]) * f.x + (y - home[1]) * f.y
        for w in k.wheels: w.rotation_euler.x = -d / k.R

def build(haze=True): return Town(haze)
