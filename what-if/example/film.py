"""What if you had eyes on the back of your head?  The film.  setup(w, h) once, at(t) poses second t.

TIME    Nothing in here is a second. S("[eyes] on") / E("[eyes] on") are the start / end of the word in brackets, read from timing.json; an offset is counted in beats, one beat = the mean length of a word in the recording.
FRAME   F(wide, tall) picks the value for the format. fit() finds the place of the camera so that the given heads and hands fill the safe part of either picture; in the tall one that part ends above the captions.
CHANGE  savanna >eye> sea >wing/paper> class >wood> garden >lights out> bedroom >pillow> inside the pillow |cut| bedroom >pillow> inside |cut| ceiling >quilt/cape> barber >eye> meadow >fox tail/mane> savanna = first picture"""
import bpy, math, json, os, re, numpy as np
import kit, cast, places, sculpt
from mathutils import Matrix, Vector, Quaternion, Euler
from cast import ang, to
from sculpt import hx, ell, box, tube, bez, solid, put, new, empty, COLL
from kit import smooth, lerp
HERE = os.path.dirname(os.path.abspath(__file__)); PI = math.pi

# =============== the clock: words ===============
TM = json.load(open(os.path.join(HERE, "timing.json"), encoding="utf-8")); LEN = TM["length"]; norm = lambda s: re.sub(r"[^a-z']", "", s.lower())
WL = [(a, b, norm(w)) for a, b, w in TM["words"]]; B = sum(b - a for a, b, _ in WL) / len(WL); _fw = {}
def find(ph, n=1):
    if (ph, n) not in _fw:
        k = ph.split(); lo = next((i for i, x in enumerate(k) if "[" in x), 0); hi = next((i for i, x in enumerate(k) if "]" in x), len(k) - 1); q = [norm(x) for x in k]; hit = [i for i in range(len(WL) - len(q) + 1) if [x[2] for x in WL[i:i + len(q)]] == q]
        assert len(hit) >= n, f"timing.json has no '{ph}' number {n}"; i = hit[n - 1]; _fw[ph, n] = (WL[i + lo][0], WL[i + hi][1])
    return _fw[ph, n]
def S(ph, off=0., n=1): return find(ph, n)[0] + off * B
def E(ph, off=0., n=1): return find(ph, n)[1] + off * B

# =============== easing, poses ===============
def cl(v, a=0., b=1.): return min(b, max(a, v))
def back(u): u = cl(u); return smooth(u) - (.06 * math.sin(PI * u / .3) ** 2 if u < .3 else 0) + (.07 * math.sin(PI * (u - .7) / .3) ** 2 if u > .7 else 0)     # wind-up, stretch, settle
def snap(u): u = cl(u); return 1 - (1 - u) ** 3 * math.cos(u * 5.2)     # arrives at once, swings, settles
EASE = dict(io=lambda u: smooth(u), back=back, snap=snap, out=lambda u: 1 - (1 - cl(u)) ** 3, inn=lambda u: cl(u) ** 3, lin=lambda u: cl(u), cut=lambda u: 1. if u > 0 else 0.)
def seg(t, a, b, e="io"): return EASE[e]((t - a) / max(b - a, 1e-6))
def bump(t, a, b): u = (t - a) / (b - a); return math.sin(PI * u) ** 2 if 0 < u < 1 else 0.
def mixv(k, a, b, u):
    if k == "mouth":
        a, b = ({m: 1.} if isinstance(m, str) else m for m in (a, b)); v = cl(u); return {q: a.get(q, 0) * (1 - v) + b.get(q, 0) * v for q in {**a, **b} if a.get(q, 0) * (1 - v) + b.get(q, 0) * v > 1e-4}
    if isinstance(a, (int, float)) and isinstance(b, (int, float)): return a + (b - a) * u
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b): return tuple(mixv("", x, y, u) for x, y in zip(a, b))
    return b if u > .5 else a
def pose(c, t, base, *keys, **live):
    """base pose, then (when, beats, changes[, ease]) one after the other; live = values that win at the end"""
    p = {**c.p0, **base}
    for k in keys:
        w, d, ch = k[:3]
        if t <= w: continue
        u = EASE[k[3] if len(k) > 3 else "back"]((t - w) / (d * B)); p.update({q: mixv(q, p[q], v, u) for q, v in ch.items()})
    p.update(live); sq = p.pop("shut", {})
    for q, n in (("lid", "lids"), ("blid", "blids")):
        for s in "LR":
            f = sq.get(q + s, 1.); v = p[q + s] or p[n]; p[q + s] = tuple(max(0., x * f) for x in v)
    c.p = dict(c.p0); c.show(True); c.set(**p); return c
def lid(t, w, d=1.5): u = (t - w) / (d * B); return 1. if not 0 < u < 1 else (1 - smooth(u / .4) if u < .4 else smooth((u - .5) / .5) if u > .5 else 0.)
def blinks(t, front=(), backL=(), backR=()):
    f = np.prod([lid(t, w) for w in front]) if len(front) else 1.; g = lambda W: float(np.prod([lid(t, w, 2.2) for w in W])) if len(W) else 1.
    return dict(lidL=float(f), lidR=float(f), blidL=g(backL), blidR=g(backR))
def track(t, p0, *keys):
    """a point that jumps from target to target like a gaze"""
    p = Vector(p0)
    for k in keys:
        w, d, q = k[:3]
        if t > w: p = p.lerp(Vector(q), EASE[k[3] if len(k) > 3 else "out"]((t - w) / (d * B)))
    return tuple(p)
def wave(t, cycles, ph=0.): return math.sin(2 * PI * cycles * t / LEN + ph)     # whole cycles per film: the end meets the beginning
def walk(d, st, hw, ank, lift=.07, back_=1.):
    """feet that stay where they stand while the body travels d metres; st = one step"""
    o = {}
    for i, (q, s) in enumerate(((1, "L"), (-1, "R"))):
        p = (d / (2 * st) + .5 * i) % 1
        if p < .5: y, z, f = -st / 2 + st * p * 2, 0., 0.
        else: u = p * 2 - 1; y, z, f = st / 2 - st * smooth(u), lift * math.sin(PI * u), -26 * math.sin(PI * u) * (1 - u) + 10 * u * (1 - u)
        o["leg" + s] = to((q * hw, y, ank + z)); o["foot" + s] = (f, 6)
    o["hip"] = (0, 0, -.03 + .016 * math.cos(4 * PI * d / (2 * st) + PI)); return o
def env(u): return cl(min(7 * u, 7 * (1 - u)))     # grows out of standing and ends in standing
def gait(u, d, st, hw, ank, lift=.07):
    w, e = walk(d, st, hw, ank, lift), env(u); n = dict(legL=to((hw, 0, ank)), legR=to((-hw, 0, ank)), footL=(0, 8), footR=(0, 8), hip=(0, 0, 0)); return {k: mixv("", n[k], w[k], e) for k in w}
def lying(phi):
    """on the bed, head to the wall. phi 0 = on the back, 180 = on the belly"""
    e = (Matrix.Rotation(-PI / 2, 3, "X") @ Matrix.Rotation(math.radians(phi), 3, "Z")).to_euler("YXZ"); return dict(turn=math.degrees(e.z), tilt=(math.degrees(e.x), math.degrees(e.y)))

# =============== the camera ===============
ASP, TALL = 16 / 9, False
def F(a, b): return b if TALL else a
def halves(mm): k = 18. / mm; return (k * ASP, k) if TALL else (k, k / ASP)
def fit(az, el, pts, mm=36, safe=None, foc=None, f=4., roll=0., yb=.5, xb=.5):
    """camera that sees the balls pts = (x, y, z, r) from direction az (0 = from -y, 90 = from +x), el, as big as the safe frame allows"""
    a, e = math.radians(az), math.radians(el); d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))); q = (-d).to_track_quat("-Z", "Y"); R = q.to_matrix().transposed(); hw, hh = halves(mm); s = safe or F((-.90, .90, -.88, .86), (-.90, .90, -.14, .84)); P = [(R @ Vector(p[:3]), p[3]) for p in pts]; lim = []
    for ax, tl, tr in ((0, s[0] * hw, s[1] * hw), (1, s[2] * hh, s[3] * hh)):
        A = max(p[ax] + r * math.sqrt(1 + tr * tr) + tr * p.z for p, r in P); C = min(p[ax] - r * math.sqrt(1 + tl * tl) + tl * p.z for p, r in P); lim.append((A, C, tl, tr))     # A - tr*z <= c <= C - tl*z
    z = max((A - C) / (tr - tl) for A, C, tl, tr in lim); c = [lerp(A - tr * z, C - tl * z, b) for (A, C, tl, tr), b in zip(lim, (xb, yb))]; p = R.transposed() @ Vector((c[0], c[1], z))
    if roll: q = q @ Quaternion((0, 0, 1), math.radians(roll))
    return dict(p=p, q=q, mm=mm, foc=max(.05, (Vector(foc or pts[0][:3]) - p).dot(-d)), f=f)
def view(p, target, mm=36, foc=None, f=4., roll=0.): p = Vector(p); q = (Vector(target) - p).to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), math.radians(roll)); return dict(p=p, q=q, mm=mm, foc=(Vector(foc or target) - p).length, f=f)
def eyecam(c, n, dist, mm=30):
    """straight in front of one eye; dist 0 = inside the pupil"""
    e = next(e for e in c.eyes if e["n"] == n); M = c.M @ c.H @ e["eye"].e.matrix_basis @ e["eye"].ball.matrix_basis; d = (M.to_3x3() @ Vector((0, -1, 0))).normalized(); p = M @ Vector((0, -.80, 0)); return {**view(p + d * dist, p, mm, None, 45.), "c": p}
def camera(t, first, *keys):
    c = dict(first)
    for k in keys:
        w, d, s = k[:3]
        if t <= w: continue
        u = EASE[k[3] if len(k) > 3 else "io"]((t - w) / (d * B)); s = s() if callable(s) else s; m = s.get("c") or c.get("c")
        if m is not None:     # into or out of a pupil: every moment the same share of the way that is left, the eye stays in the middle
            a, b = c["p"] - m, s["p"] - m; inn = "c" in s; dr = a.normalized().lerp(b.normalized(), u).normalized(); q = (-dr).to_track_quat("-Z", "Y"); q = (c["q"] if inn else s["q"]).slerp(q, smooth(1.5 * (u if inn else 1 - u))); lg = lambda x, y: math.exp(lerp(math.log(x), math.log(y), u))
            c = dict(p=m + dr * lg(a.length, b.length), q=q, mm=lerp(c["mm"], s["mm"], u), foc=lg(c["foc"], s["foc"]), f=lerp(c["f"], s["f"], u), **({"c": m} if u < 1 or inn else {})); continue
        c = dict(p=c["p"].lerp(s["p"], u), q=c["q"].slerp(s["q"], cl(u)), mm=lerp(c["mm"], s["mm"], u), foc=math.exp(lerp(math.log(c["foc"]), math.log(s["foc"]), u)), f=lerp(c["f"], s["f"], u))
    CAM.location = c["p"]; CAM.rotation_quaternion = c["q"]; d = CAM.data; d.lens = c["mm"]; d.dof.focus_distance = c["foc"]; d.dof.aperture_fstop = c["f"]; NOW.update(c); return c
NOW = {}
def near(spec, ob, nx, ny, depth, s=1., R=(0, 0, 0)):
    """a prop close to the lens of a resting camera; it stays there in the world while the camera moves"""
    hw, hh = halves(spec["mm"]); ob.matrix_basis = Matrix.Translation(spec["p"] + spec["q"] @ Vector((nx * hw * depth, ny * hh * depth, -depth))) @ Matrix.Scale(s, 4) @ Euler([math.radians(v) for v in R]).to_matrix().to_4x4(); shown(ob, True); return ob
def shown(o, on): o.hide_render = o.hide_viewport = not on

# =============== the stage ===============
P, C, X, LIGHT, WIND, VAL = {}, {}, {}, {}, {}, {}
def setup(w, h):
    global CAM, ASP, TALL
    ASP, TALL = w / h, h > w; kit.reset(w, h, 48); sculpt.reset_cache(); sculpt.grade(); [d.clear() for d in (P, C, X, LIGHT, WIND, VAL, NOW)]
    CAM = kit.camera(36, 4., 3.); CAM.rotation_mode = "QUATERNION"; CAM.data.clip_start = .004; finish()
def finish():
    """the last touch: bright things glow a little, the corners fall off a little"""
    sc = bpy.context.scene; sc.use_nodes = True; tr = sc.node_tree; tr.nodes.clear(); N_, L = tr.nodes.new, tr.links.new; sc.render.compositor_device = "GPU"; a, o = N_("CompositorNodeRLayers"), N_("CompositorNodeComposite"); g = N_("CompositorNodeGlare"); g.glare_type = "BLOOM"; g.quality = "MEDIUM"
    for k, v in (("Threshold", 1.0), ("Smoothness", .4), ("Strength", .22), ("Size", .5), ("Saturation", 1.)): g.inputs[k].default_value = v
    e = N_("CompositorNodeEllipseMask"); e.inputs["Size"].default_value = (1.02, 1.02) if "Size" in e.inputs else None; b = N_("CompositorNodeBlur"); b.filter_type = "FAST_GAUSS"; b.inputs["Size"].default_value = (ASP * 330, 330) if not TALL else (330, 330 / ASP); m = N_("CompositorNodeMixRGB"); m.blend_type = "MULTIPLY"; r = N_("CompositorNodeMapRange"); r.inputs["To Min"].default_value = .72; r.inputs["To Max"].default_value = 1.
    L(a.outputs["Image"], g.inputs["Image"]); L(e.outputs[0], b.inputs["Image"]); L(b.outputs[0], r.inputs[0]); L(g.outputs["Image"], m.inputs[1]); L(r.outputs[0], m.inputs[2]); L(m.outputs[0], o.inputs[0])
def place(nm):
    if nm not in P: P[nm] = (pillow_place if nm == "pillow" else places.ALL[nm])(); dress(nm, P[nm]); sculpt.quiet()
    places.only(P[nm], P.values()); return P[nm]
def who(nm):
    if nm not in C: C[nm] = cast.ALL[nm](); C[nm].p0 = dict(C[nm].p)
    return C[nm]
def prop(nm, make, coll=None):
    if nm not in X: old = COLL[0]; COLL[0] = coll or ACTIVE.coll; X[nm] = make(); COLL[0] = old; sculpt.quiet()
    return X[nm]
def leafy(nm, V, F_, K, mt): return put(new(nm, mt), V, F_, np.asarray(K, "f4"))

def blow(o, amp, key):
    """wind through a field of instances: every blade keeps its place and only bends"""
    g = o.modifiers["scatter"].node_group; ip = next(n for n in g.nodes if n.bl_idname == "GeometryNodeInstanceOnPoints"); src = ip.inputs["Rotation"].links[0].from_socket; N_, L = g.nodes.new, g.links.new; P_ = N_("GeometryNodeInputPosition").outputs[0]
    def gust(k, i):
        d = N_("ShaderNodeVectorMath"); d.operation = "DOT_PRODUCT"; L(P_, d.inputs[0]); d.inputs[1].default_value = k; v = N_("ShaderNodeValue"); WIND.setdefault(key, []).append((v.outputs[0], i)); a = N_("ShaderNodeMath"); a.operation = "ADD"; L(d.outputs["Value"], a.inputs[0]); L(v.outputs[0], a.inputs[1]); s = N_("ShaderNodeMath"); s.operation = "SINE"; L(a.outputs[0], s.inputs[0]); return s.outputs[0]
    a, b = gust((.9, .5, .3), 0), gust((2.6, -1.7, 1.9), 1); m = N_("ShaderNodeMath"); m.operation = "MULTIPLY_ADD"; L(b, m.inputs[0]); m.inputs[1].default_value = .45; L(a, m.inputs[2]); q = N_("ShaderNodeMath"); q.operation = "MULTIPLY"; L(m.outputs[0], q.inputs[0]); q.inputs[1].default_value = amp; q2 = N_("ShaderNodeMath"); q2.operation = "MULTIPLY"; L(b, q2.inputs[0]); q2.inputs[1].default_value = amp * .5
    c = N_("ShaderNodeCombineXYZ"); L(q2.outputs[0], c.inputs[0]); L(q.outputs[0], c.inputs[1]); e = N_("FunctionNodeEulerToRotation"); L(c.outputs[0], e.inputs[0]); r = N_("FunctionNodeRotateRotation"); r.rotation_space = "GLOBAL"; L(src, r.inputs[0]); L(e.outputs[0], r.inputs[1]); L(r.outputs[0], ip.inputs["Rotation"])

BREEZE = dict(savanna=dict(grass_near=.10, grass_short=.09, acacia_crown=.05), seaside=dict(potbush=.05, potflowers=.08), classroom=dict(outtree=.07), garden=dict(lawn=.10, flowers=.12, crown=.05, lowbranch=.07, bushA=.04, bushC=.04), barbershop=dict(bplant=.02), meadow=dict(grass=.11, flowers=.12, bush=.05, mtree0=.05, mtree1=.05))
def critter(nm, body, wings, mt):
    """something small that flies: two flapping wings on an empty"""
    e = empty(nm); w = []
    for q in (1, -1): o = new(nm + "w", mt, e); o.data.from_pydata([(q * x, y, 0) for x, y in wings], [], [tuple(range(len(wings)))]); o.data.update(); w.append(o)
    if body: solid(nm + "b", [ell((0, 0, 0), body, col=hx("3A2A2A"))], sculpt.gloss("gloss"), e, min(body) * .5)
    return e, w
def fly(c, p, head, flap, s=1., bank=0.):
    c[0].matrix_basis = Matrix.Translation(p) @ Matrix.Rotation(math.radians(head), 4, "Z") @ Matrix.Rotation(math.radians(bank), 4, "Y") @ Matrix.Scale(s, 4)
    for o, q in zip(c[1], (1, -1)): o.rotation_euler = (0, -q * math.radians(flap), 0)
MOTH = [(0, .02), (.05, .055), (.085, .04), (.075, 0), (.05, -.015), (.055, -.05), (.03, -.06), (0, -.02)]; BIRD = [(0, .10), (.35, .16), (.95, -.05), (.45, .02), (0, -.14)]
def dress(nm, p):
    """what lives in the background, what can be moved, and the lights"""
    global ACTIVE
    ACTIVE = p; COLL[0] = p.coll
    for k, a in BREEZE.get(nm, {}).items():
        for o in [o for o in p.coll.objects if o.name.split(".")[0] == k and "scatter" in o.modifiers]: blow(o, a, nm)
    pt = places.paint
    if nm in ("savanna", "seaside"): p.birds = [critter("bird", None, BIRD, pt("4A2A3A" if nm == "savanna" else "FFFFFF", .9, .02, 1., 0., emit=.15)) for _ in range(5)]
    if nm in ("garden", "meadow"): p.moths = [critter("butterfly", (.006, .035, .006), MOTH, pt(c, .6, .1, 20., 0., emit=.15)) for c in ("FFD23C", "FFFFFF", "FF8FC0")]
    if nm == "bedroom": p.moths = [critter("moth", (.007, .030, .007), MOTH, pt("E8D8B0", .8, .1, 20., 0., emit=.1))]
    if nm == "classroom":
        o = new("plane", pt("FFFDF5", .7, .02, 4., 0., emit=.1)); o.data.from_pydata([(0, -.20, 0), (.11, .13, .015), (.012, .13, 0), (0, .13, -.05), (-.012, .13, 0), (-.11, .13, .015)], [], [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5)]); o.data.update(); p.plane = o
    if nm == "barbershop":     # the cape hangs in front of the chair's back, not through it
        me = p.o["cape"].data; V = np.empty(len(me.vertices) * 3, "f4"); me.vertices.foreach_get("co", V); V = V.reshape(-1, 3); lim = np.where(np.abs(V[:, 0]) < .27, .185, .185 + (np.abs(V[:, 0]) - .27) * .6); V[:, 1] = np.where(V[:, 1] > lim, lim + .02 * np.sin(V[:, 0] * 40) * 0, V[:, 1]); me.vertices.foreach_set("co", V.ravel()); me.update()
        p.car = solid("car", [box((0, 0, .45), (1.1, .45, .28), .16, col=hx("E2604C")), box((-.1, 0, .85), (.6, .40, .28), .18, col=hx("FFF3DC"), k=.04)] + [ell((x, .42, .2), (.22, .08, .22), col=hx("2A1A2A"), k=.01) for x in (-.65, .65)], sculpt.gloss("carm", .3, .4), None, .05)
    if nm == "savanna":     # two tall leaves behind the grass that grow into a pair of ears
        p.ears_ = [solid("aloe%d" % i, [tube(bez([(0, 0, 0), (q * .03, 0, .30), (q * .05, 0, .62), (q * .10, .02, .95)], 6), np.interp(np.linspace(0, 1, 19), [0, .3, .65, 1], [.035, .085, .095, .010]), col=hx("B98A3C")), tube(bez([(q * .025, -.09, .15), (q * .045, -.10, .5), (q * .08, -.04, .82)], 6), [.01, .02, .03, .036, .04, .042, .042, .04, .036, .03, .022, .014, .006], col=hx("F2B25A"), k=.02)], sculpt.hairmat("hair"), None, .014) for i, q in enumerate((1, -1))]
    if nm == "barbershop":     # wide: a board in the free part of the mirror; tall: high on the wall. In both the sign is whole or out of the picture
        s = next(o for o in p.coll.objects if o.type == "FONT" and "THERE" in o.data.body); x, z = F(1.04, -.63), F(2.46, 3.06); s.data.size = .19; s.location = (x, -4.24, z); p.sign = [s, places.bx("board", (x, -4.29, z), (1.42, .05, .30), pt("FFF3DC", .6, .04, 2., .05, emit=.12), .02), places.bx("boardr", (x, -4.31, z), (1.50, .04, .38), pt("E2A030", .4, .04, 5., 0.), .02)]
    if nm == "meadow":
        s = p.snake = empty("snakeE")
        for o in [p.o["snake"]] + [e.e for e in p.o["snake_eyes"]] + [o for o in p.coll.objects if o.name.startswith("tongue")]: o.parent = s
        p.tongue = next(o for o in p.coll.objects if o.name.startswith("tongue")); p.ear = [o for o in p.coll.objects if o.name.startswith("foxear")]
        h = p.o["hawk"]; h.visible_shadow = True
    LIGHT[nm] = [(o, o.data.energy, tuple(o.data.color)) for o in p.coll.objects if o.type == "LIGHT"]; p.rest = {o: o.location.copy() for o in p.coll.objects if re.match(r"cloud|hull|mast|sail|sheet|dust|pollen|curtain", o.name)}
    COLL[0] = None
def alive(nm, t):
    """the air of a place at second t"""
    p = P[nm]
    for v, i in WIND.get(nm, []): v.default_value = -2 * PI * (17, 41)[i] * t / LEN
    for i, (o, r) in enumerate(p.rest.items()):
        k = o.name.split(".")[0]
        if k.startswith("cloud"): o.location = r + Vector((.9 * r.y / 100 * wave(t, 1, r.x), 0, 0))
        elif k in ("hull", "mast", "sail"): o.location = r + Vector((0, 0, .10 * wave(t, 13, r.x * .1)))
        elif k == "sheet": a = .16 * wave(t, 12, i) + .10 * wave(t, 29) + .08; o.matrix_basis = Matrix.Translation((0, 3.55, 1.62)) @ Matrix.Rotation(-a, 4, "X") @ Matrix.Translation((0, -3.55, -1.62))
        elif k in ("dust", "pollen"): o.location = r + Vector((.25 * wave(t, 3), .1 * wave(t, 5), .08 * wave(t, 4)))
    if nm in ("savanna", "seaside"):
        for i, b in enumerate(p.birds): u = (t / LEN * (3 if nm == "savanna" else 5) + i * .021 + .10 + (i % 2) * .008) % 1; fly(b, (-30 + 60 * u + (i - 2) * .8, 45 + 2 * (i % 3), F(11.5, 17) + abs(i - 2) * .8 + 1.5 * math.sin(u * 9)), -90, 26 * wave(t, 73, i * 1.1) + 10, 1.35)
    if nm in ("garden", "meadow"):
        for i, b in enumerate(p.moths): a = 2 * PI * (t / LEN * (5 + i) + i * .37); fly(b, ((-1.2, 1.5, .5)[i] + .8 * math.sin(a), (1.6, .9, 2.4)[i] + .5 * math.cos(a * 2), 1.0 + .25 * i + .16 * math.sin(a * 3)), math.degrees(-a), 45 * wave(t, 260, i) + 20, 1.1)
    if nm == "seaside":
        m = bpy.data.materials["sea"].node_tree; mp = next(n for n in m.nodes if n.bl_idname == "ShaderNodeMapping"); mp.inputs["Location"].default_value = (.5 * wave(t, 2), t / LEN * 13, t / LEN * 9)
    if nm == "bedroom":
        a = 2 * PI * t / LEN * 31; fly(p.moths[0], (1.19 + .22 * math.sin(a), 1.60 + .20 * math.cos(a), 1.12 + .07 * math.sin(a * 2.3)), math.degrees(-a) - 90, 50 * wave(t, 420), .8)
    if nm == "barbershop":
        next(o for o in p.coll.objects if o.name.split(".")[0] == "pole").rotation_euler[2] = -2 * PI * 23 * t / LEN; u = (t / LEN * 9) % 1; p.car.location = (-7 + 14 * u, -8.2, -.2)
def light(nm, k=1., tint=None):
    for o, e, c in LIGHT[nm]: o.data.energy = e * k; o.data.color = tuple(lerp(a, b, tint[1]) for a, b in zip(c, tint[0])) if tint else c

# =============== what passes in front of the lens at a change ===============
def curtain(kind):
    n = 9; w = ASP * 1.35; r = np.random.default_rng(3); XS = np.linspace(-w, w, n); g = w * 2 / (n - 1)
    if kind in ("quilt", "cape", "paper", "sheet"):
        U, V = np.meshgrid(np.linspace(-1.5, 1.5, 120), np.linspace(-1.75, 1.75, 120)); edge = 1 + .05 * np.sin(U * 9) + .03 * np.sin(U * 21); m, q = kit.mat("curtain" + kind); s = q("SeparateXYZ", Vector=q("TexCoord").outputs["Object"]); M = q.math
        if kind == "quilt": sz = .62; w_ = q("TexWhiteNoise", noise_dimensions="2D", Vector=q("CombineXYZ", i0=M("FLOOR", M("DIVIDE", s.outputs[0], sz)), i1=M("FLOOR", M("DIVIDE", s.outputs[1], sz))).outputs[0]).outputs["Value"]; c = q.ramp(w_, [(0, hx("F2A03C")), (.2, hx("E2604C")), (.4, hx("F6D27A")), (.6, hx("3FA79B")), (.8, hx("F7EBD6"))]); next(x for x in m.node_tree.nodes if x.bl_idname == "ShaderNodeValToRGB").color_ramp.interpolation = "CONSTANT"
        elif kind == "cape": c = q.mix(q("MapRange", Value=M("PINGPONG", s.outputs[0], .20), From_Min=.095, From_Max=.105).outputs[0], hx("5FB8E0"), hx("FFFAF0"))
        elif kind == "paper": c = q.mix(q("MapRange", Value=M("PINGPONG", s.outputs[1], .16), From_Min=.008, From_Max=.014).outputs[0], hx("9FB8E0"), hx("FFFDF5"))
        else: c = q("RGB").outputs[0]; c.default_value = (*hx("FFF9F4"), 1)
        sh = kind == "sheet"; sculpt.out(q, q("BsdfPrincipled", Base_Color=(.12, .12, .13, 1) if sh else c, Roughness=.85, Sheen_Weight=0. if sh else .3, Emission_Color=c, Emission_Strength=.84 if sh else .38).outputs[0]); a =0. if kind == "paper" else 1.
        o = kit.mesh_grid("curtain" + kind, U * ASP, V * edge, a * (.05 * np.sin(U * 7 + V * 1.5) + .03 * np.sin(U * 15 - V * 3)), m); bpy.context.scene.collection.objects.unlink(o); bpy.context.scene.collection.objects.link(o)
    else:
        cols = dict(wing=("FFFDF8", "F1F3F6", "FFFDF8", "E4E9F0"), fox=("E8530E", "F0651C", "E8530E", "DC4A0A"), mane=("C94A1E", "E8702A", "D8581F", "E8702A"), plank=("9A6440", "8A5836", "A06A44", "8A5836"), bark=("9A6440", "84553A", "A87048", "7A4A30"))[kind]; tp = dict(wing="8FA3B8", fox="FFF3DF", mane="9C2F1D").get(kind); Q = []
        for i, x in enumerate(XS):
            b = r.uniform(-.10, .10); c = cols[i % 4] if not (tp and i in (0, n - 1)) else tp; Q.append(tube(bez([(x + b - .15, -1.75, 0), (x + b * .4, -.6, 0), (x, .6, 0), (x - b + .18, 1.75, 0)], 5), g * (.80 if kind != "plank" else .72) * np.array([.9] + [1] * 14 + [.9]), col=hx(c), k=.05))
        def timber():
            m, q = kit.mat("timber"); c = sculpt.attr(q, "col").outputs["Color"]; f = q("TexNoise", Vector=q("Mapping", Vector=q("TexCoord").outputs["Object"], Scale=(9, .8, 9)).outputs[0], Scale=1.6, Detail=5., Distortion=1.).outputs["Fac"]; c = q.mix(q.ramp(f, [(.35, .55), (.65, 0.)]), c, hx("4E2D1E")); sculpt.out(q, q("BsdfPrincipled", Base_Color=q.mix(1., c, .35, "MULTIPLY"), Roughness=.7, Emission_Color=c, Emission_Strength=.55).outputs[0]); return m     # mostly its own light: the same brown in both places
        if kind in ("plank", "bark"): o = solid("curtain" + kind, Q, timber(), None, .05)
        else: mt = dict(wing=lambda: sculpt.skin("feather", fur=.5), fox=lambda: sculpt.skin("foxfur", fur=1.2), mane=lambda: sculpt.hairmat("hair"))[kind](); o = solid("curtain" + kind, Q, mt, None, .05)
        o.scale = (1, 1, .4)
    o.visible_shadow = o.visible_diffuse = o.visible_glossy = False; e = empty("curtainE"); o.parent = e; lt = bpy.data.lights.new("curtainL", "POINT"); lt.energy = 0.; return o, e
def wipe(t, w, half, kinds, axis=(1, 0), depth=.32):
    """kinds[0] slides in and covers the lens at w, there it is kinds[1] and slides on. half = beats, or (beats in, beats out).
    Even speed and a cloth only a little bigger than the picture: full cover lasts 2 to 4 frames. at() has already hidden every curtain"""
    hi, ho = half if isinstance(half, tuple) else (half, half); u = (t - w) / ((hi if t < w else ho) * B)
    if abs(u) >= 1: return
    k = kinds[0 if u < 0 else 1]
    if k not in X: old = COLL[0]; COLL[0] = bpy.context.scene.collection; X[k] = curtain(k); COLL[0] = old; sculpt.quiet()
    o, e = X[k]; shown(o, True); hw, hh = halves(NOW["mm"]); s = u; L = (ASP * 3.0) if axis[0] else 3.2; fx, fy = (CROP[0], 1.) if axis[0] else (1., CROP[1])
    e.matrix_basis = Matrix.Translation(NOW["p"]) @ NOW["q"].to_matrix().to_4x4() @ Matrix.Translation((axis[0] * s * L * hh * depth, axis[1] * s * L * hh * depth, -depth)) @ Matrix.Scale(hh * depth, 4) @ Matrix.Rotation(.10 * s, 4, "Z") @ Matrix.Diagonal((fx, fy, 1, 1))
CROP = (.81, .74)

# =============== pressed against the glass ===============
def press_group():
    if "press" in bpy.data.node_groups: return bpy.data.node_groups["press"]
    g = bpy.data.node_groups.new("press", "GeometryNodeTree"); ns = g.interface.new_socket; ns("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"); [ns(n, in_out="INPUT", socket_type=k) for n, k in (("A", "NodeSocketVector"), ("c", "NodeSocketFloat"), ("D", "NodeSocketVector"), ("s", "NodeSocketFloat"))]; ns("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"); N_, L = g.nodes.new, g.links.new; i, o = N_("NodeGroupInput"), N_("NodeGroupOutput")
    def m(op, *a):
        n = N_("ShaderNodeMath"); n.operation = op
        for k, v in enumerate(a): L(v, n.inputs[k]) if hasattr(v, "is_output") else setattr(n.inputs[k], "default_value", v)
        return n.outputs[0]
    pos = N_("GeometryNodeInputPosition").outputs[0]; dt = N_("ShaderNodeVectorMath"); dt.operation = "DOT_PRODUCT"; L(pos, dt.inputs[0]); L(i.outputs["A"], dt.inputs[1]); d = m("ADD", dt.outputs["Value"], i.outputs["c"]); s = i.outputs["s"]; k = m("MAXIMUM", m("ADD", d, s), 0.); nd = m("MULTIPLY", m("MULTIPLY", s, -1.), m("EXPONENT", m("DIVIDE", m("MULTIPLY", k, -1.), s))); dl = m("MULTIPLY", m("GREATER_THAN", k, 0.), m("SUBTRACT", nd, d))
    v = N_("ShaderNodeVectorMath"); v.operation = "SCALE"; L(i.outputs["D"], v.inputs[0]); L(dl, v.inputs["Scale"]); sp = N_("GeometryNodeSetPosition"); L(i.outputs["Geometry"], sp.inputs["Geometry"]); L(v.outputs[0], sp.inputs["Offset"]); L(sp.outputs[0], o.inputs[0]); return g
def press(objs, n=None, h=0., s=.04):
    """everything beyond the pane (points with n.x > h) is squeezed flat against it, in the right order. n None = off"""
    if n is not None: bpy.context.view_layer.update()
    for o in objs:
        if o.type != "MESH": continue
        md = o.modifiers.get("press")
        if n is None:
            if md: md.show_render = md.show_viewport = False
            continue
        if not md: md = o.modifiers.new("press", "NODES"); md.node_group = press_group()
        md.show_render = md.show_viewport = True; M = o.matrix_world; n_ = Vector(n); I = {x.name: x.identifier for x in md.node_group.interface.items_tree if x.in_out == "INPUT"}
        md[I["A"]] = tuple(M.to_3x3().transposed() @ n_); md[I["c"]] = float(n_.dot(M.translation) - h); md[I["D"]] = tuple(M.to_3x3().inverted() @ n_); md[I["s"]] = float(s); o.update_tag()
def padlid(ob, edge, back, tint):
    """a thick soft lid for the pillow: a fat roll along the edge, a deep fold behind it, a second roll, small creases where the glass squeezes it"""
    u = np.linspace(0, PI, 73); sg = 1 if back > 0 else -1; E_ = edge(u)[:, None]; v = np.abs(back - E_) * (1 - np.linspace(0, 1, 40)[None]) ** 1.5; g = lambda m, w: np.exp(-((v - m) / w) ** 2); su = np.sin(u)[:, None]
    r = 1.10 + .13 * g(.20, .16) - .07 * g(.50, .055) + .08 * g(.74, .19) - .035 * g(1.02, .05) + .010 * np.sin(u * 23)[:, None] * g(.42, .20) * su; w = np.linspace(0, PI, 9)[None, 1:]; r0 = r[:, -1:]; ri = 1.0
    ph = np.hstack([E_ + sg * v, E_ - sg * np.sin(w) * .07]); rr = np.hstack([r, (r0 + ri) / 2 + (r0 - ri) / 2 * np.cos(w)]); tp = np.minimum(1, su * 1.7) ** .8; rr = .985 + (rr - .985) * tp; V = np.stack([rr * np.cos(u)[:, None], -rr * su * np.cos(ph), rr * su * np.sin(ph)], -1).reshape(-1, 3)
    vv = np.hstack([v, w * 0 * E_]); G = lambda m, w_: np.exp(-((vv - m) / w_) ** 2)[..., None]; warm = np.array([.55, 1, 1]); c = np.array(tint)[None, None] * np.ones((*vv.shape, 1))
    c = c * (1 - .42 * G(.50, .075) * warm) * (1 - .22 * G(1.02, .06) * warm); c = c + (np.array(hx("FFD0AC")) - c) * .45 * G(.22, .13) * tp[..., None]; c = c + (np.array(hx("D9705A")) - c) * .55 * G(0, .06)     # pale where the glass presses, red in the folds
    m = vv.shape[1]; i = np.arange(72)[:, None] * m; j = np.arange(m - 1)[None]; F_ = np.stack([i + j, i + j + 1, i + m + j + 1, i + m + j], -1).reshape(-1, 4); put(ob, V, F_ if sg > 0 else F_[:, ::-1], np.clip(c, 0, 1).reshape(-1, 3).astype("f4"))
def padmat():
    if "padlid" in bpy.data.materials: return bpy.data.materials["padlid"]
    m, n = kit.mat("padlid"); sculpt.out(n, n("BsdfPrincipled", Base_Color=sculpt.attr(n, "col").outputs["Color"], Roughness=.45, Coat_Weight=.15, Coat_Roughness=.3, Specular_IOR_Level=.35).outputs[0]); return m
def pads(c, on, back=True):
    """in the pillow the eyes wear thick padded lids instead of the thin ones -> the new parts"""
    out = []
    for e in c.eyes:
        E_ = e["eye"]; k = "pad" + e["n"]; mine = on and bool(e.get("back")) == back; [shown(o, not mine) for o in (E_.up, E_.lo, E_.la) if o]; e["brow"] and shown(e["brow"], True)
        if not mine: [shown(o, False) for o in X.get(k, ())]; continue
        up, lo, la = prop(k, lambda: tuple(new(k + q, padmat() if q != "la" else sculpt.kit_plain("2A1712"), E_.e) for q in ("up", "lo", "la")), c.coll); [shown(o, True) for o in (up, lo, la)]
        a, b, sl, ch = E_.last; mid = math.radians(-20); ue, le = mid + math.radians(72) * a, mid - math.radians(34) * b; tint = hx(c.sp["lid"])     # the same edges as sculpt.Eye.set
        U = lambda u: np.maximum(ue + math.radians(sl) * np.cos(u) * E_.side * (.35 + .65 * min(a, 1)), mid + .012); D = lambda u: np.minimum(le + math.radians(ch) * np.sin(u) ** 2, U(u) - .02); padlid(up, U, math.radians(150), tint); padlid(lo, D, math.radians(-150), tint)
        u = np.linspace(.58, PI - .58, 40); q = U(u) - .05; r = 1.10; put(la, *sculpt.sweep(np.stack([r * np.cos(u), -r * np.sin(u) * np.cos(q), r * np.sin(u) * np.sin(q)], 1), .034 * np.sin(np.linspace(.10, PI - .10, 40)) ** .6, 10)); out += [up, lo, la]
    return out
def headparts(c): return [o for o in c.headE.children_recursive if o.type == "MESH"]
def pillow_place():
    p = places.Place("pillow"); places.sky(p, hx("E8ECFF"), hx("F4F2FF"), hx("FFF6EE"), hx("F3E4E4"), .55); W, H = F((.52, .38), (.47, .43)); r = np.random.default_rng(2); L = []
    # three soft rolls of cloth, one round the other; only their crests touch the glass
    for j, (sc, rad, dy) in enumerate(((1.02, .150, .105), (1.62, .150, .085), (2.25, .160, .075), (2.9, .17, .07))):
        A_ = np.linspace(0, 2 * PI, 49); wob = 1 + (.05 if j else .015) * np.sin(A_ * 3 + j * 2) + (.03 if j else .01) * np.sin(A_ * 5 + j); L.append(tube(np.stack([(W * sc) * wob * np.cos(A_), dy + .018 * np.sin(A_ * 4 + j * 1.3), (H * sc + .03 * j) * wob * np.sin(A_)], 1), rad * (1 + .08 * np.sin(A_ * 6 + j)), col=hx("FFFAF6"), k=.05))
    m = places.paint("FFFAF6", .85, .015, 2.5, .06, sheen=.3, emit=.06); p.puffs = solid("puffs", L, m, None, .010); places.bx("backing", (0, .9, 0), (4, .1, 4), m, 0)
    places.area("soft", (-.7, -1.3, 1.0), (0, 0, 0), 16, 1.0, (1, .96, .90), gl=False); places.area("soft2", (.9, -1.1, -.5), (0, 0, 0), 6, 1.0, (.80, .86, 1), gl=False); return p.done()

# =============== 1 and 9: the savanna ===============
FLOWER = Vector((1.44, -.16, .30))
def hero_you(): return dict(root=(-.52, 0, 0), turn=172, head=(25, 2, 0), armL=ang(-8, 16, 30), armR=ang(4, 20, 40), handL="open", handR="open", mouth="closed", blids=(1.32, 1.28), bbrow=(1.0, -14, .7), bpupil=.30, bpop=1.05, blim=17)
def hero_lion(): return dict(root=F((.94, .22, .56), (.36, .50, 1.36)), turn=F(-52, -40), tilt=(30, 0), lean=(6, 0, 0), head=(F(38, 30), 26, 8), headoff=(0, -.02, .02), armL=ang(78, 54, 6), armR=ang(96, 34, 6), wristL=(45, 0, 0), wristR=(45, 0, 0), legL=ang(-30, 6, 40), legR=ang(62, 8, 92), tail=(80, 60, 10), mouth={"small": .55, "sad": .45}, brow=(1.4, -28, .3), lids=(1.35, 1.28), slant=-9, look=(-6, 4), pupil=.22, ears=(-14, 30), mane=.2)
def hero_cam(): return fit(F(2, 1), F(1, 2), F([(-.52, 0, 1.36, .39), (.96, .1, 1.10, .50), (.90, .0, 1.80, .10)], [(-.50, 0, 1.32, .35), (.32, .4, 1.92, .47), (.24, .3, 2.56, .10)]), F(36, 34), F((-.90, .90, -.60, .86), (-.98, .94, -.16, .84)), foc=(-.4, -.30, 1.3), f=F(4.5, 5.))
def napkin(c):
    def make():
        m, n = kit.mat("napkin"); ck = n("TexChecker", Vector=n("TexCoord").outputs["Object"], Scale=24., Color1=(*hx("FFFAF0"), 1), Color2=(*hx("E03A34"), 1)); sculpt.out(n, n("BsdfPrincipled", Base_Color=ck.outputs[0], Roughness=.85, Sheen_Weight=.4).outputs[0]); e = empty("napkin", c.chestE); U, V = np.meshgrid(np.linspace(-1, 1, 40), np.linspace(0, 1, 40)); w = .165 * (1 - V ** 1.25) + .004
        o = kit.mesh_grid("nap", U * w, -.115 - .055 * np.sin(np.clip(V * 1.5, 0, 1) * 1.57) + .10 * (U * w / .165) ** 2 - .006 * np.sin(U * 9) * V, .012 - V * .245, m); bpy.context.scene.collection.objects.unlink(o); c.coll.objects.link(o); o.parent = e; o.modifiers.new("t", "SOLIDIFY").thickness = .008; return e, o
    return prop("nap", make, c.coll)
def tufts(spec, up, *at):
    """blades right at the lens; up 0 = below the picture, 1 = in it"""
    gold = (hx("F7A968"), 14, 150, .82)
    for i, (x, y, d, s) in enumerate(at): near(spec, prop("tuft%d" % i, lambda i=i: leafy("tuft", *places.blades(30, .62, .0095, .10, .5, 40 + i, hx("8A4F16"), hx("F7BE4A")), places.leafmat("gold", gold, .5, .5))), x, y - 2.6 * (1 - up), d, s, (3 * NOWT[1], 5 * NOWT[0], 40 * i))
NOWT = [0, 0]
PROFILE = -75
def savanna_a(t):
    y, l = who("you"), who("lion"); H = hero_lion(); L0 = Vector((.98, .22, 0)); LV = Vector(F((.98, .22, 0), (.62, .22, 0))); drop, lionw, fur, trick, hide = E("your [head]", .6), S("this [lion]"), S("furious"), S("He [only]"), S("hides"); turn, leap, no = S("turn"), S("then [he]", -.6), S("no you're"); T1 = E("at [him]", 1.2)
    # ---- the lion
    stand = dict(tilt=(0, 0), lean=(0, 0, 0), headoff=(0, 0, 0), wristL=(0, 0, 0), wristR=(0, 0, 0), legL=to((.087, 0, .042)), legR=to((-.087, 0, .042)))
    HID = Vector(F((1.72, 1.28, -.30), (.80, 1.30, -.30)))
    if t < drop + 1.2 * B:     # hangs in the air, notices it, pedals, falls
        pd = seg(t, S("[back] of"), drop, "io"); k = math.sin((t - S("[back] of")) / B * 5.5) * pd; u = seg(t, drop, drop + 1.2 * B, "inn")
        pose(l, t, H, (S("[on] the"), 2, dict(look=(-26, 2)), "out"), (S("the [back]"), 2, dict(look=(10, -30), head=(F(28, 20), 4, 0)), "out"), (S("your [head]"), 1.6, dict(look=(6, 0), brow=(1.5, -30, .2), mouth="flat", head=(F(38, 30), 22, 0))), root=(H["root"][0], H["root"][1], H["root"][2] - (H["root"][2] + 1.3) * u), legL=ang(-30 + 46 * k, 6, 40 + 20 * k), legR=ang(62 * (1 - pd) - 46 * k, 8, 92 - 40 * pd), armL=ang(78 + 30 * k, 54, 6), armR=ang(96 - 30 * k, 34, 6), tail=(80, 60, 10 + 14 * wave(t, 40)), shut=blinks(t, [S("your [head]", .3)]))
    elif t < hide:
        sh = math.sin(t / B * 26) * bump(t, fur - .3 * B, E("furious", 1.4)); st = bump(t, fur, fur + 1.3 * B); tap = max(0, math.sin((t - trick) / B * 3.2)) * seg(t, trick, trick + B)
        up = -1.05 * (1 - seg(t, lionw - .8 * B, lionw + 1.0 * B, "snap"))
        pose(l, t, {**stand, **cast.FACES["angry"], "root": tuple(LV), "turn": -14, "head": (0, 2, 0), "mouth": "flat", "brow": (.1, 14, .2), "lids": (.62, .8), "look": (0, 0), "armL": to((.20, -.10, .34)), "armR": to((-.20, -.10, .34)), "handL": "fist", "handR": "fist", "ears": (0, 10), "tail": (40, 60, 0)},
            (lionw + 1.2 * B, 1.6, dict(head=(-24, 4, -4), look=(-26, 6), brow=(-.3, 20, .1))), (S("would"), 2, dict(hip=(0, 0, -.045), mane=-.7, head=(-4, -8, 0), look=(0, 2), lids=(.4, .7), mouth="flat", armL=to((.17, -.06, .30)), armR=to((-.17, -.06, .30))), "io"),
            (fur - .5 * B, 1.5, dict(hip=(0, 0, .02), mane=1., head=(0, 10, 0), mouth={"wide": .55, "grimace": .75}, brow=(-.8, 30, -.1), lids=(1.05, .8), slant=24, pupil=.24, armL=to((.27, -.16, .52)), armR=to((-.27, -.16, .52)), ears=(-26, 20), tail=(95, 20, 0)), "snap"),
            (trick - .8 * B, 2.6, dict(hip=(.03, 0, 0), mane=.1, head=(10, 6, -9), mouth="smile", brow=(.2, 10, .6), lids=(.60, .74), slant=6, cheek=8, pupil=.42, look=(-4, 0), ears=(0, 8), armL=to((.27, -.16, .56), (.9, .2, -.4)), armR=to((-.13, -.24, .44)), tail=(30, 80, 0))),
            (S("one trick", -1.6), 2.0, dict(armL=to((.29, -.22, .76), (.9, .2, -.6)), head=(-4, 8, 8), brow=(.8, 6, .8), lids=(.8, .8), mouth="grin")), (E("trick", -.2), 1.4, dict(turn=40, hip=(0, 0, -.09), lean=(14, 0, 0), armL=to((.22, -.14, .30)), armR=to((-.22, -.14, .30)), head=(0, 4, 0), look=(10, 0), mouth="smile"), "io"),
            root=(LV.x + .006 * sh, LV.y, LV.z + up + .05 * st), sway=6 * sh + 2 * wave(t, 40), legR=to((-.087, -.02 * st, .042 + .10 * bump(t, fur - .2 * B, fur + .6 * B))), shut=blinks(t, [trick + 1.2 * B, S("one trick", .8)]))
    elif t < leap:
        u = seg(t, hide, hide + 1.9 * B, "io"); p = LV.lerp(HID, u); p.z += .42 * math.sin(PI * u); pk = .12 * bump(t, S("waits", -.5), E("waits", 2.)) + .10 * seg(t, S("turn", -1), S("turn", 1)); rus = math.sin(t / B * 9) * seg(t, S("and [then]", -1), S("and [then]")); f = math.sin(PI * u)
        pose(l, t, {**stand, **cast.FACES["sly"], "turn": 40, "lean": (14, 0, 0), "hip": (0, 0, -.09), "head": (0, 4, 0), "look": (10, 0), "brow": (.8, 6, .8), "lids": (.8, .8), "cheek": 8, "armL": to((.22, -.14, .30)), "armR": to((-.22, -.14, .30))}, (hide + .1 * B, 1.0, dict(hip=(0, 0, 0), armL=to((.24, -.22, .52)), armR=to((-.24, -.22, .52)))), (hide + .7 * B, 1.8, dict(turn=F(-52, -30), brow=(-.1, 10, .5), head=(F(-4, -8), 6, 0), look=(-14, 0), lids=(.9, .8), pupil=.5)), (S("waits"), 1.4, dict(head=(F(40, 26), 6, 6), look=(16, -2), brow=(.6, 4, .7), lids=(.7, .8))), (S("until"), 1.6, dict(head=(F(-6, -12), 6, 0), look=(-18, 0), brow=(-.1, 12, .4), lids=(.66, .7))), (E("around", .2), 1.4, dict(mouth="grin", brow=(.5, 14, .7), lids=(1., .8), pupil=.56)),
            root=tuple(p + Vector((.012 * rus, 0, pk))), sway=5 * rus + 2.5 * wave(t, 40), legL=to((.087, -.12 * f, .042 + .09 * f)), legR=to((-.087, .10 * f, .042 + .05 * f)), tail=(70, 40, 30 * wave(t, 60)), ears=(6 * wave(t, 50), 8), shut=blinks(t, [S("until", .4)]))
    elif t < no + 1.7 * B:     # the jump, and it stops in the air
        u = seg(t, leap, no - .1 * B, "out"); p = (HID + Vector((0, 0, .10))).lerp(Vector(H["root"]), u); g = seg(t, leap, leap + 1.1 * B); crouch = {**stand, **cast.FACES["sly"], "turn": F(-52, -30), "head": (F(-6, -12), 6, 0), "lean": (14, 0, 0), "mouth": "grin", "brow": (.5, 14, .7), "lids": (1., .8), "look": (-18, 0), "pupil": .56, "armL": ang(60, 30, 30), "armR": ang(60, 30, 30)}; crouch["tail"] = (70, 40, 0); p.z += .25 * math.sin(PI * u); fz = seg(t, no - .5 * B, no + .5 * B, "out"); u2 = seg(t, no + 1.0 * B, no + 1.7 * B, "inn"); p.z = lerp(p.z, 0, u2); p.x, p.y = lerp(p.x, LV.x, u2), lerp(p.y, LV.y, u2)
        glad = dict(mouth="wide", brow=(.2, 18, .6), lids=(1.1, .9), slant=8, look=(-12, 0), pupil=.46, ears=(10, 0), mane=0.); pose(l, t, crouch, (leap, 1.1, {**H, **glad}, "io"), (no - .5 * B, 1.1, {k: H[k] for k in glad}, "snap"), root=tuple(p), tilt=(lerp(52, 30, u) * (1 - u2) * g, 0), tail=(80, 60, 10 + 20 * bump(t, no, no + 1.2 * B)))
    else:     # lands like a cat that has been caught, finds a flower very interesting
        a = no + 1.7 * B; flw = FLOWER - Vector(F((0, 0, 0), (.40, 0, 0))); st = S("still"); lk = S("looking at him"); sq = 1 - seg(t, a, a + 1.6 * B, "snap")
        pose(l, t, {**H, "root": tuple(LV), "tilt": (0, 0)}, (a, .7, {**stand, **cast.FACES["scared"], "turn": -36, "lean": (30, 0, 0), "head": (6, 8, 0), "mouth": "flat", "look": (-24, 6), "armL": to((.17, -.26, .16)), "armR": to((-.17, -.26, .16)), "legL": to((.15, -.02, .042)), "legR": to((-.15, .04, .042)), "mane": .9, "ears": (-20, 34), "tail": (100, 10, 0)}, "out"),
            (S("you're still", .3), 2.4, dict(turn=30, head=(20, -12, -6), mane=.1, look=(18, -12), brow=(.9, -10, .8), lids=(1., .9), mouth="closed", hip=(0, 0, -.07), lean=(22, 0, 0), armL=to((.20, -.20, .30)), armR=to((-.13, -.12, .30)), tail=(30, 70, 0), ears=(0, 14))), (st + .6 * B, 2, dict(mouth="ooh", head=(24, -16, 10), brow=(1.2, -4, .9), armL=to((.24, -.32, .36)))), (lk + .6 * B, 1.1, dict(look=(-34, 8), brow=(1.0, -22, .4), mouth={"flat": .6, "sad": .4}), "out"), (lk + 2.2 * B, 1., dict(look=(16, -14), mouth="ooh", brow=(1.2, -4, .9)), "out"),
            hip=(0, .02, (-.07 - .10 * sq) * seg(t, a - .01 * B, a + .5 * B, "out") - .02 * bump(t, st, st + 3 * B)), sway=9 * math.sin((t - a) / B * 7) * math.exp(-(t - a) / B * .9), shut=blinks(t, [st + .8 * B]))
    nap = napkin(l); shown(nap[1], t < drop + 1.2 * B); nap[0].matrix_basis = Matrix.Identity(4)
    # ---- YOU
    lh = l.head_world(); lh = Vector((lh.x + .5, min(lh.y, -.9), lh.z)); spin = seg(t, turn - .3 * B, E("around", .3), "back"); A = E("furious", 1.0); hd = lambda *k, **q: blinks(t, *k, **q)
    if t < A:
        pose(y, t, hero_you(), (drop + .4 * B, 2, dict(blids=(1.1, 1.1), bbrow=(.5, 0, .7), bpupil=.42)), blook_at=tuple(lh), armL=ang(-8 + 3 * pdl(t, S("[eyes] on")), 16, 30), hip=(0, 0, .004 * pdl(t, S("[eyes] on")) * math.sin(t / B * 1.6)), shut=hd(backL=[S("[eyes] on", .2)], backR=[S("[eyes] on", 2.0)]))
    else:
        # he searches on the wrong side: a clean profile, the small eyes look left, the giant ones have the lion already
        away = seg(t, hide - 2.0 * B, hide - .3 * B, "back"); steps = max(abs(math.sin(spin * PI * 2)), abs(math.sin(away * PI * 2))); tn = lerp(lerp(58, PROFILE, away), 172 - 360, spin)
        pose(y, t, dict(root=(-.52, 0, 0), turn=58, armL=ang(10, 12, 25), armR=ang(6, 14, 30), head=(-16, 4, 5), mouth="ooh", brow=(.6, -4, .6), look=(6, 0), blids=(.62, .8), bpupil=.42, blim=17, bbrow=(0, 0, .5)), (hide - 1.8 * B, 1.8, dict(lean=(9, 0, 0), armL=ang(-14, 16, 34), armR=F(ang(34, 26, 60), ang(2, 16, 50)), handL="open", handR="open", head=(0, -6, 0), look=(12, -10), lids=(1.2, 1.05), brow=(1.0, -10, .8), mouth="small")), (hide - .6 * B, 1.3, dict(blids=(1.35, 1.3), bpop=1.17, bpupil=.34, blim=24, bbrow=(1., -14, .7)), "snap"), (hide + 2.4 * B, 1.5, dict(head=(0, 9, 0), look=(14, 10))), (S("waits"), 1.6, dict(head=(0, -5, 3), look=(10, -12), mouth="ooh")), (S("until", -.2), 1.4, dict(head=(0, 5, 0), look=(14, 4), mouth="small")), (turn - .2 * B, 1.8, dict(lean=(0, 0, 0), armL=ang(10, 12, 25), armR=ang(6, 14, 30), head=(0, 2, 0), mouth="smile", look=(0, 0), lids=(1, 1), blids=(.62, .8), bpop=1., bpupil=.42, blim=17, bbrow=(0, 0, .5))), (S("and [then]", -.4), 1.6, dict(head=(25, 2, 0), armL=ang(-8, 16, 30), armR=ang(4, 20, 40), handL="open")), (leap - .1 * B, 1.2, dict(blids=(1.32, 1.28), bbrow=(1.0, -14, .7), bpupil=.30, bpop=1.05), "snap"), (S("you're still"), 3, dict(blids=(.80, .92), bbrow=(-.2, 14, .4), bslant=8, bpupil=.40, bpop=1.)), (S("looking at him"), 2, dict(bbrowL=None, blids=(.66, .86), bslant=10, bbrow=(-.3, 16, .5))),
            turn=tn, blook_at=tuple(lh), hip=(0, 0, -.02 * steps + .003 * wave(t, 45)), legL=to((.074, 0, .054 + .05 * max(0, math.sin(spin * PI * 5)))), legR=to((-.074, 0, .054 + .05 * max(0, -math.sin(spin * PI * 5)))), shut=hd([hide + 1.9 * B, E("around", -2)], [no + 2.4 * B], [no + 3.9 * B]))
        if t > T1 - 3 * B: y.set(bpupil=lerp(y.p["bpupil"], .93, seg(t, T1 - 2.4 * B, T1 - .4 * B)), blids=mixv("", y.p["blids"], (1.15, 1.1), seg(t, T1 - 3 * B, T1 - 1.2 * B)), blidL=None, blidR=None)
    # ---- the camera
    h = hero_cam(); lc = fit(F(-4, -4), 2, [(LV.x, LV.y - .05, F(.92, .92), .50)], 44, F((-.8, .62, -.92, .80), (-.96, .96, -.05, .80)), foc=(LV.x, LV.y - .2, .85), f=3.6)
    lm = fit(F(-10, -6), 4, [(LV.x, LV.y, .95, .50), (LV.x, LV.y, .40, .24)], 40, F((-.35, .88, -.92, .86), (-.96, .96, -.30, .80)), foc=(LV.x, LV.y - .2, .85), f=3.6)
    wd = fit(F(-2, -2), F(5, 5), F([(-.52, 0, 1.33, .42), (HID.x, HID.y, .72, .50)], [(-.52, 0, 1.33, .42), (HID.x, HID.y, .75, .46)]), 36, F((-.86, .86, -.55, .84), (-.92, .92, -.20, .72)), foc=(.4, .6, 1.), f=6.)
    ca = fit(F(8, 4), F(4, 4), F([(LV.x + .06, LV.y - .1, .78, .50), (-.30, 0, 1.33, .34)], [(LV.x, LV.y - .1, .72, .46), (-.42, 0, 1.33, .36)]), 38, F((-.90, .84, -.86, .86), (-.96, .94, -.14, .84)), foc=(LV.x, LV.y - .2, .8), f=4.5)
    camera(t, h, (drop - .2 * B, 3.0, lc), (E("furious", .4), 2.6, lm), (hide - 1.3 * B, 3.0, wd), (leap - 1.2 * B, 2.2, h), (no + 1.6 * B, 2.6, ca), (T1 - 3.8 * B, 3.8, lambda: eyecam(y, "_beyeR", .06), "inn"))
    tufts(h, 1 - seg(t, drop - .4 * B, drop + 1.0 * B) + seg(t, leap, no, "out") - seg(t, no + 1.4 * B, no + 2.6 * B), (-.95, -1.05, .50, .27), (1.0, -1.10, .46, .27), F((.72, -1.25, .5, .24), (.1, -1.2, .6, .3)))
    p = P["savanna"]; [shown(o, False) for o in p.ears_]; poppy(t)
def poppy(t):
    """the flower that the lion has always been interested in"""
    def mk(): V, Fc, K = places.flower("F0503C", "FFD24A", 8, .075, .46, "7E8A2C"); return put(new("poppy", places.leafmat("flower", None, .3, .4, .1)), V, Fc, np.asarray(K, "f4"))
    o = prop("poppy", mk); o.matrix_basis = Matrix.Translation((FLOWER.x - F(.02, .34), FLOWER.y, -.03)) @ Matrix.Rotation(math.radians(-14 + 5 * wave(t, 17)), 4, "Y") @ Matrix.Rotation(math.radians(24 + 3 * wave(t, 41)), 4, "X"); shown(o, True)
def pdl(t, w): return seg(t, w, w + 4 * B)
def savanna_b(t):
    y, l = who("you"), who("lion"); p = P["savanna"]; H, Y = hero_lion(), hero_you(); so, big, but, see, com = S("So the"), S("[very] big"), S("But"), S("[see] him"), S("coming"); LB = Vector(F((.34, -.35, 0), (.24, -.35, 0))); YB = Vector(F((-1.02, 1.55, 0), (-.62, 1.75, 0)))
    land = LEN - .35 * B; go = com - 1.1 * B; out = but - .8 * B; sneak = Vector(F((2.6, -.1, 0), (1.9, .1, 0)))
    if t < go:
        ho = seg(t, S("at [a] very", -1), S("at [a] very", 1.2)); rise = seg(t, big + .6 * B, E("big", -.2), "io"); tie = seg(t, E("big", -.2), S("big [rabbit]", .8), "io"); knot = math.sin(t / B * 9) * bump(t, S("big [rabbit]", .2), but - .3 * B); done = seg(t, but - 1.6 * B, but - .4 * B, "back")
        hz, hy = lerp(.34, .60, rise), lerp(-.32, -.20, rise); hx_ = lerp(.165, .10, tie); hy2, hz2 = lerp(hy, .02, tie), lerp(hz, .64, tie); armL, armR = (to((q * lerp(lerp(.20, hx_ + .012 * knot, ho), .16, done), lerp(lerp(-.10, hy2, ho), -.20, done), lerp(lerp(.34, hz2, ho), .50, done)), (q * .9, .3, -.3)) for q in (1, -1))
        u = seg(t, out, out + 3.2 * B, "io"); d = (sneak - LB).length * u; w = gait(u, d, .16, .087, .042, .06)
        pose(l, t, {**cast.FACES["angry"], "root": tuple(LB), "turn": 150, "legL": to((.087, 0, .042)), "legR": to((-.087, 0, .042)), "head": (0, 0, 0), "mouth": "flat", "mane": .5, "tail": (60, 60, 0), "ears": (0, 8)},
            (so + .7 * B, 2.8, dict(turn=-8, head=(4, 4, 0)), "io"), (S("isn't furious"), 2.4, dict(mouth={"smile": .4, "grin": .6}, brow=(.5, 0, .8), lids=(.95, .85), slant=0, cheek=8, pupil=.50, mane=.1, head=(0, 6, -7))), (S("anymore"), 1.6, dict(head=(4, -4, 5), lids=(.7, .8)), "io"), (S("He's [looking]", -.6), 2, dict(turn=F(-22, -20), head=(F(-22, -24), 8, 4), look=(-30, 6), lids=(1.15, .95), pupil=.56, brow=(.9, -4, .7), mouth={"small": .6, "smile": .5})), (big, 2.2, dict(turn=-10, head=(-6, 2, 5), look=(-20, 4), lids=(.62, .74), brow=(.1, 10, .6), slant=7, cheek=6, mouth={"smile": .4, "grin": .6})), (S("big [rabbit]"), 2, dict(head=(-14, 6, -4), look=(-26, 4))), (out - .3 * B, 1.5, dict(turn=84, head=(-30, 0, 0), look=(-20, 0), hip=(0, 0, -.05), lean=(12, 0, 0)), "io"),
            armL=armL, armR=armR, sway=3 * wave(t, 40), root=tuple(LB.lerp(sneak, u)), shut=blinks(t, [S("lion isn't"), S("at [a] very"), S("big [rabbit]", 1.4)]), **({k: v for k, v in w.items() if k != "hip"}))
        nap = napkin(l); shown(nap[1], ho > .02); fin = (0, -.20 + .02, .60 - .58); off = Vector((0, lerp(hy, -.20, tie) + .185, lerp(hz, .60, rise) - .60)) if ho < 1 or tie < 1 else Vector((0, 0, 0)); k = seg(t, S("at [a] very"), S("at [a] very", 2.2), "back"); off = off.lerp(Vector((0, 0, 0)), tie); fl = .10 * math.sin(t / B * 6) * (1 - rise) * k; nap[0].matrix_basis = Matrix.Translation(off) @ Matrix.Rotation(fl, 4, "X") @ Matrix.Diagonal((lerp(.3, 1, k), 1, lerp(.12, 1, k), 1))
    else:
        u = seg(t, go, land, "out"); p0 = sneak; p1 = Vector(H["root"]); q = p0.lerp(p1, u); q.z += .35 * math.sin(PI * u); glad = dict(mouth="wide", brow=(.2, 18, .6), lids=(1.1, .9), slant=8, look=(-12, 0), pupil=.46, ears=(10, 0), mane=0.); pose(l, t, {**H, **glad}, (land - 1.3 * B, 1.3, {k: H[k] for k in glad}, "out"), root=tuple(q), tilt=(lerp(52, 30, u), 0)); nap = napkin(l); shown(nap[1], True); nap[0].matrix_basis = Matrix.Identity(4)
    # YOU: a very big rabbit, then a whistling one
    st = but - 1.4 * B; a, b = st, see + .1 * B; u = seg(t, a, b, "io"); P0, P1 = YB, Vector((-.52, 0, 0)); d = (P1 - P0).length * u; rt = P0.lerp(P1, u); w = gait(u, d, .30, .074, .054); ev = env(u); hd = math.degrees(math.atan2(P1.x - P0.x, -(P1.y - P0.y))); t1 = seg(t, a - 1.6 * B, a + .8 * B, "io"); t2 = seg(t, see - .9 * B, com - .4 * B, "back"); tn = lerp(lerp(176, 360 + hd, t1), 360 + 172, t2)
    lh = l.head_world(); lh = Vector((lh.x + .5, min(lh.y, -.9), lh.z)) if t > but else lh; pose(y, t, dict(root=tuple(YB), turn=176, blids=(.95, .95), bbrow=(.1, 4, .5), blim=17, bpupil=.42, mouth="ooh", brow=(.8, -4, .8), lids=(.8, .7), cheek=8, head=(0, 0, 0), armL=ang(6, 10, 20), armR=ang(6, 10, 20)), (S("very big"), 1.4, dict(blids=(1.3, 1.25), bbrow=(1., -14, .7), bpupil=.30), "snap"), (st, 1.6, dict(mouth="ooh")), (see - .4 * B, 1.6, dict(blids=(1.32, 1.28), bbrow=(1., -14, .7), bpupil=.30, bpop=1.05)), (com - 1. * B, 2.0, {k: Y[k] for k in ("armL", "armR", "handL", "handR", "head", "mouth", "bbrow", "blids", "bpupil", "bpop")}, "io"),
        turn=tn, blook_at=tuple(lh), **{**w, "root": tuple(rt), **(dict(armL=ang(lerp(6, 26 * math.sin(d / .30 * PI), ev), 10, 20), armR=ang(lerp(6, -26 * math.sin(d / .30 * PI), ev), 10, 20), head=(0, ev * (6 + 3 * math.sin(d / .3 * PI)), ev * 9 * math.sin(d / .30 * PI))) if 0 < u < 1 and t < com - 1. * B else {})}, shut=blinks(t, [], [S("He's [looking]", .3)], [S("He's [looking]", 1.8)]))
    poppy(t); er = 1 - seg(t, st - 1.0 * B, st + 1.2 * B)
    for o, q in zip(p.ears_, (1, -1)): shown(o, er > .02); o.matrix_basis = Matrix.Translation((YB.x + q * .14, YB.y + .42, 1.28)) @ Matrix.Rotation(math.radians(q * (7 + 70 * (1 - er)) + 2.5 * wave(t, 40, q)), 4, "Y") @ Matrix.Scale(.98 * max(er, .02), 4)
    h = hero_cam(); c1 = fit(F(-6, -4), 3, [(LB.x, LB.y, .95, .54)], 44, F((-.72, .80, -.90, .84), (-.96, .96, -.08, .82)), foc=(LB.x, LB.y - .25, .85), f=3.6)
    c2 = fit(F(2, 0), F(5, 6), F([(LB.x, LB.y, .92, .56), (YB.x, YB.y, 1.42, .44), (YB.x, YB.y, 2.05, .22)], [(LB.x, LB.y, .82, .47), (YB.x, YB.y, 1.42, .40), (YB.x, YB.y, 2.12, .20)]), 38, F((-.90, .94, -.92, .90), (-.92, .96, -.14, .90)), foc=(LB.x - .1, LB.y + .1, .9), f=7.)
    camera(t, c1, (S("He's [looking]", -1.8), 3.4, c2), (but - 1.6 * B, 4.6, h)); wipe(t, S("So the", .2), 1.8, ("fox", "mane"), (-1, 0)); tufts(h, seg(t, see - 1.5 * B, com, "out"), (-.95, -1.05, .50, .27), (1.0, -1.10, .46, .27), F((.72, -1.25, .5, .24), (.1, -1.2, .6, .3)))

# =============== 2: the bench ===============
def seaside(t):
    p = P["seaside"]; y, g = who("you"), who("gull"); T1 = E("at [him]", 1.2); T2 = E("fries", 1.4); great, st, fr = S("great"), S("steal"), S("fries"); lnd = S("life"); fx = F(.50, .36); safe = seg(t, st + .1 * B, st + 1.7 * B, "back")
    bag = Vector((lerp(fx, F(-.36, -.30), safe), lerp(.36, .30, safe) - .24 * math.sin(PI * cl(safe)), lerp(.625, .66, safe) + .17 * math.sin(PI * cl(safe)))); e = p.o["fries"]; e.location = bag; e.rotation_euler = (0, math.radians(-10 * bump(t, st, fr)), math.radians(12))
    # the gull: lands, looks innocent, strikes on "steal", bites the air, leaves past the lens
    G0 = Vector((fx + F(.52, .42), .13, .755)); la = seg(t, lnd - 2.6 * B, lnd, "out"); go = seg(t, T2 - 2.2 * B, T2 + .4 * B, "inn"); gp = G0 + Vector((1.5, 1.2, .9)) * (1 - la) + Vector((-.55, -1.1, .55)) * go; fl = (1 - seg(t, lnd - .2 * B, lnd + .5 * B)) + seg(t, T2 - 2.6 * B, T2 - 2 * B); flap = 60 + 45 * math.sin(t / B * 9)
    hit = seg(t, st - .3 * B, st + .6 * B, "out") * (1 - seg(t, fr + .1 * B, fr + 1.3 * B)); inch = .14 * hit + .08 * seg(t, great - B, great + B, "back") * (1 - go)
    pose(g, t, dict(turn=-84, scale=1., head=(26, 0, -4), lids=(.8, .8), pupil=.4, look=(8, 0), legL=to((.045, 0, .014)), legR=to((-.045, 0, .014)), brow=(.4, 0, .5)), (lnd + .5 * B, 1.6, dict(head=(66, 14, 6), look=(20, 10), lids=(.7, .7), brow=(1., -6, .8))), (S("Nobody"), 1.6, dict(head=(14, -10, -8), look=(-4, -10), lids=(1.2, 1.1), brow=(0, 14, .3), pupil=.5, lean=(-10, 0, 0))), (fr, 1.2, dict(lids=(1.35, 1.25), brow=(1.2, -22, .3), pupil=.24, head=(40, 6, 0), look=(10, 0)), "snap"),
        root=tuple(gp - Vector((inch, 0, 0))), lean=(24 * (1 - la) - 10 * seg(t, S("Nobody"), st) + 58 * hit, 0, 0), beak=.95 * bump(t, st - .5 * B, st + .8 * B) + .8 * seg(t, fr + .6 * B, fr + 1.4 * B) + .12 * max(0, math.sin(t / B * 2)), armL=ang(0, 4 + flap * min(1, fl), 0), armR=ang(0, 4 + flap * min(1, fl), 0), shut=blinks(t, [lnd + 2.2 * B])); hd = g.p["head"]; g.set(head=(hd[0] - 6 * hit, hd[1] - 34 * hit, hd[2]))
    gh = g.head_world(); eat = bump(t, S("life"), great + .4 * B); rx = lerp(-.50, -.36, safe)
    look = track(t, (.35, -2.6, 1.35), (S("honestly", .2), 1.4, (-1.6, -2.4, 1.9)), (S("life"), 1.6, tuple(bag)), (great, 1.4, (-1.2, -2.6, 1.0)), (S("Nobody", .4), .9, tuple(gh)))
    reach = Vector((fx - .06, .36, .82)).lerp(Vector((bag.x + .09, bag.y + .02, bag.z + .13)), seg(t, S("Nobody"), S("Nobody", 1)))
    base = dict(root=(-.10, .42, 0), turn=180, hip=(0, -.02, -.055), legL=to((.10, -.42, .054)), legR=to((-.10, -.38, .054)), lean=(4, 0, 0), armL=to((.36, .16, .78), (.7, .2, -.6)), handR="open", handL="relax", head=(-6, 0, 0), mouth="smile", blids=(1.15, 1.1), bbrow=(.5, -2, .8), bpupil=.40, blim=19, bpop=1.)
    M = Matrix.Translation(base["root"]) @ Matrix.Rotation(PI, 4, "Z"); loc = lambda v: tuple(M.inverted() @ Vector(v)); grip = lambda b: (b.x + .115, b.y - .02, b.z + .10); restR = Vector((.36, .13, .79)); fry = Vector((fx, .36, .86)); hR = Vector(restR).lerp(Vector(grip(bag)), seg(t, st - .4 * B, st + .4 * B, "out"))
    pose(y, t, base, (S("life"), 2.4, dict(blids=(.62, .92), bcheek=14, bbrow=(.8, -4, .9), head=(-2, 4, 6)), "io"), (great, 2, dict(blids=(.42, .84), bcheek=18, head=(-10, 5, -7))), (S("Nobody", .3), 1.2, dict(blids=(.95, .95), bcheek=0, bbrow=(-.1, 12, .4), bslant=6, head=(-6, 0, 0))), (st - .2 * B, 1.1, dict(blids=(1.02, .9), bslant=20, bbrow=(-.6, 26, .1), bpupil=.28, bpop=1.05, lean=(4, -7, 0), head=(-4, 0, -4)), "snap"), (fr + .4 * B, 2, dict(blids=(.70, .80), bslant=12, bbrow=(-.3, 20, .5), bpupil=.36, bpop=1., head=(-10, 3, 5))),
        blook_at=look, armR=to(loc(hR), (-.6, .1, -.8)), hip=(0, -.02, -.055 + .003 * wave(t, 45)), shut=blinks(t, [], [great + .8 * B], [great + 1.9 * B]))
    if t < T1 + 3 * B: y.set(bpupil=lerp(.93, y.p["bpupil"], seg(t, T1 + .3 * B, T1 + 2.4 * B)))
    c = fit(F(12, 5), F(9, 8), F([(-.10, .42, 1.30, .43), (G0.x - .02, .13, 1.12, .32), (fx, .3, .68, .12)], [(-.10, .42, 1.30, .43), (G0.x - .08, .13, 1.16, .20), (fx, .36, .80, .10)]), F(38, 34), foc=(0, .15, 1.25), f=5.)
    c2 = fit(F(9, 5), F(8, 8), F([(-.12, .42, 1.30, .40), (G0.x - .16, .13, 1.12, .28), (-.2, .3, .72, .12)], [(-.12, .42, 1.28, .42), (G0.x - .14, .13, 1.14, .20)]), F(42, 36), foc=(0, .15, 1.25), f=5.)
    if t < T1 + 6 * B: y.coll.objects[0].update_tag()
    camera(t, eyecam(y, "_beyeR", .06), (T1, 4.6, c, "out"), (S("Nobody"), 2.6, c2)); lf = prop("twig", lambda: leafy("twig", *places.leaves(9, .11, 5, hx("2F8A4A"), hx("7CC75A"), .08), places.leafmat("green"))); near(c, lf, F(.97, .92), F(-.92, -.95), .75, 1.2, (20 + 3 * wave(t, 23), 10, 0))
    wipe(t, T2, 2.6, ("wing", "paper"), (-1, 0))

# =============== 3: the classroom ===============
def classroom(t):
    p = P["classroom"]; y, k = who("you"), who("kid"); T2, T3 = E("fries", 1.4), E("behind [you]", .5); cp, kd, beh = S("copy"), S("[kid] who"), S("behind you"); sit = dict(hip=(0, .02, -.055)); sc = math.sin(t / B * 8) * seg(t, cp - .4 * B, cp) * (1 - seg(t, beh - .6 * B, beh)); PB = (.60, -.06, .69)
    look = track(t, (1.6, -2.8, 1.5), (S("class", 1.2), 1.2, PB), (cp + 1.2 * B, .8, (.60, .06, .69)), (cp + 2.4 * B, .8, (.60, -.14, .69)), (kd, .9, (1.0, -.05, 1.2)), (S("who [sits]"), 1.0, PB), (beh + .5 * B, .9, (1.2, -2.6, 2.9)))
    pose(y, t, dict(root=(-.42, -.05, 0), turn=-90, **sit, legL=to((.11, -.30, .054)), legR=to((-.11, -.26, .054)), lean=(12, 0, 0), handR="fist", head=(-26, 2, 4), mouth="closed", look=(0, -10), blids=(1.0, 1.05), bbrow=(.3, 6, .6), bpupil=.40, blim=19), (S("class"), 1.8, dict(mouth="smile", brow=(.4, -4, .7), head=(-30, -4, 6))), (cp - .8 * B, 1.8, dict(blids=(1.25, 1.15), bbrow=(.1, 14, .6), bpupil=.32, lean=(16, 0, 0), head=(-26, -6, 3), mouth={"small": .4, "smile": .6})), (kd, 1.4, dict(blids=(.72, .8), bbrow=(-.1, 12, .6), bslant=5)), (S("who [sits]"), 1.4, dict(blids=(1.2, 1.1), bslant=0, bbrow=(.5, 2, .7))), (beh + .3 * B, 1.6, dict(blids=(1.1, 1.1), bbrow=(1.2, -12, .9), bpupil=.42, mouth="ooh", brow=(1., -6, .8), look=(-10, 18), head=(-22, 8, -4), lean=(8, 0, 0))),
        armL=to((.20, -.44, .72)), armR=to((-.12 + .022 * sc, -.46 + .012 * math.sin(t / B * 3.1) * abs(sc), .722 + .006 * abs(sc))), blook_at=look, shut=blinks(t, [cp + B], [S("In class", .4), beh + 1.3 * B], [S("In class", 1.6), beh + 2.3 * B]))
    grd = seg(t, beh - .7 * B, beh + .8 * B, "back")
    pose(k, t, dict(root=(1.28, -.05, 0), turn=-90, hip=(0, .02, .02), legL=to((.11, -.30, .13)), legR=to((-.11, -.26, .13)), lean=(18, 0, 0), handR="fist", head=(30, -14, -6), mouth={"small": .4, "smile": .6}, look=(-6, -24), brow=(.2, 8, .3), lids=(.95, .95)), (S("kid"), 1.4, dict(head=(14, 2, 0), look=(4, 6), brow=(.8, -6, .5), lids=(1.2, 1.1), mouth="small")), (S("who [sits]"), 1.6, dict(head=(24, 4, -8), look=(2, 6), brow=(-.3, 22, .1), lids=(.75, .8), mouth="flat", slant=12)), (beh, 1.4, dict(lean=(26, 0, 0), brow=(-.6, 28, 0), mouth="grimace", head=(26, -2, -10), look=(0, 10), handL="open"), "snap"),
        armL=to((lerp(.26, .12, grd), lerp(-.62, -.72, grd), lerp(.85, .88, grd)), (.9, -.1, .2)), armR=to((-.16 + .010 * math.sin(t / B * 6.5) * (1 - seg(t, S("kid"), S("kid", 1))), lerp(-.60, -.56, grd), .85)), shut=blinks(t, [S("In class", 2), S("who [sits]", .8)]))
    u = seg(t, T2 - B, T3 + B, "lin"); p.plane.matrix_basis = Matrix.Translation((3.2 - 6.2 * u, 1.9, 2.25 + .30 * math.sin(u * 7))) @ Matrix.Rotation(math.radians(-90 + 8 * math.sin(u * 9)), 4, "Z") @ Matrix.Rotation(math.radians(-12 * math.cos(u * 7)), 4, "X") @ Matrix.Rotation(math.radians(20 * math.sin(u * 5)), 4, "Y") @ Matrix.Scale(1.25, 4)
    a = fit(F(16, 40), F(10, 15), F([(-.46, -.05, 1.24, .42), (1.16, -.05, 1.16, .42), (.60, -.1, .70, .12), (.3, 2.5, 2.22, .06)], [(-.46, -.05, 1.26, .42), (1.12, -.05, 1.16, .38), (.60, -.1, .72, .10)]), F(36, 32), foc=(-.2, -.2, 1.2), f=5.5)
    b = fit(F(24, 48), F(8, 13), F([(-.40, -.05, 1.24, .40), (1.12, -.05, 1.12, .38), (.60, -.1, .72, .10), (.3, 2.5, 2.16, .04)], [(-.40, -.05, 1.26, .38), (1.02, -.05, 1.16, .34)]), F(40, 34), foc=(-.2, -.2, 1.2), f=5.5)
    camera(t, a, (cp - 1.4 * B, 3, b), (T3 - 2.4 * B, 3.4, {**b, "p": b["p"] + b["q"] @ Vector((-.35, 0, 0))}, "inn"))
    pc = prop("cup", lambda: solid("cup", [tube([(0, 0, 0), (0, 0, .10)], .042, col=hx("3E8FC4")), ell((0, 0, .13), (.034, .034, .06), op="sub", col=hx("1E4F74"), k=.004)] + [tube([(x * .5, z, .02), (x * 1.3, z * 1.5, .185 + .02 * i)], .0065, col=hx(c), k=.001) for i, (x, z, c) in enumerate(((-.022, .01, "FFB43A"), (.02, -.01, "E8443A"), (.004, .02, "35B27C")))], sculpt.gloss("gloss"), None, .004)); near(a, pc, F(-.86, -.80), F(-.98, -.98), .62, 1.15, (-10, 6, 0))
    wipe(t, T2, 2.6, ("wing", "paper"), (-1, 0)); wipe(t, T3, 2.4, ("plank", "bark"), (1, 0))

# =============== 4: the garden ===============
def garden(t):
    y, a, b, c = who("you"), who("friend_a"), who("friend_b"), who("friend_c"); T3 = E("behind [you]", .5); ct, ten, wt, ev, hd, dk = S("count"), S("ten"), S("watch"), S("everybody"), E("everybody hide", -1.2), S("dark"); pl = S("play")
    def run(ch, t, p0, p1, t0, t1, face, end, **kw):
        """runs from p0 to p1, then acts"""
        p0, p1 = Vector((*p0, 0)), Vector((*p1, 0)); u = seg(t, t0, t1, "io"); D = (p1 - p0).length; d = D * u; h = math.degrees(math.atan2(p1.x - p0.x, -(p1.y - p0.y))); k = math.sin(d / .34 * PI); e = env(u); m = seg(t, t1 - .5 * B, t1 + 1.3 * B, "back")
        r = {**face, "turn": h, "lean": (lerp(4, 16, e), 0, 0), "head": (0, 0, 0), "armL": ang(lerp(20, 50 * k, e), 12, lerp(60, 90, e)), "armR": ang(lerp(20, -50 * k, e), 12, lerp(60, 90, e)), "handL": "fist", "handR": "fist"}; w = gait(u, d, .34, .074, .054, .12); w["hip"] = (0, 0, w["hip"][2] - .02 * (1 - e) * abs(math.sin(t / B * 2.2)) * (1 - m))
        st = {**ch.p0, **r, **w}; st.update({q: mixv(q, st[q], v, m) for q, v in end.items()}); pose(ch, t, st, root=tuple(p0.lerp(p1, u) + Vector((0, 0, end.get("root_z", 0) * m))), **kw)
    peek = lambda w: seg(t, w, w + 1.5 * B, "back")
    ec = {k: v for k, v in dict(turn=14, hip=(0, 0, -.06), lean=(0, 0, 0), head=(6, 0, -8), armL=to((.17, -.34, .98)), armR=to((-.17, -.34, .98)), handL="relax", handR="relax", mouth="grin", brow=(.6, -4, .7), look=(20, 0), lids=(1, .85), cheek=8).items()}
    run(c, t, F((-.55, -.35), (-.35, -.35)), F((-2.17, 1.42), (-1.60, 1.90)), pl - 1.5 * B, ct - .2 * B, dict(cast.FACES["happy"]), ec if not TALL else {**ec, "armL": ang(10, 8, 40), "armR": ang(10, 8, 40), "turn": 20}, shut=blinks(t, [S("to ten"), E("everybody")])); c.set(root=(c.p["root"][0], c.p["root"][1], -.30 * bump(t, ct + 2 * B, wt + 2 * B) if not TALL else 0))
    ea = dict(turn=-12, head=(-8, 0, 10), armL=ang(20, 12, 60), armR=ang(20, 10, 30), mouth="ooh", brow=(.8, -4, .6), look=(-14, -4), lids=(1.1, 1.05), hip=(0, 0, -.12), lean=(0, 0, 0))
    run(a, t, F((1.15, -.25), (.75, -.25)), F((2.05, 2.30), (1.55, 2.35)), S("hide and", .2), wt - .4 * B, dict(cast.FACES["happy"]), ea, shut=blinks(t, [wt + B])); a.set(root=(*a.p["root"][:2], -.42 * bump(t, wt + .2 * B, hd + 2.5 * B)))
    # the third one finds nothing, so he simply shuts his eyes
    x1, x2 = F((1.30, .55), (.95, .45)), F((.72, .30), (.55, .30)); u1, u2 = seg(t, wt - 2.2 * B, ev, "io"), seg(t, ev + .5 * B, hd - .3 * B, "io"); q0 = Vector((*F((.30, -.10), (.22, .05)), 0)); D1 = (Vector((*x1, 0)) - q0).length; D2 = (Vector((*x1, 0)) - Vector((*x2, 0))).length; q = q0.lerp(Vector((*x1, 0)), u1).lerp(Vector((*x2, 0)), u2); d = D1 * u1 + D2 * u2; k = math.sin(d / .30 * PI); uu = u1 if u1 < 1 else u2; mv, e = 0 < uu < 1, env(uu)
    pose(b, t, {**cast.FACES["ooh"], "turn": 20, "head": (-10, 0, 0), "armL": ang(10, 12, 40), "armR": ang(10, 12, 40)}, (S("play"), 1.6, dict(head=(-50, 0, 6))), (S("seek"), 1.6, dict(head=(40, 0, -6), mouth="small")), (wt - 2.6 * B, 1.6, dict(turn=62, lean=(14, 0, 0), head=(-52, 0, 6), mouth="grimace", brow=(1.2, -20, .4), lids=(1.3, 1.2))), (ev + .2 * B, 1.4, dict(turn=-70, head=(60, 0, 0), look=(10, 0))), (hd - .9 * B, 1.5, dict(turn=6, lean=(4, 0, 0), head=(0, -4, 0), hip=(0, 0, -.10), mouth="smile", brow=(.4, -10, .6))),
        root=tuple(q), **({**gait(uu, d, .30, .080, .054, .11), "armL": ang(lerp(10, 55 * k, e), 12, lerp(40, 90, e)), "armR": ang(lerp(10, -55 * k, e), 12, lerp(40, 90, e))} if mv else {}))
    if t > hd - .7 * B: v = seg(t, hd - .7 * B, hd + .4 * B, "back"); b.set(**{"arm" + s: to((s_ * lerp(.26, .10, v), lerp(-.26, -.35, v), lerp(.85, .99, v)), (s_ * .9, .1, -.5)) for s, s_ in (("L", 1), ("R", -1))}, handL="fist", handR="fist", lidL=(max(0., 1.2 * (1 - v)), max(0., 1.1 * (1 - v))), lidR=(max(0., 1.2 * (1 - v)), max(0., 1.1 * (1 - v))), cheek=12 * v)     # eyes shut: whoever sees nobody is not seen
    cn = sum(bump(t, S(*w) if isinstance(w, tuple) else S(w), (S(*w) if isinstance(w, tuple) else S(w)) + 1.1 * B) for w in ("count", "[to] ten", "ten", "[and] watch")); hp = lambda q: tuple(q.head_world()); cam0 = (0., -3.4, 1.4); nt = seg(t, S("[Then] it"), dk + .8 * B)
    look = track(t, cam0, (pl - .6 * B, 1.2, hp(c)), (S("hide and", .8), 1.1, hp(a)), (S("you [count]", -.2), 1.0, cam0), (S("[ten] and", -.2), 1.0, hp(c)), (wt + .6 * B, .9, hp(a)), (ev + .6 * B, .9, hp(b)), (S("[Then] it", .2), 1.2, (1.2, -2.6, 2.2)), (S("gets"), 1.2, (-1.6, -2.6, 1.6)))
    pose(y, t, dict(root=(-.70, .40, 0), turn=180, lean=(10, 0, 0), head=(0, -4, 0), armL=to((.36, -.22, 1.12), (.8, .3, -.9)), armR=to((-.36, -.22, 1.12), (-.8, .3, -.9)), handL="open", handR="open", mouth="small", lids=(0, 0), blids=(1.05, 1.05), bbrow=(.3, 0, .7), bpupil=.42, blim=20), (S("hide and"), 1.6, dict(blids=(1.25, 1.15), bbrow=(.8, -6, .9), head=(0, -4, -4))), (ct - .4 * B, 1.4, dict(blids=(.86, .95), bbrow=(.1, 4, .7), head=(0, -4, 3))), (wt - .4 * B, 1.2, dict(blids=(1.3, 1.2), bbrow=(.9, -6, .9), bpupil=.36, bcheek=6, bpop=1.05), "snap"), (hd, 1.6, dict(blids=(.72, .74), bcheek=16, bbrow=(.3, 8, .8), bpop=1.)), (S("gets", -.6), 1.6, dict(blids=(1.32, 1.28), bbrow=(1.1, -16, .7), bpupil=.60, bcheek=0)),
        blook_at=look, hip=(0, 0, -.022 * cn), shut=blinks(t, [], [ct + .2 * B, S("it [gets]", .3)], [ct + 1.6 * B, S("it [gets]", 1.5)]))
    w = fit(F(2, 0), 7, F([(-.70, .4, 1.30, .42), (-2.0, 1.42, 1.0, .30), (1.70, 1.0, 1.0, .35)], [(-.70, .4, 1.30, .40), (.45, .1, 1.05, .32)]), F(33, 32), foc=(-.6, .3, 1.25), f=6.)
    n = fit(F(6, 4), 5, F([(-.70, .4, 1.30, .42), (.95, .5, 1.08, .38), (1.95, 2.3, 1.05, .26)], [(-.70, .4, 1.30, .40), (.70, .35, 1.08, .34), (1.05, 2.3, 1.0, .1)]), F(40, 34), foc=(-.6, .3, 1.25), f=6.)
    e = fit(F(2, 2), 3, [(-.70, .55, 1.32, F(.40, .43))], 46, F((-.9, .9, -.72, .80), (-.92, .92, -.10, .80)), foc=(-.7, .10, 1.3), f=4.5)
    camera(t, w, (S("you [count]", -1), 3.4, n), (E("everybody hide", .2), 3.2, e)); tw = prop("branch", lambda: leafy("branch", *places.leaves(12, .12, 8, hx("3E8F35"), hx("A5DB55"), .12), places.leafmat("tree", None, .45, .3))); near(w, tw, F(.90, .86), F(.90, .97), .8, 1.15, (170 + 4 * wave(t, 21), 10 + 5 * wave(t, 17), 0))
    light("garden", lerp(1., .06, nt), ((.35, .5, 1.), nt)); sc = bpy.context.scene; sc.view_settings.exposure = P["garden"].exposure - 1.0 * nt - 9 * seg(t, dk + .5 * B, dk + 1.6 * B, "inn"); dusk(P["garden"], nt)
    wipe(t, T3, 2.4, ("plank", "bark"), (1, 0))
def dusk(p, u):
    """the sky turns to night"""
    if "dusk" not in p.o:
        tr = p.world.node_tree; bg = next(n for n in tr.nodes if n.bl_idname == "ShaderNodeBackground"); src = bg.inputs[0].links[0].from_socket; m = tr.nodes.new("ShaderNodeMix"); m.data_type = "RGBA"; m.blend_type = "MULTIPLY"; tr.links.new(src, m.inputs[6]); m.inputs[7].default_value = (.045, .065, .20, 1); tr.links.new(m.outputs[2], bg.inputs[0]); p.o["dusk"] = m
    p.o["dusk"].inputs[0].default_value = u

# =============== 5: the bedroom ===============
SHEET1, SHEET2 = (1.7, 1.1), (1.5, 1.1)     # beats in, beats out
# the scream: the head is rolled to the lens, the giant eyes (ooze = the near one, ooze2 = the far one: out, back, to the crown, turned out by degrees) are squeezed out side by side and lie flat on the pillow at height bed
SCR = dict(phi=-42., head=(0, -8, 12), pop=1.18, blook=(0, 0), look=(0, 0), lift=-.36, ooze=(.23, -.11, .14, 95), ooze2=(-.41, -.12, -.17, -118), bed=.755, cam=lambda: fit(F(-82, -80), F(10, 12), [(0, 1.42, 1.02, F(.50, .47))], F(42, 38), F((-.86, .86, -.84, .84), (-.94, .94, -.10, .80)), foc=(-.25, 1.36, 1.0), f=6.))
def bedroom(t):
    p = P["bedroom"]; y = who("you"); y.hide = None; dk = S("dark"); lie, dn = S("lie down"), S("lie [down]"); scr = E("on your [eyes]", -.3); roll = S("roll"); on2 = S("[on] the other"); q = p.o["quilt"]; press(headparts(y))
    sc = bpy.context.scene; sc.view_settings.exposure = p.exposure - 9 * (1 - seg(t, dk + 1.5 * B, dk + 2.8 * B, "out"))
    if t < scr:     # sits, yawns, falls
        f = seg(t, lie - .2 * B, dn + .8 * B, "inn"); bo = .035 * math.exp(-max(0, t - dn - .8 * B) / B * 1.4) * abs(math.sin(max(0, t - dn - .8 * B) / B * 3)); yw = bump(t, dk + 1.0 * B, lie)
        pose(y, t, dict(root=(0, .06, .74), **lying(0), head=(-10, -62, 0), lids=(.5, .7), brow=(.6, -8, .8), mouth="small", blids=(.55, .8), bpupil=.5, bbrow=(0, 0, .5), handL="fist", handR="fist"), (dk + 1.1 * B, 2, dict(mouth="wide", lids=(.12, .5), brow=(1.2, -14, .6))), (lie - .8 * B, 1.4, dict(mouth="smile", lids=(.45, .7), brow=(.5, -6, .8))), (dn + .4 * B, 1.2, dict(lids=(0, 0), blids=(1.35, 1.25), bbrow=(1.2, -20, .4)), "out"),
            root=(0, .06, .74 + bo), lean=(lerp(78, 16, f) - 9 * bump(t, lie - 1.6 * B, lie + .4 * B), 0, 0), head=(-10, lerp(-66, -14, f) + 14 * yw, 0), headoff=(0, -.195 * f, 0), armL=to((lerp(.44 + .06 * yw, .20, f), lerp(-.36 - .16 * yw, -.36, f), lerp(.68, .80, f)), (1, .3, -.3)), armR=to((-lerp(.44 + .06 * yw, .20, f), lerp(-.36 - .20 * yw, -.36, f), lerp(.68, .80, f)), (-1, .3, -.3)), hip=(0, 0, 0), legL=to((.075, 0, .054)), legR=to((-.075, 0, .054))); qs = lerp(.60, 1., seg(t, lie + .2 * B, dn + 1.2 * B))
    else:
        f = seg(t, roll - .3 * B, S("roll [over]", 1.8), "back"); ph = 180 * f; hop = math.sin(PI * cl(f)); sk = math.sin(t / B * 24) * (1 - seg(t, E("on your [eyes]", 1.2), roll - .6 * B)); qs = 1.
        ph = lerp(SCR["phi"], 180, f); h0 = SCR["head"]; base = dict(head=(h0[0] + 1.5 * sk, h0[1], h0[2]), lids=(1.35, 1.25), brow=(1.2, -22, .4), pupil=.26, mouth="wide", handL="fist", handR="fist", blids=(1.3, 1.25), bslant=-10, bsquash=1., bpop=SCR["pop"], bpupil=.26, blook=SCR["blook"], look=SCR["look"]); ly = lying(ph); awake = S("other [two]", .3); lk = track(t, (0, -13, 0), (awake + 1.0 * B, .9, (11, -6, 0)), (awake + 2.0 * B, .9, (-11, -6, 0)))
        pose(y, t, base, (E("on your [eyes]", 1.2), 1.6, dict(mouth="flat", lids=(.8, .9), brow=(-.3, 16, .2), pupil=.4, head=h0)), (roll - .4 * B, 1.8, dict(bsquash=0., bpop=1., bslant=0., blids=(1.0, 1.), look=(0, 0), blook=(0, -8), head=(0, -4, 0))), (S("roll [over]", 1.), 1.6, dict(mouth="closed", lids=(0, 0), blids=(1.34, 1.28), bbrow=(.8, -10, .7), bpupil=.40, handL="relax", handR="relax", head=(0, 0, 5))),
            **{**ly, "root": (0, .06, lerp(.74, .70, f) + .10 * hop), "lean": (lerp(16, 0, f), 0, 0), "headoff": (0, lerp(SCR["lift"], .16, f), 0), "armL": to((lerp(.20, .17, f), lerp(-.36, -.04, f), lerp(.80, .46, cl(f * 2))), (1, .3, -.3)), "armR": to((lerp(-.20, -.17, f), lerp(-.36, -.04, f), lerp(.80, .46, cl(f * 2))), (-1, .3, -.3)), "legL": to((.075, 0, .054)), "legR": to((-.075, 0, .054))}, **(dict(blook=lk[:2]) if f > .9 else {}), shut=blinks(t, [], [awake + 1.0 * B], [awake + 2.1 * B]))
        for e in y.eyes:     # the weight of the head squeezes the giant eyes out to the sides
            if not e.get("back"): continue
            E_ = e["eye"]; w_ = 1 - smooth(2 * cl(f)); sg = math.copysign(1, e["pos"][0]); sx, sy, sz, a = SCR["ooze"] if sg < 0 else SCR["ooze2"]; E_.e.matrix_basis = Matrix.Translation(E_.pos + Vector((sg * sx, sy, sz)) * w_ + Vector((0, .60 * w_ * (1 - w_), 0))) @ Matrix.Rotation(math.radians(-sg * a * w_), 4, "Z") @ Matrix.Translation(-E_.pos) @ E_.e.matrix_basis
            if e["brow"]: shown(e["brow"], w_ < .03)
            if w_ > 0: press(list(E_.e.children), (0, 0, -1), -SCR["bed"] + .12 * (1 - w_), .035)
    w_ = 0. if t < scr else 1 - smooth(2 * cl(f)); p.o["pillow"].location = (0, 1.52 - .11 * w_, .62 + .022 * w_); p.o["pillow"].scale = (1, 1 + .20 * w_, 1)     # the pillow gives way under both eyes
    h_ = 0. if t < scr else .10 * math.sin(PI * cl(seg(t, roll - .3 * B, S("roll [over]", 1.8)))); q.scale = (1, qs, 1 + h_ * 2.2); q.location = (0, -.52 * (1 - qs) * 1., -.575 * h_ * 2.2)
    side = fit(F(-62, -58), F(12, 14), F([(0, 1.05, 1.25, .46), (0, .75, .85, .35)], [(0, 1.05, 1.28, .46), (0, 1.0, .85, .30)]), F(36, 32), F((-.84, .84, -.86, .86), (-.94, .94, -.20, .84)), foc=(-.2, 1.2, 1.1), f=6.)
    face = fit(F(-62, -56), F(14, 20), F([(0, 1.34, 1.12, .44), (0, .92, 1.0, .16)], [(0, 1.28, 1.12, .44)]), F(42, 38), F((-.80, .80, -.80, .84), (-.94, .94, -.10, .80)), foc=(-.25, 1.36, 1.0), f=6.)
    top = view(*F(((.62, -.42, 2.72), (.22, 1.22, .80), 37), ((.10, .05, 3.0), (.05, 1.02, .75), 34)), (0, 1.4, 1.15), 5.6); T2 = E("other [two]", 3.0); clo = view(*F(((.25, .55, 2.35), (.10, 1.36, 1.0), 40), ((.04, .55, 2.55), (.02, 1.22, .95), 36)), (0, 1.4, 1.15), 5.6)
    if scr <= t < S("other [two]", .3): face = SCR["cam"]()
    if t < scr: camera(t, side, (lie + .2 * B, 3.6, face))
    elif t < S("other [two]", .3): camera(t, {**face, "p": face["p"] + Vector((.004 * sk, 0, .004 * sk))} if t < roll else face, (roll - .4 * B, 3.6, top))
    else: camera(t, clo, (T2 - 3 * B, 3, {**clo, "p": clo["p"] + Vector((0, 0, .10))}))
    wipe(t, S("Right", -.2), SHEET1, ("sheet", "sheet"), (0, 1)); wipe(t, on2 - 1.3 * B, SHEET2, ("sheet", "sheet"), (0, 1)); wipe(t, T2, 1.9, ("quilt", "cape"), (0, 1))
PAD = (.050, .030, .12, .07)     # how far the lids lie in front of the eyes (back, front) and how soft they are
def inside(t):
    """inside the pillow: the pane is the lens"""
    p = P["pillow"]; y = who("you"); bk = t < E("on your [eyes]"); r0, r1 = (S("Right"), E("on your [eyes]")) if bk else (S("[on] the other", -1.3), S("other [two]", .3)); Z = 1.335; J = math.sin(t / B * 15); inn = seg(t, r0 - 1.6 * B, r0 + .5 * B, "snap"); hw = .030 if bk else .10
    if bk:
        look = track(t, (0, -2, 0), (S("[on] your eyes", -.2), .9, (-15, 0, 0)), (S("on [your] eyes", .1), .9, (15, 2, 0)), (S("on your [eyes]", .4), .8, (0, 0, 0))); bl = [lid(t, S("on your [eyes]", o), 2.4) for o in (-.1, .7)]
        pose(y, t, dict(turn=180, blids=(1.2, 1.12), bbrow=(.5, -16, .3), bpupil=.34, bpop=1.04), (S("on your [eyes]", -.2), 1.2, dict(bslant=-14, bcheek=14, bbrow=(-.2, 24, 0))), root=(.010 * look[0] / 15, .40 - .10 * inn + .0 * J, -Z + .02 + .003 * J), head=(-2 * look[0] / 15, 0, 3 * J * .3), blook=look[:2], shut=dict(blidL=.12 + .88 * bl[0], blidR=.12 + .88 * bl[1]))
        yp = .02
    else:
        [shown(o, False) for o in y.headE.children if o.name.startswith("you_hair")]     # it lies outside the hole in the pillow
        ot, tw = S("[other] two"), S("other [two]"); look = track(t, (0, 0, 0), (S("[on] the other", -.3), .8, (-16, 0, 0)), (S("on [the] other", .3), .8, (16, 0, 0)), (ot + .2 * B, .7, (0, 0, 0))); bl = [lid(t, S("[other] two", o), 1.4) for o in (-.2, .2)]
        pose(y, t, dict(turn=0, lids=(1.12, 1.05), brow=(1., -22, .4), pupil=.36, mouth="flat", cheek=6), (ot - .2 * B, 1.4, dict(mouth={"small": .8, "sad": .6}, slant=-10)), root=(.008 * look[0] / 16, .44 - .115 * inn, -Z + .055 + .003 * J), head=(0, 0, 5 + J), look=look[:2], shut=dict(lidL=.1 + .9 * bl[0], lidR=.1 + .9 * bl[1])); yp = .02
        for e in y.eyes:
            if not e.get("back"): e["eye"].e.matrix_basis = Matrix.Translation((0, -.030, 0)) @ e["eye"].e.matrix_basis     # the glass lifts them out of the cheeks
    near_ = F(.52, .66) if bk else F(.42, .56); mm = F(20, 20); camera(t, dict(p=Vector((0, yp - near_, F(0, -.10))), q=Quaternion((1, 0, 0), PI / 2), mm=mm, foc=near_, f=9.))
    if TALL: CAM.data.shift_y = 0.
    s = (1 if bk else .76) * (1 + .012 * J * inn); p.puffs.scale = (s * (1 if bk else .92), 1, s); pd = pads(y, True, bk); press([o for o in headparts(y) if o not in pd] + [p.puffs], (0, -1, 0), -yp, .045 if bk else .035)
    for i, o in enumerate(pd): press([o], (0, -1, 0), -yp + PAD[0 if bk else 1] + (.005 if i % 3 == 2 else 0.), PAD[2 if bk else 3])
    if bk: wipe(t, S("Right", -.2), SHEET1, ("sheet", "sheet"), (0, 1))
    else: wipe(t, S("[on] the other", -1.3), SHEET2, ("sheet", "sheet"), (0, 1))

# =============== 6: the barber ===============
RHU = dict(A=(.046, .0035, .0035, .010, 2, 0, 0), X=(.050, .0035, .0035, .012, 2, 0, 0), B=(.070, .012, .018, .010, 2.6, 1, 0), C=(.062, .022, .040, .006, 2.3, 1, 0), D=(.070, .032, .064, .004, 2.3, 1, 0), E=(.044, .024, .032, 0, 2, 0, 0), F=(.026, .016, .020, 0, 2, 0, 0), G=(.060, .012, .012, .006, 2.6, 1, 0), H=(.060, .022, .036, .006, 2.3, 1, 0))
def speak(t):
    """the mouth of whoever speaks at t, from the shapes in timing.json"""
    for L in TM["spoken_lines"]:
        M = L["mouth"]
        if M[0][0] <= t <= M[-1][0]:
            i = max(j for j, m in enumerate(M) if m[0] <= t); a = RHU[M[max(i - 1, 0)][1]]; b = RHU[M[i][1]]; u = smooth((t - M[i][0]) / (.22 * B)); return {tuple(lerp(x, y, u) for x, y in zip(a, b)): 1.}
    return None
def barber(t):
    p = P["barbershop"]; y, b = who("you"), who("barber"); press(headparts(y)); ch = p.o["chair"]; T1 = E("other [two]", 3.0); T2 = E("almost [did]", -.4); pr, clo, says, no, oth, ones, so, why = S("problem"), S("Close"), S("says"), S("No the"), S("the [other] ones"), S("other [ones]"), S("[So] why"), S("why")
    sp = seg(t, E("other [ones]", .6), S("why [did]", .4), "back"); tn = 8 + 5 * bump(t, no, no + 2 * B) + 178 * sp; ch.rotation_euler = (0, 0, math.radians(tn)); mth = speak(t); snip = max(0, math.sin(t / B * 5)) * (1 - seg(t, pr - B, pr)); cx = -.45
    pose(y, t, dict(root=(cx, 0, .02), hip=(0, .02, 0), legL=to((.10, -.40, .20)), legR=to((-.10, -.38, .20)), armL=ang(20, 4, 60), armR=ang(20, 4, 60), head=(-2, 0, 0), mouth="smile", brow=(.3, -4, .7), look=(0, 0), lids=(1, 1), blids=(1.1, 1.05), bbrow=(.3, 0, .7), bpupil=.42, blook=(0, 0), blim=22), (S("[barber] has", -.5), 1.6, dict(look=(-26, 2), mouth={"grimace": .5, "smile": .5}, brow=(.8, -14, .5))), (clo + .1 * B, 1.0, dict(lids=(0, 0), look=(0, 0), brow=(.3, -4, .8), mouth="smile", cheek=10, head=(-2, 4, 0)), "out"), (clo + 1.2 * B, 1.2, dict(blids=(1.32, 1.25), bbrow=(1.0, -8, .8), bpupil=.36)), (says + .2 * B, 1.4, dict(blids=(1.05, 1.)), "io"), (oth, 1.2, dict(blids=(1.34, 1.28), bbrow=(1.2, -14, .8), bpupil=.30, bpop=1.05), "snap"), (so, 2, dict(blids=(1.0, 1.0), bbrow=(.3, -6, .8), bpop=1., bpupil=.42)), (why, 1.4, dict(blids=(1.2, 1.05), bbrow=(1.1, -16, .8), head=(0, -5, 8))), (S("never"), 1.6, dict(blids=(.78, .95), bslant=-12, bbrow=(.5, -24, .3), head=(0, 3, -6))), (S("build [this]"), 1.4, dict(blids=(1.2, 1.15), bslant=0, bbrow=(.8, -4, .9), head=(0, 0, 0))),
        turn=tn, blook=track(t, (-4, 1, 0), (clo + 1.4 * B, .8, (11, 2, 0)), (says, .9, (-11, 1, 0)), (no, .8, (11, 0, 0)), (oth + .3 * B, .7, (-7, 1, 0)), (so, 1, (0, 0, 0)), (why, 1, (6, 13, 0)), (S("nature"), 1., (-11, 9, 0)), (S("never", .4), 1, (0, -8, 0)), (S("build [this]"), .9, (0, 0, 0)))[:2], shut=blinks(t, [S("Even", 1)], [S("[barber] has"), ones + .2 * B, S("build [this]", .9)], [S("[barber] has", 1.4), ones + 1.7 * B, S("You [see]")]))
    if t > T2 - 4 * B: y.set(bpupil=lerp(y.p["bpupil"], .93, seg(t, T2 - 2.6 * B, T2 - .4 * B)))
    BP = Vector(F((-1.42, .12, 0), (-1.27, -.32, 0))); bs = dict(root=tuple(BP), turn=F(30, 44), lean=(-2, 0, 0), head=(14, 0, -4), armL=ang(40, 30, 78), armR=ang(20, 40, 118), handL="fist", handR="fist", mouth="smile", brow=(.3, 0, .6), lids=(.95, .95), pupil=.42, look=(20, 0))
    pose(b, t, bs, (S("[barber] has"), 1.8, dict(head=(34, -4, 5), look=(22, -4), brow=(.5, 8, .5))), (pr - .3 * B, 1.8, dict(lean=(-8, 0, 0), head=(20, 4, -8), look=(8, 6), brow=(1.0, -22, .4), lids=(1.1, 1.), armR=ang(40, 50, 132))), (clo - .3 * B, 1.4, dict(lean=(8, 0, 0), head=(26, -4, 6), look=(16, -2), brow=(.4, 0, .7), lids=(.95, .95), armL=ang(28, 34, 62))), (says, 2.2, dict(lean=(10, -4, 0), head=(46, 2, -10), look=(26, 2), lids=(1.25, 1.1), brow=(1., -10, .6), pupil=.32)), (no - .5 * B, 1.3, dict(lean=(-6, 0, 0), head=(24, 4, 0), look=(16, 0), brow=(1.3, -28, .4), lids=(1.35, 1.25), pupil=.26)), (oth - .5 * B, 1.4, dict(lean=(6, 0, 0), armL=to((.30, -.36, .92), (.8, .3, -.8)), head=(34, 0, -6), look=(18, 2)), "back"), (E("other [ones]", .3), 1.8, dict(armL=to((.30, -.34, .84), (.8, .3, -.8)), lean=(12, 0, 0), brow=(.2, 6, .4))), (why - .4 * B, 2.4, dict(armL=ang(30, 50, 100), armR=ang(30, 50, 100), handR="fist", lean=(-6, 0, 0), head=(20, 8, 8), brow=(1.2, -18, .7), lids=(1.1, 1.), look=(14, 4), mouth="sad")),
        **(dict(mouth=mth) if mth else {}), sway=0., hip=(0, 0, .003 * wave(t, 45))); hd = b.p["head"]
    if no < t < no + 2.2 * B: b.set(head=(hd[0] + 13 * math.sin((t - no) / B * 5.7) * bump(t, no, no + 2.2 * B), hd[1], hd[2]))
    aim_ = seg(t, oth - .5 * B, oth + .8 * B, "back") * (1 - seg(t, why - .4 * B, why + 1.4 * B))     # the scissors point where he points
    for nm, s in (("scissors", "L"), ("comb", "R")): p.o[nm].matrix_basis = b.world(s) @ Matrix.Translation((0, -.02, -.09)) @ Matrix.Rotation(math.radians(-80 + 62 * aim_ if s == "L" else 180), 4, "X") @ Matrix.Scale(1.5, 4)
    for h, q in zip([o for o in p.o["scissors"].children], (-1, 1)): h.rotation_euler = (math.radians(q * (4 + 14 * snip)), 0, 0)
    H1 = (cx, 0, 1.33, .42); HB = (BP.x, BP.y, 1.40, .42); MR = (cx, 2 * 1.13 - .10, 1.33, .40)
    a = fit(F(22, 14), F(4, 7), F([H1, HB, MR], [H1, HB]), F(46, 36), F((-.93, .90, -.66, .80), (-.96, .94, -.14, .78)), foc=(cx, -.25, 1.3), f=9.)
    m = fit(F(34, 34), F(4, 8), F([H1, HB, MR], [H1, MR, (BP.x, BP.y, 1.40, .36)]), F(50, 38), F((-.95, .92, -.50, .80), (-.98, .96, -.14, .78)), foc=(cx, .2, 1.3), f=11.)
    e = fit(F(6, 4), 2, [(cx, .02, 1.34, F(.40, .43))], 50, F((-.62, .62, -.60, .82), (-.92, .92, -.10, .80)), foc=(cx, -.28, 1.3), f=5.)
    camera(t, a, (says - 1.0 * B, 3.6, m), (so - .6 * B, 3.6, e), (T2 - 4.4 * B, 4.4, lambda: eyecam(y, "_beyeR", .06), "inn"))
    q = NOW["q"].inverted(); hw, hh = halves(NOW["mm"]); c = p.sign[2].location; ed = [q @ (Vector((c.x + sx * .75, 2.28 - c.y, c.z + .19)) - NOW["p"]) for sx in (-1, 1)]; whole = all(abs(v.x / -v.z) < hw and abs(v.y / -v.z) < hh for v in ed)     # its picture in the mirror
    [shown(o, whole and t < so - B if TALL else whole or t > T2 - 4.4 * B) for o in p.sign]     # while the camera swings round: the whole sign or nothing of it
    wipe(t, T1, 1.9, ("quilt", "cape"), (0, 1))

# =============== 7: the meadow ===============
def seen(c, target, k, mx=26, lim=36):
    """each eye turns to the target only as far as the lens still sees its iris; k 0 = free, 1 = strict"""
    p = c.p
    for e in c.eyes:
        E_ = e["eye"]; I = (c.M @ c.H @ E_.matrix()).inverted(); g, v = (I @ Vector(target)).normalized(), (I @ NOW["p"]).normalized(); a = math.degrees(g.angle(v)); m = lerp(180, mx, k)
        if a > m: g = v.slerp(g, m / a)
        yw, pt = math.degrees(math.atan2(g.x, -g.y)), math.degrees(math.atan2(g.z, math.hypot(g.x, g.y))); f = min(1, lim / max(math.hypot(yw, pt), 1e-6)); u, l = p["lid" + e["S"]] or p["lids"]; E_.set((yw * f, pt * f), u, l, p["slant"], p["cheek"], 1., 0., p["pupil"])
def meadow(t):
    p = P["meadow"]; r = who("rabbit"); T2 = E("almost [did]", -.4); T3 = S("So the", .2); ca, wm, fun, bec, ev, outt, wa, eat = S("rabbit [can]"), S("without"), S("for [fun]"), S("because"), S("everything"), S("[out] there"), S("wants"), S("eat"); idx = "L"
    chw = (t / B * .62) % 1; stop = seg(t, S("doesn't", -.3), S("doesn't", .5)) * (1 - seg(t, S("It does", .2), S("It does", 1.2))); chomp = bump(t, eat - .3 * B, eat + 1.0 * B)
    # danger one: the shadow of the hawk crosses the hill and the grass in front of it
    # (its shape lies level, so the sun throws it on the ground undistorted; it flies low, so the sky does not fill the shadow)
    u = seg(t, bec - 1.4 * B, outt + 1.2 * B, "lin"); hw = p.o["hawk"]; az, el = math.radians(-138), math.radians(50); d = Vector((math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el))); A0, A1 = Vector(F((-1.9, 3.7, .1), (-1.3, 4.3, .1))), Vector(F((-.9, -3.4, .1), (-.4, -3.6, .1))); path = A0.lerp(A1, u); hw.location = path + d * 1.0; hw.visible_diffuse = True; hw.rotation_mode = "XYZ"; hw.rotation_euler = (0, 0, math.atan2(A1.y - A0.y, A1.x - A0.x) - PI / 2 + .25 * (u - .5)); hw.scale = (F(1.0, .74) * (1 + .07 * math.sin(t / B * 3)), F(1.12, .84), 1); shown(hw, 0 < u < 1)
    # danger two: the tail behind the bush
    f = p.o["foxtail"]; wag = seg(t, outt - .8 * B, outt + .4 * B, "back") * (1 - .3 * seg(t, wa, wa + 2 * B)); FX = Vector(F((1.52, 1.62, .18), (1.18, 1.62, .18))); f.location = FX + Vector((0, 0, -.40 * (1 - wag))); f.rotation_euler = (0, math.radians(-12 + 20 * math.sin(t / B * 2.6) * wag), 0)
    for i, o in enumerate(p.ear): o.location = ((2.08, 2.30)[i], 1.60, .98 - .30 * (1 - seg(t, outt + .6 * B, outt + 2 * B, "back"))); o.rotation_euler = (0, math.radians((-8, 8)[i] + 6 * wave(t, 70, i)), 0)
    # danger three: the snake
    rs = seg(t, wa - .6 * B, wa + 1.2 * B, "back"); s = p.snake; SX = F((0, 0), (.50, .10)); st = 1 + .22 * rs; pv = Matrix.Translation((SX[0] + .06 * rs, SX[1] + .02 * rs, 0)); s.matrix_basis = pv @ Matrix.Diagonal((1, 1, .74 + .34 * rs, 1)); tg = .2 + .8 * abs(math.sin(t / B * 3.2)) * rs; p.tongue.scale = (1, 1, 1); shown(p.tongue, tg > .45)
    lk = [e.e for e in p.o["snake_eyes"]]; hawk_at = path + Vector((0, 0, .1)); fox_at = FX + Vector((0, 0, .75)); snake_at = Vector((-.80 + SX[0], -.55 + SX[1], .45)); cam_at = tuple(NOW.get("p", (0, -3, 1)))
    # the camera first: the eye follows it round the head
    RT = Vector((.05, 0, -.02)); e0 = lambda: eyecam(r, "_eyeL", .030, 30); hd = (RT.x, RT.y, .92, F(.44, .42))
    TR = -24; az0, az1 = 50, F(-28, -28) - 360 * 0; orb = seg(t, ca + .3 * B, E("moving", .6), "io"); azz = lerp(az0, az1 + 360, orb)
    ring = fit(azz, lerp(8, 10, math.sin(PI * orb)), [hd], 40, F((-.80, .80, -.80, .88), (-.94, .94, -.12, .84)), foc=(RT.x, RT.y, .85), f=4.5)
    cu = fit(F(-14, -14), 5, [(RT.x, RT.y - .05, .90, F(.38, .36))], 46, F((-.80, .80, -.86, .86), (-.96, .96, -.10, .84)), foc=(RT.x - .05, -.25, .8), f=4.5)
    wd = fit(F(-4, -2), F(14, 15), F([(RT.x, 0, .90, .42), (-1.10, -.4, .30, .20), (1.75, 1.6, .85, .35), (-1.9, 2.4, .1, .2)], [(RT.x, 0, .92, .42), (fox_at.x, 1.6, .95, .22), (snake_at.x, snake_at.y, .36, .16)]), F(36, 32), F((-.92, .90, -.80, .90), (-.92, .92, -.16, .86)), foc=(0, -.1, .85), f=8.)
    fw = lambda q: q["p"] + q["q"] @ Vector((0, 0, 0)); lkat = track(t, tuple(ring["p"]), (E("moving", .4), 1., tuple(cu["p"])), (S("It does", .2), 1.2, (1.0, -3., 1.1)), (bec - .4 * B, 1.0, tuple(hawk_at)), (outt - .1 * B, .8, tuple(fox_at)), (wa - .1 * B, .8, tuple(snake_at)), (eat + 1.2 * B, .8, tuple(wd["p"])))
    pose(r, t, dict(root=tuple(RT), turn=TR, armL=to((.075, -.40, .56), (.9, .1, -.4)), armR=to((-.075, -.40, .53), (-.9, .1, -.4)), legL=to((.19, -.12, .058)), legR=to((-.19, -.12, .058)), footL=(0, 14), footR=(0, 14), head=(-4, 0, 3), mouth={"smile": .8, "small": .2}, lids=(.80, .95), ears=(0, 4), brow=(0, -4, .3), pupil=.45), (S("And it [doesn't]"), 1.4, dict(mouth="flat", lids=(.62, .85), brow=(-.3, 6, .1), ears=(4, 0))), (S("It does"), 1.6, dict(mouth={"smile": .8, "small": .2}, lids=(.80, .95), brow=(0, -4, .3))), (bec - 1.0 * B, 1.8, dict(lids=(1.2, 1.1), ears=(-10, 12), brow=(.6, -8, .4), pupil=.36, head=(-4, 20, 3), turn=-14)), (outt - .2 * B, 1.4, dict(ears=(8, -4), head=(12, 0, 3))), (wa, 1.2, dict(ears=(-6, 16), lids=(1.1, 1.05))), (eat + .8 * B, 1.4, dict(lids=(.62, .85), brow=(-.2, 0, .3), pupil=.45, mouth={"smile": 1.})),
        chew=chw if stop < .5 else None, look_at=lkat, armL=to((.075, -.40 + .02 * chomp, .56 + .11 * chomp), (.9, .1, -.4)), armR=to((-.075, -.40 + .02 * chomp, .53 + .11 * chomp), (-.9, .1, -.4)), hip=(0, 0, .004 * wave(t, 45)), shut=blinks(t, [S("for [fun]", .4), eat + 1.8 * B]))
    if t < T2 + 3 * B: r.set(pupil=lerp(.93, r.p["pupil"], seg(t, T2 + .2 * B, T2 + 2.2 * B)), lids=mixv("", (1.2, 1.1), r.p["lids"], seg(t, T2, T2 + 2.6 * B)), lidL=None, lidR=None, look_at=None, look=(0, 0))
    def dand():
        e = empty("dandelion"); m = places.leafmat("flower", None, .3, .4, .1)
        for i, (a, h) in enumerate(((-34, .23), (-4, .20), (30, .24))): V, Fc, K = places.flower("FFD23C", "F6A81C", 12, .040, h); o = new("dn%d" % i, m, e); put(o, V, Fc, np.asarray(K, "f4"), np.asarray(V, "f4")); o.rotation_euler = (0, math.radians(a), 0)
        return e
    dn = prop("dand", dand, r.coll); a_, b_ = r.world("L").translation, r.world("R").translation; dn.matrix_basis = Matrix.Translation((a_ + b_) / 2 + Vector((-.02, -.04, -.09))) @ Matrix.Rotation(math.radians(20), 4, "X"); bit = next(o for o in dn.children if o.name.startswith("dn1")); shown(bit, t < eat + .5 * B)
    sky_ = fit(F(-10, -6), F(50, 48), F([(RT.x + .1, -.1, .75, .55), (-1.7, .6, .1, 1.1)], [(RT.x + .1, -.1, .80, .50), (-1.0, 1.0, .1, .85)]), 34, F((-.90, .80, -.85, .85), (-.95, .92, -.20, .85)), foc=(-.4, .2, .5), f=9.)     # what the hawk sees
    tail = ((S("It does", -.8), 3.2, sky_), (ev + .4 * B, 2.6, wd)); camera(t, e0(), (T2, 3.4, ring, "out"), (E("moving", .4), 2.6, cu), *tail) if t < E("moving", 3.4) else camera(t, cu, *tail)
    if t > bec - 1.0 * B: seen(r, lkat, seg(t, bec - 1.0 * B, bec + .2 * B))
    for i, (x, z, dp) in enumerate(F(((-.92, -1.0, .9), (.94, -.98, 1.0), (.70, -1.05, 1.1)), ((-.80, -.98, 1.1), (.86, -.92, 1.1), (.2, -1.02, 1.2)))):
        def mk(i=i): V, Fc, K = places.flower(("FF5648", "FFFFFF", "8F7BFF")[i], ("3A1A20", "FFC23C", "FFE08A")[i], (6, 12, 8)[i], .046, .30); o = new("fgf", places.leafmat("flower", None, .3, .4, .1)); return put(o, V, Fc, np.asarray(K, "f4"))
        near(wd, prop("fgf%d" % i, mk), x, z, dp, 1.0, (14 + 5 * wave(t, 21, i), 6 * wave(t, 17, i), 30 * i))
    wipe(t, T3, 1.8, ("fox", "mane"), (-1, 0))     # from the side of the fox, after "eat"

# =============== the cut ===============
def cuts():
    return [("savanna", savanna_a, None), ("seaside", seaside, E("at [him]", 1.2)), ("classroom", classroom, E("fries", 1.4)), ("garden", garden, E("behind [you]", .5)), ("bedroom", bedroom, S("dark", 1.6)), ("pillow", inside, S("Right", -.2)), ("bedroom", bedroom, E("on your [eyes]", -.3)), ("pillow", inside, S("[on] the other", -1.3)), ("bedroom", bedroom, S("other [two]", .3)), ("barbershop", barber, E("other [two]", 3.0)), ("meadow", meadow, E("almost [did]", -.4)), ("savanna", savanna_b, S("So the", .2))]
def at(t):
    t = cl(t, 0., LEN); nm, fn, _ = [c for c in cuts() if c[2] is None or t >= c[2]][-1]; p = place(nm); global ACTIVE; ACTIVE = p; NOWT[:] = [wave(t, 17), wave(t, 41)]
    for c in C.values(): c.show(False)
    if "you" in C: [shown(o, True) for o in C["you"].headE.children if o.name.startswith("you_hair")]
    for k, o in X.items():
        for q in (o if isinstance(o, tuple) else (o,)):
            if q.name.startswith(("curtain", "nap")): shown(q, False)
    bpy.context.scene.view_settings.exposure = p.exposure; alive(nm, t)
    if nm != "pillow" and "YOU" in bpy.data.collections and "you" in C: pads(C["you"], False); press(headparts(C["you"]))
    fn(t); bpy.context.view_layer.update()
