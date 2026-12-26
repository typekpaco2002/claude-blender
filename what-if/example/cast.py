"""The cast. One function per character: you() lion() rabbit() gull() kid() friend_a() friend_b() friend_c() barber(). Metres, every character faces -Y, its own left hand is +X.

    c = cast.you(); c.set(root=(0,0,0), turn=30, lean=(10,0,0), head=(20,-5,0), armL=ang(40,10,60), look=(10,0), mouth="smile")

Controls (set any of them every frame, only what changed is rebuilt):
  root (x,y,z)   turn deg   tilt (pitch, roll) of the whole body, pitch +90 = on the belly, -90 = on the back    scale
  hip (x,y,z)    pelvis offset: crouch, sit, bounce         lean (forward, sideways, twist)
  head (turn, nod up, tilt)      relative to the body, NOT to the lean, so a leaning body keeps its look
  armL armR legL legR     ang(swing, spread, bend, roll) or to((x,y,z), pole) = reach for a point in the body's root space (feet: the ankle)
  handL handR    "relax" "open" "fist" "point"      wristL wristR (pitch, yaw, roll)     footL footR (pitch, yaw)
  brow browL browR (height, angle: + angry / - worried, curve)      lids lidL lidR (upper, lower) 0 shut 1 normal 1.35 wide      slant, cheek
  look (yaw, pitch) or look_at = world point      pupil .2 .. .7
  mouth  "closed" "small" "wide" "smile" "grin" "grimace" "flat" "sad" "ooh" or {"smile": .5, "wide": .5}
  YOU, back eyes:  blids blidL blidR  blook / blook_at  bbrow bbrowL bbrowR  bpupil  bslant bcheek  bpop (1 .. 1.25 bigger)  bsquash (0 .. 1 pressed flat)  blim (how far blook_at may turn them, deg)
  LION:    mane (-1 flat .. 1 puffed)  sway   ears (forward/back, sideways)  tail (lift, curl, swing)
  RABBIT:  ears  chew (phase 0..1)         GULL: beak 0..1, wings use armL / armR
Ready-made faces: c.face("happy") ...  see FACES."""
import bpy, math, numpy as np, kit
from mathutils import Vector, Matrix
from sculpt import *

def ang(swing=0, spread=6, bend=8, roll=0): return ("ang", swing, spread, bend, roll)
def to(p, pole=None): return ("to", tuple(p), None if pole is None else tuple(pole))
#             half width, up,   down, curve, box, upper teeth, lower teeth
MOUTH = dict(closed=(.050, .0035, .0035, .004, 2, 0, 0), flat=(.050, .0035, .0035, 0, 2, 0, 0), smile=(.088, .004, .004, .034, 2, 0, 0), small=(.032, .016, .022, 0, 2, 0, 0), ooh=(.026, .026, .030, 0, 2, 0, 0),
    wide=(.072, .040, .078, .004, 2.4, 1, 0), grin=(.098, .006, .062, .034, 2.6, 1, 0), grimace=(.088, .026, .028, -.006, 5, 1, 1), sad=(.056, .0035, .0035, -.022, 2, 0, 0))
FACES = dict(calm=dict(mouth="closed", brow=(0, 0, .3), lids=(1, 1), slant=0, cheek=0, pupil=.45), happy=dict(mouth="grin", brow=(.6, -6, .8), lids=(1.05, .8), slant=0, cheek=10, pupil=.5), scared=dict(mouth="wide", brow=(1.3, -20, .5), lids=(1.35, 1.25), slant=-4, cheek=0, pupil=.27),
    angry=dict(mouth="grimace", brow=(-.7, 26, -.1), lids=(.86, .8), slant=20, cheek=4, pupil=.36), sly=dict(mouth="smile", brow=(-.1, 10, .5), lids=(.55, .72), slant=6, cheek=6, pupil=.42), sad=dict(mouth="sad", brow=(.5, -22, .2), lids=(.8, 1), slant=-14, cheek=0, pupil=.52), ooh=dict(mouth="ooh", brow=(1, -4, .7), lids=(1.25, 1.1), slant=0, cheek=0, pupil=.36))

def nv(v): return v / max(np.linalg.norm(v), 1e-9)
def m4(R=None, t=(0, 0, 0)):
    M = Matrix.Identity(4) if R is None else Matrix([list(map(float, r)) for r in np.asarray(R)]).to_4x4(); M.translation = Vector([float(v) for v in t]); return M
def sph(r, az, el, c=(0, 0, 0), lift=0.):
    """point on an ellipsoid: az 0 front, 90 = +x, 180 back"""
    a, e = math.radians(az), math.radians(el); d = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)]); return np.array(c) + d * (np.array(r) + lift)
def lock(r, path, rad, col, c=(0, 0, 0), k=.014, n=5, lift=0.):
    """a sculpted strand on a head ellipsoid; path = (az, el, lift) points"""
    P = np.array([sph(r, a, e, c, l + lift) for a, e, l in path]); Q = bez(P, n); t = np.linspace(0, 1, len(Q)); return tube(Q, np.interp(t, np.linspace(0, 1, len(rad)), rad), col=col, k=k)
def two_bone(a, p, l1, l2, pole):
    a, p = np.asarray(a, float), np.asarray(p, float); v = p - a; d = min(max(np.linalg.norm(v), abs(l1 - l2) + .01), (l1 + l2) * .999); u = nv(v); x = (l1 * l1 - l2 * l2 + d * d) / (2 * d); h = math.sqrt(max(l1 * l1 - x * x, 0)); q = np.asarray(pole, float); q = nv(q - u * (q @ u)); return a + u * x + q * h, a + u * d
def limb_path(a, e, w, n=5):
    """shoulder, elbow, wrist with a round elbow"""
    p, q = a + (e - a) * .55, w + (e - w) * .55; t = np.linspace(0, 1, n + 2)[:, None]; return np.vstack([a, a + (e - a) * .28, (1 - t) ** 2 * p + 2 * t * (1 - t) * e + t * t * q, w + (e - w) * .22, w])

# ---------- hands and shoes ----------
def hand_parts(kind, sd, col, s=1.):
    """hanging hand: wrist at 0, fingers along -z, thumb to the front (-y), palm faces the body"""
    i = -sd; o = dict(col=col, k=.012); P = [ell((0, 0, -.042), (.024, .038, .046), **o), tube([(0, 0, .02), (0, 0, -.02)], [.027, .028], **o)]
    for j, y in enumerate((-.026, 0, .026)):
        L = (.054, .062, .052)[j]; r = .0165; b = np.array([0, y, -.070]); sp = dict(open=.42, relax=.10, fist=0, point=0)[kind] * (j - 1)
        curl = dict(open=(.05, .1), relax=(.35, .6), fist=(1.6, 3.0), point=(.05, .1) if j == 0 else (1.6, 3.0))[kind]
        p1 = b + L * .5 * np.array([i * math.sin(curl[0]), math.sin(sp), -math.cos(curl[0])]); p2 = p1 + L * .55 * np.array([i * math.sin(curl[1]), math.sin(sp), -math.cos(curl[1])]); P.append(tube([b, p1, p2], [r * 1.05, r, r * .9], **{**o, "k": .006}))
    t = dict(open=[(0, -.03, -.03), (i * .006, -.062, -.045), (i * .008, -.088, -.062)], relax=[(0, -.028, -.03), (i * .012, -.05, -.055), (i * .016, -.056, -.084)]).get(kind, [(0, -.028, -.03), (i * .03, -.044, -.056), (i * .044, -.022, -.074)]); P.append(tube(t, [.019, .018, .015], **o))
    for p in P:
        if isinstance(p, tube): p.P = p.P * A(s); p.r = p.r * s; q = tube(p.P, p.r); p.lo, p.hi = q.lo, q.hi
        else: q = ell(p.c * s, p.r * s, col=p.col, k=p.k); p.__dict__.update(q.__dict__)
    return P
def shoe_parts(col, sole="F6EFE2", tip="F6EFE2"):
    c, so = hx(col), hx(sole); return [ell((0, -.045, -.006), (.050, .098, .045), col=c, k=.02), ell((0, .012, .012), (.045, .052, .052), col=c, k=.03), tube([(0, .004, .02), (0, .006, .05)], [.042, .040], col=c, k=.02), ell((0, -.112, -.018), (.044, .038, .030), col=hx(tip), k=.006),
        box((0, -.045, -.041), (.052, .110, .0135), .013, col=so, k=.004), box((0, -.09, -.2), (.2, .3, .146), .001, op="sub", col=None, k=.002)] + [tube([(-.022, y, z), (.022, y, z)], .006, col=so, k=.003) for y, z in ((-.045, .040), (-.066, .035), (-.024, .046))]

# ---------- the character ----------
BASE = dict(root=(0, 0, 0), turn=0, tilt=(0, 0), scale=1., hip=(0, 0, 0), lean=(0, 0, 0), head=(0, 0, 0), headoff=(0, 0, 0), armL=ang(), armR=ang(), legL=None, legR=None, handL="relax", handR="relax", wristL=(0, 0, 0), wristR=(0, 0, 0), footL=(0, 8), footR=(0, 8),
    brow=(0, 0, .3), browL=None, browR=None, lids=(1, 1), lidL=None, lidR=None, slant=0, cheek=0, look=(0, 0), look_at=None, pupil=.45, mouth="closed", mouthx=0, mouthrot=0, chew=None,
    blids=(1.12, 1.1), blidL=None, blidR=None, blook=(0, 0), blook_at=None, bbrow=(0, 0, .5), bbrowL=None, bbrowR=None, bpupil=.42, bslant=0, bcheek=0, bpop=1., bsquash=0., blim=22, mane=0., sway=0., ears=(0, 0), tail=(20, 60, 0), beak=0.)

class Char:
    def __init__(s, name, sp):
        s.name, s.sp, s.p, s.parts, s.sig = name, sp, dict(BASE), {}, {}; s.coll = bpy.data.collections.new(name); (COLL[0] or bpy.context.scene.collection).children.link(s.coll); old, COLL[0] = COLL[0], s.coll
        s.root = empty(name); s.headE = empty(name + "_head", s.root); s.eyes = []; s.build(); COLL[0] = old; quiet()
    def show(s, on): s.coll.hide_render = not on; s.coll.hide_viewport = not on
    def set(s, **kw):
        for k in kw: assert k in s.p, f"{s.name} has no control '{k}'"
        s.p.update(kw); s.update(); return s
    def face(s, name, **kw): return s.set(**{**FACES[name], **kw})

    # ----- build what never changes -----
    def build(s):
        sp = s.sp; nm = sp["name"]; s.hp = sp["head"](); s.hc = Vector(sp["hc"])
        skull = s.hp + [ell(e["pos"], np.array(e["rad"]) * .935, rot(z=e["yaw"]) @ rot(x=e.get("pitch", 0)), op="sub", k=.006, col=None) for e in sp["eyes"]]   # room for the hollow iris
        s.headM = solid(nm + "_skull", skull, skin(nm + "_skin", True, sp.get("fur", 0.)), s.headE, sp.get("vox", .009), nm + "_skull"); s.headM.location = s.hc; s.mouth_keys(); mc = sp["mouth"]
        for ob, m, k in sp.get("extra", lambda: [])(): solid(nm + ob, m, k, s.headE, .007, nm + ob).location = s.hc
        ys = s.front(0, mc); s.ys = ys; bg = sp.get("bag", (.135, .10, .125)); s.bag = solid(nm + "_bag", lambda: [ell((0, ys + bg[1] * .8, mc - .02), bg), within(s.hp, -.006, op="int", k=.004, col=None)], mouth_inside(), s.headM, .009, "bag" + nm, True)
        R = sp.get("teethR", .17); w = hx("FFFBF0")
        def teeth(n=6, h=.042, sg=-1): return [box((R * math.sin(a), R - R * math.cos(a), sg * h / 2), (.0178, .011, h / 2), .007, rot(0, 0, math.degrees(a)), col=w, k=.002) for a in (np.arange(n) - (n - 1) / 2) * .033 / R]
        s.tU = solid(nm + "_teethU", sp.get("teethU", teeth), gloss("tooth", .22, .3), s.headM, .004, "tU" + nm); s.tL = solid(nm + "_teethL", lambda: teeth(6, .040, 1), gloss("tooth", .22, .3), s.headM, .004, "tL" + nm)
        s.tongue = solid(nm + "_tongue", [ell((0, 0, 0), (.046, .055, .024), col=hx("E8606C"), k=.01), ell((0, 0, .026), (.005, .05, .008), op="sub", col=hx("C84A58"), k=.012)], gloss("tongue", .3, .5), s.headM, .006, "tongue")
        for e in sp["eyes"]: s.eyes.append(dict(e, eye=Eye(nm + e["n"], s.headE, Vector(e["pos"]) + s.hc, e["rad"], e["yaw"], hx(sp["lid"]), tuple(hx(c) for c in e["col"]), e["side"], e.get("lash", .034), e.get("pitch", 0)), brow=new(nm + e["n"] + "_brow", hairmat("brow" + nm), s.headE) if e.get("brow") else None))
        for b, mt in sp["cloth"].items(): s.parts[b] = new(nm + "_" + b, mt, s.root)
        s.hands = {}; s.feet = {}
        if sp.get("hand"):
            for sd, S in ((1, "L"), (-1, "R")): s.hands[S] = {k: solid(f"{nm}_hand{S}{k}", lambda k=k, sd=sd: hand_parts(k, sd, hx(sp["hand"]), sp.get("handS", 1.)), skin(nm + "_skin", True) if 0 else skin("handskin"), s.root, .0065, f"hand{sp['hand']}{S}{k}{sp.get('handS', 1.)}") for k in ("relax", "open", "fist", "point")}
        if sp.get("shoe"):
            for S in "LR": s.feet[S] = solid(nm + "_shoe" + S, lambda: shoe_parts(*sp["shoe"]), gloss("shoe", .42, .25), s.root, .007, "shoe" + "".join(sp["shoe"]))
        s.chestE = empty(nm + "_chest", s.root)
        for ob, m, k in sp.get("chest", lambda: [])(): solid(nm + ob, m, k, s.chestE, .008, nm + ob)
        s.movers = {ob: solid(nm + ob, m, k, s.headE, .009, nm + ob) for ob, m, k in sp.get("movers", lambda: [])()}
    def front(s, x, z):
        """y of the head's front surface at (x, z)"""
        ys = np.linspace(-.6, .1, 240); d = field(s.hp, np.stack([np.full(240, x), ys, np.full(240, z)], 1)); i = int(np.argmax(d < 0)); return float(ys[i])
    def mouth_keys(s):
        me = s.headM.data; mc = s.sp["mouth"]
        if me.shape_keys: return
        s.headM.shape_key_add(name="Basis"); V = np.empty(len(me.vertices) * 3, "f4"); me.vertices.foreach_get("co", V); V = V.reshape(-1, 3); ms = s.sp.get("ms", 1.); fr = np.clip(-V[:, 1] / .12, 0, 1)
        j = V.copy(); f = np.clip((mc - .03 * ms - V[:, 2]) / (.16 * ms), 0, 1); j[:, 2] -= (f * f * (3 - 2 * f)) * .040 * ms * fr; j[:, 1] += f * fr * .006
        c = V.copy(); g = sum(np.exp(-(((V[:, 0] - sd * .125 * ms) / (.055 * ms)) ** 2 + ((V[:, 2] - mc - .045 * ms) / (.045 * ms)) ** 2)) for sd in (1, -1)) * fr; n = V / np.maximum(np.linalg.norm(V, axis=1), 1e-5)[:, None]; c += n * g[:, None] * .020 * ms
        for nm, v in (("jaw", j), ("cheek", c)): s.headM.shape_key_add(name=nm).data.foreach_set("co", v.astype("f4").ravel())

    # ----- pose -----
    def changed(s, k, v):
        r = repr(v); c = s.sig.get(k) != r; s.sig[k] = r; return c
    def update(s):
        p, sp = s.p, s.sp; sc = p["scale"] * sp.get("S", 1.); s.M = Matrix.Translation(p["root"]) @ m4(rot(z=p["turn"])) @ m4(rot(x=p["tilt"][0])) @ m4(rot(y=p["tilt"][1])) @ Matrix.Scale(sc, 4); s.root.matrix_basis = s.M
        s.skeleton(); hR = rot(z=p["head"][0]) @ rot(x=-p["head"][1]) @ rot(y=p["head"][2]); s.H = m4(hR, s.neck + np.array(p["headoff"])); s.headE.matrix_basis = s.H; s.chestE.matrix_basis = m4(s.Rc, s.top)
        if s.changed("body", [np.round(np.concatenate([np.ravel(v) for v in s.J.values()]), 4).tolist(), np.round(s.H.translation, 4).tolist(), p["tail"], np.round(s.Rc, 3).tolist(), p["footL"], p["footR"], p["wristL"], p["wristR"]]):
            for b, ob in s.parts.items(): put(ob, *mesh_parts(sp["body"](s, b), sp.get("bvox", .011)))
        s.do_mouth(); s.do_eyes(); s.do_extra()
    def skeleton(s):
        p, sp = s.p, s.sp; J = s.J = {}; hz = sp["hipz"]; pel = np.array([0, 0, hz]) + np.array(p["hip"], float); L = sp["torso"]; f, sd, tw = p["lean"]; Rh = rot(x=f * .35, y=sd * .35); s.Rc = Rc = rot(z=tw) @ rot(x=f, y=sd); s.Rh = Rh
        mid = pel + Rh @ np.array([0, 0, L * .5]); top = mid + Rc @ np.array([0, 0, L * .5]); s.pel, s.mid, s.top = pel, mid, top; s.neck = top + Rc @ np.array([0, 0, sp["neck"]]) ; J["spine"] = bez([pel, mid, top], 4); s.hand = {}
        for q, S in ((1, "L"), (-1, "R")):
            a = top + Rc @ np.array([q * sp["shw"], 0, -sp["shd"]]); c = p["arm" + S]; l1, l2 = sp["arm"]
            if c[0] == "ang":
                Ru = Rc @ rot(y=-q * c[2]) @ rot(x=-c[1]) @ rot(z=q * c[4]); e = a + Ru @ np.array([0, 0, -l1]); Rf = Ru @ rot(x=-c[3]); w = e + Rf @ np.array([0, 0, -l2])
            else:
                pole = np.array(c[2] if c[2] is not None else (q * .7, .6, -.5)); e, w = two_bone(a, c[1], l1, l2, pole if c[2] is not None else Rc @ pole); z = nv(e - w); x = np.cross(nv(e - a), nv(w - e)); x = Rc @ np.array([1., 0, 0]) if np.linalg.norm(x) < .05 else nv(x); x = x if x @ (Rc @ np.array([1., 0, .0])) > 0 else -x; x = nv(x - z * (x @ z)); Rf = np.stack([x, np.cross(z, x), z], 1)
            w3 = p["wrist" + S]; J["arm" + S] = limb_path(a, e, w); R = Rf @ rot(z=w3[2] * q) @ rot(x=-w3[0], y=w3[1]); s.hand[S] = m4(R, w)
            for k, o in s.hands.get(S, {}).items(): o.matrix_basis = s.hand[S]; o.hide_render = o.hide_viewport = k != p["hand" + S]
            h = pel + Rh @ np.array([q * sp["hipw"], 0, -.0]); c = p["leg" + S] or to((q * (sp["hipw"] + .012), 0, sp["ank"])); l1, l2 = sp["leg"]; ft = p["foot" + S]
            if c[0] == "ang": Ru = Rh @ rot(y=-q * c[2]) @ rot(x=-c[1]); e = h + Ru @ np.array([0, 0, -l1]); Rf = Ru @ rot(x=c[3]); w = e + Rf @ np.array([0, 0, -l2]); FR = Rf @ rot(z=q * ft[1]) @ rot(x=-ft[0])
            else: e, w = two_bone(h, c[1], l1, l2, np.array(c[2] if c[2] is not None else (q * .12, -1, .15))); FR = rot(z=q * ft[1]) @ rot(x=-ft[0])
            J["leg" + S] = limb_path(h, e, w); J["foot" + S] = (FR, w)[1]; s.__dict__["F" + S] = (FR, w)
            if S in s.feet: s.feet[S].matrix_basis = m4(FR, w)
    def do_mouth(s):
        p, sp = s.p, s.sp; v = p["mouth"]; ms = sp.get("ms", 1.); mz = sp["mouth"]
        if isinstance(v, str): v = {v: 1.}
        q = sum(np.array((MOUTH[k] if isinstance(k, str) else k), float) * w for k, w in v.items()) / max(sum(v.values()), 1e-6); w, t, b, c, pw, tu, tl = q; w, t, b, c = w * ms, t * ms, b * ms, c * ms; x0 = p["mouthx"]
        if p["chew"] is not None: a = p["chew"] * 2 * math.pi; x0 += .012 * math.sin(a); mz = mz + .006 * math.cos(a); b += .004
        if not s.changed("mouth", [round(float(u), 5) for u in (*q, x0, mz, p["cheek"], p["mouthrot"])]): return
        o = s.headM; jaw = kit.smooth(b / (.078 * ms)); o["m1"] = [float(w), float(t), float(b)]; o["m2"] = [float(c), float(max(pw, 1.2)), float(mz)]; o["m3"] = [float(x0), math.tan(math.radians(p["mouthrot"])), 0.]
        k = o.data.shape_keys.key_blocks if o.data.shape_keys else None
        if k: k["jaw"].value = jaw * .8; k["cheek"].value = min(1., max(0., c / (.034 * ms)) * .8 + p["cheek"] * .02)
        o.update_tag(); y = s.ys + sp.get("teethin", .016); up = tu > .05 and t + b > .02 * ms; lo = tl > .05; s.tU.hide_render = s.tU.hide_viewport = not up; s.tL.hide_render = s.tL.hide_viewport = not lo; s.tongue.hide_render = s.tongue.hide_viewport = b < .02 * ms or lo
        s.tU.location = (x0, y, mz + t + .010 * ms - (0 if not lo else .004)); s.tL.location = (x0, y + .004, mz - b - .010 * ms); s.tU.scale = s.tL.scale = (ms, ms, ms * (1 if not lo else 1.05)); s.tongue.location = (x0, y + .052, mz - b * .92 + .004); s.tongue.scale = (ms, 1, ms)
    def do_eyes(s):
        p = s.p
        for e in s.eyes:
            b = "b" if e.get("back") else ""; S = e["S"]; up, lo = p[b + "lid" + S] or p[b + "lids"]; pop = p["bpop"] if b else 1.; sq = p["bsquash"] if b else 0.; g = p[b + "look"]; t = p[b + "look_at"]; E = e["eye"]
            if t is not None:
                q = (s.M @ s.H @ E.matrix(pop, sq)).inverted() @ Vector(t); g = (math.degrees(math.atan2(q.x, -q.y)), math.degrees(math.atan2(q.z, math.hypot(q.x, q.y)))); lim = p["blim"] if b else 34; r = math.hypot(*g); g = tuple(v * lim / r for v in g) if r > lim else g
            elif e.get("gyaw"): g = (g[0] * e["gyaw"], g[1])
            if b: g = (min(g[0], 11) if e["pos"][0] > 0 else max(g[0], -11), g[1])   # the iris never slides under the bridge between the eyes
            E.set(g, up, lo, p[b + "slant"], p[b + "cheek"], pop, sq, p[b + "pupil"])
            if not e["brow"]: continue
            h, a, c = p[b + "brow" + S] or p[b + "brow"]
            if not s.changed("brow" + e["n"], [h, a, c, pop, sq, up]): continue
            B = e["brow"]; w, r, z = e["bw"]; n = 11; u = np.linspace(-1, 1, n); R = np.array((E.R).to_3x3()); q = e["side"]; X = u * w; Z = z + h * e.get("bh", .022) + c * .30 * w * (1 - u * u) + np.tan(math.radians(a)) * X * q; O = np.array(E.pos - s.hc); W = O + (R @ np.stack([X, np.full(n, -.5), Z])).T; D = R @ np.array([0, 1., 0])
            fld = s.hp + [ell(np.array(E.pos - s.hc), np.array(E.rad) * 1.10 * pop, R)] + s.sp.get("browover", lambda: [])()
            W = W + (R @ np.array([-q * e.get("bin", 0), 0, 0])); W0 = W.copy(); mx = .5 + e["rad"][1] * .9
            for _ in range(22): W = W + np.maximum(field(fld, W), 0)[:, None] * D * .9
            g_ = np.minimum((W - W0) @ D, mx); W = W0 + g_[:, None] * D   # never slide past the head
            W = W + np.array(s.hc) - D * r * .35; N = -D; T = r * (.55 + .45 * (1 - np.abs(u) ** 2.6)) * np.where(np.abs(u) > .99, .55, 1) * (1 + .22 * -u * q); put(B, *sweep(bez(W, 3), np.interp(np.linspace(0, 1, 31), np.linspace(0, 1, n), T), 12, .8, N)); br_col(B, hx(s.sp["browcol"]))
    def do_extra(s):
        if "extrafn" in s.sp: s.sp["extrafn"](s)
    def world(s, S): return s.M @ s.hand[S]
    def head_world(s, p=(0, 0, 0)): return s.M @ s.H @ (s.hc + Vector(p))
def br_col(ob, c):
    me = ob.data
    if "col" not in me.attributes: at = me.attributes.new("col", "FLOAT_COLOR", "POINT"); at.data.foreach_set("color", np.tile((*c, 1), len(me.vertices)).astype("f4"))

# ---------- people ----------
IRIS = dict(teal=("06343F", "159FA6", "7FF0D2"), brown=("2A1108", "7A3E18", "D08A42"), green=("12301A", "3F8B45", "B5DE7A"), amber=("3E1905", "CF7A12", "FFD45A"), blue=("0E2148", "3673C2", "9CD4F5"), hazel=("2E1C0A", "8A6A25", "D9C566"))
def person(name, skincol, blush, iris, browcol, hair, top, bottom, shoe, S=1., back=False, sleeve=1., shorts=False, stripe=None, hood=False, chest=None, extra=None, fat=1., nose=(.026, .030, .024), hr=(.345, .335, .345), hipz=.56, torso=.42, legs=(.262, .255), mouthz=-.150, arms=(.235, .225), browsize=1., lidc=None, period=.05, eyez=0., glasses=None, handS=1.28):
    sk, bl, tp, bt = hx(skincol), hx(blush), hx(top), hx(bottom); hr = np.array(hr); f = fat
    def head():
        P = [ell((0, 0, 0), hr, col=sk), ell((0, -.02, -.10), (hr[0] * .90, hr[1] * .90, .235), col=sk, k=.08)]
        P += [ell((q * .180, -.225, -.095), (.062, .050, .045), col=bl, k=.10) for q in (1, -1)] + [ell((0, -hr[1] - .004, -.055), nose, col=tuple(.6 * a + .4 * b for a, b in zip(sk, bl)), k=.028)]
        for q in (1, -1): R = rot(z=q * 24); P += [ell((q * (hr[0] + .012), .012, -.045), (.030, .056, .070), R, col=sk, k=.022), ell((q * (hr[0] + .034), -.006, -.045), (.011, .030, .042), R, op="sub", col=tuple(.55 * a + .45 * b for a, b in zip(sk, bl)), k=.016)]
        if back:   # soft sockets so that the giant eyes grow out of the head
            P += [ell((q * .140, .210, -.026), (.170, .104, .194), rot(z=-q * 13), col=tuple(.8 * a + .2 * b for a, b in zip(sk, bl)), k=.05) for q in (1, -1)] + [ell((0, .405, -.03), (.055, .105, .17), op="sub", k=.06, col=None)]
        return P
    ec = IRIS[iris]; eyes = [dict(n="_eye" + SS, S=SS, pos=(q * .106, -hr[1] + .050, .008 + eyez), rad=(.060, .056, .074), yaw=q * 14, side=q, col=ec, brow=1, bw=(.050 * browsize, .0135 * browsize, .098), bh=.020, lash=.05) for q, SS in ((1, "L"), (-1, "R"))]
    if back: eyes += [dict(n="_beye" + SS, S=SS, back=1, pos=(q * .140, .238, -.026), rad=(.148, .126, .172), yaw=180 - q * 13, side=-q, col=ec, brow=1, bin=.026, bw=(.068, .024, .216), bh=.015, lash=.030, lim=22) for q, SS in ((1, "L"), (-1, "R"))]
    def body(c, b):
        J = c.J
        if b == "skin":
            P = [tube([c.top + c.Rc @ np.array([0, 0, -.06]), c.neck + np.array([0, .0, .08])], [.066 * f, .064], col=sk, k=.02)]
            if sleeve < 1: P += [tube(J["arm" + S], [.036] * 5 + [.032] * (len(J["armL"]) - 5), col=sk, k=.01) for S in "LR"]
            if shorts: P += [tube(J["leg" + S], .040, col=sk, k=.01) for S in "LR"]
            return P
        if b == "top":
            sh, dk = tp, tuple(v * .74 for v in tp); sp = J["spine"]; n = len(sp); r = np.interp(np.linspace(0, 1, n), [0, .35, .8, 1], [.134 * f, .134 * f, .112 * f ** .6, .078]); lo = c.pel - (c.mid - c.pel) * .10
            P = [tube(np.vstack([lo, sp]), np.concatenate([[.133 * f], r]), col=sh, k=.04), box(lo + c.Rh @ np.array([0, 0, -.115]), (.16 * f, .16 * f, .10), .004, c.Rh, op="sub", k=.014, col=None), tube([lo + c.Rh @ np.array([.121 * f * math.cos(a), .121 * f * math.sin(a), .006]) for a in np.linspace(0, 2 * math.pi, 25)], .017, col=dk, k=.008, mute=True)]
            for q, S in ((1, "L"), (-1, "R")):
                J_ = J["arm" + S]; a = np.vstack([J_[0] - c.Rc @ np.array([q * .05, 0, .02]), J_]); m = len(a)
                if sleeve == 1: P.append(tube(a, np.interp(np.linspace(0, 1, m), [0, .2, .6, .9, 1], [.058, .058, .050, .056, .044]), col=sh, k=.026, s0=.33)); d = a[-1] - a[-2]; d = nv(d); P.append(tube([a[-1] - d * .040, a[-1] - d * .002], [.043, .041], col=dk, k=.008, mute=True))
                else: g = a[:5]; P.append(tube(g, [.056, .056, .054, .055, .057], col=sh, k=.026, s0=.33)); d = nv(g[-1] - g[-2]); P.append(tube([g[-1] - d * .012, g[-1] + d * .012], [.059, .059], col=dk, k=.004, mute=True))
            if hood:
                R = c.Rh @ rot(x=0); m = (c.pel + c.mid) / 2; P += [box(m + R @ np.array([0, -.104 * f, -.020]), (.070, .034, .046), .022, R, col=tuple(v * .90 for v in tp), k=.005)]
            else: P.append(tube([c.top + c.Rc @ np.array([.074 * math.cos(a), .074 * math.sin(a), -.022]) for a in np.linspace(0, 2 * math.pi, 15)], .017, col=dk, k=.006, mute=True))
            return P
        P = [ell(c.pel + np.array([0, 0, -.015]), (.112 * f, .104 * f, .085), c.Rh, col=bt)]; dk = tuple(v * .72 for v in bt)
        for S in "LR":
            a = J["leg" + S]; a = a[:5] if shorts else a; m = len(a); e = a[-1] - (nv(a[-1] - a[-2]) * .028 if not shorts else 0); a = np.vstack([a[:-1], e]); P.append(tube(a, np.interp(np.linspace(0, 1, m), [0, .3, .7, 1], [.056 * f, .058, .050, .054] if not shorts else [.084 * f, .078, .074, .078]), col=bt, k=.035)); d = nv(a[-1] - a[-2]); P.append(tube([a[-1] - d * .018, a[-1] + d * .004], .060 if not shorts else .081, col=dk, k=.004))
        return P
    def hoodmesh():
        P = [tube([(.122 * math.sin(a), -.112 * math.cos(a) + .012, -.012 - .030 * math.cos(a) * -1 * .5 - .02 * (1 - abs(math.cos(a)))) for a in np.linspace(0, 2 * math.pi, 25)], [.030 + .026 * (1 - math.cos(a)) / 2 for a in np.linspace(0, 2 * math.pi, 25)], col=tp, k=.02), ell((0, .135, -.075), (.120, .055, .100), rot(x=12), col=tp, k=.04)]
        return P
    def ch():
        L = [("_hood", hoodmesh, cloth("hoodcloth"))] if hood else []
        if hood: L.append(("_cord", lambda: [t for q in (1, -1) for t in (tube(bez([(q * .040, -.128, -.030), (q * .046, -.150, -.070), (q * .043, -.146, -.125), (q * .046, -.150, -.160)], 5), .0070, col=hx("FFF6E0"), k=.004), ell((q * .046, -.150, -.168), (.010, .010, .015), col=hx("FF7A45"), k=.002))], gloss("cord", .5, .2)))
        return L + (chest() if chest else [])
    hd = lambda: [("_hair", lambda: hair(hr), hairmat("hair"))] if hair else []
    return dict(name=name, S=S, head=head, hc=(0, .0, hr[2] - .025), mouth=mouthz, lid=lidc or skincol, eyes=eyes, extra=lambda: hd() + (extra(hr) if extra else []), hand=skincol, handS=handS, shoe=shoe, cloth=dict(skin=skin("bodyskin"), top=cloth("top" + name if stripe else "top", stripe=hx(stripe) if stripe else None, period=period), pants=cloth("pants", 1.3, sheen=.2)), body=body, chest=ch, hipz=hipz, torso=torso, neck=.035, shw=.098 * f ** .5, shd=.070, hipw=.062 * f ** .5, ank=.054, arm=arms, leg=legs, browcol=browcol)

def curtain_hair(hr):
    """YOU: a short dark mop that opens at the back like a theatre curtain"""
    c, c2 = hx("3E2219"), hx("55301F"); r = hr + .004
    P = [ell((0, .004, .020), hr + .022, col=c), ell((0, -.36, -.12), (.352, .36, .320), op="sub", k=.03, col=None), ell((0, .37, -.03), (.322, .33, .368), op="sub", k=.03, col=None), box((0, 0, -.42), (.6, .6, .345), .01, op="sub", k=.03, col=None)] + [ell((q * .32, -.17, -.12), (.17, .165, .19), op="sub", k=.03, col=None) for q in (1, -1)]
    for q in (1, -1):
        for path, rad, col in (
            ([(177, 86, .02), (170, 76, .044), (143, 64, .050), (121, 40, .046), (114, 10, .042), (115, -12, .044), (124, -28, .062)], [.030, .048, .052, .048, .040, .027, .005], c2),
            ([(177, 82, .01), (170, 73, .030), (150, 63, .040), (134, 54, .050), (125, 46, .064)], [.012, .028, .026, .016, .004], c),
            ([(172, 86, .02), (142, 68, .046), (115, 46, .050), (103, 22, .044), (104, 2, .042), (111, -14, .056)], [.03, .052, .058, .050, .032, .005], c),
            ([(150, 86, .02), (104, 68, .046), (86, 44, .050), (82, 24, .040), (88, 9, .042)], [.03, .054, .058, .038, .006], c2),
            ([(120, 86, .02), (74, 68, .046), (62, 46, .050), (58, 26, .036), (66, 10, .030)], [.03, .054, .056, .036, .006], c)): P.append(lock(r, [(q * a, e, l) for a, e, l in path], rad, col, k=.010, n=8))
    # fringe: separate points swept to one side, each ends at its own height
    for a0, a1, e1, w, col, l1 in ((66, 40, 23, .050, c2, .046), (40, 18, 34, .050, c, .060), (16, -4, 26, .054, c2, .052), (-10, -26, 36, .050, c, .062), (-34, -48, 24, .050, c2, .046)): P.append(lock(r, [(a0 + 10, 84, .02), (a0 + 4, 66, .052), ((a0 + a1) / 2, 48, .060), (a1, e1, l1)], [.03, .056, w, .005], col, k=.010, n=8))
    # the cowlick that never lies down
    for a, b, l, w, col in ((30, 60, .150, .040, c2), (-50, 66, .120, .036, c), (150, 74, .105, .034, c2)): P.append(lock(r, [(a + 90, 86, .01), (a + 40, 83, .055), (a, 78, .105), (a - 24, b, l)], [.034, w, w * .7, .004], col, k=.012, n=8))
    return P
def you():
    return Char("YOU", person("you", "F3A878", "EC6F58", "teal", "3A2017", curtain_hair, "FFB90A", "28486E", ("E8443A", "FFF6E6", "FFF6E6"), back=True, hood=True))

def curls(hr):
    c, c2 = hx("C9501C"), hx("E2712B"); rng = np.random.default_rng(3); P = [ell((0, .03, .05), hr * 1.02, col=c), ell((0, -.36, -.09), (.30, .27, .30), op="sub", k=.03, col=None), box((0, 0, -.45), (.6, .6, .36), .01, op="sub", k=.04, col=None)]
    for i in range(74):
        z = 1 - (i + .5) / 74 * 1.25; a = i * 2.39996; el = math.degrees(math.asin(max(-1, z))); az = math.degrees(a) % 360; fa = min(az, 360 - az)
        if (fa < 58 and el < 32) or (fa < 85 and el < 2) or el < -20: continue
        p = sph(hr + .035, az, el, (0, .02, .03)); P.append(ell(p, rng.uniform(.058, .082), col=c if i % 3 else c2, k=.010))
    return P
def kid(): return Char("KID", person("kid", "FFD0AE", "FF8F7A", "green", "A84416", curls, "2FA39A", "8A5A3A", ("3B5BA9", "FFF6E6", "FFF6E6"), S=.86, stripe="FFF1D6", period=.045, extra=glasses))
def glasses(hr):
    P = []
    for q in (1, -1): P.append(tube([(q * .112 + .084 * math.cos(a), -hr[1] - .034 + .05 * (abs(q * .112 + .084 * math.cos(a)) / .2) ** 2, .010 + .086 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 33)], .0095, col=hx("D8322F"), k=.004)); P.append(tube(bez([(q * .194, -hr[1] + .012, .02), (q * .30, -.24, .02), (q * .352, -.06, .012), (q * .356, .03, -.005)], 6), .0085, col=hx("D8322F"), k=.004))
    P.append(tube(bez([(-.030, -hr[1] - .031, .02), (0, -hr[1] - .040, .030), (.030, -hr[1] - .031, .02)], 5), .0085, col=hx("D8322F"), k=.004)); return [("_glasses", P, gloss("gloss"))]

def buns(hr):
    c, c2 = hx("1E1A2B"), hx("332B45"); r = hr + .004; P = [ell((0, .006, .012), hr + .024, col=c), ell((0, -.36, -.10), (.285, .28, .285), op="sub", k=.03, col=None), box((0, -.05, -.45), (.6, .6, .30), .01, op="sub", k=.04, col=None)]
    for q in (1, -1):
        P += [ell((q * .235, .02, .315), .118, col=c, k=.02), tube([(q * .235 + .050 * math.cos(a) * (1 + a * .06), -.062 - .012 * a / 6 + .03, .315 + .05 * math.sin(a) * (1 + a * .06)) for a in np.linspace(0, 6, 20)], .020, col=c2, k=.012), tube([(q * .165 + .060 * math.cos(a) * .7, .01 + .066 * math.sin(a), .268 - q * 0 + .055 * math.cos(a) * -1) for a in np.linspace(0, 2 * math.pi, 18)], .019, col=hx("FF5A5F"), k=.004)]
        for a0, a1, e1 in ((14, 38, 34), (34, 60, 22), (60, 78, 6)): P.append(lock(r, [(q * 4, 80, .02), (q * a0, 58, .034), (q * a1, e1, .018)], [.03, .050, .010], c2 if a0 == 34 else c, k=.012))
    return P
def friend_a(): return Char("FRIEND_A", person("fa", "B9744A", "D8604F", "brown", "1E1A2B", buns, "EF4B5C", "3C3F78", ("FFC23C", "FFF6E6", "FFF6E6"), S=.80, sleeve=.5, shorts=True))
def mop(hr):
    c, c2 = hx("F2C14E"), hx("FFDB7D"); r = hr + .004; P = [ell((0, .004, .012), hr + .026, col=c), ell((0, .01, .25), (.23, .23, .225), col=c2, k=.05), ell((0, -.36, -.11), (.30, .28, .28), op="sub", k=.03, col=None), box((0, 0, -.45), (.6, .6, .31), .01, op="sub", k=.04, col=None)]
    for i, a in enumerate(range(0, 360, 24)):
        e = 22 if a < 50 or a > 310 else (-2 if 60 < a < 110 or 250 < a < 300 else -20); P.append(lock(r, [(a - 20, 84, .03), (a - 8, 60, .046), (a, 34 if e > 0 else 24, .046), (a + 7, e, .034 + .02 * (i % 2))], [.03, .060, .058, .007], c2 if i % 2 else c, k=.012))
    return P
def friend_b(): return Char("FRIEND_B", person("fb", "FFCBA6", "FF8E7C", "blue", "C98F2A", mop, "4F7BE0", "D9A15B", ("35B27C", "FFF6E6", "FFF6E6"), S=.88, sleeve=.5, stripe="F7F3E8", period=.04, fat=1.22))
def capcut(hr):
    c, k2 = hx("2B1A14"), hx("35B27C"); P = [ell((0, .012, -.01), hr + .016, col=c, k=.01), ell((0, -.36, -.08), (.285, .28, .30), op="sub", k=.03, col=None), box((0, 0, -.45), (.6, .6, .33), .01, op="sub", k=.03, col=None)]
    return P
def cap(hr):
    g, w = hx("7B4FC9"), hx("FFC23C"); P = [ell((0, .01, .045), hr + .038, col=g), box((0, 0, -.34), (.7, .7, .455), .01, op="sub", k=.02, col=g), ell((0, -.36, .125), (.23, .20, .022), rot(x=8), col=w, k=.014), ell((0, .01, .425), .024, col=w, k=.006), tube([(.375 * math.sin(a), -.368 * math.cos(a) + .01, .120) for a in np.linspace(0, 2 * math.pi, 40)], .017, col=w, k=.006)]; return [("_cap", P, cloth("capcloth", 1.4))]
def friend_c(): return Char("FRIEND_C", person("fc", "8A5236", "B84A3E", "hazel", "2B1A14", capcut, "FFA02E", "3E7F6E", ("F6EFE2", "E8443A", "E8443A"), S=.74, sleeve=.5, shorts=True, extra=cap))
def slick(hr):
    c, c2 = hx("4A2E22"), hx("6B4431"); r = hr + .002; P = [ell((0, .02, .0), hr + .014, col=c), ell((0, -.30, -.06), (.36, .28, .34), op="sub", k=.03, col=None), ell((0, -.02, .34), (.24, .34, .17), op="sub", k=.03, col=None), box((0, 0, -.45), (.6, .6, .32), .01, op="sub", k=.03, col=None)]
    for q in (1, -1):
        for e0, e1 in ((30, 14), (14, -2), (-1, -14)): P.append(lock(r, [(q * 68, e0 + 2, .006), (q * 100, e0 + 5, .016), (q * 140, e1 + 5, .020), (q * 184, e1, .010)], [.008, .050, .054, .040], c2 if e0 == 14 else c, k=.050, n=8))
    P += [lock(r, [(-62, 46, .012), (-20, 66, .022), (60, 66, .022), (88, 40, .014)], [.006, .015, .015, .008], c2, k=.006), lock(r, [(-66, 38, .012), (-24, 57, .020), (50, 60, .020), (86, 34, .014)], [.006, .013, .013, .008], c, k=.006)]; return P
def moustache(hr):
    c, c2 = hx("4A2E22"), hx("6B4431"); y = -hr[1] - .012; P = []
    for q in (1, -1): P += [tube(bez([(q * .008, y - .012, -.098), (q * .060, y - .016, -.112), (q * .125, y + .022, -.118), (q * .172, y + .050, -.088), (q * .176, y + .048, -.052), (q * .150, y + .032, -.050)], 6), np.interp(np.linspace(0, 1, 31), [0, .3, .6, .85, 1], [.026, .036, .025, .012, .005]), col=c2, k=.010)]
    return [("_moustache", P, hairmat("hair"))]
def barber():
    def ch():
        w = hx("FFF8EA"); P = []
        for q in (1, -1): P.append(ell((q * .044, -.118, -.050), (.044, .020, .030), rot(y=q * 14), col=hx("D8322F"), k=.004))
        return [("_bow", P + [ell((0, -.126, -.050), (.015, .018, .017), col=hx("A8201F"), k=.003)], cloth("bow", 1.5))]
    return Char("BARBER", person("ba", "F2B58E", "E8705C", "brown", "4A2E22", slick, "F4F1E6", "35506B", ("3A2A2A", "D9A15B", "3A2A2A"), S=1.06, fat=1.42, extra=moustache, chest=ch, mouthz=-.180, browsize=1.35, nose=(.046, .044, .038), sleeve=.5, eyez=.02))

# ---------- the lion ----------
def lion():
    fur, belly, mz, dk = hx("F2A03C"), hx("FFDDA0"), hx("FFE6BD"), hx("C9702A"); m0, m1, m2, m3 = hx("6E1E1A"), hx("9C2F1D"), hx("C94A1E"), hx("E8702A"); hr = np.array([.262, .235, .240])
    def head():
        P = [ell((0, 0, 0), hr, col=fur), ell((0, -.03, -.075), (.225, .205, .165), col=fur, k=.06), ell((0, -.185, .02), (.055, .06, .09), col=fur, k=.06)]
        P += [ell((q * .062, -.232, -.088), (.086, .074, .064), col=mz, k=.030) for q in (1, -1)] + [ell((0, -.205, -.150), (.082, .070, .052), col=mz, k=.030)] + [ell((q * .165, -.150, -.070), (.05, .05, .05), col=hx("F58A45"), k=.08) for q in (1, -1)]
        return P + [ell((q * (.075 + .030 * (i % 2)), -.305 + .012 * (i % 2), -.080 - .018 * (i - 1)), .0062, col=dk, k=.003) for q in (1, -1) for i in range(3)]
    def nose(): return [ell((0, -.292, -.030), (.052, .034, .030), col=hx("4A1A20"), k=.01), ell((0, -.300, -.052), (.022, .024, .026), col=hx("4A1A20"), k=.022)]
    def mane():
        """a salon mane: three rows of combed locks and a pompadour that he does every morning"""
        P = [ell((0, .10, .02), (.300, .205, .300), col=m0, k=.03)]
        for row, (n, r0, y0, L, y1, rad, cs) in enumerate(((17, .245, -.050, .175, .010, .068, (m3, m2)), (17, .275, .030, .225, .110, .078, (m2, m1)), (13, .240, .130, .225, .250, .088, (m1, m0)), (8, .10, .22, .22, .37, .092, (m0, m1)))):
            for i in range(n):
                a = 2 * math.pi * (i + .5 * (row % 2)) / n + math.pi / 2; dn = max(0, -math.sin(a)); l = L * (1 - .22 * dn) * (1 + .10 * (-1) ** i); tw = .24 * (1 if math.cos(a) > 0 else -1) * (1 if row < 3 else .5)
                q = [np.array([(r0 + l * t) * math.cos(a + tw * t * t), y0 + (y1 - y0) * t ** 1.3, (r0 + l * t) * math.sin(a + tw * t * t) - .02 - .05 * t * t]) for t in (0, .35, .7, 1)]; Q = bez(q, 5); P.append(tube(Q, np.interp(np.linspace(0, 1, 16), [0, .3, .7, 1], [rad * .8, rad, rad * .62, .010]), col=cs[i % 2], k=.012))
        for i, (x, l, c) in enumerate(((-.150, .82, m2), (.150, .82, m2), (-.078, .98, m3), (.082, .98, m3), (0, 1.12, hx("F58A35")))):
            q = [(x * .9, -.075, .222), (x * 1.12, -.195, .275 + .075 * l), (x * 1.35, -.185, .265 + .205 * l), (x * 1.4, -.045, .250 + .265 * l), (x * 1.35, .080, .230 + .195 * l), (x * 1.2, .13, .21 + .08 * l)]; P.append(tube(bez(q, 5), np.interp(np.linspace(0, 1, 26), [0, .22, .40, .65, 1], [.030, .050, .072, .070, .03]), col=c, k=.010))
        return P
    def ear(q): return lambda: [ell((q * .030, 0, .055), (.076, .040, .080), col=fur), ell((q * .030, -.034, .056), (.050, .026, .055), op="sub", col=hx("E98A72"), k=.014)]
    def tuft(): return [tube(bez([(0, 0, -.02), (0, .0, .05), (.012, .0, .11), (.03, 0, .15)], 5), np.interp(np.linspace(0, 1, 16), [0, .4, 1], [.022, .052, .006]), col=m1, k=.01), tube(bez([(0, .01, 0), (-.02, .02, .06), (-.035, .02, .11)], 5), np.interp(np.linspace(0, 1, 11), [0, .5, 1], [.02, .036, .005]), col=m2, k=.01)]
    def body(c, b):
        J = c.J; sp = J["spine"]; n = len(sp); r = np.interp(np.linspace(0, 1, n), [0, .4, 1], [.135, .138, .10]); P = [tube(sp, r, col=fur, k=.05), tube([c.top - (c.top - c.mid) * .2, c.neck + np.array([0, .02, .12])], [.10, .11], col=fur, k=.05)]
        P.append(ell(c.pel * .45 + c.mid * .55 + c.Rh @ np.array([0, -.062, -.01]), (.088, .088, .138), c.Rh, col=belly, k=.012))
        for q, S in ((1, "L"), (-1, "R")):
            a = J["arm" + S]; m = len(a); P.append(tube(np.vstack([a[0] - c.Rc @ np.array([q * .04, 0, 0]), a]), np.interp(np.linspace(0, 1, m + 1), [0, .5, 1], [.058, .049, .044]), col=fur, k=.045)); H = c.hand[S]; R = np.array(H.to_3x3()); w = np.array(H.translation); P.append(ell(w + R @ np.array([0, 0, -.040]), (.054, .062, .058), R, col=belly, k=.018))
            P += [ell(w + R @ np.array([0, y, -.084 + abs(y) * .3]), (.025, .021, .028), R, col=belly, k=.006) for y in (-.036, 0, .036)] + [ell(w + R @ np.array([-q * .008, -.062, -.030]), (.021, .024, .026), R, col=belly, k=.008)]
            a = J["leg" + S]; P.append(tube(a, np.interp(np.linspace(0, 1, len(a)), [0, .5, 1], [.088, .062, .050]), col=fur, k=.04)); FR, w = c.__dict__["F" + S]; P.append(ell(w + FR @ np.array([0, -.026, -.014]), (.052, .072, .040), FR, col=belly, k=.02))
            P += [ell(w + FR @ np.array([x, -.090 + abs(x) * .35, -.020]), (.021, .024, .023), FR, col=belly, k=.006) for x in (-.034, 0, .034)]
        P.append(tube(tail_path(c), np.interp(np.linspace(0, 1, 16), [0, .2, 1], [.034, .024, .020]), col=fur, k=.02)); return P
    def tail_path(c):
        lf, cu, sw = c.p["tail"]; p = c.pel + c.Rh @ np.array([0, .10, -.02]); a = math.radians(lf - 40); out_ = [p]; st = .034; R = c.Rh @ rot(z=sw)
        for i in range(15): p = p + R @ np.array([math.sin(math.radians(sw)) * .3 * i / 15 * st, math.cos(a) * st, math.sin(a) * st]); a += math.radians(cu) / 15 * (1 + i / 9); out_.append(p)
        c.tailend = (out_[-1], nv(out_[-1] - out_[-3])); return np.array(out_)
    def extra(c):
        o = c.movers; f = c.p["mane"]; o["_mane"].matrix_basis = Matrix.Translation(c.hc) @ Matrix.Rotation(math.radians(c.p["sway"]), 4, "Y") @ Matrix.Diagonal((1 + .10 * f, 1 + .05 * f, 1 + (.14 if f > 0 else .16) * f, 1))
        for q, S in ((1, "L"), (-1, "R")): o["_ear" + S].matrix_basis = Matrix.Translation(c.hc + Vector((q * .205, -.105, .175))) @ m4(rot(y=q * (28 + c.p["ears"][1])) @ rot(x=-c.p["ears"][0]) @ rot(z=q * 12))
        tail_path(c); e, d = c.tailend; o["_tuft"].parent = c.root; o["_tuft"].matrix_basis = Matrix.Translation(e) @ Vector(d).to_track_quat("Z", "Y").to_matrix().to_4x4()
    eyes = [dict(n="_eye" + SS, S=SS, pos=(q * .094, -.178, .060), rad=(.074, .058, .090), yaw=q * 13, side=q, col=IRIS["green"], brow=1, bw=(.074, .0225, .124), bh=.017, lash=.040) for q, SS in ((1, "L"), (-1, "R"))]
    sp = dict(name="lion", fur=1., head=head, hc=(0, -.02, .20), mouth=-.154, ms=.80, bag=(.125, .085, .105), teethR=.088, teethin=.024, lid="E08A30", eyes=eyes, extra=lambda: [("_nose", nose, gloss("gloss"))], movers=lambda: [("_mane", mane, hairmat("hair")), ("_earL", ear(1), skin("earfur", fur=.6)), ("_earR", ear(-1), skin("earfur", fur=.6)), ("_tuft", tuft, hairmat("hair"))], extrafn=extra,
        cloth=dict(fur=skin("lionfur", fur=1.)), body=body, bvox=.0105, hipz=.275, torso=.34, neck=.02, shw=.105, shd=.075, hipw=.075, ank=.042, arm=(.165, .155), leg=(.125, .125), browcol="6E1E1A")
    return Char("LION", sp)

# ---------- the rabbit ----------
def rabbit():
    fur, wh, pk, gr = hx("C08E6E"), hx("FFF6E8"), hx("F28E8E"), hx("9A6A50"); hr = np.array([.225, .245, .215])
    def head():
        P = [ell((0, 0, 0), hr, col=fur), ell((0, .02, .08), (.17, .20, .16), col=gr, k=.10)] + [ell((q * .105, -.125, -.080), (.125, .115, .098), col=wh, k=.05) for q in (1, -1)] + [ell((0, -.200, -.045), (.078, .066, .052), col=wh, k=.03), ell((0, -.180, -.135), (.070, .06, .042), col=wh, k=.03)]
        return P + [ell((q * .175, -.150, -.055), (.03, .03, .03), col=pk, k=.09) for q in (1, -1)]
    def nose(): return [ell((0, -.268, -.022), (.030, .020, .021), col=hx("EE6F7C"), k=.01)]
    def ear(q): return lambda: [tube(bez([(0, 0, -.03), (q * .015, .0, .10), (q * .028, .005, .24), (q * .034, .03, .37)], 5), np.interp(np.linspace(0, 1, 16), [0, .3, .65, 1], [.038, .058, .064, .026]), col=gr if q > 0 else fur, k=.01), tube(bez([(q * .012, -.066, .06), (q * .026, -.074, .22), (q * .034, -.030, .34)], 5), [.012, .020, .028, .034, .038, .040, .038, .034, .028, .020, .010], op="sub", col=pk, k=.018)]
    def teeth(): return [box((q * .0125, 0, -.018), (.0118, .009, .020), .006, col=hx("FFFBF0"), k=.002) for q in (1, -1)]
    def body(c, b):
        J = c.J; P = [ell(c.pel + np.array([0, .02, .065]), (.345, .318, .275), c.Rh, col=fur), ell(c.mid + (c.top - c.mid) * .25, (.225, .215, .205), c.Rc, col=fur, k=.08), tube([c.top, c.neck + np.array([0, 0, .08])], [.150, .140], col=fur, k=.08), ell(c.pel + c.Rh @ np.array([0, -.110, .070]), (.250, .218, .235), c.Rh, col=wh, k=.03), ell(c.pel + c.Rh @ np.array([0, .335, -.01]), .092, col=wh, k=.015), tube([c.top + c.Rc @ np.array([q * .10, -.12, .02]) for q in (-1, 0, 1)], .09, col=wh, k=.05)]
        for q, S in ((1, "L"), (-1, "R")):
            a = J["arm" + S]; P.append(tube(a, np.interp(np.linspace(0, 1, len(a)), [0, .5, 1], [.080, .062, .050]), col=fur, k=.04)); H = c.hand[S]; R = np.array(H.to_3x3()); w = np.array(H.translation); P.append(ell(w + R @ np.array([0, 0, -.034]), (.050, .056, .056), R, col=wh, k=.018)); P += [ell(w + R @ np.array([0, y, -.076 + abs(y) * .3]), (.022, .019, .024), R, col=wh, k=.006) for y in (-.031, 0, .031)]
            FR, w = c.__dict__["F" + S]; a = J["leg" + S]; P.append(tube(a, np.interp(np.linspace(0, 1, len(a)), [0, .6, 1], [.150, .110, .06]), col=fur, k=.06)); P.append(ell(w + FR @ np.array([0, -.075, -.012]), (.066, .150, .050), FR, col=wh, k=.02)); P += [ell(w + FR @ np.array([x, -.205 + abs(x) * .4, -.014]), (.024, .030, .030), FR, col=wh, k=.006) for x in (-.040, 0, .040)]
        return P
    def extra(c):
        a, b = c.p["ears"]
        for q, S in ((1, "L"), (-1, "R")): c.movers["_ear" + S].matrix_basis = Matrix.Translation(c.hc + Vector((q * .082, .035, .175))) @ m4(rot(y=q * (10 + b)) @ rot(x=-a - (0 if q > 0 else 6)) @ rot(z=q * 20))
    eyes = [dict(n="_eye" + SS, S=SS, pos=(q * .172, -.075, .060), rad=(.082, .064, .088), yaw=q * 58, side=q, col=IRIS["amber"], brow=1, bin=.012, bw=(.036, .013, .088), bh=.010, lash=.050, gyaw=q) for q, SS in ((1, "L"), (-1, "R"))]
    sp = dict(name="rabbit", fur=1.1, head=head, hc=(0, -.03, .165), mouth=-.095, ms=.62, bag=(.08, .06, .07), teethin=.006, teethU=teeth, lid="C99A7C", eyes=eyes, extra=lambda: [("_nose", nose, gloss("gloss"))], movers=lambda: [("_ear" + S, ear(q), skin("earfur", fur=.6)) for q, S in ((1, "L"), (-1, "R"))], extrafn=extra, cloth=dict(fur=skin("rabbitfur", fur=1.1)), body=body, bvox=.013,
        hipz=.235, torso=.36, neck=.03, shw=.165, shd=.07, hipw=.155, ank=.058, arm=(.205, .195), leg=(.13, .13), browcol="5E3A2A")
    c = Char("RABBIT", sp); c.p.update(armL=to((.10, -.36, .50), (.9, .1, -.4)), armR=to((-.10, -.36, .50), (-.9, .1, -.4)), footL=(0, 14), footR=(0, 14), legL=to((.17, -.10, .058)), legR=to((-.17, -.10, .058))); return c

# ---------- the seagull ----------
def gull():
    w, g, d, o = hx("FFFDF8"), hx("8FA3B8"), hx("3A4354"), hx("FF9A1F"); hr = np.array([.128, .130, .122])
    def head(): return [ell((0, 0, 0), hr, col=w), ell((0, -.02, -.04), (.112, .115, .095), col=w, k=.03)]
    def beakU(): return [tube(bez([(0, .03, .012), (0, -.07, .010), (0, -.125, -.004), (0, -.142, -.034)], 6), np.interp(np.linspace(0, 1, 19), [0, .6, 1], [.042, .026, .008]), col=o, k=.008), box((0, 0, -.06), (.2, .3, .052), .002, op="sub", col=o, k=.006), tube([(0, -.128, -.010), (0, -.143, -.034)], [.016, .008], col=hx("E2452B"), k=.004)]
    def beakL(): return [tube(bez([(0, .03, -.004), (0, -.06, -.008), (0, -.108, -.010)], 6), np.interp(np.linspace(0, 1, 13), [0, .6, 1], [.032, .020, .008]), col=hx("F2861A"), k=.008), box((0, 0, .052), (.2, .3, .052), .002, op="sub", col=hx("C2412F"), k=.006)]
    def wing(q):
        def f():
            P = [ell((q * .008, .03, -.075), (.026, .092, .110), rot(x=-14), col=g)]
            for i in range(5): t = i / 4; P.append(tube([(q * .006, -.02 + .05 * t, -.10 - .012 * t), (q * .010, .07 + .080 * t, -.155 + .012 * t), (q * .004, .12 + .135 * t, -.168 + .050 * t)], [.028, .024, .010], col=g if i < 3 else d, k=.010))
            return P
        return f
    def body(c, b):
        if b == "leg":
            P = []
            for S in "LR":
                a = c.J["leg" + S]; FR, w_ = c.__dict__["F" + S]; P.append(tube(a, .0115, col=o, k=.006)); P += [tube([w_, w_ + FR @ np.array([x, -.075, -.010])], [.011, .010], col=o, k=.010) for x in (-.036, 0, .036)] + [ell(w_ + FR @ np.array([0, -.045, -.008]), (.036, .036, .007), FR, col=o, k=.012)]
            return P
        s_ = c.J["spine"]; return [ell(c.pel + c.Rc @ np.array([0, .035, .065]), (.128, .178, .122), c.Rc @ rot(x=-22), col=w), tube([c.mid, c.neck + np.array([0, 0, .08])], [.098, .084], col=w, k=.06)] + [tube([c.pel + c.Rc @ np.array([x * .4, .14, .03]), c.pel + c.Rc @ np.array([x, .285, .012])], [.045, .022], col=g if x else w, k=.02) for x in (-.05, 0, .05)]
    def extra(c):
        b = c.p["beak"]; h = c.hc + Vector((0, -.105, -.018)); c.movers["_beakU"].matrix_basis = Matrix.Translation(h) @ m4(rot(x=-14 * b)); c.movers["_beakL"].matrix_basis = Matrix.Translation(h) @ m4(rot(x=30 * b))
        for q, S in ((1, "L"), (-1, "R")):
            k = c.p["arm" + S]; k = k if k[0] == "ang" else ang(); o_ = c.movers["_wing" + S]; o_.parent = c.root; o_.matrix_basis = m4(c.Rc, c.mid + c.Rc @ np.array([q * .108, -.02, .035])) @ m4(rot(y=-q * (k[2] + 2)) @ rot(x=-k[1])); o_.scale = tuple(v * (1 + min(k[2], 90) / 260) for v in (1, 1, 1))
    eyes = [dict(n="_eye" + SS, S=SS, pos=(q * .066, -.078, .036), rad=(.050, .040, .056), yaw=q * 26, side=q, col=IRIS["amber"], brow=1, bin=.006, bw=(.028, .0095, .054), bh=.007, lash=.05) for q, SS in ((1, "L"), (-1, "R"))]
    sp = dict(name="gull", head=head, hc=(0, -.02, .10), mouth=-.30, lid="F1C9A0", eyes=eyes, movers=lambda: [("_beakU", beakU, gloss("gloss")), ("_beakL", beakL, gloss("gloss")), ("_wingL", wing(1), skin("feather", fur=.5)), ("_wingR", wing(-1), skin("feather", fur=.5))], extrafn=extra, cloth=dict(fur=skin("feather", fur=.5), leg=gloss("gloss")), body=body, bvox=.0085, hipz=.19, torso=.20, neck=.05, shw=.09, shd=.03, hipw=.05, ank=.014, arm=(.1, .1), leg=(.095, .095), browcol="3A4354", vox=.007)
    c = Char("GULL", sp); [setattr(o, "hide_render", True) for o in (c.bag, c.tU, c.tL, c.tongue)]; c.do_mouth = lambda: None; return c

ALL = dict(you=you, lion=lion, rabbit=rabbit, gull=gull, kid=kid, friend_a=friend_a, friend_b=friend_b, friend_c=friend_c, barber=barber)
