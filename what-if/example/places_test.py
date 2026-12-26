"""Every place with its cast at its most important moment. One second = one picture:
0 savanna, the first frame   1 bench by the sea   2 classroom   3 hide-and-seek   4 bedroom, "the other two"   5 barber, "the other ones"   6 the rabbit
7 bedroom, "right on your eyes"   8 savanna, the lion ties his napkin
10-16 the seven sets empty and wide, in the same order"""
import bpy, math, numpy as np, kit, cast, places, sculpt
from mathutils import Matrix, Vector
from cast import ang, to
P, C, X = {}, {}, {}
def setup(w, h):
    global cam
    kit.reset(w, h, 48); sculpt.reset_cache(); sculpt.grade(); P.clear(); C.clear(); X.clear(); cam = kit.camera(40)
def place(nm):
    if nm not in P: P[nm] = places.ALL[nm]()
    places.only(P[nm], P.values()); return P[nm]
def act(nm):
    if nm not in C: C[nm] = cast.ALL[nm]()
    c = C[nm]; c.p = dict(cast.BASE); c.show(True); return c
def lens(p, t, mm, f=None, focus=None):
    kit.aim(cam, p, t); cam.data.lens = mm; cam.data.dof.use_dof = bool(f)
    if f: cam.data.dof.aperture_fstop = f; cam.data.dof.focus_distance = (Vector(focus) - Vector(p)).length
def napkin(c):
    """a checked napkin round the lion's neck"""
    if "nap" not in X:
        from sculpt import hx, tube, bez, box, ell, solid
        m, n = kit.mat("napkin"); ck = n("TexChecker", Vector=n("TexCoord").outputs["Object"], Scale=24., Color1=(*hx("FFFAF0"), 1), Color2=(*hx("E03A34"), 1)); sculpt.out(n, n("BsdfPrincipled", Base_Color=ck.outputs[0], Roughness=.85, Sheen_Weight=.4).outputs[0]); sculpt.COLL[0] = c.coll; e = sculpt.empty("napkin", c.chestE); u = np.linspace(-1, 1, 40); v = np.linspace(0, 1, 40); U, V = np.meshgrid(u, v); w = .165 * (1 - V ** 1.25) + .004
        o = kit.mesh_grid("nap", U * w, -.115 - .055 * np.sin(np.clip(V * 1.5, 0, 1) * 1.57) + .10 * (U * w / .165) ** 2 - .006 * np.sin(U * 9) * V, .012 - V * .245, m); bpy.context.scene.collection.objects.unlink(o); c.coll.objects.link(o); o.parent = e; o.modifiers.new("t", "SOLIDIFY").thickness = .008; X["nap"] = e; sculpt.COLL[0] = None
    for o in X["nap"].children: o.hide_render = False
def at(t):
    for c in C.values(): c.show(False)
    if "nap" in X:
        for o in X["nap"].children: o.hide_render = True
    k = int(round(t))
    if k >= 10: return wide(k - 10)
    [savanna, seaside, classroom, garden, bedroom, barber, meadow, bedroom2, savanna2][k]()
def wide(i):
    """the empty sets, one step back"""
    place(list(places.ALL)[i]); lens(*[((0, -5.5, 1.9), (0, 3, 1.5), 26), ((-1.2, -3.4, 1.9), (.6, 3, .9), 26), ((2.6, -3.9, 2.0), (-.3, 1.0, 1.2), 24), ((.4, -5.6, 1.9), (0, 3, 1.7), 26), ((1.7, -2.7, 2.1), (-.5, 1.6, 1.0), 24), ((1.6, -4.1, 1.9), (-.3, 1, 1.2), 24), ((.2, -4.6, 1.7), (0, 3, 1.1), 26)][i])

def savanna():
    place("savanna"); y, l = act("you"), act("lion"); eye = Vector((.62, -.30, 1.08))
    y.set(root=(-.52, 0, 0), turn=172, head=(6, 2, 0), armL=ang(-8, 16, 30), armR=ang(4, 20, 40), handL="open", handR="open", mouth="closed", blids=(1.32, 1.28), bbrow=(.9, -12, .7), bpupil=.30, blook_at=eye, bpop=1.04)
    l.set(root=(1.16, .42, .62), turn=-76, tilt=(34, 0), lean=(6, 0, 0), head=(50, 26, 8), headoff=(0, -.02, .02), armL=ang(62, 44, 6), armR=ang(92, 30, 6), wristL=(45, 0, 0), wristR=(45, 0, 0), legL=ang(-30, 6, 40), legR=ang(62, 8, 92), tail=(80, 60, 10), mouth={"small": .55, "sad": .45}, brow=(1.3, -26, .3), lids=(1.35, 1.25), slant=-8, look_at=(-.3, -.9, 1.35), pupil=.24, ears=(-10, 26), mane=.2)
    lens((.16, -2.95, 1.02), (.20, 0, 1.08), 34, 3.2, (-.3, -.35, 1.3))

def seaside():
    place("seaside").o["fries"].location = (.50, .36, .625); y, g = act("you"), act("gull"); y.set(root=(-.10, .42, 0), turn=180, hip=(0, -.02, -.055), legL=to((.10, -.42, .054)), legR=to((-.10, -.38, .054)), lean=(4, 0, 0), armL=ang(35, 14, 60), armR=to((-.50, .02, .74), (-.6, .1, -.8)), wristR=(0, 0, 60), handR="open", handL="relax", head=(-6, 0, 0), mouth="smile", blids=(.86, .9), bslant=16, bbrow=(-.4, 20, .2), bpupil=.36, blook_at=(.98, -.55, 1.05))
    g.set(root=(1.02, .13, .755), turn=-84, scale=1.0, lean=(24, 0, 0), head=(26, -8, -8), beak=.75, armL=ang(0, 42, 0), armR=ang(0, 30, 0), lids=(1.3, 1.2), brow=(1, -18, .4), pupil=.30, look=(16, -4), legL=to((.045, .0, .014)), legR=to((-.045, .0, .014)))
    lens((.95, -2.05, 1.42), (.32, .45, .97), 36, 4., (.1, .1, 1.2))

def classroom():
    place("classroom"); y, k = act("you"), act("kid"); sit = dict(hip=(0, .02, -.055))
    y.set(root=(-.42, -.05, 0), turn=-90, **sit, legL=to((.11, -.30, .054)), legR=to((-.11, -.26, .054)), lean=(12, 0, 0), armL=to((.20, -.44, .72)), armR=to((-.12, -.46, .72)), handR="fist", head=(-26, 2, 4), mouth="smile", look=(0, -10), blids=(1.0, 1.05), bbrow=(.3, 6, .6), bpupil=.40, blook_at=(.60, -.10, .69))
    k.set(root=(1.28, -.05, 0), turn=-90, hip=(0, .02, .02), legL=to((.11, -.30, .13)), legR=to((-.11, -.26, .13)), lean=(18, 0, 0), armL=to((.26, -.62, .85)), armR=to((-.16, -.60, .85)), handR="fist", head=(30, -10, -8), mouth={"small": .5, "smile": .5}, look=(-6, -22), brow=(.2, 8, .3), lids=(.95, .95))
    lens((1.06, -2.95, 1.60), (.24, .05, 1.02), 35, 5., (.2, -.1, 1.1))

def garden():
    place("garden"); y, a, b, c = act("you"), act("friend_a"), act("friend_b"), act("friend_c")
    y.set(root=(-.70, .40, 0), turn=180, lean=(10, 0, 0), head=(0, -4, 0), armL=to((.40, -.20, 1.10), (.8, .3, -.9)), armR=to((-.40, -.20, 1.10), (-.8, .3, -.9)), handL="open", handR="open", mouth="small", lids=(0, 0), blids=(1.2, 1.15), bbrow=(.6, -4, .8), bpupil=.40, blook_at=(.95, .1, .9))
    b.set(root=(.82, .62, 0), turn=62, lean=(14, 0, 0), hip=(0, 0, -.03), legL=to((.07, -.25, .16)), legR=to((-.07, .20, .10)), footR=(-35, 5), footL=(18, 5), armL=ang(60, 10, 95), armR=ang(-35, 14, 80), handL="open", handR="open", head=(-52, 0, 6), mouth="grin", brow=(.9, -8, .7), look=(-12, 0), lids=(1.2, 1.1))
    a.set(root=(1.98, 2.18, 0), turn=-12, head=(-8, 0, 10), armL=ang(135, 12, 130), armR=ang(20, 10, 30), handL="point", mouth="ooh", brow=(.8, -4, .6), look=(-14, -4), lids=(1.1, 1.05), hip=(0, 0, -.05))
    c.set(root=(-2.17, 1.42, 0), turn=14, hip=(0, 0, -.06), head=(6, 0, -8), armL=to((.17, -.34, .98)), armR=to((-.17, -.34, .98)), mouth="grin", brow=(.6, -4, .7), look=(20, 0), lids=(1, .85), cheek=8)
    lens((.10, -3.15, 1.48), (-.05, .6, 1.02), 33, 5.6, (-.4, .4, 1.2))

def sleep_common(): p = place("bedroom"); return p
def bedroom():
    sleep_common(); y = act("you"); y.set(root=(0, .06, .70), turn=180, tilt=(90, 0), head=(0, 0, 5), headoff=(0, .16, 0), armL=ang(6, -4, 4), armR=ang(6, -4, 4), lids=(0, 0), mouth="flat", blids=(1.34, 1.28), bbrow=(.8, -10, .7), bpupil=.55, blook=(0, -13)); lens((.62, -.42, 2.72), (.22, 1.22, .80), 37, 5.6, (0, 1.4, 1.15))
def bedroom2():
    sleep_common(); y = act("you"); y.set(root=(0, .06, .74), turn=0, tilt=(-90, 0), lean=(16, 0, 0), head=(-10, -14, 0), headoff=(0, -.195, .0), armL=to((.20, -.36, .80), (1, .3, -.3)), armR=to((-.20, -.36, .80), (-1, .3, -.3)), handL="fist", handR="fist", lids=(1.35, 1.25), brow=(1.2, -22, .4), pupil=.26, mouth="wide", blids=(.95, 1.0), bslant=-10, bsquash=.6, bpop=1.22, bpupil=.26, blook=(46, -10), look=(-20, 0)); lens((-2.30, .50, 1.36), (.10, 1.36, .97), 41, 5.6, (-.3, 1.4, .95))

def barber():
    p = place("barbershop"); y, b = act("you"), act("barber"); ch = p.o["chair"]; tn = 8; ch.rotation_euler = (0, 0, math.radians(tn))
    y.set(root=(-.45, 0, .02), turn=tn, hip=(0, .02, .0), legL=to((.10, -.40, .20)), legR=to((-.10, -.38, .20)), armL=ang(20, 4, 60), armR=ang(20, 4, 60), head=(-2, 0, 0), mouth={"grimace": .75, "smile": .25}, brow=(.9, -16, .4), look=(-26, 2), lids=(1.05, 1), blids=(1.28, 1.2), bbrow=(.8, -6, .8), bpupil=.42, blook=(-7, 1))
    b.set(root=(-1.42, .12, 0), turn=30, lean=(-6, 0, 0), head=(24, 0, -6), armL=ang(34, 30, 62), armR=ang(20, 40, 118), handL="fist", handR="fist", mouth={"small": .6, "wide": .4}, brow=(1.3, -28, .4), lids=(1.35, 1.25), pupil=.26, look=(16, 0))
    for nm, S in (("scissors", "L"), ("comb", "R")): p.o[nm].matrix_basis = b.world(S) @ Matrix.Translation((0, -.02, -.09)) @ Matrix.Rotation(math.radians(-80 if S == "L" else 180), 4, "X") @ Matrix.Scale(1.5, 4)
    lens((1.62, -4.0, 1.56), (-.34, .4, 1.27), 50, 8., (-.3, 0, 1.3))

def meadow():
    place("meadow"); r = act("rabbit"); r.set(root=(.05, 0, -.02), turn=-24, armL=to((.075, -.40, .56), (.9, .1, -.4)), armR=to((-.075, -.40, .53), (-.9, .1, -.4)), legL=to((.19, -.12, .058)), legR=to((-.19, -.12, .058)), footL=(0, 14), footR=(0, 14), head=(-4, 0, 3), chew=.2, mouth={"smile": .8, "small": .2}, lids=(.80, .95), look=(0, 0), ears=(0, 4), brow=(0, -4, .3))
    if "dand" not in X:
        sculpt.COLL[0] = r.coll; e = sculpt.empty("dandelion"); m = places.leafmat("flower", None, .3, .4, .1)
        for i, (a, h) in enumerate(((-34, .23), (-4, .20), (30, .24))): o = sculpt.new("dn%d" % i, m, e); sculpt.put(o, *[np.asarray(v, "f4") if k != 1 else v for k, v in enumerate(places.flower("FFD23C", "F6A81C", 12, .040, h))]); o.rotation_euler = (0, math.radians(a), 0)
        X["dand"] = e; sculpt.COLL[0] = None
    a, b = r.world("L").translation, r.world("R").translation; X["dand"].matrix_basis = Matrix.Translation((a + b) / 2 + Vector((-.02, -.04, -.09))) @ Matrix.Rotation(math.radians(20), 4, "X"); lens((-.15, -3.2, 1.22), (.08, .4, .74), 35, 4.5, (0, -.2, .9))

def savanna2():
    place("savanna"); l, y = act("lion"), act("you"); l.set(root=(.30, -.35, 0), turn=-10, head=(-6, 2, 5), armL=to((.13, -.16, .60), (.9, .1, -.3)), armR=to((-.13, -.16, .60), (-.9, .1, -.3)), mouth={"smile": .4, "grin": .6}, lids=(.62, .74), brow=(.1, 10, .6), slant=7, cheek=6, look=(-20, 4), tail=(60, 70, 10), mane=.15); napkin(l)
    y.set(root=(-1.05, 1.5, 0), turn=176, head=(-10, 0, 0), blids=(1.35, 1.28), bbrow=(1.2, -18, .6), bpupil=.26, blook_at=(.3, -.35, .8), bpop=1.08, armL=ang(12, 10, 20), armR=ang(-12, 10, 20)); lens((.06, -2.75, .98), (-.12, 0, .92), 40, 3.2, (.25, -.55, .85))
