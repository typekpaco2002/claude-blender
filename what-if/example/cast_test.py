"""Every character from the front, the side and the back with four expressions. One second = one picture:
0 you  1 lion  2 rabbit  3 gull  4 kid  5 friend_a  6 friend_b  7 friend_c  8 barber   |  9 the whole cast in a row
10-13 YOU, the back eyes close up in four moods   14 YOU front close   15 lion face close   16 rabbit close   17 pose test: elbows and knees   18, 19 small parts close"""
import bpy, math, kit, cast, sculpt
from sculpt import hx
from cast import ang, to
ORDER = ["you", "lion", "rabbit", "gull", "kid", "friend_a", "friend_b", "friend_c", "barber"]
HEIGHT = dict(you=1.76, lion=1.22, rabbit=1.40, gull=.66, kid=1.55, friend_a=1.45, friend_b=1.55, friend_c=1.32, barber=1.86)
BACK = dict(you="F28C6A", lion="2F8F9A", rabbit="5FA86B", gull="4F86C6", kid="E8A33C", friend_a="6C63B5", friend_b="E2725B", friend_c="3F9E97", barber="B8434A")
def setup(w, h):
    global cam, S, floor, key, lights
    kit.reset(w, h, 48); sculpt.reset_cache(); sculpt.grade(); S = {}; sc = bpy.context.scene
    m, n = kit.mat("studio"); n.t.nodes.new("ShaderNodeRGB").name = "tone"; b = n("BsdfPrincipled", Roughness=.75, Specular_IOR_Level=.2); n.link(n.t.nodes["tone"].outputs[0], b.inputs[0]); sculpt.out(n, b.outputs[0]); floor = m
    import numpy as np
    x = np.linspace(-14, 14, 60); t = np.linspace(0, 1, 90); prof = np.array([(-9 + 13 * min(1, k * 1.8), 0) if k * 1.8 < 1 else (4 + 3 * math.sin((k * 1.8 - 1) / .8 * math.pi / 2), 3 - 3 * math.cos((k * 1.8 - 1) / .8 * math.pi / 2) + (0 if k < 1 else 9)) for k in t]); X, _ = np.meshgrid(x, t); kit.mesh_grid("sweep", X, np.repeat(prof[:, :1], 60, 1), np.repeat(prof[:, 1:], 60, 1), m)
    wd = bpy.data.worlds.new("studio"); sc.world = wd; wd.use_nodes = True; wd.node_tree.nodes["Background"].inputs[0].default_value = (.55, .68, 1, 1); wd.node_tree.nodes["Background"].inputs[1].default_value = .30
    def area(nm, p, t, e, size, col):
        l = bpy.data.lights.new(nm, "AREA"); l.energy, l.size, l.color = e, size, col; o = kit.link(bpy.data.objects.new(nm, l)); kit.aim(o, p, t); return o
    lights = [area("key", (-3.2, -4.2, 4.6), (0, 0, .8), 520, 1.7, (1, .90, .76)), area("rimL", (-3.6, 3.0, 3.4), (0, 0, 1), 380, 1.2, (1, .72, .46)), area("rimR", (3.8, 2.4, 3.0), (0, 0, 1), 340, 1.2, (.55, .78, 1)), area("fill", (4, -4, 1.6), (0, 0, .8), 70, 3, (.75, .85, 1))]
    cam = kit.camera(60)
def get(nm, i=0):
    if (nm, i) not in S: S[nm, i] = cast.ALL[nm](); S[nm, i].p0 = dict(S[nm, i].p)
    c = S[nm, i]; c.p = dict(c.p0); c.show(True); return c
def tone(h): floor.node_tree.nodes["tone"].outputs[0].default_value = (*hx(h), 1)
def at(t):
    for c in S.values(): c.show(False)
    k = int(round(t))
    if k < 9:
        nm = ORDER[k]; H = HEIGHT[nm]; tone(BACK[nm]); wide = nm in ("lion", "gull"); w = H * (.84 if wide else .60)
        kw = [dict(turn=-8, look=(6, 0), armL=ang(10, 14, 20), armR=ang(150, 28, 25) if nm not in ("gull",) else ang(0, 60, 0), handR="open"), dict(turn=-90, look=(0, 0), armL=ang(35, 4, 85), handL="fist", armR=ang(-15, 6, 20)), dict(turn=180, look=(0, 0), armL=ang(0, 20, 15), armR=ang(0, 20, 15)), dict(turn=32, look=(-14, 2), armL=ang(20, 30, 95), armR=ang(20, 30, 95), handL="fist", handR="fist")]
        for i, (f, a) in enumerate(zip(("happy", "sly", "scared", "angry"), kw)):
            c = get(nm, i);
            if nm == "gull": a = {**a, "beak": (.6, 0, 1, .3)[i]}; a.pop("handR", 0); a.pop("handL", 0); a["armR"] = ang(0, (55, 0, 40, 10)[i], 0); a["armL"] = ang(0, (0, 0, 40, 10)[i], 0)
            c.face(f, root=((i - 1.5) * w * 1.06, 0, 0), **a)
            if nm == "you": c.set(**(dict(blids=(1.3, 1.25), bbrow=(1, -12, .7), bpupil=.3) if i == 2 else dict(blook=(0, 0))))
        kit.aim(cam, (0, -H * (6.3 if wide else 4.6), H * .95), (0, 0, H * .50)); cam.data.lens = 58
    elif k == 9:
        tone("F0A24E"); row = [("friend_c", -3.0), ("friend_a", -2.36), ("kid", -1.68), ("lion", -.80), ("you", .20), ("barber", 1.08), ("rabbit", 1.94), ("friend_b", 2.72), ("gull", 3.3)]
        for i, (nm, x) in enumerate(row): get(nm).face(("happy", "ooh", "calm", "sly", "happy", "calm", "calm", "happy", "angry")[i], root=(x, .10 * abs(x), 0), turn=-x * 7, look=(0, 0), armL=ang(6, 10, 18), armR=ang(6, 10, 18), handL="relax", handR="relax")
        get("you").set(turn=158, look=(0, 0), blook=(-10, 0), blids=(1.2, 1.15), armL=ang(0, 12, 12)); kit.aim(cam, (.14, -10.0, 1.35), (.16, 0, .88)); cam.data.lens = 50
    elif k < 14:
        c = get("you"); tone(("2F8F9A", "7A4FA8", "E2725B", "4F86C6")[k - 10]); c.face("calm", root=(0, 0, 0), turn=(180, 205, 160, 180)[k - 10], armL=ang(), armR=ang())
        c.set(**[dict(blids=(1.15, 1.12), blook=(8, 4), bbrow=(.3, 0, .6), bpupil=.46), dict(blids=(.62, .7), bslant=6, bcheek=8, bbrow=(-.2, 10, .5), blook=(20, 0), bpupil=.4), dict(blids=(1.35, 1.3), bbrow=(1.2, -16, .7), bpupil=.26, bpop=1.08, blook=(-12, 4), bslant=0, bcheek=0), dict(blidL=(0, 0), blidR=(1.1, 1.1), bbrow=(0, 0, .5), blook=(0, 0))][k - 10]); c.set(**({} if k == 13 else dict(blidL=None, blidR=None)))
        kit.aim(cam, (.25, -2.5, 1.55), (0, 0, 1.33)); cam.data.lens = 75
    elif k == 14: tone("2F8F9A"); get("you").face("happy", root=(0, 0, 0), turn=-16, look=(8, 0)); kit.aim(cam, (0, -2.5, 1.45), (0, 0, 1.30)); cam.data.lens = 75
    elif k == 15: tone("2F8F9A"); get("lion").face("sly", root=(0, 0, 0), turn=-14, look=(12, 2)); kit.aim(cam, (0, -2.6, .95), (0, 0, .84)); cam.data.lens = 72
    elif k == 16: tone("5FA86B"); get("rabbit").face("calm", root=(0, 0, 0), turn=-30, look=(0, 0)); kit.aim(cam, (0, -3.0, 1.0), (0, 0, .86)); cam.data.lens = 66
    elif k == 17:
        tone("F0A24E"); a = get("you"); a.face("ooh", root=(-1.25, 0, 0), turn=-35, hip=(0, .05, -.24), lean=(30, 0, 0), armL=ang(70, 10, 130), armR=ang(-40, 20, 100), handL="point", handR="fist"); b = get("lion"); b.face("scared", root=(.38, 0, .30), turn=-60, tilt=(38, 0), head=(20, 34, 0), armL=ang(150, 14, 30), armR=ang(120, 10, 10), legL=ang(-50, 6, 40), legR=ang(35, 6, 100), tail=(60, 40, 0))
        d = get("kid"); d.face("sad", root=(1.35, 0, 0), turn=20, hip=(0, .1, -.34), legL=to((.1, -.12, .054)), legR=to((-.1, -.02, .054)), armL=to((.02, -.34, .86)), armR=to((-.05, -.33, .84))); kit.aim(cam, (0, -5.2, 1.3), (0, 0, .72)); cam.data.lens = 50
    else:
        tone("3F9E97")
        for i, (nm, f) in enumerate(((("kid", "happy"), ("friend_a", "sly"), ("friend_b", "ooh")), (("friend_c", "happy"), ("barber", "scared"), ("gull", "angry")))[k - 18]): c = get(nm); c.set(root=(0, 0, 0)); z = c.head_world().z; c.face(f, root=((i - 1) * .86, -.5 if nm == "gull" else 0, 1.9 - z), turn=(12, 0, -12)[i], look=(0, 0), beak=.4)
        kit.aim(cam, (0, -4.3, 1.95), (0, 0, 1.84)); cam.data.lens = 60
