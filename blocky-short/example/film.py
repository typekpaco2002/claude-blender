"""DON'T WAKE THE STREET - the film. Blender 4.5.   setup(w, h) builds everything once, at(t) poses second t, in any order.

No moment is written down as a number. w("rolled out") is the second at which these words begin, e("rolled out") the second at which they end,
and everything short (a wind-up, a blink, a settle) is counted in beats: one beat is the mean length of a word in this recording.
Every shot is a function with @shot(first moment). It lasts until the next one starts. H = the wide picture, V = the upright one."""
import bpy, math, json, re, sys, numpy as np
from pathlib import Path
from mathutils import Vector, Matrix, Euler
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit, town, people
from kit import smooth, lerp

# ===================================================================================================== time
_D = json.loads((Path(__file__).resolve().parent / "timing.json").read_text(encoding="utf-8")); LEN = _D["length"]; WORDS = _D["words"]
LINES = {q["who"]: q for q in _D["spoken_lines"]}; BEAT = sum(b - a for a, b, _ in WORDS) / len(WORDS)
_n = lambda s: re.sub(r"[^a-z0-9']", "", s.lower()); _W = [_n(q[2]) for q in WORDS]
def _find(phrase, nth):
    p = [_n(q) for q in phrase.split()]; hits = [i for i in range(len(_W) - len(p) + 1) if _W[i:i + len(p)] == p]
    if len(hits) <= nth: raise KeyError(f"not in the recording: {phrase!r} ({nth + 1}.)")
    return hits[nth], len(p)
def w(phrase, nth=0): return WORDS[_find(phrase, nth)[0]][0]
def e(phrase, nth=0): i, k = _find(phrase, nth); return WORDS[i + k - 1][1]
def bt(n): return n * BEAT
def S(t, a, n=2.0): return smooth((t - a) / bt(n))                       # 0 -> 1 from moment a on, takes n beats
def span(t, a, b): return smooth((t - a) / max(b - a, 1e-6))
def lin(t, a, b): return min(1.0, max(0.0, (t - a) / max(b - a, 1e-6)))
def hump(t, a, n=2.0): x = (t - a) / bt(n); return math.sin(math.pi * x) ** 2 if 0 < x < 1 else 0.0
def wind(t, a, n=2.0, back=.14):
    """0 -> 1 like a living thing: a small move the wrong way first, then past the goal, then it settles"""
    x = (t - a) / bt(n)
    if x < -.45: return 0.0
    if x < 0: return -back * math.sin(math.pi * .5 * smooth((x + .45) / .45))
    return 1 - (1 + back) * math.exp(-4.2 * x) * math.cos(5.6 * x)
def flip(t, beats, ph=0.0): return smooth(.5 + 2.2 * math.sin(2 * math.pi * (t / bt(beats) + ph)))   # mostly the one or the other, quick in between
def shiver(t, k=1.0): u = t / BEAT; return k * (math.sin(u * 11.3) + .6 * math.sin(u * 17.9 + 1)) / 1.6
def swing(t, beats, ph=0.0): return math.sin(2 * math.pi * (t / bt(beats) + ph))

# the breath: a whole number of breaths from the last picture to the first one, and it is held from "stopped" on
HOLD, AGAIN, HELD, BREATH = w("stopped breathing"), w("is it friday"), .30, 16
_n1 = round(HOLD / bt(BREATH) - HELD) + HELD; _n2 = _n1 + max(1, round((LEN - AGAIN) / bt(BREATH) - (1 - HELD))) + (1 - HELD)
RISE = .51   # the film begins at the top of a breath (the breath reaches the place where he stands a little later than the middle of the road), so that the road sinks at once; the last sentence leads there, so that the loop closes
def phase(t): return _phase(t) + RISE * (1 - smooth(t / w("And there's only")) + smooth((t - w("And then it")) / (LEN - w("And then it"))))
def swell(t, y=-5.2, h=.26):
    """the hump they stand on in the first and in the last picture: it breathes with the road"""
    p = (phase(t) - .012 * abs(y - 1)) % 1.0; return (y, h * (.5 - .5 * math.cos(math.pi * p / .42) if p < .42 else .5 + .5 * math.cos(math.pi * (p - .42) / .58)), 2.1)
def _phase(t):
    if t < HOLD: return _n1 * t / HOLD
    if t < AGAIN: x = (t - HOLD) / bt(1); return _n1 + .012 * math.exp(-2.2 * x) * math.sin(5 * x)
    return lerp(_n1, _n2, (t - AGAIN) / (LEN - AGAIN))
STRENGTH = 1.25

# ===================================================================================================== the set
G = {}; SHOTS = []; VERT = False; T = CAM = None
EVE = {"6.0": .9, "5.2": .7}   # everybody sleeps: two windows and the lamps, until the ball comes down the stairs
CAR0 = (2.15, -4.6, 0.0); FAR = dict(x=0, y=-45, turn=0, z=-40); TS = .78; TRUCK = dict(x=-2.05, y=-13, turn=0, scale=TS); BALL = (0.0, -3.25); R = .108; UP = (0, 0, 1)
def shot(start):
    def deco(f): SHOTS.append((start, f)); return f
    return deco
def on(): return {**{k: 1.0 for k in T.windows if k[0] != "9"}, "home": 1.0}   # "home": the two windows of Milo's own rooms, seen from the street

def linked(src, name, parent):
    o = bpy.data.objects.new(name, src.data); o.matrix_local = src.matrix_local.copy(); o.color = src.color; return kit.link(o, parent)
def props():
    B, Tm, rgb = town.B, town.T, town.rgb; P = G["props"] = {}
    b = B(); b.add(town.rbox(.52, .36, .05, .018, 3), "wood", rgb("c8553d"), Tm(0, 0, .405)); [b.add(town.rbox(.05, .05, .39, .014), "woodv", rgb("e6b655"), Tm(x * .20, y * .13, .195, ry=-x * .06)) for x in (-1, 1) for y in (-1, 1)]; b.add(town.rbox(.42, .04, .05, .01), "wood", rgb("e6b655"), Tm(0, -.13, .17)); P["stool"] = b.obj("stool")
    for who in ("milo", "grandpa"):
        b = B(); n = 6
        for i in range(n): b.add(town.lathe([(.098 * (1 - i / n) + .001, .25 * i / n), (.098 * (1 - (i + 1) / n) + .001, .25 * (i + 1) / n)], 32), "satin", [rgb("e85b4a"), rgb("f7edd6"), rgb("f2c23a")][i % 3])
        b.add(town.ball(.030, 14), "cloth", rgb("f7edd6"), Tm(0, 0, .26)); P["hat_" + who] = b.obj("hat_" + who)
    # a proper cone, and the scoops on their own because they are going to fly
    b = B(); b.add(town.lathe([(0, -.30), (.012, -.295), (.092, 0), (.098, .012), (.090, .02), (0, .01)], 28), "satin", rgb("d9a05a")); [b.add(town.tube([(math.cos(a + g * q * 1.4) * (.012 + .082 * q), math.sin(a + g * q * 1.4) * (.012 + .082 * q), -.295 + .295 * q) for q in np.linspace(0, 1, 9)], .0035, 5), "satin", rgb("b9783a")) for a in np.linspace(0, 5.5, 8) for g in (-1, 1)]; P["cone"] = b.obj("cone")
    for i, c in enumerate(("ef8fa6", "f8ecd0")):
        b = B(); b.add(town.ball(.115, 28), "satin", rgb(c)); [b.add(town.ball(.028, 10), "satin", rgb(c), Tm(math.cos(a) * .100, math.sin(a) * .100, -.055)) for a in np.linspace(0, 5.9, 13)]; r = np.random.RandomState(i)
        for _ in range(26): d = r.normal(size=3); d[2] = abs(d[2]) + .2; d /= np.linalg.norm(d); b.add(town.rbox(.009, .034, .009, .004), "satin", rgb(["e85b4a", "3f9fb8", "f2c23a", "7ea35c"][r.randint(4)]), Tm(*(d * .115), rx=r.rand() * 3, rz=r.rand() * 6))
        P[f"scoop{i}"] = b.obj(f"scoop{i}")
    b = B(); town.pillow(b, Tm(0, 0, 0), .20, .27, .11, rgb("f7f3ea")); P["lost"] = b.obj("lost_pillow")
    # a pot and a wooden spoon, for somebody who has no bell. The pot looks along +y
    b = B(); b.add(town.lathe([(0, 0), (.13, 0), (.145, .015), (.150, .15), (.158, .155), (.158, .165), (.143, .165), (.138, .02), (0, .012)], 36), "satin", rgb("3f9fb8"), Tm(0, 0, 0, rx=-math.pi / 2)); [b.add(town.tube(town.curve([(s * .148, .11, -.04), (s * .20, .11, -.03), (s * .20, .11, .03), (s * .148, .11, .04)], 12), .010, 8), "chrome", (.8, .8, .8)) for s in (-1, 1)]; P["pot"] = b.obj("pot")
    b = B(); b.add(town.tube([(0, 0, -.05), (0, 0, .20)], .010, 10), "wood", rgb("d9a86a")); b.add(town.ball(.036, 18), "wood", rgb("d9a86a"), Tm(0, 0, .23, s=(1, .45, 1.3))); P["spoon"] = b.obj("spoon")
    # hand bells for everybody
    b = B(); b.add(town.lathe(town.curve([(0, 0), (.022, -.004), (.036, -.030), (.044, -.070), (.066, -.105), (.070, -.112), (.060, -.112), (.034, -.06), (0, -.02)], 40), 36), "brass", town.BRASSC); b.add(town.lathe([(0, .115), (.016, .11), (.018, .06), (.013, .01), (0, 0)], 18), "wood", rgb("8c3f2a")); b.add(town.ball(.016, 12), "brass", town.BRASSC, Tm(0, 0, -.105))
    P["bell0"] = b.obj("handbell0"); [P.__setitem__(f"bell{i}", linked(P["bell0"], f"handbell{i}", None)) for i in range(1, 6)]
    # the big bell once more, for his hand
    h = P["bigbell"] = town.empty("bigbell"); G["bigbell"] = [linked(o, "big_" + o.name, h) for o in T.truck.bell.children]
    # a rope from the clapper over the edge of the roof, so that also a small boy can ring it
    b = B(); b.add(town.tube(rope_pts(0.0), .011, 8), "cloth", rgb("c94f6d")); b.add(town.ball(.040, 16), "satin", rgb("f2c23a")); G["rope"] = b.obj("rope", T.truck.root); G["rope_ball"] = town.ball(.040, 16)[0]
    slobber(P)
    # a scoop that fell and melted: this is the puddle, the scoop itself lies in it
    a = np.linspace(0, 2 * math.pi, 49)[:-1]; u = np.linspace(0, 1, 9)[:, None]; rr = (.21 + .035 * np.sin(a * 3 + 1) + .022 * np.sin(a * 5) + .05 * np.exp(-((a - 3.9) / .22) ** 2)) * u; b = B(); b.add(town.sheet(np.stack([rr * np.cos(a), rr * np.sin(a), .020 * np.sqrt(np.clip(1 - u ** 4, 0, 1)) + 0 * a], -1), True), "satin", rgb("ef8fa6")); P["melt"] = b.obj("melt")
    # whoever looks out when the lights come on: a head behind the glass, and the curtain that is pulled aside for it
    for i, (k, hair, skin, _) in enumerate(PEEP):
        w_ = T.win[k][2]; root = T.houses[int(k[0])].root; b = B(); hc, sk_ = tuple(q * .55 for q in rgb(hair)), tuple(q * .85 for q in rgb(skin)); b.add(town.rbox(.29, .24, .30, .10, 4), "room", sk_, Tm(0, 0, .15)); b.add(town.rbox(.32, .27, .15, .07, 4), "room", hc, Tm(0, .015, .27)); [b.add(town.ball(.022, 12), "room", (.01, .008, .008), Tm(q * .065, -.118, .14)) for q in (-1, 1)]; b.add(town.rbox(.34, .20, .30, .08, 3), "room", tuple(q * .6 for q in rgb(hair)[::-1]), Tm(0, .02, -.14)); P[f"peep{i}"] = b.obj(f"peep{i}", root)
        u, v = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 8)); b = B(); b.add(town.sheet(np.stack([u, .010 * np.sin(u * 50), (v - .5) * (w_.h + .04)], -1)), "room", tuple(q * .55 for q in rgb("e8b277"))); P[f"curt{i}"] = b.obj(f"curt{i}", root)
    # Milo's room and his stairs are real rooms, and from the street their windows looked dark. So from outside there is a lit wall with curtains right behind the glass
    for i, k in enumerate(("3.1", "3.2")):
        w_ = T.win[k][2]; h2, w2 = w_.h / 2 + .03, w_.w / 2 + .03; b = B(); u, v = np.meshgrid(np.linspace(-1, 1, 30), np.linspace(-1, 1, 24)); gl = .50 + .62 * np.exp(-((u - .25) / .75) ** 2 - ((v - .35) / .8) ** 2); P_ = np.stack([u * w2, .11 + 0 * u, v * h2], -1); vv, ff, nn = town.sheet(P_); gm = gl.ravel()[ff].mean(1)
        for lo in np.linspace(gl.min(), gl.max() - 1e-6, 12)[:-1]: st_ = (gl.max() - gl.min()) / 11; m_ = (gm >= lo) & (gm < lo + st_); m_.any() and b.add((vv, ff[m_], None), "room", tuple(q * (lo + st_ / 2) for q in (1, .80, .52)))
        for g_ in (-1, 1): u, v = np.meshgrid(np.linspace(.60, 1, 22), np.linspace(-1, 1, 6)); b.add(town.sheet(np.stack([g_ * u * w2, .085 + .012 * np.sin(u * 62), v * h2], -1)[:, ::g_]), "room", tuple(q * .62 for q in rgb("e8b04a")))
        o = P[f"home{i}"] = b.obj(f"home{i}", T.houses[3].root); o.matrix_basis = Matrix(np.asarray(w_.M).tolist()); o.visible_shadow = False
    # sprinkles for Friday
    r = np.random.RandomState(4); n = 420; b = B(); q = town.quad((-.030, -.009, 0), (.030, -.009, 0), (.030, .009, 0), (-.030, .009, 0)); cs = [rgb(c) for c in ("ef6f8f", "f2c23a", "3f9fb8", "f7edd6", "7ea35c", "e85b4a")]; m, nd = kit.mat("sprinkle"); c = nd("Attribute", attribute_name="Col").outputs["Color"]; s_ = nd("BsdfPrincipled", Base_Color=c, Roughness=.5, Emission_Strength=.55); nd.link(c, s_.inputs["Emission Color"]); nd.link(s_.outputs[0], nd("OutputMaterial").inputs[0]); town.MATS["sprinkle"] = m; [b.add(q, "sprinkle", cs[i % 6]) for i in range(n)]; P["sprinkles"] = b.obj("sprinkles"); G["spr"] = r.rand(n, 8)
    d = P["dust"] = [];
    m, nd = kit.mat("dust"); oi = nd("ObjectInfo"); fc = nd("LayerWeight", Blend=.5).outputs["Facing"]; al = nd.math("MULTIPLY", nd.math("POWER", nd.math("SUBTRACT", 1, fc), 2.0), oi.outputs["Alpha"]); x = nd("MixShader", i0=al, i1=nd("BsdfTransparent").outputs[0], i2=nd("BsdfDiffuse", Color=(.75, .66, .56, 1)).outputs[0]); nd.link(x.outputs[0], nd("OutputMaterial").inputs[0])
    for i in range(12): v, f, nn = town.ball(1.0, 20); me = town.mesh(f"dust{i}", v, [f], np.zeros(len(f)), [m]); o = kit.link(bpy.data.objects.new(f"dust{i}", me)); o.visible_shadow = False; d.append(o)

def slobber(P):
    """what number nine and Mrs. Olsen bring back from inside: something wet that hangs down in threads, and a traffic cone on the chimney"""
    B, Tm, rgb = town.B, town.T, town.rgb; m, nd = kit.mat("goo"); b_ = nd("BsdfPrincipled", Base_Color=(.70, .86, .84, 1), Roughness=.04, Coat_Weight=1.0, Coat_Roughness=.02); f = nd("LayerWeight", Blend=.45).outputs["Facing"]; x = nd("MixShader", i0=nd.math("ADD", .24, nd.math("MULTIPLY", f, .62)), i1=nd("BsdfTransparent").outputs[0], i2=b_.outputs[0]); nd.link(x.outputs[0], nd("OutputMaterial").inputs[0]); town.MATS["goo"] = m
    def thread(b, p, l, r): b.add(town.lathe([(max(0, x), z) for x, z in town.curve([(0, .03), (r * 2.0, .012), (r * 1.1, -.10 * l), (r * .42, -.35 * l), (r * .36, -l + r * 4.2), (r * 1.15, -l + r * 2.4), (r * 1.45, -l + r * 1.2), (r * .95, -l + r * .2), (0, -l)][::-1], 30).tolist()], 14), "goo", (1, 1, 1), Tm(*p))   # thick at the top, thin in the middle, a heavy round drop at the end: slobber, not icicles
    rn = np.random.RandomState(9); sp = town.SPEC[9]; W, H, up = sp["w"] / 2 + .23, sp["H"] - .22, sp["rise"] + .22; b = B()
    for s in (-1, 1):   # along both edges of the gable, over the little roof of the door and under the window boxes
        qs = [.04, .17, .36, .48, .70, .86]; P_ = [np.array((s * W * (1 - q), -.36, H + up * q - .02)) for q in qs]; [thread(b, tuple(p), l, r) for p, l, r in zip(P_, (.95, .42, 1.25, .55, .85, .40), (.062, .040, .070, .045, .058, .042))]
        for p, q, sag in ((P_[0], P_[1], .28), (P_[2], P_[3], .22), (P_[3], P_[4], .42)): b.add(town.tube(town.curve([tuple(p), tuple((p * 2 + q) / 3 - (0, 0, sag)), tuple((p + q * 2) / 3 - (0, 0, sag * .8)), tuple(q)], 18), .020, 8), "goo", (1, 1, 1))
        b.add(town.tube([(s * W * (1 - q), -.33, H + up * q + .05 + .02 * math.sin(q * 31)) for q in np.linspace(0, 1, 40)], .055 + .02 * np.sin(np.linspace(0, 40, 40)), 10), "goo", (1, 1, 1))
    for q in np.linspace(-.62, .62, 7): thread(b, (q, -.62, 2.25), rn.uniform(.18, .55), rn.uniform(.018, .030))
    for x_, z in ((-1.6, .92), (1.6, .92), (-1.15, 2.92), (1.15, 2.92)): [thread(b, (x_ + q, -.26, z), rn.uniform(.15, .5), rn.uniform(.016, .028)) for q in (-.33, -.1, .22, .36)]
    P["goo9"] = b.obj("goo9", T.houses[9].root)
    b = B(); o, w_ = rgb("f0641e"), rgb("f7f3ea"); b.add(town.rbox(.50, .50, .05, .02), "satin", o, Tm(0, 0, .025)); rr = lambda z: .185 * (1 - z / .74) + .022
    for z0, z1, c in ((.04, .20, o), (.20, .34, w_), (.34, .47, o), (.47, .57, w_), (.57, .70, o)): b.add(town.lathe([(rr(z0), z0), (rr(z1), z1)], 32), "satin", c)
    b.add(town.lathe([(rr(.70), .70), (.03, .715), (0, .715)], 32), "satin", o); [thread(b, (math.cos(a) * .20, math.sin(a) * .20, .03), .34, .02) for a in (3.6, 4.5, 5.4)]; P["tcone"] = b.obj("tcone", T.houses[9].root); P["tcone"].matrix_basis = Matrix.Translation((sp["w"] * .27, sp["d"] * .62, sp["H"] + sp["rise"] + .72)) @ Euler((.10, -.24, .3)).to_matrix().to_4x4()
    # a wet cap on her hair, threads all around, and the big one from the bun
    a, bb, c = people.SIZES["old"]["head"]; al = lambda ph: np.interp(np.abs((np.asarray(ph) + 180) % 360 - 180), [0, 40, 75, 120, 180], [43, 46, 70, 100, 112]) + 5 * np.sin(np.asarray(ph) * .21)
    def on_head(q, ph, off): q, ph = np.radians(q), np.radians(ph); return np.stack([(a + off) * np.sin(q) * np.sin(ph), -(bb + off) * np.sin(q) * np.cos(ph), (c + off) * np.cos(q)], -1)
    b = B(); ph = np.linspace(0, 360, 73)[:-1]; u = np.linspace(.02, 1, 20)[:, None]; off = .038 * np.interp(u, [0, .9, 1], [1, 1.1, .55]); b.add(town.sheet(on_head(al(ph) * u, ph[None] + 0 * u, off)[::-1], True), "goo", (1, 1, 1))
    G["drips"] = []
    for i, q in enumerate((-160, -128, -104, -86, -68, -44, -22, 6, 30, 52, 72, 90, 108, 132, 165)): p = on_head(al(q), q, .034); l = (.10, .16, .21, .15, .20, .08, .055, .075, .050, .09, .22, .14, .19, .15, .10)[i]; thread(b, tuple(p), l, .0125 if l > .10 else .0085); l > .11 and G["drips"].append((*p[:2], p[2] - l))
    b.add(town.tube(town.curve([(0, .10, .19), (-.05, .07, .27), (-.10, .02, .265), (-.135, -.02, .20), (-.14, -.03, .12)], 24), np.linspace(.030, .012, 24), 12), "goo", (1, 1, 1)); P["goohair"] = b.obj("goohair", G["cast"]["olsen"].head)
    for i in range(4): P[f"drop{i}"] = B().add(town.lathe([(0, -.012), (.009, -.007), (.010, .0), (.005, .012), (0, .024)], 14), "goo", (1, 1, 1)).obj(f"drop{i}")

PEEP = (("4.0", "4c2a17", "e2a07c", .02), ("4.3", "d8d6d0", "e6bd94", -.04), ("4.4", "241612", "7a4526", .03), ("3.0", "c8481c", "f7c9ac", -.10), ("2.3", "1b1a22", "b9794e", .02), ("1.2", "6b3a22", "d99a78", .0))   # window, hair, skin, how far from its middle
def peep(i, t, on_):
    """the curtain jerks aside, a head comes up over the sill and looks left and right"""
    k, _, _, dx = PEEP[i]; q = T.win[k][2]; M = Matrix(np.asarray(q.M).tolist()); up = wind(t, on_ + bt(1.1), 1.2, .12) if t > on_ else 0; v = .9 * S(t, on_, .35); see(f"peep{i}", f"curt{i}")
    o = G["props"][f"peep{i}"]; o.matrix_basis = M @ Matrix.Translation((dx * q.w + .02 * swing(t, 7, i * .3), .27, -q.h / 2 - .36 + .42 * up)) @ Matrix.Rotation(math.radians(24 * swing(t, 6, i * .37)), 4, "Z"); o.color = (1, .85, .65, v)
    o = G["props"][f"curt{i}"]; o.matrix_basis = M @ Matrix.Translation((-q.w / 2, .055, 0)) @ Matrix.Diagonal((q.w * lerp(1, .16 + .02 * swing(t, 2.2, i * .3), S(t, on_ + bt(.5), .8)), 1, 1, 1)); o.color = (1, .85, .65, v)

def rope_pts(pull, sway=0.0): return town.curve([(-.42, .60, 2.31), (-.60, .60, 2.20), (-.76, .60, 2.165), (-.805, .60, 2.08), (-.805 - .3 * sway, .60 + sway, 1.42 - pull)], 40)
def rope(pull=0.0, sway=0.0):
    v, f, n = town.tube(rope_pts(pull, sway), .011, 8); end = Vector(rope_pts(pull, sway)[-1]); town.move(G["rope"], np.concatenate([v, G["rope_ball"] + np.array(end)])); town.hide(G["rope"], False); bpy.context.view_layer.update(); return T.truck.root.matrix_world @ end

def setup(wd, h):
    global T, CAM, VERT, EAT, FEED, BY
    VERT = h > wd
    if VERT: EAT, FEED, BY = dict(x=.90, y=-3.9, turn=.10, scale=TS), (-1.12, -4.20), (-.55, -5.15)  # everybody stands closer together
    else: EAT, FEED, BY = dict(x=1.85, y=-3.7, turn=.10, scale=TS), (-2.62, -3.35), (-2.02, -2.35)
    sc = kit.reset(wd, h, 40); T = town.build(); CAM = kit.camera(35, 2.8, 8); sc.cycles.adaptive_threshold, sc.cycles.adaptive_min_samples = .2, 10   # a third faster than .07, and calm because the noise is the same in every frame
    G["cast"] = c = dict(milo=people.milo(), man=people.ice_cream_man(), olsen=people.mrs_olsen(), bruno=people.bruno(), ida=people.ida(), june=people.june(), park=people.mr_park(), teo=people.teo(), abbott=people.mrs_abbott())
    c["grandpa"] = people.Person("GRANDPA", "old", skin="#efb592", iris="#8a5220", hair=("sides", "#e9e6df"), top=dict(kind="shirt", cloth=("check", "#a83a34", "#5e2430", "#e8c690", dict(period=.050)), trim="#e8c690", buttons="#f3e6c4"), trousers=("plain", "#6b5a3e"), shoes="#3a2015", seed=91, face="grin", nose=1.5, dims=dict(belly=.045),
        eyes=dict(w=.038, h=.046, x=.076), brows=dict(r=.0105, z=.060, w=.034), extras=dict(shoes=1, beard=1, moustache=1.0, glasses="#6b4a2a", rim=.056, pillow_l=False, pillow_r=False))
    G["ball"] = people.bowling_ball(R); props(); P = G["props"]
    for k in ("milo", "grandpa"): P["hat_" + k].parent = c[k].head
    # light that only falls on people: a soft key, a cool rim, a warm fill
    col = bpy.data.collections.new("actors"); [col.objects.link(o) for p in c.values() for o in p.parts]; [col.objects.link(o) for o in (G["ball"], P["hat_milo"], P["hat_grandpa"], P["cone"], P["scoop0"], P["scoop1"], P["lost"], P["pot"], P["spoon"], *G["bigbell"])]
    for k in ("key", "rim", "fill", "eyes"):
        L = bpy.data.lights.new(k, "AREA"); L.shape = "DISK"; L.size = dict(key=1.3, rim=1.0, fill=2.0, eyes=1.4)[k]; o = kit.link(bpy.data.objects.new(k, L)); o.visible_camera = o.visible_glossy = False; o.light_linking.receiver_collection = col; G[k] = o
    for k in ("set", "set2"): L = bpy.data.lights.new(k, "AREA"); L.shape = "DISK"; L.size = 1.2; G[k] = o = kit.link(bpy.data.objects.new(k, L)); o.visible_camera = o.visible_glossy = False
    L = bpy.data.lights.new("carlamp", "AREA"); L.shape = "DISK"; L.size = 1.6; G["carlamp"] = o = kit.link(bpy.data.objects.new("carlamp", L)); o.visible_camera = o.visible_glossy = False; only = bpy.data.collections.new("red car"); [only.objects.link(q) for q in (T.cars[0].body, *T.cars[0].wheels)]; o.light_linking.receiver_collection = only
    SHOTS.sort(key=lambda q: q[0]); G["line_y"] = (2.1, 4.75); sc.render.film_transparent = False

# ===================================================================================================== one frame
def street(t, windows=None, lamps=1.0, truck=None, cars=None, pull=None, **k):
    """the town at second t; everything that isn't said is a quiet night"""
    town.turn("dull", 0.0); town.turn("cracks", 0.0); k = {**dict(phase=phase(t), strength=STRENGTH, look=(0, -3.2, 1)), **k}; cs = [CAR0, *town.CARS[1:]]
    for i, q in (cars or {}).items(): cs[i] = q
    T.set(windows=EVE if windows is None else windows, lamps=lamps, truck=truck or TRUCK, cars=cs, **k)
    T.moon.data.specular_factor = 1.0; hm = windows.get("home", 0) if isinstance(windows, dict) else 0
    if hm > 0: see("home0", "home1"); [setattr(G["props"][f"home{i}"], "color", (1, .80, .56, 1.15 * hm)) for i in (0, 1)]
    for q in T.cars: q.body.matrix_basis = Matrix()  # nobody squeaks on his springs unless a shot says so
    d = float(town.ss(.15, 1.0, k.get("time", 0.0)))   # Friday: clear air, deep gold
    if d > 0: T.look["mix"].inputs[2].default_value = (lerp(.06, .95, d), lerp(.10, .86, d), lerp(.205, .72, d), 1); T.look["amount"].default_value = lerp(.85, .10, d); T.sun.data.color = (1.0, .66, .34); T.sun.data.energy = 10.5 * d; T.sc.view_settings.exposure = lerp(.55, -.38, d)
    q = phase(t) * 2 * math.pi; a = math.radians(3.2 * math.sin(q) + 1.4 * math.sin(2 * q + 1)); y, z = G["line_y"]; T.line.matrix_world = Matrix.Translation((0, y, z)) @ Matrix.Rotation(a, 4, "X") @ Matrix.Translation((0, -y, -z)); town.hide(T.line, False)
def cheek(k=1.0): town.turn("dull", k)   # its right cheek without the mirror of the moon. street() switches it off again
def lean_over(o, deg, axis="Y"): p = o.matrix_world.translation.copy(); o.matrix_world = Matrix.Translation(p) @ Matrix.Rotation(math.radians(deg), 4, axis) @ Matrix.Translation(-p) @ o.matrix_world   # tips a lamp or a car round its foot, in the world
def see(*names):
    for n in names: town.hide(G["props"][n], False)
def put(name, pos, rot=(0, 0, 0), s=1.0):
    o = G["ball"] if name == "ball" else G["props"][name]; town.hide(o, False); o.matrix_world = Matrix.LocRotScale(Vector(pos), Euler(rot) if isinstance(rot, tuple) else rot, Vector((s, s, s))); return o
def cam(u, H, V=None, H2=None, V2=None, f=2.8, focus=None, roll=0.0, drop=None):
    """H = (camera, target, lens). H2 = (camera, target[, lens]) where the move ends; the same for V. The target sits a little above the middle in the upright picture"""
    if VERT:
        a = V or (H[0], H[1], H[2] * .80); b = V2 or (None if V else H2 and (*H2[:2], (H2[2] if len(H2) > 2 else H[2]) * .80)); CAM.data.shift_y = -.085 if drop is None else drop
    else: a, b = H, H2; CAM.data.shift_y = 0.0
    p, q, l = Vector(a[0]), Vector(a[1]), a[2]
    if b: p, q, l = p.lerp(Vector(b[0]), u), q.lerp(Vector(b[1]), u), lerp(l, b[2] if len(b) > 2 else l, u)
    if abs(p.x) < 4.4: p.z = max(p.z, T.height(p.x, p.y) + .20)   # the road may breathe up to the lens but never over it
    kit.aim(CAM, p, q, roll); CAM.data.lens = l; CAM.data.dof.aperture_fstop = f; CAM.data.dof.focus_distance = max(.15, (Vector(focus or q) - p).dot((q - p).normalized()))
WARM, COOL, SKIN, GOLD = (1, .62, .34), (.50, .68, 1.0), (1, .86, .74), (1, .80, .52)
def rig(at, key=1.0, rim=1.0, fill=1.0, side=1, r=2.0, eyes=0.0, kc=SKIN, rc=COOL, fc=WARM, ez=-.42):
    """light for the faces, placed around the person as the camera sees it. eyes = the glow of the street, warm and from below"""
    at = Vector(at); c = CAM.location - at; c.z = 0; c.normalize(); s = Vector((-c.y, c.x, 0)) * side
    for n, d, p, col in (("key", c * .75 + s * .75 + Vector((0, 0, .65)), 30 * key, kc), ("rim", c * -.85 - s * .55 + Vector((0, 0, .75)), 75 * rim, rc), ("fill", c * .7 - s * .9 + Vector((0, 0, .05)), 9 * fill, fc), ("eyes", Vector((0, 1.0, ez)), 60 * eyes, (1, .66, .28))):
        o = G[n]; o.location = at + d * r; o.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); o.data.energy = p * (r / 2) ** 2; o.data.color = col; town.hide(o, p <= 0)

def lamp(pos, at, energy, color=(1, .74, .48), spread=180, name="set"):
    """one more lamp for a thing that has to be seen: the sign, a car, the truck. There are two of them: "set" and "set2" """
    o = G[name]; o.data.spread = math.radians(spread); o.location = pos; o.rotation_euler = (Vector(pos) - Vector(at)).to_track_quat("Z", "Y").to_euler(); o.data.energy = energy; o.data.color = color; town.hide(o, False)

def feet(p, x, y, turn, ground=None):
    g = ground or T.height; d = dict(pos=(x, y, g(x, y)), turn=turn)
    for s in "lr": q = p.stand(s, (x, y, 0), turn); q["at"] = (q["at"][0], q["at"][1], g(q["at"][0], q["at"][1])); d["foot_" + s] = q
    return d
def who(name, t, *mods, at=None, turn=0.0, ground=None, **kw):
    """a person on the ground, breathing and blinking, plus whatever the shot adds"""
    p = G["cast"][name]; q = [p.idle(t)] + ([feet(p, *at, turn, ground)] if at else []) + [m for m in mods if m]; p.show(True); p.set(*q, **kw); return p
def toward(a, b): return math.degrees(math.atan2(b[0] - a[0], -(b[1] - a[1])))
def hand(x, y, z, f=UP, p=(0, -1, 0), space="chest", pole=None, **k): return {**dict(at=(x, y, z), f=f, p=p, space=space), **({"pole": pole} if pole else {}), **k}
def both(fn): return {"hand_l": fn(1), "hand_r": fn(-1)}
def grip(p, turn, pos, r=R, wide=.74, under=.45):
    """both hands around a ball at a point of the world"""
    a = math.radians(turn); X = np.array([math.cos(a), math.sin(a), 0]); F = np.array([math.sin(a), -math.cos(a), 0]); Z = np.array([0, 0, 1.0]); o = {}
    for sd, x in ((1, "l"), (-1, "r")): u = sd * wide * X - .30 * F - under * Z; u = u / np.linalg.norm(u); o["hand_" + x] = dict(at=tuple(np.array(pos) + u * (r + .0175 * p.d["hand"])), space="world", f=tuple(-sd * .45 * X + .85 * F), p=tuple(-u), pole=(sd * .9, .4, -.45)); o["fingers_" + x] = (.17, .19, .05)
    return o
def mixhand(a, b, k): return {**b, "at": tuple(lerp(p, q, k) for p, q in zip(a["at"], b["at"])), "f": tuple(lerp(p, q, k) for p, q in zip(a["f"], b["f"])), "p": tuple(lerp(p, q, k) for p, q in zip(a["p"], b["p"]))}
def hips(): return {**both(lambda s: hand(s * .165, -.045, .075, (-s * .75, -.45, -.45), (-s * .5, .3, .8), pole=(s, .35, .1))), "fingers_l": "relax", "fingers_r": "relax"}
def cheeks(k=1.0): return {**both(lambda s: hand(s * .186, -.075, -.075 - .22 * (1 - k), (-s * .12, 0, 1), (-s, .25, 0), "head", pole=(s, -.2, -.9))), "fingers_l": "open", "fingers_r": "open"}
def shrug(k, big=1.0): return {**both(lambda s: hand(s * lerp(.21, .31, k) * big, -.17 * big, lerp(-.02, .17, k) * big, (s * .75, -.55, .25), (0, -.15, 1), pole=(s * .7, .5, -.9))), "fingers_l": "open", "fingers_r": "open"}
def cup(side="l"): s = 1 if side == "l" else -1; return {"hand_" + side: hand(s * .135, -.205, -.075, (-s * .10, -.10, 1), (-s * .85, .35, 0), "head", pole=(s * .9, -.1, -.8)), "fingers_" + side: (.12, .12, .1)}
def upfinger(k=1.0, side="r", x=.17, z=.31): s = 1 if side == "l" else -1; return {"hand_" + side: hand(s * x, -.20, lerp(.02, z, k), (0, -.05, 1), (0, -1, 0), pole=(s * .8, .3, -.9)), "fingers_" + side: "point"}
def cheer(t, k=1.0, ph=0.0, size=1.0): a = swing(t, 1.7, ph); return {**both(lambda s: hand(s * (.24 + .03 * a) * size, -.06, (.42 + .035 * a * s) * size * k, (s * .25, 0, 1), (0, -1, 0), pole=(s, .1, -.4))), "fingers_l": "open", "fingers_r": "open"}
def hop(t, beats=2.0, h=.10, ph=0.0):
    """jumping for joy: crouch, up, land. Returns how high, how deep and the pose of the legs"""
    x = (t / bt(beats) + ph) % 1.0; air = max(0.0, math.sin(math.pi * (x - .30) / .62)) if .30 < x < .92 else 0.0; dip = math.sin(math.pi * x / .30) if x < .30 else 0.0; return h * air, dip
def jump(p, t, x, y, turn, beats=2.0, h=.10, ph=0.0, ground=None):
    up, dip = hop(t, beats, h, ph); q = feet(p, x, y, turn, ground)
    for s in "lr": q["foot_" + s].update(lift=up, pitch=24 * min(1, up / max(h, 1e-6)))
    q["hip"] = (0, 0, -.05 * dip); q["pos"] = (q["pos"][0], q["pos"][1], q["pos"][2] + up); return q
def roll(path, d):
    """a ball that has rolled d metres along a direction"""
    a = math.atan2(path[1], path[0]); return Matrix.Rotation(a, 3, "Z").to_quaternion() @ Euler((0, d / R, 0)).to_quaternion() @ Matrix.Rotation(-a, 3, "Z").to_quaternion()
def sprinkle(t, a, box, fall=.16):
    """sprinkles in the air of Friday: box = (x0, x1, y0, y1, z0, z1)"""
    q = G["spr"]; u = (t - a) / BEAT; x0, x1, y0, y1, z0, z1 = box; H = z1 - z0; z = z1 - ((q[:, 2] * H + fall * (.7 + .6 * q[:, 3]) * u) % H); x = lerp(x0, x1, q[:, 0]) + .06 * np.sin(u * .9 + q[:, 4] * 6.3); y = lerp(y0, y1, q[:, 1]) + .06 * np.cos(u * .8 + q[:, 5] * 6.3)
    an, b = q[:, 6] * 6.3 + u * (1 + q[:, 3]), q[:, 7] * 6.3 + u * .7; X = np.stack([np.cos(an) * np.cos(b), np.sin(an) * np.cos(b), np.sin(b)], 1) * .026; Y = np.stack([-np.sin(an), np.cos(an), 0 * an], 1) * .009; c = np.stack([x, y, z], 1); town.move(G["props"]["sprinkles"], np.stack([c - X - Y, c + X - Y, c + X + Y, c - X + Y], 1).reshape(-1, 3)); see("sprinkles")
def puff(t, a, at, size=.25, n=3.0, flat=.45, thick=.5):
    """a ring of dust that comes up and is gone"""
    x = (t - a) / bt(n)
    if not 0 < x < 1: return
    for i, o in enumerate(G["props"]["dust"]): an = i * 2 * math.pi / 12 + .3 * math.sin(i * 5); d = size * (.35 + 1.25 * (1 - (1 - x) ** 3)); s = size * (.22 + .30 * x) * (1 + .3 * math.sin(i * 3)); town.hide(o, False); o.matrix_world = Matrix.LocRotScale(Vector(at) + Vector((math.cos(an) * d, math.sin(an) * d, size * flat * x + .3 * s)), None, Vector((s, s, s * .8))); o.color = (1, 1, 1, thick * (1 - x) ** 1.4)

def at(t):
    t = min(max(t, 0.0), LEN); i = max(k for k, q in enumerate(SHOTS) if t >= q[0] - 1e-6 or k == 0); a, f = SHOTS[i]; b = SHOTS[i + 1][0] if i + 1 < len(SHOTS) else LEN
    for p in G["cast"].values():
        if getattr(p, "visible", True): p.show(False)
    town.hide(G["ball"], True); town.hide(G["set"], True); town.hide(G["set2"], True); town.hide(G["carlamp"], True); town.hide(G["rope"], True); [town.hide(o, True) for o in G["bigbell"]]
    for k, o in G["props"].items(): [town.hide(q, True) for q in (o if isinstance(o, list) else [o])]
    T.skin.phase, T.skin.strength, T.skin.c = phase(t), STRENGTH, dict(town.MOOD["asleep"])   # the road is right even before a shot has posed it: no frame depends on the one before
    town.hide(T.line, False); [town.hide(o, False) for o in T.truck.bell.children]; f(t, lin(t, a, b), a, b)

# ===================================================================================================== interiors
FLOOR = 2.556
def I(x, y, z=0.0): return tuple(T.room(x, y, FLOOR + z))
def inside(name, t, *mods, at=(0, 0), turn=0.0, up=0.0, **kw): q = T.room(at[0], at[1], 0); return who(name, t, *mods, at=(q.x, q.y), turn=turn + 90, ground=lambda x, y: FLOOR + up, **kw)
ROOM = {"3.1": 1, "3.2": 1}

# ===================================================================================================== THE FILM
# ----------------------------------------------------------------------------- 1  the town
OPEN_H = ((-1.15, -8.5, .74), (.95, -1.0, 1.42), 32); OPEN_V, OPEN_DROP = ((1.10, -8.35, .78), (1.12, -4.0, .80), 28.5), .15  # upright he is half as high as the picture and stands low in it
def hush_spot(): return (.69, -6.3) if VERT else (-.52, -5.0)
def first_picture(t, k=1.0, face="whisper"):
    """Milo on the road with a finger on his lips. t is counted so that the end of the film and its beginning are the same moment"""
    x, y = hush_spot(); p = G["cast"]["milo"]; a = toward((x, y), (OPEN_V if VERT else OPEN_H)[0]); who("milo", t, p.shh("r", k), at=(x, y), turn=a, face=face, look=(0, .05), head_tilt=4)
@shot(min(0, w("In this town")))
def s_asleep(t, u, a, b):
    street(t, face=dict(lump=swell(t))); first_picture(t); m = .45 * span(t, e("asleep"), b + bt(2)); H, V = OPEN_H, OPEN_V
    cam(m, H, V, H2=((-1.02, -7.75, .60), (.90, -1.0, 1.24)), V2=((1.08, -8.25, .74), (1.11, -4.0, .76)), f=2.8, focus=(*hush_spot(), .9), drop=lerp(OPEN_DROP, .11, m)); rig((*hush_spot(), .95), key=1.0, rim=1.4, fill=1.5, side=-1); car_light()
def car_light(k=1.0): lamp((.2, -8.6, 2.9), (2.2, -4.9, .6), 62 * k, (1, .74, .48), 180, "carlamp")   # only the car gets this light. It is the thing that shows the breath, in the first picture and in the last one
@shot(w("If you stand"))
def s_still(t, u, a, b):
    street(t); x, y = -.52, -5.0; st = S(t, w("stand really"), 1.6); f = people.Faces([(a, "calm"), (w("stand really"), "careful", bt(1.2)), (w("still"), dict(people.MOODS["surprised"], mw=.014, mu=.002, md=.002, bh=.7), bt(1))])(t)
    look = (0, 0) if t < w("still") else (.85 * swing(t - w("still"), 5.2) * (1 - S(t, e("still"), 1)), -.75 * S(t, e("still"), 1))
    q = {**both(lambda s: hand(s * lerp(.20, .235, st), -.05, lerp(-.05, .02, st), (s * .7, -.35, -.10), (0, 0, -1), pole=(s, .2, .2))), "fingers_l": "open", "fingers_r": "open"} if st > 0 else None
    who("milo", t, q, at=(x, y), turn=-9, face=f, look=look, blink=0 if t > w("stand really") else people.blinks(t), breath=2.2 * wind(t, w("stand really"), 2.4), hip=(0, 0, .010 * st), head_nod=-3 * st, head_tilt=0, side=0, head_turn=0)
    c = .6 * T.height(x, y); cam(u, ((-.85, -7.25, .92 + c), (-.46, -5.0, .78 + c), 43), ((-.80, -7.25, .90 + c), (-.50, -5.0, .74 + c), 44), H2=((-.80, -6.90, .92 + c), (-.47, -5.0, .81 + c)), V2=((-.77, -6.9, .92 + c), (-.50, -5.0, .78 + c))); rig((x, y, .95), key=.6, side=-1)
@shot(w("you can feel"))
def s_feel(t, u, a, b):
    street(t); x, y = -.25, -3.7; k = wind(t, a + bt(.4), 2.2, .08); hx, hy = x + .30, y - .10; g = T.height(hx, hy); f = ("careful", dict(people.MOODS["awe"], o=.0, arc=-1, ms=.8), S(t, w("breathe"), 1.4))
    h = dict(at=(lerp(x + .16, hx, k), hy, g + .020 + .22 * (1 - k)), f=(1, -.12, -.10), p=(0, 0, -1), space="world", pole=(.3, .4, .2))
    who("milo", t, dict(hand_r=h, fingers_r="open", hand_l=hand(.13, -.12, .05, (-.5, -.8, -.2), (0, .3, -1), "body", pole=(1, .3, .2))), at=(x, y), turn=78, face=f, hip=(0, .05 * k, -.262 * k), lean=68 * k, side=-7 * k, head_nod=-34 * k, look=(0, -.5))
    cam(u, ((.70, -6.45, .74), (.62, -3.4, .62), 35), ((.50, -6.1, .62), (.05, -3.6, .92), 41), H2=((.56, -6.25, .72), (.56, -3.4, .64)), V2=((.44, -5.9, .62), (.05, -3.6, .92)), f=3.2, focus=(x, y, .5)); rig((x, y, .6), key=.6, rim=1.4); lamp((.6, -8.2, 2.6), (2.1, -4.6, .5), 60)

# ----------------------------------------------------------------------------- 2  the rule
@shot(w("And there's only"))
def s_rule(t, u, a, b):
    street(t); x, y = 3.35, -8.72; one = wind(t, w("only one"), 2); k = S(t, a, 2.4); f = people.Faces([(a, "calm"), (w("only one"), dict(people.MOODS["cross"], ms=-.1, bh=-.1), bt(1.4))])(t); z = T.height(4, -8.3)
    q = upfinger(one, "r", .20, .34); who("milo", t, q, at=(x, y), turn=8, face=f, side=9 * (1 - k), head_tilt=-10 * (1 - k) - 5 * hump(t, w("rule"), 3), head_nod=7 * hump(t, w("rule"), 2), look_at=None if t > w("only one") - bt(1) else (4, -8.4, z + 1.6), look=(0, 0), hip=(-.05 * (1 - k), 0, -.02 * hump(t, w("one"), 2)))
    cam(u, ((3.35, -11.0, 1.05), (3.72, -8.4, 1.24), 38), ((3.55, -11.7, 1.05), (3.72, -8.4, 1.22), 40), H2=((3.42, -10.65, 1.08), (3.72, -8.4, 1.25)), V2=((3.60, -11.3, 1.08), (3.72, -8.4, 1.24)), f=3.2, focus=(x, y, 1)); rig((3.5, y, 1.1), key=.75, side=-1); lamp((2.7, -10.6, 2.9), (4.0, -8.35, 1.6), 75)
@shot(w("don't wake"))
def s_dont(t, u, a, b):
    """from above, and only from up here: two covers, a row of stripes. It is a face. He tiptoes over its nose"""
    street(t); town.hide(T.line, True); p = G["cast"]["milo"]; t1 = w("it up") + bt(.6); path = [(-1.75, 1.95), (.10, 2.10)]; q = p.tiptoe(t, a - bt(5), t1, path, ground=T.height); k = S(t, w("it up") - bt(.2), 1.6)
    m = [q, feet(p, *path[1], lerp(q["turn"], 0, k)) if t > t1 + bt(9) else None, p.shh("r", k) if k > 0 else None]; who("milo", t, *m, face=("careful", "whisper", k), head_nod=lerp(8, -34, k), head_turn=lerp(0, -58, k), look=(0, lerp(-.5, .4, k)))
    cam(u, ((0, -1.5, 6.2), (0, 2.1, 0), 26), ((0, -2.0, 6.6), (0, 2.0, 0), 28), H2=((0, -1.1, 5.4), (0, 2.15, 0)), V2=((0, -1.5, 5.9), (0, 2.05, 0)), f=8); rig((0, 2, 1), key=.9, rim=1.2, r=2.4); lamp((0, -3.5, 6.5), (0, 1.5, 0), 260, (.62, .76, 1.0))

# ----------------------------------------------------------------------------- 3  pillows and cars
PARADE = (("bruno", -.15, 0.0), ("june", .62, -.42), ("ida", -1.10, -.10), ("abbott", 1.35, .15), ("park", -2.0, .10), ("teo", 2.25, -.12))
def parade(t):
    a, b = w("So everybody"), w("Nobody drives")
    for i, (n, x, y) in enumerate(PARADE): p = G["cast"][n]; L = 4.6 * p.leg; q = p.tiptoe(t, a - bt(3 + .5 * i), b + bt(3 + .4 * i), [(x - L * .55, y - 1.9), (x + L * .45, y - 1.9)], ground=T.height); who(n, t, q, face="sleepy" if n == "teo" else ("careful", "smile", .3 if n != "june" else .8), head_turn=16 * swing(t, 13, i * .21), look=(0, -.35 + .3 * swing(t, 9, i * .3)))
@shot(w("So everybody"))
def s_parade(t, u, a, b):
    """first the whole parade, then the lens goes down to where the joke is"""
    street(t); parade(t); m = span(t, w("wears pillows") - bt(.5), w("on their feet") + bt(.4)); z = T.height(.4, -2.4); d = .35 * u
    cam(m, ((.0 + d, -7.1, 1.05), (.15 + d, -1.8, .92), 34), ((.1 + d, -5.3, .95), (.15 + d, -1.8, 1.22), 26), H2=((.25 + d, -4.0, z + .17), (.35 + d, -2.2, z + .17), 33), V2=((.20 + d, -4.05, z + .20), (.35 + d, -2.2, z + .22), 33), f=3.6, focus=(.3, -2.2, .5)); rig((.3, -2.2, lerp(.9, .35, m)), key=1.1, rim=1.3, r=lerp(3.2, 2.0, m))
REAR = 1.345
def pushers(t):
    """the yellow car comes down the road; nobody sits in it, two people push"""
    a, b = w("Nobody drives"), w("And when the"); p = G["cast"]["bruno"]; q = p.push(t, a - bt(4), b + bt(4), [(.02, 5.3), (.02, 1.5)], ground=T.height); reach = .33 * p.d["th"] / .315; y = q["pos"][1] - reach - .03; return y, q
def push_car(t): y, q = pushers(t); return (-.30, y - REAR, math.pi)
def pushing(t):
    y, q = pushers(t)
    for n, dx in (("bruno", -.62), ("ida", .02)):
        p = G["cast"][n]; m = dict(q) if n == "bruno" else p.push(t, w("Nobody drives") - bt(4), w("And when the") + bt(4), [(.02, 5.16), (.02, 1.36)], ground=T.height); f = {}
        for k in ("foot_l", "foot_r"): at = m[k]["at"]; f[k] = {**m[k], "at": (at[0] + dx - .02, at[1], T.height(at[0] + dx - .02, at[1]))}
        m.update(f, pos=(dx, m["pos"][1], T.height(dx, m["pos"][1]))); h = T.cars[2].root.matrix_world; s0 = .34 if n == "bruno" else .02
        for i, x in enumerate("rl"): v = h @ Vector((-(-(s0 if n == "bruno" else 0) + (.05 if n == "bruno" else .10) + i * .19), -REAR + .012, .60)); m["hand_" + x] = dict(at=tuple(v), space="world", f=(0, -.25, 1), p=(0, -1, -.1), pole=((1 if x == "l" else -1) * .8, .2, -.6)); m["fingers_" + x] = "open"
        who(n, t, m, face=("shut_tight", "careful", flip(t, 9)) if n == "bruno" else ("careful", "grin", .5 + .5 * swing(t, 6)), blink=0)
@shot(w("Nobody drives"))
def s_nobody(t, u, a, b):
    street(t, cars={2: push_car(t)}); pushing(t); x, y, _ = push_car(t); z = T.height(x, y - 2)
    p = G["cast"]["june"]; who("june", t, both(lambda s: hand(s * .15, -.20, .28 + .05 * swing(t, 2.2), (0, -.2, 1), (0, 1, 0), pole=(s, .2, -.6))), at=(1.35, y - 1.9), turn=150, face="grin", fingers_l="open", fingers_r="open", look_at=(x, y, .8))
    cam(u, ((-1.35, y - 4.1, .92), (-.05, y, .72), 38), ((-.95, y - 4.7, .95), (.02, y, .72), 31), H2=((-1.05, y - 3.9, .92), (-.05, y, .74)), V2=((-.7, y - 4.5, .95), (.02, y, .74)), f=3.5, focus=(x, y - 1, .7)); rig((x + .3, y, 1), key=1.0, r=2.6, side=-1); lamp((-2.2, y - 3.6, 2.8), (x, y - 1, .7), 95)
@shot(w("we just push"))
def s_push(t, u, a, b):
    street(t, cars={2: push_car(t)}); pushing(t); x, y, _ = push_car(t); g = -1
    cam(u, ((2.75, y + 3.1, 1.15), (-.1, y + 1.0, .86), 29), ((2.2, y + 4.0, 1.1), (-.22, y + .9, .74), 30), H2=((2.75, y + 2.6, 1.1), (-.1, y + 1.0, .86)), V2=((2.3, y + 3.5, 1.1), (-.22, y + .9, .74)), f=3.5, focus=(0, y + 1.6, .8)); rig((0, y + 1.7, .9), key=1.1, rim=1.2, r=2.4); lamp((2.9, y + .8, 3.0), (-.2, y, .6), 100)

# ----------------------------------------------------------------------------- 4  the ice cream man
def truck_in(t):
    a, b = w("And when the"), w("he doesn't"); q = G["cast"]["man"].walk(t, a - bt(5), b - bt(.6), [(.07, 4.6), (.07, .30)], ground=T.height); y = q["pos"][1]; return dict(x=-1.15, y=y - .25, turn=math.pi, scale=TS), q
def truck_spot(): return truck_in(w("he doesn't"))[0]
@shot(w("And when the"))
def s_man(t, u, a, b):
    tr, q = truck_in(t); street(t, truck=tr, bell=1.5 * swing(t, 3)); rope(0, .02 * swing(t, 3.3)); y = tr["y"]; k = S(t, w("man comes"), 2)
    v = T.truck.root.matrix_world @ Vector((-.985, .10, 1.165)); q.update(hand_r=dict(at=tuple(v), space="world", f=(-.25, -1, 0), p=(0, 0, -1), pole=(-.7, .6, -.4)), fingers_r="open", lean=8, side=-3)
    who("man", t, q, upfinger(k, "l", .12, .34) if k > .02 else None, face=("careful", "smile", k), head_turn=26 * k, head_tilt=6 * k, head_nod=-4, look=(.3 * k, 0))
    cam(u, ((2.35, y - 3.7, 1.15), (-.62, y - .15, 1.05), 33), ((1.35, y - 4.3, .92), (-.58, y, 1.36), 34), H2=((2.15, y - 3.3, 1.10), (-.62, y - .15, 1.06)), V2=((1.25, y - 3.9, .92), (-.55, y, 1.34)), f=4, focus=(-.3, y, 1)); rig((-.1, y, 1.2), key=.8, rim=1.2, r=2.2); lamp((2.6, y - 3.2, 3.0), (-1, y - .6, 1), 90)
def at_truck(dy=0.0): q = truck_spot(); return (q["x"] + 1.02, q["y"] - .47 + dy)
@shot(w("he doesn't"))
def s_nobell(t, u, a, b):
    tr = truck_spot(); no = w("ring his"); street(t, truck=tr, bell=3 * hump(t, a + bt(1.2), 3)); g = S(t, a - bt(1), 2.0) - S(t, no + bt(1.4), 1.8); r = rope(.10 * hump(t, a + bt(1), 2.4), .03 * (1 - g) * swing(t, 3)); x, y = at_truck(); tn = 48
    shake = 13 * swing(t, 2.6) * S(t, no - bt(1), 1) * (1 - S(t, e("bell", 0), 2)); rest = hand(.20, -.24, .30, (0, 0, 1), (0, -1, 0)); H = G["cast"]["man"]
    hr = dict(at=tuple(r + Vector((.035, -.01, .03))), f=(-.55, .15, .75), p=(-.75, .25, -.35), space="world", pole=(-.7, .3, -.7)); up = upfinger(1, "r", .20, .40)["hand_r"]; q = dict(hand_r=hr, fingers_r="grip") if g > .04 else None
    if t > no + bt(1.4): # he lets go and wags a finger instead
        k = S(t, no + bt(1.4), 1.8); H.set(H.idle(t), feet(H, x, y, tn)); ch = np.linalg.inv(H.M["chest"]); p0 = tuple((ch @ np.array([*hr["at"], 1]))[:3]); R3 = ch[:3, :3]; q = dict(hand_r=mixhand(dict(at=p0, f=tuple(R3 @ hr["f"]), p=tuple(R3 @ hr["p"])), {**up, "at": (up["at"][0] + .035 * swing(t, 2.0) * k, up["at"][1], up["at"][2])}, k), fingers_r=tuple(lerp(m, n, k) for m, n in zip((.55, .55, .35), (0, 1, .9))))
    who("man", t, q, at=(x, y), turn=tn, face=("kind", "smile", S(t, no, 2)), head_turn=-6 + shake, head_nod=-6, look_at=tuple(r) if t < no else None, look=(.1, .05))
    cam(u, ((1.75, y - 2.95, 1.42), (-.42, y + .02, 1.66), 37), ((1.45, y - 3.2, 1.35), (-.36, y, 1.50), 40), H2=((1.6, y - 2.75, 1.42), (-.42, y + .02, 1.66)), V2=((1.35, y - 2.95, 1.35), (-.36, y, 1.50)), f=3.2, focus=(x, y, 1.4)); rig((x, y, 1.45), key=.8, rim=1.2); lamp((2.2, y - 2.8, 3.0), (-1.0, y, 1.6), 55)
@shot(LINES["man"]["mouth"][0][0])
def s_whisper(t, u, a, b):
    tr = truck_spot(); street(t, truck=tr); rope(0, .02 * swing(t, 4)); x, y = at_truck(); p = G["cast"]["man"]; k = wind(t, a - bt(1), 2.2, .2); L = LINES["man"]
    who("man", t, {**p.speak(t, L)}, cup("l"), at=(x, y), turn=38, lean=11 * k, head_turn=-3, head_tilt=7 * k, head_nod=-5, brow=.5 * k, blink=0, look=(-.55 * S(t, L["end"], 1) * swing(t - L["end"], 8), 0) if t > L["end"] else (.05, .05))
    h = p.M["head"][:3, 3]; c = Vector(h); cam(u, (c + Vector((.95, -1.10, .02)), c + Vector((.02, 0, .015)), 48), (c + Vector((.92, -1.12, .02)), c + Vector((.02, 0, .0)), 50), H2=(c + Vector((.80, -.95, .02)), c + Vector((.02, 0, .015))), V2=(c + Vector((.82, -1.0, .02)), c + Vector((.02, 0, .0))), f=2.8, focus=c + Vector((.08, -.15, 0))); rig(h, key=.55, rim=1.1, fill=1.2, r=1.7)

# ----------------------------------------------------------------------------- 5  number nine
@shot(w("Nobody knows"))
def s_nobodyknows(t, u, a, b):
    street(t); y = -5.6
    # three different answers: Ida shrugs, Mr. Park looks at the one who shrugs, Mrs. Abbott has her hands on her hips and shakes her head
    k = wind(t, w("knows"), 1.8) * (1 - .8 * S(t, w("what happens") + bt(2), 2)); hp = S(t, w("what happens") + bt(1.5), 2); no = S(t, w("knows") + bt(.6), 1) * (1 - hp); pk = wind(t, w("knows") + bt(.9), 1.3)
    ANS = (("ida", -.86, 14, shrug(max(k, 0), 1.2) if k > .02 else None, dict(head_tilt=9 * k, head_turn=18 * (1 - k), hip=(0, 0, .012 * k), look=(.4 * (1 - hp), -.7 * hp))),
           ("park", .06, -6, {**both(lambda s: hand(s * .10, -.17, .06, (-s * .8, -.2, .3), (0, .4, -1)))}, dict(head_turn=-46 * pk * (1 - hp), head_tilt=-5 * pk, lean=3 * pk, look=(-.55 * pk * (1 - hp), -.7 * hp), brow=.5 * pk * (1 - hp))),
           ("abbott", .86, -12, hips(), dict(head_turn=-8 + 21 * swing(t - w("knows"), 2.3) * no, head_nod=5 * no, look=(-.2 * (1 - hp), -.7 * hp))))
    for i, (n, x, tn, arms, kw) in enumerate(ANS): f = people.Faces([(a, "calm"), (w("knows") + bt(.4 * i), ("puzzled", "awe", "cross")[i], bt(1)), (w("happens") + bt(.3 * i), "scared", bt(1.5))])(t); who(n, t, arms, at=(x, y + .1 * (i == 1)), turn=tn, face=f, **kw)
    cam(u, ((.0, -8.75, 1.15), (0, y, 1.10), 34), ((0, -10.0, 1.05), (0, y, 1.24), 34), H2=((0, -8.45, 1.15), (0, y, 1.11)), V2=((0, -9.7, 1.05), (0, y, 1.24)), f=3.2); rig((0, y, 1.2), key=.9, rim=1.2, r=2.4)
@shot(w("if the street wakes"))
def s_rattle(t, u, a, b):
    """the cover rattles, a slit of light looks out. Two pairs of pillows leave"""
    k = w("wakes up"); op = .235 * wind(t, k, 1.2, .1) * (1 - S(t, e("wakes up") + bt(.1), .8)); rt = .02 * abs(shiver(t)) * S(t, a, 2) * (1 - S(t, k, 1)); street(t, covers=max(0.0, op + rt), face=dict(up=.55, low=.8, glow=.55, pupil=.3), look=(1.2, -2, 2))
    # the bump throws first the one who stands nearer, the other one a moment later and higher. The knees give before and after, the pillows are flat when they land
    for n, x, y, t0, n_, h_, tw in (("park", 2.25, 5.75, k + bt(.30), 1.3, .15, 7), ("abbott", 1.25, 6.35, k + bt(.86), 1.6, .20, -9)):
        q = G["cast"][n]; v = (t - t0) / bt(n_); up = h_ * 4 * v * (1 - v) if 0 < v < 1 else 0.0; ld = hump(t, t0 + bt(n_) - bt(.12), 1.3); dip = hump(t, t0 - bt(.95), 1.15); m = feet(q, x, y, 0); air = min(1, up * 14)
        [m[f].update(lift=up * (1 if f[-1] == "l" else .86), pitch=(20 if f[-1] == "l" else 11) * air, load=lerp(1 + .5 * ld, 0, air)) for f in ("foot_l", "foot_r")]; m["pos"] = (*m["pos"][:2], m["pos"][2] + up)
        arms = cheeks(1) if n == "park" else {**both(lambda s: hand(s * lerp(.19, .34, air), -.06 - .10 * (1 - air), lerp(.10, .26, air), (s * .8, -.1, .5), (0, -1, 0), pole=(s, .2, -.4))), "fingers_l": "open", "fingers_r": "open"}
        who(n, t, m, arms, face=("scared", "terrified", S(t, k + (t0 - k) * .5, .8)), look=(0, -.8), side=tw * air, head_nod=8 * ld, hip=(0, 0, -.03 * S(t, a, 2) * (1 - air) - .085 * dip - .11 * ld))
    z = T.height(1.5, 2.4); cam(u, ((.62, 1.25, 1.30), (1.62, 4.5, .84), 25), ((.80, 1.25, 1.22), (1.62, 4.4, 1.12), 28), H2=((.75, 1.45, 1.25), (1.62, 4.5, .84)), V2=((.90, 1.5, 1.18), (1.62, 4.4, 1.10)), f=5, focus=(1.5, 3.8, z)); rig((1.8, 6, .8), key=.9, rim=1.2, r=2.2, eyes=0)
@shot(w("But it used"))
def s_nine(t, u, a, b):
    # one shot: nine houses. The end of the road comes up like a lip, with the fence for teeth; the house tips forward and is gulped; the lip falls shut and a lump goes down the road.
    # Then the lens goes to see what is left: only the gate and the 9
    k, g = w("now it has"), w("it has eight"); lip = S(t, w("and now it") + bt(.5), 2.2); tip = S(t, k - bt(.5), 1.8); n = 1 - lin(t, k + bt(.5), g + bt(.9)) ** 1.8; shut = g + bt(.7); fall = S(t, shut, .9); d = max(0, t - shut - bt(.7)) / bt(1); go = lin(t, shut + bt(.7), shut + bt(3.4)); down = max(0.0, 1 - n)
    lump = (13.1, 1.22 * lip * (1 + .05 * shiver(t) * tip) * (1 - fall), 1.05) if d <= 0 else (lerp(12.2, -3.0, go), .50 * math.sin(math.pi * min(1, go * 1.02 + .02)) ** .6 * (go < 1), 1.15)
    ws = {**EVE, "9.1": 1, "9.2": .9} if n > .5 else EVE; street(t, nine=min(1.0, max(0.0, n)), windows=ws, face=dict(lump=lump), jump=(0, 1.2 * shiver(t) * tip * (1 - down), 23 * tip * (1 - .40 * down), .9 * down)); puff(t, shut + bt(.3), (0, 13.4, .35), 1.3, 3.0, thick=.35)
    q = S(t, k - bt(1), 1.5) * math.exp(-max(0, t - shut) / bt(2.2)); [lean_over(T.lamps[i][0], (6.5 * swing(t, .9, i * .3) + 3 * shiver(t)) * q) for i in (2, 3, 4, 5)]
    sk = .014 * shiver(t) * q; near = span(t, g + bt(1.2), b - bt(1.2)); m = .30 * lin(t, a, k) + .70 * near; low = lerp(2.55, 1.30, near)
    cam(m, ((.45, -.2, 1.75), (sk, 15.0, low + sk), 32), ((.35, -1.0, 1.7), (sk, 15.0, low - .25 + sk), 30), H2=((.02, 8.4, 1.15), (sk, 15.0, low + sk), 34), V2=((.02, 8.7, 1.1), (sk, 15.0, low - .30 + sk), 40), f=5); rig((0, 10, 1), 0, 0, 0)
    c = lerp(0, 1, near); lamp((.6 * c, lerp(9.5, 10.6, c), lerp(5.5, 3.2, c)), (0, 14.3, lerp(2.0, .8, c)), lerp(420, 80, smooth(c * 2)), (lerp(.70, 1, c), lerp(.72, .82, c), lerp(1.0, .62, c)))

# ----------------------------------------------------------------------------- 6  Milo
def ten(k): return {**both(lambda s: hand(s * lerp(.19, .165, k), -.20, lerp(.02, .245, k), (s * .06, -.05, 1), (0, -1, 0), pole=(s * .9, .2, -.9))), "fingers_l": "open", "fingers_r": "open"}
@shot(w("I'm Milo"))
def s_milo(t, u, a, b):
    street(t, windows={**EVE, **ROOM}); p = G["cast"]["milo"]; k = wind(t, w("I'm 10") - bt(.1), 1.4); f = people.Faces([(a, "smile"), (w("I'm 10"), "grin", bt(1))])(t)
    q = ten(max(0, k)) if t > w("I'm 10") - bt(.6) else p.wave(t, "r", 1 / bt(2.6)); inside("milo", t, q, at=(.42, 1.95), turn=172, face=f, head_tilt=6 * swing(t, 9), hip=(0, 0, .012 * hump(t, w("I'm 10"), 2)))
    cam(u, (I(.10, 3.72, .98), I(.52, 1.95, .84), 33), (I(.22, 3.85, .95), I(.46, 1.95, .80), 32), H2=(I(.16, 3.55, .96), I(.50, 1.95, .86)), V2=(I(.25, 3.72, .95), I(.46, 1.95, .82)), f=2.8); rig(I(.42, 1.95, .95), key=.45, rim=.7, fill=.6, rc=WARM, r=1.4)
@shot(w("And for my birthday"))
def s_birthday(t, u, a, b):
    """a paper hat from above: birthday, without a word"""
    street(t, windows={**EVE, **ROOM}); hit = w("birthday") + bt(.1); k = lin(t, a, hit) ** 2; sq = hump(t, hit, 1.6); f = people.Faces([(a, "calm"), (hit - bt(1.4), "awe", bt(1)), (hit, "shut_tight", bt(.3)), (hit + bt(1), "laugh", bt(.8))])(t)
    p = inside("milo", t, at=(.42, 1.95), turn=172, face=f, look=(0, .8 * (1 - S(t, hit, 1))), head_nod=-9 * (1 - S(t, hit, .6)) + 6 * sq, hip=(0, 0, -.035 * sq), blink=0); h = p.M["head"]
    # it comes in from the side, in an arc, so that it never covers the face of the one who brings it
    sx = -.36 * (1 - k) ** 1.0; up_ = .10 * math.sin(math.pi * k) ** 2 + .03 * (1 - k)
    see("hat_milo"); o = G["props"]["hat_milo"]; top = .172; o.matrix_basis = Matrix.LocRotScale(Vector((sx, 0, top + up_)), Euler((-.06, .10 * k - .55 * (1 - k), 0)), Vector((1, 1, 1 - .18 * sq)))
    for L, _ in T.inlights["3.1"][1:]: L.energy *= .30   # this lamp hangs right above his bald head
    # grandpa stands behind him on the stool and lowers it with both hands
    g = G["cast"]["grandpa"]; let = S(t, hit + bt(.5), 1.4); m = (h @ np.array([sx, 0, top + up_ + .03 + .06 * let, 1]))[:3]; put("stool", I(.16, 1.50, 0), (0, 0, math.radians(90))); inside("grandpa", t, grip(g, 180 + 90, m, .075 + .07 * let, wide=.95, under=.25), at=(.16, 1.47), turn=176, up=UPON, lean=9 - 2 * let, face=("grin", "laugh", let), look_at=tuple(h[:3, 3] + (0, 0, .15)) if let < .5 else None, head_nod=10 * (1 - let), head_tilt=7 * let)
    cam(u, (I(.30, 3.72, 1.20), I(.37, 1.85, 1.16), 29), (I(.34, 3.72, 1.12), I(.38, 1.85, 1.06), 23), H2=(I(.31, 3.60, 1.20), I(.37, 1.85, 1.17)), V2=(I(.35, 3.60, 1.12), I(.38, 1.85, 1.07)), f=4); rig(I(.42, 1.85, 1.15), key=.45, rim=.6, fill=.6, rc=WARM, r=1.4)
def hats(*names):
    for n in names: see("hat_" + n); G["props"]["hat_" + n].matrix_basis = Matrix.LocRotScale(Vector((0, 0, .172 if n == "milo" else .165)), Euler((-.06, .10, 0)), Vector((1, 1, 1)))
@shot(w("my grandpa gave"))
def s_gift(t, u, a, b):
    street(t, windows={**EVE, **ROOM}); hats("milo", "grandpa"); mi, gr = G["cast"]["milo"], G["cast"]["grandpa"]; XM, XG, Y = .62, -.30, 1.98; tm, tg = -140, 122; give = w("gave me"); got = w("a bowling")   # both stand half turned to us, so that his face can be seen
    mid = np.array(I((XM + XG) / 2 + .02, Y + .20, .60)); k = wind(t, give, 1.8, .10); own = S(t, got, 1.6); drop = wind(t, got + bt(.4), 1.6, 0) * (1 - .75 * S(t, e("bowling ball"), 2)); start = np.array(I(XG + .24, Y + .17, .50)); f = people.Faces([(a, "awe"), (got + bt(.3), "terrified", bt(.6)), (e("bowling ball") - bt(.5), "laugh", bt(1))])(t)
    m0 = dict(at=(XM, Y), turn=tm, face=f, hip=(0, .02 * drop, -.125 * drop), lean=16 * drop + 6 * S(t, give, 1.5) * (1 - drop), blink=0, head_nod=-10 * (1 - own) - 15 * drop, head_turn=20 * (1 - own), look=(.45 * (1 - own), -.35)); inside("milo", t, **m0); th = mi.d["th"] * .40; home = (mi.M["chest"] @ np.array([0, -float(mi.depth(th)) - R - .012, th, 1]))[:3]
    pos = lerp(lerp(start, mid, k), home, own); reach = S(t, give - bt(1.4), 1.6); out = {**both(lambda s: hand(s * .13, -.27, .16, (0, -1, .1), (0, 0, 1))), "fingers_l": "open", "fingers_r": "open"}; near = S(t, give + bt(.2), 1.2)
    if near > .6: inside("milo", t, grip(mi, tm + 90, pos), **m0)
    elif reach > 0: inside("milo", t, out, **m0)
    kg = S(t, got + bt(.8), 1.4); q = grip(gr, tg + 90, pos, wide=.92, under=-.10) if kg < .3 else {**both(lambda s: hand(s * .10, -.16, .30, (-s * .5, -.2, .8), (-s, 0, 0))), "fingers_l": "open", "fingers_r": "open"}
    inside("grandpa", t, q, at=(XG, Y), turn=tg, face=("grin", "laugh", S(t, got + bt(1), 1.5)), lean=9 * k * (1 - own), head_nod=8); put("ball", pos, Euler((.4, 0, math.radians(10))).to_quaternion())
    cam(u, (I(.18, 3.78, .82), I(.17, 1.98, .74), 25), (I(.24, 3.74, 1.10), I(.23, 1.98, .82), 23.5), H2=(I(.24, 3.66, .80), I(.22, 1.98, .72)), V2=(I(.28, 3.62, 1.08), I(.27, 1.98, .80)), f=4); rig(I(.15, 1.98, .9), key=.45, rim=.7, fill=.6, rc=WARM, r=1.6)
@shot(w("My grandpa doesn't"))
def s_grandpa(t, u, a, b):
    """he doesn't live here: hard shoes, no pillows, and a wave as big as a tree"""
    street(t); p = G["cast"]["grandpa"]; q = p.walk(t, a - bt(6), b + bt(5), [(-.25, -.4), (-.25, -6.3)], ground=T.height); q["lean"] = -5; stomp = q["foot_l"]["lift"] + q["foot_r"]["lift"]; who("grandpa", t, q, p.wave(t, "l", 1 / bt(3), 1.3), face="laugh", head_tilt=6 * swing(t, 5), blink=0); y = q["pos"][1]
    k = w("live here")
    for i, (n, x, dy, tn) in enumerate((("park", 1.10, 1.75, -28), ("abbott", -1.45, 1.55, 30), ("june", 1.72, .85, -40))): c = G["cast"][n]; kk = wind(t, w("doesn't live") + bt(.5 * i), 1.6); who(n, t, c.shh("r" if i != 1 else "l", max(0, min(1, kk))) if kk > .02 else cheeks(1), at=(x, -4.9 + dy + .7), turn=tn, face=("terrified", "cross", S(t, w("doesn't live") + bt(.5 * i), 1.2)), look_at=(-.25, y, 1.2), lean=9 * max(0, kk), blink=0)
    cam(u, ((-.75, y - 2.75, .62), (.05, y + .3, .94), 24), ((-.45, y - 2.5, .58), (-.05, y + .3, 1.28), 21), H2=((-.70, y - 2.6, .60), (.05, y + .3, .94)), V2=((-.42, y - 2.35, .55), (-.05, y + .3, 1.27)), f=5, focus=(-.2, y, .8)); rig((0, y + .4, 1.1), key=1.0, rim=1.3, r=2.4, side=-1)

# ----------------------------------------------------------------------------- 7  the shelf
U0 = .60; LOW = 1.10
def shelf_ball(u): q = T.shelf(min(u, 1.0)); return np.array([q.x, q.y, q.z + R + .002])
STOOL = (.80, 3.42); UPON = .43
def shelving(t):
    """he lifts the ball onto the shelf, finger by finger. Used by two shots"""
    p = G["cast"]["milo"]; put("stool", I(STOOL[0], STOOL[1], 0), (0, 0, math.radians(90))); a = w("I put it"); k = S(t, a - bt(1), (w("very very") - a) / BEAT); goal = shelf_ball(U0); let = S(t, w("carefully"), 2.2)
    low = np.array(I(STOOL[0] - .01, STOOL[1] + .25, UPON + .62)); pos = lerp(low, goal, k); pos[2] += .05 * math.sin(math.pi * k); tr = .0025 * shiver(t) * (1 - S(t, w("carefully"), 1)); pos = pos + np.array([0, tr, 0]) * (1 if k < 1 else 0); g = grip(p, 90 + 180, pos, R + .055 * let, wide=.95, under=.05)
    tip = .055 * k * (1 - .5 * let); m = {}; q = T.room(*STOOL, 0); ft = feet(p, q.x, q.y, 270, lambda x, y: FLOOR + UPON); [ft[f].update(pitch=26 * k, load=.8) for f in ("foot_l", "foot_r")]
    if let > .1: g["fingers_l"] = g["fingers_r"] = "open"
    who("milo", t, ft, g, face=("careful", dict(people.MOODS["careful"], o=.95, bh=.3), .5 + .5 * swing(t, 6)), lean=13 * k - 8 * let, hip=(0, -.02 * k + .02 * let, tip), head_nod=-11 * k + 6 * let, head_turn=8 * k, blink=0, look_at=tuple(pos)); put("ball", pos, (.4, 0, 1.2)); return pos
@shot(w("I put it on"))
def s_shelf(t, u, a, b):
    street(t, windows={**EVE, **ROOM}); shelving(t); cam(u, (I(-.98, 2.75, 1.10), I(.66, 3.55, 1.08), 25), (I(-1.00, 2.75, 1.05), I(.74, 3.55, 1.02), 26), H2=(I(-.84, 2.90, 1.14), I(.66, 3.6, 1.12)), V2=(I(-.88, 2.90, 1.10), I(.74, 3.55, 1.06)), f=4); rig(I(.75, 3.3, 1.3), key=.5, rim=.6, fill=.6, rc=WARM, r=1.4)
@shot(w("very very"))
def s_careful(t, u, a, b):
    """over the shelf, straight into his face: tongue out, no breath"""
    street(t, windows={**EVE, **ROOM}); shelving(t); c = I(.80, 3.62, 1.40); cam(u, (I(-.02, 4.00, 1.42), c, 26), (I(-.05, 4.01, 1.44), I(.80, 3.70, 1.34), 27), H2=(I(.05, 3.98, 1.41), c), V2=(I(.0, 4.0, 1.43), I(.80, 3.70, 1.34)), f=5, focus=I(.74, 3.55, 1.4)); rig(I(.8, 3.50, 1.42), key=1.5, rim=.5, fill=1.6, rc=WARM, r=.62, side=-1)
@shot(w("My shelf isn't"))
def s_crooked(t, u, a, b):
    """we see it before he does"""
    street(t, windows={**EVE, **ROOM}); go = w("isn't straight"); end = b - bt(.9); x = lin(t, go, end) ** 2.1; s0, s1 = 1.95, .02; us = U0 + (LOW - U0) * x; L = 1.93 * (us - U0)
    if us < 1.0 or t < end: pos = shelf_ball(us); q = T.shelf(0); d = T.shelf(1) - T.shelf(0); pos = np.array(T.shelf(0) + d * us) + (0, 0, R + .002)
    else: v = 1.93 * (LOW - U0) * 2.1 / (end - go); dt = t - end; pos = np.array(T.shelf(0) + (T.shelf(1) - T.shelf(0)) * LOW) + (0, -v * dt, R - 4.9 * dt * dt)
    put("ball", pos, Euler((L / R, 0, 0)).to_quaternion() @ Euler((.4, 0, 1.2)).to_quaternion()); put("stool", I(1.75, 3.45, 0), (0, 0, math.radians(90)))
    see_ = w("straight") + bt(1.2); k = wind(t, see_, 1.4, .25); f = people.Faces([(a, "smile"), (w("shelf isn't"), "grin", bt(1)), (see_ - bt(.3), "puzzled", bt(.6)), (see_ + bt(.7), "terrified", bt(.6))])(t)
    p = G["cast"]["milo"]; q = hips(); inside("milo", t, q, at=(1.24, 3.05), turn=-30, face=f, head_turn=-62 * max(k, -.1), head_nod=-8 * (1 - k) - 16 * max(k, 0), twist=-14 * max(k, 0), breath=1.5 * S(t, a, 2), head_tilt=5 * swing(t, 8) * (1 - S(t, see_, 1)), look=(.95 * S(t, see_ - bt(1), .8) * -1, .1), blink=0 if t > w("isn't straight") else people.blinks(t))
    cam(u, (I(.02, 1.25, 1.02), I(.60, 3.6, 1.06), 27), (I(-.12, .62, 1.0), I(.80, 3.6, .98), 28), H2=(I(-.02, 1.35, 1.04), I(.50, 3.6, 1.08)), V2=(I(-.14, .72, 1.02), I(.74, 3.6, 1.0)), f=5, focus=I(1, 3.0, 1)); rig(I(1.2, 2.9, 1), key=.06, rim=.3, fill=.2, rc=WARM, r=1.4)

# ----------------------------------------------------------------------------- 8  boom, boom, boom
def on_stairs(t, hit, i, v=1.30, up=1.75, before=2.4):
    """the ball around the moment it hits stair i: it comes from above, it leaves a little lower"""
    q = T.step(i); d = t - hit; z = q.z + R + (up * d if d > 0 else -before * d * 1.0) - 4.9 * d * d; y = (T.step(i - 1) - T.step(i)).normalized(); y.z = 0; y.normalize(); s = v * d; put("ball", (q.x + y.x * s, q.y + y.y * s, z), roll((y.x, y.y), s * 1.2)); return math.exp(-max(0, d) / bt(.5)) * (d >= 0)
WAKE = [{"3.1": 1, "3.2": 1, "home": 1}, lambda q: q == "4.3", lambda q: q[0] == "4", lambda q: q[0] in "2468"]   # one window; the whole house; the whole other side of the street. Milo's own side stays dark until every light comes on
def lit(n, k=1.0): return {**{q: (1.0 if WAKE[n - 1](q) and n > 1 else k) for q in T.windows if WAKE[n](q)}, **WAKE[0]} if n > 1 else {"4.3": k, **WAKE[0]}
def boom(nth): return w("Boom", nth)
def boomed(nth): return max(e("Boom", nth), w("Boom", nth) + bt(1.3))   # however short he says it, the ball gets its bounce
def s_out(n):
    def f(t, u, a, b):
        k = S(t, a + bt(.25), .35); street(t, windows=lit(n, min(1, k * 1.0)), lamps=.35); j = .02 * math.exp(-(t - a) / bt(.6)) * swing(t, .5); cam(0, ((.35, -8.2 + .55 * n, 2.35), (0, 3.2, 1.75 + j), 30), ((-2.5, -4.6 - .25 * n, 1.75), (5.8, 1.55, 3.25 + j), 28), f=6); rig((0, 0, 1), 0, 0, 0)
    return f
@shot(boom(0))
def s_boom1(t, u, a, b):
    street(t, windows={**EVE, **ROOM}); k = on_stairs(t, a + bt(.18), 8); j = .035 * k * swing(t, .55); inside("milo", t, cheeks(1), at=(-1.70, 4.42), turn=0, face="terrified", lean=16, head_nod=12, look=(0, -.6), blink=0)
    cam(0, (T.room(-1.55, 2.35, 2.36), T.room(-1.70, 3.7, 2.86 + j), 24), (T.room(-1.60, 1.95, 2.10), T.room(-1.70, 3.7, 2.82 + j), 25), f=5, focus=T.step(8)); rig(I(-1.7, 4.4, 1.0), key=1.6, rim=.3, fill=1.2, r=1.0)
SHOTS.append((boomed(0),s_out(1)))
@shot(boom(1))
def s_boom2(t, u, a, b):
    street(t, windows={**EVE, **ROOM}); k = on_stairs(t, a + bt(.18), 4); j = .035 * k * swing(t, .55); c = T.step(4); cam(0, (T.room(-1.98, 3.55, 2.75), T.room(-1.66, 2.35, 1.42 + j), 26), (T.room(-1.90, 3.75, 2.85), T.room(-1.68, 2.35, 1.35 + j), 27), f=5, focus=c); rig(tuple(c), key=.5, rim=.3, r=1.4)
SHOTS.append((boomed(1),s_out(2)))
@shot(boom(2))
def s_boom3(t, u, a, b):
    street(t, windows={**EVE, **ROOM}); k = on_stairs(t, a + bt(.18), 1, 1.25, 1.9); j = .045 * k * swing(t, .55); c = T.step(1); cam(0, (T.room(-1.52, .62, .62), T.room(-1.70, 1.8, .86 + j), 22), (T.room(-1.56, .42, .60), T.room(-1.70, 1.8, .86 + j), 23), f=5, focus=c); rig(tuple(c), key=.5, rim=.3, r=1.4)
SHOTS.append((boomed(2),s_out(3)))
@shot(w("it took the stairs"))
def s_stairs(t, u, a, b):
    """out of the front door it goes; upstairs somebody has understood"""
    street(t, windows={**lit(3), **ROOM, "home": 0}, door=1.0); hits = [w("it took") - bt(1), w("took the"), w("the stairs"), w("stairs") + bt(.9), w("stairs") + bt(2.2)]; st = [6, 4, 2, 0]; pts = [T.step(i) for i in st] + [T.room(-1.72, .62, .30), T.room(-1.72, -.75, .16)]; hs = hits + [b + bt(.5)]
    i = max([k for k in range(len(hs) - 1) if t >= hs[k]], default=0); x = lin(t, hs[i], hs[i + 1]); p0, p1 = pts[i], pts[i + 1]; q = p0.lerp(p1, x); q.z += .30 * 4 * x * (1 - x) * (1 if i < 4 else .15) + R; d = (T.step(0) - T.step(5)); d.z = 0; d.normalize(); put("ball", q, roll((d.x, d.y), (i + x) * .55))
    k = wind(t, w("stairs"), 1.6, .3); inside("milo", t, cheeks(1), at=(-1.70, 4.40), turn=0, face=("terrified", "guilty", S(t, w("stairs") + bt(1), 2)), lean=10 + 8 * max(k, 0), head_nod=14, look=(0, -.7), hip=(0, 0, -.04 * max(k, 0)), blink=0)
    cam(smooth(u), (T.room(-1.90, .30, .92), T.room(-1.70, 3.2, 2.05), 23), (T.room(-1.84, .16, .90), T.room(-1.70, 3.2, 1.95), 23), H2=(T.room(-1.95, .28, .86), T.room(-1.70, 3.2, 1.90)), V2=(T.room(-1.88, .14, .86), T.room(-1.70, 3.2, 1.82)), f=5, focus=T.step(4)); rig(I(-1.7, 4.4, 1.0), key=1.6, rim=.3, fill=1.2, r=1.0)

# ----------------------------------------------------------------------------- 9  into the road
ORDER = ["1.0", "1.1", "1.2", "1.3", "3.3", "3.0", "5.1", "5.4", "5.2", "5.0", "5.3", "7.1", "7.3", "7.2", "7.0"]   # Milo's side, from the far houses to the near ones; the other side is awake already
@shot(w("Every light"))
def s_lights(t, u, a, b):
    """the street from its other end, and dark. House by house the light comes towards us, the last one on the word "on". Curtains jerk, heads come up"""
    t0, t1 = a + bt(.5), e("came"); at_ = lambda i: lerp(t0, t1, i / (len(ORDER) - 1)); ws = {**lit(3), **{q: S(t, at_(i), .35) for i, q in enumerate(ORDER)}}; street(t, windows=ws, lamps=[lerp(.30, 1.0, S(t, lerp(t0, t1, i / 5), .4)) for i in range(6)])
    for i, q in enumerate(PEEP): peep(i, t, at_(ORDER.index(q[0]) if q[0] in ORDER else 2 * i))
    cam(smooth(u), ((.25, 11.3, 1.9), (-.05, 0, 1.75), 27), ((2.5, 8.6, 1.55), (-5.8, .9, 3.75), 28), H2=((.25, 10.7, 2.5), (-.05, 0, 1.85)), V2=((2.6, 8.9, 1.7), (-5.8, 1.5, 3.70)), f=6, focus=(0, 2, 1)); rig((0, 6, 1.2), 0, 0, 0)
# one ball, one boy, one way: out of the gate, over the kerb and into the middle of the road. The ball is always in front
STEP, LOST = bt(1.0), w("I lost a") + bt(.55)   # the right foot leaves its pillow behind at the second LOST: the run is timed backwards from there
RUN = [(-6.9, -1.50), (-4.6, -1.50), (-2.9, -1.75), (-1.0, -2.75)]
def running(t): p = G["cast"]["milo"]; L = p._path(RUN)[1][-1]; t0 = LOST - 8.7 * STEP; return p.run(t, t0, t0 + 13 * STEP, RUN, step=L / 12, ground=lambda x, y: T.height(x, y) if x > -5.7 else .3)
def plant(t): q = running(t)["foot_r"]; return Vector(q["at"]), q["yaw"]
def lost(t):
    """the pillow that didn't keep up. The foot goes on, the pillow stays where it was"""
    d = (t - LOST) / bt(1)
    if d < 0: return
    p, yaw = plant(LOST - .02 * BEAT); hop_ = .05 * math.exp(-2.0 * d) * abs(math.sin(3.2 * d)); put("lost", (p.x, p.y, T.height(p.x, p.y) + .052 + hop_), (.10 * math.exp(-1.6 * d) * math.sin(5 * d), 0, math.radians(yaw) + .35 * (1 - math.exp(-1.5 * d))))
@shot(w("I ran after"))
def s_run(t, u, a, b):
    """the ball first, big and fast, and behind it the boy"""
    street(t, windows=on(), door=1.0); q = running(t); x, y, z = q["pos"]; c = ball_rest(t); d = .015 * swing(t, 1.4)
    who("milo", t, q, face="terrified", blink=0, head_nod=-14, look_at=(c.x, c.y, .2)); g = Vector((lerp(c.x, x, .42), lerp(c.y, y, .42)))
    cam(u, ((c.x + 1.55, c.y - 1.05, .36 + d), (g.x, g.y, .56 + d * .5), 25), ((c.x + 1.75, c.y - .85, .34 + d), (g.x + .1, g.y, .80 + d * .5), 25), H2=((c.x + 1.25, c.y - 1.30, .34 + d), (g.x, g.y, .50 + d * .5)), V2=((c.x + 1.55, c.y - 1.0, .34 + d), (g.x + .1, g.y, .80 + d * .5)), f=5, focus=(lerp(c.x, x, .5), y, .5), roll=1.0 * swing(t, 2.8)); rig((x, y, .8), key=.8, rim=1.5, r=2.4)
@shot(w("I lost a"))
def s_lost(t, u, a, b):
    """down where the feet are: the string snaps, the pillow stays, and a bare shoe hits the road that must not be woken"""
    street(t, windows=on(), door=1.0); land = LOST + 1.62 * STEP; q = running(t); c = ball_rest(t); off = t >= LOST; who("milo", t, q, face="surprised", pillow_r=not off, blink=0); lost(t)
    p0, _ = plant(LOST - .02 * BEAT); p1, _ = plant(land + .02 * BEAT); puff(t, land, (p1.x, p1.y, T.height(p1.x, p1.y) + .01), .20, 2.4, .3, .13); m =p0.lerp(p1, .50); z = T.height(m.x, m.y); j = .022 * math.exp(-max(0, t - land) / bt(.5)) * swing(t, .45) * (t >= land)
    cam(u, ((m.x - .10, m.y - 1.55, z + .21), (m.x + .02, m.y, z + .17 + j), 31), ((m.x + .02, m.y - 1.75, z + .24), (m.x + .06, m.y, z + .20 + j), 27), H2=((m.x + .02, m.y - 1.46, z + .21), (m.x + .06, m.y, z + .16 + j)), V2=((m.x + .10, m.y - 1.68, z + .24), (m.x + .10, m.y, z + .19 + j)), f=5, focus=(m.x, m.y, z + .1)); rig((m.x, m.y, .30), key=.8, rim=1.4, r=1.6); lamp((m.x + 1.2, m.y - 1.6, 1.7), (m.x, m.y, 0), 26)
ROLL = [(-4.75, -1.50), (-3.3, -1.56), (-1.8, -2.35), BALL]
def rolling(t):
    if t >= w("and the ball rolled"): return chased(t)
    a, b = w("I ran after") - bt(2), w("it stopped") + bt(1); p, D = G["cast"]["milo"]._path(ROLL); L = D[-1]; x = lin(t, a, b); s = L * (1 - (1 - x) ** 1.9); o = max(0, t - b) / bt(1); s += .035 * math.sin(o * 4.2) * math.exp(-o * 1.1) if o > 0 else 0
    c = Vector([float(np.interp(s, D, p[:, i])) for i in (0, 1)]); d = Vector(BALL) - Vector(ROLL[2]); d.normalize(); c += d * max(0, s - L); return c, roll((d.x, d.y), s)
CUT = w("into the middle")   # until here they run, from here on we only watch the ball
AWAY = [(-1.20, 4.7), (-1.00, 2.1), (-.62, -.9)]; LAST = [(-.62, -.9), (-.34, -2.1), BALL]; HALT = (-.94, -2.72)   # the way they run, the ball's last metres, and the place where he stops: one metre behind it
def chased(t):
    """down the road, faster than he is; then the last metres: it slows, wobbles, goes too far, rolls half back and lies still"""
    p = G["cast"]["milo"]
    if t < CUT:
        P, D = p._path(AWAY); x = lin(t, w("and the ball rolled"), CUT); s = D[-1] * (.16 + .84 * x); g = lambda v: Vector([float(np.interp(v, D, P[:, i])) for i in (0, 1)]); q = g(s + .05) - g(s - .05); return g(s), roll((q.x, q.y), s)
    P, D = p._path(LAST); L = D[-1]; d = Vector(BALL) - Vector(LAST[1]); d.normalize(); far = w("it stopped") - bt(.5); back = far + bt(2.4); over = .20; o = max(0, t - back) / bt(1)
    if t < far: s = (L + over) * (1 - (1 - lin(t, CUT, far)) ** 2.0)
    else: s = L + over * (1 - span(t, far, back)) - .012 * math.exp(-o) * math.sin(o * 3)
    c = Vector([float(np.interp(s, D, P[:, i])) for i in (0, 1)]) + d * max(0, s - L); slow = lin(t, CUT + bt(1), far); c += Vector((-d.y, d.x)) * .035 * math.sin(slow * 13) * slow * (1 - span(t, far - bt(1), back)); return c, roll((d.x, d.y), s)
def ball_rest(t): c, r = rolling(t); fall = .10 * max(0, 1 - ((c.x + 3.2) / .30) ** 2) if c.x > -3.2 else 0; put("ball", (c.x, c.y, T.height(c.x, c.y) + R + fall), r); return c
@shot(w("and the ball rolled"))
def s_dash(t, u, a, b):
    """at the height of the ball, from the side, moving along with it. It runs away from him: he leans, he reaches, one foot slaps, one is soft. Then the lens gives up as well, and the ball leaves the picture on the right"""
    street(t, windows=on(), door=1.0); T.moon.data.specular_factor = .15; c = ball_rest(t); p = G["cast"]["milo"]; way = [(-1.26, 5.45), *AWAY]; t0, t1 = a - bt(3), b + bt(3); q = p.run(t, t0, t1, way, step=.56, ground=T.height)
    who("milo", t, q, reaching(t), pillow_r=False, face=("shout", "terrified", .5 + .5 * swing(t, 3)), blink=0, lean=29, head_nod=-24, look_at=(c.x, c.y, .1))
    for h, s, at_ in p.steps(t0, t1, way, "run", .56):
        if s == "r" and h <= t < h + bt(1.5): puff(t, h, (*at_, T.height(*at_) + .01), .12, 1.5, .25, .10)
    c0 = c; slow = lerp(a, b, .61 if VERT else .55); tau = bt(1.1); c = chased(t if t < slow else slow + tau * (1 - math.exp(-(t - slow) / tau)))[0]
    j = .012 * swing(t, .9); z = T.height(c.x, c.y - 1.2); cam(0, ((c.x - 1.75, c.y - .85, z + .34 + j), (c.x, c.y + .62, z + .60 + j), 23), ((c.x - 1.75, c.y - 1.45, z + .30 + j), (c.x, c.y + .72, z + .98 + j), 23), f=5, focus=(c.x, c.y + .5, .3), roll=1.5 * swing(t, 2.6)); c = c0; rig((*q["pos"][:2], .8), key=.9, rim=1.5, r=2.2); lamp((c.x - 1.6, c.y - 1.4, 1.9), (c.x, c.y, .1), 28)
def reaching(t): return {**both(lambda s: hand(s * .15, -.34, .20 + .05 * s * swing(t, 1.1), (-s * .1, -1, -.05), (0, .1, -1), pole=(s * .9, .3, -.3))), "fingers_l": "open", "fingers_r": "open"}
@shot(CUT)
def s_roll(t, u, a, b):
    """as low as a street sees it: the ball is already out in the middle and gets slower. He comes down the road behind it, skids and stays there. His pillow is far behind him, out of the picture"""
    street(t, windows=on(), door=1.0); c = ball_rest(t); p = G["cast"]["milo"]; arr = w("it stopped") - bt(.2); q = p.run(t, CUT - bt(1.5), arr, [(-.95, 2.7), (-1.02, -.4), HALT], step=.54, ground=T.height); k = S(t, arr - bt(1.3), 1.4); sk = hump(t, arr - bt(1.2), 3.6); still = S(t, arr + bt(1.6), 2)
    arms = {**both(lambda s: hand(s * (.27 + .02 * swing(t, 1.3) * (1 - still)), -.04, .20 + .12 * s * swing(t, 1.5) * (1 - still) - .12 * still, (s, 0, .25), (0, 0, -1), pole=(s, .2, -.2))), "fingers_l": "open", "fingers_r": "open"}
    who("milo", t, q, arms if k > .5 else reaching(t), pillow_r=False, head_turn=26 * k, face=("terrified", "guilty", S(t, arr + bt(.8), 2)), blink=0, lean=lerp(29, 0, k) - 11 * sk, look_at=(c.x, c.y, .1), head_nod=lerp(-22, 9, k), hip=(0, 0, -.05 * sk))
    z = T.height(.4, -4.7); cam(smooth(u), ((.62, -4.85, z + .34), (-.62, -2.7, z + .46), 26), ((.55, -5.35, z + .26), (-.50, -2.8, z + .92), 29), H2=((.55, -4.72, z + .33), (-.58, -2.7, z + .48)), V2=((.50, -5.2, z + .26), (-.50, -2.8, z + .92)), f=4, focus=(BALL[0], BALL[1] + .2, .2)); rig((*HALT, .6), key=.8, rim=1.3); lamp((1.3, -4.6, 1.8), (0, -3.2, .1), 26)
SPOT = (0.0, -3.35)  # and here when it opens its eyes
MS = (0.0, -2.72)  # where he stands from now on: the ball in front of him, the crossing behind his back
def at_ball(t, *m, **k): return who("milo", t, *m, **{**dict(at=MS, turn=0, pillow_r=False), **k})
@shot(w("nothing happened"))
def s_nothing(t, u, a, b):
    street(t, windows=on(), door=1.0); town.hide(T.line, True); ball_rest(t); lost(t); look = -.95 * hump(t, a - bt(1), 5) + .95 * hump(t, a + bt(1.6), 5); sigh = S(t, w("happened") + bt(1.2), 2)
    at_ball(t, dict(hand_l=None), at=HALT, turn=24, face=("guilty", "calm", sigh), look=(look, .1), head_turn=34 * look, head_nod=-26, breath=1.6 * (1 - sigh), hip=(0, 0, -.02 * sigh), arm_l=dict(swing=6, out=lerp(30, 9, sigh), elbow=lerp(45, 12, sigh)), arm_r=dict(swing=6, out=lerp(30, 9, sigh), elbow=lerp(45, 12, sigh)))
    for n, x, y, tn in (("bruno", 3.95, .6, -70), ("teo", 3.9, -2.2, -100), ("abbott", -4.0, 1.4, 60)): who(n, t, cheeks(1), at=(x, y), turn=tn, face="surprised", look_at=(0, -3, .2), lean=6 + 3 * swing(t, 11))
    cam(u, ((-.6, -7.0, 4.6), (0, -1.25, .1), 29), ((-.3, -6.7, 4.3), (0, -1.75, .1), 28), H2=((-.35, -6.6, 4.1), (0, -1.35, .1)), V2=((-.15, -6.3, 3.9), (0, -1.85, .1)), f=8); rig((0, -2.7, .9), key=1.0, rim=1.2, r=2.6)
@shot(w("So I picked"))
def s_pick(t, u, a, b):
    street(t, windows=on(), door=1.0); p = G["cast"]["milo"]; dn = wind(t, a + bt(.2), 1.8, .12); lift = w("picked it up") + bt(1.5); up = wind(t, lift, 2.6, .10); up = max(0, up); d = max(0, dn) * (1 - min(up, 1.0)); hx = BALL[0], BALL[1] + .02; g = np.array([BALL[0], BALL[1], T.height(*BALL) + R]); f = people.Faces([(a, "calm"), (w("picked"), "careful", bt(1)), (lift + bt(.8), "smile", bt(1.4))])(t)
    k = dict(at=(MS[0], MS[1] - .13), turn=0, pillow_r=False, face=f, hip=(0, .10 * d, -.235 * d), lean=58 * d, head_nod=-26 * d + 5, look_at=tuple(g) if up < .5 else None, look=(0, -.2), blink=0)
    who("milo", t, **k); th = p.d["th"] * .40; home = (p.M["chest"] @ np.array([0, -float(p.depth(th)) - R - .012, th, 1]))[:3]; m = smooth(min(1, up)); pos = lerp(g, home, m); pos[1] -= .05 * math.sin(math.pi * m)
    if t > a + bt(.5): r = S(t, a + bt(.4), 1.6); k2 = grip(p, 0, pos, R + .10 * (1 - r)); who("milo", t, k2, **k)
    put("ball", pos, rolling(w("nothing happened"))[1]); cam(smooth(u), ((.62, -5.35, .42), (0, -3.0, .50), 36), ((.45, -5.75, .45), (0, -3.0, .55), 34), H2=((.50, -5.25, .55), (0, -3.0, .62)), V2=((.36, -5.6, .55), (0, -3.0, .64)), f=3.2, focus=(0, -3, .6)); rig((0, -2.9, .5), key=1.2, rim=1.3, fill=2.0)

# ----------------------------------------------------------------------------- 10  it stops breathing
def holding(t, *m, **k): p = G["cast"]["milo"]; return at_ball(t, p.carry(G["ball"]), *m, **{**dict(at=(MS[0], MS[1] - .13)), **k})
@shot(w("and that's when"))
def s_silence(t, u, a, b):
    """locked. The road takes one deep breath with everything that stands on it: down, up to the top on "stopped", half way down again, and there it stops, in the middle of the movement.
    The washing and the lamps swing on a little and hang still. The smile dies, and then only the eyes move: to the car, to the ground"""
    top, stop = w("stopped breathing"), e("street stopped"); q = lambda x: lerp(stop, w("Two manhole"), x); low = lerp(a, top, .40); x = lin(t, top, stop); lag = .067   # the breath reaches the car that much later
    ph = lag + .42 + (.58 * smooth(lin(t, a - bt(.6), low)) if t < low else .58 + .42 * smooth(lin(t, low, top)) if t < top else 1 + .29 * (1 - (1 - x) ** 1.7)); still = math.exp(-max(0, t - stop) / bt(1.15)) * (1 - S(t, stop, 5)); sw = math.sin(2 * math.pi * (t - a) / bt(3.1))
    street(t, windows=on(), door=1.0, phase=ph, strength=STRENGTH * 1.7, cars={0: CAR_S}); town.hide(G["ball"], False); y, z = G["line_y"]; T.line.matrix_world = Matrix.Translation((0, y, z)) @ Matrix.Rotation(math.radians(15 * sw * still), 4, "X") @ Matrix.Translation((0, -y, -z)); [lean_over(o[0], 2.4 * sw * still) for o in T.lamps]
    s = math.sin(2 * math.pi * (t - a) / bt(1.9)) * math.exp(-max(0, t - stop) / bt(.45)) * (1 - S(t, stop, 3)); T.cars[0].body.matrix_basis = Matrix.Translation((0, 0, .012 * s)) @ Matrix.Rotation(math.radians(1.5 * s), 4, "X") @ Matrix.Rotation(math.radians(1.1 * s), 4, "Y")
    f = people.Faces([(a, "smile"), (q(.04), FROZEN, bt(.9))])(t); c = S(t, q(.22), .7); dn = S(t, q(.48), .9); spot = (.52, -6.35) if VERT else (-.02, -5.05); relief = 1 - S(t, a, 4)
    holding(min(t, stop), at=spot, turn=8, face=f, look=(.88 * c * (1 - dn), -.85 * dn), blink=hump(t, a + bt(2.2), 1.0), head_nod=2 - 3 * relief, head_turn=5, head_tilt=0, side=0, breath=1.4 * relief); p = G["cast"]["milo"]
    G["ball"].matrix_world = Matrix((p.M["chest"] @ people.TR(p.c["hold"][1]) @ people.RY(BALL_TURN) @ people.RX(6)).tolist())   # the three holes look at us, the streak lies across
    cam(0, ((.52, -8.75, 1.02), (1.06, -3.9, 1.22), 27), ((1.06, -10.2, .92), (1.27, -4.0, 1.50), 31), f=6, focus=(*spot, .9), drop=.0); rig((*spot, .9), key=.8, rim=1.2, side=-1); lamp((-1.2, -8.0, 2.8), (2.1, -4.6, .5), 55); car_light(1.1)
CAR_S = (2.02, -4.6, 0.0)
BALL_TURN = 60
FROZEN = dict(people.MOODS["surprised"], mw=.017, mu=0, md=0, ms=-.12, es=1.18, pu=.36, bh=.75)   # mouth shut, eyes wide

# ----------------------------------------------------------------------------- 11  ten scary seconds
@shot(w("Two manhole"))
def s_covers(t, u, a, b):
    k = lin(t, w("covers slid"), e("slid open") + bt(.3)); k = k * k * (3 - 2 * k); rt = .016 * abs(shiver(t)) * S(t, a, 2) * (1 - S(t, w("slid"), 1)); gl = S(t, w("covers"), 4)
    street(t, windows=on(), door=1.0, covers=max(rt, k), face=dict(up=.75 * S(t, w("open and") - bt(.3), 2.5), low=.9, glow=gl, pupil=.35), look=(0, -1, 5)); town.hide(T.line, True)
    cam(smooth(u), ((.35, -.75, 1.75), (.05, 3.9, -.05), 25), ((.10, -1.5, 3.2), (0, 3.75, .05), 22), H2=((.10, -.35, 2.15), (0, 3.95, -.10)), V2=((.05, -1.2, 3.5), (0, 3.9, .05)), f=6, focus=(0, 3.5, .2)); rig((0, 0, 1), 0, 0, 0)
def awake(t, k, open_=.10, **f): return dict(mood={"asleep": 1 - k, "awake": k} if k < 1 else "awake", covers=1.0, face={**dict(up=lerp(.55, .84, k), low=1.0, glow=1, open=open_ * k, pupil=.36), **f})
def lean_back(t, k, **kw): return holding(t, **{**dict(at=SPOT, turn=lerp(180, 180, k), lean=-9 * k, hip=(0, 0, -.03 * k)), **kw})
@shot(w("and they weren't"))
def s_poster(t, u, a, b):
    """the poster: the little boy, the ball, two enormous eyes, the teeth in front of him"""
    # one second and heavy: the asphalt cracks, the lamps and the car tip, the eyes come up, go too far and settle
    r0 = a + bt(.5); r1 = r0 + bt(4.4); q = (t - r0) / (r1 - r0); k = min(1, max(0, q / .88)); k = .085 * S(t, a - bt(1.2), 1.4) + .915 * k * k * (3 - 2 * k) + .075 * (smooth((q - .30) / .62) - smooth((q - .92) / .55)); crack = S(t, a - bt(.3), 1.3); tilt = S(t, a + bt(.5), 2.2) - .35 * S(t, r1, 2.5)
    x, y = POSTER_V if VERT else POSTER_H; street(t, windows=on(), look=(x, y, 1.0), **awake(t, min(1, k), 0, wake=BIG * k, tongue=0)); line_up(); town.turn("cracks", crack); cheek(); town.hide(G["ball"], False); s = S(t, w("weren't") + bt(.5), 3); q = crack * (1 - S(t, r1 - bt(.5), 2)); sh = .020 * shiver(t) * q
    [lean_over(T.lamps[i][0], g * (9 * tilt + 2.2 * q * swing(t, .8, i * .3))) for i, g in ((1, 1), (2, -1), (3, 1))]; T.cars[0].root.matrix_world = T.cars[0].root.matrix_world @ Matrix.Rotation(math.radians(3.5 * tilt + 1.6 * q * shiver(t)), 4, "X") @ Matrix.Rotation(math.radians(5 * tilt), 4, "Y")
    lean_back(t, s, at=(x, y), face="terrified", turn=BODY, head_turn=lerp(HEAD * .6, HEAD, s), head_nod=-11 * s, look=(.95, .5), blink=0); poster_cam(.55 * smooth(u), sh, min(1, k))
def line_up(z=.62): T.line.matrix_world = Matrix.Translation((0, 0, z)) @ T.line.matrix_world   # the washing hangs higher here, clear of both eyes
BODY, HEAD = 52, -24  # he looks up at it, but his face stays with us: both eyes and the mouth
def poster_cam(u, sh=0.0, k=1.0):
    """he stands small in the lower left, both eyes are free, and their light is the only warm thing on the wet road"""
    x, y = POSTER_V if VERT else POSTER_H; cam(u, ((.0, -8.1, .86), (.0, 1.2, 1.66 + sh), 28), ((.06, -7.9, 1.36), (.0, 1.0, .98 + sh), 30), H2=((.02, -7.6, .84), (.0, 1.2, 1.78 + sh)), V2=((.04, -7.65, 1.36), (.0, 1.0, 1.02 + sh)), f=5, focus=(x, y + .4, .9), drop=-.02)
    rig((x, y, .8), key=.34, rim=.45, fill=.35, eyes=.24 * k, ez=.35, side=-1); lamp((x + 1.0, y + 3.3, 2.5), (x, y - .4, .4), 200 * k, (1, .50, .13), 75)
BIG = 1.28   # how far the street rises while it is still frightening
POSTER_H, POSTER_V = (-1.10, -5.05), (-.44, -5.25)
@shot(w("The street looked"))
def s_eye(t, u, a, b):
    k = wind(t, w("looked at"), 1.0, .1); lk = Vector((5.5, -4, 2.2)).lerp(Vector((.55, -.8, 1.95)), k); street(t, windows=on(), look=tuple(lk), **awake(t, 1, .1, pupil=lerp(.50, .20, S(t, w("looked") + bt(.6), 1.4)), up=lerp(.70, .90, S(t, w("looked"), 1)))); C = T.face.eyes[1]["C"]
    cam(u, (C + Vector((-.95, -3.35, .25)), C + Vector((-.10, 0, .02)), 40), (C + Vector((-.45, -3.7, .15)), C + Vector((0, 0, .02)), 50), H2=(C + Vector((-.85, -3.0, .22)), C + Vector((-.08, 0, .02))), V2=(C + Vector((-.40, -3.35, .15)), C + Vector((0, 0, .02))), f=5.6, focus=C + Vector((0, -1, 0))); rig((0, -4, 1), 0, 0, 0)
@shot(w("at me"))
def s_me(t, u, a, b):
    """from up there he is very small"""
    street(t, windows=on(), look=(*SPOT,1), **awake(t, 1)); town.hide(G["ball"], False); lean_back(t, 1, face="terrified", head_nod=-20, look=(0, .55), blink=0, head_turn=1.5 * shiver(t))
    cam(u, ((.0, -.55, 2.75), (*SPOT,.72), 30), ((-.05, -.35, 2.7), (*SPOT, .62), 42), H2=((.0, -.80, 2.62), (*SPOT,.74)), V2=((-.05, -.6, 2.6), (*SPOT,.68)), f=4); rig((*SPOT,.8), key=.25, rim=.7, fill=.2, eyes=.35)
    for g, n in ((-1, "set"), (1, "set2")): lamp((g * 1.15, -.1, 2.35), (SPOT[0] + g * .66, SPOT[1] - .05, .1), 17, (1, .58, .22), 24, n)   # the light of the two eyes: two soft warm pools, and his shadow runs away behind him
@shot(w("it opened its"))
def s_mouth(t, u, a, b):
    k = lin(t, w("opened its"), w("mouth") + bt(1.0)); k = k * k * (3 - 2 * k); x, y = POSTER_V if VERT else POSTER_H; street(t, windows=on(), look=(x, y, 1), **awake(t, 1, 1.22 * k, tongue=.10, wake=BIG)); line_up(); cheek(); town.hide(G["ball"], False); lean_back(t, 1, at=(x, y), turn=BODY, head_turn=HEAD, face="terrified", lean=-9 - 8 * k, head_nod=-11 - 4 * k, look=(.95, .5), blink=0); poster_cam(.55 + .45 * smooth(u), .010 * shiver(t) * hump(t, w("opened its"), 4))
@shot(w("I closed my"))
def s_closed(t, u, a, b):
    street(t, windows=on(), look=(*SPOT,1), **awake(t, 1, 1.1)); town.hide(G["ball"], False); k = S(t, w("closed my"), 1.0); f = people.Faces([(a, "terrified"), (w("closed my"), "shut_tight", bt(.9))])(t)
    holding(t, at=SPOT, turn=196, face=f, look=(0, .6), blink=0, lean=-6 * (1 - k) + 5 * k, head_nod=-12 * (1 - k) + 12 * k, head_turn=.9 * shiver(t) * k, hip=(0, 0, -.02 * k), head_tilt=6 * k); h = Vector(G["cast"]["milo"].M["head"][:3, 3])
    cam(u, (h + Vector((-.52, 1.55, -.16)), h + Vector((0, 0, -.10)), 38), (h + Vector((-.46, 1.60, -.16)), h + Vector((0, 0, -.12)), 40), H2=(h + Vector((-.45, 1.32, -.14)), h + Vector((0, 0, -.08))), V2=(h + Vector((-.40, 1.40, -.14)), h + Vector((0, 0, -.10))), f=2.8, focus=h + Vector((0, .17, 0))); rig(h, key=.12, rim=.8, fill=.1, eyes=1.1, r=1.7)
@shot(w("and it said"))
def s_said(t, u, a, b):
    """it takes a breath. He is gone in front of it. On the last letter of "said" both lids fall shut, and that is the cut"""
    done = e("it said"); u = lin(t, a, done); k = S(t, w("said"), 3.4); street(t, windows=on(), look=(*SPOT,.8), blink=span(t, done, lerp(done, w("is it friday"), .20)), **awake(t, 1, lerp(1.1, 1.30, S(t, w("it said"), 3)), pupil=.25, up=lerp(.84, .72, k), wake=BIG)); town.hide(G["ball"], False); holding(t, at=SPOT, turn=180, face="shut_tight", lean=8, head_nod=16, hip=(0, 0, -.05), blink=0, head_turn=1.2 * shiver(t))
    cam(smooth(u), ((-3.0, -5.0, .55), (.25, -.75, 1.15), 25), ((-1.55, -5.85, .70), (-.02, -.6, 1.36), 18), H2=((-2.85, -4.75, .45), (.20, -.75, 1.20)), V2=((-1.45, -5.55, .64), (-.05, -.6, 1.46)), f=5, focus=(-.3, -2.6, .9)); rig((*SPOT,.8), key=.15, rim=.7, fill=.1, eyes=1.4)

# ----------------------------------------------------------------------------- 12  a sleepy puppy
LIPS = {"X": dict(open=.10, narrow=1.10, smile=.55), "A": dict(open=.05, narrow=1.10, smile=.5), "B": dict(open=.36, narrow=1.00, smile=.70), "C": dict(open=.44, narrow=1.04, smile=.6), "D": dict(open=.55, narrow=1.0, smile=.6), "E": dict(open=.52, narrow=1.20, smile=.3), "F": dict(open=.36, narrow=1.36, smile=.1), "G": dict(open=.26, narrow=1.08, smile=.5), "H": dict(open=.36, narrow=1.05, smile=.6)}
def lips(t, line):
    ks = line["mouth"]; m = dict(LIPS["X"])
    for i, (a, x) in enumerate(ks):
        if t >= a: k = smooth((t - a) / bt(.45)); p = LIPS[ks[i - 1][1]] if i else LIPS["X"]; m = {q: lerp(p[q], LIPS[x][q], k) for q in m}
    return m
SQUEAK_V = (-.52, -5.35)
PUPPY = lerp(e("it said"), w("is it friday"), .26)   # in the silence between "said" and "is", so that the face is there long before the question
@shot(PUPPY)
def s_friday(t, u, a, b):
    """close: both eyes and the mouth, he is only a tuft of hair. The lids come up, one lower than the other, and then it only looks, with its mouth shut. Then comes the question, and the head tips on its favourite word"""
    say = w("is it friday"); q = lips(t, LINES["street"]); fr = w("friday", 1); hope = S(t, fr, 1.6); o = span(t, a, lerp(a, say, .44)); tg = S(t, fr + bt(.6), 1.2); shy = S(t, lerp(a, say, .30), 1.1); q["open"] = lerp(.03, q["open"], S(t, say - bt(.45), .45))
    street(t, windows=on(), mood="puppy", look=(-.25, -5.5, 1.35), face=dict(open=max(q["open"], .28 * tg), narrow=q["narrow"], smile=q["smile"], tongue=.92 * tg, pupil=.86, tilt=lerp(1.5, 2.0, hope), lids=(lerp(.70, .76, hope) * o, lerp(.52, .60, hope) * o), low=.85 * o, tip=lerp(lerp(1.0, 6.0, shy), 11, hope), wake=.98)); cheek(); town.hide(G["ball"], False)
    x, y = (-.66, -6.0) if not VERT else (-.18, -6.9); holding(t, at=(x, y), ground=lambda x_, y_: T.height(x_, y_) - (.58 if VERT else .27), turn=180, face="shut_tight", breath=0, hip=(0, 0, -.02),   # he ducks: only his hair looks into the picture, the rest is below its edge
 blink=0, head_tilt=0, head_turn=0, side=0)
    cam(0, ((.0, -8.3, 1.42), (.0, 1.0, 1.66), 47), ((.0, -9.0, 1.55), (.0, 1.0, 1.72), 38), f=5, focus=(0, .8, 1.2), drop=-.02); rig((x, y, .9), key=.2, rim=.5, fill=.2, eyes=.7, ez=.5); lamp((-2.2, -6.4, 4.2), (0, 1.8, 1.4), 330, (1, .82, .62))
@shot(w("It wasn't angry"))
def s_peek(t, u, a, b):
    street(t, windows=on(), mood="puppy", look=(*SPOT,1)); town.hide(G["ball"], False); one = S(t, a + bt(.2), 1.2); two = S(t, w("angry") + bt(.3), 1.0); f = people.Faces([(a, dict(people.MOODS["shut_tight"], tight=0, o=.95, arc=-.2)), (w("wasn't"), dict(people.MOODS["puzzled"], bs=1), bt(1.4)), (w("angry") + bt(.4), "awe", bt(1.6))])(t)
    holding(t, at=SPOT, turn=196, face=f, blink_l=1 - one, blink_r=1 - two, blink=0, look=(0, .45), head_turn=-9 * one * (1 - two), head_tilt=8 * (1 - two), lean=5 - 7 * two, head_nod=10 - 16 * two); h = Vector(G["cast"]["milo"].M["head"][:3, 3])
    cam(u, (h + Vector((-.50, 1.50, -.10)), h + Vector((0, 0, -.06)), 40), (h + Vector((-.44, 1.55, -.10)), h + Vector((0, 0, -.08)), 42), H2=(h + Vector((-.44, 1.36, -.08)), h + Vector((0, 0, -.05))), V2=(h + Vector((-.40, 1.42, -.08)), h + Vector((0, 0, -.06))), f=2.8, focus=h + Vector((0, .17, 0))); rig(h, key=.35, rim=.8, fill=.3, eyes=.8, r=1.7)
@shot(w("it was hungry"))
def s_hungry(t, u, a, b):
    k = w("hungry"); q = S(t, a, 1.6); lick = S(t, k - bt(.6), 1.4); g = hump(t, k + bt(.6), 2.2); street(t, windows=on(), mood="puppy", look=(-.95, -4.2, .75), face=dict(open=.24 + .18 * lick + .06 * swing(t, 1.6) * lick, tongue=lerp(.35, 1.0, lick) - .3 * hump(t, k + bt(1.6), 1.5), narrow=lerp(1.08, .92, lick), pupil=.86, cheek=.3 + .4 * g, smile=lerp(.6, .9, lick), tip=lerp(9, -8, S(t, a + bt(.6), 2.2)), up=.75, tilt=1.8)); cheek(); town.hide(G["ball"], False)
    x, y = (-1.05, -3.45) if not VERT else SQUEAK_V; holding(t, at=(x, y), turn=lerp(180, 160, 0), face="awe", head_nod=-12, head_tilt=9 * S(t, k, 2), lean=-3, blink=people.blinks(t)); cam(smooth(u), ((.75, -6.3, 1.05), (-.05, .8, 1.42), 26), ((.10, -7.8, 1.76), (0, 1.0, .96), 30), H2=((.60, -5.9, 1.05), (-.05, .8, 1.45)), V2=((.06, -7.65, 1.78), (0, 1.0, .90)), f=6, focus=(0, -1, 1), drop=-.02); rig((x, y, .8), key=.35, rim=.8, fill=.3, eyes=1.0, ez=.5); lamp((-1.6, -5.6, 3.6), (0, 1.6, 1.5), 150, (1, .80, .58))
@shot(w("It always missed"))
def s_missed(t, u, a, b):
    """how it always went, one locked picture: he whispers and the road sleeps on. He hurries off, a scoop falls. And only now one eye comes up, looks left, looks right, sees what is left of Friday, and droops"""
    go = w("cream man because") - bt(.05); gone = w("he whispers"); p = G["cast"]["man"]; y0 = 1.55; q = p.walk(t, go, gone + bt(1.6), [(-.42, y0), (-.42, y0 - 4.1)], step=.52, ground=T.height); y = q["pos"][1]; tr = dict(x=-1.64, y=y - .25, turn=math.pi, scale=TS)
    op = gone - bt(.5); cv = span(t, op, op + bt(1.5)); up = wind(t, op + bt(.8), 1.5, 0) if t > op + bt(.8) else 0; s2, s3 = op + bt(2.3), op + bt(3.3); fallen = Vector((*SCOOP, .05))
    lk = Vector((-6.5, .5, .9)).lerp(Vector((7.5, -.5, .9)), S(t, s2, .7)).lerp(fallen, S(t, s3, .7)); droop = S(t, s3 + bt(.3), 1.2)
    street(t, truck=tr, bell=6 * swing(t, 1.3) * S(t, go, 1), covers=cv, look=tuple(lk), blink=.8 * hump(t, s2 - bt(.05), .8), face=dict(peek=(1, .60 * min(1.06, up) + 1e-4), up=lerp(.60, .22, droop), low=lerp(.9, .84, droop), tilt=lerp(.5, 1.7, S(t, s3, 1)), pupil=lerp(.55, .72, S(t, s3, 1)), glow=.9 * min(1, up))); rope(0, .03 * swing(t, 3))
    v = T.truck.root.matrix_world @ Vector((-.985, .10, 1.165)); rush = S(t, go - bt(.4), 1.0); q.update(hand_r=dict(at=tuple(v), space="world", f=(-.25, -1, 0), p=(0, 0, -1), pole=(-.7, .6, -.4)), fingers_r="open")
    L = LINES["man"]; s = w("always"); lean = wind(t, s - bt(.6), 1.8, .15) * (1 - rush); talk = p.speak(L["mouth"][0][0] + (t - s) + bt(.3), L) if t > s - bt(.3) else dict(face="whisper")
    who("man", t, q, cup("l") if t < go else dict(arm_l=dict(swing=30 * swing(t, 1.2), out=24, elbow=60)), talk, head_nod=-4, head_turn=36 * (1 - rush), head_tilt=7 * lean, lean=8 + 14 * rush + 5 * lean, brow=.4 * lean, blink=0)
    f0 = go + bt(.4); f1 = f0 + bt(1.7); x = lin(t, f0, f1); P0 = Vector((-.80, y0 - .45, .98)); P1 = Vector((*SCOOP, T.height(*SCOOP)))   # off the counter, over the edge, splat
    if t > f0:
        see("scoop0"); c = P0.lerp(P1, x); c.z = lerp(P0.z, P1.z + .10, x) + .34 * 4 * x * (1 - x); d = max(0, t - f1) / bt(1); sq = 1 - .42 * (1 - math.exp(-5 * d)) - .25 * math.exp(-4 * d) * math.sin(12 * d); wd = 1.25 * (2 - sq) ** .5; G["props"]["scoop0"].matrix_world = Matrix.Translation(c - Vector((0, 0, .10 * (1 - sq)))) @ Matrix.Diagonal((wd, wd, 1.25 * sq, 1)) @ Matrix.Rotation((1 - x) * 5, 4, "X")
        if d > 0: put("melt", P1 + Vector((0, 0, .004)), (0, 0, .6), 1.25 * (.55 + .45 * (1 - math.exp(-3 * d))))
    cam(0, ((1.95, -1.60, 1.32), (-.02, 4.2, .74), 26), ((1.18, -2.0, 1.62), (.33, 4.0, .72), 25), f=5.6, focus=(.6, 2.2, .7)); rig((-.42, y0, 1.2), key=.8, rim=1.2, r=2.2); lamp((2.6, -.2, 3.0), (.9, 3.0, .2), 70)
SCOOP = (.42, 2.05)

# ----------------------------------------------------------------------------- 13  Friday
NOCAR = {0: (2.3, -13.5, 0.0)}; DAY = dict(time=1.0, lamps=0.0, windows=.5, cars=NOCAR)
def gold(at, k=1.0, **q): rig(at, **{**dict(key=.10 * k, rim=.7 * k, fill=.6 * k, kc=(1, .86, .68), rc=GOLD), **q})
NOP = dict(pillow_l=False, pillow_r=False)
def ringing(name, i, t, x, y, turn, beats=2.0, h=.09, ph=0.0, face="shout"):
    p = G["cast"][name]; big = p.d["th"] / .315; a = swing(t, .9, ph); m = jump(p, t, x, y, turn, beats, h, ph); sh = flip(t, 6.1, ph)
    who(name, t, m, dict(hand_r=hand(-.25 * big, -.10, (.36 + .03 * a) * big, (.10 + .42 * a, -.15, 1), (.95, -.2, 0), pole=(-1, .1, -.4)), fingers_r="fist", arm_l=dict(swing=20, out=95 + 22 * swing(t, 2, ph), elbow=35)), NOP, face=(face, "laugh", sh), head_nod=-8 - 4 * a, head_tilt=6 * swing(t, 4, ph), blink=0)
    M = Matrix(p.M["hand_r"].tolist()); d = p.d["hand"]; o = put(f"bell{i}", (0, 0, 0)); o.matrix_world = M @ Matrix.Translation((.022 * d, -.002, -.075 * d)) @ Matrix.Rotation(math.radians(-90), 4, "Y") @ Matrix.Rotation(math.radians(90), 4, "X") @ Matrix.Translation((0, 0, -.055)) @ Matrix.Scale(1.15, 4)
@shot(w("So now every"))
def s_morning(t, u, a, b):
    """night turns into gold, and for the first time everybody comes running"""
    k = span(t, a - bt(.2), w("Friday we") - bt(.1)); ws = {q: 1 - .5 * k for q in T.windows if q[0] != "9"}; street(t, windows=ws, lamps=1 - k, time=k, truck=dict(x=-1.48, y=-.55 + (q0 := G["cast"]["man"].walk(t, a - bt(4), a + bt(7), [(-.25, 3.6), (-.25, 1.2)]))["pos"][1], turn=math.pi, scale=TS), cars=NOCAR); go = a - bt(2.5); man = G["cast"]["man"]
    for f in ("foot_l", "foot_r"): a_ = q0[f]["at"]; q0[f]["at"] = (*a_[:2], T.height(*a_[:2]))
    q0["pos"] = (*q0["pos"][:2], T.height(*q0["pos"][:2])); who("man", t, q0, man.wave(t, "l", 1 / bt(2.6), 1.2), NOP, face=("smile", "laugh", k), head_nod=-6)
    for i, (n, x0, y0, x, y) in enumerate((("june", 4.2, -2.6, .55, -3.0), ("bruno", 4.6, 1.4, 1.55, -1.9), ("abbott", -4.6, -4.6, -1.25, -3.2), ("teo", 4.8, 6.6, 2.0, 1.0), ("ida", -4.7, 3.6, -2.3, -1.2))): p = G["cast"][n]; q = p.run(t, go + bt(.35 * i), b + bt(3 + .3 * i), [(x0, y0), (x, y)], ground=T.height); who(n, t, q, NOP, face="laugh", blink=0)
    cam(smooth(u), ((.35, -8.2, 2.1), (0, 3.2, 1.45), 29), ((.2, -8.4, 2.1), (-.1, 1.5, 1.25), 25), H2=((.25, -7.3, 1.7), (0, 3.2, 1.40)), V2=((.15, -7.2, 1.7), (-.1, 1.5, 1.20)), f=6, focus=(0, -1, 1)); gold((0, -2, 1), .6 * k, r=4)
@shot(w("we ring that"))
def s_ring(t, u, a, b):
    """he hangs on the rope with everything he has got"""
    bell = ringer(t)[2]; street(t, truck=dict(x=-1.0, y=-3.0, turn=math.pi, scale=TS), bell=bell, clapper=-bell * .9, mood={"asleep": 1}, **DAY); mx, my = rope_boy(t); sprinkle(t, a, (-2.5, 2.5, -4.6, 1, 0, 3.6))
    ringing("june", 0, t, 1.05, -2.9, -52, 1.9, .10, .2); cam(u, ((.72, -6.05, .82), (-.12, -3.5, 1.42), 27), ((.42, -6.3, .85), (-.20, -3.5, 1.28), 28), H2=((.58, -5.95, .84), (-.14, -3.5, 1.46)), V2=((.34, -6.1, .85), (-.20, -3.5, 1.32)), f=4, focus=(mx, my, 1)); gold((mx, my, .9), key=.45, fill=1.1)
def ringer(t): s = w("ring that"); x = max(0, t - s) / bt(2.2); return x, abs(math.sin(math.pi * x)) if t > s else 0, 52 * math.sin(2 * math.pi * x + .4) * S(t, s, .8)   # how many pulls, how far the rope is down, how far the bell has swung
def rope_boy(t, turn=-14):
    """he stands beside the rope and laughs up at the bell; both fists are on the rope, in front of him"""
    s = w("ring that"); x, pull, _ = ringer(t); fly = (1 - pull) * S(t, s, 1); r = rope(.30 * pull - .20 * fly); p = G["cast"]["milo"]; c, n = math.cos(math.radians(turn)), math.sin(math.radians(turn)); F, X = Vector((n, -c, 0)), Vector((c, n, 0)); mx, my = r.x - F.x * .10 + X.x * .23, r.y - F.y * .10 + X.y * .23   # the rope hangs beside his cheek, not in front of his face
    up = .27 * fly; m = feet(p, mx, my, turn); [m[f].update(lift=up, pitch=26 * min(1, up * 12)) for f in ("foot_l", "foot_r")]; m["pos"] = (*m["pos"][:2], m["pos"][2] + up)
    hd = {f"hand_{q}": dict(at=tuple(r + Vector((0, 0, .03 + .085 * (q == "r"))) + X * (.022 if q == "l" else -.022)), f=tuple(F * .55 + Vector((0, 0, .8))), p=tuple((-X if q == "l" else X)), space="world", pole=((1 if q == "l" else -1), .1, -.5)) for q in "lr"}
    who("milo", t, m, hd, NOP, fingers_l="fist", fingers_r="fist", face=("shout", "laugh", smooth(.5 + 1.6 * math.cos(2 * math.pi * x))), hip=(0, 0, -.17 * pull * S(t, s, 1)), head_nod=-15, head_turn=10, look=(-.1, .3), blink=0); return mx, my
@shot(w("as loud as"))
def s_loud(t, u, a, b):
    """two crowds, one round the bell, one round the pot. And the street comes up behind them, slowly enough to see it, and lifts the back row with it"""
    k = span(t, a + bt(.1), a + bt(2.6)); wk = 1.18 * (k + .06 * hump(t, a + bt(2.1), 2.2)); bell = ringer(t)[2]; street(t, truck=dict(x=-1.32 if VERT else -2.35, y=-3.0, turn=math.pi, scale=TS), bell=bell, clapper=-bell * .9, mood={"asleep": 1 - k, "happy": k} if 0 < k < 1 else "happy" if k else "asleep", look=(-.6, -6.5, 2.6), face=dict(open=(.46 + .07 * swing(t, 1.7)) * k, low=.74 * min(1, 2 * k), covers=min(1, 2.2 * k), wake=wk), **DAY)
    at = dict(abbott=(-2.30, -4.95, 46), june=(-.80, -4.95, -40), bruno=(.72, -4.75, 34), park=(1.92, -4.55, -42), teo=(1.92, -1.15, -26), ida=(2.80, -1.45, -40)) if not VERT else dict(abbott=(-1.12, -5.15, 46), june=(-.30, -5.55, -40), bruno=(.38, -4.85, 34), park=(1.12, -4.55, -42), teo=(1.10, -1.3, -26), ida=(1.80, -1.6, -40))
    C = G["cast"]; laugh = lambda k_: ("shout", "laugh", flip(t, 5.3, k_)); rope_boy(t)
    # everybody makes his own noise. Bruno: a pot and a spoon
    p = C["bruno"]; hit = abs(swing(t, 1.5)); who("bruno", t, feet(p, *at["bruno"]), dict(hand_l=hand(.13, -.30, .20, (-.8, -.5, .2), (0, .1, 1)), hand_r=hand(-.13, -.34, .34 + .20 * hit, (.45, -.55, .7 - .9 * (1 - hit)), (.6, 0, -.6), pole=(-1, .1, -.2)), fingers_l="grip", fingers_r="fist"), NOP, face=laugh(.1), hip=(0, 0, -.025 * (1 - hit)), side=4 * swing(t, 3), head_nod=6 - 10 * hit, head_turn=-22, blink=0)
    M = Matrix(p.M["chest"].tolist()); o = put("pot", (0, 0, 0)); o.matrix_world = M @ Matrix.Translation((-.02, -.36, .16 - .012 * (1 - hit))) @ Matrix.Rotation(math.radians(66), 4, "X") @ Matrix.Scale(1.15, 4); M = Matrix(p.M["hand_r"].tolist()); o = put("spoon", (0, 0, 0)); o.matrix_world = M @ Matrix.Translation((.028, 0, -.115)) @ Matrix.Rotation(math.radians(105), 4, "X") @ Matrix.Scale(1.25, 4)
    # Mr. Park covers his ears and laughs at the pot, June jumps under the bell, Milo hangs on the rope, Teo and Ida ride up on the back of the street
    p = C["park"]; who("park", t, feet(p, *at["park"]), both(lambda s: hand(s * .215, -.01, -.01, (-s * .10, .05, 1), (-s, 0, 0), "head", pole=(s, .1, -.5))), NOP, fingers_l="open", fingers_r="open", face="laugh", lean=9, side=5 * swing(t, 3.1), head_nod=6 + 4 * swing(t, 1.6), hip=(0, 0, -.03), blink=0)
    p = C["june"]; who("june", t, jump(p, t, *at["june"], 1.7, .30), both(lambda s: hand(s * .33, -.05, .30 + .03 * swing(t, 1.7), (s * .8, 0, .7), (0, -1, 0), pole=(s, .1, -.4))), NOP, fingers_l="open", fingers_r="open", face="laugh", head_nod=-14, head_turn=20, blink=0)
    ride = hump(t, a + bt(.2), 3.4); p = C["teo"]; who("teo", t, feet(p, *at["teo"]), cheer(t, 1, .2, p.d["th"] / .315), NOP, face=("surprised", "laugh", S(t, a + bt(1.6), 1.5)), side=11 * ride * swing(t, 2.2), lean=-7 * ride, head_tilt=9 * swing(t, 3.4), hip=(0, 0, -.06 * ride), blink=0)
    ringing("abbott", 1, t, *at["abbott"], 1.8, .10, .3); ringing("ida", 2, t, *at["ida"], 2.1, .12, .7); sprinkle(t, a, (-3.5, 3.5, -6.6, 1, 0, 4.4))
    cam(u, ((.0, -9.6, 2.35), (0, -2.0, 1.22), 28), ((0, -9.9, 2.75), (0, -2.0, 1.40), 34), H2=((.0, -9.0, 2.25), (0, -2.0, 1.26)), V2=((0, -9.6, 2.65), (0, -2.0, 1.42)), f=6, focus=(0, -4.3, 1), drop=.03); gold((0, -4.3, 1), 1.3, r=3.4)
@shot(w("and even house"))
def s_back(t, u, a, b):
    """the street hiccups: something big comes up under the road, the ground swells at the gate, and out pops the house, whole. It lands, it wobbles, and one shutter has had enough"""
    s = w("nine came") + bt(.6); top = s + bt(1.7); land = top + bt(1.0); z = lerp(-7.9, 1.5, 1 - (1 - lin(t, s, top)) ** 2) if t < top else 1.5 * (1 - lin(t, top, land) ** 2) if t < land else .42 * math.sin(math.pi * min(1, (t - land) / bt(1.1)))
    d = max(0, t - land) / bt(1); lean = 13 * S(t, s, 1.6) if t < land else 13 * math.cos(3.6 * d) * math.exp(-1.05 * d); come = lin(t, w("house number") - bt(2.2), w("nine came") - bt(.3)); ly = lerp(-1.0, 13.2, come); lh = (.42 + .85 * S(t, w("nine came") - bt(.9), 1.6)) * S(t, w("house number") - bt(2.2), 1) * (1 - S(t, top - bt(.5), 1.4)) + (-.16 * math.exp(-1.5 * d) * math.cos(5 * d) if d > 0 else 0)
    if t > s: see("goo9", "tcone")
    street(t, nine=max(0.0, min(1.0, 1 + z / 7.9)) if t > s else 0, jump=(max(0, z), lean, 5 * (1 - lin(t, s, land))), shutter=lin(t, land + bt(.1), b - bt(.15)), mood="asleep", face=dict(lump=(ly, lh, 1.05)), **{**DAY, "windows": {**{q: .5 for q in T.windows}}})
    puff(t, s, (0, 15.6, .3), 1.7, 2.6) if t < land else puff(t, land, (0, 16.0, .3), 1.9, 4); j = .02 * shiver(t) * hump(t, s - bt(1), 3) + .05 * math.exp(-d * 1.6) * math.sin(9 * d) * (d > 0); o = S(t, w("number nine", 0), 1.5)
    for i, (n, x, y) in enumerate((("milo", -.62, 9.4), ("june", .62, 9.55), ("teo", 1.72, 10.3), ("ida", -1.75, 10.2))):
        p = G["cast"][n]; up = t > s + bt(.3 * i); q = jump(p, t - s, x, y, 180, 2.0, .12, .3 - .1 * i) if up else feet(p, x, y, 180); who(n, t, q, cheer(t, 1, i * .2, p.d["th"] / .315) if up else ({"arm_r": dict(swing=lerp(5, 95, o) if n == "milo" else 8, out=6, elbow=6)}), NOP, face="awe" if not up else "laugh", head_turn=(26, -26, -10, 10)[i] * (1 - S(t, s, 1)) * S(t, a, 2), blink=0)
    if t > s: sprinkle(t, s, (-3.2, 3.2, 9, 15.5, .1, 4.5))
    cam(smooth(u), ((.0, 4.6, 1.75), (0, 15.0, 2.65 + j), 23), ((.0, 5.0, 1.80), (0, 15.0, 2.30 + j), 24), H2=((.0, 5.2, 1.60), (0, 15.0, 2.95 + j)), V2=((.0, 5.5, 1.65), (0, 15.0, 2.55 + j), 25), f=6, focus=(0, 10.5, 1.3), drop=.015); gold((0, 9.8, 1), .8, r=2.8)
@shot(w("Mrs. Olsen says"))
def s_olsen(t, u, a, b):
    street(t, nine=1, shutter=1, **DAY); T.sun.data.energy *= .42; p = G["cast"]["olsen"];   # a thin cloud for the pale wall, the faces keep their light
    q = w("very quiet"); k = wind(t, q - bt(.8), 1.8, .1); back = S(t, w("in there") - bt(.1), 1.4); f = people.Faces([(a, "smile"), (w("it was very"), "whisper", bt(1.4)), (w("in there") + bt(.4), "kind", bt(1.4))])(t); g = lambda x, y: T.height(x, y) + .0
    m = p.wave(t, "l", 1 / bt(2.8)) if t < q - bt(1.0) else (cup("l") if back < .5 else {"hand_l": hand(.27, .02, .30, (.35, .9, .35), (-.9, .3, 0), pole=(1, -.2, -.6)), "fingers_l": (1, 1, 0)}); talk = "whisper" if t < q else (("A", "F", .5 + .5 * swing(t, 1.5)) if t < w("in there") else None)
    who("olsen", t, m, NOP, at=(-.12, 12.45), turn=12, face=f, mouth=people.face(talk) if talk else None, lean=13 * max(k, 0) * (1 - back), head_tilt=-4 + 9 * k * (1 - back), head_turn=8 - 30 * back * 0, brow=.4 * k, look=(-.2, 0)); who("june", t, both(lambda s: hand(s * .10, -.17, .10, (-s * .5, -.3, .8), (-s, 0, 0))), NOP, at=(.72, 12.25), turn=-62, face=("smile", "awe", S(t, q, 2)), head_nod=-14, head_turn=-14, look=(-.3, .4))
    see("goo9", "tcone", "goohair"); H_ = Matrix(p.M["head"].tolist())   # she is as wet as the house, and doesn't mention it
    for i, q_ in enumerate(G["drips"][:4]): x_ = (t / bt(3.4) + i * .29) % 1.0; r_ = smooth(x_ / .55) if x_ < .55 else 1.0; f_ = max(0.0, x_ - .55) * bt(3.4); put(f"drop{i}", H_ @ Vector(q_) - Vector((0, 0, 4.9 * f_ * f_)), s=1.25 * r_)
    cam(u, ((.62, 9.75, 1.12), (.16, 12.4, 1.14), 38), ((.42, 9.1, 1.12), (.16, 12.4, 1.08), 37), H2=((.55, 10.0, 1.12), (.16, 12.4, 1.15)), V2=((.38, 9.4, 1.12), (.16, 12.4, 1.10)), f=4, focus=(-.05, 12.35, 1.1)); gold((.2, 12.4, 1.1), .8, key=1.5, side=-1, kc=(1, .80, .56))

# ----------------------------------------------------------------------------- 14  two scoops and a truck
def feeder(t, *m, **k): return who("man", t, NOP, *m, **{**dict(at=FEED, turn=150), **k})
@shot(w("Last week"))
def s_scoops(t, u, a, b):
    g1, g2 = w("gave it"), w("two scoops"); throws = [w("gave it") - bt(.5), w("two scoops") - bt(.5)]; T1 = bt(1.9); mouth = S(t, g1 - bt(2.4), 2); gulp = sum(hump(t, q + T1, 1.3) for q in throws); fed = throws[1] + T1
    # both pupils hang on the cone, follow every scoop and cross a little when it comes close. Then, in a third of a second, they find the truck
    eye = Vector((FEED[0] + .55, FEED[1] + .2, 2.7))
    for s in throws: eye = eye.lerp(Vector((-.3, -1.2, 1.3)), hump(t, s + bt(.15), 3.0))
    flick = S(t, w("scoops") + bt(1.0), 1.2); eye = eye.lerp(Vector((EAT["x"] + .5, EAT["y"] + .2, 2.7)), flick)
    street(t, truck=EAT, mood="happy", look=tuple(eye), blink=.75 * hump(t, fed + bt(.1), 1.3), face=dict(open=lerp(.34, .86, mouth) - .55 * min(1, gulp) - .30 * S(t, fed + bt(.6), 1) * (1 - flick) - .12 * flick, narrow=lerp(.62, .40, mouth), tongue=lerp(.95, .5, mouth) + .4 * flick, side=.55 * (1 - mouth) + .5 * flick, pupil=.72 + .08 * flick, cheek=.5 + .6 * gulp), **DAY); rope(); p = G["cast"]["man"]
    fl = sum(hump(t, q - bt(.7), 1.6) for q in throws); up = 1.0; h = hand(-.22, -.32, lerp(.16, .38, up) + .07 * fl, (-.10, -.55 - .25 * fl, .55), (.9, 0, .1), pole=(-1, .2, -.5)); feeder(t, dict(hand_r=h, fingers_r="fist", arm_l=dict(swing=12, out=14 + 16 * fl, elbow=30)), turn=104, face=("smile", "laugh", S(t, g2, 2)), lean=-5 + 13 * fl, head_nod=-10, head_turn=-10, blink=people.blinks(t))
    M = Matrix(p.M["hand_r"].tolist()); c = M @ Vector((.030, -.005, -.080)); ax = Vector((.12 + .5 * fl, .10, 1)).normalized(); q0 = ax.to_track_quat("Z", "Y"); see("cone"); G["props"]["cone"].matrix_world = Matrix.LocRotScale(c + ax * .11, q0, Vector((1.12,) * 3))
    for i, s in enumerate(throws):
        i2 = 1 - i; top = c + ax * (.11 + .115 + .165 * i2); x = lin(t, s, s + T1); goal = Vector((-.25, .75, .75)); pos = top.lerp(goal, x); pos.z += .16 * 4 * x * (1 - x)   # a low arc: past the cheek and in front of the dark mouth, never over an eye
        if x < 1: put(f"scoop{i2}", pos, (x * 5, 0, 0) if x > 0 else q0.to_euler()[:], 1.12 + .5 * x)
    who("milo", t, cheer(t) if t > g2 else {**both(lambda s: hand(s * .10, -.16, .14, (-s * .5, -.3, .8), (-s, 0, 0)))}, NOP, at=BY, turn=150, face="laugh", head_turn=14, blink=0)
    cam(u, ((-.35, -8.3, 1.30), (.05, 0, 1.45), 27), FEAST, H2=((-.25, -7.8, 1.30), (.05, 0, 1.48)), V2=((.0, -9.15, 2.38), (.0, 0, 1.86)), f=6, focus=(-.5, -2.5, 1.3), drop=.0); gold((-.9, -3.6, 1.2), .8, r=2.8)
FEAST = ((.0, -9.5, 2.4), (.0, 0, 1.84), 38)   # upright: its face is as wide as the picture, the people stand in the lower third
@shot(lerp(e("two scoops"), w("It ate the"), .35))
def s_truck(t, u, a, b):
    """it has already looked. The tongue goes round the truck and pulls tight: the truck squashes and tips. The whole head rises and the mouth opens higher than the truck, and only then it goes in, under the lip and down.
    On the word "truck" the lips are shut: a line, two full cheeks, a puff of dust. Then one swallow, and a lump goes down"""
    ex, ey = EAT["x"], EAT["y"]; out = a + bt(.1); hit = lerp(w("It ate the"), w("ate the"), .75); pull = lerp(w("ate the"), w("the truck"), .10); inn = lerp(w("the truck"), w("truck", 0), .55); shut = lerp(w("truck", 0), e("truck", 0), .06); swallow = lerp(shut, b, .30)
    kout = lerp(.10, 1, S(t, out, (hit - out) / BEAT)); lift = S(t, hit - bt(.1), .8); k = lin(t, pull, inn) ** 1.4; shutk = S(t, inn - bt(.05), (shut - inn) / BEAT + .05); sq = S(t, hit - bt(.15), .7) * (1 - .55 * S(t, pull + bt(.2), 1)); d = max(0, t - swallow) / bt(1); go = lin(t, swallow, b + bt(.1)); gape = S(t, hit - bt(.9), 1.4) * (1 - S(t, shut - bt(.3), .9))
    wk = 1.12 + .32 * gape + .05 * hump(t, shut - bt(.3), 1.6); g = lerp(1, .56, smooth(k * 1.55)); x, y = lerp(ex, .0, smooth(k * 1.6)), lerp(ey, .75, k); pitch = .16 * lift * (1 - k) + .75 * smooth((k - .55) / .45); roll_ = .17 * lift * (1 - smooth(k * 1.4))
    z = lerp(T.height(ex, ey), .50, smooth(k / .5)) + .12 * lift * (1 - k) - 1.75 * smooth((k - .55) / .45); there = t < inn + bt(.1)
    tk = dict(x=x, y=y, turn=EAT["turn"], scale=TS) if there else FAR; M = Matrix.Translation((x, y, z)) @ Matrix.Rotation(lerp(EAT["turn"], 0, k), 4, "Z") @ Matrix.Rotation(-pitch, 4, "X") @ Matrix.Rotation(roll_, 4, "Y") @ Matrix.Diagonal((TS * g * (1 - .13 * sq), TS * g * (1 + .04 * sq), TS * g * (1 + .09 * sq), 1))
    # the tongue goes down its left side, round the back and up the right side: all of it is measured on the truck, close to the tin, so it stays wrapped while the truck is pulled in
    pd = .125 / (TS * g); sx_, by_ = .795 + pd, 1.42 + pd   # the thickness of the tongue doesn't shrink with the truck: so its middle line stays just that far outside the wings and the bumper, all the way in
    lick = (kout * (1 - smooth((k - .80) / .20)), *[c for q in ((-sx_ - .06, 1.30, .52), (-sx_, .30, .60), (-sx_, -.95, .74), (-sx_ + .10, -by_ + .06, .80), (-.40, -by_ - .02, .84), (.35, -by_ - .02, .92), (sx_ - .10, -by_ + .06, .97), (sx_, -.95, 1.02), (sx_ - .02, -.10, 1.12)) for c in M @ Vector(q)]) if there else None
    full = shutk * (1 - .62 * S(t, swallow, .9)); face = dict(open=lerp(lerp(.70, 1.30, S(t, out - bt(.2), 1.0)), .08, shutk), tongue=.5 * (1 - shutk), side=.4 * (1 - S(t, a, .8)), pupil=.80, cheek=.5 + 2.9 * full, smile=lerp(.9, .5, gape), narrow=lerp(.02, .75, shutk), wake=wk)
    if lick and kout > 0: face["lick"] = lick
    if go > 0: face["lump"] = (lerp(-1.3, -6.2, go), .50 * smooth(go * 3), .95)
    street(t, truck=tk, mood="happy", blink=.90 * hump(t, swallow - bt(.45), 1.7), look=(x + .5, y + .2, 2.7) if there else (0, -7, 3.0), face=face, **{**DAY, "cars": {0: CAR_L if not VERT else (-1.55, -7.0, 0.0)}})
    puff(t, shut, (.55, -2.7, T.height(.55, -2.7) + .32), .62, 2.6, .55, .085)
    if there: T.truck.root.matrix_world = M; rope(0, .1 * k)
    up = .16 * hump(t, shut - bt(.1), 1.1)
    def off(n, at, turn): q = feet(G["cast"][n], *at, turn); [q[f].update(lift=up, pitch=24 * min(1, up * 9)) for f in ("foot_l", "foot_r")]; q["pos"] = (*q["pos"][:2], q["pos"][2] + up); q["hip"] = (0, 0, 0); return q
    h = dict(hand_l=hand(.26, -.20, .36, (.2, -.6, .6), (-.7, -.3, 0)), hand_r=hand(-.26, -.20, .36, (-.2, -.6, .6), (.7, -.3, 0)), fingers_l="open", fingers_r="open"); feeder(t, off("man", FEED, 118), h, at=None, face=("laugh", "terrified", S(t, out, .8)), turn=118, lean=-10 * S(t, out, 1), look_at=(x, y, 1.0) if there else (0, -1, 1), blink=0); who("milo", t, off("milo", BY, 140), cheeks(1), NOP, face=("laugh", "terrified", S(t, out, .8)), blink=0)
    j = .06 * math.sin(11 * d) * math.exp(-1.8 * d) * (d > 0); cam(u, ((-.60, -10.0, 1.62), (.12, 0, 1.55 + j), 27), ((.0, -9.5, 2.4), (.0, 0, 1.94 + j), 36), H2=((-.52, -9.6, 1.58), (.12, 0, 1.55 + j)), V2=((.0, -9.3, 2.4), (.0, 0, 1.94 + j)), f=6, focus=(0, -3, 1.0), drop=.0); gold((-1.4, -3.6, 1.2), .8, r=2.8)
@shot(lerp(e("truck", 0), w("And then it"), .12))
def s_bell(t, u, a, b):
    """what is left. He stares straight ahead, then he looks at the bell. It says one tiny "ding". He looks at us and blinks once, slowly"""
    q = lambda k: lerp(a, b, k); down, ding, us = q(.28), q(.50), q(.66); s2 = S(t, us, .7); s1 = S(t, down, .7) * (1 - s2); dg = max(0, t - ding) / bt(1); street(t, truck=FAR, mood="chew", chew=(t - a) / bt(2.6), look=(-.5, -7, 3.0), face=dict(cheek=lerp(1.9, 1.2, u)), **DAY); p = G["cast"]["man"]; s = 13 * math.sin(2 * math.pi * dg / 1.1) * math.exp(-dg / 1.0); x, y = MAN_V if VERT else (-.62, -4.35)
    f = people.Faces([(a, dict(people.MOODS["surprised"], mw=.015, mu=.006, md=.008, es=1.14)), (down, dict(people.MOODS["puzzled"], es=1.05), bt(.6)), (us,dict(people.MOODS["guilty"], mw=.026, mu=0, md=0, ms=-.25, es=1.1), bt(.6))])(t)
    feeder(t, dict(hand_l=hand(.30, -.23, .30, (.1, -.45, .8), (-.95, 0, 0), pole=(1, .2, -.7)), fingers_l="fist"), at=(x, y), turn=6, face=f, blink=hump(t, q(.78), 1.0), head_turn=17 * s1 - 2 * s2, head_nod=12 * s1 + 1, look=(.55 * s1, .10 * (1 - s1) * (1 - s2) - .75 * s1)); m = Matrix(p.M["hand_l"].tolist()); q = m @ Vector((-.026, 0, -.082))
    G["props"]["bigbell"].matrix_world = Matrix.Translation(q) @ Matrix.Rotation(math.radians(s), 4, "Y") @ Matrix.Scale(TS * 1.0, 4) @ Matrix.Translation((0, 0, .02)); [town.hide(o, False) for o in G["bigbell"]]
    cam(u, ((.55, -7.35, 1.18), (.10, -2.0, 1.36), 33), ((.0, -9.0, 2.1), (.0, 0, 1.82), 35), H2=((.48, -7.1, 1.18), (.10, -2.0, 1.38)), V2=((.0, -8.75, 2.1), (.0, 0, 1.84)), f=5, focus=(x, y, 1.3), drop=.0); rig((x, y, 1.3), key=1.15, rim=.6, fill=.8, side=.45, kc=(1, .88, .74), rc=GOLD)
MAN_V, CAR_L = (-.45, -4.9), (-2.62, -7.7, 0.0)   # where he stands upright; the parked car that gets lifted

# ----------------------------------------------------------------------------- 15  and back to sleep
@shot(e("then"))
def s_sleep(t, u, a, b):
    """the picture we started with. The eyes close, the covers slide back, the car goes up and down"""
    # shut first, and then more than a second to sink
    a = w("then it went"); lump = swell(t); lump = (lump[0], lump[1] * S(t, w("right back"), 5), lump[2]); k = lin(t, w("went right"), e("sleep") + bt(1.0)); k = k * k * (3 - 2 * k); s0 = e("then"); still = lerp(s0, w("went right"), .85); lid = S(t, s0 - bt(.4), 2.0); cv = 1 - span(t, w("to sleep"), e("sleep") + bt(1.9)); wk = 1 - k; street(t, mood={"puppy": wk, "asleep": k} if 0 < k < 1 else ("puppy" if k == 0 else "asleep"), covers=max(0.0, cv), blink=.965 * lid, face=dict(open=.05 * (1 - span(t, s0, still)), gums=float(t < still), paint=1.0 if t < still else lin(t, still, e("right back")), tongue=0, smile=.75, narrow=1.0, wake=.95 * wk, tip=5 * wk, glow=.8 * (1 - lid), lump=lump, cute=1 - span(t, s0, lerp(still, e("right back"), .5))) if k < 1 else dict(lump=lump), look=(0, -4, 1))
    first_picture(t - LEN, S(t, w("sleep") - bt(1), 2.4), ("smile", "whisper", S(t, w("sleep") - bt(1), 2.4))); H, V = OPEN_H, OPEN_V; m = span(t, a + bt(1.0), LEN)   # it starts beside him, so that nothing stands in front of the two eyes when they fall shut
    cam(m, ((.86, -9.2, .95), (.10, 1.0, 1.42), 29), ((-.26, -9.6, 1.0), (.30, 0.0, 1.10), 25), H2=H, V2=V, f=2.8, focus=(*hush_spot(), .9), drop=lerp(-.085, OPEN_DROP, m)); rig((*hush_spot(), .95), key=1.0, rim=1.4, fill=1.5, side=-1); car_light(max(.01, m))
