"""The security office at 3 in the morning, its nine monitors, and what the nine cameras see.

  st = office.build()            st.real   the office Bob sits in          (an Office)
                                 st.copy   the second office, 60 m away, the one camera seven films (an Office)
                                 st.mon    nine numbers 0..1, monitor 1..9 on or off (between 0 and 1 the picture opens like an old tube)
                                 st.lev, st.dust   nine numbers each: brightness of the picture, dirt and reflections on the glass (1 = normal)
                                 st.update(t)   call it once per frame, after setting things
World: Bob sits at (0, .30) and looks at the monitors in +y. x right, z up, metres. The window with the rain, the clock and the door are behind him.

Office controls (both offices have their own):
  chair = degrees, chair_pos = (x, y)          180 = looks at the monitors, the same number as Bob's turn
  mug = (x,y,z, rx,ry,rz)                      None = its place on the desk
  receiver = (x,y,z, rx,ry,rz)                 None = on the phone; the cord follows by itself
  plug = 0..1  or  plug_at = (x,y,z,rx,ry,rz)  0 in the socket, 1 pulled out 12 cm; plug_at = anywhere, the cable follows
  lamp = 0..1,  window = 0..1 (light of the street),  clock = hours, for example 3.12
  grip("mug" | "phone" | "plug" | "desk_r" | "desk_l")   -> a dict for bob.c.hand_r / hand_l, at the place where that thing is NOW
  at_ear(bob, "l")                                      -> receiver position for Bob's left ear (call bob.update() first)
  wild(0, 1, 2)                                         hides monitor columns from the camera only, for shots of Bob's face; wild() shows them again
The screens are ray portals: a ray that hits the glass goes on from the lens of that camera, so every screen is real 3D and any second renders alone."""
import bpy, math, numpy as np
from mathutils import Vector, Matrix, Euler
import kit, look as L
from look import ss, wob, rot, TAU

COPY = np.array([0., -60., 0.]); X0, Y0, Y1, H = 1.90, -1.70, 1.76, 2.50        # half width, back wall (window), front wall (monitors), height
SEAT = (0., .30); DESK = .74
CAM7 = ((1.60, -1.40, 2.28), (-.26, .72, .80))
MUG = (.35, .765, DESK + .001, 0, 0, 18); PHONE = (-.60, .775, DESK, 0, 0, 24); PLUG = (-.80, .640, .56); PK = 1.3      # PK: the plug is a third larger than life, like his hands
WRAP = (60,-.047, .018, .033)                # hand round the plug: roll about its axis (degrees), place along it, and the axis of the plug as seen from the palm (towards the fingers, below)

_m = {}
def M(k):
    """materials, made once, shared by both offices"""
    if k in _m: return _m[k]
    f = dict(
        case=lambda: L.plastic("case", (.40, .375, .315), .42, .6, .7, .0004), case2=lambda: L.plastic("case dark", (.050, .050, .052), .42, .45, .8, .0004), black=lambda: L.plastic("black", (.014, .014, .016), .36, .4, .7, .0002), phone=lambda: L.plastic("phone", (.30, .040, .026), .26, .45, .9, .00006, .5, .4),
        rubber=lambda: L.plastic("rubber", (.013, .013, .014), .55, .5, .3, .0002), cream=lambda: L.plastic("cream", (.62, .56, .44), .3, .5, .5, .00005), steel=lambda: L.metal("steel"), dark=lambda: L.metal("dark steel", (.22, .22, .23), .4), brass=lambda: L.metal("brass", (.72, .52, .25), .3), chrome=lambda: L.metal("chrome", (.8, .8, .8), .12),
        rack=lambda: L.painted("rack", (.075, .085, .090), chips=.9), cab=lambda: L.painted("cabinet", (.150, .185, .165), chips=.6), lampm=lambda: L.painted("lamp green", (.030, .105, .075), chips=.55, rough=.28), lampin=lambda: kit.plain("lamp inside", (.80, .74, .60), .5), radi=lambda: L.painted("radiator", (.50, .48, .42), chips=.5, rust=.8), wframe=lambda: L.painted("window frame", (.36, .36, .33), chips=.7, rust=.6), red=lambda: L.painted("red paint", (.42, .022, .016), chips=.4, rough=.3), doorm=lambda: L.painted("door", (.115, .150, .165), chips=.35, rough=.38),
        paper=lambda: L.paper("paper"), form=lambda: L.paper("form", (.72, .74, .70), 18), ruled=lambda: L.paper("ruled", (.74, .72, .62), 24, ruled=True, stain=False), yellow=lambda: L.paper("note", (.74, .60, .16), 6, (.05, .05, .2), False), pink=lambda: L.paper("note pink", (.72, .27, .27), 6, (.05, .05, .1), False), card=lambda: L.cloth("cardboard", (.36, .24, .13), (.42, .29, .165), .006, .8, 0., False),
        ink=lambda: kit.plain("ink", (.02, .02, .025), .6), hole=lambda: kit.plain("hole", (.0015, .0015, .0015), .9), tapey=lambda: L.plastic("yellow tape", (.62, .47, .06), .5, .5, .3, .0001), white=lambda: kit.plain("white print", (.66, .66, .62), .6), leaf=leaf_mat, soil=lambda: L.cloth("soil", (.030, .018, .010), (.06, .04, .025), .01, 1., 0, False), clay=lambda: L.painted("clay", (.40, .155, .080), (.5, .3, .2), .8, .3, 1., .0006), wood=wood_mat, desk=desk_mat, wall=wall_mat, floor=floor_mat, ceil=lambda: L.plastic("ceiling", (.30, .30, .275), .85, .8, 0, .0012, .2), seat=lambda: L.cloth("seat cloth", (.200, .050, .022), (.300, .085, .038), .0042, .9, .08, False), cork=lambda: L.cloth("cork", (.26, .15, .075), (.42, .27, .15), .013, .9, 0, False), rain_coat=lambda: L.plastic("raincoat", (.33, .20, .018), .35, .5, .2, .0003, .5, .3),
        led_g=lambda: L.glow("led g", (.1, 1., .25), 9), led_r=lambda: L.glow("led r", (1., .05, .02), 14), bulb=lambda: L.glow("bulb", (1., .66, .34), 45), coffee=lambda: L.plastic("coffee", (.018, .008, .004), .1, 0, 0, 0, .5, .4), glaze=glaze_mat, donut=lambda: L.plastic("donut", (.42, .20, .065), .55, .5, 0, .0008), icing=lambda: L.plastic("icing", (.50, .10, .16), .22, .2, 0, .0002, .5, .4), pane=pane_mat, drop=drop_mat, street=street_mat, rainm=lambda: L.glow("rain", (.45, .60, .85), .10), tile=lambda: L.plastic("tile", (.36, .36, .33), .3, .7, .4, .0003), concrete=lambda: L.painted("concrete", (.22, .215, .20), (.12, .12, .11), .8, .5, .0, .0012), tarmac=tarmac_mat, yell=lambda: L.painted("yellow paint", (.50, .34, .03), chips=1.), carp=lambda: L.plastic("car paint", (.055, .11, .16), .22, .2, .2, 0, .5, 1.), glassd=lambda: L.plastic("dark glass", (.012, .016, .018), .06, .3, .1, 0), osd=lambda: L.glow("on screen text", (.75, 1., .80), 1.7))
    L.Mat.baked = True; _m[k] = f[k](); L.Mat.baked = False; return _m[k]

def led_mat(k):
    """the power light of monitor k + 1; Station.update switches it with the monitor"""
    if ("led", k) not in _m: _m["led", k] = L.glow(f"led {k + 1}", (.1, 1., .25), 9)
    return _m["led", k]
def socket_led():
    """the red light on the socket: it burns only while the plug is in (Station.power)"""
    if "led s" not in _m: _m["led s"] = L.glow("led socket", (1., .05, .02), 14)
    return _m["led s"]

# ---------------------------------------------------------------- special materials
def leaf_mat():
    m = L.Mat("leaf"); n = m.n; m.set(Base_Color=n.mix(m.step(m.noise(30, 3), .35, .7), (.030, .105, .028), (.085, .19, .045)), Roughness=.38, Subsurface_Weight=.15, Subsurface_Scale=.004); m.bump(m.noise(120, 3), .0006); return m.m
def wood_mat():
    m = L.Mat("wood"); n = m.n; g = m.noise(9, 6, .6, (1, 9, 9), dist=.8); f = m.noise(60, 3, .5, (1, 18, 18)); c = n.mix(m.step(g, .3, .7), (.115, .055, .026), (.27, .145, .070)); c = n.mix(m.m2("MULTIPLY", f, .4), c, (.06, .028, .014)); m.set(Base_Color=c, Roughness=m.m2("ADD", m.m2("MULTIPLY", f, .25), .3)); m.bump(f, .0004); return m.m
def desk_mat():
    """dark linoleum top, worn pale where the arms lie, with rings of many nights of coffee"""
    m = L.Mat("desk top"); n = m.n; s = n("SeparateXYZ", Vector=m.p); x, y, z = s.outputs; big = m.noise(3.2, 6, .62); fine = m.noise(220, 3); c = n.mix(m.step(big, .35, .7), (.060, .066, .058), (.095, .098, .082)); c = n.mix(m.m2("MULTIPLY", fine, .30), c, (.14, .14, .12))
    wear = m.m2("MULTIPLY", m.step(y, .95, .64), m.m2("MULTIPLY", m.step(m.m2("ABSOLUTE", x), .75, .15), m.step(m.noise(14, 6, .7), .38, .62))); c = n.mix(m.m2("MULTIPLY", wear, .55), c, (.21, .185, .14)); scr = m.scratches(9, .05, 2); c = n.mix(m.m2("MULTIPLY", scr, .55), c, (.27, .25, .20)); rings = None
    for cx, cy, r, a in ((.30, .725, .041, .9), (.362, .742, .040, .7), (.20, .80, .041, .5), (-.12, .70, .040, .55), (.46, .70, .039, .8), (-.36, .79, .041, .5)):
        d = n("VectorMath", operation="DISTANCE", i0=n("CombineXYZ", X=x, Y=y, Z=0.).outputs[0], i1=(cx, cy, 0)).outputs["Value"]; e = m.step(m.m2("ABSOLUTE", m.m2("SUBTRACT", d, r)), .0008, .0034, a, 0); e = m.m2("MULTIPLY", e, m.step(m.noise(26, 3, off=cx * 9), .36, .56)); f = m.step(d, r - .004, r, .16 * a, 0); e = m.m2("MAXIMUM", e, f); rings = e if rings is None else m.m2("MAXIMUM", rings, e)
    c = n.mix(rings, c, (.040, .017, .007)); rg = m.m2("ADD", m.m2("MULTIPLY", big, .30), .20); rg = m.m2("ADD", rg, m.m2("MULTIPLY", m.step(m.noise(17, 5, .7), .45, .7), .16)); rg = m.m2("SUBTRACT", rg, m.m2("MULTIPLY", rings, .10)); m.set(Base_Color=c, Roughness=rg, Specular_IOR_Level=.5); m.bump(fine, .00018); m.bump(m.m2("MULTIPLY", scr, -1.), .0003); return m.lite((.10, .10, .085))
def wall_mat():
    """green oil paint below, tired cream above, damp and scuffed"""
    m = L.Mat("wall"); n = m.n; z = n("SeparateXYZ", Vector=m.p).outputs[2]; big = m.noise(1.6, 6, .62); mid = m.noise(8, 6, .65); run = m.noise(5, 5, .6, (1, 1, .10)); lo = m.step(m.m2("ADD", z, m.m2("MULTIPLY", m.noise(40, 2), .006)), 1.118, 1.122, 1, 0); a = n.mix(m.step(big, .35, .7), (.37, .345, .270), (.27, .25, .19)); b = n.mix(m.step(big, .35, .7), (.105, .165, .135), (.070, .115, .095)); c = n.mix(lo, a, b)
    c = n.mix(m.m2("MULTIPLY", m.step(run, .48, .72), .45), c, (.10, .085, .055)); chip = m.step(m.m2("ADD", m.noise(11, 8, .7), m.m2("MULTIPLY", m.step(z, 1.0, .0), .05)), .725, .732); c = n.mix(chip, c, (.36, .34, .30)); c = n.mix(m.m2("MULTIPLY", m.step(z, .22, .05), .6), c, (.03, .03, .028)); st = m.step(m.m2("ABSOLUTE", m.m2("SUBTRACT", z, 1.12)), .008, .010, 1, 0); c = n.mix(m.m2("MULTIPLY", st, .8), c, (.035, .045, .040))
    m.set(Base_Color=c, Roughness=n.mix(lo, .8, m.m2("ADD", m.m2("MULTIPLY", mid, .3), .20)), Specular_IOR_Level=.4); m.bump(m.noise(190, 3), .0007); m.bump(mid, .002); m.bump(m.m2("MULTIPLY", chip, -1.), .0010); return m.lite((.20, .22, .175))
def floor_mat():
    m = L.Mat("floor"); n = m.n; s = n("SeparateXYZ", Vector=m.p); q = .305; u, v = (m.m2("DIVIDE", a, q) for a in s.outputs[:2]); cell = n("CombineXYZ", X=m.m2("FLOOR", u), Y=m.m2("FLOOR", v), Z=0.).outputs[0]; r = n("TexWhiteNoise", Vector=cell).outputs[0]; ch = m.m2("MODULO", m.m2("ADD", m.m2("FLOOR", u), m.m2("ADD", m.m2("FLOOR", v), 100.)), 2.); fu, fv = (m.m2("ABSOLUTE", m.m2("SUBTRACT", m.m2("FRACT", a), .5)) for a in (u, v)); gap = m.step(m.m2("MAXIMUM", fu, fv), .4925, .4965)
    big = m.noise(2.2, 6, .65); mar = m.noise(22, 6, .7, (1, 2.4, 1), dist=1.5); c = n.mix(ch, (.155, .150, .125), (.062, .072, .066)); c = n.mix(m.m2("MULTIPLY", r, .35), c, (.085, .078, .062)); c = n.mix(m.m2("MULTIPLY", m.step(mar, .5, .7), .35), c, (.21, .20, .17)); c = n.mix(m.m2("MULTIPLY", m.step(big, .42, .72), .6), c, (.045, .040, .032)); sc = m.scratches(5, .05, 8); c = n.mix(m.m2("MULTIPLY", sc, .4), c, (.02, .02, .02)); c = n.mix(gap, c, (.016, .014, .012)); m.set(Base_Color=c, Roughness=m.m2("ADD", m.m2("MULTIPLY", big, .5), .06), Specular_IOR_Level=.5); m.bump(m.m2("MULTIPLY", gap, -1.), .0012); m.bump(m.noise(6, 3), .003); return m.lite((.10, .10, .085))
def tarmac_mat():
    m = L.Mat("tarmac"); n = m.n; w = m.step(m.noise(.55, 4, .55), .44, .56); g = m.noise(70, 3, .7); m.set(Base_Color=n.mix(w, n.mix(g, (.030, .031, .033), (.085, .085, .083)), (.012, .013, .015)), Roughness=n.mix(w, .75, .05)); m.bump(m.m2("MULTIPLY", g, m.m2("SUBTRACT", 1., w)), .006); return m.m
def glaze_mat():
    m = L.Mat("mug glaze"); n = m.n; z = n("SeparateXYZ", Vector=m.p).outputs[2]; dr = m.m2("MULTIPLY", m.step(m.noise(16, 2, .5, (1, 1, .05)), .60, .68), m.step(z, .045, .09)); c = n.mix(m.step(m.noise(420, 2), .66, .70), (.62, .585, .50), (.20, .12, .07)); c = n.mix(m.step(m.m2("ADD", z, m.m2("MULTIPLY", m.noise(30, 2), .004)), .0868, .0880), c, (.040, .085, .125)); c = n.mix(m.m2("MULTIPLY", dr, .75), c, (.13, .055, .02)); m.set(Base_Color=c, Roughness=m.m2("ADD", m.m2("MULTIPLY", m.noise(20, 4), .22), .06), Coat_Weight=.4, Coat_Roughness=.06); m.bump(m.noise(35, 2), .0005); return m.m
def pane_mat():
    """window glass: a clean mirror for the monitors, dirt where nobody wipes"""
    m, n = kit.mat("window glass"); tc = n("TexCoord").outputs["Object"]; f = n("Fresnel", IOR=1.5); g = n("BsdfGlossy", Color=(1, 1, 1, 1), Roughness=.015); t = n("BsdfTransparent", Color=(.92, .96, .95, 1)); d = n("BsdfDiffuse", Color=(.35, .36, .33, 1)); mx = n("MixShader"); n.link(f.outputs[0], mx.inputs[0]); n.link(t.outputs[0], mx.inputs[1]); n.link(g.outputs[0], mx.inputs[2]); a = n("TexNoise", Vector=tc, Scale=5., Detail=6., Roughness=.7).outputs[0]; m2 = n("MixShader"); n.link(n.math("ADD", n.math("MULTIPLY", n.ramp(a, ((.45, 0), (.8, 1))), .10), .012), m2.inputs[0]); n.link(mx.outputs[0], m2.inputs[1]); n.link(d.outputs[0], m2.inputs[2]); n.link(m2.outputs[0], n("OutputMaterial").inputs[0]); return m
def drop_mat():
    m, n = kit.mat("rain drop"); f = n("Fresnel", IOR=1.33); g = n("BsdfGlossy", Color=(.5, .5, .5, 1), Roughness=.32); r = n("BsdfRefraction", Color=(.8, .8, .8, 1), Roughness=.32, IOR=1.33)          # a little rough: razor-sharp drops far out of focus only sparkle with noise; mx = n("MixShader"); n.link(f.outputs[0], mx.inputs[0]); n.link(r.outputs[0], mx.inputs[1]); n.link(g.outputs[0], mx.inputs[2]); n.link(mx.outputs[0], n("OutputMaterial").inputs[0]); return m
def street_mat():
    """the other side of the yard: black houses, a few lit windows, wet haze"""
    m, n = kit.mat("street"); s = n("SeparateXYZ", Vector=n("TexCoord").outputs["Object"]); x, z = s.outputs[0], s.outputs[2]; mt = n.math; hs = mt("ADD", 1.25, mt("MULTIPLY", n("TexWhiteNoise", noise_dimensions="1D", W=mt("FLOOR", mt("DIVIDE", x, 2.3))).outputs[0], 1.9)); house = n.ramp(mt("ADD", mt("SUBTRACT", hs, z), .5), ((.44, 0), (.56, 1))); u, v = mt("DIVIDE", x, .52), mt("DIVIDE", z, .66); cell = n("CombineXYZ", X=mt("FLOOR", u), Y=mt("FLOOR", v), Z=3.); wn = n("TexWhiteNoise", Vector=cell.outputs[0]); on = mt("MULTIPLY", mt("GREATER_THAN", wn.outputs[0], .84), mt("ADD", .08, mt("MULTIPLY", mt("FRACT", mt("MULTIPLY", wn.outputs[0], 37.)), .42))); soft_ = lambda a, w: n.ramp(mt("ABSOLUTE", mt("SUBTRACT", mt("FRACT", a), .5)), ((w - .11, 1), (w + .11, 0))); fr = mt("MULTIPLY", soft_(u, .22), soft_(v, .27))
    sky = n.mix(n.ramp(mt("DIVIDE", z, 6.), ((.15, 0), (1, 1))), (.040, .058, .088), (.007, .012, .024)); wc = n.mix(wn.outputs[1], (1.0, .50, .16), (.55, .75, .95)); hou = n.mix(mt("MULTIPLY", fr, on), (.0045, .006, .010), wc); lit = n.mix(house, sky, hou)
    for lx, lz, r_, c_, s_ in ((-4.6, 2.55, .11, (1., .42, .10), 3.), (-1.6, 2.15, .085, (1., .40, .10), 2.6), (1.2, 2.4, .10, (1., .43, .12), 3.), (-7.6, 2.2, .085, (1., .4, .1), 2.4), (-5.6, 1.75, .06, (1., .42, .1), 2.), (-.6, 1.6, .06, (1., .42, .1), 2.), (-2.75, 1.02, .075, (1., .03, .015), 5.), (-2.40, 1.02, .075, (1., .03, .015), 5.), (.1, 1.55, .08, (.2, 1., .5), 2.)):       # street lamps, a car, a chemist: soft discs with a halo in the wet air
        d = mt("SQRT", mt("ADD", mt("POWER", mt("ABSOLUTE", mt("SUBTRACT", x, lx)), 2.), mt("POWER", mt("ABSOLUTE", mt("SUBTRACT", z, lz)), 2.))); g = mt("ADD", mt("MULTIPLY", n.ramp(d, ((r_ * .8, 1), (r_ * 1.1, 0))), s_), mt("DIVIDE", .0011 * s_, mt("ADD", mt("MULTIPLY", d, d), .025))); lit = n.mix(1., lit, n.mix(1., c_, g, "MULTIPLY"), "ADD")
    e = n("Emission", Color=lit, Strength=1.0); n.link(e.outputs[0], n("OutputMaterial").inputs[0]); m.cycles.emission_sampling = "NONE"; return m

def screen_mat(k, pos, target, tanx, gain):
    """the window into camera k. All ray maths happens in the shader: uv on the tube -> a ray from the lens"""
    pos, target = Vector(pos), Vector(target); q = (target - pos).to_track_quat("-Z", "Y").to_matrix(); R_, U_, F_ = q.col[0], q.col[1], -q.col[2]
    m, n = kit.mat(f"screen {k}"); mt = n.math; vm = lambda op, a, b=None, **kw: n("VectorMath", operation=op, i0=a, **({"i1": b} if b is not None else {}), **kw)
    val = {}
    for nm, d in (("on", 1.), ("time", 0.), ("lev", 1.), ("dust", 1.)): v = n("Value"); v.outputs[0].default_value = d; val[nm] = v.outputs[0]
    s = n("SeparateXYZ", Vector=n("Attribute", attribute_name="scr").outputs["Vector"]); u, v = s.outputs[0], s.outputs[1]; on, tm = val["on"], val["time"]                      # -1..1
    op = n("MapRange", interpolation_type="SMOOTHSTEP"); n.link(on, op.inputs[0]); op.inputs[1].default_value = .15; op.inputs[2].default_value = .95; open_ = mt("ADD", op.outputs[0], .004); vs = mt("DIVIDE", v, open_)
    line = mt("FLOOR", mt("MULTIPLY", v, 120.)); jit = n("TexWhiteNoise", noise_dimensions="2D", Vector=n("CombineXYZ", X=line, Y=mt("FLOOR", mt("MULTIPLY", tm, 25.)), Z=0.).outputs[0]).outputs[0]; uj = mt("ADD", u, mt("MULTIPLY", mt("SUBTRACT", jit, .5), .0045)); r2 = mt("ADD", mt("MULTIPLY", u, u), mt("MULTIPLY", v, v)); bar = mt("ADD", 1., mt("MULTIPLY", r2, .09)); px, py = mt("MULTIPLY", mt("MULTIPLY", uj, bar), tanx), mt("MULTIPLY", mt("MULTIPLY", vs, bar), tanx * .75)
    d = vm("ADD", vm("ADD", vm("SCALE", tuple(R_), Scale=px).outputs[0], vm("SCALE", tuple(U_), Scale=py).outputs[0]).outputs[0], tuple(F_)); d = vm("NORMALIZE", d.outputs[0])
    scan = mt("ADD", .80, mt("MULTIPLY", mt("SINE", mt("MULTIPLY", v, 120. * TAU)), .20)); roll = mt("FRACT", mt("ADD", mt("MULTIPLY", v, .5), mt("MULTIPLY", tm, .11 + .013 * k))); hum = mt("ADD", 1., mt("MULTIPLY", n.ramp(roll, ((0, 0), (.78, 0), (.9, 1), (1, 0))), .16)); r2h = mt("MULTIPLY", r2, .5); vig = n.ramp(r2h, ((.12, 1), (.45, .80), (.95, .30))); g1 = mt("MULTIPLY", mt("MULTIPLY", scan, hum), vig)
    edge = mt("LESS_THAN", mt("ABSOLUTE", vs), 1.); lit = mt("MULTIPLY", mt("GREATER_THAN", on, .02), edge); boost = mt("DIVIDE", 1., mt("ADD", mt("MULTIPLY", open_, .85), .15)); g1 = mt("MULTIPLY", mt("MULTIPLY", mt("MULTIPLY", g1, lit), mt("MINIMUM", boost, 3.)), val["lev"])
    # grain: a fresh pattern 25 times a second, stronger in the dark like a cheap sensor
    gx = n("CombineXYZ", X=mt("FLOOR", mt("MULTIPLY", u, 170.)), Y=line, Z=mt("FLOOR", mt("ADD", mt("MULTIPLY", tm, 25.), k * 37.))); nz = n("TexWhiteNoise", Vector=gx.outputs[0]).outputs[0]; g2 = mt("MULTIPLY", g1, mt("ADD", .84, mt("MULTIPLY", nz, .32))); col = n.mix(1., (.80 * gain, 1.10 * gain, .86 * gain), g2, "MULTIPLY")
    p = n("BsdfRayPortal"); n.link(col, p.inputs["Color"]); n.link(n("CombineXYZ", X=pos.x, Y=pos.y, Z=pos.z).outputs[0], p.inputs["Position"]); n.link(d.outputs[0], p.inputs["Direction"]); black = n("Emission", Color=(.55, 1., .72, 1), Strength=mt("MULTIPLY", g1, mt("ADD", .010, mt("MULTIPLY", mt("POWER", nz, 3.), .045)))); pic = n("AddShader"); n.link(p.outputs[0], pic.inputs[0]); n.link(black.outputs[0], pic.inputs[1])
    # the glass of the tube: grey when off, dust, finger marks, a soft mirror
    tc = n("TexCoord").outputs["Object"]; sm = n("TexNoise", Vector=n("Mapping", Vector=tc, Rotation=(.3, 1.1, .4), Scale=(1, 1, .3), Location=(k * 3.1, 0, 0)).outputs[0], Scale=13., Detail=5., Distortion=1.4).outputs[0]; wv = n("TexWave", Vector=n("Mapping", Vector=tc, Location=(k * 1.7, 0, k * .9)).outputs[0], wave_type="RINGS", rings_direction="SPHERICAL", Scale=160., Distortion=6., Detail=1.); fp = mt("MULTIPLY", wv.outputs["Fac"], n.ramp(n("TexNoise", Vector=tc, Scale=48. + k, Detail=0.).outputs[0], ((.68, 0), (.74, 1)))); smear = mt("MAXIMUM", n.ramp(sm, ((.48, 0), (.78, 1))), fp)
    dust = n("BsdfDiffuse", Color=(.42, .42, .38, 1)); gray = n("BsdfDiffuse", Color=n.mix(val["dust"], (0, 0, 0), (.030, .036, .034))); spk = n.ramp(n("TexNoise", Vector=tc, Scale=420., Detail=1.).outputs[0], ((.66, 0), (.72, 1))); a1 = n("AddShader"); n.link(pic.outputs[0], a1.inputs[0]); n.link(gray.outputs[0], a1.inputs[1]); m1 = n("MixShader"); n.link(mt("MULTIPLY", mt("ADD", mt("MULTIPLY", smear, .016), mt("MULTIPLY", spk, .10)), val["dust"]), m1.inputs[0]); n.link(a1.outputs[0], m1.inputs[1]); n.link(dust.outputs[0], m1.inputs[2]); gl = n("BsdfGlossy", Color=(1, 1, 1, 1), Roughness=mt("ADD", .035, mt("MULTIPLY", smear, .22))); m2 = n("MixShader"); n.link(mt("MULTIPLY", n("Fresnel", IOR=1.5).outputs[0], val["dust"]), m2.inputs[0]); n.link(m1.outputs[0], m2.inputs[1]); n.link(gl.outputs[0], m2.inputs[2])
    # light and mirror rays do not walk through the portal: they see a bright, blotchy tube of the same colour (the light itself comes from area lamps)
    bl = n("TexNoise", Vector=n("CombineXYZ", X=u, Y=v, Z=k * 5.).outputs[0], Scale=1.6, Detail=2.).outputs[0]; e = n("Emission", Color=(.62, .90, .92, 1), Strength=mt("MULTIPLY", mt("MULTIPLY", lit, n.ramp(r2h, ((.4, 1), (.95, .3)))), mt("ADD", .9, mt("MULTIPLY", bl, 3.0)))); lp = n("LightPath"); m3 = n("MixShader"); n.link(lp.outputs["Is Camera Ray"], m3.inputs[0]); n.link(e.outputs[0], m3.inputs[1]); n.link(m2.outputs[0], m3.inputs[2]); n.link(m3.outputs[0], n("OutputMaterial").inputs[0]); m.cycles.emission_sampling = "NONE"; return m, val

# ---------------------------------------------------------------- shapes
def rr(w, h, r, n=12):
    """rounded rectangle, half sizes w h, as (x, z) points counterclockwise"""
    r = min(r, w * .999, h * .999); o = []
    for cx, cz, a0 in ((w - r, h - r, 0), (-w + r, h - r, 90), (-w + r, -h + r, 180), (w - r, -h + r, 270)):
        for i in range(n): a = math.radians(a0 + 90 * i / (n - 1)); o.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    return np.array(o)
def loft(name, secs, mat, par, n=12, cap=True, **kw):
    """secs: (half w, half h, corner radius, y, dz)"""
    R = []
    for s in secs: q = rr(s[0], s[1], s[2], n); R.append(np.stack([q[:, 0], np.full(len(q), s[3]), q[:, 1] + (s[4] if len(s) > 4 else 0)], 1))
    c = len(R[0]); F = [tuple(f) for f in L.grid_faces(len(R), c)]
    if cap: F += [tuple(range((len(R) - 1) * c, len(R) * c)), tuple(range(c))[::-1]]
    return L.mesh(name, np.concatenate(R), F, mat, par, **kw)
def light(kind, name, par, loc, energy, col, target=None, size=(.1, .1), spread=None, spot=None, blend=.5, vis=False):
    l = bpy.data.lights.new(name, kind); l.energy = energy; l.color = col
    if kind == "AREA":
        l.shape = "RECTANGLE"; l.size, l.size_y = size
        if spread: l.spread = math.radians(spread)
    else: l.shadow_soft_size = size[0]
    if kind == "SPOT": l.spot_size = math.radians(spot); l.spot_blend = blend
    o = kit.link(bpy.data.objects.new(name, l), par); o.location = loc
    if target is not None: o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    o.visible_camera = vis; o.visible_glossy = vis; return o
def cable(name, pts, r, mat, par, sag=0., n=60, seg=8):
    P = L.spline(pts, n); t = np.linspace(0, 1, n); P[:, 2] -= sag * 4 * t * (1 - t); return L.tube(name, P, r, mat, par, seg)
def bolt(par, loc, rotd=(0, 0, 0), r=.004): return L.lathe("screw", [(r, 0), (r, r * .35), (r * .6, r * .6), (0, r * .62)], M("steel"), par, loc, rotd, 14)

# ---------------------------------------------------------------- the office
class Office:
    def __init__(s, name, org, screens, seed=0):
        s.name = name; s.org = np.array(org, float); s.R = L.empty(name, None, org); s.scr = screens; s.chair, s.chair_pos, s.mug, s.receiver, s.plug, s.plug_at, s.lamp, s.window, s.clock = 180., SEAT, None, None, 0., None, 1., 1., 3 + 7 / 60; s._c = {}; s.fill = 1.; s.cord_out = 0.      # cord_out: metres the phone cord swings out to the left, round his shoulder
        s.room(); s.back(); s.monitors(); s.desk(); s.chairm(); s.phonem(); s.mugm(); s.plugm(); s.lampm(); s.props(); s.lights()
        mv = [s.ch, s.base, s.mg, s.rc, s.pg, *s.hands, *s.cols];s.baked = [L.merge(e, f"{name} {i}", mv, (s.cord, s.pcable, s.bulb)) for i, e in enumerate(mv + [s.R])]

    def room(s):
        R = s.R; W = M("wall"); t = .16
        L.box("floor", (2 * X0 + .4, Y1 - Y0 + .4, .1), M("floor"), R, (0, (Y0 + Y1) / 2, -.05), bev=0, room=True); L.box("ceiling", (2 * X0 + .4, Y1 - Y0 + .4, .1), M("ceil"), R, (0, (Y0 + Y1) / 2, H + .05), bev=0, room=True)
        L.box("wall front", (2 * X0 + .4, t, H), W, R, (0, Y1 + t / 2, H / 2), bev=0, room=True)
        for sx in (-1, 1): L.box("wall side", (t, Y1 - Y0 + .4, H), W, R, (sx * (X0 + t / 2), (Y0 + Y1) / 2, H / 2), bev=0, room=True);L.box("skirting", (.016, Y1 - Y0, .10), M("black"), R, (sx * (X0 - .008), (Y0 + Y1) / 2, .05), bev=.004)
        s.win = (-1.34, -.10, .98, 2.06); a, b, c, d = s.win; dr = (.62, 1.46, 0, 2.06); s.dr = dr; y = Y0 - t / 2
        for x0, x1, z0, z1 in ((-X0 - .2, a, 0, H), (a, b, 0, c), (a, b, d, H), (b, dr[0], 0, H), (dr[0], dr[1], dr[3], H), (dr[1], X0 + .2, 0, H)): L.box("wall back", (x1 - x0, t, z1 - z0), W, R, ((x0 + x1) / 2, y, (z0 + z1) / 2), bev=0, room=True)
        for x0, x1 in ((-X0, dr[0] - .06), (dr[1] + .06, X0)): L.box("skirting", (x1 - x0, .016, .10), M("black"), R, ((x0 + x1) / 2, Y0 + .008, .05), bev=.004)
        # pipes and a cable duct under the ceiling
        for i, (yy, r) in enumerate(((Y1 - .09, .028), (Y1 - .17, .018))): L.tube("pipe", [(-X0, yy, H - .10), (X0, yy, H - .10)], r, M("radi"), R, 20); [L.box("clamp", (.022, .012, r * 2 + .05), M("steel"), R, (x, yy, H - .075 - .0), bev=.002) for x in (-1.3, -.4, .5, 1.4)]
        L.box("tube light", (.16, 1.24, .055), M("cab"), R, (.0, -.35, H - .03), bev=.012, wear=M("steel")); [L.tube("dead tube", [(x, -.93, H - .072), (x, .23, H - .072)], .013, M("white"), R, 16) for x in (-.035, .035)]
        # the camera body in the corner
        e = L.empty("cctv", R, np.array(CAM7[0]) + (.07, -.09, .035)); e.rotation_euler = (Vector(CAM7[1]) - Vector(CAM7[0])).to_track_quat("-Y", "Z").to_euler(); loft("cctv body", [(.030, .026, .008, -.075), (.034, .030, .010, -.073), (.034, .030, .010, .07), (.030, .026, .010, .073)], M("case"), e); L.lathe("cctv lens", [(.021, 0), (.021, .025), (.017, .026), (.015, .018), (0, .014)], M("glassd"), e, (0, -.070, 0), (90, 0, 0), 32); L.lathe("cctv led", [(.0028, 0), (.0024, .002), (0, .0028)], M("led_r"), e, (.022, -.075, .017), (90, 0, 0), 12); L.box("cctv hood", (.076, .175, .003), M("case"), e, (0, -.012, .036), bev=.001); L.tube("cctv arm", L.spline([(0, .03, -.03), (0, .06, -.07), (.03, .12, -.06)], 14), .009, M("dark"), e); cable("cctv cable", [np.array(CAM7[0]) + (.09, -.13, .03), (X0 - .02, Y0 + .03, 2.16), (X0 - .015, Y0 + .02, 1.6), (X0 - .015, Y0 + .02, .1)], .0035, M("rubber"), R)

    def back(s):
        """window with the rain, radiator, door, clock"""
        R = s.R; a, b, c, d = s.win; w, h = b - a, d - c; cx, cz = (a + b) / 2, (c + d) / 2; y = Y0 - .085; F = M("wframe")
        for x0, z0, sx, sz in ((cx, c + .022, w, .044), (cx, d - .022, w, .044), (a + .022, cz, .044, h), (b - .022, cz, .044, h), (cx + .10, cz, .040, h), (cx + .37, d - .36, .52, .030)): L.box("frame", (sx, .055, sz), F, R, (x0, y, z0), bev=.006)
        L.box("sill", (w + .14, .20, .030), F, R, (cx, Y0 + .02, c - .012), bev=.008, seg=3); L.box("reveal", (w, .10, .006), M("wall"), R, (cx, Y0 - .03, d - .002), bev=0); L.box("handle", (.018, .035, .10), M("steel"), R, (cx + .10, y + .045, cz - .08), (0, 14, 0), bev=.006)
        s.glass = L.mesh("window glass", [(a, y, c), (b, y, c), (b, y, d), (a, y, d)], np.array([[0, 1, 2, 3]])[:, ::-1], M("pane"), R); s.glass.visible_shadow = False
        r = np.random.RandomState(4); n = 1500; s.dx = a + .03 + r.rand(n) * (w - .06); s.dz = c + .03 + r.rand(n) * (h - .06); s.drs = .0009 + .0030 * r.rand(n) ** 3; s.dy = y - .004; k = 34; s.run = dict(x=a + .05 + r.rand(k) * (w - .1), sp=.05 + .16 * r.rand(k) ** 2, ph=r.rand(k), am=.004 + .010 * r.rand(k), r=.0022 + .0016 * r.rand(k), wv=r.rand(k) * 9); s.rainw = (c, h)
        u = np.linspace(0, 1, 5)[:, None]; v = np.arange(10) / 10 * TAU; q = np.stack([(u * np.cos(v)), (u * np.sin(v)), np.sqrt(np.clip(1 - u ** 2, 0, 1)) * np.ones(10)], -1).reshape(-1, 3); s.dome = q; s.nd = n + k * 26; F_ = L.grid_faces(5, 10); s.drops = L.mesh("rain drops", np.zeros((s.nd * 50, 3)), (F_[None] + 50 * np.arange(s.nd)[:, None, None]).reshape(-1, 4)[:, ::-1], M("drop"), R); s.drops.visible_shadow = False; s.drops.visible_diffuse = False
        m = 500; s.fall = np.c_[-3.2 + 5.4 * r.rand(m), -2.1 - 3.4 * r.rand(m) ** 1.4, r.rand(m), 5.5 + 2 * r.rand(m)]; s.streaks = L.mesh("rain", np.zeros((m * 4, 3)), np.arange(m * 4).reshape(-1, 4), M("rainm"), R); s.streaks.visible_shadow = False; s.streaks.visible_diffuse = False
        o = L.mesh("street", [(-22, 0, -4), (22, 0, -4), (22, 0, 12), (-22, 0, 12)], np.array([[0, 1, 2, 3]])[:, ::-1], M("street"), R); o.location = (0, -13, 0); o.visible_diffuse = False
        # slatted blind, pulled up most of the way and hanging a little crooked
        for i in range(17): z = d - .055 - i * .0135 if i < 9 else d - .165 - (i - 8) * .040; L.box("slat", (w - .10, .026, .0012), M("case"), R, (cx, Y0 - .025, z - .000), (18 + 9 * math.sin(i * 2.3), .9 + .3 * math.sin(i), 0), bev=0)
        L.box("blind rail", (w - .06, .034, .030), M("case"), R, (cx, Y0 - .025, d - .028), bev=.004); [L.tube("blind cord", [(x, Y0 - .012, d - .03), (x, Y0 - .012, d - .50)], .0010, M("cream"), R, 6) for x in (a + .16, b - .16)]
        for i in range(13): x = cx - .48 + i * .080; loft("rib", [(.030, .29, .028, -.036), (.034, .295, .032, -.028), (.034, .295, .032, .028), (.030, .29, .028, .036)], M("radi"), R, 8).data.transform(Matrix.Translation((x, Y0 + .085, .50)))
        for z in (.26, .74): L.tube("rad bar", [(cx - .50, Y0 + .085, z), (cx + .53, Y0 + .085, z)], .022, M("radi"), R, 16)
        L.tube("rad pipe", L.spline([(cx + .56, Y0 + .085, .26), (cx + .66, Y0 + .085, .26), (cx + .68, Y0 + .085, .10), (cx + .68, Y0 + .085, 0)], 20), .011, M("radi"), R, 14); L.lathe("valve", L.soft([(.016, 0), (.019, .004), (.019, .03), (.014, .036), (0, .037)], .003), M("cream"), R, (cx + .67, Y0 + .085, .27), n=20)
        # door
        x0, x1, _, z1 = s.dr; xc = (x0 + x1) / 2; yy = Y0 - .05; D = M("doorm"); pw = .17
        for q, sz in (((xc, yy, .72), (x1 - x0, .045, 1.44)), ((xc, yy, 1.96), (x1 - x0, .045, .18)), ((x0 + .11, yy, 1.65), (.22, .045, .46)), ((x1 - .11, yy, 1.65), (.22, .045, .46))): L.box("door", sz, D, R, q, bev=.002)
        for x in (x0 - .03, x1 + .03): L.box("door frame", (.06, .20, z1 + .06), D, R, (x, Y0 - .06, (z1 + .06) / 2), bev=.006)
        L.box("door frame", (x1 - x0 + .12, .20, .06), D, R, (xc, Y0 - .06, z1 + .03), bev=.006); g = L.box("door glass", (.42, .006, .48), M("pane"), R, (xc, yy, 1.65), bev=0); g.visible_shadow = False; [L.tube("wire", [(xc - .21 + i * .035, yy, 1.42), (xc - .21 + i * .035, yy, 1.88)], .0006, M("steel"), R, 5) for i in range(13)]; [L.tube("wire", [(xc - .21, yy, 1.42 + i * .035), (xc + .21, yy, 1.42 + i * .035)], .0006, M("steel"), R, 5) for i in range(14)]
        o = L.box("corridor glow", (1.0, .02, 1.6), L.glow("corridor glow", (.35, .55, .60), .22) if "corr" not in _m else _m["corr"], R, (xc, Y0 - .5, 1.5), bev=0); _m["corr"] = o.data.materials[0]; o.visible_diffuse = False
        L.lathe("knob", L.soft([(.026, 0), (.026, .004), (.010, .008), (.009, .03), (.024, .038), (.026, .052), (.018, .062), (0, .064)], .004), M("brass"), R, (x0 + .075, Y0 - .027, 1.02), (-90, 0, 0), 32); L.box("kick plate", (x1 - x0 - .06, .003, .22), M("steel"), R, (xc, Y0 - .026, .15), bev=.001); L.box("sign", (.22, .003, .075), M("white"), R, (xc, Y0 - .025, 1.28), bev=.001); L.text("signt", "SECURITY", .0040, M("ink"), R, (xc, Y0 - .0225, 1.28), (90, 0, 180))
        # the coat on the door side, on a hook
        s.coat((1.70, Y0 + .02, 1.72))
        # wall clock
        e = L.empty("clock", R, (.27, Y0 + .001, 1.86), (90, 0, 180)); L.lathe("clock case", L.soft([(.150, 0), (.156, .010), (.156, .034), (.148, .044), (.138, .042), (.134, .030), (.134, .018)], .004), M("black"), e, n=96); L.lathe("clock face", [(.136, .018), (.0, .018)], _clock_face(), e, n=96)
        for i in range(60): a_ = i / 60 * TAU; L.box("tick", (.0062 if i % 5 == 0 else .0018, .022 if i % 5 == 0 else .008, .0006), M("ink"), e, (math.sin(a_) * (.114 if i % 5 == 0 else .121), math.cos(a_) * (.114 if i % 5 == 0 else .121), .0185), (0, 0, -math.degrees(a_)), bev=0)
        s.hands = [L.empty("hand", e, (0, 0, z)) for z in (.020, .0215, .023)]; [L.box("hand", (w_, l_, .0010), M(m_), p, (0, l_ / 2 - .018, 0), bev=.0003) for p, w_, l_, m_ in zip(s.hands, (.0085, .0060, .0018), (.082, .118, .125), ("ink", "ink", "red"))]; L.lathe("clock pin", [(.006, .018), (.006, .026), (0, .027)], M("dark"), e, n=20)
        g = L.lathe("clock glass", [(.137, .036), (.10, .041), (.05, .0435), (0, .044)], M("pane"), e, n=64); g.visible_shadow = False

    def coat(s, p):
        """a yellow raincoat, still wet, on a hook"""
        nu, nv = 90, 70; v = np.linspace(0, 1, nv); u = np.arange(nu) / nu * TAU; V, U = np.meshgrid(v, u, indexing="ij"); w = .022 + .105 * V ** .6 + .05 * V; d = .030 + .045 * V ** .7; f = 1 + .16 * V * np.sin(U * 7 + 2 * np.sin(V * 3)) + .09 * V ** 2 * np.sin(U * 13 + 1); co = np.stack([np.cos(U) * w * f, np.sin(U) * d * f + .075, -V * .92 + .012 * np.sin(U * 5) * V], -1); o = L.mesh("raincoat", co, L.grid_faces(nv, nu, True, True), M("rain_coat"), s.R); o.location = p
        for sx in (-1, 1): P = L.spline([(sx * .055, .075, -.10), (sx * .125, .095, -.20), (sx * .150, .100, -.42), (sx * .135, .112, -.66)], 60); t = np.linspace(0, 1, 60); o = L.tube("coat sleeve", P, .040 - .003 * t + .004 * np.sin(t * 34) * (1 - t * .4), M("rain_coat"), s.R, 30); o.location = p
        a, b = np.meshgrid(np.linspace(0, 1, 16), np.arange(60) / 60 * TAU, indexing="ij"); co = np.stack([np.cos(b) * (.052 + .034 * a ** 2), .078 + np.sin(b) * (.026 + .012 * a), .012 - a * .085 - .022 * (np.sin(b) > 0) * np.sin(b) * (1 - a) + .004 * np.sin(b * 6)], -1); L.mesh("collar", co, L.grid_faces(16, 60, True, True), M("rain_coat"), s.R).location = p; L.tube("hook", L.spline([(0, -.01, .06), (0, .05, .055), (0, .07, .02), (0, .045, .0)], 20), .005, M("brass"), s.R).location = p; L.box("hook plate", (.30, .014, .06), M("wood"), s.R, (p[0], Y0 + .007, p[2] + .06), bev=.004)

    def monitors(s):
        R = s.R; s.mons = []; s.mon_l = []; C = M("case"); s.cols = [L.empty(f"column {i}", R) for i in range(3)]
        for k in range(9):
            row, col = divmod(k, 3); a = (45, 0, -45)[col]; x, y = ((-.418, 1.135), (0, 1.30), (.418, 1.135))[col]; z = DESK + .006 + .19 + (2 - row) * .405; e = L.empty(f"monitor {k + 1}", s.cols[col], (x, y, z), (0, 0, a)); s.mons.append(e); j = np.random.RandomState(k + 3); e.rotation_euler.z += (j.rand() - .5) * .035; m = C if k not in (1, 5, 6) else M("case2"); w, h = .218, .185
            loft("case", [(.10, .085, .02, .36, .0), (.125, .115, .03, .35, .0), (.150, .135, .03, .26, .0), (.195, .165, .02, .16), (.208, .177, .018, .14), (.210, .179, .018, .06), (w, h, .016, .052), (w, h, .016, .006), (w - .002, h - .002, .015, .0015), (w - .006, h - .006, .012, 0), (.184, .146, .022, -.0005, .018), (.180, .142, .024, .002, .018), (.172, .1335, .026, .020, .018)], m, e, 10, False)
            loft("case back", [(.10, .085, .02, .36), (.02, .02, .01, .362)], M("black"), e, 10)
            g = 22; u, v = np.meshgrid(np.linspace(-1, 1, g), np.linspace(-1, 1, g)); q = (1 - .5 * u * u * 1) * (1 - .5 * v * v) ; co = np.stack([u * .178, .026 - .020 * (1 - .5 * (u * u + v * v)), v * .1395 + .018], -1).reshape(-1, 3); o = L.mesh("tube glass", co, L.grid_faces(g, g, False), s.scr[k][0], e, attrs={"scr": np.stack([u / .966, v / .957, 0 * u], -1).reshape(-1, 3)}); o.visible_shadow = False
            for i in range(4): L.lathe("knob", L.soft([(.0072, 0), (.0072, .006), (.0058, .009), (0, .0092)], .001), M("black"), e, (.060 + i * .021, 0, -.153), (90, 0, 0), 20)
            L.lathe("led", [(.0026, 0), (.0022, .002), (0, .0026)], led_mat(k), e, (.158, 0, -.153), (90, 0, 0), 12); L.box("power", (.016, .006, .010), M("black"), e, (.182, -.001, -.153), bev=.0015)
            t = L.box("tape", (.078, .0006, .021), M("yellow"), e, (-.135 + .01 * (j.rand() - .5), -.0008, -.153), (0, (j.rand() - .5) * 7, 0), bev=0); L.text("no", f"CAM {k + 1}", .00165, M("ink"), t, (0, -.0006, 0), (90, 0, 0))
            for i in range(9): L.box("vent", (.15, .10, .0028), M("black"), e, (0, .215, .1345 + .012 + .0) if 0 else (0, .10 + 0 * i, .1788), bev=0) if i == 0 else L.box("vent", (.26, .0032, .0016), M("black"), e, (0, .068 + i * .0085, .1790), bev=0)
            for sx in (-1, 1): bolt(e, (sx * .205, .0, -.172), (90, 0, 0), .0036)
            c = light("AREA", f"screen light {k + 1}", e, (0, -.012, .018), 1.0, (.60, .82, 1.), (0, -1, .018), (.32, .25), 165); s.mon_l.append(c)
        # rack: posts and shelves
        for x, y in ((-.226, 1.355), (.226, 1.355), (-.70, .985), (.70, .985), (-.226, 1.66), (.226, 1.66), (-.82, 1.40), (.82, 1.40)): L.box("post", (.024, .024, 1.27), M("rack"), s.cols[0 if x < -.3 else 2 if x > .3 else 1], (x, y, DESK + .635), bev=.003, wear=M("steel"))
        for row in (1, 2, 3):
            z = DESK - .006 + row * .405
            for x, y, a in ((-.44, 1.21, 45), (0, 1.47, 0), (.44, 1.21, -45)): e = L.empty("shelf", s.cols[0 if x < -.3 else 2 if x > .3 else 1], (x, y, z), (0, 0, a)); L.box("shelf", (.47, .40, .005), M("rack"), e, bev=.0015, wear=M("steel")); L.box("lip", (.47, .005, .022), M("rack"), e, (0, -.20, -.008), bev=.0015, wear=M("steel"))
        r = np.random.RandomState(2)                                       # cables behind and between
        for i in range(16): x = -.75 + 1.5 * r.rand(); z = .95 + r.rand() * 1.0; cable("cable", [(x, 1.52, z), (x + .1 * (r.rand() - .5), 1.70, z - .1), (x * .8, 1.71, .9), (x * .6 - .1, 1.70, .4), (-.45, 1.6, .03)], .0028 + .002 * r.rand(), M("rubber"), R)
        for i, (x, x2) in enumerate(((-.20, -.27), (.21, .29), (.235, .21))): cable("front cable", [(x, 1.34, 1.93), (x2, 1.29, 1.70), (x, 1.275, 1.40), (x2, 1.275, 1.08), (x, 1.24, .90), (x * 1.1, 1.16, DESK + .006), (x * 1.6, 1.28, DESK + .005)], .0032, M("rubber" if i else "case2"), s.cols[1], n=90)
        # notes on the cases
        for k, x, z, m, a in ((3, .16, -.150, "yellow", 4), (4, -.17, .165, "pink", -6), (8, .15, .16, "yellow", 5)): L.sheet("note", .050, .050, M(m), s.mons[k], (x, -.004, z), (90 - 8, a, 0), .010, k)

    def desk(s):
        R = s.R; L.box("desk top", (2.36, .84, .034), M("desk"), R, (0, 1.045, DESK - .017), bev=.004, room=True); e = L.tube("desk edge", [(-1.18, .622, DESK - .017), (1.18, .622, DESK - .017)], .0175, M("steel"), R, 16); L.box("desk apron", (2.1, .02, .09), M("cab"), R, (0, .70, DESK - .08), bev=.002)
        for x in (.96,):
            L.box("pedestal", (.40, .62, .60), M("cab"), R, (x, .97, .40), bev=.006, wear=M("steel"))
            for i, h in enumerate((.12, .12, .30)): z = .635 - (0, .13, .35)[i]; L.box("drawer", (.374, .016, h), M("cab"), R, (x, .655, z), bev=.004, wear=M("steel")); L.tube("pull", L.spline([(x - .05, .648, z + .02), (x - .045, .626, z + .02), (x + .045, .626, z + .02), (x + .05, .648, z + .02)], 20), .004, M("chrome"), R)
        for y in (.68, 1.38): L.box("leg", (.045, .045, DESK - .035), M("cab"), R, (-1.08, y, (DESK - .035) / 2), bev=.004, wear=M("steel"))
        L.box("side panel", (.012, .70, .46), M("cab"), R, (-1.08, 1.03, .42), bev=.002)

    def chairm(s):
        s.ch = L.empty("chair", s.R); c = s.ch; s.base = L.empty("chair base", s.R); b = s.base
        for i in range(5):
            a = i / 5 * TAU + .3; dx, dy = math.sin(a), math.cos(a); P = np.array([(dx * r, dy * r, z) for r, z in ((.02, .125), (.12, .118), (.24, .092), (.30, .080))]); L.tube("chair foot", L.spline(P, 18), np.linspace(.021, .014, 18), M("black"), b, 14, (0, 0, 1)); e = L.empty("caster", b, (dx * .30, dy * .30, .0), (0, 0, 40 * i)); [L.lathe("wheel", L.soft([(.006, -.009), (.026, -.009), (.028, -.004), (.028, .004), (.026, .009), (.006, .009)], .002), M("rubber"), e, (x, .0, .028), (0, 90, 0), 24) for x in (-.013, .013)]; L.lathe("stem", [(.007, .03), (.007, .085)], M("steel"), e, n=12)
        L.lathe("column", [(.030, .10), (.030, .27), (.027, .275), (.016, .275), (.016, .41)], M("dark"), b, n=28); L.lathe("shroud", [(.038, .09), (.038, .15), (.032, .16)], M("black"), b, n=28); L.box("mechanism", (.20, .24, .035), M("black"), c, (0, 0, .405), bev=.01); L.tube("lever", L.spline([(.08, .0, .40), (.20, -.02, .395), (.245, -.03, .385)], 14), np.linspace(.004, .008, 14), M("black"), c)
        def pad(nm, hw, hh, th, dome, par, seed):                          # a cushion with a sewn edge
            n = 60; u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n)); sq = np.maximum(np.abs(u), np.abs(v)); k = np.sqrt(1 - .5 * v * v * .75); k2 = np.sqrt(1 - .5 * u * u * .75); X, Y = u * hw * k, v * hh * k2; e = np.clip(1 - sq ** 7, 0, 1) ** .5; z = th * e + dome(u, v) + .0035 * wob(np.stack([X, Y, 0 * X], -1).reshape(-1, 3), 14, seed).reshape(n, n) * e; F = L.grid_faces(n, n, False); L.mesh(nm, np.stack([X, Y, z], -1), F, M("seat"), par); L.mesh(nm + " shell", np.stack([X * 1.005, Y * 1.005, -.022 * e], -1), F[:, ::-1], M("seat"), par); i = np.concatenate([np.arange(n), n - 1 + n * np.arange(n), (n * n - 1 - np.arange(n)), n * (n - 1) - n * np.arange(n)]); q = np.stack([X, Y, 0 * z], -1).reshape(-1, 3)[i]; L.tube("piping", q, .0045, M("black"), par, 8)
        e = L.empty("seat", c, (0, .0, .428)); pad("seat", .255, .245, .050, lambda u, v: -.012 * np.exp(-((np.abs(u) - .4) ** 2 + (v + .1) ** 2) / .15), e, 1); e = L.empty("back", c, (0, .235, .80), (0, 0, 0)); e.rotation_euler = (math.radians(82), 0, 0); pad("back", .215, .235, .034, lambda u, v: .030 * u * u, e, 2); L.tube("back bar", L.spline([(0, .10, .400), (0, .24, .405), (0, .285, .48), (0, .270, .66), (0, .265, .78)], 30), .016, M("black"), c, 14, (1, 0, 0))

    def phonem(s):
        s.ph = L.empty("phone", s.R, PHONE[:3], PHONE[3:]); p = s.ph; P = M("phone")
        n = 34; prof = [(-.105, .012), (-.103, .040), (-.092, .050), (-.030, .062), (.030, .082), (.055, .088), (.085, .086), (.098, .070), (.105, .012)]; q = L.spline([(0, a, b) for a, b in prof], n); w = np.interp(q[:, 1], [-.105, .0, .105], [.098, .086, .080]); m = 17; u = np.linspace(-1, 1, m); co = np.stack([np.stack([u * w[i], np.full(m, q[i, 1]), q[i, 2] - .010 * np.abs(u) ** 6], 1) for i in range(n)]); L.mesh("phone body", co, L.grid_faces(n, m, False), P, p)
        for sx in (0, -1): c = co[:, sx]; bot = c.copy(); bot[:, 2] = .004; bot[:, 0] *= 1.05; f = L.grid_faces(2, n, False, sx == 0); L.mesh("phone side", np.concatenate([bot, c]), f, P, p)
        L.box("phone foot", (.205, .215, .010), M("black"), p, (0, 0, .006), bev=.004); tilt = math.degrees(math.atan2(.028, .075)); e = L.empty("keys", p, (0, -.047, .0615), (13, 0, 0)); L.box("key plate", (.108, .078, .003), M("black"), e, (0, 0, .0), bev=.001)
        for i, ch in enumerate("123456789.0-"): k = L.box("key", (.021, .0125, .007), M("cream"), e, ((i % 3 - 1) * .030, .027 - (i // 3) * .0178, .004), bev=.0022, seg=3); L.text("k", ch, .00105, M("ink"), k, (0, 0, .0037))
        L.box("line card", (.060, .012, .0008), M("white"), e, (0, .0455, .0012), bev=0); L.text("lc", "HELP LINE 24", .00062, M("ink"), e, (0, .0455, .0022))
        for sx in (-1, 1): L.box("cradle", (.030, .040, .022), P, p, (sx * .074, .058, .092), bev=.007, seg=3); L.lathe("hook", [(.007, 0), (.007, .010), (.005, .013), (0, .0135)], M("cream"), p, (sx * .040, .058, .084), n=16)
        # receiver: x along the handle, ear and mouth look to -z
        s.rc = L.empty("receiver", s.R); s.rc.rotation_mode = "QUATERNION"; h = .0032; P_, lo = L.field((-.125, -.036, -.045), (.125, .036, .045), h); t = np.clip(P_[..., 0] / .10, -1, 1); q = P_.copy(); q[..., 2] = P_[..., 2] + .020 * t ** 2; f = L.rbox(q, (0, 0, .012), (.098, .0155, .0115), .009)
        for sx in (-1, 1): Rm = rot(0, sx * -16, 0); c = np.array([sx * .088, 0, -.012]); a = (P_ - c) @ Rm; rr_ = np.hypot(a[..., 0], a[..., 1]); cup = np.maximum(rr_ - .0275, np.abs(a[..., 2]) - .0125); cup = np.where((rr_ > .0215) & (np.abs(a[..., 2]) > .0065), np.hypot(np.maximum(rr_ - .0215, 0), np.maximum(np.abs(a[..., 2]) - .0065, 0)) - .006, cup); f = L.smin(f, cup, .014)
        co, F = L.nets(f, lo, h); L.mesh("receiver", co, F, P, s.rc)
        for sx in (-1, 1): e = L.empty("cap", s.rc, (sx * .088, 0, -.012)); e.rotation_euler = (0, math.radians(sx * -16 + 0), 0); L.lathe("cap", L.soft([(.024, .0), (.0245, -.0135), (.021, -.0155), (0, -.0150)], .002)[::-1], M("black"), e, n=36); [L.lathe("hole", [(.0014, -.0157), (0, -.0157)], M("ink"), e, (math.cos(i / 8 * TAU) * .011, math.sin(i / 8 * TAU) * .011, 0), n=8) for i in range(8)]
        s.cord = L.mesh("cord", np.zeros((900 * 7, 3)), L.grid_faces(900, 7), P, s.R); m_ = np.array([.0, .058, .1165]); s.rc0 = Matrix.LocRotScale(Vector(PHONE[:3]), Euler([math.radians(a) for a in PHONE[3:]]), None) @ Matrix.Translation(m_)
        cable("phone line", [s.ph.matrix_basis @ Vector((.03, .105, .02)), (-.62, 1.02, DESK + .006), (-.80, 1.20, DESK + .006), (-1.1, 1.44, DESK + .006), (-1.12, 1.52, .5)], .0024, M("rubber"), s.R)

    def mugm(s):
        s.mg = L.empty("mug", s.R); s.mg.rotation_mode = "QUATERNION"; r = .0405; L.lathe("mug", L.soft([(0, .003), (.030, .003), (.032, 0), (.036, .001), (r - .001, .008), (r, .020), (r, .086), (r + .0006, .0915), (r - .0022, .093), (r - .0038, .090), (r - .004, .012), (r - .010, .007), (0, .0065)], .003), M("glaze"), s.mg, n=72); P = L.spline([(r - .001, 0, .074), (r + .014, 0, .078), (r + .029, 0, .066), (r + .031, 0, .046), (r + .022, 0, .028), (r - .001, 0, .020)], 36); T, A_, B_ = L.frames(P, (0, 1, 0)); a = np.arange(14) / 14 * TAU; co = P[:, None] + (np.cos(a) * .0068)[None, :, None] * A_[:, None] + (np.sin(a) * .0044)[None, :, None] * B_[:, None]; L.mesh("handle", co, L.grid_faces(36, 14), M("glaze"), s.mg)
        z = .072; q = [(0, z), (.030, z), (r - .0062, z + .0002), (r - .0042, z + .0016)][::-1]; L.lathe("coffee", q, M("coffee"), s.mg, n=48)
        for j, tx in enumerate(("NIGHT", "SHIFT")): V = L.text_co(tx, .0024, True, .0); th = V[:, 0] / r - math.pi / 2 - .15; co = np.stack([np.cos(th) * (r + .0003), np.sin(th) * (r + .0003), V[:, 1] + .061 - j * .022], 1); L.mesh("print", co, np.arange(len(V)).reshape(-1, 4), M("ink"), s.mg, False)

    def plugm(s):
        # the socket: a round well with two real holes and earth clips; the pins of the plug fit into them. f = the front of the box
        R = s.R; x, y, z = PLUG; k = PK; f = y - .0055
        L.box("socket post", (.05, .03, .20), M("cab"), R, (x, y + .055, z + .055), bev=.003, wear=M("steel")); L.box("socket box", (.166, .055, .166), M("case"), R, (x, y + .022, z), bev=.011, seg=3)
        L.lathe("socket well", L.soft([(.0480, .0), (.0480, .013), (.0455, .0165), (.0385, .0165), (.0362, .0135), (.0358, .0015), (0, .0015)], .002), M("case2"), R, (x, f, z), (90, 0, 0), 72); L.lathe("socket floor", [(.0345, .0017), (.0340, .0024), (0, .0024)], M("case"), R, (x, f, z), (90, 0, 0), 56)
        for a in (-1, 1): L.lathe("contact rim", L.soft([(.0078, .0022), (.0078, .0034), (.0058, .0034), (.0056, .0026)], .0004), M("chrome"), R, (x + a * .011 * k, f, z), (90, 0, 0), 28); L.lathe("contact", [(.0058, .0027), (0, .0027)], M("hole"), R, (x + a * .011 * k, f, z), (90, 0, 0), 28); L.box("earth clip", (.012, .011, .0022), M("chrome"), R, (x, f - .0075, z + a * .0338), bev=.0006)
        [bolt(R, (x + a * .068, f - .0001, z + b * .068), (90, 0, 0), .0052) for a in (-1, 1) for b in (-1, 1)]
        L.lathe("socket led ring", L.soft([(.0068, 0), (.0068, .002), (.0046, .0026)], .0006), M("chrome"), R, (x + .058, f, z + .040), (90, 0, 0), 24); L.lathe("socket led", [(.0046, .001), (.0040, .0035), (0, .0050)], socket_led(), R, (x + .058, f, z + .040), (90, 0, 0), 20)
        L.box("socket label", (.104, .0012, .0215), M("tapey"), R, (x - .004, f - .0004, z + .0655), (0, 1, 0), bev=0); L.text("sl", "DO NOT PULL", .00148, M("ink"), R, (x - .004, f - .0014, z + .0655), (90, 0, 0))
        s.pg = L.empty("plug", R); s.pg.rotation_mode = "QUATERNION"; e = L.empty("plug shape", s.pg); e.scale = (k, k, k)                      # looks to +y: pins forward, cable out of the back (-y)
        L.lathe("plug body", L.soft([(0, -.004), (.0245, -.004), (.026, .0), (.026, .010), (.0225, .014), (.0205, .034), (.0175, .044), (.0105, .048), (.0095, .060), (.0085, .061), (.0092, .066), (.008, .067), (.0088, .072), (.0072, .074), (0, .074)], .0016), M("cream"), e, (0, 0, 0), (90, 0, 0), 48)
        for a in (-1, 1): L.lathe("pin", L.soft([(.0030, 0), (.0030, .0205), (.0016, .0235), (0, .0238)], .0008), M("brass"), e, (a * .011, .002, 0), (-90, 0, 0), 20); L.lathe("pin sleeve", L.soft([(.0046, 0), (.0046, .0032), (.0031, .0040)], .0005), M("case2"), e, (a * .011, .0035, 0), (-90, 0, 0), 20)
        [L.box("grip rib", (.0025, .022, .0455), M("cream"), e, (a * .006, -.024, 0), bev=.001) for a in (-1, 0, 1)]
        s.pcable = L.mesh("plug cable", np.zeros((90 * 10, 3)), L.grid_faces(90, 10), M("rubber"), R)

    def lampm(s):
        R = s.R; G = M("lampm"); b = np.array([.86, .80, DESK]); L.lathe("lamp base", L.soft([(0, .001), (.075, .001), (.078, .004), (.078, .012), (.070, .020), (.022, .026), (.014, .034), (.014, .046), (0, .047)], .005, 5), G, R, b, n=64); j1 = b + (0, 0, .055); j2 = np.array([1.00, .90, 1.075]); j3 = np.array([.715, .795, 1.235])
        for u, v in ((j1, j2), (j2, j3)):
            t = (v - u) / np.linalg.norm(v - u); o = np.cross(t, (0, 0, 1)); o /= np.linalg.norm(o)
            for sx in (-1, 1): L.tube("lamp arm", [u + o * sx * .010, v + o * sx * .010], .0042, G, R, 12)
            q = u + t * .03; e = u + t * .12; k = np.linspace(0, 1, 260); up = np.cross(o, t); L.tube("spring", q + (e - q) * k[:, None] + .0052 * (np.cos(k * TAU * 26)[:, None] * o + np.sin(k * TAU * 26)[:, None] * up), .0008, M("chrome"), R, 6)
        for j in (j1, j2, j3): o = L.lathe("lamp joint", L.soft([(0, -.017), (.011, -.017), (.011, .017), (0, .017)], .002), M("chrome"), R, j, n=24); o.rotation_euler = (math.radians(90), 0, math.radians(20))
        tgt = np.array([.40, .74, DESK]); s.lh = L.empty("lamp head", R, j3 + (-.012, -.004, -.004)); s.lh.rotation_mode = "QUATERNION"; s.lh.rotation_quaternion = Vector(tgt - j3).to_track_quat("Z", "Y"); L.lathe("shade", L.soft([(0, -.035), (.020, -.034), (.026, -.028), (.027, .010), (.040, .030), (.066, .085), (.0675, .088)], .004), G, s.lh, n=72).data.polygons.foreach_set("use_smooth", [True] * 0) if 0 else L.lathe("shade", L.soft([(0, -.035), (.020, -.034), (.026, -.028), (.027, .010), (.040, .030), (.066, .085), (.0675, .088)], .004), G, s.lh, n=72)
        L.lathe("shade inside", [(.0665, .088), (.0645, .0835), (.0385, .031), (.025, .012), (0, .010)], M("lampin"), s.lh, n=72); L.lathe("shade rim", [(.0665, .0895), (.069, .0885), (.069, .0865), (.0665, .0855)], M("chrome"), s.lh, n=72); L.lathe("shade knob", L.soft([(.0, -.060), (.006, -.060), (.007, -.056), (.004, -.046), (.004, -.034)], .001), M("black"), s.lh, n=20)
        s.bulb = L.lathe("bulb", [(.012, .014), (.014, .028), (.023, .046), (.024, .056), (.018, .068), (.0, .074)], M("bulb"), s.lh, n=28); s.bulb.visible_shadow = False; s.bulb.visible_diffuse = False
        s.ll = light("POINT", "lamp light", s.lh, (0, 0, .056), 5.2, (1., .60, .28), size=(.020,)); cable("lamp cable", [b + (.06, .04, .008), b + (.16, .16, .006), (1.06, 1.18, DESK + .006), (.95, 1.46, DESK + .004), (.95, 1.5, .5)], .0026, M("rubber"), R)

    def props(s):
        R = s.R; z = DESK
        # the control desk for the cameras: buttons and a joystick
        e = L.empty("console", R, (0, 1.005, z), (0, 0, 0)); q = loft("console", [(.185, .021, .008, -.075, .0215), (.190, .026, .010, -.070, .0265), (.190, .034, .010, .070, .0345), (.185, .030, .010, .075, .031)], M("case2"), e, 8); f = L.empty("face", e, (0, 0, .0605), (3.3, 0, 0))
        for i in range(9): k = L.box("cam key", (.020, .018, .010), M("cream" if i != 6 else "red"), f, (-.150 + (i % 5) * .027, .018 - (i // 5) * .030, .003), bev=.003, seg=3); L.text("n", str(i + 1), .0014, M("ink"), k, (0, 0, .0053))
        for i in range(6): L.lathe("led", [(.0022, 0), (.0018, .0016), (0, .002)], led_mat(i), f, (-.150 + i * .0135, .042, .0005), n=10)
        L.lathe("stick boot", L.soft([(.030, 0), (.028, .006), (.020, .010), (.018, .016), (.010, .020), (.006, .026)], .003), M("rubber"), f, (.095, -.005, 0), n=40); L.lathe("stick", [(.0045, .02), (.0045, .050)], M("chrome"), f, (.095, -.005, 0), (8, 5, 0), 16); L.lathe("stick ball", [(.0135 * math.sin(t), .062 - .0135 * math.cos(t)) for t in np.linspace(.01, 3.13, 18)], M("black"), f, (.095, -.005, 0), (8, 5, 0), 32); L.box("console label", (.075, .012, .0006), M("steel"), f, (.10, .046, .0004), bev=0); L.text("cl", "CAMERAS 1-9", .00095, M("ink"), f, (.10, .046, .0010)); cable("console cable", [(.05, 1.08, z + .02), (.10, 1.14, z + .006), (.02, 1.22, z + .005), (-.06, 1.34, z + .005)], .003, M("rubber"), R)
        # log book, open, with a pen
        e = L.empty("log", R, (.03, .775, z), (0, 0, -7)); n = 26; u = np.linspace(0, 1, n); vv = np.linspace(-.5, .5, 14); L.box("cover", (.315, .222, .003), M("black"), e, (0, 0, .002), bev=.001)
        for sx in (-1, 1):
            for lay in range(5): hh = .0045 + .0125 * np.sin(np.clip(u * 1.15, 0, 1) * math.pi) ** .6 * (1 - .75 * u) * (1 - lay * .12) + .0012 * (4 - lay); X = sx * (u * .150 - lay * .0011 + .0006); co = np.stack([np.repeat(X[None], 14, 0), np.repeat(vv[:, None] * .210, n, 1), np.repeat(hh[None], 14, 0) + .0012 * np.sin(vv * 7 + lay)[:, None] * u[None]], -1); o = L.mesh("page", co, L.grid_faces(14, n, False, sx < 0), M("ruled") if lay else M("form"), e, attrs={"pg": np.stack([np.repeat(u[None] if sx > 0 else 1 - u[None], 14, 0), np.repeat(vv[:, None] + .5, n, 1), np.full((14, n), .3 + .1 * sx)], -1).reshape(-1, 3)})
        def pen(loc, rotd, m): e_ = L.empty("pen", R, loc, rotd); L.lathe("pen", L.soft([(0, 0), (.0012, .004), (.0040, .014), (.0043, .02), (.0043, .118), (.0036, .124), (0, .1245)], .001), M(m), e_, (0, 0, 0), (0, 90, 0), 16); L.box("clip", (.035, .0022, .0012), M("chrome"), e_, (.10, 0, .0056), bev=.0004)
        pen((-.02, .73, z + .021), (0, -1, 28), "black")
        for i, (x, y, a, m, w, h) in enumerate(((.545, .735, 12, "form", .148, .21), (.560, .745, -4, "paper", .148, .21), (-.255, .745, 9, "paper", .148, .21), (-.262, .762, -13, "form", .148, .21), (-.90, .95, 30, "paper", .148, .21), (-.93, 1.0, 12, "form", .21, .148))): L.sheet("paper", w, h, M(m), R, (x, y, z + .0012 + .0016 * (i % 2)), (0, 0, a), .011 if i % 2 else .004, i)
        # pens in a tin, stapled stack, radio, doughnut, plant
        e = L.empty("tin", R, (.735, .985, z)); L.lathe("tin", [(0, .002), (.033, .002), (.034, 0), (.034, .096), (.0325, .097), (.0325, .004), (0, .004)], M("steel"), e, n=48); [pen((.735 + .012 * math.cos(i * 2), .985 + .012 * math.sin(i * 2), z + .015), (0, -78 + 5 * math.sin(i * 3), i * 77), ("black", "red", "cream", "phone", "wood")[i]) for i in range(5)]
        e = L.empty("radio", R, (-.86, .80, z), (0, 0, -28)); L.box("radio dock", (.075, .085, .035), M("black"), e, (0, 0, .0175), bev=.008); L.box("radio", (.056, .034, .130), M("case2"), e, (0, .005, .092), (-6, 0, 0), bev=.007, seg=3); [L.box("grille", (.036, .002, .0018), M("ink"), e, (0, -.0165 - i * .0006 + .001, .10 + i * .006), (-6, 0, 0), bev=0) for i in range(6)]; L.tube("antenna", [(-.018, .012, .15), (-.018, .030, .275)], np.array([.0055, .004]), M("rubber"), e, 12); L.lathe("radio knob", L.soft([(.007, 0), (.007, .012), (0, .0125)], .001), M("black"), e, (.012, .013, .155), n=16); L.lathe("radio led", [(.002, 0), (0, .002)], M("led_g"), e, (.018, -.013, .152), n=8)
        e = L.empty("doughnut", R, (.575, .80, z)); L.sheet("napkin", .14, .14, M("white"), e, (0, 0, .001), (0, 0, 31), .010, 5); a, b = np.meshgrid(np.arange(48) / 48 * TAU, np.arange(26) / 26 * TAU, indexing="ij"); gap = 1 - .0 * a
        for r0, mm, up in ((.0165, "donut", 0), (.0172, "icing", 1)): rr_ = r0 * (1 + .04 * np.sin(a * 5)); bb = b if not up else np.interp(b, [0, TAU], [-.25, math.pi + .25]) + .16 * np.sin(a * 7 + 1) * np.cos(b / 2); co = np.stack([(.029 + rr_ * np.cos(bb)) * np.cos(a), (.029 + rr_ * np.cos(bb)) * np.sin(a), .0165 + rr_ * np.sin(bb) * .92], -1); L.mesh(mm, co, L.grid_faces(48, 26, not up), M(mm), e)
        r = np.random.RandomState(8); [L.box("sprinkle", (.0052, .0014, .0014), M(("cream", "yell", "leaf")[i % 3]), e, ((.029 + .008 * math.sin(i * 5)) * math.cos(i * .75), (.029 + .008 * math.sin(i * 5)) * math.sin(i * .75), .0335), (0, 0, r.rand() * 180), bev=.0005) for i in range(24)]
        s.plant((1.06, .98, z), 1.0)
        # left wall: cork board, key box, cabinet with things on it
        e = L.empty("board", R, (-X0 + .012, .28, 1.50), (90, 0, 90)); L.box("cork", (.90, .60, .012), M("cork"), e, bev=0); [L.box("rail", sz, M("wood"), e, p, bev=.004) for p, sz in (((0, .305, .004), (.94, .026, .024)), ((0, -.305, .004), (.94, .026, .024)), ((.458, 0, .004), (.026, .6, .024)), ((-.458, 0, .004), (.026, .6, .024)))]
        for i, (x, y, w, h, m) in enumerate(((-.30, .10, .148, .21, "form"), (-.12, .06, .148, .21, "paper"), (.09, .13, .21, .148, "paper"), (.30, .05, .148, .21, "form"), (-.29, -.16, .10, .10, "yellow"), (-.10, -.17, .148, .105, "pink"), (.10, -.12, .148, .21, "ruled"), (.31, -.19, .09, .09, "yellow"))): L.sheet("pinned", w, h, M(m), e, (x, y, .009), (0, 0, 6 * math.sin(i * 4)), .020, i + 20); L.lathe("pin", [(.002, 0), (.0045, .006), (.0055, .010), (0, .011)], M(("red", "cream")[i % 2]), e, (x, y + h / 2 - .012, .013), n=14)
        L.box("filing cabinet", (.44, .52, 1.06), M("cab"), R, (-X0 + .25, -.72, .53), bev=.008, wear=M("steel"))
        for i in range(3): zz = .90 - i * .33; L.box("file drawer", (.018, .47, .305), M("cab"), R, (-X0 + .475, -.72, zz), bev=.004, wear=M("steel")); L.box("label holder", (.004, .09, .032), M("steel"), R, (-X0 + .487, -.72, zz + .06), bev=.001); L.box("label", (.002, .078, .022), M("white"), R, (-X0 + .4895, -.72, zz + .06), bev=0); L.tube("pull", L.spline([(-X0 + .482, -.78, zz - .01), (-X0 + .512, -.775, zz - .01), (-X0 + .512, -.665, zz - .01), (-X0 + .482, -.66, zz - .01)], 20), .005, M("chrome"), R)
        for i in range(6): L.box("file", (.05 + .012 * (i % 3), .24, .31), M(("black", "red", "cream", "case2", "doorm", "wood")[i]), R, (-X0 + .25, -.92 + i * .066, 1.06 + .155) if 0 else (-X0 + .20, -.90 + i * .068, 1.06 + .155), (0 if i < 5 else 9, 0, 90), bev=.004)
        L.box("card box", (.26, .20, .15), M("card"), R, (-X0 + .33, -.54, 1.06 + .075), (0, 0, 8), bev=.002)
        e = L.empty("keys", R, (-X0 + .04, -.44, 1.66)); L.box("key box", (.07, .30, .38), M("cab"), e, bev=.006, wear=M("steel")); L.box("key door", (.006, .285, .365), M("cab"), e, (.040, 0, 0), bev=.002, wear=M("steel")); L.text("kt", "KEYS", .0048, M("white"), e, (.0445, 0, .12), (90, 0, 90)); L.lathe("lock", [(.009, 0), (.009, .004), (0, .005)], M("chrome"), e, (.043, .115, 0), (0, 90, 0), 20)
        # right wall: shelf with folders, fire extinguisher, a calendar
        L.box("wall shelf", (.24, 1.10, .024), M("wood"), R, (X0 - .12, .66, 1.62), bev=.003); [L.box("bracket", (.20, .02, .10), M("rack"), R, (X0 - .11, y, 1.56), bev=.003) for y in (.24, 1.08)]
        r = np.random.RandomState(5); y = .16
        for i in range(13): w = .035 + .035 * r.rand(); hh = .24 + .08 * r.rand(); L.box("folder", (.19, w, hh), M(("black", "case2", "cream", "doorm", "red", "cab", "card")[r.randint(7)]), R, (X0 - .13, y + w / 2, 1.632 + hh / 2), (0 if i % 6 != 5 else -7, 0, 0), bev=.003); L.box("spine", (.002, w * .7, .07), M("white"), R, (X0 - .226, y + w / 2, 1.632 + hh * .62), (0 if i % 6 != 5 else -7, 0, 0), bev=0); y += w + .004 + (.03 if i % 6 == 5 else 0)
        L.sheet("calendar", .24, .34, M("form"), R, (X0 - .006, .95, 1.36), (90, 0, -90), .012, 3); e = L.empty("ext", R, (X0 - .09, -.62, .62)); L.lathe("extinguisher", L.soft([(0, -.24), (.066, -.24), (.070, -.23), (.070, .16), (.055, .205), (.024, .225), (.022, .25), (0, .25)], .015, 6), M("red"), e, n=48); L.box("valve", (.03, .08, .022), M("black"), e, (0, 0, .262), bev=.004); L.tube("hose", L.spline([(0, .04, .26), (-.02, .09, .20), (-.05, .082, .0), (-.045, .078, -.12)], 30), .009, M("rubber"), e); L.lathe("ext label", [(.0705, -.09), (.0705, .06)], M("cream"), e, n=48); L.box("bracket", (.02, .10, .03), M("steel"), e, (.075, 0, .05), bev=.002)
        # bin, umbrella
        L.lathe("bin", [(0, .004), (.105, .004), (.108, 0), (.135, .30), (.139, .302), (.137, .298), (.110, .008), (0, .008)], M("dark"), R, (-1.38, 1.02, 0), n=48)
        for i in range(5): P, lo = L.field((-.05, -.05, -.05), (.05, .05, .05), .006); d = np.linalg.norm(P, axis=-1); f = d - .036 - .007 * np.abs(wob(P.reshape(-1, 3), 55, i, 2)).reshape(d.shape) * 2 + .006; co, F = L.nets(f, lo, .006); L.mesh("crumpled", co, F, M("white"), R, False).location = (-1.38 + .05 * math.cos(i * 1.9), 1.02 + .05 * math.sin(i * 1.9), .22 + .05 * (i % 2)) if i < 4 else (-1.13, .84, .036)

    def plant(s, p, k):
        """a little plant that does not get enough daylight"""
        e = L.empty("plant", s.R, p); L.lathe("pot", L.soft([(0, .002), (.034, .002), (.036, .0), (.048, .072), (.053, .073), (.054, .090), (.050, .091), (.047, .080), (0, .078)], .002), M("clay"), e, n=48); L.lathe("saucer", [(0, .001), (.055, .001), (.062, .010), (.060, .010), (.054, .004), (0, .004)], M("clay"), e, n=40); L.lathe("soil", [(.0475, .079), (.02, .083), (0, .082)], M("soil"), e, n=24); r = np.random.RandomState(6)
        for i in range(15):
            a = i * 2.4 + r.rand() * .5; ln = .09 + .09 * r.rand(); out = .035 + .075 * r.rand(); P = L.spline([(0, 0, .078), (math.cos(a) * out * .3, math.sin(a) * out * .3, .078 + ln * .75), (math.cos(a) * out, math.sin(a) * out, .078 + ln)], 14); L.tube("stem", P, np.linspace(.0018, .0010, 14), M("leaf"), e, 6); u, v = np.meshgrid(np.linspace(0, 1, 16), np.linspace(-1, 1, 9), indexing="ij"); w = .024 * np.sin(np.pi * u ** .75) ** .8 * (.8 + .4 * r.rand()); l_ = .058 + .025 * r.rand(); X = u * l_; Z = -.030 * u ** 2 - .006 * (1 - np.abs(v)) * np.sin(np.pi * u) + .003 * np.sin(u * 14 + v * 2); Y = v * w; co = np.stack([X * math.cos(a) - Y * math.sin(a), X * math.sin(a) + Y * math.cos(a), Z + X * .25], -1) + P[-1]; L.mesh("leaf", co, L.grid_faces(16, 9, False), M("leaf"), e)

    def lights(s):
        s.wl = light("AREA", "street light", s.R, (-1.05, Y0 - .75, 2.35), 9., (.42, .60, 1.), (-.1, .3, 1.1), (.7, .7)); s.fl = light("AREA", "bounce", s.R, (.3, -.2, H - .12), 20., (.42, .60, .85), (.3, -.2, 0), (1.6, 1.8)); s.dl = light("AREA", "door light", s.R, (1.04, Y0 - .35, 1.7), .7, (.55, .85, .85), (1.0, 0, 1.0), (.4, .45))

    def wild(s, *columns):
        """film-set trick: the camera does not see these monitor columns (0 left, 1 middle, 2 right), so it can stand inside them. Their light, shadow and reflections stay"""
        for i, c in enumerate(s.cols):
            for o in c.children_recursive:
                if o.type == "MESH": o.visible_camera = i not in columns
    # ---- things that move
    def mat_of(s, v): return Matrix.LocRotScale(Vector(v[:3]), Euler([math.radians(a) for a in v[3:6]]), None)
    def _rc(s): return s.mat_of(s.receiver) if s.receiver is not None else s.rc0
    def _pg(s): return s.mat_of(s.plug_at) if s.plug_at is not None else Matrix.Translation((PLUG[0], PLUG[1] - .0122 - .12 * s.plug, PLUG[2]))
    def _mg(s): return s.mat_of(s.mug if s.mug is not None else MUG)
    def grip(s, what):
        """where the palm goes. Positions are world positions of this office"""
        if what == "mug": B = s._mg(); a = math.radians(-18); G = Matrix.Translation((.0425, .004, .037)) @ Matrix.Rotation(math.radians(90), 4, "Y"); B = Matrix.Translation(B.translation) @ (B.to_3x3().to_4x4() @ Matrix.Rotation(a, 4, "Z")); pose = "mug"
        elif what == "phone": B = s._rc(); up = s.receiver is not None; G = Matrix.Translation((-.012 * up, 0 if up else -.004, .0255)) @ Matrix.Rotation(math.radians(-112 if up else 0), 4, "Z"); pose = {"phone": .4, "flat": .6} if up else "phone"
        elif what == "plug" and s.plug_at is None:                          # at the socket: the whole left hand lies round the body of the plug, index finger at the pins, and the thumb closes from the other side
            B = s._pg(); H = Matrix.Rotation(math.radians(WRAP[0]), 4, "Y") @ Matrix(((0, -1, 0), (1, 0, 0), (0, 0, 1))).to_4x4(); G = Matrix.Translation((0, WRAP[1], 0)) @ H @ Matrix.Translation((0, -WRAP[2], WRAP[3])); pose = "wrap"
        elif what == "plug": B = s._pg(); G = Matrix.Translation((.0562, -.0921, .0127)) @ Euler([math.radians(a) for a in (91.5, 60.8, 102.1)]).to_matrix().to_4x4(); pose = "plug"      # left hand: two fingers over the tail of the plug, the thumb under it (found with dev_plug.py)
        else: B = Matrix.Translation((.30 if what == "desk_r" else -.24, .73, DESK + .022)); G = Matrix.Rotation(math.radians(-10 if what == "desk_r" else 10) * -1, 4, "Z"); pose = "flat"
        T = B @ G; return dict(pos=tuple(np.array(T.translation) + s.org), rot=tuple(math.degrees(a) for a in T.to_euler()), pose=pose, local=False)
    def at_ear(s, b, side="l"):
        sx = 1 if side == "l" else -1; H_ = b.head_rot; X = H_ @ np.array([sx * -.10, .42, .90]); X /= np.linalg.norm(X); Z = H_ @ np.array([sx, -.10, .05]); Z -= X * (X @ Z); Z /= np.linalg.norm(Z); Y = np.cross(Z, X); p = b.head_pos + H_ @ np.array([sx * .206, -.046, -.095]); e = Matrix(np.column_stack([X, Y, Z])).to_euler(); return (*(p - s.org), *(math.degrees(a) for a in e))
    def new(s, k, v):
        v = repr(v)
        if s._c.get(k) == v: return False
        s._c[k] = v; return True
    def update(s, t, mon):
        s.ch.location = s.base.location = (*s.chair_pos, 0); s.ch.rotation_euler = (0, 0, math.radians(s.chair)); m = s._mg(); s.mg.location, s.mg.rotation_quaternion = m.translation, m.to_quaternion()
        for i, l in enumerate(s.mon_l): on = mon[i]; fl = 1 + .05 * math.sin(t * 7.3 + i * 2.1) * math.sin(t * 3.1 + i); l.data.energy = (1.8, .8, .45, 2.2, .9, .5, 2.3, .85, .45)[i] * float(ss(.1, .9, on)) * fl; l.hide_render = on < .03
        dk = 1 - sum(mon) / 9; s.fl.data.energy = (20. + 20. * dk * s.lamp) * s.fill; s.fl.data.color = (.42 + .58 * dk, .60 + .10 * dk, .85 - .42 * dk)       # with the screens off the eye gets used to the lamp
        s.dl.data.energy = .7 * min(1., s.window); s.ll.data.energy = 17. * s.lamp; s.ll.hide_render = s.bulb.hide_render = s.lamp < .02; s.wl.data.energy = 30. * s.window * (1 + .04 * math.sin(t * 2.3)); h = s.clock + t / 3600
        for o, a in zip(s.hands, (h / 12, h, math.floor(h * 3600 + 1e-3) / 60)): o.rotation_euler = (0, 0, -TAU * (a % 1))
        r = s._rc(); s.rc.location, s.rc.rotation_quaternion = r.translation, r.to_quaternion()
        if s.new("cord", (s.receiver, s.cord_out)):
            a = np.array(s.ph.matrix_basis @ Vector((-.088, .04, .022))); b = np.array(r @ Vector((-.112, 0, -.012))); out = np.array(s.ph.matrix_basis.to_3x3() @ Vector((-1, -.25, 0))); d = np.linalg.norm(b - a); down = np.array(r.to_3x3() @ Vector((-1, 0, -.2))); down /= np.linalg.norm(down); sl = max(.03, .16 - .22 * d); P = [a, a + out * .035 + (0, 0, -.010), a + out * (.05 + sl) + np.array([0, -.05, 0]), b + down * (.03 + sl * .4), b]; q = L.spline(P, 300)
            if s.receiver is None: q[:, 2] = np.maximum(q[:, 2], DESK + .007 + .012 * ss(.62, 1, np.linspace(0, 1, 300)))
            else: tt = np.linspace(0, 1, 300); q[:, 0] -= s.cord_out * np.sin(math.pi * tt ** 1.6) ** .7; q[:, 2] -= min(.10, .25 * max(0, .62 - d)) * np.sin(math.pi * tt); ins = (q[:, 1] > .60) & (np.abs(q[:, 0]) < 1.18); q[ins, 2] = np.maximum(q[ins, 2], DESK + .007)
            c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]); w = np.linspace(0, c[-1], 900); P = np.stack([np.interp(w, c, q[:, i]) for i in range(3)], 1); T, A_, B_ = L.frames(P); f = w / c[-1]; am = .0050 * ss(0, .04, f) * ss(1, .96, f); th = f * TAU * 62; L.setv(s.cord, L.tube_co(P + am[:, None] * (np.cos(th)[:, None] * A_ + np.sin(th)[:, None] * B_), .0016, 7))
        g = s._pg(); s.pg.location, s.pg.rotation_quaternion = g.translation, g.to_quaternion()
        if s.new("plug", (s.plug, s.plug_at)): a = np.array(g @ Vector((0, -.070 * PK, 0))); d = np.array(g.to_3x3() @ Vector((0, -1, 0))); P = L.spline([a, a + d * .035, a + d * .055 + (-.02, .0, -.07), (PLUG[0] - .06, PLUG[1] - .03, .16), (PLUG[0] - .02, PLUG[1] + .06, .012), (PLUG[0] + .12, 1.10, .008), (-.45, 1.60, .010)], 90); L.setv(s.pcable, L.tube_co(P, .0042, 10))
        if s.new("rain", round(t, 3)): s.rain(t)
    def rain(s, t):
        c, h = s.rainw; q = s.run; k = len(q["x"]); cyc = t * q["sp"] / h + q["ph"]; f = cyc % 1.; seed = np.floor(cyc); x0 = q["x"] + .05 * np.sin(seed * 12.9 + q["wv"]); path = lambda z: x0[:, None] + q["am"][:, None] * np.sin(z * 23 + q["wv"][:, None]) + .4 * q["am"][:, None] * np.sin(z * 61 + q["wv"][:, None] * 3)
        i = np.arange(26)[None]; lag = i * .0125 + .0045 * np.sin(i * 7.1 + q["wv"][:, None]); st = np.floor((c + h - f[:, None] * h + lag) / .0125) * .0125; z = np.where(i < 3, c + h - f[:, None] * h + i * q["r"][:, None] * 1.5, st); X = path(z); r = np.where(i < 3, q["r"][:, None] * (1 - .22 * i), q["r"][:, None] * (.22 + .22 * np.abs(np.sin(st * 911 + q["wv"][:, None]))) * (1 - i / 27)); ok = (z < c + h - .04) & (z > c + .04); r = r * ok
        x = np.concatenate([s.dx, X.ravel()]); z = np.concatenate([s.dz, z.ravel()]); r = np.concatenate([s.drs, r.ravel()]); D = s.dome; co = np.stack([x[:, None] + D[None, :, 0] * r[:, None], np.full((len(x), 50), s.dy) + D[None, :, 2] * r[:, None] * .55, z[:, None] + D[None, :, 1] * r[:, None] * 1.12], -1); L.setv(s.drops, co)
        F = s.fall; z = 3.6 - ((F[:, 2] + t * F[:, 3] / 4.2) % 1.) * 4.2; w = .0011; l_ = .10; v = np.stack([np.stack([F[:, 0] + a * w + b * l_ * .06, F[:, 1], z + b * l_], 1) for a, b in ((-1, 0), (1, 0), (1, 1), (-1, 1))], 1); L.setv(s.streaks, v)

def _clock_face():
    if "cf" not in _m: L.Mat.baked = True; _m["cf"] = L.plastic("clock face", (.60, .57, .47), .5, .5, 0, 0); L.Mat.baked = False
    return _m["cf"]

# ---------------------------------------------------------------- the eight quiet places
def place(k, org):
    """builds the place that camera k films; returns (camera position, target, half field, gain)"""
    R = L.empty(f"place {k}", None, org); o = np.array(org, float); bx = lambda sz, m, p, r=(0, 0, 0), b=.004: L.box("b", sz, M(m), R, p, r, bev=b); lt = lambda p, e, c, t=None, s_=(.3, .3), kind="AREA": light(kind, "l", R, p, e, c, t, s_, vis=False); cool, warm = (.75, .95, .95), (1., .80, .55)
    def shell(w, d, h, fl="floor", wl="wall", ce="ceil"): [L.box("s", sz, M(m), R, p, bev=0, room=True) for sz, m, p in (((w, d, .1), fl, (0, d / 2, -.05)), ((w, d, .1), ce, (0, d / 2, h + .05)), ((w, .1, h), wl, (0, d + .05, h / 2)), ((w, .1, h), wl, (0, -.05, h / 2)), ((.1, d + .2, h), wl, (-w / 2 - .05, d / 2, h / 2)), ((.1, d + .2, h), wl, (w / 2 + .05, d / 2, h / 2)))]
    def fixture(p, e, sz=(1.2, .16), col=cool): bx((sz[0] + .06, sz[1] + .06, .05), "cab", (p[0], p[1], p[2] + .03)); q = L.box("tube", (*sz, .015), M("lum") if "lum" in _m else _m.setdefault("lum", L.glow("tube lit", (.80, 1., .95), 5.)), R, p, bev=0); q.visible_diffuse = False; lt((p[0], p[1], p[2] - .02), e, col, (p[0], p[1], 0), sz)
    if k == 1:                                                              # car park in the rain
        bx((40, 40, .1), "tarmac", (0, 8, -.05), b=0); [bx((.10, 4.4, .004), "white", (-5 + i * 2.55, 8.2, .001), b=0) for i in range(6)]; bx((24, .25, 1.0), "concrete", (0, 11.6, .5), b=.02); [bx((3.6, .12, 1.6), "rack", (-9 + i * 3.7, 12.4, 1.6)) for i in range(6)]
        P, lo = L.field((-1.05, -2.35, -.05), (1.05, 2.35, 1.6), .05); f = L.rbox(P, (0, 0, .58), (.86, 2.12, .32), .22); f = L.smin(f, L.rbox(P, (0, .15, 1.02), (.66, 1.12, .40), .28), .16)
        for sx in (-1, 1):
            for y in (-1.35, 1.35): f = np.maximum(f, -(np.maximum(np.hypot(P[..., 1] - y, P[..., 2] - .33) - .37, .55 - P[..., 0] * sx)))
        co, F = L.nets(f, lo, .05); c = L.mesh("car", co, F, M("carp"), R); c.location = (1.40, 8.4, 0); e = L.empty("car", R, (1.40, 8.4, 0)); G = M("glassd")
        for p, sz, rr_ in (((0, -.985, 1.10), (1.12, .02, .40), (-32, 0, 0)), ((0, 1.27, 1.12), (1.08, .02, .36), (30, 0, 0)), ((.665, .12, 1.12), (.02, 1.55, .32), (0, -12, 0)), ((-.665, .12, 1.12), (.02, 1.55, .32), (0, 12, 0))): L.box("w", sz, G, e, p, rr_, bev=.008)
        [L.lathe("wheel", L.soft([(0, -.10), (.20, -.10), (.31, -.09), (.325, -.06), (.325, .07), (.30, .09), (.20, .08), (.18, .05), (0, .06)], .02), M("rubber"), e, (sx * .74, y, .325), (0, 90 * sx, 0), 32) for sx in (-1, 1) for y in (-1.35, 1.35)]; [L.box("lamp", (.30, .04, .11), M("chrome"), e, (sx * .58, -2.115, .62), bev=.02) for sx in (-1, 1)]; L.box("plate", (.46, .02, .10), M("white"), e, (0, -2.13, .42), bev=.004)
        L.tube("post", [(-3.2, 10.9, 0), (-3.2, 10.9, 4.6)], .06, M("rack"), R, 16); L.tube("arm", L.spline([(-3.2, 10.9, 4.55), (-3.1, 10.4, 4.85), (-2.9, 9.4, 4.9)], 12), .04, M("rack"), R); bx((.3, .6, .10), "lum" if "lum" in _m else "white", (-2.9, 9.3, 4.86)); lt((-2.9, 9.3, 4.78), 520, (1., .72, .42), (-1.6, 8.0, 0), (.4, .4)); lt((7, 3, 6), 160, (.5, .7, 1.), (0, 8, 0), (2, 2)); r = np.random.RandomState(1); m = 420; p = np.c_[-6 + 12 * r.rand(m), 3 + 8 * r.rand(m), 5 * r.rand(m)]; v = np.stack([p + (a * .004 + b * .02, 0, b * .26) for a, b in ((-1, 0), (1, 0), (1, 1), (-1, 1))], 1); q = L.mesh("rain", v.reshape(-1, 3), np.arange(m * 4).reshape(-1, 4), L.glow("rain far", (.6, .75, .9), .35), R); q.visible_shadow = False; return (-2.6, .6, 4.0), (.35, 8.6, .4), .62, .95
    if k == 2:                                                              # lobby
        shell(6, 7, 3.0); bx((2.6, .60, 1.05), "wood", (-.9, 4.7, .525), b=.02); bx((2.8, .76, .05), "concrete", (-.9, 4.7, 1.07)); bx((.34, .05, .26), "black", (-1.3, 4.8, 1.26)); [bx((.05, .05, 2.5), "steel", (x, 6.9, 1.25)) for x in (.75, 1.65, 2.55)]; bx((1.8, .02, 2.4), "glassd", (1.65, 6.92, 1.2), b=0); [bx((.03, .04, .5), "chrome", (x, 6.86, 1.1)) for x in (1.58, 1.72)]; bx((1.9, .06, .10), "steel", (1.65, 6.9, 2.52)); bx((1.5, .95, .012), "rubber", (1.65, 6.1, .006))
        for i in range(3): e = L.empty("ch", R, (2.55, 2.4 + i * .62, 0), (0, 0, -90)); L.box("s", (.52, .5, .07), M("seat"), e, (0, 0, .42), bev=.025, seg=3); L.box("bk", (.52, .06, .42), M("seat"), e, (0, .26, .70), (-10, 0, 0), bev=.025, seg=3); [L.tube("lg", [(x, y, 0), (x, y, .40)], .012, M("chrome"), e) for x in (-.2, .2) for y in (-.2, .2)]
        s_ = NS_(R); [Office.plant(s_, p, 1) for p in ((-.05, 4.6, 1.095),)]; e = L.empty("big", R, (.35, 6.35, 0)); e.scale = (6.5, 6.5, 6.5); Office.plant(NS_(e), (0, 0, 0), 1); L.text("t", "RECEPTION", .035, M("steel"), R, (-1.2, 6.985, 1.95), (90, 0, 0)); fixture((-.9, 4.4, 2.95), 75, (1.6, .2)); fixture((1.6, 5.4, 2.95), 22, (.5, .5)); return (-2.6, .5, 2.75), (.30, 5.2, .55), .72, 1.0
    if k == 3:                                                              # lift
        shell(3.2, 4.2, 2.6); bx((1.5, .10, 2.30), "steel", (0, 4.18, 1.15)); [bx((.575, .05, 2.08), "chrome", (sx * .29, 4.13, 1.04), b=.003) for sx in (-1, 1)]; bx((.006, .06, 2.08), "ink", (0, 4.11, 1.04), b=0); bx((.44, .05, .16), "black", (0, 4.12, 2.21)); L.text("t", "3", .014, M("led_r"), R, (0, 4.09, 2.21), (90, 0, 0)); bx((.12, .03, .26), "steel", (.98, 4.18, 1.15)); [L.lathe("btn", L.soft([(.022, 0), (.022, .008), (0, .010)], .002), M("bulb" if i else "cream"), R, (.98, 4.162, 1.10 + i * .09), (90, 0, 0), 24) for i in range(2)]; bx((1.5, .9, .010), "rubber", (0, 3.5, .005)); L.lathe("ash bin", L.soft([(0, 0), (.14, 0), (.14, .62), (.11, .64), (.10, .60), (0, .60)], .01), M("dark"), R, (-1.15, 3.85, 0)); Office.plant(NS_(R2 := L.empty("p", R, (1.25, 3.8, 0))), (0, 0, 0), 1); R2.scale = (5, 5, 5); L.sheet("notice", .30, .42, M("form"), R, (-1.05, 4.19, 1.55), (90, 0, 1), .012, 4); fixture((0, 2.7, 2.55), 42, (.9, .16)); return (-1.35, .35, 2.4), (.10, 3.9, .85), .62, 1.0
    if k == 4:                                                              # stairs
        shell(3.0, 6.0, 5.2, "concrete"); n = 12
        for i in range(n): bx((1.35, .29, .17 * (i + 1)), "concrete", (-.75, 1.9 + i * .28, .085 * (i + 1)), b=.008); bx((1.35, .035, .006), "yell", (-.75, 1.775 + i * .28, .17 * (i + 1) + .002), b=0)
        bx((3.0, 1.2, .18), "concrete", (0, 5.75, 1.98)); [bx((1.35, .29, .10), "concrete", (.72, 5.05 - i * .28, 2.14 + i * .17), b=.008) for i in range(n)]; [bx((1.35, .035, .17), "concrete", (.72, 5.18 - i * .28, 2.14 + i * .17), b=.004) for i in range(n)]
        for z in (.95, .55): L.tube("rail", [(-.05, 1.7, .10 + z), (-.05, 1.9 + 11 * .28, 2.05 + z)], .020 if z > .9 else .010, M("red"), R, 12)
        [L.tube("b", [(-.05, 1.9 + i * .28, .17 * i + .15), (-.05, 1.9 + i * .28, .17 * i + 1.10)], .008, M("rack"), R) for i in range(n)]; L.lathe("bucket", [(0, .005), (.12, .005), (.15, .28), (.145, .28), (.115, .01), (0, .01)], M("red"), R, (.75, 1.7, 0)); fixture((-.7, 3.4, 5.1), 170, (1.2, .2)); lt((1.0, 1.0, 2.9), 14, warm, (.2, 2.5, 0)); return (1.30, .20, 3.0), (-.62, 3.3, .95), .72, 1.0
    if k == 5:                                                              # corridor
        shell(2.2, 14, 2.6)
        for i in range(5):
            for sx in (-1, 1): y = 2.6 + i * 2.6; bx((.05, .90, 2.05), "doorm", (sx * 1.085, y, 1.02)); [bx((.07, .06, 2.12), "cab", (sx * 1.08, y + a, 1.06)) for a in (-.49, .49)]; bx((.07, 1.04, .06), "cab", (sx * 1.08, y, 2.10)); L.lathe("k", [(.0, .05), (.028, .045), (.028, .03), (.01, .02), (.01, 0)][::-1], M("brass"), R, (sx * 1.06, y - .36, 1.02), (0, -90 * sx, 0), 20); bx((.012, .14, .09), "white", (sx * 1.055, y, 1.62))
        for i, e in enumerate((26, 0, 34, 40)):
            if e: fixture((0, 3.4 + i * 2.9, 2.55), e, (.16, 1.2))
            else: bx((.16, 1.2, .04), "white", (0, 3.4 + i * 2.9, 2.55))
        bx((.62, .05, .20), "leaf", (0, 13.6, 2.32)); L.text("t", "EXIT", .020, _m.setdefault("exit", L.glow("exit", (.3, 1., .5), 5.)), R, (0, 13.56, 2.32), (90, 0, 0)); L.lathe("mop bucket", [(0, .02), (.15, .02), (.18, .32), (.175, .32), (.145, .03), (0, .03)], M("yell"), R, (.62, 4.7, 0)); L.tube("mop", [(.62, 4.7, .1), (.98, 4.9, 1.45)], .012, M("wood"), R)
        for a in (-1, 1): bx((.30, .012, .62), "yell", (-.45, 5.4 + a * .13, .30), (a * 13, 0, 0));
        return (.80, .25, 2.40), (-.15, 6.2, .62), .62, 1.0
    if k == 6:                                                              # canteen
        shell(7, 8, 2.9, "tile"); r = np.random.RandomState(3)
        for i in range(2):
            for j in range(2):
                x, y = -1.6 + i * 2.5, 3.0 + j * 2.3; bx((1.5, .8, .04), "cream", (x, y, .74), b=.01); [L.tube("l", [(x + a * .62, y + b * .30, 0), (x + a * .62, y + b * .30, .72)], .018, M("chrome"), R) for a in (-1, 1) for b in (-1, 1)]; L.lathe("salt", L.soft([(0, 0), (.02, 0), (.018, .06), (.012, .075), (0, .078)], .004), M("chrome"), R, (x + .1, y, .76), n=16)
                for a in (-1, 1):
                    for b in (-.38, .38): e = L.empty("c", R, (x + b, y + a * (.62 + .06 * r.rand()), 0), (0, 0, (0 if a > 0 else 180) + 22 * (r.rand() - .5))); L.box("s", (.38, .38, .02), M("red"), e, (0, 0, .45), bev=.008); L.box("b", (.36, .02, .20), M("red"), e, (0, .20, .74), (-8, 0, 0), bev=.008); [L.tube("l", [(p, q, 0), (p, q, .45 if q < 0 else .82)], .010, M("chrome"), e) for p in (-.17, .17) for q in (-.17, .18)]
        bx((1.0, .75, 1.9), "red", (2.2, 7.55, .95), b=.02); q = bx((.66, .02, 1.25), "lum" if "lum" in _m else "white", (2.08, 7.165, 1.16)); q.visible_diffuse = False
        for i in range(5): bx((.66, .10, .012), "steel", (2.08, 7.10, .62 + i * .24)); [L.lathe("can", L.soft([(0, 0), (.032, 0), (.032, .115), (.026, .125), (0, .125)], .004), M(("phone", "carp", "yell", "leaf")[(i + j) % 4]), R, (1.81 + j * .09, 7.10, .627 + i * .24), n=16) for j in range(7)]
        bx((.18, .02, .30), "black", (2.57, 7.165, 1.25)); lt((2.08, 6.95, 1.2), 26, (.75, .95, 1.), (1.0, 3, .3), (.7, 1.2)); bx((2.8, .6, 1.0), "steel", (-1.4, 7.6, .5)); bx((2.9, .7, .04), "steel", (-1.4, 7.55, 1.02)); fixture((-1.4, 6.6, 2.85), 60); return (-3.1, .4, 2.6), (.45, 5.3, .55), .72, 1.0
    if k == 8:                                                              # loading bay
        shell(7, 8, 4.0, "concrete", "concrete", "rack"); [bx((3.6, .05, .115), "steel", (.4, 7.93, .07 + i * .125), (9, 0, 0), .02) for i in range(25)]; [bx((.16, .16, 3.2), "yell", (x, 7.88, 1.6)) for x in (-1.5, 2.3)]; bx((4.0, .40, .40), "rack", (.4, 7.8, 3.35)); r = np.random.RandomState(2)
        def pallet(x, y, a): e = L.empty("pal", R, (x, y, 0), (0, 0, a)); [L.box("p", (1.2, .10, .02), M("wood"), e, (0, -.4 + i * .16, .13), bev=.002) for i in range(6)]; [L.box("p", (.10, .95, .10), M("wood"), e, (q, 0, .06), bev=.002) for q in (-.52, 0, .52)]; return e
        for x, y, a, n in ((-2.3, 5.9, 8, 7), (-1.9, 3.9, -14, 4), (2.7, 5.4, 90, 0)):
            e = pallet(x, y, a)
            for i in range(n): q = L.box("carton", (.52, .42, .36), M("card"), e, (-.28 + (i % 2) * .55, -.22 + (i // 2 % 2) * .45, .33 + (i // 4) * .37), (0, 0, 7 * (r.rand() - .5)), bev=.004); L.box("tape", (.05, .424, .362), M("cream"), q, bev=.004)
        e = L.empty("truck", R, (1.5, 5.6, 0), (0, 0, 25)); [L.tube("t", L.spline([(x, 0, .12), (x, .05, .7), (x, .16, 1.15), (x * .6, .24, 1.25)], 20), .016, M("red"), e) for x in (-.2, .2)]; [L.tube("t", [(-.2, .02 + z * .06, z), (.2, .02 + z * .06, z)], .012, M("red"), e) for z in (.3, .6, .9)]; L.box("t", (.45, .24, .012), M("steel"), e, (0, -.12, .02)); [L.lathe("w", L.soft([(0, -.03), (.12, -.03), (.13, .0), (.12, .03), (0, .03)], .01), M("rubber"), e, (x, .10, .13), (0, 90, 0), 24) for x in (-.27, .27)]; [bx((.22, .05, .004), "yell", (-1.2 + i * .42, 7.0, .002), (0, 0, 45), 0) for i in range(9)]; fixture((.4, 5.6, 3.7), 170, (1.4, .3)); return (3.1, .6, 3.4), (-.45, 5.9, .75), .70, 1.0
    shell(4.4, 9, 2.9, "concrete"); r = np.random.RandomState(7)            # archive
    for sx in (-1.55, 1.55):
        for j in range(3):
            y = 2.9 + j * 2.0; [bx((.035, .035, 2.3), "rack", (sx + a, y + b, 1.15)) for a in (-.33, .33) for b in (-.93, .93)]
            for z in (.12, .70, 1.28, 1.86):
                bx((.70, 1.9, .02), "rack", (sx, y, z)); yy = y - .86
                while yy < y + .62:
                    w = .26 + .10 * r.rand(); h_ = .28 + .12 * r.rand()
                    if r.rand() > .12: bx((.5, w, h_), "card" if r.rand() > .3 else ("case", "doorm", "black")[r.randint(3)], (sx, yy + w / 2, z + .01 + h_ / 2), (0, 0, 5 * (r.rand() - .5)), .004); bx((.004, w * .5, .07), "white", (sx - np.sign(sx) * .257, yy + w / 2, z + h_ * .62), (0, 0, 0), 0)
                    yy += w + .02
    e = L.empty("ladder", R, (.62, 6.6, 0), (0, 0, -20)); [L.tube("ld", [(x, 0, 0), (x * .7, .42, 1.6)], .016, M("wood"), e) for x in (-.24, .24)]; [L.box("st", (.44, .10, .02), M("wood"), e, (0, .42 * z / 1.6, z)) for z in (.35, .7, 1.05, 1.4)]; bx((.45, .35, .30), "card", (-.35, 4.3, .15), (0, 0, 22)); L.tube("wire", [(0, 4.9, 2.9), (0, 4.9, 2.35)], .005, M("rubber"), R); q = L.lathe("bulb", [(.02, .02), (.045, -.05), (.035, -.09), (0, -.105)][::-1], M("bulb"), R, (0, 4.9, 2.33), n=20); q.visible_shadow = False; light("POINT", "l", R, (0, 4.9, 2.25), 62, (1., .80, .55), size=(.05,)); return (-1.0, .30, 2.65), (.18, 5.2, .72), .62, 1.0
class NS_:
    def __init__(s, R): s.R = R

# ---------------------------------------------------------------- all together
class Station:
    def __init__(s, clock=3 + 7 / 60):
        s.mon = [1.] * 9; s.lev = [1.] * 9; s.dust = [1.] * 9; s.power = 1.; s.clock = clock; s.scr = []; s.osd = []; s.lens = []
        for k in range(1, 10):
            if k == 7: p, t = (np.array(q) + COPY for q in CAM7); f, g = .80, 2.1
            else: o = np.array([(k - 5) * 40., 90., 0.]); p, t, f, g = place(k, o); L.merge(bpy.data.objects[f"place {k}"], f"place {k} baked"); g *= 1.75; p, t = np.array(p) + o, np.array(t) + o
            s.scr.append(screen_mat(k, p, t, f, g)); s.lens.append((p, t, f))
            e = L.empty(f"lens {k}", None, p); e.rotation_euler = Vector(t - p).to_track_quat("-Z", "Y").to_euler(); d = .06; x, y = f * d, f * d * .75; m = M("osd"); a = L.text("osd", f"CAM {k}", x * .0165, m, e, (-x * .60, y * .80, -d)); b = L.text("osd time", "03:07:00", x * .0145, m, e, (x * .52, -y * .83, -d)); r = L.lathe("rec", [(x * .022, 0), (0, .00001)], M("led_r"), e, (x * .80, y * .80, -d), n=20)
            for q in (a, b, r): q.visible_shadow = q.visible_diffuse = q.visible_glossy = False
            s.osd.append((b, x * .0145))
        s.copy = Office("office copy", COPY, s.scr); s.real = Office("office", (0, 0, 0), s.scr); s._sec = None
        s.copy.fill = 3.2; l = light("SPOT", "chair light", s.copy.R, (.55, -.75, 2.38), 42., (.70, .88, 1.), (0, .33, .6), (.12,), spot=48, blend=.9)      # camera seven sees better in the dark than we do: the chair must read at once
        for a, b in zip(s.copy.baked, s.real.baked): a.data = b.data            # both offices share one set of meshes
        s.copy.drops.data = s.real.drops.data; s.copy.streaks.data = s.real.streaks.data
    def update(s, t):
        for k, (m, v) in enumerate(s.scr): v["on"].default_value = s.mon[k]; v["time"].default_value = t; v["lev"].default_value = s.lev[k]; v["dust"].default_value = s.dust[k]; next(n for n in led_mat(k).node_tree.nodes if n.type == "EMISSION").inputs["Strength"].default_value = 9. if s.mon[k] > .02 else 0.
        next(n for n in socket_led().node_tree.nodes if n.type == "EMISSION").inputs["Strength"].default_value = 14. * s.power + .06
        for o in (s.real, s.copy): o.clock = s.clock; o.update(t, s.mon)
        sec = int(math.floor(s.clock * 3600 + t + 1e-3))
        if sec != s._sec: s._sec = sec; [L.retext(o, f"{sec // 3600 % 24:02d}:{sec // 60 % 60:02d}:{sec % 60:02d}", px) for o, px in s.osd]
def build(**k): return Station(**k)
def tune(sc, exposure=.35):
    """render settings for this film: stop early where the picture is already clean. Call it after kit.reset"""
    c = sc.cycles; c.adaptive_min_samples = 14; c.adaptive_threshold = .12; c.max_bounces = 4; c.transparent_max_bounces = 24; c.sample_clamp_indirect = 2.5; c.sample_clamp_direct = 0; c.use_light_tree = False; c.light_sampling_threshold = .02; c.blur_glossy = 1.; sc.view_settings.exposure = exposure; sc.world = bpy.data.worlds.new("night"); sc.world.color = (.002, .003, .005)
