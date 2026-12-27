"""CAMERA SEVEN, the film.   setup(w, h) builds everything once, at(t) poses everything for second t.

There is no second in this file. on("lifts") is the moment the voice begins that word, off("lifts") the moment it ends, and
B (one beat) is the average time the voice takes for a word. A new recording moves and stretches the whole film with it.
Order: 1 the voice   2 tools   3 the set   4 what Bob does   5 the things on the desk and the screens   6 the camera"""
import bpy, json, math, os, numpy as np
from mathutils import Vector, Matrix, Euler
import kit, look as L, bob, office
from look import rot, TAU

# ================================================================ 1  the voice
_J = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "timing.json"), encoding="utf-8"))
_W = [(a, b, "".join(c for c in w.lower() if c.isalnum())) for a, b, w in _J["words"]]
END = _J["length"]; B = (_W[-1][1] - sum(q[0] - p[1] for p, q in zip(_W, _W[1:]) if q[0] - p[1] > 1.)) / (len(_W) - .785)          # the long pause and the silent end do not slow the beat down
END = max(END, _W[-1][1] + 11.4 * B)         # the last thought needs this much silence after the last word, even if the recording is shorter: he stops waving, knocks, understands, and wipes us back to the start

def _find(phrase, n):
    p = ["".join(c for c in w.lower() if c.isalnum()) for w in phrase.split()]
    hits = [i for i in range(len(_W) - len(p) + 1) if [w[2] for w in _W[i:i + len(p)]] == p]
    if len(hits) <= n: raise SystemExit(f"Error: timing.json does not contain '{phrase}' number {n + 1}")
    return _W[hits[n]][0], _W[hits[n] + len(p) - 1][1]
def on(phrase, n=0, f=0., b=0.):
    """start of the words; f = 0..1 walks through them, b = beats added"""
    s, e = _find(phrase, n); return s + (e - s) * f + b * B
def off(phrase, n=0, b=0.): return _find(phrase, n)[1] + b * B

# ================================================================ 2  tools
def sm(x): x = min(1., max(0., x)); return x * x * (3 - 2 * x)
def ramp(t, a, b): return sm((t - a) / max(b - a, 1e-6))
def tr(t, *keys):
    """a curve through (time, value) keys, value = number or tuple. It rests at every turning point and flows through the others"""
    T = [k[0] for k in keys]; V = np.array([np.atleast_1d(np.asarray(k[1], float)) for k in keys]); one = np.ndim(keys[0][1]) == 0
    if t <= T[0]: r = V[0]
    elif t >= T[-1]: r = V[-1]
    else:
        i = max(j for j in range(len(T)) if T[j] <= t + 1e-6); i = min(i, len(T) - 2); h = np.maximum(np.diff(T), 1e-6)[:, None]; d = np.diff(V, axis=0) / h; jump = h[:, 0] < .11 * B      # two keys that close are a cut, not a movement
        if jump[i]: r = V[i + 1] if t + 1e-6 >= T[i + 1] else V[i]; return float(r[0]) if one else tuple(float(x) for x in r)
        def slope(j):
            if j == 0 or j == len(T) - 1 or jump[j - 1] or jump[j]: return np.zeros(V.shape[1])
            a, b = d[j - 1], d[j]; w1, w2 = 2 * h[j] + h[j - 1], h[j] + 2 * h[j - 1]
            with np.errstate(divide="ignore", invalid="ignore"): m = (w1 + w2) / (w1 / a + w2 / b)
            return np.where(a * b > 0, m, 0.)
        H = h[i]; u = (t - T[i]) / H; r = V[i] * (1 + 2 * u) * (1 - u) ** 2 + slope(i) * H * u * (1 - u) ** 2 + V[i + 1] * u * u * (3 - 2 * u) + slope(i + 1) * H * u * u * (u - 1)
    return float(r[0]) if one else tuple(float(x) for x in r)
def step_(t, keys, dur):
    """(index, 0..1) of the change that is happening: key i is reached dur after its time"""
    i = max([j for j in range(len(keys)) if keys[j][0] <= t] or [0]); return i, (1. if i == 0 else sm((t - keys[i][0]) / dur))
def v3(*p): return np.array(p, float)

# ================================================================ 3  the set
FACE = bob.EXPR
# Bob never speaks: his mouth is shut in every face except the ones where he reacts (shout, trapped, beam). His eyes open in four steps: puzzled, worried, shocked, hopeful
FACE.update(decide=dict(lid_up=.98, lid_low=.55, brow=-.45, brow_angry=.45, pucker=.12, worry=.15), held=dict(lid_up=1.6, lid_low=1., brow=.35, brow_worry=.9, worry=.25, pucker=.6, pupil=.95),
    clench=dict(lid_up=0., lid_low=.15, brow=-.55, brow_worry=1., worry=.7, pucker=.35), relief=dict(lid_up=1.75, lid_low=.32, brow=1.15, brow_worry=.12, smile=1., mouth_open=.62, pupil=1.2), stare=dict(lid_up=1.75, lid_low=1.35, brow=.9, brow_worry=.8, worry=.55, pupil=.85), uneasy=dict(lid_up=1.6, lid_low=1.2, brow=.7, brow_worry=.9, worry=.7, pupil=.9),
    puzzled=dict(lid_up=1.18, lid_low=.9, brow=.35, brow_worry=.6, worry=.45, mouth_x=.6), friendly=dict(lid_up=1.22, lid_low=.75, brow=.6, brow_worry=.35, smile=.5, pupil=1.05), let_down=dict(lid_up=1.25, lid_low=1., brow=.25, brow_worry=1., worry=.9),
    anxious=dict(lid_up=1.48, lid_low=1.05, brow=.45, brow_worry=1., worry=.6, pupil=.95), alarmed=dict(lid_up=1.62, lid_low=1.2, brow=.65, brow_worry=1., worry=1., pupil=.88), push=dict(lid_up=1.45, lid_low=.8, brow=-.1, brow_worry=.8, worry=.8, pucker=.25),
    agape=dict(lid_up=2., lid_low=1.6, brow=1., brow_worry=.8, mouth_open=.85, pupil=.72), stunned=dict(lid_up=1.9, lid_low=1.45, brow=.8, brow_worry=1., worry=.7, pupil=.8),
    composed=dict(lid_up=1.6, lid_low=1., brow=.6, brow_worry=.5, worry=.05, pupil=.92), stiff=dict(lid_up=1.9, lid_low=1.4, brow=.65, brow_worry=.8, worry=.9, pucker=.12, pupil=.76), listen=dict(lid_up=1.65, lid_low=1., brow=.7, brow_worry=.5, worry=.1), dawning=dict(lid_up=2., lid_low=1.45, brow=1.1, brow_worry=.35, smile=.12, pupil=1.05),
    hope=dict(lid_up=1.65, lid_low=.9, brow=.8, brow_worry=.7, smile=.35, pupil=1.1), tug=dict(lid_up=1.45, lid_low=.6, brow=-.05, brow_worry=.8, worry=.5, pucker=.3), jolt=dict(lid_up=2., lid_low=1.6, brow=1., brow_worry=.8, mouth_open=.22, worry=.4, pupil=.75),
    count=dict(lid_up=1.7, lid_low=1.15, brow=.6, brow_worry=.9, worry=.25, pucker=.3, pupil=1.25), gulp=dict(lid_up=1.35, lid_low=.8, brow=.5, brow_worry=1., worry=.9, pucker=.75, pupil=1.2), waits7=dict(lid_up=1.5, lid_low=.9, brow=.6, brow_worry=.5, smile=.2, pupil=1.05), happy7=dict(lid_up=1.6, lid_low=.7, brow=.8, brow_worry=.5, smile=.55, mouth_open=.10, pupil=1.1),
    beam=dict(lid_up=1.5, lid_low=.35, brow=.9, brow_worry=.1, smile=1., mouth_open=.35, pupil=1.15), trapped=dict(lid_up=2., lid_low=1.6, brow=1., brow_worry=1., worry=.45, mouth_open=.09, pucker=.75, pupil=.68), doubt=dict(lid_up=1.5, lid_low=1.05, brow=.45, brow_worry=.75, worry=.35, pupil=.9))
# one clear face for every scene, and a climb from the first to the last: eyes 70 % at second 0, 100 % only at the empty chair that spins, at "three", and at the very end. smile < 0 is a line that goes down
FACE.update(stare=dict(lid_up=1.32, lid_low=.95, brow=.35, brow_worry=.75, worry=.10, smile=-.30, pucker=.50, pupil=.95), uneasy=dict(lid_up=1.36, lid_low=1., brow=.45, brow_worry=.9, worry=.25, smile=-.35, pucker=.2, pupil=.95),
    told=dict(lid_up=1.40, lid_low=.85, brow=.02, brow_worry=.35, smile=-.45, pupil=.92), puzzled=dict(lid_up=1.40, lid_low=.95, brow=.75, brow_worry=.85, worry=.15, smile=-.25, pucker=.25, mouth_x=.4), friendly=dict(lid_up=1.40, lid_low=.72, brow=.65, brow_worry=.35, smile=.6, pupil=1.05), let_down=dict(lid_up=1.40, lid_low=1., brow=.25, brow_worry=1., worry=.5, smile=-.45),
    anxious=dict(lid_up=1.50, lid_low=1.05, brow=.45, brow_worry=1., worry=.3, smile=-.35, pupil=.95), alarmed=dict(lid_up=1.66, lid_low=1.2, brow=.70, brow_worry=1., worry=.6, smile=-.45, pupil=.88), decide=dict(lid_up=1.05, lid_low=.55, brow=-.50, brow_angry=.55, pucker=.15, smile=-.30), push=dict(lid_up=1.30, lid_low=.6, brow=-.35, brow_angry=.25, brow_worry=.35, smile=-.45, pucker=.2),
    held=dict(lid_up=1.55, lid_low=1., brow=.35, brow_worry=.7, smile=-.30, pucker=.5, pupil=.95), stunned=dict(lid_up=1.9, lid_low=1.45, brow=.8, brow_worry=1., worry=.4, smile=-.35, mouth_open=.10, pupil=.8), stiff=dict(lid_up=1.22, lid_low=.45, brow=.60, brow_worry=0., smile=-.16, pucker=.18), composed=dict(lid_up=1.30, lid_low=.7, brow=.45, brow_worry=.15, smile=-.10, pucker=.10),
    listen=dict(lid_up=1.45, lid_low=.8, brow=.55, brow_worry=.35, smile=.28), dawning=dict(lid_up=1.78, lid_low=1.15, brow=.85, brow_worry=1., worry=.15, smile=-.35, mouth_open=.17, pupil=.92), hope=dict(lid_up=1.55, lid_low=.9, brow=.5, brow_worry=.9, smile=-.15, pupil=1.1), tug=dict(lid_up=1.40, lid_low=.6, brow=-.15, brow_worry=.7, worry=.2, smile=-.40, pucker=.25),
    count=dict(lid_up=1.70, lid_low=1.1, brow=.55, brow_worry=.95, worry=.15, smile=-.42, pucker=.12, pupil=1.2), count3=dict(lid_up=2., lid_low=1.5, brow=1., brow_worry=1., worry=.25, smile=-.50, pucker=.12, pupil=1.1), gulp=dict(lid_up=1.45, lid_low=.8, brow=.5, brow_worry=1., worry=.5, smile=-.3, pucker=.75, pupil=1.15),
    waits7=dict(lid_up=1.5, lid_low=.9, brow=.55, brow_worry=.55, smile=-.05, pupil=1.05), doubt=dict(lid_up=1.55, lid_low=1.05, brow=.45, brow_worry=.85, worry=.2, smile=-.40, pupil=.95), trapped=dict(lid_up=2., lid_low=1.6, brow=1., brow_worry=1., worry=.35, smile=-.45, mouth_open=.14, pucker=.45, pupil=.68))
_F = bob._F; _shut = [_F(1., 0, 22), _F(1., 0, 22), _F(1., 0, 22), _F(1., 0, 22)]
bob.POSES.update(knock=[*bob.POSES["fist"][:4], (0, 60, 80)], one=[_F(.02, 2), *_shut[1:], (18, 66, 44)], two=[_F(.02, 9), _F(.02, -7), *_shut[2:], (18, 70, 46)], three=[_F(.02, 12), _F(.0, 0), _F(.03, -12), _shut[3], (16, 74, 48)])

P7 = v3(-.418, 1.135, .954); LENS7 = v3(*office.CAM7[0]); PLUG = v3(*office.PLUG); COPY = office.COPY; MUG = office.MUG; DESK = office.DESK
SEAT = office.SEAT

def setup(w, h):
    global CHAIRLIGHT, st, b, bobs, cam, sc, tall, rig, zoom7, lift, moth, car, steam, far
    tall = h > w; sc = kit.reset(w, h, 48); office.tune(sc, .55); sc.render.use_motion_blur = False
    st = office.build(); CHAIRLIGHT = bpy.data.objects["chair light"]; b =bob.build(); bobs = (b, bob.build("Bob on the screen", b.M)); bobs = tuple((q, list(q.R.children_recursive)) for q in bobs)          # one in the room, one behind the glass: for four seconds we need both
    cam = kit.camera(35, 4., 1.); cam.data.sensor_width = 36
    # camera seven can zoom: the shader numbers that hold its field of view
    m = st.scr[6][0]; f = .80; zoom7 = dict(f=[(i, i.default_value / f) for n in m.node_tree.nodes if n.type == "MATH" and n.operation == "MULTIPLY" for i in [n.inputs[1]] if not i.is_linked and any(abs(i.default_value - x) < 1e-5 for x in (f, f * .75))])
    vm = [n for n in m.node_tree.nodes if n.type == "VECT_MATH"]
    for k, v in enumerate(axes7(office.CAM7[1])): zoom7[k] = [i for n in vm for i in n.inputs if i.type == "VECTOR" and not i.is_linked and (Vector(i.default_value) - v).length < 1e-4]; assert zoom7[k], "camera seven has other nodes now"
    for mt_, _ in st.scr:                                                  # less dust on the glass and a finer grain: the film lights would turn them into snow
        for n in mt_.node_tree.nodes:
            if n.type == "MATH" and n.operation == "MULTIPLY" and not n.inputs[1].is_linked:
                for old, new in ((.10, .012), (.045, .010), (.32, .22)):
                    if abs(n.inputs[1].default_value - old) < 1e-6: n.inputs[1].default_value = new; break
    # the red lamp on the housing of camera seven shines into its own lens: it is folded away
    for o in st.real.baked:
        me = o.data if o else None; r_ = [i for i, m_ in enumerate(me.materials) if m_ and m_.name == "led r"] if me else []
        if r_:
            co = np.empty(len(me.vertices) * 3, "f4"); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3); mi = np.empty(len(me.polygons), "i4"); me.polygons.foreach_get("material_index", mi); near = np.linalg.norm(co - np.array(office.CAM7[0], "f4"), axis=1) < .2
            v = np.unique([i for p in np.where(np.isin(mi, r_))[0] for i in me.polygons[int(p)].vertices if near[i]]).astype(int)
            if len(v): co[v] = np.array(office.CAM7[0], "f4") + (.09, -.12, .05); me.vertices.foreach_set("co", co.ravel()); me.update()
    sc.cycles.sample_clamp_direct = 6.; sc.cycles.adaptive_min_samples = 14; sc.render.image_settings.compression = 5      # three seconds a picture
    # three lights that belong to the film and not to the room: they follow the shot
    rig = {k: office.light("AREA", f"film {k}", None, (0, 0, 3), 1., (1, 1, 1), (0, 0, 0), s) for k, s in (("key", (.45, .35)), ("rim", (.5, .9)), ("fill", (.9, .7)), ("seat", (.5, .5)))}
    global NOKEY; NOKEY = bpy.data.collections.new("not lit by the key")          # the key stands right in front of camera seven: it must not draw its own edge on the case or light up the dust on the glass
    for o in st.real.cols[0].children_recursive:
        if o.type == "MESH": NOKEY.objects.link(o)
    for q in NOKEY.collection_objects: q.light_linking.link_state = "EXCLUDE"
    global ONLYBOB; ONLYBOB = bpy.data.collections.new("lit by the key in the dark")          # in the dark the key belongs to him and the plug alone, the room behind him stays black
    for o in [*bobs[0][1], *st.real.pg.children_recursive, st.real.pcable]:
        if o.type in ("MESH", "CURVES"): ONLYBOB.objects.link(o)
    global ONLYCHAIR; ONLYCHAIR = bpy.data.collections.new("lit by the seat light, upright")          # upright the backrest looks out between his face and the monitor: a light from our own place reaches it, and it reaches nothing else
    for o in st.real.ch.children_recursive:
        if o.type == "MESH": ONLYCHAIR.objects.link(o)
    global BOBTEL; BOBTEL = bpy.data.collections.new("lit by the desk lamp on the phone")          # the lamp and the screens model him and the receiver; the wall behind him stays a stop darker
    for o in [*bobs[0][1], *st.real.rc.children_recursive, st.real.cord]:
        if o.type in ("MESH", "CURVES"): BOBTEL.objects.link(o)
    small_screens(); steam_(); shine_(); spark_(); cctv_(); chair7_(); tape_(w, h); sleeve_(); bpy.context.view_layer.update()
    far = [o for o in sc.objects if o.type == "LIGHT" and (o.matrix_world.translation.y > 30 or o.matrix_world.translation.y < -30)]          # lights that only a camera of the building can see

def chair7_():
    """the chair that camera seven films. Its green picture turns our orange into brown, and black steel vanishes on the dark floor: so this chair is dyed deeper and its post and feet are pale steel. On the screen it then looks like the real one"""
    L.Mat.baked = True; cloth = L.cloth("seat cloth 7", (.34, .030, .002), (.48, .050, .003), .0042, .9, .0, False); steel = L.plastic("chair steel 7", (.33, .34, .35), .4, .4, .4, .0002); L.Mat.baked = False; sw = {"seat cloth": cloth, "black": steel, "dark steel": steel}
    for e in (st.copy.ch, st.copy.base):
        for o in e.children:
            for sl in o.material_slots:
                if sl.material and sl.material.name in sw: m = sw[sl.material.name]; sl.link = "OBJECT"; sl.material = m
    L.tube("post 7", L.spline([(0, .10, .400), (0, .24, .405), (0, .290, .48), (0, .285, .62), (0, .275, .78)], 30), .024, kit.plain("post 7", (.36, .37, .38), .4), st.copy.ch, 14, (1, 0, 0))

def tape_(w, h):
    """the look of camera seven as a filter in front of our own lens: green, scan lines, grain, dark corners. When we have gone through the glass it fades away, and the picture is clean again as at second 0"""
    global tape
    m, n = kit.mat("tape"); mt = n.math; s = n("SeparateXYZ", Vector=n("Attribute", attribute_name="scr").outputs["Vector"]); u, v = s.outputs[0], s.outputs[1]; tm, am = n("Value").outputs[0], n("Value").outputs[0]; k = w / h
    scan = mt("ADD", .86, mt("MULTIPLY", mt("SINE", mt("MULTIPLY", v, 105. * TAU * min(1., 1.25 / k))), .14)); cell = n("CombineXYZ", X=mt("FLOOR", mt("MULTIPLY", u, 210. * min(1., k))), Y=mt("FLOOR", mt("MULTIPLY", v, 210. / max(1., k))), Z=mt("FLOOR", mt("MULTIPLY", tm, 25.))).outputs[0]; grain = mt("ADD", .80, mt("MULTIPLY", n("TexWhiteNoise", Vector=cell).outputs[0], .40))
    vig = n.ramp(mt("MULTIPLY", mt("ADD", mt("MULTIPLY", u, u), mt("MULTIPLY", v, v)), .5), ((.12, 1), (.45, .82), (.95, .35))); c = n.mix(1., (.60, 1., .74), mt("MULTIPLY", mt("MULTIPLY", scan, grain), vig), "MULTIPLY")
    t = n("BsdfTransparent", Color=n.mix(am, (1., 1., 1.), c)); n.link(t.outputs[0], n("OutputMaterial").inputs[0]); q = np.array([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], float)
    o = L.mesh("tape", q, np.array([[0, 1, 2, 3]]), m, cam, attrs=dict(scr=q)); o.visible_shadow = o.visible_diffuse = o.visible_glossy = o.visible_transmission = False; o.hide_render = True; tape = (o, tm.default_value if 0 else tm, am, k)

def sleeve_():
    """the sleeve that has just covered the glass, seen from the other side: it hangs in front of our own lens and leaves the picture in one move"""
    global sleeve
    wool = b.M.wool.copy(); wool.name = "sleeve wool"; p = next(x for x in wool.node_tree.nodes if x.type == "BSDF_PRINCIPLED"); wool.node_tree.links.new(p.inputs["Base Color"].links[0].from_socket, p.inputs["Emission Color"]); p.inputs["Emission Strength"].default_value = 1.1; wool.cycles.emission_sampling = "NONE"          # no lamp reaches the side that hangs in front of the lens
    n, m = 90, 120; th = np.arange(n) / n * TAU; y = np.linspace(-.9, .9, m); Y, A_ = np.meshgrid(y, th, indexing="ij"); r = .30 + .012 * np.sin(Y * 15 + 1.4 * np.sin(A_)) + .006 * np.sin(Y * 33 + 2 * np.cos(A_))
    o = L.mesh("sleeve wipe", np.stack([np.cos(A_) * r, Y, np.sin(A_) * r], -1), L.grid_faces(m, n), wool, cam, attrs=dict(uvk=np.stack([A_ * .075, Y * .25, 0 * Y], -1).reshape(-1, 3), patch=np.full(n * m, .1)))
    o.visible_shadow = o.visible_diffuse = o.visible_glossy = False; o.hide_render = True; sleeve = o
def sleeve_at(u):
    """u = 0..1 through the seconds between the wipe and the end, None = not there"""
    h = u is None or u > .5
    if sleeve.hide_render != h: sleeve.hide_render = h
    if not h: k = min(1., u / .5) ** 1.35; sleeve.location = (.02 - 1.05 * k, .10 * k, -.49); sleeve.rotation_euler = (0, 0, math.radians(-14 - 10 * k))

def tape_at(t, k):
    """k = 1 all of it, 0 none. Must be called after the camera"""
    o, tm, am, asp = tape; h = k <= .002
    if o.hide_render != h: o.hide_render = h
    if h: return
    d = .16; w = d * 18. / cam.data.lens * 1.02; o.location = (0, 0, -d); o.scale = (w * min(1., asp), w / max(1., asp), 1.); tm.default_value = t; am.default_value = k; cam.data.dof.aperture_fstop += 70. * k          # nearly a pinhole while the lines are there, or they would blur
def axes7(target):
    q = (Vector(target) - Vector(office.CAM7[0])).to_track_quat("-Z", "Y").to_matrix(); return Vector(q.col[0]), Vector(q.col[1]), -Vector(q.col[2])

def small_screens():
    """camera 1: a car goes past.  camera 3: the lift door closes.  camera 9: a moth at the lamp"""
    global lift, moth, car
    org = lambda k: ((k - 5) * 40., 90., 0.); R = L.empty("lift life", None, org(3)); m, n = kit.mat("lift cabin"); s = n("SeparateXYZ", Vector=n("TexCoord").outputs["Object"]); e = n("Emission", Color=n.mix(n.ramp(n.math("ADD", n.math("MULTIPLY", s.outputs[2], .45), .5), ((.0, .25), (.45, .5), (.95, 1.))), (.20, .16, .10), (1., .86, .62)), Strength=1.5); n.link(e.outputs[0], n("OutputMaterial").inputs[0]); m.cycles.emission_sampling = "NONE"
    cab = L.box("cabin", (1.14, .01, 2.07), m, R, (0, 4.098, 1.04), bev=0); L.box("cabin rail", (1.0, .012, .05), office.M("chrome"), R, (0, 4.09, .95), bev=.004); lift = [L.box("leaf", (1., .02, 2.08), office.M("chrome"), R, (0, 4.07, 1.04), bev=0) for _ in range(2)]; lift.append(office.light("AREA", "lift glow", R, (0, 4.0, 1.2), 60., (1., .84, .6), (0, 2., .2), (1., 1.8)))
    R = L.empty("moth", None, org(9)); wm = kit.plain("moth wing", (.75, .66, .5), .8, 0., .5); q = np.array([(0, .012, 0), (.055, .040, 0), (.062, .0, 0), (.040, -.034, 0), (0, -.016, 0)]); moth = [L.empty("moth body", R)]; L.lathe("body", L.soft([(0, -.03), (.007, -.015), (.008, .012), (0, .028)], .003), wm, moth[0], (0, 0, 0), (90, 0, 0), 10)
    for sx in (-1, 1): moth.append(L.mesh("wing", q * (sx, 1, 1), [(0, 1, 2, 3, 4)], wm, moth[0], False))
    R = L.empty("car lights", None, org(1)); gm = L.glow("head lamp", (1., .92, .75), 30.); car = [R, office.light("SPOT", "beam", R, (0, 0, .7), 3500., (1., .90, .70), (8, -.6, .1), (.12,), spot=60, blend=.7)]
    for y in (-.5, .5): L.lathe("lamp", [(.0, .0), (.13, .0), (.11, .05), (0, .07)][::-1], gm, R, (0, y, .7), (0, 90, 0), 20)
    [L.box("body", sz, office.M("carp"), R, p, bev=.12, seg=4) for sz, p in (((4., 1.7, .62), (-2.05, 0, .66)), ((2.1, 1.5, .55), (-2.3, 0, 1.18)))]

def steam_():
    """two soft veils over the coffee that always face the camera"""
    global steam
    m, n = kit.mat("steam"); mt = n.math; s = n("SeparateXYZ", Vector=n("Attribute", attribute_name="scr").outputs["Vector"]); u, v = s.outputs[0], s.outputs[1]; tm = n("Value"); al = n("Value")
    sway = mt("MULTIPLY", mt("SUBTRACT", n("TexNoise", Vector=n("CombineXYZ", X=mt("SUBTRACT", mt("MULTIPLY", v, 1.4), mt("MULTIPLY", tm.outputs[0], .55)), Y=1.7, Z=mt("MULTIPLY", tm.outputs[0], .12)).outputs[0], Scale=1.6, Detail=1.).outputs[0], .5), mt("MULTIPLY", v, 1.5)); uu = mt("ADD", u, sway)
    no = n("TexNoise", Vector=n("CombineXYZ", X=mt("MULTIPLY", uu, 1.5), Y=mt("SUBTRACT", mt("MULTIPLY", v, 1.5), mt("MULTIPLY", tm.outputs[0], .75)), Z=mt("MULTIPLY", tm.outputs[0], .2)).outputs[0], Scale=2.3, Detail=2., Distortion=.8).outputs[0]
    wd = mt("ADD", .20, mt("MULTIPLY", v, .32)); side = n.ramp(mt("DIVIDE", mt("ABSOLUTE", uu), wd), ((0., 1), (1., 0))); a = mt("MULTIPLY", mt("MULTIPLY", n.ramp(no, ((.36, 0), (.68, 1))), side), mt("MULTIPLY", n.ramp(v, ((0., 0), (.10, 1), (.35, .75), (1., 0))), al.outputs[0]), clamp=True)
    e = n("Emission", Color=(1., .84, .66, 1), Strength=.55); tp = n("BsdfTransparent"); mx = n("MixShader"); n.link(a, mx.inputs[0]); n.link(tp.outputs[0], mx.inputs[1]); n.link(e.outputs[0], mx.inputs[2]); n.link(mx.outputs[0], n("OutputMaterial").inputs[0]); m.cycles.emission_sampling = "NONE"
    g = 9; U, V = np.meshgrid(np.linspace(-1, 1, g), np.linspace(0, 1, g)); o = L.mesh("steam", np.stack([U * .06, 0 * U, V * .20], -1), L.grid_faces(g, g, False), m, attrs={"scr": np.stack([U, V, 0 * U], -1).reshape(-1, 3)}); o.visible_shadow = o.visible_diffuse = o.visible_glossy = False; steam = (o, tm.outputs[0], al.outputs[0])

def shine_():
    """what the wet eyes mirror in the close-ups: the nine real tubes come out as a hard noisy grid, this comes out as one soft window with the shelves just visible in it.
    The cornea works it out itself: the mirrored ray meets a wall in front of him (centre x, z and half size below). No random rays, so no noise, and each eye sees it from its own place"""
    global shine, tubes
    m = b.M.cornea; n = kit.N.__new__(kit.N); n.t = m.node_tree; mt = n.math; out_ = next(x for x in n.t.nodes if x.type == "OUTPUT_MATERIAL"); old = out_.inputs[0].links[0].from_socket
    g = n("NewGeometry"); ray = n("VectorMath", operation="REFLECT", i0=n("VectorMath", operation="SCALE", i0=g.outputs["Incoming"], Scale=-1.).outputs[0], i1=g.outputs["Normal"]).outputs[0]; r, p = n("SeparateXYZ", Vector=ray).outputs, n("SeparateXYZ", Vector=g.outputs["Position"]).outputs
    far_ = mt("DIVIDE", mt("SUBTRACT", 1.10, p[1]), mt("MAXIMUM", r[1], .02)); hit = lambda k, c, h: mt("DIVIDE", mt("SUBTRACT", mt("ADD", p[k], mt("MULTIPLY", r[k], far_)), c), h); u, v = hit(0, -.24, .42), hit(2, 1.62, .33); fz = n("Fresnel", IOR=1.62).outputs[0]; vals = [n("Value") for _ in range(3)]
    box = lambda x, c, w, e: n.ramp(mt("ADD", mt("DIVIDE", mt("SUBTRACT", mt("ABSOLUTE", mt("SUBTRACT", x, c)), w), 2 * e), .5), ((0., 1), (1., 0))); cols = mt("ADD", .72, mt("MULTIPLY", .28, mt("MAXIMUM", mt("MAXIMUM", box(u, -.66, .23, .16), box(u, 0., .23, .16)), box(u, .66, .23, .16)))); out = 0.
    for c, q in zip((.60, 0., -.60), vals): out = mt("ADD", out, mt("MULTIPLY", box(v, c, .27, .20), q.outputs[0]))
    e = n("Emission", Color=(.62, 1., .90, 1), Strength=mt("MULTIPLY", mt("MULTIPLY", mt("MULTIPLY", out, cols), fz), mt("MULTIPLY", box(u, 0., .86, .14), mt("ADD", .75, mt("MULTIPLY", v, .25))))); a = n("AddShader"); n.link(old, a.inputs[0]); n.link(e.outputs[0], a.inputs[1]); n.link(a.outputs[0], out_.inputs[0]); m.cycles.emission_sampling = "NONE"
    shine = [q.outputs[0] for q in vals]; tubes = [x for e_ in st.real.mons for x in e_.children if x.name.startswith("tube glass")]; assert len(tubes) == 9

def spark_():
    """three thin blue threads between the pins and the holes, and the light they throw on his fingers"""
    global spark
    m = L.glow("spark", (.50, .72, 1.), 38.); spark = [office.light("POINT", "spark light", None, (0, 0, 0), 1., (.6, .8, 1.), size=(.012,))]
    for i in range(3): o = L.mesh("thread", np.zeros((30 * 6, 3)), L.grid_faces(30, 6), m); o.visible_shadow = o.visible_diffuse = False; spark.append(o)

def strike(t):
    """two frames long: the threads jump over while the pins leave the holes, and look different on each frame"""
    x = (t - POP) / B - .05; hot = 0 <= x < .2; glow = 0 <= x < .6; y1 = PLUG[1] - .0085; y0 = min(y1 - .004, PLUG[1] - .0122 - .12 * st.real.plug + .0335)
    if hot:
        for i, o in enumerate(spark[1:]):
            r = np.random.RandomState(31 + 7 * i + 100 * int(x / .1)); s = (-1, 1, 1)[i] * .0143; u = np.linspace(0, 1, 30)[:, None]; env = np.sin(math.pi * u) ** .7; big = L.spline(r.normal(size=(6, 3)), 30) * (1., .25, 1.) * .0085; fine = r.normal(size=(30, 3)) * .0011
            P = np.array([PLUG[0] + s, y0, PLUG[2]]) * (1 - u) + np.array([PLUG[0] + (s if i < 2 else -s * .2), y1, PLUG[2]]) * u + (big + fine + np.array([0, 0, .010 * (i - .6)])) * env; L.setv(o, L.tube_co(P, (.0011, .0008, .0005)[i] * (.55 + .7 * r.rand(30)), 6))
    spark[0].location = (PLUG[0] + .01, (y0 + y1) / 2 - .012, PLUG[2] + .03); spark[0].data.energy = 1.5 * (1 - x / .6) ** 2 if glow else 0.
    for q, h in [(spark[0], not glow)] + [(q, not hot) for q in spark[1:]]:
        if q.hide_render != h: q.hide_render = h

def cctv_():
    """camera seven itself, for the wide shot only. It hangs from the ceiling and shows us its lens; the one in the corner films, this one acts"""
    global cctv
    M = office.M; cctv = L.empty("cctv film"); e = L.empty("cctv head", cctv); X = 1.15
    office.loft("body", [(.036, .031, .009, -.085), (.040, .035, .012, -.082), (.040, .035, .012, .085), (.034, .029, .012, .090)], M("case"), e); L.box("hood", (.094, .215, .004), M("case"), e, (0, -.020, .043), bev=.0015); L.box("front", (.070, .006, .060), M("black"), e, (0, -.086, 0), bev=.006)
    L.lathe("tube", L.soft([(.026, 0), (.026, .030), (.0285, .031), (.0285, .038), (.0235, .038), (.0215, .024), (0, .020)], .001), M("black"), e, (-.004, -.086, -.003), (90, 0, 0), 48); L.lathe("lens", [(.0225, .024), (.018, .0295), (.010, .0325), (0, .0335)], M("glassd"), e, (-.004, -.086, -.003), (90, 0, 0), 48); L.lathe("ring", L.soft([(.0292, .008), (.0300, .009), (.0300, .013), (.0292, .014)], .0004), M("chrome"), e, (-.004, -.086, -.003), (90, 0, 0), 48)
    L.lathe("led", [(.0052, 0), (.0046, .003), (0, .0046)], L.glow("cctv led", (1., .05, .02), 30.), e, (.027, -.089, .021), (90, 0, 0), 20); L.box("plate", (.0012, .060, .020), M("yellow"), e, (-.0405, .02, .004), bev=0); L.text("n", "CAM 7", .00155, M("ink"), e, (-.0414, .02, .004), (90, 0, -90))
    L.lathe("ball", [(.016 * math.sin(t), -.016 * math.cos(t)) for t in np.linspace(.01, 3.13, 16)], M("dark"), e, (0, .03, .058), n=24); L.tube("pole", [(0, .03, .058), (0, .03, .60)], .0095, M("dark"), cctv, 16); L.tube("wire", L.spline([(0, .090, -.005), (.004, .125, -.004), (.004, .115, .07), (0, .045, .12), (.002, .042, .30), (0, .042, .60)], 40), .0036, M("rubber"), cctv, 8)
    p, q = (np.array(x, float) for x in (TALL if tall else SHOTS)["corner"][0][:2]); a = Vector(q - p).to_track_quat("-Z", "Y").to_matrix(); R, U, F = np.array(a.col[0]), np.array(a.col[1]), -np.array(a.col[2]); r_, u_, f_ = CCTV_T if tall else CCTV; cctv.location = p + R * r_ + U * u_ + F * f_
    d = -R * .86 - F * .30; cctv.rotation_euler = (0, 0, math.atan2(d[0], -d[1])); e.rotation_euler = (math.radians(17), 0, 0); cctv.scale = (X,) * 3
MUG0 = (.255, .715, DESK + .001, 0, 0, 200)                             # first picture: the mug stands between him and us, in both rooms
MUG0_T = (.225, .835, DESK + .001, 0, 0, 200)
BACK_T = (-.285, .035, -56)                                            # upright there is no room at his back: there it shows between his shoulder and the monitor
BACK = (.17, -.17, -34)                                             # first picture: the chair stands a little aside, so its orange back shows behind his shoulder
CCTV, CCTV_T =(.345, .125, .66), (.115, .30, .72)

# ================================================================ the shots: every cut sits on a word
CUT = [("face", 0.), ("corner", on("which is")), ("wave", on("and Bob")), ("mug", on("He lifts", b=-.2)), ("proof", on("So he spins")), ("phone", on("Now Bob")), ("understand", on("Have you")),
       ("plug", on("He hasn't")), ("dark", on("He counts", b=-.4)), ("back", on("he plugs")), ("power", on("back in", f=.5)),("seven", on("Camera seven", 2)), ("empty", on("It's just")), ("glass", off("empty now", b=.3))]          # and after WIPE the first shot again, see at()
def shot_at(t):
    i = max(j for j, c in enumerate(CUT) if c[1] <= t + 1e-6); a = CUT[i][1]; z = CUT[i + 1][1] if i + 1 < len(CUT) else END; return CUT[i][0], a, z

# ================================================================ 4  what Bob does
WAVE, LIFT, SPIN, SPIN2, CALL, PULL, PLUGIN, WAVE2 = on("waves"), on("lifts"), on("spins"), on("spins", 1), on("calls"), on("pulls"), on("plugs"), on("waving")
POP = on("pulls", f=1.); CONTACT = on("plugs", f=1.); SEVEN = on("Camera seven", 2); STAND = off("great"); GONE = on("It's just"); PROOF = on("and on camera")
COUNT = [on("counts", f=.7) + (on("he plugs") - on("counts", f=.7)) * f for f in (0., .335, .67, .88)]          # one, two, three: three equal beats through the silence; and he swallows
STOPS = off("empty now", b=1.5)                                                                            # the office stood empty and still up to the last word. Now, close to the glass, his waving hand comes to rest
KNOCK = [off("empty now", b=3.3), off("empty now", b=4.35)]                                                # a beat;  knock, knock
DROP, SEES_IT = KNOCK[0] + .35 * B, KNOCK[1] + 1.35 * B                                                    # after the first knock the smile falls;  a beat after the second he looks past us at the empty chair, and we hold
SLEEVE = SEES_IT + 2. * B; PUSH = SLEEVE - .35 * B; WIPE = SLEEVE + 1.15 * B                               # he wipes the glass with his sleeve, we go into the screen, and the dark wool fills the lens. It leaves on the other side, and there is the first picture of the film
SWALLOW, OFFICIAL = on("Now", b=1.05), on("is a professional", f=.12)                                     # the shock is still there after the cut, then he swallows it;  he tugs his pullover straight and is a professional
SHOVE, STOP2 = on("on camera", f=.55), off("spins", 1, b=.35)                                             # one single turn. On "spins" both hands push him off and he glides round slowly;  when the desk edge is beside him his right hand gives it one real shove, and the big round comes, with the empty chair next to him
POW = on("back in", f=.5); HELLO = SEVEN + 1.6 * B; PAST = on("sitting", 1); LOOK7 = PAST - .5 * B       # his face in the light of the screens;  he looks first, then he greets himself;  here our camera has passed his shoulder and he is out of the picture;  and only now the man on the screen stops copying him and turns to us
_t = np.linspace(SPIN, STOP2, 800); _v = np.interp(_t, [SPIN + .15 * B, SPIN + 1.4 * B, SHOVE - .3 * B], [0., .22, .13]); _x = np.clip((_t - SHOVE + .3 * B) / (1.5 * B), 0, 1); _x = _x * _x * (3 - 2 * _x); _v = _v * (1 - _x) + _x * np.clip((STOP2 - _t) / (STOP2 - SHOVE - B), 0, 1) ** .5; _v = np.cumsum(_v); _v /= _v[-1]
def whirl(t): return float(np.interp(t, _t, _v))                                                             # how much of the round is done: a glide, a shove, then friction. Man, seat and backrest all hang on this one number

def chair(t):
    """(turn in degrees, x, y)"""
    a = tr(t, (0, 196), (on("which"), 196), (on("because"), 180), (on("Bob's"), 132), (off("Bob's office"), 128), (on("and Bob"), 128), (on("Bob is"), 166), (off("is sitting"), 170), (WAVE - .7 * B, 204), (WAVE, 201), (off("nothing"), 206), (on("on the screen"), 194), (off("anything"), 192),
        (on("So he"), 192), (SPIN, 192),          # as long as his hands are on the desk nothing turns
        (on("Now", b=-.02), 552), (on("Now"), 552), (on("Now", b=1.), 543), (on("is a professional"), 540), (on("so he calls"), 540), (CALL, 566), (off("helpline"), 546), (off("again"), 546)) if t < on("He hasn't") else tr(t, (on("He hasn't"), 206), (PULL - B, 213), (POP + .4 * B, 200), (on("He counts"), 184), (on("he plugs", b=-.05),184), (on("he plugs"), 212), (POW - .02 * B, 212), (POW, 168), (off("worked"), 160), (SEVEN - .02 * B, 160), (SEVEN, 206), (on("again", 1), 206), (PAST, 214))
    if SPIN <= t < on("Now", b=-.02): a = 192 + 360 * whirl(t)                # exactly one round, just once
    p = tr(t, (on("which", b=-.05), SEAT), (on("which"), (-.13, .27)), (on("and Bob", b=-.05), (-.13, .27)), (on("and Bob"), SEAT), (on("So he"), SEAT), (SPIN, SEAT), (SPIN + 1.8 * B, (0, .13)), (SHOVE, (0, .14)), (SHOVE + 1.3 * B, (0, .10)), (on("Now"), (0, .10)), (on("so he calls"), (-.05, .28)), (CALL, (-.12, .34)), (off("helpline"), (-.06, .30)), (on("He hasn't", b=-.01), (-.06, .30))) if t < on("He hasn't") else tr(t, (on("He hasn't"), (-.24, .17)), (on("He counts", b=-.5), (-.24, .17)), (on("He counts", b=-.4), (0., .28)), (on("he plugs", b=-.05),(0., .28)), (on("he plugs"), (-.24, .17)), (POW - .02 * B, (-.24, .17)), (POW, (-.06, .24)), (on("again", 1, f=.4), (-.06, .24)), (off("in his chair"), (-.22, -.12)))          # he rolls back a little while we pass, out of the way of the camera
    return a, p[0], p[1]

def mug_at(t):
    if t < LIFT - .2 * B or t > SPIN - B: return None
    q = tr(t, (LIFT - .2 * B, (MUG[0], MUG[1], MUG[2], 0, 0, 18)), (off("lifts"), (.27, .76, .90, 0, 0, -20)), (off("coffee"), (.10, .84, .955, 0, 0, -48)), (on("the screen"), (.07, .86, .950, 0, 0, -50)), (on("nobody"), (.07, .86, .945, 0, 0, -50)), (on("lifts", 1, .6), (.0, .90, .995, 0, 0, -56)), (on("anything", f=.4), (.02, .89, .985, 0, 0, -54)), (off("anything"), (.12, .82, .90, 0, 0, -34)),          # chest high and held out to the screen, like a toast
        (SPIN - B, (MUG[0], MUG[1], MUG[2], 0, 0, 18)))
    return q

def loc_(root, turn, pos, rt, pose):
    """a hand in Bob's own space -> the same hand in the world"""
    Rw = rot(0, 0, turn); R = Rw @ rot(*rt) @ rot(0, 0, 180); return dict(pos=np.array(root) + Rw @ np.array(pos, float), q=Matrix(R).to_quaternion(), pose=pose)
def wor_(h): return dict(pos=np.array(h["pos"], float), q=Euler([math.radians(a) for a in h["rot"]]).to_quaternion(), pose=h["pose"])
def blend(h0, h1, u, arc=0.):
    d = lambda p: {p: 1.} if isinstance(p, str) else p; a, c = d(h0["pose"]), d(h1["pose"]); tot0, tot1 = sum(a.values()), sum(c.values()); ps = {k: round(a.get(k, 0) / tot0 * (1 - u) + c.get(k, 0) / tot1 * u, 2) for k in {**a, **c}}; q1 = h1["q"].copy()
    if h0["q"].dot(q1) < 0: q1.negate()
    return dict(pos=h0["pos"] * (1 - u) + h1["pos"] * u + v3(0, 0, arc * 4 * u * (1 - u)), q=h0["q"].slerp(q1, u), pose={k: v for k, v in sorted(ps.items()) if v > 0})
def hand(t, keys):
    """keys (start, beats, target, arc): from `start` on the hand travels to the target; targets may move"""
    h = keys[0][2]()
    for s, n, f, *arc in keys[1:]:
        if n < .11: h = f() if t + 1e-6 >= s else h                              # across a cut
        elif t > s: h = blend(h, f(), sm((t - s) / (n * B)), arc[0] if arc else 0.)
    return dict(pos=tuple(h["pos"]), rot=tuple(math.degrees(a) for a in h["q"].to_euler()), pose=h["pose"], local=False)

SIDE = P7 * .52 + v3(.40, 1.36, 1.15) * .48                              # he looks at the screen, but we still see the green of his eyes
WATCH = v3(-.08, 1.25, 1.02)                                              # the same trick for the wave and the mug
FINGERS = v3(.17, .72, 1.17); TIPS = v3(.24, .67, 1.245)              # where his head turns while he counts;  the finger tips themselves, for the two pupils
NODS = lambda: [(COUNT[0] - .15 * B, FINGERS), (COUNT[0] + .95 * B, v3(-.05, 1.35, 1.20)), (COUNT[1] - .15 * B, FINGERS), (COUNT[1] + .95 * B, v3(-.05, 1.35, 1.20)), (COUNT[2] - .15 * B, FINGERS), (COUNT[2] + .95 * B, v3(-.05, 1.35, 1.17))]          # the head swings with every number, the eyes stay on the hand
PAPERS = (-.36, .72, DESK + .030, 0, 0, 40)              # the hand that counts;  where the receiver lies from the plug on
MINE = v3(1.25, .25, 1.02)                                                # over his shoulder: his own orange chair
EYES = lambda: [(0, SIDE), (on("seven", f=.05), MINE), (on("shows", f=.45), SIDE + (.10, 0, .04)), (on("empty", f=.3), SIDE), (on("strange"), v3(0, 1.25, 1.35)), (on("because"), v3(.9, -.4, 1.5)), (on("that's"), LENS7), (on("and Bob", b=-.6), v3(.6, 1.5, 1.1)), (on("Bob is", f=-.3), v3(.10, .90, .92)), (on("is sitting", f=.3), WATCH), (on("nothing", b=.1), P7), (on("nothing", f=.65), v3(.42, 1.0, 1.25)), (off("nothing", b=-.05), P7), (LIFT - .8 * B, v3(*MUG[:3]) + (-.05, 0, .10)), (off("coffee"), WATCH), (on("nobody"), v3(.08, .92, .98)), (off("nobody"), WATCH), (on("anything", f=.3), v3(.05, .94, 1.0)), (off("anything"), WATCH),
    (on("So he", b=-.9), WATCH), (on("So he"), v3(.05, .72, .80)), (SPIN + .4 * B, P7), (SWALLOW - .2 * B, v3(-.30, 1.35, 1.12)), (OFFICIAL, v3(-.42, 1.44, 1.10)), (on("professional", f=.35), P7), (on("professional", f=.85), v3(-.42, 1.44, 1.10)), (off("professional"), v3(-.60, .775, .84)), (off("helpline"), v3(.16, 1.3, 1.36)), (on("tried"), v3(.05, 1.35, 1.48)), (on("off and"), v3(-.12, 1.35, 1.20)), (on("on again", f=.1), v3(-.38, 1.15, 1.02)), (on("on again", f=.6), v3(-.62, .92, .82)),
    (on("He hasn't"), v3(*PAPERS[:3])), (on("hasn't", f=.5), PLUG), (POP + .5 * B, v3(-.4, 1.1, 1.1)), (on("He counts"), v3(.05, 1.2, 1.18)), (COUNT[0] - .45 * B, TIPS), (on("he plugs", b=-.4), PLUG), (POW - B, v3(.05, 1.3, 1.35)), (on("it worked"), v3(.30, 1.2, 1.62)), (on("worked", f=.25), v3(.62, 1.2, 1.58)), (off("worked", b=-.1), v3(.56, 1.2, 1.38)), (off("worked", b=1.1), v3(.50, 1.2, 1.18)), (SEVEN - .05 * B, P7)]
FACES = lambda: [(0, "stare"), (on("strange"), "uneasy"), (on("that's"), "told"), (on("Bob is"), "puzzled"), (WAVE - B, "friendly"), (off("nothing"), "let_down"), (LIFT - .5 * B, "anxious"), (off("nobody"), "alarmed"), (on("So he", b=-.5), "decide"), (SPIN - .5 * B, "push"), (SPIN + 1.4 * B, "held"), (SHOVE - .9 * B, "push"), (SHOVE + .5 * B, "alarmed"), (SPIN2 + .3 * B, "agape"), (on("Now", f=.25), "stunned"), (SWALLOW - .35 * B, "gulp"), (OFFICIAL - .2 * B, "stiff"), (CALL + .6 * B, "composed"), (off("helpline"), "listen"), (on("off and", f=.5), "dawning"),
    (on("He hasn't"), "hope"), (PULL - .8 * B, "tug"), (POP, "jolt"), (on("He counts"), "count"), (COUNT[2] - .2 * B, "count3"), (on("he plugs"), "tug"), (POW - B, "clench"), (on("worked", f=.1), "relief"), (SEVEN + B, "beam")]
BLINK = lambda: [off("office", b=.3), on("because", b=-.3), on("in it", b=-.1), off("nothing", b=.2), off("coffee", b=-.2), SHOVE - 1.3 * B, SWALLOW, off("helpline"), on("off and"), on("hasn't", f=.5), on("shows Bob", f=.9), off("chair", 2), off("great", b=-.4)]

def eye_target(t, keys):
    i, u = step_(t, keys, .28 * B); a = keys[max(0, i - 1)][1]; return a * (1 - u) + keys[i][1] * u
def head_target(t, keys):
    """the head follows the eyes, a little later and softer"""
    p = keys[0][1].copy()
    for s, q in keys[1:]:
        if t > s: u = sm((t - s - .22 * B) / (1.35 * B)); p = p * (1 - u) + q * u
    return p

def put_face(t, keys, dur=.8):
    base = dict(lid_up=1., lid_low=1., brow=0., brow_worry=0., brow_angry=0., mouth_open=0., smile=0., worry=0., pucker=0., mouth_x=0., pupil=1.); v = {**base, **FACE[keys[0][1]]}
    for s, name in keys[1:]:
        if t > s: u = sm((t - s) / (dur * B)); q = {**base, **FACE[name]}; v = {k: v[k] * (1 - u) + q[k] * u for k in v}
    return v
def set_face(v, t, squint=0.):
    c = b.c; bl = 0.
    for s, n in [(s, .55) for s in BLINK()] + [(on("Bob's", f=.1), 1.7)]:          # and one slow blink: "that is MY office"
        x = (t - s) / (n * B); bl = max(bl, sm(x / .35) * sm((1 - x) / .6) if 0 < x < 1 else 0.)
    for k, x in v.items():
        if k in ("lid_up", "lid_low", "brow"): x = x * (1 - bl) if k == "lid_up" else x - .12 * bl if k == "brow" else x; setattr(c, k + "_r", x); setattr(c, k + "_l", x)
        else: setattr(c, k, x)

def aim_head(p, k=.72, spin=0.):
    """turns the head towards a world point, on top of the back"""
    c = b.c; d = rot(0, 0, c.turn).T @ (np.array(p, float) - (np.array(c.root) + rot(0, 0, c.turn) @ v3(0, -.10, 1.24))); yaw = math.degrees(math.atan2(d[0], -d[1])); pit = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    if spin: yaw = yaw * (1 - spin) + spin * 60 * math.sin(math.radians(yaw)) / k         # while the chair goes round the head holds on to the screen as long as it can and never flips from one side to the other
    c.head_yaw = max(-62, min(62, yaw * k - c.twist * .85)); c.head_pitch = max(-30, min(34, pit * k)) + c.lean * .80

def bob_real(t):
    """Bob in the room, until he is gone"""
    c, o = b.c, st.real; turn, x, y = chair(t); c.turn, c.root = turn, (x, y, 0); o.chair, o.chair_pos = turn, (x, y); br = math.sin(t / B * .42 * TAU * .5)
    c.breathe = .55 * br; E = EYES(); o.mug = mug_at(t)
    c.lean = tr(t, (0, 25), (on("which", b=-.02), 27), (on("which"), 8), (on("Bob's"), 2), (on("and Bob"), 3), (on("is sitting"), 5), (WAVE - .8 * B, 9), (WAVE, 3), (off("nothing", b=-.5), 6), (off("nothing", b=.6), 12), (LIFT, 9), (off("coffee"), 6), (on("nobody"), 9), (on("anything"), 15), (on("So he"), 11), (SPIN + .1 * B, 11 if tall else 17), (SPIN + 1.3 * B, 1), (SHOVE - 1.2 * B, 7), (SHOVE, 9), (SHOVE + 1.1 * B, 0), (SPIN2, 5), (STOP2, 11), (STOP2 + B, 8), (on("Now"), 8), (SWALLOW, 5), (OFFICIAL, 7), (OFFICIAL + .8 * B, -8), (off("professional"), -7), (CALL - B, 4), (CALL + .2 * B, 19), (off("helpline"), 5), (on("off and"), 5), (off("again"), 8)) if t < on("He hasn't") else tr(t, (on("He hasn't"), 22), (PULL - B, 28), (PULL, 29), (POP + .5 * B, 14), (on("He counts", b=-.5), 14), (on("He counts", b=-.4), 7), (on("he plugs", b=-.05),9), (on("he plugs"), 26), (CONTACT, 30), (POW - .02 * B, 27), (POW, 17), (on("it worked"), 13), (on("worked", f=.6), 1), (SEVEN - .02 * B, 5), (SEVEN, 9), (on("again", 1), 7))
    c.side = tr(t, (0, 4), (on("because"), 0), (LIFT, 0), (on("So he"), 0), (SPIN, 0), (SPIN + 1.4 * B, 4), (SHOVE - .1 * B, -9), (SHOVE + 1.1 * B, 7), (SPIN2, 3), (STOP2 + .3 * B, -3), (on("Now", b=-.4), 0), (on("is a professional"), 0), (off("again"), 0)) if t < on("He hasn't") else tr(t, (on("He hasn't"), 8), (PULL, 11), (POP + .5 * B, 0), (on("he plugs", b=-.05),0), (on("he plugs"), 9), (POW - .02 * B, 9), (POW, 3), (on("worked", f=.6), -3), (SEVEN - .02 * B, 0), (SEVEN, 0))
    c.twist = tr(t, (on("because"), 0), (on("Bob's"), -24), (on("and Bob"), -24), (on("is sitting"), 0), (WAVE, 6), (off("nothing"), 0), (LIFT, 6), (off("anything"), 4), (on("So he"), 0), (SPIN, 0), (SPIN + B, -5), (SHOVE - .1 * B, -16), (SHOVE + 1.1 * B, 8), (STOP2, 8), (STOP2 + B, 0))
    c.head_roll = tr(t, (0, -3), (on("empty"), 3), (on("strange"), 6), (on("that's"), 0), (on("is sitting"), 0), (off("nothing"), 9), (LIFT, 0), (on("the screen"), -5), (on("nobody"), 5), (off("anything"), 0), (SPIN, 0), (SPIN + 1.5 * B, 4), (SHOVE, -3), (SPIN2, 0), (STOP2, 7), (STOP2 + B, 2), (on("Now"), 3), (OFFICIAL, 0), (off("helpline"), 5), (on("turning"), 8), (on("off and"), 0), (on("He counts"), -4), (on("he plugs", b=-.05),4), (off("back in"), 0), (off("worked"), -5))
    c.cap = tr(t, (SHOVE + .3 * B, (0, 0, 0, 0)), (STOP2, (3, 7, 11, .003)), (on("Now", b=-.05), (3, 7, 11, .003)), (on("Now"), (0, 0, 0, 0)))
    if t < on("which"): o.mug = MUG0_T if tall else MUG0; c.lean += 6; c.root = (x + .06, y - .04, 0) if tall else (x + .075, y + .06, 0); bk = BACK_T if tall else BACK; o.chair_pos = (x + bk[0], y + bk[1]); o.chair = turn + bk[2]       # the chair looks out behind his shoulder: the same orange as on the screen
    tuck = ramp(t, SPIN, SPIN + .8 * B) * (1 - ramp(t, STOP2 - 1.2 * B, STOP2)); kick = math.exp(-((t - SPIN) / (.5 * B)) ** 2)
    for s, n in ((-1, "foot_r"), (1, "foot_l")): setattr(c, n, (s * (.13 + .05 * kick), -.46 + .06 * tuck, .085 + .07 * tuck - c.root[2], -s * 8.))          # he kicks off the floor and lifts his feet while it turns
    ht = head_target(min(t, on("nothing")) if t < on("He lifts", b=-.2) else t, sorted([k for k in E if k[1] is not TIPS and not on("on again") <= k[0] <= off("again") and not (t + 1e-6 >= on("and Bob") and on("because") <= k[0] <= on("Bob's"))] + NODS(), key=lambda k: k[0]))          # on "on again" too the eyes slide down to the plug alone; and behind the cut to "and Bob" he has already turned back          # on "nothing" only his eyes move
    if POW <= t + 1e-6 < SEVEN: ht = ht * .25 + v3(.85, 1.00, 1.40) * .75       # half towards us: the joy has to be on his face, only his eyes run from screen to screen
    if t < on("which"): w_ = .3 + .42 * ramp(t, on("seven"), on("seven", b=1.)) * (1 - ramp(t, on("shows", f=.3), on("shows", f=.3, b=1.3))); ht = ht * w_ + v3(.40, 1.36, 1.25) * (1 - w_)         # half towards us, while the eyes go to the screen, to his own chair and back to the screen
    c.eye_max = (38., 28.) if t < on("and Bob") or t >= on("he plugs") else (24., 7.) if on("He hasn't") <= t < on("He counts", b=-.4) else (27., 18.)         # a big look turns the head, the eyes only do the rest: the iris is never cut off
    aim_head(ht, spin=ramp(t, SPIN, SPIN + 1.5 * B) if t < on("Now", b=-.02) else 0., k=tr(t, (0, .55), (on("which"), .6), (on("because"), .95), (on("Bob is"), .85), (on("the screen"), .7), (off("helpline"), .55), (off("again"), .5), (on("He hasn't"), .8)))
    c.head_push = tr(t, (0, .03), (on("office"), .045), (on("which"), .0), (off("nothing"), .03), (LIFT, 0), (on("anything"), .03), (SPIN, 0), (on("an empty chair"), .04), (SPIN2, 0), (on("off and"), 0), (off("again"), .03), (on("He hasn't"), 0))
    gulp = sum(math.exp(-((t - s) / (.38 * B)) ** 2) for s in (COUNT[3], SWALLOW)); c.head_pitch += 14 * ramp(t, OFFICIAL, OFFICIAL + .9 * B) * (1 - ramp(t, off("professional"), CALL)) * (t < on("He hasn't"))          # chin up
    bump = [math.exp(-((t - s - .25 * B) / (.22 * B)) ** 2) for s in (*COUNT[:3], on("tried", f=.3), on("turning", f=.6))]
    c.head_pitch -= 7 * gulp + 5.5 * max(bump); c.head_push -= .012 * gulp          # the same small nod for every number, and "yes, yes" on the phone
    c.look_at = tuple(eye_target(t, E)); set_face(put_face(t, FACES()), t)
    if POW <= t < SEVEN: c.lid_up_r += 1.15 * ramp(t, on("And it"), on("it worked", f=.1)) * (1 - ramp(t, on("worked", f=.1), on("worked", f=.8)))          # one eye dares to look first
    # ---- hands
    R, T = c.root, c.turn; lap = lambda s: loc_(R, T, (s * .155, -.30, .675), (12, 0, 8 * s), "rest"); seat = lambda s: loc_(R, T, (s * .275, -.06, .52), (50, s * -60, 0), {"grip": .5, "rest": .5})
    def desk(s):
        h = wor_(o.grip("desk_r" if s < 0 else "desk_l"))
        if s < 0: h["pos"] = h["pos"] + v3(-.070, -.058, .010)                     # beside the mug, not in it
        return h
    grab = lambda s: wor_(dict(pos=(-s * .235, .668, DESK + .027), rot=(3, 0, s * 9), pose={"flat": .75, "rest": .25}))          # both hands on the edge of the desk
    wv = lambda a, e=(-.29, -.15, .94), r_=.33: loc_(R, T, (e[0] - r_ * math.sin(math.radians(a)), e[1], e[2] + r_ * math.cos(math.radians(a))), (-84, -a, 0), "open")          # one hand beside his cap; it swings round the elbow e
    osc = (15 if tall else 21) + math.cos((min(t, on("nothing")) - on("nothing")) / B * TAU / 1.05) * (20 if tall else 27) * ramp(t, WAVE - .7 * B, WAVE - .1 * B)          # two big swings; on "nothing" the hand stops in the air at the end of one
    dent = .013 * ramp(t, on("Bob is", f=-.15), on("Bob is", f=.2)) * (1 - ramp(t, on("is sitting", f=.2), on("is sitting", f=.45))); c.poke = (.0, .875, dent)          # his finger in his own chest: "me?"
    tip = b.bend(np.array([bob.torso_pt(np.array([.0]), np.array([.875]))[0] + v3(0, -.060 + 3.6 * dent, 0)]))[0]; me_ = loc_(R, T, tip - .118 * v3(.53, .85, 0) + v3(0, -.014, -.004), (0, -75, 148), "point"); c.elbow_r = 0.
    gl = v3(.205, -.17, 0) * tall; d7 = P7 + gl - v3(.02, .70, 1.00); there = dict(pos=v3(.02, .70, 1.00), q=Matrix(rot(0, 0, math.degrees(math.atan2(d7[0], -d7[1]))) @ rot(4, -60, 0) @ rot(0, 0, 180)).to_quaternion(), pose="point")          # and then at the screen: "in THERE?"
    o.cord_out = 0.
    def held_at(ear):
        """the hand round the receiver: across it on the phone (0), slanting at the ear (1). The four fingers close round the front edge, the thumb comes from behind"""
        G = o._rc() @ Matrix.Translation((-.026 * ear, -.004, .0245)) @ Matrix.Rotation(math.radians(-38 * ear), 4, "Z"); return dict(pos=np.array(G.translation), q=G.to_quaternion(), pose="phone")
    if t < on("He hasn't"):
        o.plug, o.plug_at = 0., None                                         # whatever was rendered before: here the plug is in the socket
        c.elbow_r = tr(t, (LIFT, 0), (off("coffee"), 14), (off("anything"), 10), (SPIN, 0), (on("Now", b=.7), 0), (OFFICIAL, 16), (CALL, 0)); c.elbow_l = tr(t, (on("Now", b=.7), 0), (OFFICIAL, 16), (CALL, 0), (off("helpline"), 12)); c.elbow_r = max(c.elbow_r, (22 * ramp(t, on("and Bob", f=.15), on("Bob is", f=.1)) + 2 * ramp(t, WAVE - B, WAVE)) * (t < on("He lifts", b=-.2)))
        hem = lambda s, z: loc_(R, T, (s * .215, -.165, z), (62, s * -52, 0), {"grip": .75, "rest": .25})          # the hem of his pullover, left and right of his belly
        TUG0 = OFFICIAL - 1.15 * B
        shove = lambda: wor_(dict(pos=(.13, .672, DESK + .027), rot=(3, 0, 12), pose={"flat": .75, "rest": .25}))          # the desk edge is beside him now: his right hand finds it and shoves
        c.hand_r = hand(t, [(0, 0, lambda: lap(-1)), (on("which"), .05, lambda: desk(-1)), (on("because", b=-.4), 1.6, lambda: lap(-1), .05), (on("and Bob", f=.15), 1.15, lambda: me_, .04), (on("is sitting", f=.25), .85, lambda: there, .02), (on("in it", f=.75), 1.2, lambda: wv(osc), .02), (off("nothing"), 2.6, lambda: lap(-1)), (on("He lifts", b=-.2), .05, lambda: wor_(o.grip("mug"))), (on("So he", b=-1.), 1.2, lambda: grab(-1), .03), (SPIN + .45 * B, 1., lambda: seat(-1), .06), (SHOVE - 1.7 * B, 1.3, shove, .05), (SHOVE + .35 * B, .9, lambda: seat(-1), .03), (TUG0, .95, lambda: hem(-1, .755)), (OFFICIAL, .55, lambda: hem(-1, .665)), (off("professional", b=-.1), 1.3, lambda: desk(-1), .05)])
        turnover = ramp(t, CALL + .3 * B, off("helpline", b=-.7))                # on the phone the hand lies across; at the ear it holds from behind. office.grip knows only the two ends
        def phone(turnover=turnover):
            return held_at(turnover)
        c.hand_l = hand(t, [(0, 0, lambda: desk(1)), (on("because", b=-.4), 1.6, lambda: lap(1), .05), (on("He lifts", b=-.2), .05, lambda: desk(1)), (on("So he", b=-1.), 1.2, lambda: grab(1), .03), (SPIN + .45 * B, 1., lambda: seat(1), .06), (TUG0, .95, lambda: hem(1, .755)), (OFFICIAL, .55, lambda: hem(1, .665)), (CALL - 1.75 * B, 1.7, phone, .10)])
        o.receiver = None
        if t > CALL:
            u = tr(t, (CALL, 0), (CALL + .35 * B, .06), (off("helpline", b=-.4), 1.)); b.update(); e = o.at_ear(b, "l"); m0, m1 = o.rc0, o.mat_of(e); q0, q1 = m0.to_quaternion(), m1.to_quaternion(); q = q0.slerp(q1, sm(u)); p = m0.translation.lerp(m1.translation, u) + Vector((-.03, -.09, .02)) * 4 * u * (1 - u); o.receiver = (*p, *(math.degrees(a) for a in q.to_euler())); c.hand_l = {**hand(t, [(0, 0, phone)])}
    else:
        c.elbow_l = 0; c.elbow_r = tr(t, (on("He counts"), 0), (on("counts"), 8)); o.receiver = PAPERS; laid = on("hasn't", f=.5); u = ramp(t, on("He hasn't", b=-.9), laid)
        if t < laid:                                                             # first he puts the receiver down on the papers; then his hand is free for the plug
            b.update(); m0, m1 = o.mat_of(o.at_ear(b, "l")), o.mat_of(PAPERS); q = m0.to_quaternion().slerp(m1.to_quaternion(), sm(u * 1.15)); p = m0.translation.lerp(m1.translation, u) + Vector((-.05, .02, .05)) * 4 * u * (1 - u); o.receiver = (*p, *(math.degrees(a) for a in q.to_euler()))
        def held():
            return held_at(1 - sm(u * 1.15))
        # it resists and trembles, gives way with a jerk, and the pins (.30 long on this scale) are out of the holes at once
        o.plug = tr(t, (PULL - 1.2 * B, 0), (POP - .1 * B, .055), (POP, .07), (POP + .14 * B, .75), (POP + .35 * B, 1.12), (POP + .9 * B, .92)); o.plug += .010 * math.sin((t - PULL) / B * TAU * 3.2) * ramp(t, PULL - .8 * B, PULL) * (t < POP); o.plug_at = None
        if t + 1e-6 >= on("He counts", b=-.4): o.plug_at = (-.20, .56, .90, 40, 0, 20)
        if t + 1e-6 >= on("he plugs"): o.plug_at = None; o.plug = tr(t, (on("he plugs"), .80), (PLUGIN, .50), (on("plugs", f=.45), .36), (on("plugs", f=.62), .34), (CONTACT, 0.))
        plug = lambda: wor_(o.grip("plug")); up = lambda p, dz=0.: loc_(R, T, (-.27, -.36, 1.13 + dz), (-88, 6, -8), p)
        bump = sum(bump[:3])
        joy = ramp(t, on("worked"), on("worked", f=.7)); pray = lambda s: loc_(R, T, (s * (.17 + .13 * joy), -.33, .93 + .16 * joy), (-88, -6 * s, 8 * s), "fist")          # two fists at his chest, up they go
        w_ = 6 + 20 * math.sin((t - HELLO - B) / B * TAU / 1.45); ha = loc_(R, T, (.25 + .30 * math.sin(math.radians(w_)), -.33, .96 + .30 * math.cos(math.radians(w_))), (-84, w_, 0), "open")          # he waves with the hand that is far from us, on the other side of his head: it never crosses the screen
        c.hand_l = hand(t, [(0, 0, held), (laid + .12 * B, 1.6, plug, .03), (POW, .05, lambda: pray(1)), (SEVEN, .05, lambda: lap(1)), (HELLO, 1.1, lambda: ha)])          # and he goes on waving when our camera has left him behind
        c.hand_r = hand(t, [(0, 0, lambda: lap(-1)), (on("He counts", b=-.4), .05, lambda: up("fist")), (COUNT[0], .4, lambda: up("one", .03 * bump)), (COUNT[1], .4, lambda: up("two", .03 * bump)), (COUNT[2], .4, lambda: up("three", .03 * bump)), (on("he plugs"), .1, lambda: lap(-1)), (POW, .05, lambda: pray(-1)), (SEVEN, .05, lambda: lap(-1))])

def bob_seven(t):
    """Bob on the other side of the glass"""
    c, o = b.c, st.copy; D = COPY; L7 = LENS7 + D; go = STAND; HIS = on("his chair", 1); TUG = on("sitting", 1); copying = 1 - ramp(t, LOOK7, LOOK7 + 2.1 * B)
    wa = tr(t, (WAVE2 - .7 * B, 0), (WAVE2, 1), (STOPS - .9 * B, 1), (STOPS + .1 * B, 0)); ph_ = (t - WAVE2) / B * TAU / 1.45; osc = wa * math.sin(ph_); late = wa * math.sin(ph_ - .7)         # a big slow wave; the body answers a little later
    turn = tr(t, (SEVEN, 44), (on("Bob again"), 40),(off("again", 1), 46), (HIS, 20), (on("great"), 22), (go + .5 * B, 43), (END, 43)) + 5 * late; c.turn = turn; o.chair = turn - 9 * ramp(t, TUG - B, HIS) + (0 if t < go else          # he turns a little aside, so that we see the orange chair he sits in
 34 * (1 - math.exp(-(t - go) / (1.6 * B))))
    o.chair_pos = tr(t, (SEVEN, (0, .20)), (go, (0, .20)), (go + 2.2 * B, (.40, .20))); x, y = tr(t, (go, (0, .20)), (go + .8 * B, (.13, .05)), (NEAR, (1.00, -.78))); w = ramp(t, go, go + 1.1 * B); step = (t - go) / B * TAU / 1.5; c.root = (x + D[0], y + D[1], .27 * w + .018 * w * abs(math.sin(step)))
    c.breathe = .5 * math.sin(t / B * .42 * TAU * .5); c.lean = tr(t, (SEVEN, 5), (on("Bob again"), 2), (off("again", 1), -2), (TUG + .7 * B, 6), (HIS + .5 * B, -5), (off("in his chair"), -3), (WAVE2 - .7 * B, 4), (WAVE2, -3), (on("great"), -3), (go, 6), (go + .7 * B, 20), (go + 1.7 * B, 7)); c.side = 8 * late + 3 * math.sin(step) * w; c.twist = -7 * osc; c.head_push = 0.; c.cap = (0, 0, 0, 0)
    c.head_roll = tr(t, (on("Bob again"), 0), (off("again", 1), -6), (HIS, 5), (HIS + .6 * B, 0), (WAVE2, -4), (on("looks"), 5), (on("great"), 0)) - 7 * late
    aim_head(L7, .8); L_ = [(0, L7)]
    # ---- the last metre: his head slides along a line to its place at the glass and never leaves the picture
    q = Vector(np.array(office.CAM7[1]) - np.array(office.CAM7[0])).to_track_quat("-Z", "Y").to_matrix(); X, Y, F = np.array(q.col[0]), np.array(q.col[1]), -np.array(q.col[2]); g = ramp(t, go + 1.3 * B, NEAR)
    if g > 0:
        k = max(math.exp(-((t - s) / (.24 * B)) ** 4) for s in KNOCK); gl = ramp(t, SEES_IT + .15 * B, SEES_IT + 1.0 * B); e = ramp(t, SLEEVE - .1 * B, WIPE - .25 * B); fx, fy, fd = GLASS_T if tall else GLASS
        for n, v in (("turn", 41.), ("lean", 0.), ("side", 0.), ("twist", -14. * e), ("head_yaw", -13. * gl), ("head_pitch", 21. - 4 * gl), ("head_roll", tr(t, (NEAR, 4), (DROP, 3), (SEES_IT + B, -3)))): setattr(c, n, getattr(c, n) * (1 - g) + v * g)
        c.hand_r, c.hand_l = bob.Bob.REST["r"], bob.Bob.REST["l"]; b.update(); e2 = ramp(t, SLEEVE + .20 * B, WIPE); place = F * (fd - .020 * k - .20 * e) + X * (fx + .07 * e) + Y * (fy + .05 * e + .30 * e2); c.root = tuple(np.array(c.root) + (L7 + place - b.head_pos) * g); b.update()
        i, u = step_(t, [(0, 0), (SEES_IT, 1)], .3 * B); see = [L7, L7 - X * .62 - Y * .16 + F * .06]; L_ = [(0, see[max(0, i - 1)] * (1 - u) + see[i] * u)]; c.eye_max = (27., 20.)
    else: c.eye_max = (38., 28.); e = 0.
    fc = put_face(t, [(SEVEN, "happy7"), (on("Bob again"), "beam"), (on("great", f=.6), "happy7"), (STOPS + .5 * B, "waits7"), (DROP, "doubt"), (SEES_IT - .1 * B, "trapped")], .9); c.look_at = tuple(L_[0][1]); set_face(fc, t); R, T = c.root, c.turn
    c.elbow_r = 26 * wa * (1 - g) + 10 * g; c.elbow_l = 70 * e; lap = lambda s: loc_(R, T, (s * .155, -.30, .675), (12, 0, 8 * s), "rest"); down = lambda s: loc_(R, T, (s * .25, -.12 + .14 * s * math.sin(step), .52), (80, 0, 0), "rest")
    a_ = 30 + 27 * osc; wave = lambda: loc_(R, T, (-(.16 + .45 * math.sin(math.radians(a_))), -.17, .985 + .43 * math.cos(math.radians(a_))), (-84, -a_, 0), "open")
    def fist():
        """ready beside his chin, then flat against the glass in the middle of the picture, and when he understands it sinks away"""
        s_ = ramp(t, KNOCK[1] + .25 * B, KNOCK[1] + 1.7 * B); return dict(pos=L7 + (F * .285 + X * .075 - Y * .115) * (1 - k) + (F * .161 - X * .006 - Y * .044) * k - Y * .34 * s_ + F * .08 * s_, q=Matrix(rot(0, 0, 41.) @ rot(-62, 0, 0) @ rot(0, 0, 180)).to_quaternion(), pose="knock")
    def hello():
        """he has reached the glass and is still waving: the open hand beside his cheek, inside the picture"""
        a = -4 + 17 * osc; return dict(pos=L7 + F * .40 + X * (-.215 - .15 * math.sin(math.radians(a))) + Y * (-.165 + .15 * math.cos(math.radians(a))), q=Matrix(rot(0, 0, 41.) @ rot(-62, 0, 0) @ rot(0, -a, 0) @ rot(0, 0, 180)).to_quaternion(), pose="open")
    def wipe():
        """his left sleeve goes right across the lens"""
        return dict(pos=L7 + F * (.200 - .050 * e) + X * (.12 - .32 * e) + Y * (-.36 + .39 * e), q=Matrix(rot(0, 0, 41. + 90.) @ rot(-10, 0, 0) @ rot(0, 0, 180)).to_quaternion(), pose="fist")
    c.hand_r = hand(t, [(0, 0, lambda: lap(-1)), (WAVE2 - 1.1 * B, 1.1, wave, .03)] + ([(NEAR - 1.9 * B, 1.9, hello), (STOPS + .55 * B, .95, fist), (KNOCK[1] + 1.1 * B, 1.4, lambda: loc_(R, T, (-.30, -.10, .60), (80, 0, 0), "rest"))] if g > 0 else [])); c.hand_l = hand(t, [(0, 0, lambda: lap(1)), (go, 1., lambda: down(1))] + ([(SLEEVE - .55 * B, .75, wipe)] if g > 0 else [])); c.hand_l["ahead"] = e          # the elbow comes forward, right in front of the lens
    for s, n in ((-1, "foot_r"), (1, "foot_l")): ph = step + (0 if s < 0 else math.pi); setattr(c, n, (s * .13, -.46 * (1 - w) + w * (-.02 - .20 * math.sin(ph)), .085 - .27 * w + w * .07 * max(0, math.cos(ph)), -s * 8.))
    if copying > 0: copy_him(copying)
def copy_him(k):
    """k = 1: the man on the screen is exactly the man in the room, seen from the corner. As k goes to 0 he lets go of that and becomes himself"""
    a, z, r, o = bobs[0][0].c, b.c, st.real, st.copy; D = COPY; mix = lambda p, q: p * k + q * (1 - k); q_ = lambda h: Euler([math.radians(x) for x in h["rot"]]).to_quaternion()
    def own(c, h): M_ = rot(0, 0, c.turn); return M_.T @ (np.array(h["pos"], float) - np.array(c.root)), Matrix(M_.T).to_quaternion() @ q_(h)          # a hand in the space of its own body
    hands = {n: (own(a, getattr(a, n)), own(z, getattr(z, n)), getattr(a, n)["pose"], getattr(z, n)["pose"]) for n in ("hand_r", "hand_l")}
    for n, v in vars(a).items():
        w = getattr(z, n)
        if n in hands or n in ("root", "look", "look_at"): continue
        setattr(z, n, tuple(mix(x, y) for x, y in zip(v, w)) if isinstance(v, tuple) else mix(v, w))
    z.root = tuple(mix(np.array(a.root) + D, np.array(z.root))); z.look_at = tuple(mix(np.array(a.look_at) + D, np.array(z.look_at)))
    for n, ((p0, q0), (p1, q1), s0, s1) in hands.items():
        h = blend(dict(pos=p0, q=q0, pose=s0), dict(pos=p1, q=q1, pose=s1), 1 - k, .05); M_ = rot(0, 0, z.turn); setattr(z, n, dict(pos=tuple(np.array(z.root) + M_ @ h["pos"]), rot=tuple(math.degrees(x) for x in (Matrix(M_).to_quaternion() @ h["q"]).to_euler()), pose=h["pose"], local=False))
    o.chair = mix(r.chair, o.chair); o.chair_pos = tuple(mix(x, y) for x, y in zip(r.chair_pos, o.chair_pos))
def on_the_glass(t):
    """after the pose: what touches the glass is pressed flat and goes white"""
    global pressed
    if t >= NEAR - 1.6 * B: b.press("r", LENS7 + COPY, np.array(axes7(office.CAM7[1])[2]), GLASS_AT); pressed = True
    elif pressed: b.press("r", LENS7 + COPY, np.array(axes7(office.CAM7[1])[2]), -9.); pressed = False
pressed = False; GLASS_AT = .115                                        # the glass stands this far in front of the lens
NEAR = on("office", 2, f=.9)                                            # here he has reached the glass
GLASS = (-.02, .055, .50); GLASS_T = (-.01, .055, .52)

# ================================================================ 5  things and screens
CHAIR = (.28, .10)                                                 # where the empty chair stands at the end: alone on the floor, well away from the desk, and one edge still reaches into the close shot of camera seven
def aim_screens(t, name):
    """which monitors are on: all, none, then one after the other and camera seven last"""
    k9 = [1, 2, 3, 4, 5, 6, 8, 9]; a, z = on("And it", f=.2), off("worked", b=1.1); st.mon = [1.] * 9
    q_ = dict(face=.15, proof=.12).get(name, 1.); st.dust = [q_, 1., 1., q_, 1., 1.] + [dict(face=.08, wave=.2, mug=.2, proof=.08, seven=.03, empty=.12, glass=.04).get(name, 1.)] + [1.] * 2          # next to his face camera seven has to be easy to read
    if name == "dark": st.dust[3] = st.dust[6] = 2.2          # the lamp is mirrored in the dead glass
    st.lev = [1.] * 3 + [dict(face=.50, wave=.45, mug=.45, proof=.25).get(name, 1.)] + [1.] * 5; st.lev[6] = dict(face=1.35, proof=1.35).get(name, 1.)          # and its neighbour above keeps quiet
    if name == "face": st.lev[0] = .25          # upright, camera one is in the picture as well
    if name in ("empty", "glass"): st.lev = [.50] * 9; st.lev[6] = 1.5 if name == "empty" else 1.05          # nine screens glow, one of them calls
    CHAIRLIGHT.data.energy = dict(face=110., proof=90.).get(name, 42.)
    st.power = 0. if POP <= t + 1e-6 and t < CONTACT else 1.                  # the red light, the screens and the spark: all on the same picture
    if POP <= t + 1e-6: st.mon = [0.] * 9
    if t > CONTACT:
        for i, k in enumerate(k9): s = a + (z - a) * i / 7; st.mon[k - 1] = ramp(t, s, s + .45 * B)
        st.mon[6] = ramp(t, SEVEN - .1 * B, SEVEN + .9 * B)
    if name == "seven": st.lev = [x * .55 for x in st.lev]; st.lev[6] = 1.15
def rows(): return [sum(st.mon[i:j]) / (j - i) for i, j in ((0, 3), (3, 6), (7, 9))]          # how far each row of screens is on, from the top

def things(t, name):
    o, c = st.real, st.copy; c.mug = c.receiver = None; c.plug = 0; c.plug_at = None
    if name == "face": c.mug = o.mug
    if t < SEVEN: c.chair, c.chair_pos = o.chair, o.chair_pos
    elif t >= GONE: o.mug = None; o.receiver = (-.36, .72, DESK + .030, 0, 0, 40); o.plug = 0; o.plug_at = None; o.chair_pos = CHAIR; o.chair = 62 + 92 * max(0., 1 - (t - GONE) / (off("empty now") - GONE)) ** 2.3          # its last quarter turn, slower and slower, as if somebody had just got up. On the last word it stands still
    strike(t)
    for q, h in [(q, name != "corner") for q in cctv.children_recursive]:
        if q.hide_render != h: q.hide_render = h
    # the small screens
    op = tr(t, (on("strange"), 1.), (on("that's", f=.7), 0.), (on("He hasn't"), 0.), (PULL, 1.), (on("it worked"), 1.), (SEVEN, .0)); w = .575 * (1 - op) + .02          # it closes while we look at the whole wall
    for s, q in zip((-1, 1), lift): q.scale.x = w; q.location.x = s * (.58 - w / 2)
    lift[2].data.energy = 60 * op + 1e-3; lift[2].hide_render = op < .02
    x = t / B; m = moth[0]; r_ = .20 + .05 * math.sin(x * .9); m.location = (r_ * math.cos(x * 1.9), 4.9 + r_ * math.sin(x * 1.9), 2.24 + .10 * math.sin(x * 2.7)); m.scale = (1.7,) * 3; m.rotation_euler = (.3, .4 * math.sin(x), x * 1.9)
    for s, q in zip((1, -1), moth[1:]): q.rotation_euler.y = s * (.2 + .9 * math.sin(x * 9.))
    u = max([(t - s) / (6. * B) for s in (on("strange", b=-1.), on("around"), on("back in"), on("great")) if t >= s] or [9.], key=lambda x: -x); car[0].location = (-160. - 13 + 26 * min(u, 1.2), 90. + 4.4, 0); car[1].hide_render = u > 1.15
    # steam
    g = Vector(o.mug[:3]) if o.mug is not None else Vector(MUG[:3]); q, tm, al = steam; q.location = g + Vector((0, 0, .078)); d = cam.location - q.location; q.rotation_euler = (0, 0, math.atan2(d.x, -d.y)); tm.default_value = t / B * .33; al.default_value = .55
    o.lamp = .55 if name == "phone" else .22 if name == "understand" else 1. - .55 * sum(rows()) / 3 if name == "power" else 1.; st.update(t); fewer_lights(name); k = dict(phone=.12, understand=.10).get(name, 1.)
    if k < 1:                                                                # his face in close-up: the wall of screens does not flatten it from all sides, one side stays dark
        for l in o.mon_l: l.data.energy *= k
    # the wall of screens as his eyes see it: one soft curved shine, row by row
    bobs[0][0].M.damp.default_value = 0. if name == "dark" else 1.; bobs[0][0].M.ear.default_value = .1 if name == "seven" else 1.
    h = name not in ("phone", "understand", "power")
    for q in tubes:
        if q.visible_glossy != h: q.visible_glossy = q.visible_diffuse = h
    for q, r in zip(shine, rows()): q.default_value = 0. if h else 4.2 * r

def fewer_lights(name):
    """every light in the scene costs every pixel some noise. So the monitors of one column share one lamp (two in the real room),
    and when no screen is in the picture, the places behind the screens are switched off"""
    for o, rows in ((st.real, ((3, 0),)), (st.copy, ((3, 0), (3, 6)))):
        for col in range(3):
            for to, frm in rows:
                a, b_ = o.mon_l[to + col], o.mon_l[frm + col]; e = 0. if b_.hide_render else b_.data.energy
                if e > 0: a.data.energy = e + (0. if a.hide_render else a.data.energy); a.hide_render = False
                b_.hide_render = True
    blind = name in ("phone", "understand", "dark")
    for l in far:
        if blind: l.hide_render = True
        elif l not in (car[1], lift[2]) and l not in st.copy.mon_l: l.hide_render = False
    if st.copy.ll in far and not blind: st.copy.ll.hide_render = st.copy.lamp < .02

# ================================================================ 6  the camera
def lin(a, z, u): return tuple(p + (q - p) * u for p, q in zip(a, z))
#  name: ((camera, target, lens) at the start, the same at the end, focus, f-stop, hidden monitor columns, turn of the left column towards the lens)
SHOTS = dict(
    face=(((.60, 1.58, 1.16), (-.07, .84, 1.05), 26), ((.575, 1.555, 1.16), (-.075, .84, 1.055), 26.6), "head", 9., (1, 2), (42, .245, .03)),
    corner=(((1.72, -1.02, 2.14), (-.12, .58, 1.00), 25), ((1.44, -.30, 1.78), (-.27, .73, 1.07), 34), "head", 11., (), 0),
    wave=(((.68, 1.23, .95), (-.11, .67, 1.12), 18.5), ((.64, 1.19, .97), (-.11, .67, 1.12), 19), "head", 5.6, (1, 2), 24),
    mug=(((.54, 1.44, 1.20), (-.13, .82, 1.06), 24), ((.48, 1.36, 1.16), (-.17, .89, 1.04), 25), "mug", 5.6, (1, 2), 38),
    proof=(((.72, 1.44, 1.36), (-.015, .772, 1.155), 21), ((.66, 1.41, 1.33), (-.045, .765, 1.14), 21.4), "seven", 11., (1, 2), (42, .12, -.07)),
    phone=(((-.74, 1.44, 1.03), (-.11, .40, 1.06), 26), ((-.69, 1.38, 1.04), (-.12, .40, 1.075), 26.5), "head", 4., (0, 1), 0),
    understand=(((-.02, 1.34, 1.24), (-.05, .40, 1.24), 38), ((-.05, 1.14, 1.25), (-.06, .40, 1.25), 40), "head", 4., (1,), 0),
    plug=(((-1.48, -.02, .80), (-.46, .60, .90), 22), ((-1.40, .02, .78), (-.48, .60, .89), 23), "plug", 5.6, (), 0),
    dark=(((-.10, 1.40, 1.17), (-.10, .30, 1.13), 27.5), ((-.11, 1.34, 1.17), (-.07, .30, 1.14), 28), "head", 4., (1, 2), (79, -.05, -.36, -.12)),
    back=(((-1.27, .22, .73), (-.73, .60, .58), 37), ((-1.23, .25, .72), (-.74, .61, .575), 40), "plug", 5.6, (), 0),
    power=(((1.08, .56, 1.58), (-.18, .68, 1.355), 21.6), ((1.04, .57, 1.57), (-.18, .68, 1.355), 22), "head", 8., (2,), 0),
    seven=(((.02, .62, 1.10), (-.41, 1.13, .955), 36), ((-.05, .72, 1.05), (-.412, 1.13, .955), 38), "seven", 8., (), 0),
    empty=(((1.02, -1.50, 1.92), (.06, .55, .86), 21.5), ((1.00, -1.47, 1.91), (.05, .55, .86), 21.5), "seven", 8., (), 0),
    glass=(((.93, -.21, 1.00), (-.455, 1.095, .950), 100), ((-.206, .923, .954), (-.418, 1.135, .954), 50), "seven", 11., (), 0))
OVER, OVER_T = ((.62, .10, 1.30), (-.47, 1.09, .985), 48), ((.62, .10, 1.32), (-.47, 1.09, .95), 27)          # the shot "seven" begins here, behind the shoulder of the real Bob: he stands at the left edge, the screen is free in the middle and a third of the picture wide
EDGE, EDGE_T = ((.56, .20, 1.26), (-.46, 1.10, .975), 47), ((.56, .20, 1.28), (-.46, 1.10, .94), 27)              # a little closer
EAR, EAR_T = ((.30, .46, 1.17), (-.42, 1.13, .955), 41), ((.30, .46, 1.18), (-.42, 1.13, .92), 28)              # past his shoulder: he is out of the picture
#  the upright film: face above, screen below it, nothing that matters around 70 % of the height
TALL = dict(
    face=(((.58, 1.57, 1.21), (-.115, .84, 1.15), 26), ((.565, 1.555, 1.21), (-.12, .84, 1.15), 26.5), "head", 9., (1, 2), (46, .165, -.125, .02)),
    corner=(((1.72, -1.02, 2.14), (-.20, .60, 1.02), 24), ((1.44, -.30, 1.80), (-.29, .72, .98), 27), "head", 11., (), 0),
    wave=(((.60, 1.47, 1.12), (.00, .70, 1.12), 17.6), ((.57, 1.43, 1.12), (.00, .70, 1.12), 18), "head", 5.6, (1, 2), (26, .205, -.17)),
    mug=(((.48, 1.50, 1.24), (-.06, .72, .97), 21), ((.42, 1.42, 1.20), (-.08, .76, .96), 22), "mug", 5.6, (1, 2), (36, .225, -.17)),
    proof=(((.56, 1.54, 1.30), (-.015, .73, 1.13), 17.6), ((.54, 1.52, 1.29), (-.025, .72, 1.12), 18), "seven", 11., (1, 2), (70, .232, -.225)),
    phone=(((-.62, 1.46, 1.08), (-.12, .40, .98), 26), ((-.56, 1.38, 1.08), (-.12, .40, .99), 27), "head", 4., (0, 1), 0),
    understand=(((-.02, 1.38, 1.22), (-.08, .40, 1.14), 31), ((-.05, 1.18, 1.23), (-.09, .40, 1.15), 33), "head", 4., (1,), 0),
    plug=(((-1.48, -.02, .82), (-.52, .60, .80), 23), ((-1.42, .02, .80), (-.54, .60, .79), 24), "plug", 5.6, (), 0),
    dark=(((-.10, 1.44, 1.19), (.03, .30, 1.06), 26), ((-.12, 1.36, 1.19), (.03, .30, 1.07), 27), "head", 4., (1, 2), (79, .02, -.36, -.12)),
    back=(((-1.27, .22, .73), (-.74, .60, .54), 36), ((-1.23, .25, .72), (-.75, .61, .535), 38), "plug", 5.6, (), 0),
    power=(((1.52, .42, 1.80), (-.10, .75, 1.24), 21.4), ((1.48, .43, 1.78), (-.10, .75, 1.24), 21.8), "head", 8., (2,), 0),
    seven=(((.02, .62, 1.10), (-.41, 1.13, .90), 27), ((-.05, .72, 1.05), (-.412, 1.13, .91), 28), "seven", 8., (), 0),
    empty=(((1.12, -1.45, 1.80), (.04, .40, .84), 27), ((1.10, -1.42, 1.79), (.03, .40, .84), 27), "seven", 8., (), 0),
    glass=(((.93, -.21, 1.04), (-.445, 1.105, .905), 72), ((-.206, .923, .954), (-.418, 1.135, .954), 70), "seven", 11., (), 0))

def camera_(t, name, a, z):
    s = (TALL if tall and name in TALL else SHOTS)[name]; u = (t - a) / max(z - a, 1e-6); e = .35 * u + .65 * sm(u)
    if name == "glass": k = min(1., max(0., (t - PUSH) / (WIPE - PUSH))) ** 2; e = k + .035 * ramp(t, a, PUSH + B) * (1 - k)          # holds the empty chair and the knocking man in one picture; only when he turns away it follows him, faster and faster, through the glass
    p, q, f = (np.array(x) for x in (lin(s[0][0], s[1][0], e), lin(s[0][1], s[1][1], e), s[0][2] + (s[1][2] - s[0][2]) * e))
    if name == "seven":                                                     # over his shoulder, then one long push past his ear: he slides out at the left edge, waving, and we go on to the screen
        way = [np.array([*x[0], *x[1], x[2]], float) for x in ((OVER_T, EDGE_T, EAR_T) if tall else (OVER, EDGE, EAR))]; r = np.array(tr(t, (SEVEN + .8 * B, way[0]), (on("again", 1), way[1]), (PAST, way[2]), (off("in his chair", b=.3), np.array([*p, *q, f])))); p, q, f = r[:3], r[3:6], r[6]
    sc.cycles.adaptive_threshold = dict(seven=.46, dark=.24, wave=.21, power=.19, empty=.18, face=.30 if t < 0 else .19, mug=.21, proof=.21, glass=.26, phone=.18, understand=.20, plug=.19).get(name, .15) + (.15 * e ** 2 if name == "glass" else 0.)          # at the end the whole picture is a screen: every ray walks through two rooms
    kit.aim(cam, p, q); cam.data.lens = float(f); o = st.real; o.wild(*s[4])
    for x in (*o.cols[1].children_recursive, *o.cols[2].children_recursive):          # the two hidden columns leave no scraps of cable shadow on the desk
        if x.type == "MESH" and not x.name.startswith("tube glass") and x.visible_shadow == (name in ("face", "wave", "mug", "proof")): x.visible_shadow = not x.visible_shadow
    c = o.cols[0]; ang, dx, dy, dz = (*s[5], 0)[:4] if isinstance(s[5], tuple) else (s[5], 0, 0, 0); R = Matrix.Translation(Vector(P7) + Vector((dx, dy, dz))) @ Matrix.Rotation(math.radians(ang), 4, "Z") @ Matrix.Translation(-Vector(P7)); c.matrix_basis = R
    hd = Vector(b.head_pos) + (Vector(p) - Vector(b.head_pos)).normalized() * .13; foc = {"head": hd, "seven": Vector(P7), "plug": Vector(PLUG), "mug": hd}[s[2]]
    if name in ("spin", "proof"): foc = hd.lerp(Vector(P7), .45)
    if name == "seven": hd = Vector(bobs[0][0].head_pos); foc = hd.lerp(Vector(P7), .90)          # the screen is sharp, the back of his head is only a soft dark shape
    cam.data.dof.focus_distance = max(.08, (Matrix.LocRotScale(cam.location, cam.rotation_quaternion, None).inverted() @ foc).z * -1); cam.data.dof.aperture_fstop = 2.6 if name == "seven" else s[3]

def lights(t, name):
    """key: the light of the screens on his face.  rim: the street behind him.  All of it goes out with the plug"""
    H = Vector(b.head_pos); dark = 1 - st.mon[0]; on_ = {k: 0. for k in rig}; copy = t >= SEVEN
    pos = dict(key=Vector(P7) + Vector((.10, -.02, .22)), rim=Vector((-.75, -1.05, 2.05)), fill=Vector((.9, 1.0, 1.9)))
    head = H.copy()
    if not copy: on_["key"] = dict(face=1., plug=0.).get(name, 1.8) * (1 - dark); on_["rim"] = dict(back=1.5, power=2., corner=5.).get(name, 9.); on_["fill"] = 1.2 * (1 - dark)
    night = name == "dark"; st.real.window = .03 if night else 1.
    for k, v in (("street", .16), ("corr", .05)): next(n for n in office._m[k].node_tree.nodes if n.type == "EMISSION").inputs["Strength"].default_value = (1. if k == "street" else .22) * (v if night else 1.)          # the window: almost black, a few lights far away
    st.real.fill = 1. if copy else .07 if night else 1 - .55 * dark                        # in the dark the lamp works alone
    col = dict(key=(.58, .90, .86), rim=(.45, .62, 1.), fill=(.60, .78, 1.))
    if night: on_.update(key=7.2, rim=3., fill=1.3); pos["key"] = Vector((.76, .86, 1.36)); col["key"] = (1., .58, .26); pos["fill"] = Vector((-.42, 1.42, 1.62)); pos["rim"] = Vector((-.85, -.75, 1.75))          # only the lamp, from one side; a breath of blue keeps the edge of his cap and his other eye
    if name in ("plug", "back"):                                         # cold while the screens burn; after that only the lamp from the right and a trace of the window
        H = Vector((-.55, .5, .8)); pos["fill"] = Vector((-1.35, -.55, 1.35)); col["fill"] = (.50, .72, 1.); on_["fill"] = 15. * (1 - dark) + (2.2 if name == "plug" else 1.3) * dark
        if name == "plug": pos["key"] = Vector((.50, .05, 1.62)); on_["key"] = 3.5; col["key"] = (1., .58, .28)          # the desk lamp behind his ear: it glows through
        if dark: pos["key"] = Vector((-.42, -.42, 1.30)); on_["key"] = 7. * dark; col["key"] = (1., .58, .26); head = Vector((-.72, .55, .66)) if name == "back" else Vector((-.55, .5, .85)); on_["rim"] *= .5
    if name in ("phone", "understand", "power"):                         # cold screens from one side, the warm lamp behind the other cheek, a dark room
        r1, r2, r3 = rows(); cold = .25 * r1 + .35 * r2 + .40 * r3; st.real.fill = .09; z = 1.95 - .30 * r2 - .30 * r3
        pos["key"] = Vector((-1.05, .62, z)); on_["key"] = (17. if name == "power" else 12.) * cold; col["key"] = (.42, .95, .90); on_["fill"] = 0.; on_["rim"] = 4.; pos["rim"] = Vector((-.95, -.75, 1.95))
        pos["seat"] = Vector((.66, -.34, 1.42)); warm = 7.
    if name == "power":                                                      # we stand beside him. Every screen that comes back throws one more step of cold light on his cheek, and the lamp loses against them
        n_ = sum(st.mon) / 8; pos["key"] = Vector((.42, 1.12, 1.62)); on_["key"] = 19. * n_; col["key"] = (.56, .92, .95); pos["fill"] = Vector((1.15, -.35, 1.9)); on_["fill"] = 5. * n_; col["fill"] = (.55, .78, 1.); pos["rim"] = Vector((-.75, -.80, 2.05)); on_["rim"] = 5.; pos["seat"] = Vector((.72, .86, 1.24)); warm = 5. - 3.4 * n_; st.real.fill = .12 + .5 * n_
    if name == "phone":                                                      # the desk lamp is the key now, from the left and a little below his cap; the screens only fill the other side with cold light
        pos["key"] = Vector((.78, .92, 1.34)); on_["key"] = 19.; col["key"] = (1., .73, .48); pos["fill"] = Vector((-1.0, 1.15, 1.55)); on_["fill"] = 13.; col["fill"] = (.56, .76, 1.); on_["rim"] = 9.; warm = 0.; st.real.fill = .20
    if name == "corner": pos["rim"] =Vector((-.50, .92, 2.02)); on_["rim"] = 5.; pos["fill"] = Vector((1.75, -.35, 2.2)); on_["fill"] = 5.5; H = Vector((-.05, .35, 1.1))      # the monitors draw a cold line along his cap and shoulder
    if copy: e_ = ramp(t, SLEEVE - .4 * B, SLEEVE + .3 * B); pos["key"] = Vector(LENS7 + COPY) + Vector((-.25, .10, .05)).lerp(Vector((.10, -.22, .06)), e_); on_["key"] = (2.4 + .3 * e_) * ramp(t, STAND + 1.3 * B, NEAR);          # when the sleeve comes the light steps back, or the wool would go black on_["rim"] = .8 if t < GONE else 0.; col["key"] = (.75, .9, 1.); head = Vector(bobs[1][0].head_pos)
    if name in ("empty", "glass"): e_ = Vector((*CHAIR, .75)); pos["fill"] = Vector((.25, -.95, 1.9)); on_["fill"] = 6.; H = e_; col["fill"] = (.58, .72, 1.); pos["rim"] = Vector((-1.35, .75, 1.75)); on_["rim"] = 4.      # the street falls on the empty chair
    want = NOKEY if name in ("face", "wave", "mug", "proof") else ONLYBOB if night else BOBTEL if name == "phone" else None; rig["key"].data.size, rig["key"].data.size_y = (.16, .16) if night else (.45, .35)
    for k, w_ in (("key", want), ("fill", NOKEY if name == "face" else BOBTEL if name == "phone" else None), ("seat", (ONLYCHAIR if tall else NOKEY) if name == "face" else None)):          # in the first picture the cases stay dark too: only camera seven is bright
        if rig[k].light_linking.receiver_collection != w_: rig[k].light_linking.receiver_collection = w_
    lamp_edge = name in ("phone", "understand", "power")
    if lamp_edge: col["seat"] = (1., .52, .22); on_["seat"] = warm
    else: pos["seat"] = Vector((.52, 1.47, 1.17)) if tall else Vector((-.05, .95, 1.75)); col["seat"] = (1., .80, .62); on_["seat"] = (40. if tall else 6.) if name == "face" else 0.         # the empty backrest behind his shoulder
    aim_ = dict(seat=head if lamp_edge else Vector((*st.real.chair_pos, .80)), fill=H, key=head, rim=Vector((*CHAIR, .8)) if name in ("empty", "glass") else Vector(bobs[0][0].head_pos))
    for k, l in rig.items(): l.location = pos[k]; l.rotation_euler = (aim_[k] - pos[k]).to_track_quat("-Z", "Y").to_euler(); l.data.energy = on_[k]; l.data.color = col[k]; l.hide_render = on_[k] <= 0

#  what camera seven sees: half field of view, target. One view for the whole film, it is a fixed camera. Only when Bob walks up to its glass does it open
VIEW = (.37, (-.08, .34, .74))
ax7 = np.array(axes7(office.CAM7[1])[0]) * .5 + np.array(axes7(office.CAM7[1])[1])
def zoom(name, t):
    f, q = VIEW
    if t >= SEVEN: k = ramp(t, STAND, NEAR - .4 * B); f = f + (.80 - f) * k; q = lin(q, office.CAM7[1], k)         # it opens up while he comes closer, so he stays in the picture
    for i, r in zoom7["f"]: i.default_value = f * r
    for s in KNOCK if t > KNOCK[0] else (): x = (t - s) / (.30 * B); q = tuple(np.array(q) + ax7 * (.34 * math.exp(-x) * math.sin(x * 5.)) if x > 0 else q)          # every knock shakes the camera, so the picture jumps
    for k, v in enumerate(axes7(q)):
        for i in zoom7[k]: i.default_value = v
    e = bpy.data.objects["lens 7"]; e.scale = (f / .8, f / .8, 1); e.rotation_euler = (Vector(q) - Vector(office.CAM7[0])).to_track_quat("-Z", "Y").to_euler()

def at(t):
    name, a, z = shot_at(min(t, END)); global b; green = 0.; t0 = t; gone = None
    if t >= WIPE:                                                           # the loop: from here on this IS the first shot, in the seconds before 0. At END it is second 0, by construction and not by matching
        name, a, z = shot_at(0.); t = min(t, END) - END; gone = u = 1 + t / (END - WIPE); green = 1 - ramp(u, .30, .95)
    for (q, parts), here, pose in zip(bobs, (t < GONE, t >= SEVEN), (bob_real, bob_seven)):
        for o in parts:
            if o.hide_render == here: o.hide_render = not here          # touch only what changes: every touched object is sent to the GPU again
        if here: b = q; pose(t); b.update(); on_the_glass(t) if pose is bob_seven else None          # the real Bob stays until the cut to the empty office: that cut is the first proof that he is gone
    camera_(t, name, a, z); sleeve_at(gone); tape_at(t, green); zoom(name, t); aim_screens(t, name); lights(t, name); things(t, name)
    print(f"film {t0:.2f} shot {name}")
