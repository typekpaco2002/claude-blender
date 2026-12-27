"""Bob, the night guard. Everything is computed, nothing is keyframed: set the controls in b.c, call b.update().
  b = bob.build()                      b.c.lean = 10; b.c.smile = 1; b.update()
Bob's own space: he faces -y, +x is HIS LEFT, z up, metres; the root sits on the floor under the middle of his pelvis. turn = degrees around z (180 = he faces +y).

controls (b.c.*)                       default
  root (x,y,z), turn                   (0,0,0), 0
  lean, side, twist                    0        degrees: forward, to his left, turn of the chest
  breathe                              0        -1..1
  head_yaw, head_pitch, head_roll      0        degrees: + looks to his left, + looks up, + tilts to his left
  head_push                            0        metres, the neck stretches forward
  hand_r, hand_l                       dicts:   pos (palm), rot (degrees), pose, local (True: pos/rot in Bob's own space, False: world)
       rot (0,0,0): palm down, fingers point away from his body (local) or to world +y (not local: the monitors); rx > 0 fingers down (local).
       ahead 0..1 (optional): the elbow comes round to the front of the body
       poses: rest open flat mug grip phone pinch point fist, or a blend {"grip":.4,"open":.6}.  office.grip("mug") returns a ready dict
  elbow_r, elbow_l                     0        degrees, lifts the elbow outwards
  foot_r, foot_l                       (x,y,z,yaw) of the ankle in Bob's own space
  brow_r, brow_l                       0        -1 low .. 1 high;  brow_worry 0..1 inner ends up;  brow_angry 0..1
  lid_up_r, lid_up_l                   1        0 closed, 1 tired and open, 2 huge
  lid_low_r, lid_low_l                 1        0 pushed up (smiling eyes), 1 normal, 2 pulled down
  eye_max (yaw, pitch)                 (38,28)  degrees, how far the eyes may turn in the head
  look (yaw, pitch)                    (0,0)    degrees, relative to the head;   look_at (x,y,z) world point or None (wins)
  pupil                                1        size
  mouth_open 0..1, smile 0..1, worry 0..1, pucker 0..1, mouth_x -1..1
  cap (tilt fwd, tilt side, turn, lift) (0,0,0,0)  degrees and metres
  poke (x, z, depth)                   (0,.9,0) a finger presses this dent into the front of his jumper
  EXPR holds ready-made faces: b.face("happy") or b.face("scared", .5)"""
import bpy, math, copy, numpy as np
from types import SimpleNamespace as NS
from mathutils import Vector, Matrix, Euler
import kit, look as L
from look import ss, wob, rot, TAU

A, B, C = .166, .160, .190                    # half sizes of the head
EYE = np.array([.0690, -.0985, .006]); RE = .0580; RL = .0622; SPLAY = 8
MZ = -.098                                     # height of the mouth
PIV = np.array([0, .012, 1.075]); HEAD0 = np.array([0, -.035, .190])   # neck pivot in the chest, head centre above it
HIP = .60

EXPR = {
 "neutral": dict(),
 "tired": dict(lid_up=.72, lid_low=.9, brow=-.1, brow_worry=.35, worry=.15),
 "scared": dict(lid_up=2., lid_low=1.7, brow=.9, brow_worry=.8, mouth_open=.30, worry=.35, pupil=.72),
 "shout": dict(lid_up=1.9, lid_low=1.3, brow=1., brow_worry=.4, mouth_open=1., pupil=.8),
 "worried": dict(lid_up=1.35, lid_low=1.15, brow=.25, brow_worry=1., worry=1., pupil=1.),
 "happy": dict(lid_up=1.15, lid_low=.25, brow=.5, brow_worry=.15, smile=1., mouth_open=.22, pupil=1.15),
 "suspicious": dict(lid_up=.75, lid_low=.35, brow=-.6, brow_worry=0., brow_angry=.5, worry=.3, mouth_x=.5),
}

# ---------------------------------------------------------------- the head as a function
def D(X, Z):
    return np.array([X, -math.sqrt(max(0, 1 - X * X - Z * Z)), Z])
def G(d, X, Z, s, c=None):
    c = D(X, Z) if c is None else c; return np.exp(-((d - c) ** 2).sum(1) / (s * s))
def G2(d, X, Z, s): return G(d, X, Z, s) + G(d, -X, Z, s)

def skull(d, e):
    """unit directions (n,3) -> points on the skin, for expression e"""
    x, y, z = d.T; p = d * (A, B, C); up = np.clip(z, 0, 1); dn = np.clip(-z, 0, 1); front = ss(.15, -.35, y)
    p[:, 0] *= 1 + .085 * ss(.1, .75, dn) - .07 * up ** 2; p[:, 1] *= 1 + .04 * dn; p[:, 1] += -.012 * dn * front
    p[:, 2] = np.where(z < 0, -C * (1 - (1 - dn) ** 1.06) * .985, p[:, 2])                                            # a broad, soft jaw
    sm, op, wo, pk = e["smile"], e["mouth_open"], e["worry"], e["pucker"]
    ck = G2(d, .56, -.34 + .07 * sm, .34); p += ck[:, None] * d * (.017 + .012 * sm - .006 * op); p[:, 2] += ck * .010 * sm
    p += (G2(d, .74, -.60, .30) * (.014 + .004 * wo))[:, None] * d                                                       # jowls
    p += (G(d, 0, -.40, .30) * (.010 + .006 * pk - .003 * sm))[:, None] * d; p += (G(d, 0, -.83, .20) * (.016 + .003 * wo))[:, None] * d; p -= (G(d, 0, -.68, .13) * (.005 + .004 * wo))[:, None] * d   # muzzle, chin, dent
    p[:, 1] += G2(d, .37, .03, .24) * .005                                                                            # sockets
    br = G2(d, .33, .47, .20); p[:, 1] -= br * (.008 + .003 * e["brow"]); p[:, 2] += br * .008 * e["brow"]
    fr = G(d, 0, .43, .13) * (e["brow_worry"] * .5 + e["brow_angry"]); p[:, 1] -= fr * .004; w = ss(.30, .42, z) * ss(.62, .5, z) * front                                                      # frown, forehead lines
    p += (w * np.exp(-(x / .5) ** 2) * .0022 * max(0, e["brow"] + .8 * e["brow_worry"]) * np.sin(z * 62 + 1.5 * np.cos(x * 5)))[:, None] * d
    # nose: a big soft ball, a low bridge, two wings, nostrils
    p[:, 1] -= .009 * np.exp(-(x / .11) ** 2 - ((z - .06) / .22) ** 2) * front
    rn = np.sqrt(((d - D(0, -.165)) ** 2 * (1, 1, .80)).sum(1)); n1 = np.exp(-(rn / .172) ** 2.9); p += n1[:, None] * (0, -.047, -.004); ro = np.maximum(np.hypot(x, z + .165), 1e-6); ml = 4 * n1 * (1 - n1) * front; p[:, 0] += ml * x / ro * .0150; p[:, 2] += ml * (z + .165) / ro * np.where(z < -.165, .0125, .0070)
    n2 = G2(d, .205, -.215, .070); p += n2[:, None] * (0, -.0060, 0) + (n2 * np.sign(x) * .002)[:, None] * (1, 0, 0); ns = G2(d, .070, -.335, .040); p[:, 2] += ns * .010; p[:, 1] += ns * .006; p[:, 0] += .006 * G(d, 0, -.185, .16) * x * 6
    # folds from the nose to the mouth
    ax = np.abs(x); t = np.clip((-.20 - z) / .34, 0, 1); fx = .235 + .13 * t + .05 * t * t + .035 * sm * t; g = np.exp(-((ax - fx) / .034) ** 2) * ss(0, .12, -.20 - z) * ss(.50, .36, -z) * front; g2 = np.exp(-((ax - fx - .05) / .05) ** 2) * ss(0, .15, -.20 - z) * ss(.64, .45, -z) * front
    p += (-(.0016 + .0050 * sm + .001 * wo) * g + (.0020 + .0045 * sm) * g2)[:, None] * d
    # bags under the eyes, crow's feet
    qx, qz = ax * A - EYE[0], z * C - EYE[2]; r = np.hypot(qx, qz); az = np.arctan2(qz, qx); low = ss(-.1, -.75, np.sin(az)) * front; bag = np.exp(-((r - .0690) / .0060) ** 2) * low; cr = np.exp(-((r - .0790) / .0060) ** 2) * low
    p += (bag * (.0022 + .002 * sm) - cr * .0004)[:, None] * d
    cf = ss(.060, .070, r) * ss(.098, .078, r) * ss(.62, .30, np.abs(az)) * front; p += (cf * np.sin(az * 17) * (.0004 + .0012 * sm + .0006 * (1 - min(1, e["lid"]))))[:, None] * d
    p += (np.exp(-((z + .93) / .05) ** 2) * .004 * front)[:, None] * d
    nk = ss(.15, .55, y); zb = z + .035 * (x / .6) ** 2; p += ((.0050 * np.exp(-((zb + .735) / .050) ** 2) + .0040 * np.exp(-((zb + .56) / .06) ** 2) - .0052 * np.exp(-((zb + .655) / .030) ** 2) - .0050 * np.exp(-((zb + .820) / .032) ** 2)) * nk)[:, None] * d          # two folds in the neck
    return p * 1 + (wob(d, 2.2, 4, 2) * .0013)[:, None] * d

def paint(d):
    """masks for the skin shader, from the resting face"""
    x, y, z = d.T; front = ss(.3, -.2, y); ax = np.abs(x); qx, qz = ax * A - EYE[0], z * C - EYE[2]; r = np.hypot(qx, qz); az = np.arctan2(qz, qx); low = ss(.25, -.6, np.sin(az))
    red = .72 * G(d, 0, -.2, .17) + .62 * G2(d, .56, -.27, .27) + .25 * G(d, 0, -.8, .2) + .5 * G2(d, .165, -.235, .09)
    dark = np.exp(-((r - .068) / .012) ** 2) * (.10 + .62 * low) * front + .25 * np.exp(-((r - .060) / .010) ** 2) * front
    beard = front * ss(-.28, -.42, z) * ss(1.08, .85, ax / .75) * (1 - .8 * G(d, 0, -.2, .2)); beard = np.maximum(beard, .8 * ss(.35, .0, y) * ss(-.30, -.5, z) * ss(-.98, -.8, z))
    return red, dark, np.clip(beard, 0, 1)
def scalp(d):
    """how thick the hair stands, 0..1. It has no edge: at the temple and in the neck it thins out over three centimetres"""
    x, y, z = d.T; return ss(-.03, .19, z - np.interp(y, [-.30, -.12, .1, .3, 1], [.10, -.22, -.12, -.40, -.62])) * ss(-.36, -.08, y)
def under_cap(p):
    """how far a point of the head lies below the edge of the cap, in metres"""
    return -.0045 - ((p - np.array([0, .009, .1235])) @ rot(-10))[:, 2]
def shade(p):
    """the soft dark line where the cap sits on the head: black at the band, gone after a good centimetre"""
    u = under_cap(p); return np.clip(.78 * (1 - ss(-.001, .013, u)) + .22 * (1 - ss(0, .040, u)), 0, 1)

_M = D(0, MZ / C); _EX = np.array([1., 0, 0]); _EZ = np.cross(_M, _EX) * -1; _EZ = _EZ if _EZ[2] > 0 else -_EZ
def around_mouth(uv):
    th = np.linalg.norm(uv, axis=1); s = np.where(th > 1e-6, np.sin(th) / np.maximum(th, 1e-6), 1); return np.cos(th)[:, None] * _M + (uv[:, 0] * s)[:, None] * _EX + (uv[:, 1] * s)[:, None] * _EZ

def slit(ph, e):
    """the line between the lips, in radians around the mouth centre"""
    sm, op, wo, pk = e["smile"], e["mouth_open"], e["worry"], e["pucker"]; W = .215 + .085 * sm - .035 * wo - .10 * pk - .045 * op * (1 - sm); c = np.cos(ph); s = np.sin(ph); u = W * c
    v = (.105 * sm - .060 * wo - .034 * (1 - min(1, max(0, sm)))) * np.abs(c) ** 1.8 - .035 * sm          # without a smile the line is really flat (on the round muzzle a straight line would curl up);  smile < 0 pulls the corners down
    v = v + .030 * wo + .010 * wo * np.sin(c * 7.5) + .006 * np.cos(2.0 * c * np.pi) * (1 - op) - .004
    arch = np.sqrt(np.clip(1 - c * c, 0, 1)); v = v + np.where(s > 0, (.040 * op + .03 * op * sm) * arch, -(.10 + .10 * sm) * op * arch); return np.stack([u + .05 * e["mouth_x"], v + .02 * e["mouth_x"] * c], 1)

NP, NIN = 300, 14
TV, NT = .097, 6400                            # moustache: height above the mouth (radians), number of hairs
_ph = np.arange(NP) / NP * TAU; _s1 = np.linspace(0, 1, 118) ** 1.25; _s2 = np.linspace(0, 1, 60)[1:]
_circ = np.stack([np.cos(_ph), np.sin(_ph)], 1)
_E0 = dict(smile=0, mouth_open=0, worry=0, pucker=0, mouth_x=0, brow=0, brow_worry=0, brow_angry=0, lid=1)
_M0 = slit(_ph, _E0)
def _uv(e): M = slit(_ph, e); f = _s1[:, None, None]; a = _M0[None] * (1 - f) + _circ[None] * f + (M - _M0)[None] * (1 - f) ** 5; b = _circ[None] * (1 + _s2[:, None, None] * (math.pi - 1 - 1e-3)); return np.concatenate([a, b]).reshape(-1, 2), M
def jaw_move(p, w, op, k=1.0):
    a = math.radians(15.5 * op * k); c = np.array([0, .03, -.03]); q = p - c; Y = q[:, 1] * math.cos(a) - q[:, 2] * -math.sin(a) * -1; r = np.stack([q[:, 0], q[:, 1] * math.cos(a) - q[:, 2] * math.sin(a), q[:, 1] * math.sin(a) + q[:, 2] * math.cos(a)], 1) + c
    return p + (r - p) * np.asarray(w)[:, None]

def head_points(e):
    uv, M = _uv(e); d = around_mouth(uv); p = skull(d, e); op = e["mouth_open"]; nr = len(_s1) + len(_s2)
    ph = np.tile(_ph, nr); M_ = np.tile(M, (nr, 1)); dist = np.linalg.norm(uv - M_, axis=1) * .172; tap = np.sqrt(np.clip(1 - np.abs(np.cos(ph)) ** 5, 0, 1)); lo = np.sin(ph) < 0
    th = (.0085 + .003 * e["pucker"] - .0025 * max(0., e["smile"]) + .0085 * min(0., e["smile"])) * tap * np.where(lo, 1.15, .8); wd = np.where(lo, .0085, .0068); h = th * np.exp(-((dist - .0058) / wd) ** 2) - .0035 * np.exp(-(dist / .0022) ** 2); h -= .0022 * np.exp(-((dist - .0195) / .005) ** 2) * lo * tap
    cn = np.exp(-(dist / .010) ** 2) * (1 - tap); h -= .004 * cn; p += h[:, None] * d
    w = np.concatenate([ss(-.10, .75, -np.sin(_ph))[None].repeat(len(_s1), 0), ss(-.10, .75, -np.sin(_ph))[None] * ss(.45, 0, _s2)[:, None]]).ravel(); p = jaw_move(p, w, op)
    # inside of the mouth
    lip = p[:NP]; wl = w[:NP]; I = []; cen = lip.mean(0)
    for k in range(NIN):
        t = (k + 1) / NIN; o = cen + (lip - cen) * np.array([1 + .15 * math.sin(t * 2.4), 1, 1 + .15 * math.sin(t * 2.6)]); s = 1 - ss(.7, 1.0, t) * .97; o = cen + (o - cen) * s; o = o + np.array([0, .014 * min(1, t * 5) + .070 * t, 0]); o[:, 2] += np.sin(_ph) * .010 * ss(.15, .6, t) * s; I.append(o)
    return np.concatenate([np.concatenate(I[::-1]), p])

def rout(az):
    """outer edge of the eye patch around the eye centre; az 0 = away from the nose"""
    return .0755 + .0070 * ss(-.2, 1, np.cos(az)) - .0150 * ss(.05, .85, -np.cos(az)) + .0070 * ss(.1, .9, -np.sin(az)) + .001 * ss(0, 1, np.sin(az))

NE, KIN, K1, K2 = 144, 5, 26, 22
_eph = np.arange(NE) / NE * TAU
def lid_curve(ph, up, low, pitch=0):
    """edge of the lids in degrees (away from the nose, up)"""
    a = np.cos(ph); s = np.sin(ph); W = 58.; close = -15.; U = np.interp(up, [0, 1, 2], [close, 26, 50]) + .42 * pitch * min(1, up); Lo = np.interp(low, [0, 1, 2], [-13, -34, -45]) + .30 * pitch; Lo = min(Lo, 5); U = max(U, Lo + .0); U = Lo if up <= 0 else Lo + (U - Lo) * min(1, up / .25 if up < .25 else 1)
    base = -4.0 + 3.0 * a; sh = np.clip(1 - np.abs(a) ** 2.3, 0, 1) ** .72; al = np.where(a > 0, W, W - 1) * a
    be = np.where(s >= 0, base + (U - base) * sh * (1 - .05 * a), base + (Lo - base) * np.clip(1 - np.abs(a) ** 2.2, 0, 1) ** .8 * (1 + .06 * a)); return np.stack([al, be], 1)

def shell(ab, R, sx):
    """angles (deg) around the eye axis -> point on a ball around the eye"""
    r = np.radians(np.linalg.norm(ab, axis=-1)); u = ab / np.maximum(np.linalg.norm(ab, axis=-1, keepdims=True), 1e-9); v = np.stack([np.sin(r) * u[..., 0], -np.cos(r), np.sin(r) * u[..., 1]], -1); a = math.radians(SPLAY); x = v[..., 0] * math.cos(a) - v[..., 1] * math.sin(a); y = v[..., 0] * math.sin(a) + v[..., 1] * math.cos(a)
    R = np.asarray(R)[..., None] if np.ndim(R) else R; p = np.stack([x, y, v[..., 2]], -1) * R + EYE; p[..., 0] *= sx; return p

def eye_patch(e, up, low, pitch, sx, want_d=False):
    """eyelids that grow out of the face. rows go from the inner edge of the lid out to the face"""
    base = []; M = lid_curve(_eph, up, low, pitch); circ = np.stack([np.cos(_eph), np.sin(_eph)], 1); rows = []; s = np.sin(_eph)
    for k in range(KIN): t = k / (KIN - 1); rows.append(shell(M - circ * .0, RE + .0006 + (RL - RE - .0014) * t, sx))
    PS = 63.0
    for k in range(K1):
        t = (k / (K1 - 1)); f = t ** 1.15; ab = M * (1 - f) + circ * PS * f; dd = np.linalg.norm(ab - M, axis=1); R = RL - .0014 * np.exp(-(dd / 1.6) ** 2) + .0011 * np.exp(-((dd - 6) / 4.) ** 2)
        cre = np.exp(-((ab[:, 1] - (M[:, 1] * .45 + 34)) / 2.2) ** 2) * (s > 0) * ss(.05, .5, s); R = R - .0016 * cre + .0002 * np.sin(ab[:, 0] * .45 + ab[:, 1] * .9) * ss(4, 12, dd); rows.append(shell(ab, R, sx))
    az0 = _eph; ro = rout(az0)
    for k in range(1, K2 + 1):
        t = k / K2; ps = PS + 27 * t; sh = shell(circ * ps, RL, 1); r0 = RL * math.sin(math.radians(PS)); q = np.stack([(r0 + (ro - r0) * t) * np.cos(az0), (r0 + (ro - r0) * t) * np.sin(az0)], 1); X = (q[:, 0] + EYE[0]) / A; Z = (q[:, 1] + EYE[2]) / C; d = np.stack([X, -np.sqrt(np.clip(1 - X * X - Z * Z, .02, 1)), Z], 1); d /= np.linalg.norm(d, axis=1, keepdims=True); d[:, 0] *= sx
        P = skull(d, e); w = ss(0, 1., t ** .74); sh[:, 0] *= sx; rows.append(sh * (1 - w) + P * w); base.append(d)
    if not want_d: return np.stack(rows).reshape(-1, 3)
    co = np.stack(rows); q = co[:KIN + K1].reshape(-1, 3); X, Z = q[:, 0] / A, q[:, 2] / C; d = np.stack([X, -np.sqrt(np.clip(1 - X * X - Z * Z, .02, 1)), Z], 1); return co.reshape(-1, 3), np.concatenate([d, np.concatenate(base)])

def hole():
    """which part of the head makes room for the two eye patches, and the seams that sew all three into one skin"""
    nr = NIN + len(_s1) + len(_s2); d = around_mouth(_uv(_E0)[0]); d = np.concatenate([np.tile([0., 1, 0], (NIN * NP, 1)), d]); q, q2 = np.abs(d[:, 0]) * A - EYE[0], d[:, 2] * C - EYE[2]; az = np.arctan2(q2, q); inside = (np.hypot(q, q2) < rout(az) + .0015 + .0030 * ss(.2, .9, -np.sin(az))) & (d[:, 1] < 0); F = L.grid_faces(nr, NP, True, True); cut = inside[F].any(1); keep, gone = F[~cut], F[cut]; sew = []
    # the border of each hole, walked edge by edge (the hole is on the other side of every edge a -> b)
    ed = lambda f: {(int(a), int(b)) for k in range(4) for a, b in zip(f[:, k], f[:, (k + 1) % 4])}; ke, ge = ed(keep), ed(gone); nxt = {a: b for a, b in ge if (b, a) in ke}; nl = KIN + K1 + K2
    for i, sx in enumerate((-1, 1)):
        a0 = min((a for a in nxt if np.sign(d[a, 0]) == sx), key=lambda a: abs(az[a]) + 10 * (az[a] < 0)); b = [a0]
        while nxt[b[-1]] != a0: b.append(nxt[b[-1]])
        if np.unwrap(az[b])[-1] < az[a0]: b = b[:1] + b[1:][::-1]
        T = []; xy = lambda a: np.array([q[a], q2[a]])
        for _ in range(8):                                              # fill the sharp notches of the staircase, so the border runs round without turning back
            k = 1; n0 = len(b)
            while k < len(b) - 1:
                p0, p1, p2 = xy(b[k - 1]), xy(b[k]), xy(b[k + 1]); u, v = p0 - p1, p2 - p1; c = (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)); out = (p1 - (p0 + p2) / 2) @ p1 > 0
                if out and c > -.80: T.append((b[k + 1], b[k], b[k - 1])); b.pop(k)
                k += 1
            if len(b) == n0: break
        b = np.array(b); u = np.maximum.accumulate(np.unwrap(az[b])); ab = u - u[0] + az[a0]; off = len(d) + i * nl * NE + (nl - 1) * NE; j = k = 0
        while j < NE or k < len(b):
            pj, pk = off + j % NE, b[k % len(b)]
            if k >= len(b) or (j < NE and (j + 1) / NE * TAU <= (ab[k + 1] if k + 1 < len(b) else ab[0] + TAU)): T.append((pj, off + (j + 1) % NE, pk)); j += 1
            else: T.append((pj, b[(k + 1) % len(b)], pk)); k += 1
        sew += [t[::-1] if sx > 0 else t for t in T]
    lids = [L.grid_faces(nl, NE, True, sx > 0) + len(d) + i * nl * NE for i, sx in enumerate((-1, 1))]
    return [tuple(f) for f in np.concatenate([keep, *lids]).tolist()] + sew

# ---------------------------------------------------------------- materials
def materials():
    M = NS(); C_ = L.Mat("bob skin"); n = C_.n; red, dark, lip, beard, inn = (C_.at(k) for k in ("red", "dark", "lip", "beard", "inside")); rest = C_.at("rest", True)
    nz = lambda s, d=4, **k: C_.noise(s, d, vec=rest, **k); thin, press = C_.at("thin"), C_.at("press")          # thin: the ears;  press: where the hand lies against glass
    mul = lambda a, b, **k: C_.m2("MULTIPLY", a, b, **k); add = lambda a, b, **k: C_.m2("ADD", a, b, **k)
    blot = nz(26, 5); c = n.mix(mul(C_.step(blot, .35, .7), .4), (.56, .305, .200), (.47, .215, .135)); c = n.mix(mul(C_.step(nz(9, 4), .46, .70), .30), c, (.60, .35, .215))
    flush = mul(red, add(mul(C_.step(nz(34, 6, dist=.7), .34, .66), .95), .18), clamp=True); c = n.mix(flush, c, (.50, .115, .080))                                                   # the red of nose and cheeks comes in patches
    vein = mul(C_.step(C_.m2("ABSOLUTE", C_.m2("SUBTRACT", nz(75, 4, dist=1.6), .5)), .002, .012, 1, 0), mul(C_.step(red, .35, .75), .30)); c = n.mix(vein, c, (.42, .055, .05))
    c = n.mix(mul(dark, .62, clamp=True), c, (.33, .135, .125))
    vs = n("TexVoronoi", Vector=rest, Scale=430.0); dot = C_.step(vs.outputs["Distance"], .16, .30, 1, 0); some = C_.step(n("SeparateColor", Color=vs.outputs["Color"]).outputs[0], .30, .34)          # stubble: single hairs, not every cell has one
    c = n.mix(mul(C_.at("scalp"), add(mul(C_.step(nz(16, 3), .3, .7), .12), .66), clamp=True), c, (.112, .092, .077))          # the skin between the clipped hairs: one calm grey-brown, no dots
    c = n.mix(mul(beard, add(mul(mul(dot, some), .50), .30), clamp=True), c, (.150, .125, .122))          # a grey shadow of beard, and single stubble in it
    fre = mul(C_.step(nz(190, 2), .69, .75), .30); c = n.mix(fre, c, (.36, .15, .08)); po = n("TexVoronoi", Vector=rest, Scale=470.0).outputs["Distance"]; pit_ = C_.step(po, .02, .34, 1, 0); where = mul(add(mul(red, .25), .55), C_.step(nz(20, 3), .30, .60, .35, 1.), clamp=True); c = n.mix(mul(mul(pit_, where), .30), c, (.30, .11, .07))
    c = n.mix(mul(C_.at("shade"), .80), c, (.050, .020, .015))          # where the cap sits on the head
    c = n.mix(mul(lip, .85), c, (.50, .155, .125)); c = n.mix(inn, c, (.11, .014, .012)); c = n.mix(mul(press, .55, clamp=True), c, (.62, .44, .34))
    glow_ = n("Value"); glow_.outputs[0].default_value = 1.; M.ear = glow_.outputs[0]; c = n.mix(mul(thin, mul(C_.m2("SUBTRACT", 1., M.ear), .72)), c, (.10, .040, .026))          # M.ear: 1 = light shines through the ears, 0 = two dark, quiet ears (seen from behind, close to the lens)
    oil = add(add(mul(nz(45, 4), .30), mul(C_.step(nz(330, 3), .35, .65), .16)), .27); rgh = C_.m2("SUBTRACT", add(oil, mul(pit_, .12)), add(mul(red, .05), mul(lip, .12)))
    # a slight damp shine on forehead, nose and under the eyes, broken up by the pores. M.damp = 0 switches it off
    rp = n("SeparateXYZ", Vector=rest); damp = n("Value"); damp.outputs[0].default_value = 1.; M.damp = damp.outputs[0]; face_ = C_.step(rp.outputs[1], -.10, -.13); fore = mul(C_.step(rp.outputs[2], .060, .100), C_.step(C_.m2("ABSOLUTE", rp.outputs[0]), .11, .05)); nd = n("VectorMath", operation="DISTANCE", i0=rest, i1=(0., -.215, -.030)).outputs["Value"]
    wet = mul(mul(add(mul(fore, .8), C_.step(nd, .020, .058, 1., 0.), clamp=True), face_), mul(damp.outputs[0], C_.step(nz(38, 4), .30, .62, .45, 1.)), clamp=True); rgh = C_.m2("SUBTRACT", rgh, mul(wet, .13))
    C_.set(Base_Color=c, Roughness=rgh, Subsurface_Weight=1.0, Subsurface_Radius=(1.0, .28, .13), Subsurface_Scale=add(add(.0056, mul(red, .006)), mul(mul(thin, M.ear), .026)), Specular_IOR_Level=.5,      # nose, ears and fingertips let more warm light through
 Coat_Weight=add(add(mul(lip, .35), .03), mul(wet, .30)), Coat_Roughness=.30)
    C_.bump(mul(pit_, mul(where, -1.)), .0024, 1.); C_.bump(nz(240, 4, stretch=(1, 1, 1.8)), .0015); C_.bump(nz(70, 3), .0013); M.skin = C_.lite((.50, .26, .175))
    # wool: ribbed jersey, real V stitches
    W = L.Mat("bob wool"); n = W.n; s = n("SeparateXYZ", Vector=W.at("uvk", True)); u, v = s.outputs[0], s.outputs[1]; sw, sh = .0068, .0054; wx = W.m2("MULTIPLY", W.m2("SUBTRACT", W.noise(24, 2), .5), .006)
    k = W.m2("DIVIDE", W.m2("ADD", u, wx), sw); fr = W.m2("FRACT", k); vee = W.m2("ABSOLUTE", W.m2("SUBTRACT", fr, .5)); row = W.m2("FRACT", W.m2("ADD", W.m2("DIVIDE", v, sh), W.m2("MULTIPLY", vee, 1.5)))
    prof = W.m2("MULTIPLY", W.m2("POWER", W.m2("SINE", W.m2("MULTIPLY", row, math.pi), clamp=True), .6), W.m2("POWER", W.m2("ABSOLUTE", W.m2("SINE", W.m2("MULTIPLY", fr, TAU))), .45)); yarn = W.noise(900, 2)
    cel = n("CombineXYZ", X=W.m2("FLOOR", k), Y=W.m2("FLOOR", W.m2("DIVIDE", v, sh * 6)), Z=0.0).outputs[0]; mel = n("TexWhiteNoise", Vector=cel).outputs[0]
    base = n.mix(W.m2("MULTIPLY", prof, .9, clamp=True), (.007, .010, .018), (.036, .053, .086)); base = n.mix(W.m2("MULTIPLY", mel, .25), base, (.065, .083, .12)); base = n.mix(W.m2("MULTIPLY", W.step(yarn, .55, .75), .3), base, (.14, .17, .22))
    pt = W.at("patch"); edge = W.step(pt, -.0004, .0004, 1, 0); a = W.m2("SINE", W.m2("MULTIPLY", W.m2("ADD", u, v), TAU / .0026)); seam = W.m2("MULTIPLY", W.step(W.m2("ABSOLUTE", W.m2("ADD", pt, .0045)), .0006, .0011, 1, 0), W.step(W.m2("SINE", W.m2("MULTIPLY", W.m2("ADD", u, W.m2("MULTIPLY", v, .7)), TAU / .006)), -.3, .1))
    pc = n.mix(W.m2("ADD", W.m2("MULTIPLY", a, .3), .5), (.018, .024, .038), (.036, .046, .068)); pc = n.mix(seam, pc, (.16, .18, .22)); base = n.mix(edge, base, pc)
    W.set(Base_Color=base, Roughness=.92, Specular_IOR_Level=.12, Sheen_Weight=.35, Sheen_Roughness=.5, Sheen_Tint=(.55, .7, 1.))
    hh = n.mix(edge, W.m2("ADD", prof, W.m2("MULTIPLY", yarn, .5)), W.m2("ADD", W.m2("MULTIPLY", a, .12), 1.0)); W.bump(hh, .0021, .9); W.bump(W.m2("MULTIPLY", edge, W.step(pt, -.004, 0, 1, .2)), .0010); M.wool = W.lite((.035, .050, .080))
    M.shirt = L.cloth("bob shirt", (.40, .46, .53), (.50, .56, .63), .0009, .8, .1); M.tie = L.cloth("bob tie", (.012, .013, .018), (.035, .037, .05), .0016, .55, .1); M.trouser = L.cloth("bob trousers", (.030, .032, .040), (.062, .065, .078), .0022, .85, .15); M.serge = L.cloth("bob cap cloth", (.014, .019, .033), (.034, .045, .072), .0017, .85, .3)
    M.patent = L.plastic("bob patent", (.008, .008, .010), .16, .25, .5, .00004, .6, .7); M.leather = L.plastic("bob leather", (.020, .017, .015), .36, .4, .7, .0004); M.silver = L.metal("bob silver", (.78, .77, .74), .24); M.brass = L.metal("bob brass", (.75, .55, .26), .28); M.braid = L.cloth("bob braid", (.010, .011, .014), (.03, .032, .04), .0035, .5, .1)
    M.enamel = L.plastic("bob enamel", (.02, .05, .16), .2, .2, .3, 0); M.tag = L.plastic("bob tag", (.62, .60, .55), .35, .4, .6, .00005); M.ink = kit.plain("bob ink", (.015, .015, .02), .6)
    H = L.Mat("bob hair"); hi = H.n("HairInfo"); hc = H.n.mix(hi.outputs["Random"], (.072, .058, .047), (.125, .105, .088)); hc = H.n.mix(H.m2("MULTIPLY", hi.outputs["Intercept"], .35), hc, (.19, .165, .145)); hc = H.n.mix(H.at("shade"), hc, (.012, .009, .008)); H.set(Base_Color=hc, Roughness=.60, Specular_IOR_Level=.25); M.hair = H.lite((.10, .083, .068))
    H = L.Mat("bob brow"); hi = H.n("HairInfo"); H.set(Base_Color=H.n.mix(hi.outputs["Random"], (.028, .018, .013), (.19, .135, .10)), Roughness=.42); M.brow = H.m
    H = L.Mat("bob fuzz"); hi = H.n("HairInfo"); H.set(Base_Color=H.n.mix(hi.outputs["Random"], (.05, .075, .125), (.17, .21, .28)), Roughness=.8, Specular_IOR_Level=.1); M.fuzz = H.m
    H = L.Mat("bob down"); H.set(Base_Color=(.62, .44, .33), Roughness=.6, Specular_IOR_Level=.2); M.down = H.m
    # eye: white, iris with fibres, dark ring, pupil
    E = L.Mat("bob eye"); n = E.n; s = n("SeparateXYZ", Vector=E.p); X, Y, Z = s.outputs; rr = E.m2("SQRT", E.m2("ADD", E.m2("MULTIPLY", X, X), E.m2("MULTIPLY", Z, Z))); an = E.m2("ARCTAN2", Z, X); isf = E.m2("LESS_THAN", Y, 0.0); R1 = RE * math.sin(math.radians(28.5)); t = E.m2("DIVIDE", rr, R1)
    pup = n("Value"); pup.name = "pupil"; pup.outputs[0].default_value = .42; pu = pup.outputs[0]
    ring = lambda f, g, o=0: n("TexNoise", Vector=n("CombineXYZ", X=E.m2("MULTIPLY", E.m2("COSINE", an), f), Y=E.m2("MULTIPLY", E.m2("SINE", an), f), Z=E.m2("ADD", E.m2("MULTIPLY", t, g), o)).outputs[0], Scale=1.0, Detail=4.0, Roughness=.6).outputs[0]
    fib = E.step(ring(11, 1.3), .33, .68); fib2 = E.step(ring(26, 2.2, 5), .35, .65); col = n.mix(E.step(E.m2("ADD", t, E.m2("MULTIPLY", E.m2("SUBTRACT", ring(5, .5, 9), .5), .5)), .42, .80), (.30, .125, .018), (.040, .105, .080)); col = n.mix(E.m2("MULTIPLY", fib, .50), col, (.36, .33, .14)); col = n.mix(E.m2("MULTIPLY", fib2, .55), col, (.020, .030, .022)); col = n.mix(E.step(t, .70, .98), col, (.006, .010, .012))
    col = n.mix(E.m2("SUBTRACT", 1.0, E.step(E.m2("SUBTRACT", t, pu), -.025, .045)), col, (.001, .001, .001)); ve = n("TexNoise", Vector=E.p, Scale=42.0, Detail=5.0, Distortion=1.2).outputs[0]; vn = E.m2("MULTIPLY", E.step(E.m2("ABSOLUTE", E.m2("SUBTRACT", ve, .5)), .001, .011, 1, 0), E.m2("MULTIPLY", E.step(t, 1.25, 1.95), .62)); wh = n.mix(E.step(t, 1.15, 1.95), (.56, .545, .515), (.42, .27, .23)); wh = n.mix(E.m2("MULTIPLY", vn, .55), wh, (.55, .085, .06))
    iris = E.m2("MULTIPLY", E.step(t, .955, 1.03, 1, 0), isf); E.set(Base_Color=n.mix(iris, wh, col), Roughness=n.mix(iris, .30, .5), Specular_IOR_Level=.4, Subsurface_Weight=E.m2("MULTIPLY", E.m2("SUBTRACT", 1.0, iris), .35), Subsurface_Radius=(1, .4, .25), Subsurface_Scale=.004); E.bump(E.m2("MULTIPLY", fib, iris), .0006); M.eye = E.m; M.pupil = pup.outputs[0]
    m, n = kit.mat("bob cornea"); fz = n("Fresnel", IOR=1.62); g = n("BsdfGlossy", Color=(1, 1, 1, 1), Roughness=.012); tr = n("BsdfTransparent"); mx = n("MixShader"); n.link(fz.outputs[0], mx.inputs[0]); n.link(tr.outputs[0], mx.inputs[1]); n.link(g.outputs[0], mx.inputs[2]); n.link(mx.outputs[0], n("OutputMaterial").inputs[0]); M.cornea = m
    m, n = kit.mat("bob tear"); fz = n("Fresnel", IOR=1.5); g = n("BsdfGlossy", Color=(1, 1, 1, 1), Roughness=.03); tr = n("BsdfTransparent", Color=(.97, .93, .92, 1)); mx = n("MixShader"); n.link(n.math("ADD", fz.outputs[0], .05), mx.inputs[0]); n.link(tr.outputs[0], mx.inputs[1]); n.link(g.outputs[0], mx.inputs[2]); n.link(mx.outputs[0], n("OutputMaterial").inputs[0]); M.tear = m
    T = L.Mat("bob teeth"); T.set(Base_Color=T.n.mix(T.noise(60, 3), (.74, .67, .52), (.58, .48, .33)), Roughness=.2, Subsurface_Weight=.0, Coat_Weight=.4); M.teeth = T.m
    T = L.Mat("bob tongue"); T.set(Base_Color=(.42, .10, .09), Roughness=.32, Coat_Weight=.4); T.bump(T.noise(500, 2), .0004); M.tongue = T.m; T = L.Mat("bob nail"); T.set(Base_Color=(.66, .36, .28), Roughness=.25, Coat_Weight=.3); M.nail = T.m; T = L.Mat("bob eye corner"); T.set(Base_Color=(.36, .115, .09), Roughness=.35, Coat_Weight=.5); M.pink = T.m; return M

# ---------------------------------------------------------------- hands
_F = lambda c, s=0., n=0.: [c * 62 + n, c * 82, c * 48, s]          # curl -> knuckle, middle, tip, spread (degrees)
POSES = {  # index, middle, ring, little; thumb: (away from the hand, folded under, bend)
 "rest": [_F(.22, 4), _F(.28), _F(.33, -3), _F(.36, -8), (34, 26, 18)], "open": [_F(.03, 11), _F(.0, 2), _F(.03, -8), _F(.08, -20), (58, 4, 4)], "flat": [_F(.04, 3), _F(.03), _F(.04, -3), _F(.06, -8), (36, 6, 6)],
 "grip": [_F(.72, 2, 14), _F(.76, 0, 14), _F(.80, -2, 14), _F(.84, -4, 14), (30, 62, 30)], "phone": [_F(.70, 5, 8), _F(.72, 1, 10), _F(.75, -2, 10), _F(.78, -5, 10), (24, 58, 24)], "pinch": [_F(.55, 0, 16), _F(.60, 0, 16), _F(.82, -2, 10), _F(.92, -4, 10), (16, 66, 16)],
 "plug": [[50, 36, 20, 3], [50, 36, 20, -2], _F(.85, -2, 14), _F(.9, -4, 14), (34, 75, 4)],
 "wrap": [[42, 48, 25, 3], [42, 47, 24, 1], [44, 47, 24, -2], [50, 48, 26, -4], (40, 85, 40)],
 "mug": [[30, 40, 26, 4], [31, 41, 27, 1], [33, 42, 27, -2], [37, 42, 26, -5], (26, 40, 20)], "point": [_F(.02, 2), _F(.92, 0, 14), _F(.95, -1, 14), _F(.98, -3, 14), (18, 60, 40)], "fist": [_F(1.0, 0, 22), _F(1.0, 0, 22), _F(1.0, 0, 22), _F(1.0, 0, 22), (22, 72, 46)]}
_ROOT = [(-.0300, .0900), (-.0100, .0960), (.0110, .0930), (.0305, .0830)]; _LEN = [(.036, .024, .019), (.039, .027, .020), (.036, .025, .019), (.028, .019, .017)]; _RAD = [.0118, .0122, .0116, .0104]
PALM = np.array([0, .060, -.020])
def pose_vec(p):
    if isinstance(p, str): p = {p: 1.0}
    out = 0; tot = sum(p.values())
    for k, w in p.items(): out = out + np.concatenate([np.array(x, float) for x in POSES[k]]) * w / tot
    return out
_hands = {}
def hand_mesh(pose, s):
    """one smooth skin around palm and fingers. s = -1 right hand (thumb at -x when the palm looks down), +1 left"""
    v = pose_vec(pose); key = (tuple(np.round(v, 1)), s)
    if key in _hands: return _hands[key]
    if (key[0], -s) in _hands:                                          # the other hand has this pose already: mirror it
        co, F, red, dark, N, NF = _hands[key[0], -s]; _hands[key] = (co * (-1, 1, 1), F[:, ::-1], red, dark, N * (-1, 1, 1), NF[:, ::-1]); return _hands[key]
    S = []; tips = []
    for i in range(4):
        a = v[i * 4:i * 4 + 4]; p = np.array([*_ROOT[i], -.002]); pit = 0; r = _RAD[i] * 1.12; yaw = math.radians(a[3]); seg = []
        for j in range(3):
            pit += math.radians(a[j]); d = np.array([-math.sin(yaw) * math.cos(pit), math.cos(yaw) * math.cos(pit), -math.sin(pit)]); q = p + d * _LEN[i][j]; seg.append((p, q, r, r * .93)); p = q; r *= .93
        up = np.array([-math.sin(yaw) * math.sin(pit), math.cos(yaw) * math.sin(pit), math.cos(pit)]); S.append(seg); tips.append((p, d, up, r))
    ab, un, be = np.radians(v[16:19]); p = np.array([-.026, .026, -.006]); d = np.array([-math.sin(ab) * math.cos(un * .55), math.cos(ab), -math.sin(ab) * math.sin(un * .55) - .25 * math.sin(un)]); d /= np.linalg.norm(d); side = np.array([math.cos(un), 0, -math.sin(un)]) * 1.0; side = side - d * (side @ d); side /= np.linalg.norm(side); T = [(p, p + d * .036, .0185, .0150)]; p = T[0][1]
    for j, l in enumerate((.030, .022)): d = d * math.cos(be) + side * math.sin(be); side = side - d * (side @ d); side /= np.linalg.norm(side); q = p + d * l; T.append((p, q, .0148 - j * .001, .0135 - j * .0012)); p = q
    tips.append((p, d, -side, .0125)); pts = np.array([x for g in S + [T] for a in g for x in a[:2]] + [(0, -.040, -.012), (0, -.040, .012), (.045, .05, 0), (-.045, .04, 0)]); h = .0024; P, lo = L.field(pts.min(0) - .024, pts.max(0) + .024, h)
    f = L.rbox(P, (0, .050, -.001), (.0415, .044, .0150), .0145); f = L.smin(f, L.ell(P, (-.022, .032, -.010), (.021, .032, .014)), .012); f = L.smin(f, L.ell(P, (.024, .036, -.008), (.017, .034, .013)), .012); f = L.smin(f, L.cone(P, (0, -.008, .001), (0, .012, 0), .0268, .0275), .020)
    for i in range(4): f = L.smin(f, np.linalg.norm(P - np.array([*_ROOT[i], .0045]), axis=-1) - .0105, .008)
    FF = None
    for g in S:
        a = None
        for (p, q, r0, r1) in g: x = L.cone(P, p, q, r0, r1); a = x if a is None else L.smin(a, x, .0025)
        for (p, q, r0, r1) in g[1:]: a = L.smin(a, np.linalg.norm(P - p, axis=-1) - r0 * 1.04, .003)
        FF = a if FF is None else L.smin(FF, a, .0012)
    f = L.smin(f, FF, .0085); a = None
    for (p, q, r0, r1) in T: x = L.cone(P, p, q, r0, r1); a = x if a is None else L.smin(a, x, .004)
    f = L.smin(f, a, .0075); co, F = L.nets(f, lo, h); m = -s; co = co * (1, 1, 1); tipd = np.min([np.linalg.norm(co - t[0], axis=1) for t in tips], 0); kn = np.min([np.linalg.norm(co - x[0], axis=1) for g in S for x in g], 0); red = .55 * np.exp(-(tipd / .016) ** 2) + .42 * np.exp(-(kn / .011) ** 2)
    dark = np.zeros(len(co))                                            # folds of skin at every joint, three over the middle one
    for g in S + [T]:
        for j in (1, 2):
            a, c = g[j - 1], g[j]; d = (c[1] - c[0]) / np.linalg.norm(c[1] - c[0]) + (a[1] - a[0]) / np.linalg.norm(a[1] - a[0]); d /= np.linalg.norm(d); q = co - c[0]; al = q @ d; near = ss(c[2] * 1.75, c[2] * 1.15, np.linalg.norm(q, axis=1))
            for o, w in ((-.0044, .6), (0., 1.), (.0044, .6)) if j == 1 else ((-.0016, .7), (.0024, .8)): dark = np.maximum(dark, w * near * np.exp(-((al - o) / .00125) ** 2))
    co = co - L.normals(co, F) * (dark * .0007)[:, None]; dark = dark * .42
    N = []; NFs = []
    for (p, d, up, r) in tips:                                         # nails
        w = np.cross(d, up); u, vv = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 9)); k = np.sqrt(np.clip(1 - .5 * (u * vv) ** 2, 0, 1)); U = u * k * .62 * r; V = vv * k * .0075; th = 1.0 - .55 * (np.abs(u) ** 2.2 + np.abs(vv) ** 4) * .35; hgt = np.sqrt(np.clip(r * r - U * U * 1.05, 0, 1)) + .0011 * (th - .55) + (-.0006)
        N.append((p + d * .0025 + U[..., None] * w + V[..., None] * d + (hgt * (1 - .25 * ss(.3, 1, vv)))[..., None] * up).reshape(-1, 3)); NFs.append(L.grid_faces(9, 9, False) + 81 * len(NFs))
    N = np.concatenate(N); NF = np.concatenate(NFs)
    if s > 0: co = co * (-1, 1, 1); F = F[:, ::-1]; N = N * (-1, 1, 1); NF = NF[:, ::-1]
    if len(_hands) > 60: _hands.pop(next(iter(_hands)))
    _hands[key] = (co, F, red, dark, N, NF); return _hands[key]

# ---------------------------------------------------------------- body
def torso_dims(z):
    k = [.545, .575, .62, .70, .78, .86, .93, .985, 1.02, 1.048, 1.068, 1.085]
    return (np.interp(z, k, [.198, .208, .222, .236, .232, .218, .206, .188, .160, .118, .091, .082]), np.interp(z, k, [.150, .172, .196, .214, .204, .178, .150, .126, .110, .096, .084, .078]), np.interp(z, k, [.135, .140, .142, .142, .142, .144, .142, .130, .112, .096, .086, .080]))
def _smooth_dims():
    z = np.linspace(.50, 1.10, 241); d = np.array(torso_dims(z)); ker = np.hanning(33); ker /= ker.sum(); d = np.array([np.convolve(np.pad(x, 16, "edge"), ker, "valid") for x in d]); return z, d
_ZD, _DD = _smooth_dims()
def torso_pt(ph, z, off=0., folds=True):
    """ph 0 = front, + towards his left"""
    ph, z = np.broadcast_arrays(np.asarray(ph, float), np.asarray(z, float)); w, f, b = (np.interp(z, _ZD, x) for x in _DD); s, c = np.sin(ph), np.cos(ph); n = 2.25; r = (np.abs(s) ** n + np.abs(c) ** n) ** (-1 / n); x = w * r * s; y = -np.where(c > 0, f, b) * r * c; y = y + .012 * ss(.9, 1.06, z)
    p = np.stack([x, y, z], -1); q = p.reshape(-1, 3); o = np.full(z.shape, off)
    if folds:
        zz = z + .018 * np.cos(ph * 2) + .010 * wob(q, 9, 3, 2).reshape(z.shape); roll = np.sin(zz * 118) * ss(.77, .64, z) * ss(.555, .60, z) * (.5 + .5 * np.abs(s)); o = o + .0052 * roll
        ax = np.abs(np.abs(ph) - 1.45); arm = np.exp(-((z - .90) / .075) ** 2) * np.exp(-(ax / .62) ** 2); o = o + .0055 * arm * np.sin((np.abs(ph) * .9 + (z - .9) * 9) * 7) + .0045 * wob(q, 11, 8, 3).reshape(z.shape) * ss(1.06, .98, z)
        o = o + .010 * np.exp(-((z - .572) / .012) ** 2) * 1 - .010 * np.exp(-((z - .600) / .012) ** 2)
    d = np.stack([s, -c, np.zeros_like(s) + ss(.95, 1.06, z) * .8], -1); d /= np.linalg.norm(d, axis=-1, keepdims=True); return p + d * o[..., None]
VZ = .915
def vneck(ph, z):  # signed distance-ish: negative inside the V
    return (np.abs(ph) * .125 - (z - VZ) * .50) * .9

class Bob:
    REST = dict(r=dict(pos=(-.155, -.30, .665), rot=(12, 0, -8), pose="rest", local=True), l=dict(pos=(.155, -.30, .665), rot=(12, 0, 8), pose="rest", local=True))   # hands on his knees
    def __init__(s, name="Bob", mats=None, fuzz=1.0):
        s.name = name; s.M = M = mats or materials(); s.fz = fuzz; s.R = L.empty(name); s._c = {}
        s.c = NS(root=(0, 0, 0), turn=0., lean=0., side=0., twist=0., breathe=0., head_yaw=0., head_pitch=0., head_roll=0., head_push=0.,
            hand_r=dict(pos=(-.155, -.30, .665), rot=(12, 0, -8), pose="rest", local=True), hand_l=dict(pos=(.155, -.30, .665), rot=(12, 0, 8), pose="rest", local=True), elbow_r=0., elbow_l=0., foot_r=(-.13, -.46, .085, 8.), foot_l=(.13, -.46, .085, -8.),
            brow_r=0., brow_l=0., brow_worry=0., brow_angry=0., lid_up_r=1., lid_up_l=1., lid_low_r=1., lid_low_l=1., look=(0., 0.), look_at=None, eye_max=(38., 28.), pupil=1., mouth_open=0., smile=0., worry=0., pucker=0., mouth_x=0., cap=(0., 0., 0., 0.), poke=(0., .9, 0.))
        s.body(); s.arms(); s.legs(); s.head(); s.capmesh(); s.update()

    # ---- building
    def body(s):
        M = s.M; s.T = L.empty(s.name + " chest", s.R); nr, nc = 190, 288; z = np.linspace(.562, 1.078, nr); ph = np.linspace(-math.pi, math.pi, nc); Z, P = np.meshgrid(z, ph, indexing="ij"); v = vneck(P, Z) - .009 * ss(VZ + .004, VZ + .034, Z); s.t0 = torso_pt(P, Z, .0) ; inn = ss(.001, -.005, v); d = np.stack([np.sin(P), -np.cos(P), 0 * P], -1); s.t0 = (s.t0 - d * (inn * .009)[..., None]).reshape(-1, 3)
        F = L.grid_faces(nr, nc, False); s.tf = F; r = .2; uv = np.stack([P * r, Z, 0 * Z], -1).reshape(-1, 3); sh = np.stack([(np.abs(s.t0[:, 0]) - .135) / .058, (s.t0[:, 1] - .010) / .125], 1); patch = np.where(s.t0[:, 2] > .955, (np.maximum(np.abs(sh[:, 0]), np.abs(sh[:, 1])) - 1) * .058, .1); s.patch0 = patch
        s.torso = L.mesh(s.name + " jumper", s.t0, F, M.wool, s.R, attrs=dict(uvk=uv, patch=patch)); s.torso.data.materials.append(M.shirt); mi = (v.ravel()[F].max(1) < .000).astype("i4"); s.torso.data.polygons.foreach_set("material_index", mi)
        s.soft = [(s.torso, s.t0)]                                      # everything that bends with the back
        def cloth_(name, co, F, mat, **k): o = L.mesh(s.name + " " + name, co, F, mat, s.R, **k); s.soft.append((o, np.asarray(co, float).reshape(-1, 3))); return o
        s.cloth_ = cloth_
        # ribbed band along the V and round the neck
        zz = np.linspace(VZ - .004, 1.066, 60); pz = np.clip((zz - VZ) * .5 / .125, 0, 9); pa = np.minimum(pz, 2.0); left = np.stack([pa, zz], 1); m = pa < 1.0; left = left[m]; zt = left[-1, 1]; aa = np.linspace(left[-1, 0], TAU - left[-1, 0], 120)[1:-1]; back = np.stack([aa, zt + (1.066 - zt) * ss(0, 1.0, np.minimum(aa - aa[0], aa[-1] - aa)) * 1], 1); path = np.concatenate([left, back, left[::-1] * (-1, 1)]); pc = torso_pt((path[:, 0] + math.pi) % TAU - math.pi, path[:, 1], .001); pc = pc - np.stack([np.sin(path[:, 0]), -np.cos(path[:, 0]), 0 * path[:, 0] + .4], 1) * (.007 * ss(1.02, 1.055, path[:, 1]))[:, None]; pc = np.concatenate([pc, pc[:1]]); ker = np.ones(5) / 5; q = np.stack([np.convolve(np.pad(pc[:, i], 2, "wrap" if 0 else "edge"), ker, "valid") for i in range(3)], 1); q = L.spline(q[::2], 420)
        T, A1, B1 = L.frames(q); out = q - np.array([0, .01, 0]); out[:, 2] = .02; out /= np.linalg.norm(out, axis=1, keepdims=True); sd = np.cross(T, out); sd /= np.linalg.norm(sd, axis=1, keepdims=True); out = np.cross(sd, T); a = np.arange(14) / 14 * TAU; rib = 1 + .16 * np.sin(np.arange(420) * TAU / 4)[:, None]
        co = q[:, None] + (np.cos(a)[None] * .0105)[..., None] * sd[:, None] + (np.sin(a)[None] * .0050 * rib)[..., None] * out[:, None]; cloth_("neck band", co, L.grid_faces(420, 14), M.wool, attrs=dict(uvk=np.stack([np.repeat(np.arange(420) * .0017, 14), np.tile(np.sin(a) * .01, 420), np.zeros(420 * 14)], 1), patch=np.full(420 * 14, .1)))
        # shirt collar: a stand and a leaf that folds over, with two points
        nc2 = 121; an = np.linspace(-math.pi + .10, math.pi - .10, nc2); rows = []; fr = np.abs(an) / math.pi                       # an = 0 is the nape
        for t in np.linspace(0, 1, 20):
            if t < .35: k = t / .35; r = .083 - .002 * k; zc = 1.058 + .046 * k - .012 * fr ** 2 * k; off = 0
            else: k = (t - .35) / .65; r = .081 + .003 + .022 * k ** .9 + .003 * math.sin(k * 3.1); zc = 1.104 - .012 * fr ** 2 - (.040 + .052 * ss(.72, .99, fr)) * k + .004 * math.sin(k * math.pi)
            x = np.sin(an) * r; y = np.cos(an) * r * (1.0 + 0 * fr); y = y + .012 - ss(.8, 1, fr) * .010 * max(0, (t - .35)); x = x * (1 + .35 * ss(.80, 1, fr) * max(0, t - .4)); rows.append(np.stack([x, y, np.broadcast_to(zc, x.shape)], 1))
        co = np.stack(rows); co += (wob(co.reshape(-1, 3), 26, 5, 2) * .0016).reshape(20, nc2, 1) * np.array([1, 1, .6]); o = cloth_("collar", co, L.grid_faces(20, nc2, False, True), M.shirt, attrs=dict(uvk=np.stack([np.tile(an * .09, 20), np.repeat(np.linspace(0, .1, 20), nc2), np.zeros(20 * nc2)], 1))); md = o.modifiers.new("t", "SOLIDIFY"); md.thickness = .0022; md.offset = 0
        # tie
        zz = np.linspace(1.030, VZ + .001, 40); n = 13; rows = []
        for z_ in zz: k = (1.030 - z_) / .13; w = min(.0135 + .017 * k, .003 + .85 * max(0, z_ - VZ)); u = np.linspace(-1, 1, n); p0 = torso_pt(np.zeros(1), np.array([z_]), -.001)[0]; rows.append(np.stack([u * w + .002 * math.sin(k * 5), p0[1] - .0055 * (1 - np.abs(u) ** 3) + .002 * np.sin(k * 9) * (1 - u * u), np.full(n, z_)], 1))
        cloth_("tie", np.stack(rows), L.grid_faces(40, n, False), M.tie, attrs=dict(uvk=np.stack(rows).reshape(-1, 3) * (1, 0, 1) @ np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]).T))
        kn = [];
        for t in np.linspace(0, 1, 22): zk = 1.082 - .050 * t; w = .0205 - .0070 * t; e = math.sin(math.pi * min(1, max(0, t * .94 + .03))) ** .35; a = np.arange(28) / 28 * TAU; kn.append(np.stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .8 * w * e, -.084 - .012 * t + np.sin(a) * .0135 * e + .0012 * np.sin(a * 2 + t * 6), np.full(28, zk) + .003 * np.cos(a)], 1))
        cloth_("knot", np.stack(kn), L.grid_faces(22, 28), M.tie, attrs=dict(uvk=np.stack(kn).reshape(-1, 3)[:, [0, 2, 1]]))
        # shirt strip under the jumper that is one size too small, belt, seat of the trousers
        z = np.linspace(.536, .588, 26); Z, P = np.meshgrid(z, ph, indexing="ij"); q = torso_pt(P, np.maximum(Z, .55), -.013, False); q[..., 2] = Z; q = q + (.0035 * np.sin(P * 23 + 3 * np.sin(P * 5)) * ss(.5, .54, Z) + .004 * np.sin(Z * 210 + 3 * np.sin(P * 3)))[..., None] * np.stack([np.sin(P), -np.cos(P), 0 * P], -1); cloth_("shirt tail", q, L.grid_faces(26, nc), M.shirt, attrs=dict(uvk=np.stack([P * .2, Z, 0 * Z], -1).reshape(-1, 3)))
        z = np.linspace(0, 1, 30); Z, P = np.meshgrid(z, ph, indexing="ij"); k = np.sin(np.clip(Z, 0, 1) * math.pi / 2) ** .32 * (1 + .09 * np.sin(np.clip(Z, 0, 1) * math.pi) * (1 + .5 * -np.cos(P))); zz = .425 + .117 * Z; q = torso_pt(P, np.full_like(Z, .555), .004, False) * (1, 1, 0); q = q * k[..., None] + np.stack([0 * Z, 0 * Z, zz], -1); q[..., 2] += .0; L.mesh(s.name + " seat", q, L.grid_faces(30, nc), M.trouser, s.R, attrs=dict(uvk=np.stack([P * .2, Z * .1, 0 * Z], -1).reshape(-1, 3)))
        pb = np.linspace(0, TAU, 200); bq = torso_pt((pb + math.pi) % TAU - math.pi, np.full(200, .555), .008, False); rows = np.stack([bq + np.array([0, 0, h]) + o for h, o in ((-.032, 0), (-.030, .002), (-.004, .002), (-.002, 0))]); rows[1:3, :, :2] *= 1.008; L.mesh(s.name + " belt", rows, L.grid_faces(4, 200), M.leather, s.R)
        # name tag, badge, shoulder strap buttons
        def pin(ph_, z_, off): p = torso_pt(np.array([ph_]), np.array([z_]), off)[0]; p1 = torso_pt(np.array([ph_ + .05]), np.array([z_]), off)[0]; p2 = torso_pt(np.array([ph_]), np.array([z_ + .01]), off)[0]; x = p1 - p; x /= np.linalg.norm(x); u = p2 - p; u -= x * (u @ x); u /= np.linalg.norm(u); return Matrix(np.column_stack([x, u, np.cross(x, u)])).to_4x4(), p
        s.pins = []
        for kind, ph_, z_ in (("tag", -.62, .925), ("badge", .62, .935)):
            R, p = pin(ph_, z_, .008); e = L.empty(s.name + " " + kind, s.R); s.pins.append((e, R, p))
            if kind == "tag": L.box("tag", (.060, .021, .0035), M.tag, e, bev=.0015); L.text("tagtxt", "BOB", .00205, M.ink, e, (0, -.0005, .0021)); [L.box("scr", (.0025, .0025, .001), M.silver, e, (x, 0, .002), bev=.0004) for x in (-.026, .026)]
            else: s.badge(e, .021)

    def badge(s, e, r):
        """a small shield of our own: a night sky, a crescent moon and an open eye"""
        M = s.M; a = np.arange(96) / 96 * TAU; sh = r * (1 + .10 * np.abs(np.cos(a * 4)) ** .6) * (1 - .0 * a); base = np.stack([np.cos(a) * sh, np.sin(a) * sh * 1.12, 0 * a], 1); rows = [base * k + (0, 0, z) for k, z in ((1, 0), (1.0, .0018), (.95, .0030), (.82, .0032), (.79, .0022), (.05, .0026))]; L.mesh("badge", np.stack(rows), L.grid_faces(6, 96), M.silver, e)
        co = np.stack([np.stack([np.cos(a) * r * k, np.sin(a) * r * k * 1.12, 0 * a + .0030 + .0006 * (1 - k)], 1) for k in (.80, .6, .3, .02)]); L.mesh("enamel", co, L.grid_faces(4, 96), M.enamel, e)
        t = np.linspace(.35, TAU - .35, 40) ; o1 = np.stack([np.cos(t), np.sin(t)], 1) * r * .60; i1 = np.stack([np.cos(t) * .50 + .17, np.sin(t) * .50 * .96], 1) * r; i1[0] = o1[0]; i1[-1] = o1[-1]; co = np.concatenate([np.c_[o1, np.full(40, .0042)], np.c_[i1, np.full(40, .0042)]]); L.mesh("moon", co, L.grid_faces(2, 40, False), M.silver, e, False); L.lathe("eye", [(0, .0052), (.0022, .0050), (.0036, .0040), (.0040, .0030)][::-1], M.silver, e, (r * .18, 0, 0), n=20)

    def arms(s):
        M = s.M; s.nr, s.nc = 150, 56; s.arm = {}; F = L.grid_faces(s.nr, s.nc, False)
        for k, sx in (("r", -1), ("l", 1)):
            z = np.zeros((s.nr * s.nc, 3)); a = NS(sx=sx); a.sleeve = L.mesh(f"{s.name} sleeve {k}", z, F, M.wool, s.R, attrs=dict(uvk=z, patch=z[:, 0] + .1)); a.cuff = L.mesh(f"{s.name} cuff {k}", np.zeros((10 * 48, 3)), L.grid_faces(10, 48), M.shirt, s.R, attrs=dict(uvk=np.zeros((480, 3))))
            a.wrist = L.mesh(f"{s.name} wrist {k}", np.zeros((14 * 40, 3)), L.grid_faces(14, 40), M.skin, s.R, attrs={q: np.zeros((560, 3)) if q == "rest" else np.zeros(560) for q in ("red", "dark", "beard", "lip", "inside", "rest")})
            a.hand = L.empty(f"{s.name} hand {k}", s.R); a.hand.rotation_mode = "QUATERNION"; a.skin = None; s.arm[k] = a
            if s.fz: r = np.random.RandomState(5 + sx); m = int(9000 * s.fz); a.fi = r.randint(int(s.nr * .02) * s.nc, int(len(F) * .955), m); a.fr = r.rand(m, 2); a.fd = r.normal(size=(m, 3)); a.fuzz = L.Hair(f"{s.name} fuzz {k}", m, 4, M.fuzz, s.R, .00011, .00005)
        if s.fz: r = np.random.RandomState(3); m = int(26000 * s.fz); ok = np.where((s.t0[s.tf[:, 0], 2] < 1.02) & (s.patch0[s.tf[:, 0]] > .002) & (np.asarray([p.material_index for p in s.torso.data.polygons]) == 0))[0]; s.fi = ok[r.randint(0, len(ok), m)]; s.fr = r.rand(m, 2); s.fd = r.normal(size=(m, 3)); s.fuzz = L.Hair(s.name + " fuzz", m, 4, M.fuzz, s.R, .00011, .00005)

    def grow(s, H, co, F, i, r, d, ln=.0058):
        q = co[F[i]]; u, v = r[:, :1], r[:, 1:2]; p = (q[:, 0] * (1 - u) + q[:, 1] * u) * (1 - v) + (q[:, 3] * (1 - u) + q[:, 2] * u) * v; n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); n = n * np.sign((n * (p - co.mean(0))).sum(1, keepdims=True)) if 0 else n
        l = ln * (.4 + .8 * r[:, :1] * r[:, 1:2] * 2); d1 = n * .75 + d * .55; d2 = n * .35 + d * .75 + np.roll(d, 1, 1) * .4; H.set(np.stack([p, p + d1 * l * .4, p + d1 * l * .55 + d2 * l * .3, p + d1 * l * .55 + d2 * l * .3 + np.roll(d, 1, 0) * l * .35], 1))

    def legs(s):
        M = s.M; s.ln, s.lc = 120, 56; s.leg = {}
        P, lo = L.field((-.062, -.215, -.09), (.062, .085, .09), .0032); f = L.ell(P, (0, -.110, -.040), (.052, .090, .036)); f = L.smin(f, L.ell(P, (0, -.005, -.034), (.041, .066, .040)), .03); f = L.smin(f, L.cone(P, (0, .008, -.02), (0, .012, .075), .036, .040), .03); f = np.maximum(f, -(P[..., 2] + .066)); f = L.smin(f, L.ell(P, (0, -.045, -.018), (.030, .06, .018)), .02); co, F = L.nets(f, lo, .0032)
        P, lo = L.field((-.07, -.225, -.092), (.07, .09, -.05), .0032); w = .050 - .010 * ss(-.06, .0, P[..., 1]) ; g = np.maximum(np.maximum(np.abs(P[..., 0]) / w - 1, 0) * w, np.maximum(np.abs(P[..., 1] + .062) - .115, 0)); e = np.hypot(P[..., 0] / w, (P[..., 1] + .070) / .138); g = (np.maximum(np.abs(P[..., 0] / w) ** 3 + np.abs((P[..., 1] + .070) / .138) ** 3, 1e-9) ** (1 / 3) - 1) * .05; g = np.maximum(g, np.abs(P[..., 2] + .072) - .0095); cs, Fs = L.nets(g, lo, .0032)
        for k, sx in (("r", -1), ("l", 1)):
            g = NS(sx=sx); z = np.zeros((s.ln * s.lc, 3)); g.leg = L.mesh(f"{s.name} leg {k}", z, L.grid_faces(s.ln, s.lc, False), M.trouser, s.R, attrs=dict(uvk=z)); g.foot = L.empty(f"{s.name} foot {k}", s.R); L.mesh("shoe", co, F, M.leather, g.foot); L.mesh("sole", cs, Fs, M.patent, g.foot)
            for j in range(4): y = -.052 - j * .014; L.tube("lace", L.spline([(-.021, y, -.004 - j * .0045), (0, y - .003, .005 - j * .0045), (.021, y, -.004 - j * .0045)], 14), .0019, M.braid, g.foot, 8)
            s.leg[k] = g

    def head(s):
        M = s.M; s.H = L.empty(s.name + " head", s.R); s.H.rotation_mode = "QUATERNION"; e = s.expr(); co = head_points(e); nr = NIN + len(_s1) + len(_s2); d = around_mouth(_uv(e)[0]); red, dark, beard = paint(d); M0 = np.tile(slit(_ph, e), (nr - NIN, 1)); ds = np.linalg.norm(_uv(e)[0] - M0, axis=1) * .172; ph = np.tile(_ph, nr - NIN); tap = np.sqrt(np.clip(1 - np.abs(np.cos(ph)) ** 6, 0, 1)); lip = ss(np.where(np.sin(ph) < 0, .0145, .0110) * (.35 + .65 * tap), .004, ds) if 0 else np.clip(1 - ds / (np.where(np.sin(ph) < 0, .0150, .0115) * (.30 + .70 * tap)), 0, 1) ** .45
        uv = _uv(e)[0]; tq = np.clip(np.abs(uv[:, 0]) / .235, 0, 1); vm = slit(np.arccos(np.clip(uv[:, 0] / .215, -1, 1)), e)[:, 1] * (1 - .35 * tq) + TV - .030 * tq ** 1.6; beard = beard + 1.5 * np.exp(-((uv[:, 1] - vm) / (.034 * (1 - .5 * tq))) ** 2) * ss(1.05, .85, np.abs(uv[:, 0]) / .235) * ss(.5, .2, np.abs(uv[:, 1]))          # dark skin and stubble under the moustache: the hairs come out of something
        pad = lambda a, v: np.concatenate([np.full(NIN * NP, v), a]); nl = KIN + K1 + K2; at_ = dict(red=[pad(red, 0)], dark=[pad(dark, 0)], beard=[pad(beard * (1 - lip), 0)], lip=[pad(lip, 0)], inside=[np.concatenate([np.repeat(ss(NIN + 1, NIN - 4, np.arange(NIN)), NP), np.zeros(len(lip))])], rest=[co], scalp=[pad(scalp(d), 0)], shade=[pad(shade(co[NIN * NP:]), 0)]); s.skin = [co]; t = np.repeat(np.arange(nl), NE); up = np.tile(np.sin(_eph), nl)
        for sx in (-1, 1):
            c_, d = eye_patch(e, 1, 1, 0, sx, True); red, dark, beard = paint(d); rim = ss(KIN + 5, KIN + 1, t); near = ss(KIN + K1 + 12, KIN + K1 - 6, t); s.skin.append(c_)
            for k, v in dict(red=red + .55 * rim, dark=dark + near * (.10 + .30 * ss(KIN + 12, KIN, t) + .14 * (up > 0)) * (1 - dark), beard=beard * (t > KIN + K1), lip=.55 * ss(KIN + 2, KIN - 1, t), inside=0 * red, rest=c_, scalp=scalp(d) * (t > KIN + K1), shade=shade(c_)).items(): at_[k].append(v)
        s.headm = L.mesh(s.name + " face", np.concatenate(s.skin), hole(), M.skin, s.H, attrs={k: np.concatenate(v) for k, v in at_.items()})
        s.eyes = {}; s.lids = {}; s.tears = {}; s.lash = {}; psi = np.radians(np.concatenate([np.linspace(0, 28.5, 26), np.linspace(29.5, 179, 60)])); a = np.arange(96) / 96 * TAU; lim = math.radians(28.5)
        yy = np.where(psi <= lim, -(math.cos(lim) * RE - .0022 * ss(1, .75, psi / lim) + .0010 * (1 - psi / lim)), -np.cos(psi) * RE); rr = RE * np.sin(psi); ball = np.stack([rr[:, None] * np.cos(a), np.repeat(yy[:, None], 96, 1), rr[:, None] * np.sin(a)], -1)
        pc = np.radians(np.linspace(0, 40, 26)); bul = RE * (1.0006 + .050 * np.clip(1 - (pc / math.radians(33)) ** 2, 0, 1) ** 1.4); cor = np.stack([(bul * np.sin(pc))[:, None] * np.cos(a), np.repeat(-(bul * np.cos(pc))[:, None], 96, 1), (bul * np.sin(pc))[:, None] * np.sin(a)], -1); pw = np.radians(np.linspace(40, 100, 20)); wet = np.stack([(RE * 1.0006 * np.sin(pw))[:, None] * np.cos(a), np.repeat(-(RE * 1.0006 * np.cos(pw))[:, None], 96, 1), (RE * 1.0006 * np.sin(pw))[:, None] * np.sin(a)], -1); cor = np.concatenate([cor, wet[1:]])
        nl = KIN + K1 + K2
        for k, sx in (("r", -1), ("l", 1)):
            E = L.empty(f"{s.name} eye {k}", s.H, (EYE[0] * sx, EYE[1], EYE[2])); s.eyes[k] = E; L.mesh("ball", ball, L.grid_faces(len(psi), 96, True, True), M.eye, E); o = L.mesh("cornea", cor, L.grid_faces(len(cor), 96, True, True), M.cornea, E); o.visible_shadow = False; o.visible_diffuse = False
            s.tears[k] = L.mesh(f"{s.name} tear {k}", np.zeros((60 * 8, 3)), L.grid_faces(60, 8), M.tear, s.H); s.tears[k].visible_shadow = False
            u = np.linspace(0, math.pi, 12); cc = np.stack([np.sin(u)[:, None] * np.cos(a[::6]) * .0040, -np.sin(u)[:, None] * np.sin(a[::6]) * .0034, np.repeat(np.cos(u)[:, None], 16, 1) * .0036], -1) + shell(np.array([-55.5, -7.]), RE - .0016, sx); L.mesh("caruncle", cc, L.grid_faces(12, 16), M.pink, s.H)
            s.lash[k] = L.Hair(f"{s.name} lash {k}", 54, 5, M.brow, s.H, .00026, .00005)
        s.brows = L.Hair(s.name + " brows", 2200, 6, M.brow, s.H, .00030, .00005); s.tash = L.Hair(s.name + " moustache", NT, 7, M.brow, s.H, .00030, .00005)
        r = np.random.RandomState(11); s.br = r.rand(2200, 5); s.tr = r.rand(NT, 5)
        # hair round the back, grown once
        # clipped short: every hair 3 to 5 mm, standing off the skin and leaning back a little; fewer and shorter towards the temple
        n = 420000; d = r.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); th = scalp(d); keep = (r.rand(n) < th ** 1.25) & (d[:, 2] < .85); d, th = d[keep], th[keep]; p = skull(d, e); keep = under_cap(p) > -.004; d, th, p = d[keep], th[keep], p[keep]; m = len(d)
        nn = d / (A, B, C); nn /= np.linalg.norm(nn, axis=1, keepdims=True); down = np.stack([0 * d[:, 0], .75 + 0 * d[:, 0], -1.0 + 0 * d[:, 0]], 1); down -= nn * (down * nn).sum(1, keepdims=True); down /= np.linalg.norm(down, axis=1, keepdims=True); down += r.normal(size=(m, 3)) * .30; ln = ((.0030 + .0022 * r.rand(m)) * (.45 + .55 * th))[:, None]; t = np.linspace(0, 1, 4)
        s.hair = L.Hair(s.name + " hair", m, 4, M.hair, s.H, .00026, .00009); s.hair.set(np.stack([p - nn * .0006 + (down * (.35 * k + .35 * k * k) + nn * (.95 * k - .22 * k * k)) * ln for k in t], 1)); s.hair.o.data.attributes.new("shade", "FLOAT", "POINT").data.foreach_set("value", np.repeat(shade(p), 4).astype("f4"))
        d = r.normal(size=(60000, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); keep = (d[:, 1] < .1) & (d[:, 2] < .55) & (np.hypot(np.abs(d[:, 0]) * A - EYE[0], d[:, 2] * C - EYE[2]) > .078) & (np.abs(around_mouth(np.zeros((1, 2)))[0] - d) .max(1) > .24); s.dd = d[keep][:9000]; s.dn = r.normal(size=(len(s.dd), 3)); s.down = L.Hair(s.name + " down", len(s.dd), 3, M.down, s.H, .00006, .00002)
        # ears
        nr, nc = 60, 84; t = np.linspace(0, 1, nr); a = np.arange(nc) / nc * TAU; R, Q = np.meshgrid(t, a, indexing="ij"); fr = R <= .62; rr = np.where(fr, R / .62, (1 - R) / .38); out = 1 + .10 * np.cos(Q - .9) - .10 * np.exp(-((Q - 4.1) / .5) ** 2); X = .0265 * rr * np.cos(Q) * out; Z = .040 * rr * np.sin(Q) * out * np.where(np.sin(Q) < 0, .95, 1.02);
        helix = np.exp(-((rr - .88) / .10) ** 2) * ss(-2.3, -1.2, -np.abs(((Q - .8 + math.pi) % TAU) - math.pi)) ; anti = np.exp(-((rr - .56 - .05 * np.cos(Q)) / .10) ** 2) * ss(.6, -.2, -np.cos(Q - .15)); con = np.exp(-(np.hypot(X + .004, (Z + .004) * .8) / .0105) ** 2); trag = np.exp(-(np.hypot(X + .0175, Z + .003) / .0055) ** 2); lob = np.exp(-(np.hypot(X + .004, Z + .034) / .010) ** 2)
        H = np.where(fr, .0040 + .0085 * helix + .0060 * anti - .0125 * con + .0085 * trag + .0040 * lob, -.0040 * (1 - rr ** 4) - .0); Hf = H * np.where(fr, np.sqrt(np.clip(1 - rr ** 8, 0, 1)), 1)
        for sx in (-1, 1):
            co = np.stack([X, -Hf, Z], -1).reshape(-1, 3)                                          # flat ear facing -y, front edge at -X
            R3 = rot(0, 0, 90 - 26) @ rot(0, -8, 0); q = co @ rot(-6, 0, 0).T; q = np.stack([-q[:, 1] * math.cos(.50) + (q[:, 0] + .022) * math.sin(.50), (q[:, 0] + .022) * math.cos(.50) + q[:, 1] * math.sin(.50), q[:, 2]], 1); q = q + (.1585, .004, -.020); q[:, 0] *= sx; re = (.40 + .35 * rr + .3 * con * 0).ravel() ; dk = (.55 * con * fr).ravel()
            L.mesh(s.name + " ear", q, L.grid_faces(nr, nc, True, sx > 0), M.skin, s.H, attrs=dict(red=re, dark=dk, beard=re * 0, lip=re * 0, inside=re * 0, rest=q, thin=re * 0 + 1))
        # teeth and tongue
        def arch(name, z0, hgt, up):
            u = np.linspace(-1, 1, 141); rows = []
            for k in np.linspace(0, 1, 9): b = math.sin(math.pi * min(1, .15 + k * .85)) ** .5; w = np.abs(np.sin(u * 14 * .5 * math.pi * .72)) ** .35; rows.append(np.stack([u * .034, (-.137 if up else -.124) + .030 * np.abs(u) ** 2.2 - .0035 * b * (.45 + .55 * w), z0 + (hgt * k - .0012 * (1 - w) * k * 1.5) * (-1 if up else 1)], 1))
            return L.mesh(s.name + name, np.stack(rows), L.grid_faces(9, 141, False, up), M.teeth, s.H)
        s.t_up = arch(" teeth up", MZ + .0070, .0125, True); s.t_lo = arch(" teeth low", MZ - .022, .0075, False); s.tl0 = np.array([v.co for v in s.t_lo.data.vertices])
        u, v = np.meshgrid(np.linspace(0, math.pi, 24), np.arange(32) / 32 * TAU, indexing="ij"); s.tg0 = np.stack([.024 * np.sin(u) * np.cos(v), -.100 + .034 * -np.cos(u), MZ - .0165 + np.sin(u) * np.sin(v) * .0085 - .0035 * np.exp(-(np.sin(u) * np.cos(v) / .15) ** 2) * (np.sin(v) > 0)], -1).reshape(-1, 3); s.tongue = L.mesh(s.name + " tongue", s.tg0, L.grid_faces(24, 32, True, True), M.tongue, s.H)
        z = np.zeros((26 * 72, 3)); s.neck = L.mesh(s.name + " neck", z, L.grid_faces(26, 72, True, True), M.skin, s.R, attrs=dict(red=z[:, 0] + .15, dark=z[:, 0], beard=z[:, 0], lip=z[:, 0], inside=z[:, 0], rest=z))

    def capmesh(s):
        M = s.M; s.K = L.empty(s.name + " cap", s.H); n = 200; a = np.arange(n) / n * TAU; rx, ry = .1420, .1430; fr = .5 - .5 * np.cos(a - 0)  # a = 0 back, pi front
        ex = np.stack([np.sin(a), np.cos(a)], 1); prof = [(-.004, .002), (-.0045, .0), (0, -.001), (.0010, .003), (.0012, .036), (.0004, .0385), (.0035, .0405), (.0035, .0435), (.001, .045), (.010, .054), (.021, .066), (.029, .078), (.0318, .084), (.0325, .088), (.0290, .0920), (.018, .0955), (-.005, .0985), (-.04, .101), (-.08, .1025), (-.12, .103), (-.1475, .103)]
        P = np.array(prof); P = np.concatenate([P[:10], L.spline(P[9:], 60)[1:]]); rows = []
        for i, (o, z) in enumerate(P):
            up = ss(.044, .095, z); zz = z + up * (.026 * fr ** 1.3 - .004); k = 1 - np.clip(-o / .1475, 0, 1); lob = up * (.006 * np.cos(2 * a) + .003 * np.cos(3 * a + 1)); w = (o + lob * k) if o > -.02 else o; rows.append(np.stack([ex[:, 0] * (rx + w), ex[:, 1] * (ry + w * (1.01)), np.broadcast_to(zz, a.shape)], 1))
        co = np.stack(rows); q = co.reshape(-1, 3); amp = np.repeat(ss(.046, .07, P[:, 1]), n); q = q + (wob(q, 17, 21, 3) * .0042 * amp)[:, None] * np.array([.6, .6, 1]);
        uv = np.stack([np.tile(a * .15, len(P)), np.repeat(np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]), n), np.zeros(len(q))], 1); top = np.repeat(P[:, 1] > .085, n); uv[top] = q[top][:, [0, 1, 2]] * (1, 1, 0); uv0 = uv.copy()
        o = L.mesh(s.name + " cap", q, L.grid_faces(len(P), n, True, True), M.serge, s.K, attrs=dict(uvk=uv0)); o.data.materials.append(M.braid); r = np.repeat(np.arange(len(P) - 1), n); o.data.polygons.foreach_set("material_index", ((r >= 2) & (r < 8)).astype("i4"))
        # peak
        m = 90; b = np.linspace(-1.12, 1.12, m) + math.pi; rows = []
        for t in np.linspace(0, 1, 18): ext = .068 * np.clip(np.cos((b - math.pi) / 1.12 * math.pi / 2), 0, 1) ** .55; k = t * ext; rows.append(np.stack([np.sin(b) * (rx + .0005 + k * .80), np.cos(b) * (ry + .0005 + k * 1.0), .006 - k * .50 - k ** 2 * 1.5 - .010 * (np.sin(b)) ** 2 * t], 1))
        o = L.mesh(s.name + " peak", np.stack(rows), L.grid_faces(18, m, False), M.patent, s.K); md = o.modifiers.new("t", "SOLIDIFY"); md.thickness = .0032; md.offset = 0; L.tube(s.name + " peak rim", rows[-1], .0026, M.patent, s.K, 10)
        st = np.linspace(-1.15, 1.15, 120) + math.pi; q = np.stack([np.sin(st) * (rx + .0045), np.cos(st) * (ry + .0052), .0125 - .003 * np.cos((st - math.pi) * 1.2)], 1); w = np.array([(-1, -.0045), (1, -.0045), (1, .0045), (-1, .0045)]); nrm = np.stack([np.sin(st), np.cos(st), 0 * st], 1); co = np.stack([q + nrm * (.0012 * a_) + np.array([0, 0, b_]) for a_, b_ in w], 1); L.mesh(s.name + " strap", co, L.grid_faces(120, 4), M.patent, s.K)
        for sx in (-1, 1): b_ = math.pi + sx * 1.17; e = L.empty("btn", s.K, (math.sin(b_) * (rx + .005), math.cos(b_) * (ry + .005), .0125)); e.rotation_mode = "QUATERNION"; e.rotation_quaternion = Vector((math.sin(b_), math.cos(b_), 0)).to_track_quat("Z", "Y"); L.lathe("button", L.soft([(0, .0045), (.005, .0040), (.0068, .002), (.0068, -.001)], .001)[::-1], M.brass, e, n=24)
        e = L.empty("cap badge", s.K, (0, -ry - .0235, .0690), (118, 0, 0)); s.badge(e, .0215)

    # ---- posing
    def expr(s):
        c = s.c; return dict(smile=c.smile, mouth_open=c.mouth_open, worry=c.worry, pucker=c.pucker, mouth_x=c.mouth_x, brow=(c.brow_r + c.brow_l) / 2, brow_worry=c.brow_worry, brow_angry=c.brow_angry, lid=(c.lid_up_r + c.lid_up_l) / 2)
    def face(s, name, k=1.0, frm=None):
        """blend the face controls towards EXPR[name]; frm = name of the starting face"""
        base = dict(lid_up=1., lid_low=1., brow=0., brow_worry=0., brow_angry=0., mouth_open=0., smile=0., worry=0., pucker=0., mouth_x=0., pupil=1.); a = {**base, **EXPR[frm or "neutral"]}; b = {**base, **EXPR[name]}
        for q in base:
            v = a[q] + (b[q] - a[q]) * k
            if q in ("lid_up", "lid_low", "brow"): setattr(s.c, q + "_r", v); setattr(s.c, q + "_l", v)
            else: setattr(s.c, q, v)
    def bend(s, p):
        """the back: bends everything above the hips"""
        c = s.c; p = np.asarray(p, float); k = ss(HIP - .02, 1.02, p[:, 2]) * .85 + .15 * ss(HIP - .05, HIP, p[:, 2]); q = p.copy(); br = c.breathe * .004 * np.exp(-((p[:, 2] - .88) / .10) ** 2); q[:, 1] -= br * 1.6 * (p[:, 1] < 0); q[:, 0] += br * np.sign(p[:, 0]) * .5
        if c.twist: a = np.radians(c.twist) * k; x, y = q[:, 0].copy(), q[:, 1].copy(); q[:, 0] = x * np.cos(a) - y * np.sin(a); q[:, 1] = x * np.sin(a) + y * np.cos(a)
        if c.side: a = np.radians(c.side) * k; x, z = q[:, 0].copy(), q[:, 2] - HIP; q[:, 0] = x * np.cos(a) + z * np.sin(a); q[:, 2] = HIP - x * np.sin(a) + z * np.cos(a)
        if c.lean: a = np.radians(c.lean) * k; y, z = q[:, 1].copy(), q[:, 2] - HIP; q[:, 1] = y * np.cos(a) - z * np.sin(a); q[:, 2] = HIP + y * np.sin(a) + z * np.cos(a)
        return q
    def frame(s, p):
        """bent position and 3x3 frame at a point of the chest"""
        h = 1e-3; q = s.bend(np.array([p, np.add(p, (h, 0, 0)), np.add(p, (0, h, 0)), np.add(p, (0, 0, h))])); X = q[1] - q[0]; X /= np.linalg.norm(X); Y = q[2] - q[0]; Y -= X * (X @ Y); Y /= np.linalg.norm(Y); return q[0], np.column_stack([X, Y, np.cross(X, Y)])
    def new(s, k, v):
        """True when the values behind part k changed since the last update"""
        v = repr(v)
        if s._c.get(k) == v: return False
        s._c[k] = v; return True

    def update(s):
        c = s.c; s.R.location = c.root; s.R.rotation_euler = (0, 0, math.radians(c.turn)); Rw = rot(0, 0, c.turn); root = np.array(c.root, float); spine = (c.lean, c.side, c.twist, c.breathe)
        if s.new("spine", (spine, c.poke)):
            px, pz, pd = c.poke; t0 = s.t0
            if pd: d2 = (t0[:, 0] - px) ** 2 + (t0[:, 2] - pz) ** 2; t0 = t0 + np.array([0, 1., 0]) * ((pd * (1.25 * np.exp(-d2 / .020 ** 2) - .25 * np.exp(-d2 / .045 ** 2))) * (t0[:, 1] < 0))[:, None]          # the jumper gives way under a finger and bulges a little around it
            for o, p in s.soft: L.setv(o, s.bend(t0 if o is s.torso else p))
            if s.fz: s.grow(s.fuzz, s.bend(t0), s.tf, s.fi, s.fr, s.fd)
            for e, R, p in s.pins: q, F = s.frame(p); m = Matrix(F).to_4x4() @ R; m.translation = q; e.matrix_basis = m
        # head
        q, F = s.frame(PIV); push = F @ np.array([0, -c.head_push, 0]); HR = F @ rot(0, 0, c.head_yaw) @ rot(-c.head_pitch, 0, 0) @ rot(0, c.head_roll, 0); hp = q + push + HR @ HEAD0; s.H.location = hp; s.H.rotation_quaternion = Matrix(HR).to_quaternion(); s.head_pos, s.head_rot = root + Rw @ hp, Rw @ HR
        if s.new("neck", (spine, c.head_yaw, c.head_pitch, c.head_roll, c.head_push)):
            rows = []; a = np.arange(72) / 72 * TAU
            for t in np.linspace(0, 1, 26):
                lo = q + F @ np.array([0, .0, -.045]); b0 = np.stack([np.sin(a) * .080, np.cos(a) * .078, 0 * a], 1); b1 = np.stack([np.sin(a) * .108, np.cos(a) * .108 - .004, 0 * a], 1); u = ss(0, 1, t); g = 1 + .035 * np.sin(t * 17 + 1) * ss(-.2, .7, np.cos(a)) * math.sin(math.pi * t); p0 = lo + (b0 * g[:, None]) @ F.T; p1 = hp + (b1 * g[:, None] + np.array([0, .030, -.075])) @ HR.T; rows.append(p0 * (1 - u) + p1 * u)
            L.setv(s.neck, np.stack(rows))
        e = s.expr()
        skin = s.new("face", e)
        if skin: s.pose_face(e)
        if s.new("cap", c.cap): t, sd, tn, up = c.cap; s.K.location = (0, .009, .1235 + up); s.K.rotation_euler = [math.radians(x) for x in (-10 + t, sd, tn)]
        # eyes
        gz = {"r": c.look, "l": c.look}
        if c.look_at is not None:                                       # both eyes meet in one point, but never squint: the two turn together, also at the end of their way
            t_ = s.head_rot.T @ (np.array(c.look_at, float) - s.head_pos); vs = [t_ - EYE * (sx, 1, 1) for sx in (-1, 1)]; ya = [math.degrees(math.atan2(v[0], -v[1])) for v in vs]; ym, pm = c.eye_max; vg = max(0., min(5.5, (ya[0] - ya[1]) / 2)); mid = max(-ym + vg, min(ym - vg, (ya[0] + ya[1]) / 2)); pit = max(-pm, min(pm, sum(math.degrees(math.asin(v[2] / np.linalg.norm(v))) for v in vs) / 2)); gz = {"r": (mid + vg, pit), "l": (mid - vg, pit)}
        for k, sx in (("r", -1), ("l", 1)):
            yaw, pit = gz[k]; s.eyes[k].rotation_euler = (math.radians(-pit), 0, math.radians(yaw)); up, lo = getattr(c, "lid_up_" + k), getattr(c, "lid_low_" + k)
            if s.new("lid" + k, (e, up, lo, round(pit, 1))):
                s.skin[1 if sx < 0 else 2] = eye_patch(e, up, lo, pit, sx); skin = True; ph = np.linspace(math.pi + .10, TAU - .06, 60); ed = lid_curve(ph, up, lo, pit); P = shell(ed + np.array([0, .9]), RE + .0010, sx); tr = np.sin(np.linspace(.06, math.pi - .06, 60)) ** .4; L.setv(s.tears[k], L.tube_co(P, .00125 * tr, 8))
                r = np.random.RandomState(9); ph = np.linspace(.30, 2.75, 54) + r.normal(size=54) * .022; ed = lid_curve(ph, up, lo, pit); root_ = shell(ed + np.array([0, .8]), RL - .0002, sx); o = root_ - EYE * (sx, 1, 1); o /= np.linalg.norm(o, axis=1, keepdims=True); l = (.0036 + .0040 * r.rand(54)) * (.55 + .45 * np.sin(ph)); side = np.stack([np.cos(ph) * sx * .55 + r.normal(size=54) * .20, 0 * ph, 0 * ph], 1); s.lash[k].set(np.stack([root_ + (o * t + side * t * .8 + np.array([0, 0, 1.]) * (-.35 * t + 1.0 * t * t)) * l[:, None] for t in np.linspace(0, 1, 5)], 1))
        if skin: L.setv(s.headm, np.concatenate(s.skin))
        s.M.pupil.default_value = .46 * c.pupil
        for k in ("r", "l"): s.pose_arm(k, Rw, root, spine); s.pose_leg(k)

    def pose_face(s, e):
        s.skin[0] = head_points(e); op = e["mouth_open"]; one = np.ones; L.setv(s.t_lo, jaw_move(s.tl0, one(len(s.tl0)), op, .95)); L.setv(s.tongue, jaw_move(s.tg0, one(len(s.tg0)), op, .8)); s.t_up.scale = (1, 1, 1); s.pose_brows(e)
        # moustache: two thin wings that ride on the upper lip
        r = s.tr; n = len(r); sx = np.where(r[:, 0] < .5, -1., 1.); t = .010 + .990 * (r[:, 0] * 2 % 1); W = .235 + .05 * e["smile"]; u = sx * t * W; c = np.clip(u / (.215 + .085 * e["smile"]), -1, 1); M = slit(np.arccos(c), e); vt = M[:, 1] * (1 - .35 * t) + TV - .030 * t ** 1.6 + .045 * min(0., e["smile"]) * t ** 2 + (r[:, 1] - .5) * (.066 * (1 - t ** 2.4) + .014); th = np.linalg.norm(np.stack([u, vt], 1), axis=1); d = around_mouth(np.stack([u, vt], 1)); p = skull(d, e); nn = d; f = np.stack([sx * (.75 + .3 * t), 0 * t, -.95 + (.62 + .55 * min(1., e["smile"])) * t], 1) + np.stack([r[:, 2] - .5, 0 * t, r[:, 3] - .5], 1) * .62; f -= nn * (f * nn).sum(1, keepdims=True); f /= np.linalg.norm(f, axis=1, keepdims=True); l = (.0095 + .0080 * r[:, 4] + .004 * t)[:, None]
        s.tash.set(np.stack([p - nn * .0008 + (f * k + nn * ((.62 + .35 * r[:, 2:3]) * k - .45 * k * k) + np.array([0, 0, 1.]) * (.22 * k * k * t[:, None])) * l for k in np.linspace(0, 1, 7)], 1))
        d = s.dd; p = skull(d, e); w = ss(-.40, -.75, d[:, 2]) * ss(.2, -.2, d[:, 1]); p = jaw_move(p, w, e["mouth_open"]); g = d * .6 + s.dn * .35 + np.array([0, .1, -.4]); s.down.set(np.stack([p, p + g * .0014, p + g * .0026 + np.array([0, 0, -.0004])], 1))
    def pose_brows(s, e):
        c = s.c; r = s.br; n = len(r); sx = np.where(np.arange(n) % 2, 1., -1.); t = r[:, 0]; by = np.where(sx > 0, c.brow_l, c.brow_r); X = .019 + .098 * t; arch = .010 * np.sin(math.pi * np.clip(t * .95 + .08, 0, 1)) - .010 * t ** 2.5; Z = .0835 + arch + .0135 * by + e["brow_worry"] * (.0150 * (1 - t) ** 1.5 - .008 * t) - e["brow_angry"] * (.013 * (1 - t) ** 1.4 - .003 * t); th = (.0052 * np.sin(math.pi * np.clip(t * .82 + .16, 0, 1)) ** .7); Z = Z + (r[:, 1] - .5) * 2 * th
        d = np.stack([X * sx / A, -np.sqrt(np.clip(1 - (X / A) ** 2 - (Z / C) ** 2, .01, 1)), Z / C], 1); p = skull(d, e); nn = d / (A, B, C); nn /= np.linalg.norm(nn, axis=1, keepdims=True); f = np.stack([sx * (.45 + .75 * t), 0 * t, .75 * (1 - t) ** 1.2 - .40 * t - (r[:, 1] - .5) * .9], 1) + np.stack([r[:, 2] - .5, 0 * t, r[:, 3] - .5], 1) * .75; f -= nn * (f * nn).sum(1, keepdims=True); f /= np.linalg.norm(f, axis=1, keepdims=True); l = (.0085 + .0085 * r[:, 4])[:, None]
        s.brows.set(np.stack([p - nn * .0008 + (f * k + nn * (.75 * k - .50 * k * k)) * l for k in np.linspace(0, 1, 6)], 1))

    def ik(s, a, b, l1, l2, pole):
        d = b - a; D_ = np.linalg.norm(d); st = max(1.0, D_ / ((l1 + l2) * .985)); l1 *= st; l2 *= st; d /= D_; x = (l1 * l1 - l2 * l2 + D_ * D_) / (2 * D_); h = math.sqrt(max(0, l1 * l1 - x * x)); p = pole - d * (pole @ d); p /= max(np.linalg.norm(p), 1e-9); return a + d * x + p * h, st
    def limb(s, a, e, b, n, blend=.10):
        l1, l2 = np.linalg.norm(e - a), np.linalg.norm(b - e); u, v = (a - e) / l1, (b - e) / l2; B_ = min(blend, l1 * .8, l2 * .8); t = np.linspace(0, 1, 60)[:, None]; mid = (1 - t) ** 2 * (e + u * B_) + 2 * t * (1 - t) * (e + (u + v) * B_ * .12) + t * t * (e + v * B_); P = np.concatenate([np.linspace(a, e + u * B_, 40)[:-1], mid, np.linspace(e + v * B_, b, 40)[1:]]); L_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); q = np.linspace(0, L_[-1], n); return np.stack([np.interp(q, L_, P[:, i]) for i in range(3)], 1), q, np.interp(l1, L_, L_)

    def pose_arm(s, k, Rw, root, spine):
        c = s.c; a = s.arm[k]; sx = a.sx; h = getattr(c, "hand_" + k); el = getattr(c, "elbow_" + k); pos = np.array(h["pos"], float); R = rot(*h["rot"])
        if not h.get("local", False): pos = Rw.T @ (pos - root); R = Rw.T @ R
        else: R = R @ rot(0, 0, 180)
        if not s.new("arm" + k, (h, el, spine) if h.get("local") else (h, el, spine, c.root, c.turn)): return
        wrist = pos - R @ (PALM * (-1 if sx > 0 else 1, 1, 1)); A0, F = s.frame((.150 * sx, .012, .975)); far = np.linalg.norm(wrist - A0);
        ax = R @ np.array([0, -1., 0]); W = wrist + ax * .034; e_ = math.radians(el); fw = h.get("ahead", 0.); pole = F @ (np.array([sx * (.62 + 1.1 * math.sin(e_)), .50, -.80 + 1.5 * math.sin(e_)]) * (1 - fw) + np.array([sx * .35, -1., .05]) * fw); E, st = s.ik(A0, W, .285, .255, pole)
        fa = (E - wrist) / np.linalg.norm(E - wrist); ax = ax + fa * 1.6 * ss(.95, .3, ax @ fa); ax /= np.linalg.norm(ax); W = wrist + ax * .034; E, st = s.ik(A0, W, .285, .255, pole)      # a bent wrist shares the bend with the cuff
        if st > 1.12 and s.new("warn" + k, round(st, 1)): print(f"film: {s.name} hand_{k} is {far:.2f} m from the shoulder, the arm stretches {st:.2f}x")
        P, L_, le = s.limb(A0, E, W, s.nr); A1 = s.frame((.085 * sx, .010, .990))[0]; P = np.concatenate([np.linspace(A1, A0, 12)[:-1], P]); K_ = np.ones(9) / 9; P = np.stack([np.convolve(np.pad(P[:, i], 4, "edge"), K_, "valid") for i in range(3)], 1); P[0] = A1; P[-1] = W   # the sleeve starts inside the chest
        L2 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); le += np.linalg.norm(A1 - A0); L_ = np.linspace(0, L2[-1], s.nr); P = np.stack([np.interp(L_, L2, P[:, i]) for i in range(3)], 1); inn = (A0 + W) / 2 - E; inn /= max(np.linalg.norm(inn), 1e-6); T, N, B_ = L.frames(P, inn); th = np.linspace(-math.pi, math.pi, s.nc); t = L_ / L_[-1]; bendk = 1 - np.clip(np.linalg.norm(W - A0) / (.54 * st), 0, 1); r0 = np.interp(t, [0, .08, .16, .33, .5, .75, .9, .94, .97, 1], [.030, .058, .071, .069, .061, .055, .049, .0445, .0415, .0405])
        f = np.zeros((s.nr, s.nc)); dl = (L_ - le)[:, None]; ci = np.cos(th)[None]; f += .0105 * (.35 + bendk * 1.1) * np.exp(-(dl / .052) ** 2) * np.sin(dl * 190 + 1.2 * np.sin(th)[None] + .8) * ss(-.6, .9, ci); f += .006 * np.exp(-((dl + .13) / .05) ** 2) * np.sin(dl * 120 + 2.2 * np.sin(th + 1)[None]) ; f += .0055 * np.exp(-((dl - .16) / .055) ** 2) * np.sin(dl * 150 + 1.5 * np.cos(th * 1)[None] + 2); f += .010 * bendk * np.exp(-(dl / .045) ** 2) * ss(.2, -1, ci); q = np.stack([np.repeat(dl, s.nc, 1).ravel(), np.tile(np.cos(th), s.nr) * .07, np.tile(np.sin(th), s.nr) * .07], 1); f += .0045 * wob(q, 15, 30 + sx, 3).reshape(s.nr, s.nc) * ss(1, .88, t)[:, None]; cu = ss(.915, .93, t)[:, None]; f += cu * .0012 * np.sin(th * 14)[None]
        rr = r0[:, None] + f; co = P[:, None] + rr[..., None] * (np.cos(th)[None, :, None] * N[:, None] + np.sin(th)[None, :, None] * B_[:, None]); L.setv(a.sleeve, co); me = a.sleeve.data; L.attr(me, "uvk", np.stack([np.tile(th * .062, s.nr), np.repeat(-L_, s.nc), np.zeros(s.nr * s.nc)], 1)); ep = np.sqrt((np.repeat(dl, s.nc, 1) / .062) ** 2 + (((math.pi - np.abs(th)) / .78)[None] ** 2)) - 1; L.attr(me, "patch", ep.ravel() * .055)
        if s.fz: s.grow(a.fuzz, co.reshape(-1, 3), L.grid_faces(s.nr, s.nc, False), a.fi, a.fr, a.fd)
        tt = np.linspace(0, 1, 10); ce = []; T1 = T[-1]
        for x in tt: ce.append(W - T1 * .012 + T1 * .034 * x + (.0365 * (1 if x < .93 else .97) * float(.84 + .16 * ss(.30, .52, x))) * (np.cos(np.arange(48) / 48 * TAU)[:, None] * N[-1] + np.sin(np.arange(48) / 48 * TAU)[:, None] * B_[-1]))
        L.setv(a.cuff, np.stack(ce)); L.attr(a.cuff.data, "uvk", np.stack([np.tile(np.arange(48) / 48 * .24, 10), np.repeat(tt * .034, 48), np.zeros(480)], 1))
        q = L.spline([W - T1 * .07, W - T1 * .03, wrist + ax * .012, wrist - ax * .012], 14); L.setv(a.wrist, L.tube_co(q, np.linspace(.031, .0262, 14), 40, N[-1])); L.attr(a.wrist.data, "rest", L.tube_co(q, .03, 40, N[-1]).reshape(-1, 3)); a.hand.location = wrist; a.hand.rotation_quaternion = Matrix(R).to_quaternion()
        if s.new("pose" + k, h["pose"]):
            co, F_, red, dark, N_, NF = hand_mesh(h["pose"], sx); z = red * 0; old = [o for o in (a.skin, getattr(a, "nails", None)) if o]
            me = L.mesh("hand", co, F_, s.M.skin, attrs=dict(red=red, dark=dark, beard=z, lip=z, inside=z, rest=co), link=False); mn = L.mesh("nails", N_, NF, s.M.nail, link=False)
            if a.skin is None: a.skin = kit.link(bpy.data.objects.new(f"{s.name} hand skin {k}", me), a.hand); a.nails = kit.link(bpy.data.objects.new(f"{s.name} nails {k}", mn), a.hand)
            else:
                for o, m in ((a.skin, me), (a.nails, mn)): x = o.data; o.data = m; bpy.data.meshes.remove(x)

    def press(s, k, eye, fwd, depth):
        """hand k against a sheet of glass that stands `depth` in front of the lens at `eye` (fwd = where the lens looks): what would go through is squashed flat, and pale"""
        a = s.arm[k]; co, _, _, _, nail, _ = hand_mesh(getattr(s.c, "hand_" + k)["pose"], a.sx); fwd = np.array(fwd, float); Rw = rot(0, 0, s.c.turn); W = Rw @ np.array(a.hand.rotation_quaternion.to_matrix()); o = np.array(s.c.root) + Rw @ np.array(a.hand.location); out = 0.
        for ob, p in ((a.skin, co), (a.nails, nail)):
            q = p @ W.T + o; d = (q - np.array(eye)) @ fwd; over = np.maximum(depth - d, 0); m = over > 0
            if m.any(): side = q - q[m].mean(0); side -= np.outer(side @ fwd, fwd); q = q + fwd * over[:, None] + side * (np.minimum(over, .012) * 9)[:, None]
            L.setv(ob, (q - o) @ W); out = max(out, float(over.max()))
            if ob is a.skin: L.attr(ob.data, "press", ss(.0045, .0, d - depth) if m.any() else d * 0)
        return out

    def pose_leg(s, k):
        g = s.leg[k]; f = getattr(s.c, "foot_" + k)
        if not s.new("leg" + k, f): return
        sx = g.sx; hip = np.array([.092 * sx, .0, .555]); an = np.array(f[:3], float); Rf = rot(0, 0, f[3]); g.foot.location = an; g.foot.rotation_euler = (0, 0, math.radians(f[3])); kn, st = s.ik(hip, an + (0, .012, .055), .43, .41, np.array([sx * .16, -1., .55])); end = an + np.array([0, .010, .015]); P, L_, le = s.limb(hip, kn, end, s.ln, .12); inn = (hip + end) / 2 - kn; inn /= np.linalg.norm(inn); T, N, B_ = L.frames(P, inn); th = np.linspace(0, TAU, s.lc); t = L_ / L_[-1]; r0 = np.interp(t, [0, .1, .3, .48, .55, .75, .95, 1], [.100, .112, .104, .083, .078, .070, .064, .066]); dl = (L_ - le)[:, None]; ci = np.cos(th)[None]
        w = .010 * np.exp(-(dl / .07) ** 2) * np.sin(dl * 130 + np.sin(th)[None] * 1.4) * ss(-.4, .9, ci) + .006 * np.exp(-((dl + .28) / .10) ** 2) * np.sin(dl * 75 + 2 * np.sin(th + sx)[None]) + .0075 * ss(.80, .97, t)[:, None] * np.sin(dl * 165 + 1.8 * np.cos(th + 1)[None]); q = np.stack([np.repeat(dl, s.lc, 1).ravel(), np.tile(np.cos(th), s.ln) * .09, np.tile(np.sin(th), s.ln) * .09], 1); w += .0055 * wob(q, 10, 40 + sx, 3).reshape(s.ln, s.lc); w += .004 * np.exp(-((((th + (0)) % TAU - math.pi)) / .10) ** 2)[None] * ss(.1, .3, t)[:, None]
        co = P[:, None] + (r0[:, None] + w)[..., None] * (np.cos(th)[None, :, None] * N[:, None] + np.sin(th)[None, :, None] * B_[:, None]); L.setv(g.leg, co); L.attr(g.leg.data, "uvk", np.stack([np.tile(th * .08, s.ln), np.repeat(L_, s.lc), np.zeros(s.ln * s.lc)], 1))

def build(name="Bob", mats=None, fuzz=1.0): return Bob(name, mats, fuzz)
