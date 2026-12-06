"""Horse gallop rig v2: designed outlines, a smooth body arc and an IK-driven transverse gallop.

Each leg is solved so its hoof sits on the ground when planted; swing legs are given
hoof targets in the air. Leg motion comes from periodic tracks (12 keyframes per stride)
so neighbouring drawings always agree; the far legs run a fraction of a drawing ahead.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from paint import Grid, Mask, closed_spline, mask_sdf, spline

W, H = 1920, 1080
GROUND = 938.0
CX = 960.0
HOOF_R = 20.0
LA_F, LB_F, LC, LP = 90.0, 160.0, 110.0, 60.0      # front: upper arm, forearm, cannon, pastern
LA_H, LB_H = 150.0, 170.0                          # hind: thigh, gaskin

NAMES = ['hind support', 'hind push', 'leap', 'reach', 'lead lands', 'fore support', 'gather',
         'hind reach', 'suspension', 'hind lands', 'hind stance', 'drive']

TRACKS = dict(
    cy=[432, 436, 438, 434, 428, 436, 442, 438, 424, 428, 424, 428],
    pitch=[6, 7, 6, 3, -1, -4, -5, -3, 0, 4, 6, 7],
    arch=[-4, -6, -8, -6, -2, 4, 10, 14, 16, 10, 2, -2],
    neck=[34, 36, 36, 33, 30, 28, 29, 32, 34, 34, 34, 35],
    head=[30, 28, 28, 30, 36, 38, 36, 32, 28, 26, 28, 30],
    tail=[200, 204, 208, 204, 196, 190, 190, 196, 204, 202, 198, 198],
    hind_dx=[-80, -150, -215, -290, -320, -290, -190, -40, 90, 130, 60, -10],
    hind_h=[0, 0, 8, 45, 95, 140, 155, 115, 85, 0, 0, 0],
    hind_cannon=[-18, -30, -42, -70, -100, -110, -80, -30, 0, 5, 0, -8],
    hind_pastern=[22, 5, -25, -70, -120, -140, -110, -40, 10, 30, 30, 28],
    fore_dx=[70, 150, 195, 185, 120, 60, 0, -80, -170, -190, -150, -50],
    fore_h=[110, 80, 50, 20, 0, 0, 0, 0, 100, 170, 170, 130],
    fore_cannon=[-10, 15, 30, 35, 35, 12, -4, -22, -70, -95, -90, -50],
    fore_pastern=[-20, 10, 35, 45, 45, 32, 28, 10, -90, -120, -115, -70],
)


def track(key, phase):
    v = np.asarray(TRACKS[key], float)
    return float(CubicSpline(np.arange(13.0), np.concatenate([v, v[:1]]), bc_type='periodic')(phase % 12.0))


def rot(v, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])


def dirv(deg_from_down):
    a = np.deg2rad(deg_from_down)
    return np.array([np.sin(a), np.cos(a)])


def ik2(root, target, l1, l2, bend):
    d = target - root
    dist = float(np.hypot(d[0], d[1]))
    dc = min(max(dist, abs(l1 - l2) + 1e-3), l1 + l2 - 1e-3)
    base = np.arctan2(d[1], d[0])
    cosa = (l1 * l1 + dc * dc - l2 * l2) / (2 * l1 * dc)
    ang = base + bend * np.arccos(np.clip(cosa, -1, 1))
    joint = root + l1 * np.array([np.cos(ang), np.sin(ang)])
    end = root + d / max(dist, 1e-6) * dc
    return joint, end


def leg(root, dx, h, cannon, pastern, la, lb, bend):
    planted = h <= 10
    hoof = np.array([root[0] + dx, GROUND - HOOF_R - h])
    fet = hoof - LP * dirv(pastern)
    j2 = fet - LC * dirv(cannon)
    j1, j2 = ik2(root, j2, la, lb, bend)
    fet = j2 + LC * dirv(cannon)
    hoof = fet + LP * dirv(pastern)
    return np.array([root, j1, j2, fet, hoof]), pastern, planted


# outlines in local frames (x forward, y down)
TORSO = [(200, -100), (110, -90), (0, -86), (-100, -92), (-180, -106), (-236, -86), (-262, -30), (-258, 40),
         (-214, 104), (-150, 122), (-70, 100), (20, 100), (110, 122), (190, 124), (246, 70), (262, -10), (236, -70)]
NECK_CREST = [(-78, -36), (-30, -62), (40, -66), (110, -56), (190, -40), (246, -26)]
NECK_THROAT = [(258, 20), (200, 40), (120, 62), (40, 88), (-30, 100), (-70, 116)]
HEAD = [(-36, -26), (10, -40), (60, -44), (120, -36), (180, -24), (222, -12), (240, 6), (232, 26), (204, 36),
        (160, 34), (110, 54), (60, 64), (10, 52), (-30, 24)]
HOOF = [(-26, -14), (22, -14), (30, 20), (-30, 20)]


def solve(k):
    cy = track('cy', k); pitch = track('pitch', k); arch = track('arch', k)
    C = np.array([CX, cy])

    def bp(p):
        x, y = p
        return C + rot((x, y - arch * 1.5 * max(0.0, 1 - (x / 230.0) ** 2)), pitch)

    torso = [bp(p) for p in TORSO]
    S = bp((170, 96))
    Hp = bp((-170, 40))
    HN, hp_, hnp = leg(Hp, track('hind_dx', k), track('hind_h', k), track('hind_cannon', k), track('hind_pastern', k), LA_H, LB_H, -1)
    HF, hf_, hfp = leg(Hp + rot((-12, -8), pitch), track('hind_dx', k + 0.7), track('hind_h', k + 0.7), track('hind_cannon', k + 0.7), track('hind_pastern', k + 0.7), LA_H, LB_H, -1)
    FN, fp_, fnp = leg(S, track('fore_dx', k), track('fore_h', k), track('fore_cannon', k), track('fore_pastern', k), LA_F, LB_F, +1)
    FF, ff_, ffp = leg(S + rot((-14, -8), pitch), track('fore_dx', k + 1.0), track('fore_h', k + 1.0), track('fore_cannon', k + 1.0), track('fore_pastern', k + 1.0), LA_F, LB_F, +1)
    # neck and head
    na = np.deg2rad(track('neck', k))
    nd = np.array([np.cos(na), -np.sin(na)])
    nup = np.array([-np.sin(na), -np.cos(na)])
    nb = bp((226, -60))
    def np_(p):
        return nb + nd * p[0] - nup * p[1]
    neck = [np_(p) for p in NECK_CREST] + [np_(p) for p in NECK_THROAT]
    poll = np_((250, -4))
    ha = np.deg2rad(track('head', k))
    hd = np.array([np.cos(ha), np.sin(ha)])
    hn = np.array([-np.sin(ha), np.cos(ha)])
    def hp(p):
        return poll + hd * p[0] + hn * p[1]
    head = [hp(p) for p in HEAD]
    ears = [(hp((0, -36)), hp((34, -40)), hp((12, -94))), (hp((-22, -30)), hp((8, -38)), hp((-12, -86)))]
    eye = hp((88, -10))
    muzzle = hp((238, 8))
    # mane: locks off the crest, blown back
    crest = closed_spline([np_(p) for p in NECK_CREST], 4)
    locks = []
    for i, t in enumerate(np.linspace(0.06, 0.99, 14)):
        base = crest[int(t * (len(crest) - 1))]
        wind = np.array([-0.94, -0.34 + 0.07 * np.sin(i * 1.9)])
        wind = wind / np.hypot(*wind)
        ln = 104 + 36 * np.sin(i * 1.7 + 0.5)
        locks.append((base + nup * 8, base + wind * ln * 0.36 + nup * 20, base + wind * ln * 0.72 + nup * 14, base + wind * ln - nup * 2))
    forelock = (hp((8, -40)), hp((44, -52)), hp((74, -40)))
    # tail: strands off the dock
    a0 = track('tail', k)
    dock = bp((-238, -82))
    strands = []
    for i, off in enumerate((-10, -6, -3, 0, 3, 6, 10)):
        pts = [dock]
        for L, da, dr in ((120, off, 0), (140, off * 1.2 - 10, -10), (130, off * 1.4 - 24, -24), (90, off * 1.6 - 40, -40)):
            pts.append(pts[-1] + L * np.array([np.cos(np.deg2rad(a0 + da + dr)), -np.sin(np.deg2rad(a0 + da + dr))]))
        strands.append(pts)
    return dict(C=C, croup=bp((-200, -100)), withers=bp((200, -100)), S=S, Hp=Hp, FN=FN, FF=FF, HN=HN, HF=HF,
                head_c=hp((60, 0)), tail=strands[3], arch=arch,
                pastern=dict(FN=fp_, FF=ff_, HN=hp_, HF=hf_), planted=dict(FN=fnp, FF=ffp, HN=hnp, HF=hfp), torso=torso, neck=neck, head=head, ears=ears,
                locks=locks, forelock=forelock, strands=strands, nb=nb, nd=nd, nup=nup, poll=poll, hd=hd, hn=hn,
                muzzle=muzzle, eye=eye, pitch=pitch, c=[bp((x, -92)) for x in np.linspace(-200, 200, 9)])


def draw_leg(m, j, pastern, planted, front):
    if front:
        m.chain(j[:2], [70, 46]); m.chain(j[1:3], [46, 27]); m.circle(j[2], 29)
        m.chain(j[2:4], [24, 19]); m.circle(j[3], 24); m.chain(j[3:5], [19, 21])
    else:
        m.chain(j[:2], [112, 58]); m.chain(j[1:3], [56, 27]); m.circle(j[2], 30)
        m.chain(j[2:4], [24, 19]); m.circle(j[3], 24); m.chain(j[3:5], [19, 21])
    m.poly([j[4] + rot(p, 0.0 if planted else pastern - 30.0) for p in HOOF])


def fields(g, pose):
    k = pose['k'] if isinstance(pose, dict) else float(pose)
    s = g.s
    sk = solve(k)
    m_torso = Mask(s, W, H).poly(closed_spline(sk['torso'], 6))
    m_neck = Mask(s, W, H).poly(closed_spline(sk['neck'], 6))
    m_head = Mask(s, W, H).poly(closed_spline(sk['head'], 6))
    for e in sk['ears']:
        m_head.poly(e).circle(e[0], 6).circle(e[1], 6)
    m_mane = Mask(s, W, H)
    for lk in sk['locks']:
        m_mane.chain(lk, [17, 14, 9, 2])
    m_mane.chain(sk['forelock'], [13, 9, 3])
    m_tail = Mask(s, W, H)
    for st in sk['strands']:
        m_tail.chain(st, [14, 19, 16, 9, 2])
    m_near = Mask(s, W, H)
    draw_leg(m_near, sk['FN'], sk['pastern']['FN'], sk['planted']['FN'], True)
    draw_leg(m_near, sk['HN'], sk['pastern']['HN'], sk['planted']['HN'], False)
    m_far = Mask(s, W, H)
    draw_leg(m_far, sk['FF'], sk['pastern']['FF'], sk['planted']['FF'], True)
    draw_leg(m_far, sk['HF'], sk['pastern']['HF'], sk['planted']['HF'], False)
    torso = mask_sdf(m_torso.arr(), s, 60); neck = mask_sdf(m_neck.arr(), s, 60); head = mask_sdf(m_head.arr(), s, 60)
    mane = mask_sdf(m_mane.arr(), s, 60); tail = mask_sdf(m_tail.arr(), s, 60)
    near = mask_sdf(m_near.arr(), s, 60); far = mask_sdf(m_far.arr(), s, 60)
    d_main = np.minimum.reduce([torso, neck, head, mane, tail, near])
    union = m_torso.arr() | m_neck.arr() | m_head.arr() | m_mane.arr() | m_tail.arr() | m_near.arr() | m_far.arr()
    d = mask_sdf(union, s)
    return dict(d=d, d_main=d_main, d_far=far, torso=torso, neck=neck, head=head, mane=mane, tail=tail,
                near=near, far=far, sk=sk, eye=sk['eye'])


POSES = [dict(name=NAMES[k], k=float(k), air=(442.0 - track('cy', float(k))) * 2.0) for k in range(12)]
