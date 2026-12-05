"""Cat run-cycle rig: 12 gallop poses -> signed-distance fields.

Screen coords, y down. The cat faces +x. All lengths in pixels at 1080x750.
"""
import os
import numpy as np

W, H = 1080, 750
GROUND = 566.0
CX = 560.0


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
    alpha = np.arccos(np.clip(cosa, -1, 1))
    ang = base + bend * alpha
    joint = root + l1 * np.array([np.cos(ang), np.sin(ang)])
    end = root + d / max(dist, 1e-6) * dc
    return joint, end


L_F1, L_F2, L_FP = 72.0, 78.0, 30.0
L_H1, L_H2, L_HM, L_HP = 80.0, 84.0, 52.0, 24.0
PAW_R = 11.0


def solve_front(joint, wrist_rel, paw_ang):
    if wrist_rel[1] is None:
        wrist = np.array([joint[0] + wrist_rel[0], GROUND - PAW_R])
    else:
        wrist = joint + np.array(wrist_rel, float)
    elbow, wrist = ik2(joint, wrist, L_F1, L_F2, +1)
    toe = wrist + L_FP * dirv(paw_ang)
    return np.array([joint, elbow, wrist, toe])


def solve_hind(joint, toe_rel, meta_ang, paw_ang):
    if toe_rel[1] is None:
        toe = np.array([joint[0] + toe_rel[0], GROUND - PAW_R])
    else:
        toe = joint + np.array(toe_rel, float)
    hock = toe - L_HM * dirv(meta_ang)
    knee, hock = ik2(joint, hock, L_H1, L_H2, -1)
    tip = toe + L_HP * dirv(paw_ang)
    return np.array([joint, knee, hock, toe, tip])


def P(**k):
    return k


# 12 drawings of one gallop stride. tail = 5 absolute segment angles
# (180 = straight back, 90 = up). FN/FF = (wrist offset from shoulder joint, paw angle)
# HN/HF = (toe offset from hip joint, metatarsus angle, paw angle). Angles from straight
# down, positive forward. dy=None plants the paw on the ground.
POSES = [
    P(name='extend', cy=344, pitch=0, arch=4, neck=(48, -50), tail=[172, 176, 186, 176, 150],
      FN=((142, 12), 84), FF=((128, 26), 78), HN=((-208, 26), -84, -92), HF=((-194, 38), -80, -88)),
    P(name='reach', cy=352, pitch=-1, arch=3, neck=(48, -50), tail=[178, 184, 190, 180, 150],
      FN=((136, 36), 64), FF=((120, 50), 58), HN=((-198, 40), -74, -84), HF=((-184, 50), -70, -80)),
    P(name='descend', cy=366, pitch=-5, arch=6, neck=(54, -48), tail=[164, 160, 156, 146, 120],
      FN=((104, 92), 36), FF=((86, 104), 30), HN=((-128, 66), -46, -52), HF=((-112, 78), -42, -48)),
    P(name='land', cy=384, pitch=-11, arch=9, neck=(56, -46), tail=[150, 148, 144, 132, 104],
      FN=((16, None), 90), FF=((96, 70), 46), HN=((-84, 30), -96, -108), HF=((-68, 44), -92, -104)),
    P(name='swing', cy=394, pitch=-7, arch=13, neck=(56, -48), tail=[158, 160, 156, 144, 112],
      FN=((20, None), 90), FF=((70, None), 90), HN=((10, None), -16, 90), HF=((-18, None), -20, 90)),
    P(name='gather', cy=392, pitch=0, arch=17, neck=(48, -50), tail=[140, 142, 138, 126, 98],
      FN=((2, None), 90), FF=((30, None), 90), HN=((-4, None), -6, 90), HF=((-28, None), -10, 90)),
    P(name='bunch', cy=378, pitch=2, arch=25, neck=(54, -48), tail=[126, 128, 126, 116, 92],
      FN=((30, 100), 40), FF=((46, 96), 40), HN=((14, 104), 14, 62), HF=((-6, 106), 10, 62)),
    P(name='lift', cy=388, pitch=8, arch=13, neck=(46, -50), tail=[136, 136, 132, 120, 96],
      FN=((54, 72), 20), FF=((70, 62), 20), HN=((-6, None), -4, 90), HF=((-28, None), -8, 90)),
    P(name='push', cy=384, pitch=14, arch=9, neck=(46, -50), tail=[146, 144, 138, 126, 104],
      FN=((70, 40), -12), FF=((86, 28), -12), HN=((-34, None), -24, 70), HF=((-52, None), -28, 66)),
    P(name='drive', cy=376, pitch=20, arch=5, neck=(46, -52), tail=[170, 172, 170, 158, 128],
      FN=((112, 6), 30), FF=((122, -6), 30), HN=((-104, None), -52, 38), HF=((-90, None), -48, 34)),
    P(name='flight', cy=360, pitch=16, arch=3, neck=(46, -52), tail=[166, 168, 166, 154, 130],
      FN=((134, 22), 60), FF=((120, 36), 55), HN=((-176, 58), -66, -62), HF=((-160, 70), -62, -58)),
    P(name='stretch', cy=346, pitch=6, arch=2, neck=(48, -50), tail=[174, 178, 184, 174, 146],
      FN=((144, 8), 84), FF=((130, 22), 78), HN=((-210, 16), -84, -92), HF=((-196, 30), -80, -88)),
]


def solve(pose):
    C = np.array([CX, pose['cy']], float)
    u = rot((1, 0), pose['pitch'])
    n = rot((0, -1), pose['pitch'])
    L = 208.0
    hip = C - u * L / 2
    sho = C + u * L / 2
    ctrl = C + n * pose['arch'] * 2

    def bez(t):
        return (1 - t) ** 2 * hip + 2 * t * (1 - t) * ctrl + t ** 2 * sho

    spine = [bez(t) for t in np.linspace(0, 1, 9)]
    hd = sho + rot(pose['neck'], pose['pitch'] * 0.6)
    tilt = pose['pitch'] * 0.25 + pose.get('tilt', 0)
    f_joint = sho + rot((8, 30), pose['pitch'])
    h_joint = hip + rot((-4, 24), pose['pitch'])
    FN = solve_front(f_joint, *pose['FN'])
    FF = solve_front(f_joint, *pose['FF'])
    HN = solve_hind(h_joint, *pose['HN'])
    HF = solve_hind(h_joint, *pose['HF'])
    tbase = hip + rot((-34, -22), pose['pitch'])
    tail = [tbase]
    seg = 52.0
    for a in pose['tail']:
        tail.append(tail[-1] + seg * np.array([np.cos(np.deg2rad(a)), -np.sin(np.deg2rad(a))]))
    return dict(C=C, hip=hip, sho=sho, spine=spine, hd=hd, tilt=tilt, f_joint=f_joint, h_joint=h_joint,
                FN=FN, FF=FF, HN=HN, HF=HF, tail=np.array(tail), bez=bez)


# ---------------------------------------------------------------- SDF helpers
class Grid:
    def __init__(self, s, x0=0, x1=W, y0=0, y1=H):
        self.s = s
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1
        xs = (np.arange(int(round(x0 * s)), int(round(x1 * s)), dtype=np.float32) + 0.5) / s
        ys = (np.arange(int(round(y0 * s)), int(round(y1 * s)), dtype=np.float32) + 0.5) / s
        self.X, self.Y = np.meshgrid(xs, ys)


def sd_circle(g, c, r):
    return np.hypot(g.X - np.float32(c[0]), g.Y - np.float32(c[1])) - np.float32(r)


def sd_capsule(g, a, b, ra, rb):
    ax, ay = np.float32(a[0]), np.float32(a[1])
    bx, by = np.float32(b[0]), np.float32(b[1])
    bax, bay = bx - ax, by - ay
    pax, pay = g.X - ax, g.Y - ay
    h = np.clip((pax * bax + pay * bay) / (bax * bax + bay * bay + 1e-9), 0, 1)
    return np.hypot(pax - bax * h, pay - bay * h) - (ra + (rb - ra) * h)


def sd_tri(g, p0, p1, p2):
    p0 = np.asarray(p0, np.float32); p1 = np.asarray(p1, np.float32); p2 = np.asarray(p2, np.float32)
    e0, e1, e2 = p1 - p0, p2 - p1, p0 - p2
    v0x, v0y = g.X - p0[0], g.Y - p0[1]
    v1x, v1y = g.X - p1[0], g.Y - p1[1]
    v2x, v2y = g.X - p2[0], g.Y - p2[1]
    pq0 = np.clip((v0x * e0[0] + v0y * e0[1]) / (e0 @ e0), 0, 1)
    pq1 = np.clip((v1x * e1[0] + v1y * e1[1]) / (e1 @ e1), 0, 1)
    pq2 = np.clip((v2x * e2[0] + v2y * e2[1]) / (e2 @ e2), 0, 1)
    d0 = (v0x - e0[0] * pq0) ** 2 + (v0y - e0[1] * pq0) ** 2
    d1 = (v1x - e1[0] * pq1) ** 2 + (v1y - e1[1] * pq1) ** 2
    d2 = (v2x - e2[0] * pq2) ** 2 + (v2y - e2[1] * pq2) ** 2
    d = np.sqrt(np.minimum(np.minimum(d0, d1), d2))
    s = np.sign(e0[0] * e2[1] - e0[1] * e2[0])
    c0 = s * (v0x * e0[1] - v0y * e0[0])
    c1 = s * (v1x * e1[1] - v1y * e1[0])
    c2 = s * (v2x * e2[1] - v2y * e2[0])
    inside = (c0 > 0) & (c1 > 0) & (c2 > 0)
    return np.where(inside, -d, d)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def union(ds, k):
    out = ds[0]
    for d in ds[1:]:
        out = smin(out, d, k)
    return out


def cat_fields(g, pose):
    sk = solve(pose)
    bez = sk['bez']
    # torso: circles along the spine
    ts = [0.0, 0.16, 0.34, 0.52, 0.70, 0.86, 1.0]
    rs = [56, 56, 52, 49, 52, 55, 58]
    torso = union([sd_circle(g, bez(t), r) for t, r in zip(ts, rs)], 18)
    # neck
    hd = sk['hd']
    hrot = lambda v: rot(v, sk['tilt'])
    neck = sd_capsule(g, sk['sho'] + rot((12, -18), pose['pitch']), hd + hrot((-16, 14)), 48, 42)
    # head
    skull = sd_circle(g, hd, 52)
    muzzle = sd_capsule(g, hd + hrot((8, 16)), hd + hrot((21, 24)), 29, 23)
    head = smin(skull, muzzle, 12)
    ear_n = sd_tri(g, hd + hrot((-30, -40)), hd + hrot((36, -46)), hd + hrot((10, -88)))
    ear_f = sd_tri(g, hd + hrot((-58, -28)), hd + hrot((-12, -44)), hd + hrot((-42, -80)))
    ears = np.minimum(ear_n, ear_f) - 4.0
    head = smin(head, ears, 5)
    # tail
    tp = sk['tail']
    tr = np.linspace(18, 11, len(tp))
    tail = union([sd_capsule(g, tp[i], tp[i + 1], tr[i], tr[i + 1]) for i in range(len(tp) - 1)], 4)

    def front_leg(j):
        return union([sd_capsule(g, j[0], j[1], 34, 22), sd_capsule(g, j[1], j[2], 20, 14),
                      sd_capsule(g, j[2], j[3], 14, 12.5)], 5)

    def hind_leg(j):
        return union([sd_capsule(g, j[0], j[1], 42, 26), sd_capsule(g, j[1], j[2], 24, 14),
                      sd_capsule(g, j[2], j[3], 14, 12.5), sd_capsule(g, j[3], j[4], 12.5, 11.5)], 5)

    near = union([front_leg(sk['FN']), hind_leg(sk['HN'])], 4)
    far = union([front_leg(sk['FF']), hind_leg(sk['HF'])], 4)
    main = union([torso, neck, head, tail, near], 13)
    far_s = smin(far, torso, 9)
    d_all = np.minimum(main, far_s)
    eye = hd + hrot((26, -3))
    nose = hd + hrot((48, 21))
    return dict(d_all=d_all, d_main=main, d_far=far_s, d_torso=torso, d_head=head, d_tail=tail,
                d_near=near, sk=sk, eye=eye, nose=nose)


if __name__ == '__main__':
    from PIL import Image, ImageDraw
    s = 1
    cols, tw, th = 4, 540, 375
    sheet = Image.new('RGB', (cols * tw, 3 * th), (250, 243, 220))
    dr = ImageDraw.Draw(sheet)
    for k, pose in enumerate(POSES):
        g = Grid(s)
        f = cat_fields(g, pose)
        a = np.clip(0.5 - f['d_all'], 0, 1)[..., None]
        img = (np.array([250, 243, 220]) * (1 - a) + np.array([40, 40, 48]) * a).astype(np.uint8)
        im = Image.fromarray(img).resize((tw, th), Image.LANCZOS)
        x, y = (k % cols) * tw, (k // cols) * th
        sheet.paste(im, (x, y))
        d2 = ImageDraw.Draw(sheet)
        d2.rectangle([x, y, x + 170, y + 16], fill=(0, 0, 0))
        d2.text((x + 4, y + 2), 'slot %d  %s' % (k, pose['name']), fill=(255, 255, 0))
        for key, col in (('FN', (255, 60, 60)), ('FF', (255, 160, 60)), ('HN', (60, 120, 255)), ('HF', (60, 220, 255))):
            for p in f['sk'][key]:
                px, py = x + p[0] / 2, y + p[1] / 2
                d2.ellipse([px - 2, py - 2, px + 2, py + 2], fill=col)
        for p in f['sk']['tail']:
            px, py = x + p[0] / 2, y + p[1] / 2
            d2.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(40, 200, 80))
    sheet.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'silhouettes.jpg'), quality=92)
    print('ok', sheet.size)
