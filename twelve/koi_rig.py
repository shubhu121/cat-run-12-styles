"""Koi rig: 12 drawings of one tail beat, seen from above, as signed-distance fields.

The body centreline carries a travelling wave (small at the head, large at the tail).
Markings (red patches, black spots) live in body coordinates (s along the spine,
n across it) so the same fish appears in every drawing and every style.
"""
import numpy as np
from paint import Grid, sd_circle, sd_capsule, smin, union, smoothstep

W, H = 1920, 1080
CX, CY = 1650.0, 540.0          # snout position
L = 900.0
S_KEYS = [0.0, 0.05, 0.14, 0.28, 0.5, 0.75, 0.92, 1.0]
R_KEYS = [46, 62, 74, 80, 74, 56, 34, 26]


def amp(s):
    return 6 + 76 * np.asarray(s) ** 1.8


def radius(s):
    return np.interp(s, S_KEYS, R_KEYS)


def rotv(v, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def centerline(t, n=46):
    s = np.linspace(0, 1, n)
    x = CX - s * L
    y = CY + amp(s) * np.sin(2 * np.pi * (t - 1.25 * s))
    return s, np.stack([x, y], 1)


def solve(t):
    s, c = centerline(t)
    d = np.gradient(c, axis=0)
    tg = d / np.hypot(d[:, 0], d[:, 1])[:, None]
    nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
    r = radius(s)
    T = c[-1]; dT = tg[-1]
    sp = 0.85 + 0.25 * np.sin(2 * np.pi * t + 0.6)

    def lobe(sgn):
        a1 = sgn * 30 * sp; a2 = sgn * 46 * sp
        p1 = T + 120 * rotv(dT, a1); p2 = p1 + 150 * rotv(dT, a2); p3 = p2 + 110 * rotv(dT, a2 * 1.15)
        return [T, p1, p2, p3]

    def fin(si, side, ln, ang, flap):
        base = c[si] + nr[si] * r[si] * 0.8 * side
        a = side * (ang + flap)
        p1 = base + ln * 0.50 * rotv(tg[si], a)
        p2 = p1 + ln * 0.42 * rotv(tg[si], a * 1.25)
        return [base, p1, p2]

    fl = 12 * np.sin(2 * np.pi * (t + 0.2))
    return dict(s=s, c=c, tg=tg, nr=nr, r=r, up=lobe(1), dn=lobe(-1),
                pc=(fin(11, 1, 170, 58, fl), fin(11, -1, 170, 58, -fl)),
                pv=(fin(25, 1, 86, 50, -fl * 0.6), fin(25, -1, 86, 50, fl * 0.6)),
                eyes=[c[3] + nr[3] * r[3] * 0.70, c[3] - nr[3] * r[3] * 0.70], t=t)


def chain(g, pts, radii):
    return union([sd_capsule(g, pts[i], pts[i + 1], radii[i], radii[i + 1]) for i in range(len(pts) - 1)], 10)


def fields(g, pose):
    t = pose['t'] if isinstance(pose, dict) else float(pose)
    sk = solve(t)
    c, r = sk['c'], sk['r']
    body = union([sd_capsule(g, c[i], c[i + 1], r[i], r[i + 1]) for i in range(len(c) - 1)], 6)
    body = smin(body, sd_circle(g, c[2], r[2]), 8)
    tail = union([chain(g, sk['up'], [26, 46, 44, 14]), chain(g, sk['dn'], [26, 46, 44, 14])], 6)
    fins = union([chain(g, f, [30, 50, 22]) for f in sk['pc']] + [chain(g, f, [18, 26, 12]) for f in sk['pv']], 8)
    d = union([body, tail, fins], 10)
    s = np.clip((CX - g.X) / L, 0, 1)
    yc = CY + amp(s) * np.sin(2 * np.pi * (t - 1.25 * s))
    n = np.clip((g.Y - yc) / radius(s), -1, 1)

    def pat(seed, cols, rows):
        rng = np.random.default_rng(seed)
        grid = rng.random((rows + 2, cols + 2)).astype(np.float32)
        u = s * cols; v = (n * 0.5 + 0.5) * rows
        i0 = np.floor(u).astype(int); j0 = np.floor(v).astype(int)
        fu = u - i0; fv = v - j0
        fu = fu * fu * (3 - 2 * fu); fv = fv * fv * (3 - 2 * fv)
        return (grid[j0, i0] * (1 - fu) + grid[j0, i0 + 1] * fu) * (1 - fv) + (grid[j0 + 1, i0] * (1 - fu) + grid[j0 + 1, i0 + 1] * fu) * fv

    red = smoothstep(0.47, 0.51, pat(7, 5, 2))
    black = smoothstep(0.70, 0.74, pat(21, 9, 3))
    return dict(d=d, d_main=d, body=body, tail=tail, fins=fins, red=red, black=black, s=s, n=n, sk=sk, eyes=sk['eyes'])


POSES = [dict(name='beat %02d' % k, t=k / 12.0) for k in range(12)]
