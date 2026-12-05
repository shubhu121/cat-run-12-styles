"""Twelve illustration styles, one per drawing of the run cycle.

Each renderer gets the canvas (float RGB, 0..1, supersampled), the pixel grid g,
the cat's signed-distance fields f, the pose, and a seeded rng.
"""
import numpy as np
from scipy.spatial import cKDTree
from rig import W, H, rot, sd_circle, sd_capsule, sd_tri, smin
from paint import (smoothstep, cov, band, over, vnoise, fbm, blur, spline, sd_ellipse, stroke, dots)

BG = np.array([250, 243, 220], np.float32) / 255
SHADOW = (0.56, 0.56, 0.58)


def shadow(img, g, pose, seed=5):
    lift = float(np.clip((392 - pose['cy']) / 50, 0, 1))
    k = 1 - 0.14 * lift
    cx = 578
    pts1 = spline([(cx - 205 * k, 579), (cx - 70, 576), (cx + 70, 577), (cx + 205 * k, 574)], 40)
    stroke(img, g, pts1, 14, SHADOW, alpha=0.96 - 0.14 * lift, taper=(0.08, 0.18), dry=0.28, seed=seed, streak=2.0)
    pts2 = spline([(cx - 135 * k, 590), (cx + 10, 588), (cx + 155 * k, 591)], 30)
    stroke(img, g, pts2, 5.5, SHADOW, alpha=0.9 - 0.14 * lift, taper=(0.2, 0.3), dry=0.3, seed=seed + 1, streak=1.5)


def eye(img, g, f, color, r=5.0, pupil=None):
    s = g.s
    e = f['eye']
    over(img, color, cov(sd_ellipse(g, e, r * 1.25, r * 0.85, -8), s))
    if pupil is not None:
        over(img, pupil, cov(sd_ellipse(g, e + np.array([0.8, 0.0]), r * 0.55, r * 0.72, -8), s))


def shading(f, s, sig=10):
    d = f['d_all']
    gy = np.gradient(d, axis=0) * s
    under = smoothstep(0.05, 0.9, blur(gy, sig, s))
    top = smoothstep(0.05, 0.9, blur(-gy, sig, s))
    return under, top


def blob(g, circles, k):
    d = None
    for c in circles:
        dd = sd_circle(g, (c[0], c[1]), c[2])
        d = dd if d is None else smin(d, dd, k)
    return d


# ------------------------------------------------------------------ 0 paper-cut dusk
def style_papercut(img, g, f, pose, rng):
    s = g.s
    top = blob(g, [(-60, 150, 210), (110, 30, 190), (300, -50, 200), (480, -130, 170)], 70)
    bot = blob(g, [(1150, 560, 250), (900, 690, 210), (700, 770, 170), (540, 830, 130)], 70)
    bot_back = blob(g, [(1190, 610, 290), (950, 740, 240), (750, 815, 200), (590, 875, 160)], 70)
    over(img, (0.52, 0.52, 0.55), cov(bot_back, s))
    over(img, (0.16, 0.16, 0.18), cov(top, s))
    over(img, (0.16, 0.16, 0.18), cov(bot, s))
    for dd in (top, bot):
        gy = np.gradient(dd, axis=0) * s; gx = np.gradient(dd, axis=1) * s
        facing = np.clip(-(gy * 0.8 + gx * 0.6), 0, 1)
        over(img, (0.34, 0.34, 0.38), band(dd, -3.5, 0, s) * facing)
    shadow(img, g, pose)
    d = f['d_all']; sk = f['sk']
    inside = cov(d, s)
    under, topm = shading(f, s, 9)
    far_only = cov(f['d_far'], s) * (1 - cov(f['d_main'], s))
    over(img, (0.13, 0.16, 0.43), inside)
    over(img, (0.06, 0.07, 0.22), inside * under * 0.9)
    over(img, (0.08, 0.10, 0.28), far_only)
    over(img, (0.38, 0.44, 0.82), band(d, -7, 0, s) * topm * 0.9)
    sh = sk['sho']
    pts = spline([sh + (-6, -34), sh + (-46, -40), sh + (-92, -30), sh + (-120, -14)], 30)
    stroke(img, g, pts, 13, (0.93, 0.95, 1.0), alpha=0.92, taper=(0.3, 0.35), dry=0.25, seed=3, clip=inside)
    eye(img, g, f, (0.93, 0.95, 1.0), r=5.5)
    return img


# ------------------------------------------------------------------ 1 marker pop
def style_marker(img, g, f, pose, rng):
    s = g.s
    coral = (0.92, 0.40, 0.33)
    for i, (x, y, L, ph) in enumerate([(350, 190, 96, 0.0), (890, 150, 112, 1.3), (330, 505, 86, 2.1), (910, 440, 92, 0.7)]):
        t = np.linspace(0, 1, 40)
        pts = np.stack([x + (t - 0.5) * L, y + 13 * np.sin(t * 2 * np.pi * 1.6 + ph) - 12 * (t - 0.5)], 1)
        stroke(img, g, pts, 11, coral, alpha=0.92, taper=(0.25, 0.3), dry=0.5, seed=20 + i, streak=2.4)
    shadow(img, g, pose)
    d = f['d_all']; sk = f['sk']; inside = cov(d, s)
    far_only = cov(f['d_far'], s) * (1 - cov(f['d_main'], s))
    over(img, (1.0, 0.80, 0.20), inside)
    over(img, (0.97, 0.68, 0.14), far_only)
    for t_, r_, ox, oy in [(0.12, 30, -6, 10), (0.34, 34, 4, 6), (0.56, 30, -4, 12), (0.78, 32, 6, 4), (0.96, 26, 0, 10)]:
        c = sk['bez'](t_) + np.array([ox, oy])
        a = np.exp(-(np.hypot(g.X - c[0], g.Y - c[1]) / r_) ** 2) * 0.55 * inside
        over(img, (0.99, 0.56, 0.12), a)
    tp = sk['tail']
    stroke(img, g, spline(tp[:4], 30), 8, (1.0, 0.96, 0.80), alpha=0.95, taper=(0.1, 0.5), clip=inside, seed=31)
    sp = np.array(sk['spine'])
    stroke(img, g, spline(sp[2:7] + np.array([0, -20.0]), 30), 9, (1.0, 0.95, 0.74), alpha=0.8, taper=(0.4, 0.4), clip=inside, seed=32)
    wob = (fbm(img.shape[:2], 22 * s, 2, rng) - 0.5) * 3.0
    over(img, (0.90, 0.36, 0.10), band(d + wob, -2.6, 2.6, s))
    eye(img, g, f, (0.90, 0.36, 0.10), r=5.5)
    return img


# ------------------------------------------------------------------ 2 botanical ink
def style_botanical(img, g, f, pose, rng):
    s = g.s
    ink = (0.29, 0.36, 0.30)
    blades = [
        [(-25, 770), (55, 520), (15, 260), (95, -30)],
        [(75, 770), (115, 520), (160, 300), (135, -30)],
        [(-85, 560), (5, 400), (95, 230), (145, 60)],
        [(145, 770), (95, 610), (160, 450), (140, 280)],
        [(1050, 770), (970, 520), (1010, 260), (930, -30)],
        [(950, 770), (910, 520), (865, 300), (890, -30)],
        [(1110, 560), (1020, 400), (930, 230), (880, 60)],
        [(880, 770), (930, 610), (865, 450), (885, 280)],
    ]
    for i, b in enumerate(blades):
        for j, off in enumerate((-9, 0, 10)):
            bb = [(p[0] + off * (0.6 + 0.4 * k), p[1]) for k, p in enumerate(b)]
            stroke(img, g, spline(bb, 70), 13 - 3 * j, ink, alpha=0.78, taper=(0.02, 0.8), dry=0.6, seed=50 + 3 * i + j, streak=1.6, wobble=1.6)
    for i, t in enumerate([[(-40, 705), (30, 660), (110, 700)], [(10, 730), (80, 695), (160, 735)],
                           [(950, 705), (1010, 665), (1090, 705)], [(900, 735), (960, 700), (1040, 740)]]):
        stroke(img, g, spline(t, 30), 12, ink, alpha=0.8, taper=(0.3, 0.3), dry=0.6, seed=60 + i, streak=1.6)
    shadow(img, g, pose)
    d = f['d_all']; inside = cov(d, s)
    far_only = cov(f['d_far'], s) * (1 - cov(f['d_main'], s))
    over(img, (0.50, 0.86, 0.44), inside)
    over(img, (0.40, 0.76, 0.36), far_only)
    dark = (0.09, 0.31, 0.17)
    darkf = np.asarray(dark, np.float32)
    for gy_ in np.arange(170, 620, 25):
        for gx_ in np.arange(140, 960, 25):
            x = gx_ + rng.uniform(-7, 7); y = gy_ + rng.uniform(-7, 7)
            if d[int(y * s), int(x * s)] > -7:
                continue
            ph = rng.uniform(0, 360); L = rng.uniform(9, 13)
            for k in range(3):
                ang = np.deg2rad(ph + 120 * k)
                dx, dy = np.cos(ang), np.sin(ang)
                cx_, cy_ = x + dx * L * 0.55, y + dy * L * 0.55
                R = int((L + 3) * s)
                x0 = max(0, int(cx_ * s) - R); x1 = min(img.shape[1], int(cx_ * s) + R)
                y0 = max(0, int(cy_ * s) - R); y1 = min(img.shape[0], int(cy_ * s) + R)
                if x1 <= x0 or y1 <= y0:
                    continue
                X = (np.arange(x0, x1) + 0.5) / s - cx_; Y = (np.arange(y0, y1) + 0.5) / s - cy_
                u = X[None, :] * dx + Y[:, None] * dy; v = -X[None, :] * dy + Y[:, None] * dx
                k0 = np.hypot(u / (L * 0.55), v / (L * 0.24))
                a = np.clip(0.5 - (k0 - 1) * L * 0.24 * s, 0, 1)
                sub = img[y0:y1, x0:x1]
                sub += (darkf - sub) * a[..., None]
    wob = (fbm(img.shape[:2], 20 * s, 2, rng) - 0.5) * 2.4
    over(img, dark, band(d + wob, -2.4, 2.4, s))
    eye(img, g, f, dark, r=5.5, pupil=(0.95, 1.0, 0.9))
    return img


# ------------------------------------------------------------------ 3 x-ray
def style_xray(img, g, f, pose, rng):
    s = g.s
    ink = (0.25, 0.25, 0.26)
    C = f['sk']['C']
    ticks = [(-345, -140, 200), (-265, 30, 185), (-185, 160, 150), (185, -175, 235), (300, -40, 195), (285, 115, 150), (60, -215, 250)]
    for i, (dx, dy, ang) in enumerate(ticks):
        p = C + np.array([dx, dy])
        dv = np.array([np.cos(np.deg2rad(ang)), -np.sin(np.deg2rad(ang))])
        L = 48 + 12 * (i % 3)
        stroke(img, g, np.stack([p - dv * L / 2, p + dv * L / 2]), 4.5, ink, alpha=0.9, taper=(0.3, 0.3), dry=0.3, seed=40 + i)
    shadow(img, g, pose)
    d = f['d_all']; sk = f['sk']; inside = cov(d, s)
    black = (0.05, 0.05, 0.06)
    over(img, black, inside)
    bone = (0.98, 0.94, 0.76)
    up = rot((0, -1), pose['pitch'])
    sp = np.array(sk['spine']) + up * 22
    stroke(img, g, spline(sp, 40), 7, bone, alpha=1, taper=(0.04, 0.04), clip=inside)
    spts = spline(sp, 60)
    for i in range(2, len(spts) - 2, 4):
        tng = spts[i + 1] - spts[i - 1]; tng = tng / np.hypot(*tng)
        nrm = np.array([-tng[1], tng[0]])
        stroke(img, g, np.stack([spts[i] - nrm * 7, spts[i] + nrm * 7]), 4.5, bone, alpha=1, taper=(0.1, 0.1), clip=inside)
    for u in np.linspace(0.40, 0.93, 7):
        p = sk['bez'](u) + up * 16
        k = 0.72 + 0.5 * (u - 0.40) / 0.53
        b = p + rot((-10, 26), pose['pitch']) * k
        c = p + rot((-26, 52), pose['pitch']) * k
        stroke(img, g, spline([p, b, c], 16), 5, bone, alpha=1, taper=(0.1, 0.35), clip=inside)
    over(img, bone, cov(sd_ellipse(g, sk['hip'] + rot((2, 8), pose['pitch']), 27, 15, -28 + pose['pitch']), s) * inside)
    over(img, black, cov(sd_circle(g, sk['hip'] + rot((0, 10), pose['pitch']), 6.5), s) * inside)
    over(img, bone, cov(sd_ellipse(g, sk['sho'] + rot((-4, 2), pose['pitch']), 24, 12, 38 + pose['pitch']), s) * inside)
    hd = sk['hd']
    over(img, bone, cov(sd_circle(g, hd + (-3, -1), 34), s) * inside)
    over(img, bone, cov(sd_capsule(g, hd + (2, 30), hd + (32, 31), 9, 7), s) * inside)
    over(img, black, cov(sd_circle(g, f['eye'] + (-2, 0), 11.5), s) * inside)
    over(img, black, cov(sd_ellipse(g, hd + (30, 15), 8, 5, 20), s) * inside)
    for key, wdt, al in (('FN', 7.5, 1.0), ('FF', 5.5, 0.75), ('HN', 7.5, 1.0), ('HF', 5.5, 0.75)):
        j = sk[key]
        for a, b in zip(j[:-1], j[1:]):
            stroke(img, g, np.stack([a, b]), wdt, bone, alpha=al, taper=(0.05, 0.05), clip=inside)
        for p in j[1:-1]:
            over(img, bone, cov(sd_circle(g, p, wdt * 0.85), s) * inside * al)
    tp = sk['tail']
    for i in range(len(tp) - 1):
        for t0 in (0.08, 0.54):
            a = tp[i] + (tp[i + 1] - tp[i]) * t0
            b = tp[i] + (tp[i + 1] - tp[i]) * (t0 + 0.36)
            stroke(img, g, np.stack([a, b]), 7.5, bone, alpha=1, taper=(0.12, 0.12), clip=inside)
    far_only = cov(f['d_far'], s) * (1 - cov(f['d_main'], s))
    over(img, black, far_only * 0.4)
    return img


# ------------------------------------------------------------------ 4 pixel sprite
def style_pixel(img, g, f, pose, rng):
    s = g.s
    blk = 6
    k = blk * s
    d = f['d_all'][::k, ::k]; dm = f['d_main'][::k, ::k]; df = f['d_far'][::k, ::k]
    hh, ww = d.shape
    mask = d < 0
    dil = mask.copy()
    dil[1:] |= mask[:-1]; dil[:-1] |= mask[1:]; dil[:, 1:] |= mask[:, :-1]; dil[:, :-1] |= mask[:, 1:]
    outline = dil & ~mask
    rows = np.arange(hh)[:, None]
    top = np.where(mask, rows, hh).min(axis=0, keepdims=True)
    bot = np.where(mask, rows, -1).max(axis=0, keepdims=True)
    tt = (rows - top) / np.maximum(bot - top, 1)
    yy, xx = np.mgrid[0:hh, 0:ww]
    cell = np.empty((hh, ww, 3), np.float32); cell[:] = BG
    for r_ in range(96, 99):
        for c_ in range(60, 131):
            if r_ == 98 and (c_ < 72 or c_ > 120):
                continue
            if r_ == 97 or (c_ + r_) % 2 == 0:
                cell[r_, c_] = (0.58, 0.58, 0.60)

    def plus(cx_, cy_, col):
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            cell[cy_ + dy, cx_ + dx] = col
    for cx_, cy_ in ((40, 34), (150, 26), (163, 96), (20, 92)):
        plus(cx_, cy_, (0.98, 0.62, 0.20))
    for c0, r0, ln in ((12, 44, 7), (7, 58, 5), (15, 72, 6)):
        cell[r0, c0:c0 + ln] = (0.98, 0.62, 0.20)
    body = (0.97, 0.60, 0.20); light = (1.0, 0.84, 0.50); stripe = (0.80, 0.36, 0.12)
    far = (0.86, 0.46, 0.14); ol = (0.17, 0.12, 0.24)
    cell[mask] = body
    cell[mask & (tt > 0.62) & (-d > 5)] = light
    cell[mask & (((xx + yy // 2) % 7) < 2) & (tt < 0.5) & (-d > 4)] = stripe
    cell[mask & (df < 0) & (dm > 0)] = far
    cell[outline] = ol
    e = f['eye']; er, ec = int(e[1] / blk), int(e[0] / blk)
    cell[er - 1:er + 1, ec - 1:ec + 1] = ol
    cell[er - 1, ec - 1] = (1, 1, 1)
    n = f['nose']; cell[int(n[1] / blk), int(n[0] / blk)] = (0.95, 0.45, 0.50)
    img[:] = np.repeat(np.repeat(cell, k, axis=0), k, axis=1)
    return img


# ------------------------------------------------------------------ 5 bauhaus
def style_bauhaus(img, g, f, pose, rng):
    s = g.s
    navy = (0.15, 0.17, 0.42); per = (0.52, 0.55, 0.93); light = (0.80, 0.82, 1.0)
    over(img, navy, cov(sd_circle(g, (0, 0), 235), s))
    over(img, navy, cov(sd_circle(g, (1015, 585), 125), s))
    over(img, navy, cov(sd_circle(g, (140, 770), 150), s))
    over(img, navy, cov(np.abs(sd_circle(g, (935, 150), 62)) - 7, s))
    shadow(img, g, pose)
    d = f['d_all']; sk = f['sk']; inside = cov(d, s)
    far_only = cov(f['d_far'], s) * (1 - cov(f['d_main'], s))
    over(img, per, inside)
    over(img, (0.42, 0.45, 0.84), far_only)

    def shape(dd, col):
        over(img, col, cov(dd, s) * inside)
    hip, sho, hd = sk['hip'], sk['sho'], sk['hd']
    shape(sd_circle(g, hip + (4, 6), 40), navy)
    shape(sd_circle(g, hip + (4, 6), 15), per)
    shape(sd_tri(g, sho + (-42, -40), sho + (30, -30), sho + (-8, 36)), navy)
    shape(sd_capsule(g, hip + (60, 32), sho + (-48, 32), 9, 9), navy)
    shape(sd_circle(g, hd + (-6, -6), 30), navy)
    shape(sd_circle(g, hd + (10, 6), 19), light)
    tp = sk['tail']
    for i in range(1, len(tp)):
        dv = tp[i] - tp[i - 1]; dv = dv / np.hypot(*dv)
        nrm = np.array([-dv[1], dv[0]])
        for off in (-13, 13):
            q = tp[i] + dv * off
            shape(sd_capsule(g, q - nrm * 30, q + nrm * 30, 4.5, 4.5), navy)
    for key in ('FN', 'HN'):
        j = sk[key]
        for a, b in ((j[1], j[2]), (j[2], j[3])):
            for t_ in (0.35, 0.7):
                q = a + (b - a) * t_
                dv = (b - a) / np.hypot(*(b - a)); nrm = np.array([-dv[1], dv[0]])
                shape(sd_capsule(g, q - nrm * 24, q + nrm * 24, 4, 4), navy)
    over(img, navy, band(d, -3, 3.5, s))
    over(img, light, band(d, -9.5, -7, s) * inside)
    eye(img, g, f, navy, r=5.0)
    return img


# ------------------------------------------------------------------ 6 soft pastel
def style_pastel(img, g, f, pose, rng):
    s = g.s
    orange = (0.97, 0.68, 0.38)
    cloud = [(520, 70), (760, 40), (960, 150), (1010, 360), (960, 560), (760, 660), (480, 640), (220, 690), (60, 600)]
    stroke(img, g, spline(cloud, 120), 74, orange, alpha=0.46, taper=(0.3, 0.25), soft=30, dry=0.4, seed=61, streak=3.0)
    cloud2 = [(700, 110), (900, 190), (930, 380), (880, 540)]
    stroke(img, g, spline(cloud2, 80), 46, (0.99, 0.76, 0.48), alpha=0.38, taper=(0.3, 0.3), soft=26, dry=0.35, seed=62, streak=3.0)
    shadow(img, g, pose)
    d = f['d_all']; sk = f['sk']
    inside = np.clip(0.5 - d * s * 0.45, 0, 1)
    under, topm = shading(f, s, 12)
    far_only = cov(f['d_far'], s) * (1 - cov(f['d_main'], s))
    over(img, (0.91, 0.73, 0.40), inside)
    over(img, (0.74, 0.52, 0.22), inside * under * 0.85)
    over(img, (0.98, 0.88, 0.62), inside * topm * 0.8)
    for t_, r_, ox, oy in [(0.3, 26, 0, 26), (0.55, 30, 6, 24), (0.8, 24, -4, 28)]:
        c = sk['bez'](t_) + np.array([ox, oy])
        a = np.exp(-(np.hypot(g.X - c[0], g.Y - c[1]) / r_) ** 2) * 0.42 * inside
        over(img, (0.60, 0.40, 0.17), a)
    over(img, (0.70, 0.48, 0.20), far_only * 0.8)
    over(img, (0.80, 0.56, 0.24), band(d, -5, 0, s) * 0.55)
    eye(img, g, f, (0.45, 0.28, 0.10), r=5.0)
    return img


# ------------------------------------------------------------------ 7 point-lines
def style_points(img, g, f, pose, rng):
    s = g.s
    d = f['d_all']
    c0 = np.array([0.20, 0.22, 0.62]); c1 = np.array([0.52, 0.26, 0.78]); c2 = np.array([0.94, 0.40, 0.42])

    def ramp(x):
        t = np.clip((np.asarray(x) - 250) / 560, 0, 1)
        return np.where(t[..., None] < 0.5, c0 + (c1 - c0) * (t[..., None] * 2), c1 + (c2 - c1) * (t[..., None] * 2 - 1))
    n = 170
    xs = rng.uniform(20, W - 20, n); ys = rng.uniform(20, H - 20, n)
    keep = d[(ys * s).astype(int), (xs * s).astype(int)] > 70
    dots(img, s, xs[keep], ys[keep], rng.uniform(1.1, 2.2, int(keep.sum())), ramp(xs[keep]), alpha=0.55)
    shadow(img, g, pose)
    over(img, (0.42, 0.30, 0.70), cov(d, s) * 0.07)
    gx_, gy_ = np.meshgrid(np.arange(150, 920, 8), np.arange(170, 610, 8))
    px = gx_.ravel() + rng.uniform(-4, 4, gx_.size); py = gy_.ravel() + rng.uniform(-4, 4, gy_.size)
    dd = d[(py * s).astype(int), (px * s).astype(int)]
    m = dd < -3
    px, py = px[m], py[m]
    gx2, gy2 = np.meshgrid(np.arange(150, 920, 5), np.arange(170, 610, 5))
    qx = gx2.ravel() + rng.uniform(-2, 2, gx2.size); qy = gy2.ravel() + rng.uniform(-2, 2, gy2.size)
    qd = d[(qy * s).astype(int), (qx * s).astype(int)]
    m2 = np.abs(qd) < 1.6
    qx, qy = qx[m2], qy[m2]
    P = np.stack([px, py], 1)
    tree = cKDTree(P)
    dist, idx = tree.query(P, k=3)
    edges = set()
    for i in range(len(px)):
        for jj in (1, 2):
            j = int(idx[i, jj])
            if dist[i, jj] < 22:
                edges.add((min(i, j), max(i, j)))
    line = (0.26, 0.24, 0.62)
    for i, j in edges:
        stroke(img, g, np.array([P[i], P[j]]), 1.4, line, alpha=0.5, taper=(0.02, 0.02))
    dots(img, s, px, py, np.full(len(px), 2.5), ramp(px))
    dots(img, s, qx, qy, np.full(len(qx), 2.0), ramp(qx))
    sk = f['sk']
    jn = [sk['hip'], sk['sho'], sk['hd'], sk['FN'][1], sk['FN'][2], sk['HN'][1], sk['HN'][2], sk['HN'][3], sk['tail'][-1]]
    jn = np.array(jn)
    dots(img, s, jn[:, 0], jn[:, 1], np.full(len(jn), 4.2), (0.94, 0.40, 0.42))
    return img


# ------------------------------------------------------------------ 8 stipple night
def style_stipple(img, g, f, pose, rng):
    s = g.s
    d = f['d_all']
    field = fbm(img.shape[:2], 150 * s, 3, rng)
    n = 26000
    xs = rng.uniform(0, W, n); ys = rng.uniform(0, H, n)
    dens = field[(ys * s).astype(int), (xs * s).astype(int)]
    keep = (rng.random(n) < smoothstep(0.46, 0.70, dens) * 0.55) & (d[(ys * s).astype(int), (xs * s).astype(int)] > 36)
    dots(img, s, xs[keep], ys[keep], rng.uniform(0.9, 2.4, int(keep.sum())), (0.36, 0.13, 0.44), alpha=0.85)
    shadow(img, g, pose)
    t = np.clip((g.Y - (pose['cy'] - 70)) / 150, 0, 1)
    top = np.array([0.60, 0.18, 0.66], np.float32); bot = np.array([0.20, 0.04, 0.30], np.float32)
    col = top + (bot - top) * t[..., None]
    inside = np.clip(0.5 - d * s * 0.7, 0, 1)
    under, topm = shading(f, s, 8)
    over(img, col, inside)
    over(img, (0.82, 0.38, 0.86), inside * topm * 0.7)
    n2 = 9000
    x2 = rng.uniform(150, 920, n2); y2 = rng.uniform(170, 610, n2)
    i2 = (y2 * s).astype(int); j2 = (x2 * s).astype(int)
    und = under[i2, j2]
    keep2 = (d[i2, j2] < -1.5) & (rng.random(n2) < und ** 1.3 * 0.85 + 0.04)
    dots(img, s, x2[keep2], y2[keep2], rng.uniform(0.8, 1.8, int(keep2.sum())), (0.05, 0.02, 0.08), alpha=0.92)
    keep3 = (d[i2, j2] < -6) & (rng.random(n2) < 0.012)
    dots(img, s, x2[keep3], y2[keep3], rng.uniform(0.8, 1.3, int(keep3.sum())), (0.96, 0.82, 1.0), alpha=0.9)
    eye(img, g, f, (0.96, 0.82, 1.0), r=5.0)
    return img


# ------------------------------------------------------------------ 9 neon
def style_neon(img, g, f, pose, rng):
    s = g.s
    teal = (0.52, 0.84, 0.78)
    birds = [(250, 190, 20, 1.7), (420, 110, -10, 1.4), (890, 150, 25, 1.6), (975, 340, -15, 1.4),
             (150, 400, 10, 1.6), (300, 620, 20, 1.4), (870, 630, -20, 1.6), (640, 78, 5, 1.3)]
    for i, (x, y, ang, sc) in enumerate(birds):
        T = lambda p: np.array([x, y]) + rot(p, ang) * sc
        body = sd_ellipse(g, T((3, 3)), 15 * sc, 6.5 * sc, -ang)
        wl = sd_tri(g, T((-13, 1)), T((2, -4)), T((-42, -20)))
        wr = sd_tri(g, T((2, -4)), T((16, 1)), T((42, -20)))
        bd = smin(body, smin(wl, wr, 3), 4) - 1.5 * sc
        over(img, teal, cov(bd, s) * 0.92)
    shadow(img, g, pose)
    d = f['d_all']; inside = cov(d, s)
    dp = np.clip(d, 0, None)
    over(img, (0.22, 0.88, 0.80), np.exp(-dp / 26) * 0.38)
    over(img, (0.25, 0.92, 0.82), np.exp(-dp / 7) * 0.85)
    over(img, (0.03, 0.17, 0.19), inside)
    n = 520
    x2 = rng.uniform(150, 920, n); y2 = rng.uniform(170, 610, n)
    hatch = (0.10, 0.52, 0.50)
    for i in range(n):
        if d[int(y2[i] * s), int(x2[i] * s)] > -5:
            continue
        a = np.deg2rad(rng.normal(58, 16)); L = rng.uniform(9, 17)
        dv = np.array([np.cos(a), np.sin(a)]) * L
        p = np.array([x2[i], y2[i]])
        stroke(img, g, np.stack([p - dv, p + dv]), 2.3, hatch, alpha=0.9, taper=(0.2, 0.2), clip=inside)
    over(img, (0.42, 1.0, 0.92), band(d, -2.6, 2.6, s))
    over(img, (0.92, 1.0, 0.98), band(d, -0.9, 0.9, s))
    eye(img, g, f, (0.92, 1.0, 0.98), r=5.0)
    return img


# ------------------------------------------------------------------ 10 topo
def style_topo(img, g, f, pose, rng):
    s = g.s
    strokes = [([(-40, 250), (220, 200), (480, 240), (760, 150), (1120, 180)], 70, (0.99, 0.82, 0.91)),
               ([(-40, 640), (260, 600), (560, 660), (840, 590), (1120, 640)], 80, (0.95, 0.82, 0.97)),
               ([(700, -20), (860, 120), (1000, 330), (1120, 420)], 50, (0.99, 0.84, 0.90))]
    for i, (pts, w, col) in enumerate(strokes):
        stroke(img, g, spline(pts, 120), w, col, alpha=0.78, taper=(0.2, 0.25), dry=0.3, soft=6, seed=100 + i, streak=3.0)
    shadow(img, g, pose)
    d = f['d_all']; inside = cov(d, s)
    over(img, (0.89, 0.22, 0.58), inside)
    fv = fbm(img.shape[:2], 130 * s, 3, rng) * 13.0
    fr = fv - np.floor(fv) - 0.5
    gyf = np.gradient(fv, axis=0) * s; gxf = np.gradient(fv, axis=1) * s
    dist = np.abs(fr) / (np.hypot(gxf, gyf) + 1e-6)
    over(img, (1.0, 0.88, 0.94), np.clip(0.5 - (dist - 1.3) * s, 0, 1) * inside)
    over(img, (1.0, 0.62, 0.84), np.exp(-np.clip(d, 0, None) / 8) * 0.55)
    over(img, (1.0, 0.70, 0.86), band(d, -3, 3, s))
    eye(img, g, f, (1.0, 0.92, 0.96), r=5.0)
    return img


# ------------------------------------------------------------------ 11 halftone
def style_halftone(img, g, f, pose, rng):
    s = g.s
    ink = (0.09, 0.09, 0.11)
    lines = [(60, 250, 150), (30, 300, 110), (90, 350, 170), (50, 420, 120), (120, 470, 140),
             (880, 230, 150), (930, 290, 120), (860, 350, 170), (940, 420, 110), (890, 480, 140),
             (300, 150, 130), (640, 130, 150), (420, 650, 120), (700, 660, 140)]
    for i, (x, y, L) in enumerate(lines):
        stroke(img, g, np.array([(x - L / 2, y), (x + L / 2, y)]), 5.5, ink, alpha=0.95, taper=(0.45, 0.08), seed=110 + i)
    shadow(img, g, pose)
    d = f['d_all']; inside = cov(d, s)
    under, topm = shading(f, s, 7)
    far_only = cov(f['d_far'], s) * (1 - cov(f['d_main'], s))
    over(img, (0.94, 0.27, 0.23), inside)
    over(img, (0.78, 0.16, 0.16), far_only)
    ca, sa = np.cos(np.pi / 4), np.sin(np.pi / 4)
    u = (g.X * ca + g.Y * sa) / 9.5; v = (-g.X * sa + g.Y * ca) / 9.5
    dist = np.hypot(u - np.floor(u) - 0.5, v - np.floor(v) - 0.5) * 9.5
    over(img, ink, np.clip(0.5 - (dist - 4.7 * under) * s, 0, 1) * inside)
    over(img, (1, 1, 1), band(d, -11, -4, s) * topm * 0.95)
    over(img, ink, band(d, -3.5, 4, s))
    eye(img, g, f, (1, 1, 1), r=5.5, pupil=ink)
    return img


STYLES = [
    ('paper-cut dusk', style_papercut),
    ('marker pop', style_marker),
    ('botanical ink', style_botanical),
    ('x-ray', style_xray),
    ('pixel sprite', style_pixel),
    ('bauhaus', style_bauhaus),
    ('soft pastel', style_pastel),
    ('point-lines', style_points),
    ('stipple night', style_stipple),
    ('neon', style_neon),
    ('topo', style_topo),
    ('halftone', style_halftone),
]
