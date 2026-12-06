"""Horse gallop: twelve art-history styles, one per drawing."""
import numpy as np
from scipy.spatial import Delaunay
from paint import (smoothstep, cov, band, over, mix, sd_circle, sd_capsule, sd_ellipse, sd_polygon, smin, union,
                   poly_fill, vnoise, fbm, blur, spline, stroke, dots, dabs, hatch, halftone, lowpoly_layer,
                   shading)
from horse_rig import W, H, CX, GROUND, rot


def eye(img, g, e, color, r=7.0, pupil=None):
    s = g.s
    over(img, color, cov(sd_ellipse(g, e, r * 1.3, r * 0.9, -8), s))
    if pupil is not None:
        over(img, pupil, cov(sd_ellipse(g, e + np.array([1.0, 0.0]), r * 0.6, r * 0.75, -8), s))


def ground_shadow(img, g, pose, color=(0.36, 0.33, 0.30), alpha=0.30):
    lift = pose['air'] / 60.0
    d = sd_ellipse(g, (CX - 40, GROUND + 18), 440 * (1 - 0.15 * lift), 15 * (1 - 0.2 * lift))
    n = fbm(img.shape[:2], 40 * g.s, 2, np.random.default_rng(7))
    over(img, color, cov(d + (n - 0.5) * 6, g.s) * (alpha * (1 - 0.35 * lift)))


def masks(g, f):
    s = g.s
    d = f['d']
    inside = cov(d, s)
    far_only = cov(f['d_far'], s) * (1 - cov(f['d_main'], s))
    und, tp = shading(d, s, 14)
    return d, inside, far_only, und, tp


def bbox(d, s):
    ys, xs = np.where(d < 0)
    return xs.min() / s, ys.min() / s, xs.max() / s, ys.max() / s


# ------------------------------------------------------------------ 0 cave painting
def s_cave(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    n1 = fbm(img.shape[:2], 240 * s, 4, rng); n2 = fbm(img.shape[:2], 28 * s, 3, rng)
    wall = mix((0.72, 0.64, 0.50), (0.88, 0.80, 0.66), n1) * (0.90 + 0.2 * n2)[..., None]
    cr = np.abs(fbm(img.shape[:2], 170 * s, 4, rng) - 0.5)
    wall = wall * (1 - 0.4 * np.clip(1 - cr / 0.005, 0, 1))[..., None]
    vg = np.clip(1 - 0.30 * (((g.X - 960) / 1150) ** 2 + ((g.Y - 540) / 660) ** 2), 0.55, 1)
    img[:] = wall * vg[..., None]
    ground_shadow(img, g, pose, (0.30, 0.24, 0.18), 0.25)
    pig = fbm(img.shape[:2], 70 * s, 3, rng)
    over(img, (0.62, 0.28, 0.13), inside * (0.50 + 0.45 * pig))
    over(img, (0.34, 0.14, 0.08), inside * und * 0.65)
    over(img, (0.84, 0.56, 0.30), inside * tp * 0.45)
    over(img, (0.30, 0.13, 0.08), far_only * 0.7)
    char = (0.09, 0.07, 0.06)
    over(img, char, cov(f['mane'], s) * 0.92)
    over(img, char, cov(f['tail'], s) * 0.92)
    wob = (fbm(img.shape[:2], 38 * s, 3, rng) - 0.5) * 10
    grain = fbm(img.shape[:2], 3.5 * s, 2, rng)
    over(img, char, band(d + wob, -5.5, 5.5, s) * (0.62 + 0.38 * grain))
    eye(img, g, f['eye'], char, r=8)
    return img


# ------------------------------------------------------------------ 1 Egyptian tomb painting
def s_egypt(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    sk = f['sk']
    n = fbm(img.shape[:2], 110 * s, 3, rng)
    img[:] = mix((0.89, 0.83, 0.68), (0.95, 0.90, 0.77), n)
    lapis = (0.15, 0.29, 0.52); gold = (0.86, 0.63, 0.20); red = (0.74, 0.20, 0.13); black = (0.08, 0.06, 0.05)
    over(img, gold, cov(sd_circle(g, (1700, 175), 108), s))
    over(img, red, cov(sd_circle(g, (1700, 175), 86), s))
    over(img, lapis, band(g.Y - 40, -7, 7, s))
    over(img, gold, band(g.Y - 60, -4, 4, s))
    for i, col in enumerate((lapis, gold, red)):
        over(img, col, band(g.Y - (1004 + i * 24), -12, 12, s))
    over(img, black, band(g.Y - (GROUND + 26), -5, 5, s))
    ground_shadow(img, g, pose, (0.30, 0.22, 0.14), 0.22)
    over(img, (0.63, 0.27, 0.14), inside)
    over(img, (0.50, 0.20, 0.11), far_only)
    over(img, black, cov(f['mane'], s) * 0.95)
    over(img, black, cov(f['tail'], s) * 0.95)
    for key in ('FN', 'FF', 'HN', 'HF'):
        over(img, black, cov(sd_circle(g, sk[key][4] + np.array([4.0, 2.0]), 28), s) * 0.95)
    a = sk['nb'] + (sk['poll'] - sk['nb']) * 0.22
    over(img, gold, cov(sd_capsule(g, a + sk['nup'] * 100, a - sk['nup'] * 100, 12, 12), s) * inside)
    over(img, black, band(d, -3.5, 3.5, s))
    eye(img, g, f['eye'], (0.96, 0.94, 0.88), r=9, pupil=black)
    return img


# ------------------------------------------------------------------ 2 Greek black-figure
def greek_key(img, g, y0, color, unit=46, width=5):
    for k in range(-1, int(W / unit) + 2):
        x = k * unit
        p = np.array([(x, y0 + unit), (x, y0), (x + unit * 0.75, y0), (x + unit * 0.75, y0 + unit * 0.66),
                      (x + unit * 0.25, y0 + unit * 0.66), (x + unit * 0.25, y0 + unit * 0.33), (x + unit * 0.5, y0 + unit * 0.33)])
        stroke(img, g, p, width, color, taper=(0.001, 0.001))
    over(img, color, band(g.Y - (y0 + unit), -width / 2, width / 2, g.s))
    over(img, color, band(g.Y - (y0 - 18), -width / 2, width / 2, g.s))


def s_greek(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    sk = f['sk']
    n = fbm(img.shape[:2], 140 * s, 3, rng)
    img[:] = mix((0.79, 0.41, 0.19), (0.86, 0.48, 0.25), n)
    black = (0.08, 0.06, 0.05); terra = (0.84, 0.46, 0.23)
    greek_key(img, g, 64, black)
    greek_key(img, g, H - 150, black)
    over(img, black, band(g.Y - (GROUND + 24), -5, 5, s))
    ground_shadow(img, g, pose, (0.25, 0.12, 0.05), 0.22)
    over(img, black, inside)
    for key in ('FN', 'FF', 'HN', 'HF'):
        j = sk[key]
        for a, b in zip(j[:-1], j[1:]):
            stroke(img, g, np.array([a, b]), 3.6, terra, alpha=0.95, taper=(0.25, 0.25), clip=inside)
    stroke(img, g, spline([sk['nb'] + sk['nup'] * 24, sk['nb'] + (sk['poll'] - sk['nb']) * 0.5 + sk['nup'] * 12, sk['poll'] + sk['nup'] * 4], 20),
           3.6, terra, alpha=0.95, taper=(0.2, 0.2), clip=inside)
    for i, t in enumerate(np.linspace(0.15, 0.95, 9)):
        base = sk['nb'] + (sk['poll'] - sk['nb']) * t + sk['nup'] * (88 - 44 * t)
        stroke(img, g, np.array([base, base + np.array([-0.95, -0.30 + 0.04 * i]) * 62]), 3.2, terra, alpha=0.9, taper=(0.1, 0.3), clip=inside)
    tp_ = sk['tail']
    for off in (-0.5, 0.0, 0.5):
        stroke(img, g, spline(tp_ + np.array([0, off * 32.0]), 30), 3.2, terra, alpha=0.9, taper=(0.1, 0.2), clip=inside)
    stroke(img, g, spline([sk['croup'] + np.array([40, -78]), sk['C'] + np.array([0, -92]), sk['withers'] + np.array([-40, -70])], 30), 3.6, terra, alpha=0.9, taper=(0.2, 0.2), clip=inside)
    over(img, terra, cov(sd_circle(g, f['eye'], 10), s))
    over(img, black, cov(sd_circle(g, f['eye'], 4.5), s))
    return img


# ------------------------------------------------------------------ 3 medieval illumination
def s_medieval(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    sk = f['sk']
    n = fbm(img.shape[:2], 50 * s, 4, rng)
    img[:] = mix((0.80, 0.62, 0.20), (0.93, 0.78, 0.36), n)
    img *= (0.94 + 0.08 * (0.5 + 0.5 * np.sin((g.X + g.Y) / 90.0)))[..., None]
    edge = np.minimum(np.minimum(g.X, W - g.X), np.minimum(g.Y, H - g.Y))
    over(img, (0.62, 0.12, 0.12), band(edge, 24, 66, s))
    over(img, (0.14, 0.20, 0.50), band(edge, 36, 54, s))
    dots(img, s, np.arange(45, W, 60), np.full(len(np.arange(45, W, 60)), 45.0), np.full(len(np.arange(45, W, 60)), 5.0), (0.96, 0.92, 0.80))
    dots(img, s, np.arange(45, W, 60), np.full(len(np.arange(45, W, 60)), float(H - 45)), np.full(len(np.arange(45, W, 60)), 5.0), (0.96, 0.92, 0.80))
    dots(img, s, np.full(len(np.arange(45, H, 60)), 45.0), np.arange(45, H, 60), np.full(len(np.arange(45, H, 60)), 5.0), (0.96, 0.92, 0.80))
    dots(img, s, np.full(len(np.arange(45, H, 60)), float(W - 45)), np.arange(45, H, 60), np.full(len(np.arange(45, H, 60)), 5.0), (0.96, 0.92, 0.80))
    ground_shadow(img, g, pose, (0.30, 0.20, 0.06), 0.28)
    over(img, (0.15, 0.22, 0.60), inside)
    over(img, (0.08, 0.11, 0.36), inside * und * 0.8)
    over(img, (0.42, 0.55, 0.88), inside * tp * 0.7)
    over(img, (0.10, 0.15, 0.44), far_only)
    # caparison: a draped cloth in the body frame with a scalloped hem, clipped to the horse
    def bp(p):
        return sk['C'] + rot((p[0], p[1] - 1.5 * sk.get('arch', 0.0) * max(0.0, 1 - (p[0] / 230.0) ** 2)), sk['pitch'])
    hem_pts = [(-246 + i * 82.0, 96 + 10 * np.cos(i * 0.9)) for i in range(7)]
    scallop = []
    for i in range(6):
        a, b = hem_pts[i], hem_pts[i + 1]
        mid = (a[0] + b[0]) / 2
        scallop += [a, (a[0] * 0.75 + b[0] * 0.25, a[1] + 26), (mid, a[1] + 40), (a[0] * 0.25 + b[0] * 0.75, a[1] + 26)]
    cloth = [bp((206, -112)), bp((120, -96)), bp((0, -92)), bp((-120, -100)), bp((-206, -116)), bp((-262, -70)), bp((-268, 10))]
    cloth += [bp(p) for p in scallop] + [bp((250, 120)), bp((272, 30)), bp((250, -70))]
    sd = sd_polygon(g, cloth)
    region = cov(sd, s) * inside
    over(img, (0.70, 0.14, 0.14), region)
    over(img, (0.50, 0.08, 0.10), region * und * 0.55)
    du = np.hypot((g.X % 52) - 26, (g.Y % 52) - 26)
    over(img, (0.95, 0.80, 0.36), np.clip(0.5 - (du - 8) * s, 0, 1) * region)
    over(img, (0.95, 0.80, 0.36), band(sd, -12, -5, s) * inside)
    over(img, (0.14, 0.20, 0.50), band(sd, -4, 0, s) * inside)
    pale = (0.96, 0.88, 0.62)
    over(img, pale, cov(f['mane'], s) * 0.95)
    over(img, pale, cov(f['tail'], s) * 0.95)
    for key in ('FN', 'FF', 'HN', 'HF'):
        j = sk[key]
        stroke(img, g, np.array([j[2], j[4]]), 46, (0.96, 0.94, 0.88), taper=(0.02, 0.02), clip=inside)
    wob = (fbm(img.shape[:2], 30 * s, 2, rng) - 0.5) * 3
    over(img, (0.18, 0.10, 0.06), band(d + wob, -3, 3, s))
    stroke(img, g, spline([sk['croup'] + np.array([30, -80]), sk['C'] + np.array([0, -88]), sk['withers'] + np.array([-30, -74])], 30), 5, (0.98, 0.96, 0.90), alpha=0.85, taper=(0.3, 0.3), clip=inside)
    eye(img, g, f['eye'], (0.98, 0.96, 0.90), r=8, pupil=(0.18, 0.10, 0.06))
    return img


# ------------------------------------------------------------------ 4 Persian miniature
def cloud_band(img, g, pts, color, r=20, seed=0):
    p = spline(pts, 80)
    stroke(img, g, p, r * 1.3, color, taper=(0.3, 0.3), seed=seed)
    idx = np.arange(0, len(p), 4)
    dots(img, g.s, p[idx, 0], p[idx, 1], np.full(len(idx), r), color)


def s_persian(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    sk = f['sk']
    n = fbm(img.shape[:2], 150 * s, 3, rng)
    img[:] = mix((0.93, 0.88, 0.75), (0.96, 0.92, 0.81), n)
    gold = (0.83, 0.65, 0.25); red = (0.72, 0.18, 0.16); ink = (0.20, 0.12, 0.08)
    edge = np.minimum(np.minimum(g.X, W - g.X), np.minimum(g.Y, H - g.Y))
    over(img, gold, band(edge, 20, 30, s))
    over(img, (0.16, 0.26, 0.50), band(edge, 36, 40, s))
    cloud_band(img, g, [(90, 200), (250, 150), (410, 200), (560, 150)], gold)
    cloud_band(img, g, [(1400, 150), (1560, 205), (1700, 160), (1840, 205)], gold)
    for i in range(7):
        x = 80 + i * 34
        stroke(img, g, spline([(x, GROUND + 40), (x + 14 * np.sin(i), GROUND - 40 - 12 * (i % 3)), (x + 30 * np.sin(i * 2), GROUND - 110 - 16 * (i % 2))], 20), 4, (0.24, 0.44, 0.26), taper=(0.05, 0.4), seed=i)
        dots(img, s, [x + 30 * np.sin(i * 2)], [GROUND - 110 - 16 * (i % 2)], [9.0], red if i % 2 else (0.90, 0.50, 0.60))
    over(img, gold, band(g.Y - (GROUND + 44), -3, 3, s))
    ground_shadow(img, g, pose, (0.34, 0.26, 0.14), 0.24)
    over(img, (0.17, 0.60, 0.60), inside)
    over(img, (0.09, 0.38, 0.42), inside * und * 0.8)
    over(img, (0.55, 0.82, 0.78), inside * tp * 0.6)
    over(img, (0.10, 0.36, 0.40), far_only)
    # saddle cloth
    w_, c_ = sk['withers'], sk['croup']
    poly = [w_ + (-60, -70), c_ + (70, -70), c_ + (50, 120), w_ + (-40, 120)]
    sd = sd_polygon(g, poly)
    over(img, gold, cov(sd, s) * inside)
    du = np.abs((g.X % 40) - 20) + np.abs((g.Y % 40) - 20)
    over(img, red, np.clip(0.5 - (du - 9) * s, 0, 1) * cov(sd, s) * inside)
    over(img, red, band(sd, -8, 0, s) * inside)
    # rosettes on the body
    tor = cov(f['torso'], s) * (1 - cov(sd, s))
    for gy_ in np.arange(sk['C'][1] - 120, sk['C'][1] + 200, 56):
        for gx_ in np.arange(sk['croup'][0] - 60, sk['withers'][0] + 60, 56):
            if d[int(gy_ * s), int(gx_ * s)] > -14:
                continue
            ang = np.linspace(0, 2 * np.pi, 6)[:-1] + gx_
            dots(img, s, gx_ + 9 * np.cos(ang), gy_ + 9 * np.sin(ang), np.full(5, 4.2), red, clip=tor)
            dots(img, s, [gx_], [gy_], [3.6], (0.98, 0.90, 0.60), clip=tor)
    over(img, (0.10, 0.16, 0.40), cov(f['mane'], s) * 0.95)
    over(img, (0.10, 0.16, 0.40), cov(f['tail'], s) * 0.95)
    stroke(img, g, np.array([sk['muzzle'] + sk['hn'] * -14, sk['poll'] + sk['hn'] * 30]), 4, red, clip=inside)
    over(img, ink, band(d, -2.4, 2.4, s))
    eye(img, g, f['eye'], (0.98, 0.96, 0.90), r=7, pupil=ink)
    return img


# ------------------------------------------------------------------ 5 ukiyo-e woodblock
def s_ukiyoe(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    sk = f['sk']
    n = fbm(img.shape[:2], 160 * s, 3, rng)
    img[:] = mix((0.93, 0.89, 0.77), (0.89, 0.84, 0.71), n)
    for i in range(260):
        x, y = rng.uniform(0, W), rng.uniform(0, H); a = rng.uniform(0, np.pi); L = rng.uniform(20, 70)
        stroke(img, g, np.array([(x, y), (x + L * np.cos(a), y + L * np.sin(a))]), 1.3, (0.78, 0.72, 0.58), alpha=0.35, taper=(0.3, 0.3), seed=i)
    over(img, (0.50, 0.68, 0.80), np.clip(1 - g.Y / 300, 0, 1) ** 1.5 * 0.75)
    over(img, (0.80, 0.22, 0.16), cov(sd_circle(g, (330, 260), 130), s) * 0.95)
    over(img, (0.62, 0.68, 0.52), np.clip((g.Y - (GROUND + 8)) / 6, 0, 1) * 0.9)
    for i in range(46):
        x = rng.uniform(20, W - 20)
        stroke(img, g, np.array([(x, GROUND + 12), (x + rng.uniform(-8, 8), GROUND - rng.uniform(10, 30))]), 3, (0.30, 0.38, 0.28), alpha=0.8, taper=(0.05, 0.5), seed=300 + i)
    box = np.maximum(np.abs(g.X - 1740) - 36, np.abs(g.Y - 900) - 36)
    over(img, (0.78, 0.18, 0.14), cov(box, s))
    over(img, (0.93, 0.89, 0.77), cov(sd_circle(g, (1740, 900), 17), s))
    ground_shadow(img, g, pose, (0.25, 0.28, 0.22), 0.28)
    t = np.clip((g.Y - (sk['C'][1] - 120)) / 300, 0, 1)
    over(img, mix((0.12, 0.20, 0.42), (0.60, 0.70, 0.78), t), inside)
    over(img, mix((0.30, 0.40, 0.56), (0.70, 0.76, 0.80), t), far_only)
    black = (0.08, 0.07, 0.07)
    over(img, black, cov(f['mane'], s) * 0.95)
    over(img, black, cov(f['tail'], s) * 0.95)
    wob = (fbm(img.shape[:2], 40 * s, 2, rng) - 0.5) * 3
    over(img, black, band(d + wob, -2.8, 2.8, s))
    eye(img, g, f['eye'], (0.96, 0.94, 0.88), r=8, pupil=black)
    return img


# ------------------------------------------------------------------ 6 Art Deco
def s_deco(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    sk = f['sk']
    cream = (0.96, 0.92, 0.82); gold = (0.80, 0.62, 0.28); black = (0.07, 0.07, 0.08)
    img[:] = cream
    ox, oy = CX - 40, GROUND + 30
    th = np.arctan2(g.Y - oy, g.X - ox); rr = np.hypot(g.X - ox, g.Y - oy)
    sky = (g.Y < GROUND + 20)
    ray = (np.floor(th / (np.pi / 20)) % 2 == 0) & sky
    over(img, gold, ray * np.clip(1.15 - rr / 1250, 0, 1) * 0.85)
    for r_ in (430, 520, 610):
        over(img, gold, band(rr - r_, -4, 4, s) * sky * 0.9)
    over(img, black, band(g.Y - (GROUND + 20), -22, 70, s))
    over(img, gold, band(g.Y - (GROUND + 44), -3, 3, s))
    over(img, gold, band(g.Y - (GROUND + 62), -3, 3, s))
    edge = np.minimum(np.minimum(g.X, W - g.X), np.minimum(g.Y, H - g.Y))
    over(img, black, band(edge, 22, 46, s))
    over(img, gold, band(edge, 52, 57, s))
    over(img, black, inside)
    over(img, gold, band(d, -13, -9, s) * inside)
    over(img, gold, band(sd_circle(g, sk['S'] + (-10, -50), 70), -4, 4, s) * inside)
    over(img, gold, band(sd_circle(g, sk['S'] + (-10, -50), 44), -4, 4, s) * inside)
    for t in (0.25, 0.42, 0.59, 0.76):
        a = sk['nb'] + (sk['poll'] - sk['nb']) * t
        stroke(img, g, np.array([a + sk['nup'] * 62 + sk['nd'] * 26, a - sk['nd'] * 6, a - sk['nup'] * 62 + sk['nd'] * 26]), 6, gold, taper=(0.05, 0.05), clip=inside)
    for key in ('FN', 'HN'):
        j = sk[key]
        for a, b in ((j[1], j[2]), (j[2], j[3])):
            stroke(img, g, np.array([a, b]), 5, gold, taper=(0.15, 0.15), clip=inside)
    tp_ = sk['tail']
    for i in range(1, len(tp_)):
        dv = tp_[i] - tp_[i - 1]; dv = dv / np.hypot(*dv); nr = np.array([-dv[1], dv[0]])
        for off in (-26, 0, 26):
            q = tp_[i] + dv * off
            stroke(img, g, np.array([q - nr * 60, q + nr * 60]), 5, gold, taper=(0.05, 0.05), clip=inside)
    over(img, gold, cov(f['mane'], s) * inside * 0.9)
    eye(img, g, f['eye'], gold, r=8)
    return img


# ------------------------------------------------------------------ 7 pointillism
def s_pointillism(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    step = 9.0
    gx, gy = np.meshgrid(np.arange(4, W, step), np.arange(4, H, step))
    px = (gx + rng.uniform(-3.5, 3.5, gx.shape)).ravel(); py = (gy + rng.uniform(-3.5, 3.5, gy.shape)).ravel()
    n = len(px)
    iy = np.clip((py * s).astype(int), 0, img.shape[0] - 1); ix = np.clip((px * s).astype(int), 0, img.shape[1] - 1)
    ins = inside[iy, ix]; un = und[iy, ix]; tpv = tp[iy, ix]; fo = far_only[iy, ix]
    mnt = cov(f['mane'], s)[iy, ix] > 0.5; tal = cov(f['tail'], s)[iy, ix] > 0.5
    r = rng.random(n)
    sky = np.array([(0.80, 0.86, 0.92), (0.93, 0.90, 0.80), (0.96, 0.88, 0.84), (0.86, 0.90, 0.78)])
    grass = np.array([(0.55, 0.68, 0.36), (0.70, 0.76, 0.40), (0.45, 0.60, 0.34), (0.82, 0.80, 0.48)])
    body = np.array([(0.86, 0.52, 0.22), (0.80, 0.42, 0.18), (0.92, 0.66, 0.30), (0.72, 0.34, 0.16)])
    shade = np.array([(0.42, 0.24, 0.32), (0.36, 0.26, 0.44), (0.50, 0.28, 0.28)])
    dark = np.array([(0.16, 0.13, 0.26), (0.24, 0.15, 0.20)])
    img[:] = np.array([0.94, 0.91, 0.82], np.float32)
    over(img, (0.80, 0.46, 0.20), inside * 0.92)
    over(img, (0.48, 0.26, 0.24), far_only * 0.92)
    over(img, (0.20, 0.14, 0.24), np.maximum(cov(f['mane'], s), cov(f['tail'], s)) * 0.92)
    col = sky[rng.integers(0, 4, n)]
    gm = (py > GROUND - 6) & (ins < 0.5)
    col[gm] = grass[rng.integers(0, 4, int(gm.sum()))]
    b = ins > 0.5
    col[b] = body[rng.integers(0, 4, int(b.sum()))]
    sh = b & (un > 0.58 + 0.3 * (r - 0.5))
    col[sh] = shade[rng.integers(0, 3, int(sh.sum()))]
    hl = b & (tpv > 0.6 + 0.3 * (r - 0.5))
    col[hl] = np.array([0.98, 0.82, 0.46])
    col[fo > 0.5] = shade[rng.integers(0, 3, int((fo > 0.5).sum()))] * 0.85
    dk = mnt | tal
    col[dk] = dark[rng.integers(0, 2, int(dk.sum()))]
    dots(img, s, px, py, np.full(n, 4.7), col)
    ground_shadow(img, g, pose, (0.30, 0.30, 0.45), 0.18)
    return img


# ------------------------------------------------------------------ 8 cubism
def s_cubism(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    pts = []
    for gy_ in np.arange(-60, H + 200, 230):
        for gx_ in np.arange(-60, W + 200, 260):
            pts.append((gx_ + rng.uniform(-80, 80), gy_ + rng.uniform(-80, 80)))
    pts = np.array(pts)
    bgpal = np.array([(0.80, 0.74, 0.60), (0.72, 0.68, 0.58), (0.86, 0.82, 0.70), (0.66, 0.64, 0.58), (0.76, 0.70, 0.56)])
    img[:] = lowpoly_layer(H, W, s, pts, lambda k, c: bgpal[rng.integers(0, len(bgpal))])
    ground_shadow(img, g, pose, (0.24, 0.20, 0.16), 0.25)
    x0, y0, x1, y1 = bbox(d, s)
    hp = []
    for gy_ in np.arange(y0, y1 + 80, 80):
        for gx_ in np.arange(x0, x1 + 80, 80):
            x = gx_ + rng.uniform(-28, 28); y = gy_ + rng.uniform(-28, 28)
            if d[int(y * s), int(x * s)] < 12:
                hp.append((x, y))
    for gy_ in np.arange(y0, y1 + 34, 34):
        for gx_ in np.arange(x0, x1 + 34, 34):
            x = gx_ + rng.uniform(-8, 8); y = gy_ + rng.uniform(-8, 8)
            if abs(d[int(y * s), int(x * s)]) < 6:
                hp.append((x, y))
    hp = np.array(hp)
    tri = Delaunay(hp)
    pal = np.array([(0.62, 0.44, 0.26), (0.50, 0.34, 0.20), (0.74, 0.56, 0.34), (0.42, 0.30, 0.20), (0.58, 0.50, 0.40)])
    tcols = []
    for t in tri.simplices:
        c = hp[t].mean(axis=0)
        iy, ix = int(c[1] * s), int(c[0] * s)
        k = 1.0 + 0.22 * (tp[iy, ix] - und[iy, ix]) + rng.uniform(-0.08, 0.08)
        if far_only[iy, ix] > 0.5:
            k *= 0.72
        tcols.append(np.clip(pal[rng.integers(0, len(pal))] * k, 0, 1))
    layer = lowpoly_layer(H, W, s, hp, lambda k, c: tcols[k])
    img[:] = img * (1 - inside[..., None]) + layer * inside[..., None]
    ink = (0.14, 0.11, 0.09)
    for t in tri.simplices:
        p = hp[t]
        for a, b in ((p[0], p[1]), (p[1], p[2]), (p[2], p[0])):
            stroke(img, g, np.array([a, b]), 2.6, ink, alpha=0.9, taper=(0.001, 0.001), clip=inside)
    over(img, ink, band(d, -3, 3, s))
    eye(img, g, f['eye'], ink, r=8)
    return img


# ------------------------------------------------------------------ 9 pop art
def s_pop(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    yellow = (1.0, 0.88, 0.16); red = (0.90, 0.16, 0.20); cyan = (0.20, 0.78, 0.90); black = (0.06, 0.06, 0.07)
    img[:] = yellow
    halftone(img, g, np.ones(d.shape, np.float32), 7.5, 30, 45, red)
    over(img, cyan, cov(np.roll(np.roll(d, int(18 * s), axis=1), int(18 * s), axis=0), s))
    over(img, black, cov(np.roll(np.roll(d, int(9 * s), axis=1), int(9 * s), axis=0), s))
    over(img, red, inside)
    halftone(img, g, inside * (0.25 + 0.75 * und), 1.5 + 6.0 * und, 20, 45, (1, 1, 1))
    over(img, (1, 1, 1), band(d, -18, -9, s) * tp * 0.95)
    over(img, black, band(d, -5, 6, s))
    eye(img, g, f['eye'], (1, 1, 1), r=10, pupil=black)
    return img


# ------------------------------------------------------------------ 10 constructivist poster
def s_construct(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    sk = f['sk']
    cream = (0.93, 0.89, 0.79); red = (0.80, 0.15, 0.11); black = (0.08, 0.07, 0.07); white = (0.96, 0.94, 0.88)
    n = fbm(img.shape[:2], 200 * s, 3, rng)
    img[:] = mix(cream, (0.89, 0.84, 0.73), n)
    over(img, red, cov(sd_circle(g, (sk['C'][0] + 250, sk['C'][1] - 120), 250), s))
    for a, b, w in (((-50, 760), (700, 1080), 70), ((1250, -40), (1970, 420), 46), ((1500, 560), (1970, 820), 22)):
        stroke(img, g, np.array([a, b]), w, black, taper=(0.001, 0.001))
    poly_fill(img, g, [(980, 1040), (1900, 900), (1900, 1010)], red)
    stroke(img, g, np.array([(0, 300), (1920, 120)]), 3, black, taper=(0.001, 0.001))
    ground_shadow(img, g, pose, (0.20, 0.16, 0.12), 0.25)
    over(img, black, inside)
    over(img, red, band(g.X - (sk['C'][0] - 30), -26, 26, s) * inside)
    over(img, white, band(sd_circle(g, sk['S'] + (-10, -40), 74), -4, 4, s) * inside)
    over(img, white, cov(sd_capsule(g, sk['nb'] + sk['nup'] * 10, sk['poll'] + sk['nup'] * 4, 4, 4), s) * inside)
    eye(img, g, f['eye'], white, r=8)
    return img


# ------------------------------------------------------------------ 11 impressionism
def s_impression(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    gyf = np.gradient(d, axis=0) * s; gxf = np.gradient(d, axis=1) * s
    step = 13.0
    gx, gy = np.meshgrid(np.arange(4, W, step), np.arange(4, H, step))
    px = (gx + rng.uniform(-5, 5, gx.shape)).ravel(); py = (gy + rng.uniform(-5, 5, gy.shape)).ravel()
    n = len(px)
    iy = np.clip((py * s).astype(int), 0, img.shape[0] - 1); ix = np.clip((px * s).astype(int), 0, img.shape[1] - 1)
    ins = inside[iy, ix]; un = und[iy, ix]; tpv = tp[iy, ix]; fo = far_only[iy, ix]
    mnt = cov(f['mane'], s)[iy, ix] > 0.5; tal = cov(f['tail'], s)[iy, ix] > 0.5
    r = rng.random(n)
    sky = np.array([(0.72, 0.82, 0.92), (0.86, 0.88, 0.92), (0.95, 0.88, 0.86), (0.80, 0.86, 0.80)])
    grass = np.array([(0.42, 0.60, 0.30), (0.58, 0.70, 0.34), (0.76, 0.78, 0.42), (0.34, 0.50, 0.30)])
    body = np.array([(0.52, 0.32, 0.18), (0.64, 0.42, 0.22), (0.44, 0.26, 0.16), (0.72, 0.52, 0.30)])
    shade = np.array([(0.30, 0.24, 0.38), (0.26, 0.26, 0.42), (0.36, 0.22, 0.30)])
    light = np.array([(0.86, 0.66, 0.38), (0.92, 0.76, 0.50)])
    dark = np.array([(0.14, 0.10, 0.12), (0.22, 0.14, 0.12)])
    img[:] = np.array([0.90, 0.88, 0.84], np.float32)
    over(img, (0.52, 0.33, 0.19), inside * 0.95)
    over(img, (0.36, 0.24, 0.18), far_only * 0.95)
    over(img, (0.18, 0.12, 0.12), np.maximum(cov(f['mane'], s), cov(f['tail'], s)) * 0.95)
    col = sky[rng.integers(0, 4, n)]
    gm = (py > GROUND - 20) & (ins < 0.5)
    col[gm] = grass[rng.integers(0, 4, int(gm.sum()))]
    b = ins > 0.5
    col[b] = body[rng.integers(0, 4, int(b.sum()))]
    sh = b & (un > 0.62 + 0.3 * (r - 0.5))
    col[sh] = shade[rng.integers(0, 3, int(sh.sum()))]
    hl = b & (tpv > 0.58 + 0.3 * (r - 0.5))
    col[hl] = light[rng.integers(0, 2, int(hl.sum()))]
    col[fo > 0.5] = shade[rng.integers(0, 3, int((fo > 0.5).sum()))] * 0.85
    dk = mnt | tal
    col[dk] = dark[rng.integers(0, 2, int(dk.sum()))]
    ang = np.where(b, 0.35 * np.sin(py / 70.0), 0.0) + rng.normal(0, 0.22, n)
    dabs(img, s, px, py, ang, 10.0, 3.9, col)
    ground_shadow(img, g, pose, (0.22, 0.26, 0.40), 0.25)
    return img


STYLES = [
    ('cave painting', s_cave),
    ('egyptian', s_egypt),
    ('greek black-figure', s_greek),
    ('medieval illumination', s_medieval),
    ('persian miniature', s_persian),
    ('ukiyo-e', s_ukiyoe),
    ('art deco', s_deco),
    ('pointillism', s_pointillism),
    ('cubism', s_cubism),
    ('pop art', s_pop),
    ('constructivist', s_construct),
    ('impressionism', s_impression),
]
