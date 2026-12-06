"""Bird flight: twelve print-and-paper styles, one per drawing."""
import numpy as np
from scipy.spatial import Delaunay
from paint import (smoothstep, cov, band, over, multiply, mix, sd_circle, sd_capsule, sd_ellipse, sd_polygon, smin, union,
                   poly_fill, vnoise, fbm, blur, spline, stroke, dots, hatch, halftone, lowpoly_layer, shading)
from bird_rig import W, H, CX, CY


def eye(img, g, e, color, r=11.0, pupil=None):
    s = g.s
    over(img, color, cov(sd_ellipse(g, e, r * 1.3, r * 0.9, -8), s))
    if pupil is not None:
        over(img, pupil, cov(sd_ellipse(g, e + np.array([1.5, 0.0]), r * 0.6, r * 0.75, -8), s))


def masks(g, f):
    s = g.s
    d = f['d']
    inside = cov(d, s)
    far_only = cov(f['d_far'], s) * (1 - cov(f['d_main'], s))
    und, tp = shading(d, s, 16)
    return d, inside, far_only, und, tp


def bbox(d, s):
    ys, xs = np.where(d < 0)
    return xs.min() / s, ys.min() / s, xs.max() / s, ys.max() / s


def cloud(g, cx, cy, sc):
    return union([sd_circle(g, (cx + dx * sc, cy + dy * sc), r * sc)
                  for dx, dy, r in ((-90, 10, 50), (-30, -20, 70), (40, -5, 60), (100, 15, 42), (0, 25, 60))], 14)


# ------------------------------------------------------------------ 0 risograph
def s_riso(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    pink = (0.98, 0.32, 0.55); blue = (0.20, 0.40, 0.78); paper = (0.96, 0.93, 0.86)
    img[:] = paper
    grain = fbm(img.shape[:2], 3 * s, 2, rng)
    tex = 0.80 + 0.20 * fbm(img.shape[:2], 2.5 * s, 2, rng)
    multiply(img, blue, cov(sd_circle(g, (1560, 270), 210), s) * tex)
    for i in range(5):
        multiply(img, blue, band(g.Y - (900 + i * 28), -6, 6, s) * tex * 0.9)
    multiply(img, pink, inside * tex)
    dmis = np.roll(np.roll(d, int(16 * s), axis=1), int(-9 * s), axis=0)
    multiply(img, blue, cov(dmis, s) * (0.25 + 0.75 * und) * tex)
    multiply(img, blue, far_only * tex)
    img[:] = paper + (img - paper) * (0.9 + 0.1 * grain)[..., None]
    eye(img, g, f['eye'], paper, r=11)
    return img


# ------------------------------------------------------------------ 1 cyanotype
def s_cyano(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    n = fbm(img.shape[:2], 260 * s, 4, rng)
    blue = mix((0.24, 0.44, 0.68), (0.34, 0.56, 0.76), n)
    edge = np.minimum(np.minimum(g.X, W - g.X), np.minimum(g.Y, H - g.Y))
    img[:] = mix(blue, (0.52, 0.68, 0.82), np.clip(1 - edge / 170, 0, 1) ** 2)
    paper = (0.95, 0.94, 0.89)
    for i in range(18):
        left = i < 9
        x = (60 + 46 * (i % 9)) if left else (W - 60 - 46 * (i % 9))
        tip = (x + rng.uniform(-90, 90), H - rng.uniform(260, 520))
        mid = ((x + tip[0]) / 2 + rng.uniform(-40, 40), (H + tip[1]) / 2)
        stroke(img, g, spline([(x, H + 10), mid, tip], 30), 15, paper, alpha=0.92, taper=(0.02, 0.8), seed=40 + i)
    over(img, (0.74, 0.82, 0.90), np.clip(0.5 - f['d_far'] * s * 0.6, 0, 1))
    over(img, paper, np.clip(0.5 - d * s * 0.6, 0, 1))
    for k in (14, 30):
        over(img, (0.55, 0.68, 0.82), band(d + k, -1.2, 1.2, s) * inside * 0.5)
    eye(img, g, f['eye'], (0.16, 0.32, 0.54), r=10)
    return img


# ------------------------------------------------------------------ 2 paper-cut
def s_papercut(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    img[:] = (0.78, 0.87, 0.92)

    def layer(dd, color, off=(7, 9), sh=0.28):
        shd = cov(np.roll(np.roll(dd, int(off[0] * s), axis=1), int(off[1] * s), axis=0), s)
        over(img, (0.10, 0.16, 0.24), blur(shd, 5, s) * sh)
        over(img, color, cov(dd, s))
    layer(cloud(g, 300, 220, 1.5), (0.97, 0.96, 0.92))
    layer(cloud(g, 1620, 880, 1.6), (0.97, 0.96, 0.92))
    layer(cloud(g, 1600, 180, 1.1), (0.99, 0.90, 0.80))
    under = np.roll(np.roll(d, int(-14 * s), axis=1), int(-12 * s), axis=0)
    over(img, (0.94, 0.48, 0.36), cov(under, s))
    layer(d, (0.10, 0.20, 0.32), off=(8, 10), sh=0.35)
    over(img, (0.17, 0.29, 0.43), far_only)
    over(img, (0.20, 0.34, 0.48), inside * tp * 0.5)
    eye(img, g, f['eye'], (0.97, 0.96, 0.92), r=11)
    return img


# ------------------------------------------------------------------ 3 origami
def s_origami(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    sk = f['sk']
    img[:] = mix((0.98, 0.89, 0.72), (0.96, 0.80, 0.58), g.Y / H)
    over(img, (0.99, 0.95, 0.82), cov(sd_circle(g, (1560, 300), 190), s) * 0.7)
    pts = list(sk['body']) + list(sk['beak_poly']) + list(sk['t1']) + list(sk['t2']) + [sk['B']]
    pts += list(sk['wn']['poly']) + [sk['wn']['mid']] + list(sk['wf']['poly']) + [sk['wf']['mid']] + list(sk['c'])
    pts = np.array(pts)
    tri = Delaunay(pts)
    body_m = cov(f['body'], s); wing_m = cov(f['wing'], s); far_m = cov(f['d_far'], s)
    cols = []
    for t in tri.simplices:
        c = pts[t].mean(axis=0)
        iy, ix = int(c[1] * s), int(c[0] * s)
        if far_m[iy, ix] > 0.5 and wing_m[iy, ix] < 0.5:
            base = (0.62, 0.70, 0.84)
        elif wing_m[iy, ix] > 0.5:
            base = (0.96, 0.98, 1.0)
        elif body_m[iy, ix] > 0.5:
            base = (0.84, 0.88, 0.95)
        else:
            base = (0.78, 0.83, 0.93)
        k = 0.80 + 0.24 * np.sin(c[0] / 95.0 + c[1] / 150.0 + rng.uniform(-0.8, 0.8))
        cols.append(np.clip(np.array(base) * k, 0, 1))
    layer = lowpoly_layer(H, W, s, pts, lambda k, c: cols[k], bg=(0.80, 0.85, 0.94))
    img[:] = img * (1 - inside[..., None]) + layer * inside[..., None]
    for t in tri.simplices:
        q = pts[t]
        for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[0])):
            stroke(img, g, np.array([a, b]), 2.2, (0.42, 0.50, 0.64), alpha=0.55, taper=(0.001, 0.001), clip=inside)
    eye(img, g, f['eye'], (0.20, 0.26, 0.40), r=9)
    return img


# ------------------------------------------------------------------ 4 newsprint halftone
def s_news(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    img[:] = mix((0.84, 0.82, 0.76), (0.90, 0.88, 0.82), fbm(img.shape[:2], 200 * s, 3, rng))
    ink = (0.09, 0.09, 0.10); tone = (0.88, 0.86, 0.80)
    over(img, ink, band(g.Y - 86, -24, 24, s))
    over(img, ink, band(g.Y - 140, -4, 4, s))
    over(img, ink, band(g.Y - 154, -1.5, 1.5, s))
    box = np.maximum(np.abs(g.X - 960) - 800, np.abs(g.Y - 590) - 350)
    halftone(img, g, cov(box, s), 3.6, 18, 45, ink, 0.30)
    over(img, ink, inside)
    halftone(img, g, inside * smoothstep(0.25, 0.9, tp), 1.0 + 5.2 * smoothstep(0.25, 0.9, tp), 16, 45, tone)
    over(img, tone, far_only * 0.85)
    halftone(img, g, far_only, 3.0, 16, 45, ink)
    eye(img, g, f['eye'], tone, r=10, pupil=ink)
    return img


# ------------------------------------------------------------------ 5 postage stamp
def s_stamp(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    img[:] = (0.92, 0.89, 0.81)
    ink = (0.10, 0.27, 0.30); panel = (0.87, 0.80, 0.61)
    sd = np.maximum(np.abs(g.X - 960) - 760, np.abs(g.Y - 540) - 470)
    shd = cov(np.roll(np.roll(sd, int(10 * s), axis=1), int(12 * s), axis=0), s)
    over(img, (0.40, 0.36, 0.30), blur(shd, 6, s) * 0.35)
    over(img, (0.98, 0.97, 0.93), cov(sd, s))
    perf = np.hypot((g.X % 44) - 22, (g.Y % 44) - 22) - 9.5
    over(img, (0.92, 0.89, 0.81), cov(perf, s) * (np.abs(sd + 3) < 17))
    inner = sd + 52
    over(img, panel, cov(inner, s))
    hatch(img, g, cov(inner, s), 0, 10, 1.7, ink, 0.42)
    over(img, panel, inside)
    for k in range(1, 11):
        over(img, ink, band(d + k * 9.5, -1.2, 1.2, s) * inside * 0.9)
    over(img, ink, far_only * 0.35)
    over(img, ink, band(d, -3.2, 3.2, s))
    over(img, ink, band(inner, -5, 0, s))
    pm = (1560, 880)
    for r_ in (118, 146):
        over(img, (0.12, 0.12, 0.14), band(sd_circle(g, pm, r_), -2.6, 2.6, s) * 0.75)
    for i in range(4):
        t = np.linspace(0, 1, 40)
        stroke(img, g, np.stack([1390 + t * 500, pm[1] - 40 + i * 27 + 9 * np.sin(t * 22)], 1), 3, (0.12, 0.12, 0.14), alpha=0.7, taper=(0.05, 0.05), seed=i)
    eye(img, g, f['eye'], panel, r=9, pupil=ink)
    return img


# ------------------------------------------------------------------ 6 blueprint
def s_blueprint(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    sk = f['sk']
    n = fbm(img.shape[:2], 300 * s, 3, rng)
    img[:] = mix((0.27, 0.49, 0.77), (0.31, 0.53, 0.80), n)
    white = (0.93, 0.96, 1.0)
    gx = np.abs((g.X % 30) - 15); gy = np.abs((g.Y % 30) - 15)
    over(img, white, np.clip(1 - np.minimum(gx, gy) * s * 1.2, 0, 1) * 0.13)
    gx = np.abs((g.X % 150) - 75); gy = np.abs((g.Y % 150) - 75)
    over(img, white, np.clip(1 - np.minimum(gx, gy) * s * 1.2, 0, 1) * 0.30)
    over(img, white, band(f['d_far'], -1.5, 1.5, s) * 0.6)
    over(img, white, band(d, -2.2, 2.2, s))
    for a, b in ((sk['B'], sk['tb']), (sk['B'], sk['head']), (sk['head'], sk['beak']), (sk['t1'][0], sk['t1'][2]), (sk['t2'][0], sk['t2'][2])):
        stroke(img, g, np.array([a, b]), 2, white, alpha=0.8, taper=(0.001, 0.001))
    for w in (sk['wn'], sk['wf']):
        stroke(img, g, np.array(w['lead']), 2.6, white, alpha=0.9, taper=(0.001, 0.001))
        stroke(img, g, np.array(w['trail']), 1.8, white, alpha=0.6, taper=(0.001, 0.001))
        for q in w['lead'] + w['trail']:
            over(img, white, band(sd_circle(g, q, 12), -1.6, 1.6, s))
    x0, y0, x1, y1 = bbox(d, s)
    yb = min(H - 70, y1 + 40)
    for xx in (x0, x1):
        stroke(img, g, np.array([(xx, yb - 12), (xx, yb + 12)]), 2, white, alpha=0.8, taper=(0.001, 0.001))
    stroke(img, g, np.array([(x0, yb), (x1, yb)]), 2, white, alpha=0.8, taper=(0.001, 0.001))
    tb = np.maximum(np.abs(g.X - 1690) - 180, np.abs(g.Y - 980) - 60)
    over(img, white, band(tb, -2, 0, s))
    over(img, white, band(tb + 40, -1.5, 0, s) * (np.abs(g.X - 1690) < 180))
    over(img, white, band(g.X - 1620, -1.5, 0, s) * (np.abs(g.Y - 980) < 60))
    eye(img, g, f['eye'], white, r=8)
    return img


# ------------------------------------------------------------------ 7 pixel art
def s_pixel(img, g, f, pose, rng):
    s = g.s
    blk = 8
    k = blk * s
    d = f['d'][::k, ::k]; dm = f['d_main'][::k, ::k]; df = f['d_far'][::k, ::k]
    bd = f['body'][::k, ::k]; wd = f['wing'][::k, ::k]
    hh, ww = d.shape
    mask = d < 0
    dil = mask.copy()
    dil[1:] |= mask[:-1]; dil[:-1] |= mask[1:]; dil[:, 1:] |= mask[:, :-1]; dil[:, :-1] |= mask[:, 1:]
    outline = dil & ~mask
    yy, xx = np.mgrid[0:hh, 0:ww]
    cell = np.empty((hh, ww, 3), np.float32)
    cell[:] = mix((0.50, 0.74, 0.93), (0.80, 0.91, 0.96), (yy / hh).astype(np.float32))
    for cx_, cy_, w_, h_ in ((34, 26, 26, 6), (196, 20, 30, 7), (176, 112, 22, 5), (16, 100, 18, 5)):
        for dy_ in range(h_):
            span = w_ - abs(dy_ - h_ // 2) * 6
            cell[cy_ + dy_, cx_ - span // 2:cx_ + span // 2] = (0.97, 0.98, 1.0)
    for r_ in range(14, 24):
        half = int(np.sqrt(max(0, 14 ** 2 - (r_ - 18) ** 2)))
        cell[r_, 214 - half:214 + half] = (1.0, 0.86, 0.36)
    sk = f['sk']
    by = int(sk['B'][1] / blk); hx = int(sk['head'][0] / blk); hy = int(sk['head'][1] / blk)
    navy = (0.13, 0.18, 0.38); belly = (0.96, 0.93, 0.84); wing = (0.21, 0.31, 0.58); far = (0.33, 0.45, 0.70); ol = (0.06, 0.07, 0.16)
    cell[mask] = navy
    cell[mask & (bd < 0) & (yy > by + 10) & (xx < hx - 2)] = belly
    cell[mask & (bd < 0) & (yy > hy) & (xx >= hx - 3) & (xx < hx + 5)] = (0.86, 0.36, 0.22)
    cell[mask & (df < 0) & (dm > 0)] = far
    cell[mask & (wd < 0) & (yy < by)] = wing
    cell[outline] = ol
    e = f['eye']; er, ec = int(e[1] / blk), int(e[0] / blk)
    cell[er - 1:er + 1, ec - 1:ec + 1] = (1, 1, 1)
    cell[er - 1:er + 1, ec:ec + 1] = ol
    img[:] = np.repeat(np.repeat(cell, k, axis=0), k, axis=1)
    return img


# ------------------------------------------------------------------ 8 ink wash
def s_ink(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    sk = f['sk']
    img[:] = mix((0.93, 0.91, 0.84), (0.97, 0.95, 0.90), fbm(img.shape[:2], 220 * s, 3, rng))
    n = fbm(img.shape[:2], 60 * s, 4, rng)
    over(img, (0.82, 0.22, 0.16), cov(sd_circle(g, (1600, 250), 150) + (n - 0.5) * 9, s) * 0.9)
    ink = (0.09, 0.09, 0.11)
    over(img, (0.34, 0.34, 0.38), np.clip(0.5 - f['d_far'] * s * 0.5, 0, 1) * 0.55)
    edge = np.clip(0.5 - (d + (n - 0.5) * 14) * s * 0.5, 0, 1)
    tone = np.clip(0.80 + 0.18 * und + 0.16 * (n - 0.5), 0.55, 0.98)
    over(img, ink, edge * tone)
    over(img, ink, band(d + (n - 0.5) * 8, -3, 3, s) * 0.6)
    for w in (sk['wn'], sk['wf']):
        for off in (0.0, 0.33, 0.66):
            a = w['trail'][0] + (w['trail'][1] - w['trail'][0]) * off
            b = w['trail'][1] + (w['trail'][2] - w['trail'][1]) * off
            stroke(img, g, np.array([a, b]), 5, (0.96, 0.94, 0.88), alpha=0.35, taper=(0.1, 0.4), clip=inside)
    for i in range(14):
        x, y = rng.uniform(200, 1700), rng.uniform(120, 980)
        if d[int(y * s), int(x * s)] > 90:
            dots(img, s, [x], [y], [rng.uniform(2, 7)], ink, alpha=0.7)
    box = np.maximum(np.abs(g.X - 230) - 34, np.abs(g.Y - 920) - 34)
    over(img, (0.78, 0.18, 0.14), cov(box, s) * 0.92)
    over(img, (0.96, 0.94, 0.88), cov(sd_circle(g, (230, 920), 15), s))
    eye(img, g, f['eye'], (0.96, 0.94, 0.88), r=9, pupil=ink)
    return img


# ------------------------------------------------------------------ 9 low-poly
def s_lowpoly(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    img[:] = mix((0.99, 0.93, 0.86), (0.97, 0.84, 0.80), g.Y / H)
    bgp = np.array([(gx_ + rng.uniform(-40, 40), gy_ + rng.uniform(-40, 40)) for gy_ in np.arange(-90, H + 260, 170) for gx_ in np.arange(-90, W + 260, 190)])
    pal_bg = np.array([(0.99, 0.90, 0.80), (0.98, 0.86, 0.80), (0.96, 0.82, 0.82), (0.99, 0.93, 0.86)])
    img[:] = lowpoly_layer(H, W, s, bgp, lambda k, c: pal_bg[rng.integers(0, 4)], bg=(0.98, 0.88, 0.82))
    x0, y0, x1, y1 = bbox(d, s)
    hp = []
    for gy_ in np.arange(y0, y1 + 60, 60):
        for gx_ in np.arange(x0, x1 + 60, 60):
            x = gx_ + rng.uniform(-20, 20); y = gy_ + rng.uniform(-20, 20)
            if d[int(y * s), int(x * s)] < 10:
                hp.append((x, y))
    for gy_ in np.arange(y0, y1 + 24, 24):
        for gx_ in np.arange(x0, x1 + 24, 24):
            x = gx_ + rng.uniform(-6, 6); y = gy_ + rng.uniform(-6, 6)
            if abs(d[int(y * s), int(x * s)]) < 9:
                hp.append((x, y))
    hp = np.array(hp)
    tri = Delaunay(hp)
    tcols = []
    for t in tri.simplices:
        c = hp[t].mean(axis=0)
        iy, ix = int(c[1] * s), int(c[0] * s)
        u = np.clip((c[0] - x0) / max(1, x1 - x0), 0, 1)
        base = mix((0.08, 0.46, 0.54), (0.95, 0.50, 0.60), np.float32(u))
        k = 0.82 + 0.30 * (tp[iy, ix] - und[iy, ix]) + rng.uniform(-0.10, 0.10)
        if far_only[iy, ix] > 0.5:
            k *= 0.78
        tcols.append(np.clip(base * k, 0, 1))
    layer = lowpoly_layer(H, W, s, hp, lambda k, c: tcols[k], bg=(0.56, 0.47, 0.60))
    img[:] = img * (1 - inside[..., None]) + layer * inside[..., None]
    for t in tri.simplices:
        q = hp[t]
        for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[0])):
            stroke(img, g, np.array([a, b]), 1.6, (1, 1, 1), alpha=0.35, taper=(0.001, 0.001), clip=inside)
    eye(img, g, f['eye'], (1, 1, 1), r=9, pupil=(0.08, 0.30, 0.38))
    return img


# ------------------------------------------------------------------ 10 linocut
def s_lino(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    sk = f['sk']
    paper = (0.94, 0.90, 0.80); black = (0.10, 0.09, 0.09)
    img[:] = paper
    n = fbm(img.shape[:2], 50 * s, 3, rng)
    blk = np.maximum(np.abs(g.X - 960) - 850, np.abs(g.Y - 540) - 460) + (n - 0.5) * 34
    over(img, (0.86, 0.63, 0.30), cov(blk, s))
    for i in range(90):
        x, y = rng.uniform(150, 1770), rng.uniform(120, 960)
        if d[int(y * s), int(x * s)] > 60:
            stroke(img, g, np.array([(x, y), (x + rng.uniform(18, 60), y + rng.uniform(-4, 4))]), 3.4, paper, alpha=0.9, taper=(0.3, 0.3), seed=500 + i)
    over(img, black, inside)
    for k in (10, 21, 33, 46, 60):
        over(img, paper, band(d + k + (n - 0.5) * 5, -1.7, 1.7, s) * inside)
    for w in (sk['wn'], sk['wf']):
        for off in (0.2, 0.5, 0.8):
            a = w['trail'][0] + (w['trail'][1] - w['trail'][0]) * off
            b = w['trail'][1] + (w['trail'][2] - w['trail'][1]) * off
            stroke(img, g, np.array([a, b]), 2.8, paper, alpha=0.9, taper=(0.2, 0.2), clip=inside)
    over(img, (0.86, 0.63, 0.30), far_only)
    for k in (9, 20):
        over(img, black, band(f['d_far'] + k, -1.6, 1.6, s) * far_only)
    over(img, paper, band(blk, -18, -12, s))
    eye(img, g, f['eye'], paper, r=10, pupil=black)
    return img


# ------------------------------------------------------------------ 11 pencil sketch
def s_pencil(img, g, f, pose, rng):
    s = g.s
    d, inside, far_only, und, tp = masks(g, f)
    sk = f['sk']
    img[:] = (0.97, 0.97, 0.95)
    grid = (0.70, 0.83, 0.92)
    gx = np.abs((g.X % 24) - 12); gy = np.abs((g.Y % 24) - 12)
    over(img, grid, np.clip(1 - np.minimum(gx, gy) * s * 1.1, 0, 1) * 0.55)
    gx = np.abs((g.X % 120) - 60); gy = np.abs((g.Y % 120) - 60)
    over(img, grid, np.clip(1 - np.minimum(gx, gy) * s * 1.1, 0, 1) * 0.8)
    lead = (0.24, 0.24, 0.28)
    over(img, lead, band(sd_circle(g, sk['B'], 84), -1.1, 1.1, s) * 0.30)
    over(img, lead, band(sd_circle(g, sk['head'], 54), -1.1, 1.1, s) * 0.30)
    for a, b in ((sk['B'], sk['tb']), (sk['B'], sk['head']), (sk['head'], sk['beak'])):
        stroke(img, g, np.array([a, b]), 1.6, lead, alpha=0.35, taper=(0.001, 0.001))
    for w in (sk['wn'], sk['wf']):
        stroke(img, g, np.array(w['lead']), 1.8, lead, alpha=0.45, taper=(0.001, 0.001))
        stroke(img, g, np.array(w['trail']), 1.4, lead, alpha=0.30, taper=(0.001, 0.001))
        for q in w['lead']:
            over(img, lead, band(sd_circle(g, q, 11), -1.1, 1.1, s) * 0.4)
    hatch(img, g, inside * (0.12 + 0.88 * und), 52, 9, 1.3, lead, 0.6, wobble=0.5, rng=rng)
    hatch(img, g, far_only, 52, 9, 1.3, lead, 0.4, wobble=0.5, rng=rng)
    grain = fbm(img.shape[:2], 3 * s, 2, rng)
    wob = (fbm(img.shape[:2], 50 * s, 3, rng) - 0.5) * 6
    over(img, lead, band(d + wob, -2.2, 2.2, s) * (0.78 + 0.22 * grain))
    over(img, lead, band(d - 6 + wob * 1.5, -1.0, 1.0, s) * 0.35 * grain)
    eye(img, g, f['eye'], lead, r=8)
    return img


STYLES = [
    ('risograph', s_riso),
    ('cyanotype', s_cyano),
    ('paper-cut', s_papercut),
    ('origami', s_origami),
    ('newsprint', s_news),
    ('postage stamp', s_stamp),
    ('blueprint', s_blueprint),
    ('pixel art', s_pixel),
    ('ink wash', s_ink),
    ('low-poly', s_lowpoly),
    ('linocut', s_lino),
    ('pencil sketch', s_pencil),
]
