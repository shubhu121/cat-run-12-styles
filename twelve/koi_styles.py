"""Koi swim cycle: twelve craft styles, one per drawing."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import Delaunay
from paint import (smoothstep, cov, band, over, mix, sd_circle, sd_capsule, sd_ellipse, smin, union,
                   fbm, blur, spline, stroke, dots, hatch, lowpoly_layer, shading, voronoi_labels, label_edges)
from koi_rig import W, H, L, radius


def masks(g, f):
    s = g.s
    d = f['d']
    inside = cov(d, s)
    body = cov(f['body'], s)
    finm = np.maximum(cov(f['tail'], s), cov(f['fins'], s))
    und, tp = shading(d, s, 14)
    return d, inside, body, finm, und, tp


def koi_colors(g, f, base, red, black, fin, use_black=True):
    col = np.empty(g.X.shape + (3,), np.float32)
    col[:] = base
    b = cov(f['body'], g.s)
    col = mix(col, red, f['red'] * b)
    if use_black:
        col = mix(col, black, f['black'] * b)
    col = mix(col, fin, np.maximum(cov(f['tail'], g.s), cov(f['fins'], g.s)))
    return col


def scale_arcs(g, f, size=26.0, width=2.0):
    s = f['s']; n = f['n']
    u = s * L / size
    v = n * radius(s) / size
    row = np.floor(v)
    u2 = u + 0.5 * (row % 2)
    du = u2 - np.floor(u2) - 0.5
    dv = v - row - 0.5
    dist = np.hypot(du, dv) * size
    return np.clip(0.5 - (np.abs(dist - size * 0.5) - width / 2) * g.s, 0, 1)


def fin_rays(img, g, f, color, width=2.0, alpha=0.8, n=5):
    sk = f['sk']
    for fin in list(sk['pc']) + list(sk['pv']):
        p0, p1, p2 = fin
        dv = (p2 - p0) / np.hypot(*(p2 - p0))
        nr = np.array([-dv[1], dv[0]])
        w = np.hypot(*(p2 - p1)) * 0.75
        for off in np.linspace(-1, 1, n):
            stroke(img, g, np.array([p0, p2 + nr * off * w]), width, color, alpha=alpha, taper=(0.05, 0.3))
    for lobe in (sk['up'], sk['dn']):
        p0, p1, p2, p3 = lobe
        for off in np.linspace(-0.7, 0.7, n):
            stroke(img, g, spline([p0, p1 + np.array([0, off * 18.0]), p2 + np.array([0, off * 30.0]), p3 + np.array([0, off * 14.0])], 20),
                   width, color, alpha=alpha, taper=(0.05, 0.3))


def ripples(g, d, spacing=44.0, width=4.0, start=40.0, end=320.0):
    t = (d - start) / spacing
    dist = np.abs(t - np.floor(t) - 0.5) * spacing
    return np.clip(0.5 - (dist - width / 2) * g.s, 0, 1) * (d > start) * (d < end)


def eyes(img, g, f, color, r=9.0, pupil=None):
    for e in f['eyes']:
        over(img, color, cov(sd_circle(g, e, r), g.s))
        if pupil is not None:
            over(img, pupil, cov(sd_circle(g, e, r * 0.5), g.s))


def frame_edge(g):
    return np.minimum(np.minimum(g.X, W - g.X), np.minimum(g.Y, H - g.Y))


# ------------------------------------------------------------------ 0 stained glass
def s_glass(img, g, f, pose, rng):
    s = g.s
    d, inside, body, finm, und, tp = masks(g, f)
    seeds = np.array([(gx_ + rng.uniform(-34, 34), gy_ + rng.uniform(-34, 34)) for gy_ in np.arange(30, H, 92) for gx_ in np.arange(30, W, 92)])
    lab = voronoi_labels(H, W, seeds)
    water = np.array([(0.24, 0.62, 0.76), (0.32, 0.72, 0.80), (0.42, 0.82, 0.84), (0.26, 0.54, 0.72), (0.52, 0.88, 0.88), (0.20, 0.46, 0.66)])
    scol = water[rng.integers(0, len(water), len(seeds))].astype(np.float32)
    r0 = np.clip(1.25 - np.hypot(seeds[:, 0] - 960, seeds[:, 1] - 540) / 1100, 0.95, 1.25)
    scol = np.clip(scol * r0[:, None], 0, 1)
    iy = np.clip((seeds[:, 1] * s).astype(int), 0, img.shape[0] - 1); ix = np.clip((seeds[:, 0] * s).astype(int), 0, img.shape[1] - 1)
    inb = body[iy, ix] > 0.5; inf = finm[iy, ix] > 0.5
    kc = np.empty((len(seeds), 3), np.float32); kc[:] = (0.97, 0.95, 0.88)
    kc[f['red'][iy, ix] > 0.5] = (0.88, 0.22, 0.14)
    kc[f['black'][iy, ix] > 0.5] = (0.13, 0.12, 0.16)
    scol[inb] = kc[inb]
    scol[inf] = (0.86, 0.92, 0.94)
    big = np.repeat(np.repeat(scol[lab], s, axis=0), s, axis=1)
    n = fbm(img.shape[:2], 90 * s, 3, rng)
    img[:] = big * (0.86 + 0.26 * n)[..., None]
    eb = np.repeat(np.repeat(label_edges(lab).astype(np.float32), s, axis=0), s, axis=1)
    over(img, (0.06, 0.06, 0.07), np.clip(blur(eb, 2.2, s) * 2.2, 0, 1))
    eyes(img, g, f, (0.06, 0.06, 0.07), r=9)
    return img


# ------------------------------------------------------------------ 1 blue-and-white porcelain
def s_porcelain(img, g, f, pose, rng):
    s = g.s
    d, inside, body, finm, und, tp = masks(g, f)
    img[:] = mix((0.95, 0.96, 0.98), (0.98, 0.985, 0.99), g.Y / H)
    cobalt = (0.10, 0.22, 0.58)
    edge = frame_edge(g)
    over(img, cobalt, band(edge, 36, 42, s))
    over(img, cobalt, band(edge, 52, 55, s))
    over(img, (0.34, 0.52, 0.80), ripples(g, d, 46, 9, 46, 330) * 0.5)
    over(img, cobalt, ripples(g, d, 46, 2.2, 46, 330) * 0.9)
    over(img, (0.985, 0.985, 0.99), inside)
    over(img, (0.16, 0.32, 0.70), f['red'] * body)
    over(img, (0.06, 0.13, 0.42), f['black'] * body)
    over(img, cobalt, scale_arcs(g, f, 24, 1.6) * body * 0.75)
    fin_rays(img, g, f, cobalt, 1.8)
    over(img, cobalt, band(d, -2.6, 2.6, s))
    eyes(img, g, f, cobalt, r=8)
    return img


# ------------------------------------------------------------------ 2 gold leaf
def s_gold(img, g, f, pose, rng):
    s = g.s
    d, inside, body, finm, und, tp = masks(g, f)
    img[:] = mix((0.95, 0.90, 0.78), (0.92, 0.86, 0.72), fbm(img.shape[:2], 180 * s, 3, rng))
    gold = (0.82, 0.63, 0.24)
    gx = np.abs((g.X % 260) - 130); gy = np.abs((g.Y % 260) - 130)
    over(img, (0.70, 0.56, 0.30), np.clip(1 - np.minimum(gx, gy) * s * 0.9, 0, 1) * 0.35)
    n = 2600
    dots(img, s, rng.uniform(0, W, n), rng.uniform(0, H, n), rng.uniform(1.2, 3.6, n), gold, alpha=0.8)
    over(img, gold, ripples(g, d, 50, 3, 50, 300) * 0.8)
    over(img, gold, inside)
    over(img, (0.98, 0.86, 0.46), inside * tp * 0.8)
    over(img, (0.58, 0.40, 0.12), inside * und * 0.75)
    over(img, (0.78, 0.16, 0.12), f['red'] * body)
    over(img, (0.12, 0.10, 0.09), f['black'] * body)
    over(img, (0.99, 0.90, 0.56), scale_arcs(g, f, 26, 1.8) * body * 0.8)
    fin_rays(img, g, f, (0.60, 0.42, 0.14), 2.0)
    over(img, (0.24, 0.14, 0.06), band(d, -2.4, 2.4, s))
    box = np.maximum(np.abs(g.X - 180) - 40, np.abs(g.Y - 170) - 40)
    over(img, (0.74, 0.16, 0.12), cov(box, s))
    over(img, (0.96, 0.90, 0.76), cov(sd_circle(g, (180, 170), 17), s))
    eyes(img, g, f, (0.12, 0.10, 0.09), r=8)
    return img


# ------------------------------------------------------------------ 3 cross-stitch
def s_stitch(img, g, f, pose, rng):
    s = g.s
    d, inside, body, finm, und, tp = masks(g, f)
    img[:] = (0.90, 0.86, 0.77)
    gx = np.abs((g.X % 10) - 5); gy = np.abs((g.Y % 10) - 5)
    over(img, (0.80, 0.75, 0.65), np.clip(1 - np.minimum(gx, gy) * s * 1.1, 0, 1) * 0.45)
    wave = ((g.Y + 26 * np.sin(g.X / 70.0)) // 52) % 2
    tgt = np.where(wave[..., None] > 0.5, np.array([0.60, 0.78, 0.86], np.float32), np.array([0.48, 0.70, 0.80], np.float32))
    koi = koi_colors(g, f, (0.97, 0.95, 0.90), (0.90, 0.36, 0.14), (0.12, 0.12, 0.15), (0.98, 0.90, 0.80))
    ins = inside[..., None]
    tgt = tgt * (1 - ins) + koi * ins
    tgt = tgt * (1 - 0.25 * und[..., None])
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    pal = np.array([(0.97, 0.95, 0.90), (0.90, 0.36, 0.14), (0.72, 0.20, 0.10), (0.12, 0.12, 0.15), (0.98, 0.90, 0.80),
                    (0.60, 0.78, 0.86), (0.48, 0.70, 0.80), (0.36, 0.58, 0.72)])
    a = 4 * s; wdt = max(1, int(2.6 * s))
    for cy in range(60, H - 50, 10):
        for cx in range(60, W - 50, 10):
            c = tgt[cy * s, cx * s]
            k = int(np.argmin(((pal - c) ** 2).sum(axis=1)))
            col = tuple(int(v * 255 * (0.92 + 0.08 * rng.random())) for v in pal[k])
            dr.line([(cx * s - a, cy * s - a), (cx * s + a, cy * s + a)], fill=col, width=wdt)
            dr.line([(cx * s - a, cy * s + a), (cx * s + a, cy * s - a)], fill=col, width=wdt)
    img[:] = np.asarray(im, np.float32) / 255
    return img


# ------------------------------------------------------------------ 4 watercolour
def s_watercolor(img, g, f, pose, rng):
    s = g.s
    d, inside, body, finm, und, tp = masks(g, f)
    img[:] = mix((0.96, 0.94, 0.89), (0.98, 0.97, 0.93), fbm(img.shape[:2], 12 * s, 3, rng))
    n = fbm(img.shape[:2], 150 * s, 4, rng); n2 = fbm(img.shape[:2], 40 * s, 3, rng)
    box = np.maximum(np.abs(g.X - 960) - 860, np.abs(g.Y - 540) - 440) + (n2 - 0.5) * 60
    wash = np.clip(0.5 - box * s * 0.08, 0, 1)
    wcol = mix((0.50, 0.74, 0.80), (0.66, 0.86, 0.84), n)
    bl = fbm(img.shape[:2], 110 * s, 3, rng)
    rim = np.clip(1 - np.abs(bl - 0.62) / 0.02, 0, 1)
    wcol = wcol * (1 - 0.12 * np.clip((bl - 0.62) * 8, 0, 1))[..., None] - 0.10 * rim[..., None]
    over(img, wcol, wash * 0.92)
    over(img, (0.99, 0.97, 0.92), np.clip(0.5 - d * s * 0.35, 0, 1) * 0.95)
    over(img, (0.93, 0.42, 0.18), blur(f['red'] * body, 5, s) * 0.9)
    over(img, (0.20, 0.18, 0.22), blur(f['black'] * body, 4, s) * 0.85)
    over(img, (0.96, 0.66, 0.44), finm * 0.7)
    over(img, (0.70, 0.26, 0.12), band(d, -7, 0, s) * 0.35)
    over(img, (0.55, 0.30, 0.24), inside * und * 0.25)
    fin_rays(img, g, f, (0.80, 0.40, 0.22), 2.0, alpha=0.5)
    eyes(img, g, f, (0.20, 0.18, 0.22), r=7)
    return img


# ------------------------------------------------------------------ 5 mosaic
def s_mosaic(img, g, f, pose, rng):
    s = g.s
    d, inside, body, finm, und, tp = masks(g, f)
    cell = 22
    cx = np.floor(g.X / cell); cy = np.floor(g.Y / cell)
    cxs = np.clip(((cx + 0.5) * cell).astype(int) * s, 0, img.shape[1] - 1)
    cys = np.clip(((cy + 0.5) * cell).astype(int) * s, 0, img.shape[0] - 1)
    water = np.array([(0.22, 0.54, 0.74), (0.28, 0.62, 0.78), (0.36, 0.70, 0.80), (0.18, 0.46, 0.68)], np.float32)
    wcol = water[np.floor(np.clip(d[cys, cxs], 0, 4000) / 46).astype(int) % 4]
    koi = koi_colors(g, f, (0.98, 0.96, 0.92), (0.95, 0.36, 0.10), (0.08, 0.08, 0.10), (0.98, 0.62, 0.28))
    ins = inside[cys, cxs][..., None]
    col = wcol * (1 - ins) + koi[cys, cxs] * ins
    col = col * (1 - 0.22 * und[cys, cxs][..., None])
    h = np.sin(cx * 12.9898 + cy * 78.233) * 43758.5453
    col = col * ((h - np.floor(h)) * 0.22 + 0.89)[..., None]
    ed = (0.5 - np.maximum(np.abs(g.X / cell - cx - 0.5), np.abs(g.Y / cell - cy - 0.5))) * cell
    grout = np.clip(0.5 + (1.3 - ed) * s, 0, 1)
    img[:] = col * (1 - grout[..., None]) + np.array([0.78, 0.80, 0.80], np.float32) * grout[..., None]
    eyes(img, g, f, (0.10, 0.10, 0.12), r=7)
    return img


# ------------------------------------------------------------------ 6 batik
def s_batik(img, g, f, pose, rng):
    s = g.s
    d, inside, body, finm, und, tp = masks(g, f)
    teal = (0.28, 0.64, 0.70); cream = (0.96, 0.92, 0.82)
    img[:] = mix(teal, (0.24, 0.58, 0.66), fbm(img.shape[:2], 120 * s, 3, rng))
    cr = np.abs(fbm(img.shape[:2], 70 * s, 4, rng) - 0.5)
    over(img, cream, np.clip(1 - cr / 0.006, 0, 1) * 0.75)
    du = np.hypot((g.X % 56) - 28, (g.Y % 56) - 28)
    over(img, cream, np.clip(0.5 - (du - 5) * s, 0, 1) * 0.55 * (d > 60))
    edge = frame_edge(g)
    over(img, cream, band(edge, 30, 34, s))
    over(img, cream, band(edge, 44, 46, s))
    over(img, (0.93, 0.52, 0.16), inside)
    over(img, (0.72, 0.14, 0.10), f['red'] * body)
    over(img, (0.08, 0.08, 0.10), f['black'] * body)
    du2 = np.hypot((g.X % 22) - 11, (g.Y % 22) - 11)
    over(img, cream, np.clip(0.5 - (du2 - 3.2) * s, 0, 1) * body * 0.9)
    fin_rays(img, g, f, cream, 2.2)
    over(img, cream, band(d, -3.5, 3.5, s))
    eyes(img, g, f, cream, r=8, pupil=(0.08, 0.08, 0.10))
    return img


# ------------------------------------------------------------------ 7 origami
def s_origami(img, g, f, pose, rng):
    s = g.s
    d, inside, body, finm, und, tp = masks(g, f)
    sk = f['sk']
    img[:] = mix((0.84, 0.92, 0.96), (0.76, 0.87, 0.93), g.Y / H)
    pts = list(sk['c'][::4]) + [sk['c'][0] + np.array([64.0, 0.0]), sk['c'][-1]]
    for fin in list(sk['pc']) + list(sk['pv']) + [sk['up'], sk['dn']]:
        pts += list(fin)
    for i in range(2, len(sk['c']) - 2, 4):
        pts += [sk['c'][i] + sk['nr'][i] * sk['r'][i], sk['c'][i] - sk['nr'][i] * sk['r'][i]]
    pts = np.array(pts)
    tri = Delaunay(pts)
    cols = []
    for t in tri.simplices:
        c = pts[t].mean(axis=0)
        iy, ix = int(c[1] * s), int(c[0] * s)
        if body[iy, ix] > 0.5:
            base = (0.97, 0.95, 0.90)
            if f['red'][iy, ix] > 0.5:
                base = (0.90, 0.30, 0.16)
            if f['black'][iy, ix] > 0.5:
                base = (0.16, 0.15, 0.18)
        else:
            base = (0.98, 0.86, 0.70)
        k = 0.78 + 0.26 * np.sin(c[0] / 70.0 + c[1] / 90.0 + rng.uniform(-0.8, 0.8))
        cols.append(np.clip(np.array(base) * k, 0, 1))
    layer = lowpoly_layer(H, W, s, pts, lambda k, c: cols[k], bg=(0.98, 0.86, 0.70))
    img[:] = img * (1 - inside[..., None]) + layer * inside[..., None]
    for t in tri.simplices:
        q = pts[t]
        for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[0])):
            stroke(img, g, np.array([a, b]), 2.0, (0.40, 0.44, 0.52), alpha=0.5, taper=(0.001, 0.001), clip=inside)
    eyes(img, g, f, (0.16, 0.15, 0.18), r=7)
    return img


# ------------------------------------------------------------------ 8 scientific plate
def s_plate(img, g, f, pose, rng):
    s = g.s
    d, inside, body, finm, und, tp = masks(g, f)
    img[:] = mix((0.94, 0.91, 0.83), (0.97, 0.95, 0.88), fbm(img.shape[:2], 200 * s, 3, rng))
    ink = (0.16, 0.13, 0.11)
    edge = frame_edge(g)
    over(img, ink, band(edge, 40, 43, s))
    over(img, ink, band(edge, 52, 54, s))
    over(img, ink, ripples(g, d, 60, 1.8, 70, 250) * 0.4 * (((g.X // 14) % 2) > 0.5))
    over(img, (0.97, 0.95, 0.88), inside)
    hatch(img, g, f['red'] * body, 38, 7, 1.3, ink, 0.8)
    hatch(img, g, f['red'] * body, 128, 7, 1.3, ink, 0.6)
    over(img, ink, f['black'] * body * 0.92)
    over(img, ink, scale_arcs(g, f, 22, 1.3) * body * 0.7)
    n = 12000
    xs = rng.uniform(100, W - 100, n); ys = rng.uniform(100, H - 100, n)
    iy = (ys * s).astype(int); ix = (xs * s).astype(int)
    keep = (inside[iy, ix] > 0.5) & (rng.random(n) < und[iy, ix] * 0.9)
    dots(img, s, xs[keep], ys[keep], np.full(int(keep.sum()), 1.0), ink, alpha=0.8)
    fin_rays(img, g, f, ink, 1.4)
    over(img, ink, band(d, -2.2, 2.2, s))
    c0 = (1650, 860)
    ring = sd_circle(g, c0, 135)
    over(img, (0.97, 0.95, 0.88), cov(ring, s))
    u = (g.X - c0[0]) / 60.0; v = (g.Y - c0[1]) / 60.0
    row = np.floor(v)
    u2 = u + 0.5 * (row % 2)
    dist = np.hypot(u2 - np.floor(u2) - 0.5, v - row - 0.5) * 60.0
    over(img, ink, np.clip(0.5 - (np.abs(dist - 30.0) - 1.6) * s, 0, 1) * cov(ring + 6, s))
    over(img, ink, band(ring, -2.5, 2.5, s))
    sk = f['sk']
    stroke(img, g, np.array([c0 + np.array([-95.0, -95.0]), sk['c'][22] + sk['nr'][22] * sk['r'][22] * 0.6]), 1.6, ink, alpha=0.7, taper=(0.001, 0.001))
    eyes(img, g, f, ink, r=7)
    return img


# ------------------------------------------------------------------ 9 koinobori
def s_koinobori(img, g, f, pose, rng):
    s = g.s
    d, inside, body, finm, und, tp = masks(g, f)
    sk = f['sk']
    img[:] = mix((0.78, 0.90, 0.97), (0.93, 0.97, 0.99), g.Y / H)
    for cx, cy, sc in ((330, 210, 1.4), (1560, 880, 1.2), (1500, 170, 0.9)):
        cl = union([sd_circle(g, (cx + dx * sc, cy + dy * sc), r * sc) for dx, dy, r in ((-90, 10, 50), (-30, -20, 70), (40, -5, 60), (100, 15, 42), (0, 25, 60))], 14)
        over(img, (0.99, 0.99, 0.99), cov(cl, s))
    stroke(img, g, np.array([(130, 0), (130, H)]), 16, (0.36, 0.30, 0.26), taper=(0.001, 0.001))
    stroke(img, g, np.array([(130, 250), (sk['c'][0][0] + 34, sk['c'][0][1])]), 3, (0.30, 0.30, 0.34), taper=(0.001, 0.001))
    over(img, (0.86, 0.22, 0.14), inside)
    over(img, (0.98, 0.96, 0.90), f['black'] * body)
    over(img, (0.98, 0.96, 0.90), scale_arcs(g, f, 54, 5.0) * body)
    stroke(img, g, spline(sk['c'][2:-2], 40), 7, (0.98, 0.96, 0.90), taper=(0.05, 0.05), clip=inside)
    over(img, (0.98, 0.96, 0.90), finm)
    fin_rays(img, g, f, (0.86, 0.22, 0.14), 3.0)
    over(img, (0.98, 0.96, 0.90), band(sd_circle(g, sk['c'][0] + np.array([8.0, 0.0]), 30), -6, 6, s))
    over(img, (0.12, 0.12, 0.14), band(d, -2.5, 2.5, s))
    eyes(img, g, f, (0.98, 0.96, 0.90), r=20, pupil=(0.12, 0.12, 0.14))
    return img


# ------------------------------------------------------------------ 10 zen garden
def s_zen(img, g, f, pose, rng):
    s = g.s
    d, inside, body, finm, und, tp = masks(g, f)
    img[:] = mix((0.90, 0.87, 0.80), (0.86, 0.82, 0.74), fbm(img.shape[:2], 6 * s, 2, rng))
    line = np.clip(0.5 - (np.abs((g.Y % 30) - 15) - 3.0) * s, 0, 1)
    img[:] = img * (1 - 0.16 * line[..., None]) + np.array([0.99, 0.98, 0.95], np.float32) * (0.10 * line[..., None])
    ring = ripples(g, d, 30, 6.0, 24, 300)
    over(img, (0.74, 0.70, 0.62), ring * 0.55)
    over(img, (0.98, 0.97, 0.93), np.roll(ring, int(5 * s), axis=0) * 0.5)
    nz = fbm(img.shape[:2], 30 * s, 3, rng)
    for x, y, r in ((210, 200, 70), (300, 250, 44), (1700, 880, 80), (1600, 930, 46)):
        sd = sd_circle(g, (x, y), r) + (nz - 0.5) * 16
        over(img, (0.40, 0.36, 0.30), cov(np.roll(np.roll(sd, int(8 * s), axis=1), int(10 * s), axis=0), s) * 0.3)
        over(img, mix((0.30, 0.42, 0.24), (0.46, 0.56, 0.30), nz), cov(sd, s))
    over(img, (0.40, 0.36, 0.30), cov(np.roll(np.roll(d, int(10 * s), axis=1), int(12 * s), axis=0), s) * 0.3)
    peb = (0.90 + 0.2 * fbm(img.shape[:2], 5 * s, 2, rng))[..., None]
    over(img, np.array([0.25, 0.29, 0.32], np.float32) * peb, inside)
    over(img, np.array([0.70, 0.30, 0.18], np.float32) * peb, f['red'] * body)
    over(img, np.array([0.14, 0.15, 0.17], np.float32) * peb, f['black'] * body)
    over(img, np.array([0.62, 0.64, 0.62], np.float32) * peb, finm)
    over(img, (0.80, 0.82, 0.80), scale_arcs(g, f, 24, 2.0) * body * 0.8)
    eyes(img, g, f, (0.90, 0.88, 0.82), r=7, pupil=(0.14, 0.15, 0.17))
    return img


# ------------------------------------------------------------------ 11 tattoo flash
def s_tattoo(img, g, f, pose, rng):
    s = g.s
    d, inside, body, finm, und, tp = masks(g, f)
    ink = (0.07, 0.07, 0.08)
    img[:] = (0.96, 0.92, 0.82)
    for k, a in ((70, 0.9), (130, 0.75), (190, 0.6), (250, 0.45)):
        over(img, (0.16, 0.50, 0.58), band(d - k, -9, 9, s) * a)
        over(img, (0.98, 0.97, 0.93), band(d - (k - 12), -3, 3, s) * a)
    over(img, (0.95, 0.50, 0.14), inside)
    over(img, (0.98, 0.96, 0.90), (1 - f['red']) * body)
    over(img, (0.82, 0.16, 0.12), f['red'] * body)
    over(img, ink, f['black'] * body)
    over(img, (0.84, 0.36, 0.10), inside * und * 0.6)
    over(img, ink, scale_arcs(g, f, 26, 2.0) * body * 0.85)
    fin_rays(img, g, f, ink, 2.2)
    over(img, ink, band(d, -5, 5, s))
    eyes(img, g, f, (0.98, 0.96, 0.90), r=9, pupil=ink)
    return img


STYLES = [
    ('porcelain', s_porcelain),
    ('mosaic', s_mosaic),
    ('gold leaf', s_gold),
    ('batik', s_batik),
    ('watercolour', s_watercolor),
    ('stained glass', s_glass),
    ('origami', s_origami),
    ('cross-stitch', s_stitch),
    ('zen garden', s_zen),
    ('scientific plate', s_plate),
    ('koinobori', s_koinobori),
    ('tattoo flash', s_tattoo),
]
