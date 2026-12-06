"""2D painting toolkit on numpy: AA coverage, noise, textured strokes, dots, patterns.
All coordinates are output pixels; s is the supersampling factor."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree, Delaunay


class Grid:
    def __init__(self, s, x0=0, x1=1920, y0=0, y1=1080):
        self.s = s
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1
        xs = (np.arange(int(round(x0 * s)), int(round(x1 * s)), dtype=np.float32) + 0.5) / s
        ys = (np.arange(int(round(y0 * s)), int(round(y1 * s)), dtype=np.float32) + 0.5) / s
        self.X, self.Y = np.meshgrid(xs, ys)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def cov(d, s):
    return np.clip(0.5 - d * s, 0, 1)


def band(d, lo, hi, s):
    return np.clip(0.5 - (np.abs(d - (lo + hi) / 2) - (hi - lo) / 2) * s, 0, 1)


def over(img, color, a):
    c = np.asarray(color, np.float32)
    img += (c - img) * a[..., None]
    return img


def multiply(img, color, a):
    c = np.asarray(color, np.float32)
    img *= 1 - a[..., None] * (1 - c)
    return img


def mix(c0, c1, t):
    c0 = np.asarray(c0, np.float32); c1 = np.asarray(c1, np.float32)
    return c0 + (c1 - c0) * np.asarray(t, np.float32)[..., None]


# ------------------------------------------------------------------ SDF primitives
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
    d = np.sqrt(np.minimum(np.minimum((v0x - e0[0] * pq0) ** 2 + (v0y - e0[1] * pq0) ** 2,
                                      (v1x - e1[0] * pq1) ** 2 + (v1y - e1[1] * pq1) ** 2),
                           (v2x - e2[0] * pq2) ** 2 + (v2y - e2[1] * pq2) ** 2))
    s = np.sign(e0[0] * e2[1] - e0[1] * e2[0])
    inside = (s * (v0x * e0[1] - v0y * e0[0]) > 0) & (s * (v1x * e1[1] - v1y * e1[0]) > 0) & (s * (v2x * e2[1] - v2y * e2[0]) > 0)
    return np.where(inside, -d, d)


def sd_ellipse(g, c, a, b, ang=0.0):
    ca, sa = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
    px, py = g.X - np.float32(c[0]), g.Y - np.float32(c[1])
    u = px * ca + py * sa
    v = -px * sa + py * ca
    k0 = np.hypot(u / a, v / b)
    k1 = np.hypot(u / (a * a), v / (b * b))
    return k0 * (k0 - 1) / (k1 + 1e-9)


def sd_polygon(g, pts):
    """Signed distance to a closed polygon (full-canvas field)."""
    pts = np.asarray(pts, np.float32)
    n = len(pts)
    out = np.full(g.X.shape, 1e9, np.float32)
    x0 = max(0, int(pts[:, 0].min() * g.s) - 2); x1 = min(g.X.shape[1], int(pts[:, 0].max() * g.s) + 3)
    y0 = max(0, int(pts[:, 1].min() * g.s) - 2); y1 = min(g.X.shape[0], int(pts[:, 1].max() * g.s) + 3)
    if x1 <= x0 or y1 <= y0:
        return out
    X = g.X[y0:y1, x0:x1]; Y = g.Y[y0:y1, x0:x1]
    d = np.full(X.shape, 1e18, np.float32)
    sgn = np.ones(X.shape, np.float32)
    j = n - 1
    for i in range(n):
        ex, ey = pts[j, 0] - pts[i, 0], pts[j, 1] - pts[i, 1]
        wx, wy = X - pts[i, 0], Y - pts[i, 1]
        t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey + 1e-9), 0, 1)
        bx, by = wx - ex * t, wy - ey * t
        d = np.minimum(d, bx * bx + by * by)
        c1 = Y >= pts[i, 1]; c2 = Y < pts[j, 1]; c3 = ex * wy > ey * wx
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        sgn = np.where(flip, -sgn, sgn)
        j = i
    out[y0:y1, x0:x1] = sgn * np.sqrt(d)
    return out


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def union(ds, k):
    out = ds[0]
    for d in ds[1:]:
        out = smin(out, d, k)
    return out


def poly_fill(img, g, pts, color, alpha=1.0):
    return over(img, color, cov(sd_polygon(g, pts), g.s) * alpha)


# ------------------------------------------------------------------ noise
def vnoise(shape, cell, rng):
    h, w = shape
    gh, gw = int(h / cell) + 3, int(w / cell) + 3
    grid = rng.random((gh, gw), dtype=np.float32)
    ys = np.arange(h, dtype=np.float32) / cell
    xs = np.arange(w, dtype=np.float32) / cell
    y0 = ys.astype(np.int32); x0 = xs.astype(np.int32)
    fy = ys - y0; fx = xs - x0
    fy = (fy * fy * (3 - 2 * fy))[:, None]; fx = (fx * fx * (3 - 2 * fx))[None, :]
    a = grid[y0][:, x0]; b = grid[y0][:, x0 + 1]; c = grid[y0 + 1][:, x0]; d = grid[y0 + 1][:, x0 + 1]
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy


def fbm(shape, cell, octaves, rng, gain=0.5):
    out = np.zeros(shape, np.float32); amp = 1.0; tot = 0.0
    for o in range(octaves):
        out += amp * vnoise(shape, max(1.0, cell / (2 ** o)), rng)
        tot += amp; amp *= gain
    return out / tot


def noise1d(x, rng, cell=1.0):
    n = int((np.max(x) + 5000) / cell) + 8
    grid = rng.random(n).astype(np.float32)
    xi = (x + 5000) / cell
    i0 = np.floor(xi).astype(np.int32)
    f = xi - i0
    f = f * f * (3 - 2 * f)
    return grid[i0] * (1 - f) + grid[i0 + 1] * f


def blur(a, sigma, s):
    r = max(1, int(sigma * s * 0.9))
    out = a.astype(np.float32)
    for _ in range(3):
        c = np.cumsum(np.pad(out, ((0, 0), (r, r + 1)), mode='edge'), axis=1)
        out = (c[:, 2 * r + 1:] - c[:, :-(2 * r + 1)]) / (2 * r + 1)
        c = np.cumsum(np.pad(out, ((r, r + 1), (0, 0)), mode='edge'), axis=0)
        out = (c[2 * r + 1:, :] - c[:-(2 * r + 1), :]) / (2 * r + 1)
    return out


def spline(pts, n=60):
    pts = np.asarray(pts, float)
    P = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    segs = len(pts) - 1
    per = max(2, n // segs)
    out = []
    t = np.linspace(0, 1, per, endpoint=False)[:, None]
    for i in range(segs):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(pts[-1][None])
    return np.vstack(out)


# ------------------------------------------------------------------ strokes and dots
def stroke(img, g, pts, width, color, alpha=1.0, taper=(0.12, 0.12), dry=0.0, streak=1.5,
           wobble=0.0, seed=0, soft=0.0, clip=None, width_fn=None):
    pts = np.asarray(pts, np.float32)
    s = g.s
    seg = np.diff(pts, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(L)]).astype(np.float32)
    tot = float(cum[-1])
    if tot < 1e-6:
        return img
    pad = width / 2 + wobble + soft + 2
    Hh, Ww = img.shape[:2]
    x0 = max(0, int((pts[:, 0].min() - pad) * s)); x1 = min(Ww, int((pts[:, 0].max() + pad) * s) + 1)
    y0 = max(0, int((pts[:, 1].min() - pad) * s)); y1 = min(Hh, int((pts[:, 1].max() + pad) * s) + 1)
    if x1 <= x0 or y1 <= y0:
        return img
    shp = (y1 - y0, x1 - x0)
    d = np.full(shp, 1e9, np.float32); v = np.zeros(shp, np.float32); u = np.zeros(shp, np.float32)
    for i in range(len(seg)):
        ax, ay = pts[i]; bx, by = pts[i + 1]
        ex, ey = bx - ax, by - ay
        ll = float(ex * ex + ey * ey)
        if ll < 1e-9:
            continue
        sx0 = max(x0, int((min(ax, bx) - pad) * s)); sx1 = min(x1, int((max(ax, bx) + pad) * s) + 1)
        sy0 = max(y0, int((min(ay, by) - pad) * s)); sy1 = min(y1, int((max(ay, by) + pad) * s) + 1)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        X = g.X[sy0:sy1, sx0:sx1]; Y = g.Y[sy0:sy1, sx0:sx1]
        px, py = X - ax, Y - ay
        h = np.clip((px * ex + py * ey) / ll, 0, 1)
        dist = np.hypot(px - ex * h, py - ey * h)
        sgn = np.sign(ex * py - ey * px)
        uu = (cum[i] + h * L[i]) / tot
        sl = (slice(sy0 - y0, sy1 - y0), slice(sx0 - x0, sx1 - x0))
        cur = d[sl]
        m = dist < cur
        d[sl] = np.where(m, dist, cur)
        v[sl] = np.where(m, sgn * dist, v[sl])
        u[sl] = np.where(m, uu, u[sl])
    rng = np.random.default_rng(seed)
    ti, to = taper
    prof = np.sqrt(np.clip(u / max(ti, 1e-3), 0, 1)) * np.sqrt(np.clip((1 - u) / max(to, 1e-3), 0, 1))
    if width_fn is not None:
        prof = prof * width_fn(u)
    r = (width / 2) * prof
    if wobble > 0:
        r = r + wobble * (noise1d(u * 7 + 3.3, rng, 0.4) - 0.5)
    a = np.clip(0.5 - (d - r) * s, 0, 1) if soft <= 0 else np.clip(0.5 - (d - r) / soft, 0, 1)
    if dry > 0:
        st = noise1d(v / streak + 7.7, rng, 1.0)
        br = noise1d(u * tot / 18.0 + 1.1, rng, 1.0)
        a = a * (1 - dry * smoothstep(0.3, 0.7, st * 0.65 + br * 0.35))
    a = a * alpha
    if clip is not None:
        a = a * clip[y0:y1, x0:x1]
    sub = img[y0:y1, x0:x1]
    sub += (np.asarray(color, np.float32) - sub) * a[..., None]
    return img


def dots(img, s, xs, ys, rs, colors, alpha=1.0, clip=None):
    Hh, Ww = img.shape[:2]
    colors = np.asarray(colors, np.float32)
    one = colors.ndim == 1
    for i, (x, y, r) in enumerate(zip(xs, ys, rs)):
        x0 = int((x - r - 1) * s); x1 = int((x + r + 1) * s) + 1
        y0 = int((y - r - 1) * s); y1 = int((y + r + 1) * s) + 1
        if x1 <= 0 or y1 <= 0 or x0 >= Ww or y0 >= Hh:
            continue
        x0c, y0c, x1c, y1c = max(x0, 0), max(y0, 0), min(x1, Ww), min(y1, Hh)
        X = (np.arange(x0c, x1c) + 0.5) / s - x
        Y = (np.arange(y0c, y1c) + 0.5) / s - y
        a = np.clip(0.5 - (np.hypot(X[None, :], Y[:, None]) - r) * s, 0, 1) * alpha
        if clip is not None:
            a = a * clip[y0c:y1c, x0c:x1c]
        sub = img[y0c:y1c, x0c:x1c]
        c = colors if one else colors[i]
        sub += (c - sub) * a[..., None]
    return img


def dabs(img, s, xs, ys, angs, la, lb, colors, alpha=1.0, clip=None):
    """Short oriented elliptical brush dabs (la along, lb across)."""
    Hh, Ww = img.shape[:2]
    colors = np.asarray(colors, np.float32)
    R = int((max(la, lb) + 2) * s)
    for i in range(len(xs)):
        x, y, ang = xs[i], ys[i], angs[i]
        cx, cy = int(x * s), int(y * s)
        x0, x1 = max(0, cx - R), min(Ww, cx + R + 1)
        y0, y1 = max(0, cy - R), min(Hh, cy + R + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        X = (np.arange(x0, x1) + 0.5) / s - x
        Y = (np.arange(y0, y1) + 0.5) / s - y
        ca, sa = np.cos(ang), np.sin(ang)
        u = (X[None, :] * ca + Y[:, None] * sa) / la
        v = (-X[None, :] * sa + Y[:, None] * ca) / lb
        k = np.sqrt(u * u + v * v)
        a = np.clip(0.5 - (k - 1) * min(la, lb) * s, 0, 1) * alpha
        if clip is not None:
            a = a * clip[y0:y1, x0:x1]
        sub = img[y0:y1, x0:x1]
        sub += (colors[i] - sub) * a[..., None]
    return img


# ------------------------------------------------------------------ patterns
def hatch(img, g, mask, angle, spacing, width, color, alpha=1.0, wobble=0.0, rng=None):
    a = np.deg2rad(angle)
    t = (g.X * np.cos(a) + g.Y * np.sin(a)) / spacing
    if wobble and rng is not None:
        t = t + (fbm(img.shape[:2], 40 * g.s, 2, rng) - 0.5) * wobble
    dist = np.abs(t - np.floor(t) - 0.5) * spacing
    return over(img, color, np.clip(0.5 - (dist - width / 2) * g.s, 0, 1) * mask * alpha)


def halftone(img, g, mask, radius_field, spacing=10.0, angle=45.0, color=(0, 0, 0), alpha=1.0):
    a = np.deg2rad(angle)
    u = (g.X * np.cos(a) + g.Y * np.sin(a)) / spacing
    v = (-g.X * np.sin(a) + g.Y * np.cos(a)) / spacing
    dist = np.hypot(u - np.floor(u) - 0.5, v - np.floor(v) - 0.5) * spacing
    return over(img, color, np.clip(0.5 - (dist - radius_field) * g.s, 0, 1) * mask * alpha)


def voronoi_labels(H, W, pts):
    """Nearest-seed label map at output resolution."""
    ys, xs = np.mgrid[0:H, 0:W]
    q = np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], 1)
    _, lab = cKDTree(np.asarray(pts, np.float32)).query(q, k=1)
    return lab.reshape(H, W).astype(np.int32)


def label_edges(lab):
    e = np.zeros(lab.shape, bool)
    e[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    e[1:, :] |= lab[1:, :] != lab[:-1, :]
    return e


def lowpoly_layer(H, W, s, pts, color_fn, bg=(0, 0, 0)):
    """Flat-shaded triangle mesh. color_fn(k, centroid) -> RGB for triangle k."""
    pts = np.asarray(pts, float)
    tri = Delaunay(pts)
    im = Image.new('RGB', (W * s, H * s), tuple(int(v * 255) for v in bg))
    dr = ImageDraw.Draw(im)
    for k, t in enumerate(tri.simplices):
        p = [(float(x) * s, float(y) * s) for x, y in pts[t]]
        c = tuple(int(v * 255) for v in color_fn(k, pts[t].mean(axis=0)))
        dr.polygon(p, fill=c, outline=c)
    return np.asarray(im, np.float32) / 255


def pixelate(img, cell_rgb, block, s):
    k = block * s
    return np.repeat(np.repeat(cell_rgb, k, axis=0), k, axis=1)


def shading(d, s, sig=10):
    gy = np.gradient(d, axis=0) * s
    under = smoothstep(0.05, 0.9, blur(gy, sig, s))
    top = smoothstep(0.05, 0.9, blur(-gy, sig, s))
    return under, top


# ------------------------------------------------------------------ outlines and masks
def closed_spline(pts, per=6):
    """Closed Catmull-Rom through pts."""
    pts = np.asarray(pts, float)
    n = len(pts)
    t = np.linspace(0, 1, per, endpoint=False)[:, None]
    out = []
    for i in range(n):
        p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.vstack(out)


class Mask:
    """Binary raster at supersample s, drawn with PIL."""

    def __init__(self, s, W, H):
        self.s = s
        self.im = Image.new('L', (int(W * s), int(H * s)), 0)
        self.dr = ImageDraw.Draw(self.im)

    def poly(self, pts):
        self.dr.polygon([(float(x) * self.s, float(y) * self.s) for x, y in pts], fill=255)
        return self

    def circle(self, c, r):
        s = self.s
        self.dr.ellipse([(c[0] - r) * s, (c[1] - r) * s, (c[0] + r) * s, (c[1] + r) * s], fill=255)
        return self

    def capsule(self, a, b, ra, rb):
        a = np.asarray(a, float); b = np.asarray(b, float)
        dv = b - a
        L = np.hypot(*dv)
        if L < 1e-6:
            return self.circle(a, max(ra, rb))
        n = np.array([-dv[1], dv[0]]) / L
        self.poly([a + n * ra, b + n * rb, b - n * rb, a - n * ra])
        self.circle(a, ra)
        self.circle(b, rb)
        return self

    def chain(self, pts, radii):
        for i in range(len(pts) - 1):
            self.capsule(pts[i], pts[i + 1], radii[i], radii[i + 1])
        return self

    def arr(self):
        return np.asarray(self.im) > 127


def mask_sdf(mask, s, pad=None):
    """Signed distance in output px from a boolean mask drawn at supersample s.
    pad=None: exact over the whole canvas; otherwise exact inside a padded bbox."""
    from scipy.ndimage import distance_transform_edt
    Hh, Ww = mask.shape
    if pad is None:
        sub, y0, x0 = mask, 0, 0
    else:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return np.full(mask.shape, 1e3, np.float32)
        q = int(pad * s)
        y0 = max(0, ys.min() - q); y1 = min(Hh, ys.max() + q + 1)
        x0 = max(0, xs.min() - q); x1 = min(Ww, xs.max() + q + 1)
        sub = mask[y0:y1, x0:x1]
    din = distance_transform_edt(sub)
    dout = distance_transform_edt(~sub)
    out = np.full(mask.shape, 1e3, np.float32)
    out[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]] = ((dout - din - 0.5) / s).astype(np.float32)
    return out
