"""Small 2D painting toolkit on numpy: AA coverage, noise, textured strokes, dots."""
import numpy as np


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def cov(d, s):
    """Anti-aliased coverage of a signed distance (d < 0 is inside)."""
    return np.clip(0.5 - d * s, 0, 1)


def band(d, lo, hi, s):
    """Anti-aliased coverage of the band lo <= d <= hi."""
    return np.clip(0.5 - (np.abs(d - (lo + hi) / 2) - (hi - lo) / 2) * s, 0, 1)


def over(img, color, a):
    c = np.asarray(color, np.float32)
    img += (c - img) * a[..., None]
    return img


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
    """Three box passes ~ gaussian. sigma in output pixels."""
    r = max(1, int(sigma * s * 0.9))
    out = a.astype(np.float32)
    for _ in range(3):
        c = np.cumsum(np.pad(out, ((0, 0), (r, r + 1)), mode='edge'), axis=1)
        out = (c[:, 2 * r + 1:] - c[:, :-(2 * r + 1)]) / (2 * r + 1)
        c = np.cumsum(np.pad(out, ((r, r + 1), (0, 0)), mode='edge'), axis=0)
        out = (c[2 * r + 1:, :] - c[:-(2 * r + 1), :]) / (2 * r + 1)
    return out


def spline(pts, n=60):
    """Catmull-Rom through pts, n samples."""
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


def sd_ellipse(g, c, a, b, ang=0.0):
    ca, sa = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
    px, py = g.X - np.float32(c[0]), g.Y - np.float32(c[1])
    u = px * ca + py * sa
    v = -px * sa + py * ca
    k0 = np.hypot(u / a, v / b)
    k1 = np.hypot(u / (a * a), v / (b * b))
    return k0 * (k0 - 1) / (k1 + 1e-9)


def stroke(img, g, pts, width, color, alpha=1.0, taper=(0.12, 0.12), dry=0.0, streak=1.5,
           wobble=0.0, seed=0, soft=0.0, clip=None, width_fn=None):
    """Textured brush stroke along a polyline."""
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
    """Anti-aliased discs. colors: (N,3) or (3,)."""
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
