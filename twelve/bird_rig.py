"""Bird flight rig v2: designed outlines.

Three-quarter side view facing +x. The body is a closed outline; each wing is a polygon with a
real chord (leading edge R-wrist-tip, trailing edge back to the body) so it reads as a blade
that tapers to a point. elev = wing elevation in degrees, fold = 0 extended .. 1 folded,
by = body bob, spread = tail fork.
"""
import numpy as np
from scipy.ndimage import binary_fill_holes
from scipy.interpolate import CubicSpline
from paint import Grid, Mask, closed_spline, mask_sdf

W, H = 1920, 1080
CX, CY = 1130.0, 560.0
K = 1.3                                   # body scale
NAMES = ['wings high', 'upstroke', 'sweep down', 'power', 'level', 'drive', 'deep', 'bottom',
         'recover', 'fold', 'rise', 'unfold']
TRACKS = dict(
    elev=[72, 56, 38, 17, -4, -24, -44, -60, -46, -14, 22, 50],
    fold=[0.0, 0.0, 0.05, 0.1, 0.1, 0.1, 0.15, 0.25, 0.6, 0.85, 0.7, 0.35],
    by=[10, 18, 14, 2, -14, -28, -36, -36, -26, -10, 4, 10],
    pitch=[-4, -5, -3, 0, 3, 6, 7, 6, 3, 0, -3, -4],
    spread=[0.5, 0.4, 0.6, 0.9, 1.0, 1.0, 0.9, 0.7, 0.5, 0.3, 0.3, 0.4],
)
BODY = [(118, -34), (96, -62), (62, -70), (20, -58), (-60, -44), (-150, -28), (-230, -14), (-236, 10),
        (-150, 26), (-60, 44), (20, 58), (80, 52), (116, 24), (128, -6)]
BEAK = [(122, -26), (120, -2), (170, -6)]


def track(key, phase):
    v = np.asarray(TRACKS[key], float)
    return float(CubicSpline(np.arange(13.0), np.concatenate([v, v[:1]]), bc_type='periodic')(phase % 12.0))


def rot(v, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1]])


def wing(R, elev, fold, pitch, root_trail):
    a = np.deg2rad(elev)
    d1 = np.array([-np.cos(a), -np.sin(a)])
    a2 = a - np.deg2rad(24 + 70 * fold)
    d2 = np.array([-np.cos(a2), -np.sin(a2)])
    L1 = 200 * (1 - 0.12 * fold)
    L2 = 300 * (1 - 0.30 * fold)
    wrist = R + L1 * d1
    tip = wrist + L2 * d2
    back = rot((-1, 0), pitch)
    c1 = 92 * (1 - 0.25 * fold)
    c2 = 54 * (1 - 0.30 * fold)
    mid = wrist + (tip - wrist) * 0.5
    wt = wrist + back * c1
    mt = mid + back * c2
    return dict(poly=[R, wrist, tip, mt, wt, root_trail], lead=[R, wrist, tip], trail=[root_trail, wt, mt], mid=mid)


def solve(k):
    by = track('by', k)
    pitch = track('pitch', k)
    B = np.array([CX, CY + by])

    def bp(p):
        return B + rot((p[0] * K, p[1] * K), pitch)

    body = [bp(p) for p in BODY]
    beak = [bp(p) for p in BEAK]
    R = bp((30, -48))
    Rf = bp((46, -54))
    wn = wing(R, track('elev', k), track('fold', k), pitch, bp((-62, -40)))
    wf = wing(Rf, track('elev', k + 0.5) - 8, min(1.0, track('fold', k + 0.5) + 0.05), pitch, bp((-50, -46)))
    sp = track('spread', k)
    tb = bp((-230, -2))
    t1 = np.array([tb + rot((-8, -8), pitch), tb + rot((-195, -18 - 34 * sp), pitch), tb + rot((-390, -31 - 78 * sp), pitch)])
    t2 = np.array([tb + rot((-8, 8), pitch), tb + rot((-195, 18 + 26 * sp), pitch), tb + rot((-364, 34 + 60 * sp), pitch)])
    return dict(B=B, tb=tb, head=bp((96, -40)), beak=bp((168, -6)), body=body, beak_poly=beak,
                eye=bp((104, -36)), R=R, wn=wn, wf=wf, t1=t1, t2=t2, pitch=pitch,
                c=[bp((x, -50)) for x in np.linspace(-220, 100, 9)])


def fields(g, pose):
    k = pose['k'] if isinstance(pose, dict) else float(pose)
    s = g.s
    sk = solve(k)
    m_body = Mask(s, W, H).poly(closed_spline(sk['body'], 6)).poly(sk['beak_poly'])
    m_tail = Mask(s, W, H).chain(sk['t1'], [26, 14, 4]).chain(sk['t2'], [26, 14, 4])
    m_wn = Mask(s, W, H).poly(closed_spline(sk['wn']['poly'], 5)).chain(sk['wn']['lead'], [16, 11, 4])
    m_wf = Mask(s, W, H).poly(closed_spline(sk['wf']['poly'], 5)).chain(sk['wf']['lead'], [15, 10, 4])
    body = mask_sdf(m_body.arr(), s, 60)
    tail = mask_sdf(m_tail.arr(), s, 60)
    wing = mask_sdf(m_wn.arr(), s, 60)
    far = mask_sdf(m_wf.arr(), s, 60)
    d_main = np.minimum.reduce([body, tail, wing])
    union = binary_fill_holes(m_body.arr() | m_tail.arr() | m_wn.arr() | m_wf.arr())
    d = mask_sdf(union, s)
    return dict(d=d, d_main=d_main, d_far=far, body=body, tail=tail, wing=wing, far=far, sk=sk, eye=sk['eye'])


POSES = [dict(name=NAMES[k], k=float(k)) for k in range(12)]
