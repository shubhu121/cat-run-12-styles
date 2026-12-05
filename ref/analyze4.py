import numpy as np
from PIL import Image
import glob, os

ROOT = os.path.dirname(os.path.abspath(__file__))
FR = os.path.join(ROOT, 'frames')
files = sorted(glob.glob(FR + '/f_*.png'))
n = len(files)
feats, center = [], []
for f in files:
    a = np.asarray(Image.open(f).convert('RGB'), dtype=np.float32)
    bgmask = np.ones(a.shape[:2], bool)
    bgmask[150:600, 250:850] = False          # mask out the cat + shadow area
    bgc = a[bgmask]
    h = np.concatenate([np.histogram(bgc[:, c], bins=16, range=(0, 255))[0] for c in range(3)]).astype(np.float32)
    feats.append(h / h.sum())
    c = a[330:470, 380:700].reshape(-1, 3)
    dark = c[c.sum(axis=1) < 600]
    center.append(dark.mean(axis=0) if len(dark) > 50 else np.array([255, 255, 255]))
F = np.stack(feats)
C = np.stack(center)
# agglomerative clustering (average linkage) on L1 distance
labels = np.zeros(n, int)
clusters = [[i] for i in range(n)]
def dist(c1, c2):
    return np.abs(F[c1].mean(axis=0) - F[c2].mean(axis=0)).sum()
while len(clusters) > 12:
    best = None
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            d = dist(clusters[i], clusters[j])
            if best is None or d < best[0]:
                best = (d, i, j)
    _, i, j = best
    clusters[i] = clusters[i] + clusters[j]
    del clusters[j]
order = sorted(range(12), key=lambda k: min(clusters[k]))
lab = np.zeros(n, int)
for new, k in enumerate(order):
    for i in clusters[k]:
        lab[i] = new
print('cluster sizes:', [len(clusters[k]) for k in order])
for new, k in enumerate(order):
    idx = clusters[k]
    col = C[idx].mean(axis=0)
    print('style %2d: n=%3d  first f%03d  dark-cat mean RGB %s' % (new, len(idx), min(idx) + 1, np.round(col).astype(int)))
print('per-frame label:')
print(' '.join('%d' % l for l in lab))
# run-length encoding with frame numbers
rle = []
s = 0
for i in range(1, n + 1):
    if i == n or lab[i] != lab[s]:
        rle.append((s + 1, i, int(lab[s])))
        s = i
print('runs (start-end:style):')
print(' '.join('%d-%d:%d' % r for r in rle))
np.save(os.path.join(ROOT, 'labels.npy'), lab)
