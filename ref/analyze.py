import numpy as np
from PIL import Image, ImageDraw
import glob, os

ROOT = os.path.dirname(os.path.abspath(__file__))
FR = os.path.join(ROOT, 'frames')
files = sorted(glob.glob(FR + '/f_*.png'))
n = len(files)
print('frames', n)
small, hists = [], []
for f in files:
    a = np.asarray(Image.open(f).convert('RGB').resize((135, 94), Image.BILINEAR), dtype=np.float32)
    small.append(a.mean(axis=2))
    h = np.concatenate([np.histogram(a[..., c], bins=16, range=(0, 255))[0] for c in range(3)]).astype(np.float32)
    hists.append(h / h.sum())
S = np.stack(small)
H = np.stack(hists)
d = np.abs(S[1:] - S[:-1]).mean(axis=(1, 2))
print('consecutive diff: min %.2f max %.2f mean %.2f' % (d.min(), d.max(), d.mean()))
print('largest pixel jumps (frame -> next):')
for i in sorted(np.argsort(d)[::-1][:14]):
    print('  %3d -> %3d  %.2f' % (i + 1, i + 2, d[i]))
hd = np.abs(H[1:] - H[:-1]).sum(axis=1)
print('largest colour-hist jumps:')
for i in sorted(np.argsort(hd)[::-1][:14]):
    print('  %3d -> %3d  %.3f' % (i + 1, i + 2, hd[i]))
print('lag diffs (periodicity):')
for lag in range(2, 36):
    dd = np.abs(S[lag:] - S[:-lag]).mean(axis=(1, 2))
    print('  lag %2d  mean %.2f  median %.2f' % (lag, dd.mean(), np.median(dd)))

def sheet(idxs, out, cols=4, w=480):
    h = int(w * 750 / 1080)
    rows = (len(idxs) + cols - 1) // cols
    im = Image.new('RGB', (cols * w, rows * h), (30, 30, 30))
    dr = ImageDraw.Draw(im)
    for k, i in enumerate(idxs):
        t = Image.open(files[i]).convert('RGB').resize((w, h), Image.LANCZOS)
        x, y = (k % cols) * w, (k // cols) * h
        im.paste(t, (x, y))
        dr.rectangle([x, y, x + 44, y + 15], fill=(0, 0, 0))
        dr.text((x + 4, y + 2), 'f%03d' % (i + 1), fill=(255, 255, 0))
    im.save(out, quality=90)
    print('wrote', out, im.size)

os.makedirs(os.path.join(ROOT, 'sheets'), exist_ok=True)
idx = list(range(0, n, 4))
for k in range(0, len(idx), 16):
    sheet(idx[k:k + 16], os.path.join(ROOT, 'sheets', 's_%02d.jpg' % (k // 16)))
