import numpy as np
from PIL import Image, ImageDraw
import glob, os

ROOT = os.path.dirname(os.path.abspath(__file__))
FR = os.path.join(ROOT, 'frames')
files = sorted(glob.glob(FR + '/f_*.png'))
n = len(files)
S = np.stack([np.asarray(Image.open(f).convert('RGB').resize((135, 94), Image.BILINEAR), dtype=np.float32).mean(axis=2) for f in files])
d = np.abs(S[1:] - S[:-1]).mean(axis=(1, 2))
print('consecutive diff per frame i->i+1 (frame numbers 1-based):')
line = []
for i in range(n - 1):
    tag = 'CUT' if d[i] > 35 else ('hold' if d[i] < 0.6 else '')
    line.append('%d:%.1f%s' % (i + 1, d[i], ('[' + tag + ']') if tag else ''))
print('  '.join(line))
for lag in (19, 20, 21, 22, 23):
    dd = np.abs(S[lag:] - S[:-lag]).mean(axis=(1, 2))
    print('lag %d: near-identical pairs (<1.0): %d of %d' % (lag, int((dd < 1.0).sum()), len(dd)))
# per-frame lag-20 / lag-21 diffs to see where they break
for lag in (20, 21):
    dd = np.abs(S[lag:] - S[:-lag]).mean(axis=(1, 2))
    bad = [(i + 1, round(float(dd[i]), 1)) for i in range(len(dd)) if dd[i] > 3.0]
    print('lag %d non-matching starts (frame: diff): %s' % (lag, bad))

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

sheet(list(range(0, 12)), os.path.join(ROOT, 'sheets', 'a_001_012.jpg'))
sheet(list(range(18, 30)), os.path.join(ROOT, 'sheets', 'b_019_030.jpg'))
sheet(list(range(80, 92)), os.path.join(ROOT, 'sheets', 'c_081_092.jpg'))
