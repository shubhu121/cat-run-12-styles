import numpy as np
from PIL import Image, ImageDraw
import glob, os

ROOT = os.path.dirname(os.path.abspath(__file__))
FR = os.path.join(ROOT, 'frames')
files = sorted(glob.glob(FR + '/f_*.png'))

def sheet(idxs, out, cols=3, w=640):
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
    im.save(out, quality=92)
    print('wrote', out, im.size)

# cycle 1 drawings (1-based frames): 3,5,7,8,10,12,13,15,17,19,20
sheet([2, 4, 6, 7, 9, 11, 12, 14, 16, 18, 19, 22], os.path.join(ROOT, 'sheets', 'cycle1.jpg'))
# cycle 3 drawings: 44,46,48,49,51,53,54,56,57,59,60,63
sheet([43, 45, 47, 48, 50, 52, 53, 55, 56, 58, 59, 62], os.path.join(ROOT, 'sheets', 'cycle3.jpg'))

# how much of the frame changes between consecutive drawings
def load(i):
    return np.asarray(Image.open(files[i]).convert('RGB'), dtype=np.float32)
for a, b in [(3, 4), (4, 5), (6, 7), (7, 8), (9, 10), (11, 12), (12, 13), (14, 15), (16, 17), (18, 19), (19, 20), (20, 23)]:
    A, B = load(a), load(b)
    D = np.abs(A - B).max(axis=2)
    ys, xs = np.where(D > 30)
    if len(xs):
        print('f%d->f%d: changed %.1f%% of pixels; bbox x %d-%d y %d-%d' % (a + 1, b + 1, 100 * (D > 30).mean(), xs.min(), xs.max(), ys.min(), ys.max()))
