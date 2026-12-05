import numpy as np
from PIL import Image, ImageDraw
import glob, os

ROOT = os.path.dirname(os.path.abspath(__file__))
FR = os.path.join(ROOT, 'frames')
files = sorted(glob.glob(FR + '/f_*.png'))
canon = [1, 3, 5, 7, 8, 10, 12, 13, 15, 17, 19, 20]
names = ['navy', 'yellow', 'green', 'skeleton', 'maroon', 'geo', 'gold', 'swirl', 'purple', 'teal', 'brown', 'pink']
X0, X1, Y0, Y1 = 250, 870, 170, 600
tiles = []
for fr in canon:
    im = Image.open(files[fr - 1]).convert('RGB')
    a = np.asarray(im, dtype=np.float32)
    bg = np.array([253, 243, 220], np.float32)
    # background colour = most common colour
    flat = a.reshape(-1, 3).astype(np.uint8)
    vals, counts = np.unique(flat, axis=0, return_counts=True)
    bgc = vals[counts.argmax()]
    d = np.abs(a - bgc.astype(np.float32)).max(axis=2)
    m = d > 40
    m[:, :X0] = False; m[:, X1:] = False; m[:Y0, :] = False; m[Y1:, :] = False
    ys, xs = np.where(m)
    print('f%03d %-8s bg=%s  cat bbox x %d-%d (w %d)  y %d-%d (h %d)' % (fr, names[canon.index(fr)], bgc.tolist(), xs.min(), xs.max(), xs.max() - xs.min(), ys.min(), ys.max(), ys.max() - ys.min()))
    tiles.append(im.crop((X0, Y0, X1, Y1)))
cols = 3
w, h = X1 - X0, Y1 - Y0
rows = 4
sheet = Image.new('RGB', (cols * w, rows * h), (30, 30, 30))
dr = ImageDraw.Draw(sheet)
for k, t in enumerate(tiles):
    x, y = (k % cols) * w, (k // cols) * h
    sheet.paste(t, (x, y))
    dr.rectangle([x, y, x + 150, y + 16], fill=(0, 0, 0))
    dr.text((x + 4, y + 2), 'slot %d  %s  f%03d' % (k, names[k], canon[k]), fill=(255, 255, 0))
sheet.save(os.path.join(ROOT, 'sheets', 'poses12.jpg'), quality=92)
print('wrote poses12.jpg', sheet.size)
# shadow: look at a row band below the cat in a plain style frame
a = np.asarray(Image.open(files[7]).convert('RGB'), dtype=np.float32)
band = a[540:600, 300:800]
d = np.abs(band - bgc.astype(np.float32)).max(axis=2) > 40
ys, xs = np.where(d)
print('shadow band bbox in f008: x %d-%d y %d-%d' % (xs.min() + 300, xs.max() + 300, ys.min() + 540, ys.max() + 540))
cols_ = band[d]
print('shadow mean colour', cols_.mean(axis=0).round().astype(int).tolist())
