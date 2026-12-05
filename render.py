"""Render the 12 drawings (pose x style) and a contact sheet."""
import sys, time, os
import numpy as np
from PIL import Image, ImageDraw
from rig import W, H, Grid, POSES, cat_fields
from styles import STYLES, BG

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')


def render_slot(k, s=2):
    pose = POSES[k]
    g = Grid(s)
    f = cat_fields(g, pose)
    img = np.empty((int(H * s), int(W * s), 3), np.float32)
    img[:] = BG
    rng = np.random.default_rng(100 + k)
    img = STYLES[k][1](img, g, f, pose, rng)
    out = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
    if s != 1:
        out = out.resize((W, H), Image.LANCZOS)
    return out


def sheet(frames, path, cols=4, tw=480):
    th = int(tw * H / W)
    rows = (len(frames) + cols - 1) // cols
    im = Image.new('RGB', (cols * tw, rows * th), (30, 30, 30))
    dr = ImageDraw.Draw(im)
    for k, fr in enumerate(frames):
        x, y = (k % cols) * tw, (k // cols) * th
        im.paste(fr.resize((tw, th), Image.LANCZOS), (x, y))
        dr.rectangle([x, y, x + 190, y + 16], fill=(0, 0, 0))
        dr.text((x + 4, y + 2), '%02d %s' % (k, STYLES[k][0]), fill=(255, 255, 0))
    im.save(path, quality=92)
    print('wrote', path, im.size)


if __name__ == '__main__':
    s = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    only = [int(a) for a in sys.argv[2:]]
    os.makedirs(OUT, exist_ok=True)
    frames = []
    for k in range(12):
        if only and k not in only:
            continue
        t0 = time.time()
        fr = render_slot(k, s)
        fr.save('%s/slot_%02d.png' % (OUT, k))
        frames.append(fr)
        m = np.asarray(fr.convert('L')) < 200
        ys, xs = np.where(m[100:620, 100:980])
        print('slot %2d %-14s %.1fs  dark bbox x %d-%d y %d-%d' % (k, STYLES[k][0], time.time() - t0, xs.min() + 100, xs.max() + 100, ys.min() + 100, ys.max() + 100))
    if not only:
        sheet(frames, OUT + '/sheet.jpg')
