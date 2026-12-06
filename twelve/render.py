"""Render the 12 drawings of a video (pose x style) and a contact sheet.

usage: python3 render.py <name> [supersample] [slot ...]
"""
import sys, time, os, importlib
import numpy as np
from PIL import Image, ImageDraw
from paint import Grid

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'out')
W, H = 1920, 1080


def render_slot(rig, styles, k, s):
    pose = rig.POSES[k]
    g = Grid(s)
    f = rig.fields(g, pose)
    img = np.empty((H * s, W * s, 3), np.float32)
    img[:] = 0.9
    rng = np.random.default_rng(100 + k)
    img = styles.STYLES[k][1](img, g, f, pose, rng)
    out = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
    if s != 1:
        out = out.resize((W, H), Image.LANCZOS)
    return out


def sheet(frames, names, path, cols=4, tw=640):
    th = int(tw * H / W)
    rows = (len(frames) + cols - 1) // cols
    im = Image.new('RGB', (cols * tw, rows * th), (30, 30, 30))
    dr = ImageDraw.Draw(im)
    for k, fr in enumerate(frames):
        x, y = (k % cols) * tw, (k // cols) * th
        im.paste(fr.resize((tw, th), Image.LANCZOS), (x, y))
        dr.rectangle([x, y, x + 210, y + 16], fill=(0, 0, 0))
        dr.text((x + 4, y + 2), '%02d %s' % (k, names[k]), fill=(255, 255, 0))
    im.save(path, quality=92)
    print('wrote', path, im.size)


if __name__ == '__main__':
    name = sys.argv[1]
    s = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    only = [int(a) for a in sys.argv[3:]]
    rig = importlib.import_module(name + '_rig')
    styles = importlib.import_module(name + '_styles')
    os.makedirs(OUT, exist_ok=True)
    frames, names = [], []
    for k in range(12):
        if only and k not in only:
            continue
        t0 = time.time()
        fr = render_slot(rig, styles, k, s)
        fr.save('%s/%s_%02d.png' % (OUT, name, k))
        frames.append(fr); names.append(styles.STYLES[k][0])
        lum = np.asarray(fr.convert('L')).mean()
        print('slot %2d %-22s %.1fs  mean luma %.0f' % (k, styles.STYLES[k][0], time.time() - t0, lum))
    if only:
        frames, names = [], []
        for k in range(12):
            p = '%s/%s_%02d.png' % (OUT, name, k)
            if os.path.exists(p):
                frames.append(Image.open(p).convert('RGB')); names.append(styles.STYLES[k][0])
    if len(frames) == 12:
        sheet(frames, names, '%s/%s_sheet.jpg' % (OUT, name))
