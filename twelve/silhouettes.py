"""Silhouette sheet for a rig: python3 silhouettes.py <name>"""
import sys, importlib
import numpy as np
from PIL import Image, ImageDraw
from paint import Grid
name = sys.argv[1]
rig = importlib.import_module(name + '_rig')
cols, tw, th = 4, 640, 360
sheet = Image.new('RGB', (cols * tw, 3 * th), (245, 238, 220))
dr = ImageDraw.Draw(sheet)
for k, pose in enumerate(rig.POSES):
    g = Grid(1)
    f = rig.fields(g, pose)
    a = np.clip(0.5 - f['d'], 0, 1)[..., None]
    far = (np.clip(0.5 - f['d_far'], 0, 1)[..., None] * (1 - a)) if 'd_far' in f else 0
    img = np.array([245, 238, 220], np.float32) * (1 - a - far) + np.array([34, 30, 36], np.float32) * a + np.array([120, 112, 110], np.float32) * far
    im = Image.fromarray(img.astype(np.uint8)).resize((tw, th), Image.LANCZOS)
    x, y = (k % cols) * tw, (k // cols) * th
    sheet.paste(im, (x, y))
    dr.rectangle([x, y, x + 200, y + 16], fill=(0, 0, 0))
    dr.text((x + 4, y + 2), 'slot %d  %s' % (k, pose['name']), fill=(255, 255, 0))
sheet.save('/workspace/twelve/out/%s_silhouettes.jpg' % name, quality=92)
print('ok', name)
