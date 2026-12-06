"""2x2 sheet of frames decoded from an MP4: python3 mp4quad.py <name> <i0> <i1> <i2> <i3>"""
import sys, subprocess
import numpy as np
from PIL import Image
name = sys.argv[1]
ids = [int(a) for a in sys.argv[2:6]]
V = '/workspace/twelve/out/%s_12_styles.mp4' % name
sel = '+'.join('eq(n\\,%d)' % i for i in ids)
raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', V, '-vf', "select='%s'" % sel, '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
fr = np.frombuffer(raw, np.uint8).reshape(-1, 1080, 1920, 3)
im = Image.new('RGB', (1920, 1080))
for k, i in enumerate(ids):
    im.paste(Image.fromarray(fr[k]).resize((960, 540), Image.LANCZOS), ((k % 2) * 960, (k // 2) * 540))
im.save('/workspace/twelve/out/%s_mp4quad.jpg' % name, quality=92)
print('wrote', name, 'frames', ids, 'decoded', len(fr))
