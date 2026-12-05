"""Assemble the 12 drawings into the looping video.

Each drawing is held for HOLD frames (animated on twos). One cycle = 12 drawings.
"""
import os, subprocess
import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
FPS, HOLD, CYCLES = 24, 2, 10
frames = [Image.open('%s/slot_%02d.png' % (OUT, k)).convert('RGB') for k in range(12)]
W, H = frames[0].size
seq = [k for _ in range(CYCLES) for k in range(12) for _ in range(HOLD)]
dst = '%s/cat_run_12_styles.mp4' % OUT
cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
       '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p',
       '-c:v', 'libx264', '-preset', 'slow', '-crf', '14', '-colorspace', 'bt709', '-color_primaries', 'bt709',
       '-color_trc', 'bt709', '-color_range', 'tv', '-movflags', '+faststart', dst]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for k in seq:
    p.stdin.write(frames[k].tobytes())
p.stdin.close()
rc = p.wait()
print('ffmpeg exit', rc, 'frames written', len(seq), '->', dst)
