"""Assemble the 12 drawings into a looping 1920x1080 video and verify it.

usage: python3 make_video.py <name> [...]
Each drawing is held for HOLD frames (animated on twos); one cycle = 12 drawings.
"""
import subprocess, sys, os
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, 'out')
FPS, HOLD, CYCLES = 24, 2, 10


def make(name):
    frames = [Image.open('%s/%s_%02d.png' % (OUT, name, k)).convert('RGB') for k in range(12)]
    W, H = frames[0].size
    dst = '%s/%s_12_styles.mp4' % (OUT, name)
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS), '-i', '-',
           '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p',
           '-c:v', 'libx264', '-preset', 'slow', '-crf', os.environ.get('CRF', '12'), '-colorspace', 'bt709', '-color_primaries', 'bt709',
           '-color_trc', 'bt709', '-color_range', 'tv', '-movflags', '+faststart', dst]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for _ in range(CYCLES):
        for fr in frames:
            for _ in range(HOLD):
                p.stdin.write(fr.tobytes())
    p.stdin.close()
    rc = p.wait()
    src = [np.asarray(f, np.float32) for f in frames]
    dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', dst, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    n, worst, prev, cuts = 0, 0.0, None, []
    size = W * H * 3
    while True:
        buf = dec.stdout.read(size)
        if len(buf) < size:
            break
        fr = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        mse = ((fr.astype(np.float32) - src[(n // HOLD) % 12]) ** 2).mean()
        worst = max(worst, mse)
        if prev is not None:
            cuts.append(int(np.abs(fr.astype(np.int16) - prev.astype(np.int16)).mean()))
        prev = fr.copy()
        n += 1
    dec.wait()
    luma = [float(np.asarray(f.convert('L')).mean()) for f in frames]
    print('%s: ffmpeg rc %d, %d frames, %.2f s, %.1f MB, worst PSNR %.1f dB' % (name, rc, n, n / FPS, os.path.getsize(dst) / 1e6, 10 * np.log10(255 ** 2 / worst)))
    print('  held-frame diff max (expect 0): %d | style-change diff min %d max %d' % (max(cuts[0::2]), min(cuts[1::2]), max(cuts[1::2])))
    print('  mean luma per drawing:', ' '.join('%d' % v for v in luma))
    print('  largest luma step between neighbouring drawings: %d' % max(abs(luma[i] - luma[i - 1]) for i in range(12)))


if __name__ == '__main__':
    for name in sys.argv[1:]:
        make(name)
