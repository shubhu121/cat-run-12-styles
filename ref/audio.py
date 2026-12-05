import os, subprocess, numpy as np
raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reel.mp4'), '-ac', '1', '-ar', '22050', '-f', 's16le', '-'], capture_output=True).stdout
x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
sr = 22050
print('audio seconds %.2f  peak %.3f  rms %.3f' % (len(x) / sr, np.abs(x).max(), np.sqrt((x ** 2).mean())))
hop = 512
n = len(x) // hop
rms = np.sqrt((x[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
env = np.maximum(0, np.diff(rms, prepend=rms[0]))
env = env - env.mean()
ac = np.correlate(env, env, 'full')[len(env) - 1:]
fps = sr / hop
lags = np.arange(len(ac)) / fps
m = (lags > 0.25) & (lags < 1.6)
best = lags[m][np.argsort(ac[m])[::-1][:6]]
print('strongest onset periodicities (s):', np.round(best, 3))
print('  -> as BPM:', np.round(60 / best, 1))
print('cycle length in reference: 0.858 s = 70.0 BPM; half cycle 0.429 s = 140 BPM')
# energy per video frame
fr = 22050 / 24
e = [np.sqrt((x[int(i * fr):int((i + 1) * fr)] ** 2).mean()) for i in range(int(len(x) / fr))]
print('per-frame rms (first 72 frames):', ' '.join('%.2f' % v for v in e[:72]))
