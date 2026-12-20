#!/usr/bin/env python3
"""fm_ab.py TABLE.pkl OUTDIR IDX[,IDX...] — A/B MP3s per sample: the original sample, 0.4 s silence, the FM model (both at
the sample's own c5speed; looped samples play their loop / the model holds its envelope, ~2.5 s)."""
import os
import pickle
import subprocess
import sys
import wave

sys.path[:0] = [os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')), os.path.dirname(os.path.abspath(__file__))]  # the package's mod2glsl/ + this folder
import numpy as np  # noqa: E402
import fm_bake as fb  # noqa: E402

res = pickle.load(open(sys.argv[1], 'rb'))
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
for idx in [int(v) - 1 for v in sys.argv[3].split(',')]:
    s, recs, tier = res[idx]
    r = recs['fm']
    if r is None:
        print('no fm record for', idx + 1)
        continue
    x = s['data'] / 128.0
    rate = int(s['c5_speed'])
    ls, ll = s['loop_start'], s['loop_len']
    if ll > 2:
        n = int(2.5 * rate)
        reps = int(np.ceil((n - ls) / ll)) + 1
        xo = np.concatenate([x[:ls + ll]] + [x[ls:ls + ll]] * reps)[:n]
        y = fb.resynth_fm(r, n, looping=True)
    else:
        n = len(x)
        xo = x
        y = fb.resynth_fm(r, n)
    gap = np.zeros(int(0.4 * rate))
    sig = np.concatenate([xo, gap, y])
    sig = sig / max(1e-9, float(np.abs(sig).max())) * 0.9
    base = '%02d_%s_orig_vs_fm' % (idx + 1, ''.join(c if c.isalnum() else '_' for c in s['name'][:16]).strip('_'))
    wp = os.path.join(out, base + '.wav')
    with wave.open(wp, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((sig * 32767).astype('<i2').tobytes())
    mp = os.path.join(out, base + '.mp3')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', wp, '-ar', '44100', '-b:a', '192k', mp], check=True)
    os.remove(wp)
    print('%s  fm %.1f dB (%s), tier %s' % (mp, r['fit_snr'], r['preset'], tier))
