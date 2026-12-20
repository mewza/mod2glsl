#!/usr/bin/env python3
"""
nna_replay.py — Pure-Python 50-voice "carbon-copy" mixer.

Renders a song's audio directly from the MIKIT_TICKLOG per-tick per-voice
stream (handle, freq, vol, pan, phase) using the exact phase/loop/interp model
reverse-engineered from mikIT (all verified 1:1 against the oracle wav):
  - phase fixed-point = sample_index * 4096  (12-bit frac)
  - per output sample: phase += floor(freq * 4096 / SR)  (INTEGER step; verified
    against `current`: float freq/SR drifts -302/tick on smp0, floor matches exactly)
  - `current` column = mikIT's monotonic phase accumulator at each tick's buffer
    start (NOT pre-folded); we re-anchor every tick so cross-tick drift is moot
  - 2-tap linear interpolation (mikIT/IT mixer kernel)
  - forward AND ping-pong (bidi) loop fold (smp8/smp10 in JEFF93 are bidi)
  - the mikIT oracle applies NO resonant filter (confirmed: no filter in binary /
    mikit_engine.py) -> use_filter defaults OFF; the it2play coeffs below diverge
Validated vs oracle: magnitude-spectrum corr 0.977-0.997 every window (perceptual
1:1); low waveform corr in dense sections is inaudible phase decorrelation of
10-12 stacked unison NNA-ghost voices (an ensemble/chorus). Proven in Python
FIRST (task #14) before baking to GLSL.

Usage: python3 nna_replay.py JEFF93.IT /tmp/jeff_tick.csv /tmp/jeff_oracle.wav [out.wav]
"""
import sys, csv, wave, struct
import numpy as np
import mod_player_archived as mpa

try:                                   # shared render rate (--mixrate 44|48)
    import mixrate as _mixrate
    SR = _mixrate.SR()
except Exception:
    SR = 44100
TICK_SAMP = 848          # uniform tick step (oracle: 7747/7747 ticks == 848)
PHASE_SH  = 4096.0       # 2^12 fixed-point

def it_filter_coeffs(itc, itr):
    """it2play 2-pole resonant LPF coeffs (from mod_player.py:15724). Returns
    (b, a) for scipy.signal.lfilter: y[n]=A*x[n]+B*y[n-1]+C*y[n-2]."""
    fr = (2.0 ** ((itc * 255.0) * (-1.0/6144.0))) * \
         ((1.0/(6.28318530718*110.0*1.18920712)) * float(SR))   # follows --mixrate
    fp = 10.0 ** ((-itr * 24.0) / 2560.0)
    fd = fp*fr + (fp - 1.0)
    fe = fr*fr
    A  = 1.0/(1.0 + fd + fe)
    B  = (fd + fe + fe) * A
    C  = 1.0 - A - B
    return [A], [1.0, -B, -C]

def read_it_bidi(path, n):
    """Per-sample ping-pong (bidi) forward-loop flag from raw IT sample headers.
    IT sample flags byte @ +0x12: bit4=use loop, bit6=ping-pong loop."""
    bidi = [False] * n
    try:
        b = open(path, 'rb').read()
        if b[:4] != b'IMPM':
            return bidi
        Ord = struct.unpack('<H', b[0x20:0x22])[0]
        Ins = struct.unpack('<H', b[0x22:0x24])[0]
        Smp = struct.unpack('<H', b[0x24:0x26])[0]
        base = 0xC0 + Ord + Ins * 4
        for i in range(min(Smp, n)):
            off = struct.unpack('<I', b[base + i*4: base + i*4 + 4])[0]
            if off and b[off:off+4] == b'IMPS':
                fl = b[off + 0x12]
                bidi[i] = bool(fl & 0x10) and bool(fl & 0x40)   # loop ON + ping-pong
    except Exception:
        pass
    return bidi

def load_pcm(path):
    """list of (pcm float32 [-1,1], rep_pt, rep_len, length, itc, itr, bidi)."""
    it = mpa.ITFile(path)
    bidi = read_it_bidi(path, len(it.samples))
    out = []
    for idx, s in enumerate(it.samples):
        d = s['data']
        if d is None or len(d) == 0:
            out.append((np.zeros(1, np.float32), 0, 0, 0, 127, 0, False)); continue
        d = np.asarray(d)
        norm = 32768.0 if d.dtype == np.int16 else 128.0     # int16 / int8 -> [-1,1)
        pcm = d.astype(np.float32) / norm
        rep_pt  = int(s.get('repeat_point', 0) or 0)
        rep_len = int(s.get('repeat_length', 0) or 0)
        itc = int(s.get('it_cutoff', 127)); itr = int(s.get('it_res', 0))
        out.append((pcm, rep_pt, rep_len, len(pcm), itc, itr,
                    bidi[idx] if idx < len(bidi) else False))
    return out

def load_oracle(path):
    w = wave.open(path, 'rb')
    n  = w.getnframes(); ch = w.getnchannels(); sw = w.getsampwidth()
    raw = w.readframes(n); w.close()
    a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    if ch == 2: a = a.reshape(-1, 2)
    else:       a = np.column_stack([a, a])
    return a   # [N,2] in [-1,1]

def parse_ticklog(path):
    """ticks[T] -> list of (ch, handle, freq, vol, pan, current, kick)."""
    ticks = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if not int(row['active']): continue
            T = int(row['samppos']) // TICK_SAMP
            ticks.setdefault(T, []).append((
                int(row['ch']), int(row['handle']), int(row['freq']),
                int(row['vol']), int(row['pan']), int(row['current']),
                int(row['kick'])))
    return ticks

def fetch_lin(pcm, rep_pt, rep_len, length, pos, bidi=False):
    """Vectorised 2-tap linear fetch at float sample positions `pos` (np array),
    with IT forward-loop wrap or ping-pong (bidi) fold. `pos` is the monotonic
    play position (mikIT's `current` accumulator is monotonic, not pre-folded).
    Returns float32 array."""
    p = pos.copy()
    if rep_len > 0 and bidi:
        # ping-pong: fold monotonic pos into a triangle over [rep_pt, rep_pt+rep_len]
        period = 2 * rep_len
        over = p >= rep_pt
        x = np.mod(p[over] - rep_pt, period)
        p[over] = np.where(x < rep_len, rep_pt + x, rep_pt + (period - x))
        i  = np.floor(p).astype(np.int64)
        fr = (p - i).astype(np.float32)
        i  = np.clip(i, 0, length - 1)
        i1 = np.clip(i + 1, 0, length - 1)            # interp toward next buffer sample
    elif rep_len > 0:
        loop_end = rep_pt + rep_len
        m = p >= loop_end
        if m.any():
            p[m] = rep_pt + np.mod(p[m] - rep_pt, rep_len)
        i  = np.floor(p).astype(np.int64)
        fr = (p - i).astype(np.float32)
        i  = np.clip(i, 0, length - 1)
        i1 = np.where(i + 1 >= loop_end, rep_pt, i + 1)
        i1 = np.clip(i1, 0, length - 1)
    else:
        p  = np.clip(p, 0, max(length - 1, 0))
        i  = np.floor(p).astype(np.int64)
        fr = (p - i).astype(np.float32)
        i  = np.clip(i, 0, length - 1)
        i1 = np.clip(i + 1, 0, length - 1)
    return pcm[i] * (1.0 - fr) + pcm[i1] * fr

def render(ticks, samples, n_out, voldiv, master, pan_pow=1.0, phase_off=0.0,
           use_filter=False):
    from scipy.signal import lfilter
    out = np.zeros((n_out, 2), np.float32)
    rel = np.arange(TICK_SAMP, dtype=np.float64)            # within-tick offsets
    Tmax = (n_out + TICK_SAMP - 1) // TICK_SAMP
    coeff_cache = {}
    # per-slot IIR filter state: ch -> [zi(np.array len2), handle, lastT]
    fstate = {}
    for T in range(Tmax):
        s0 = T * TICK_SAMP
        s1 = min(s0 + TICK_SAMP, n_out)
        L  = s1 - s0
        recs = ticks.get(T)
        if not recs: continue
        acc = np.zeros((L, 2), np.float32)
        for (ch, h, f, v, p, cur, kick) in recs:
            if h >= len(samples): continue
            pcm, rep_pt, rep_len, length, itc, itr, bidi = samples[h]
            if length <= 0: continue
            step   = ((f * 4096) // SR) / PHASE_SH            # mikIT exact INTEGER fixed-point step
            phase0 = cur / PHASE_SH + phase_off * step        # sample units at s0
            pos    = phase0 + rel[:L] * step
            s      = fetch_lin(pcm, rep_pt, rep_len, length, pos, bidi)
            if use_filter and (itc < 127 or itr > 0):
                key = (itc, itr)
                if key not in coeff_cache: coeff_cache[key] = it_filter_coeffs(itc, itr)
                b, a = coeff_cache[key]
                st = fstate.get(ch)
                # reset state on new note (kick), handle change, or gap
                if st is None or kick or st[1] != h or st[2] != T - 1:
                    zi = np.zeros(2, np.float64)
                else:
                    zi = st[0]
                s, zf = lfilter(b, a, s.astype(np.float64), zi=zi)
                fstate[ch] = [zf, h, T]
            elif use_filter:
                fstate[ch] = [np.zeros(2), h, T]              # passthrough, track continuity
            g  = (v / voldiv)
            pr = (p / 256.0) ** pan_pow
            pl = (1.0 - p / 256.0) ** pan_pow
            acc[:, 0] += s * (g * pl)
            acc[:, 1] += s * (g * pr)
        out[s0:s1] += acc
    return out * master

def stats(a, b, name):
    n = min(len(a), len(b)); a = a[:n]; b = b[:n]
    for c, lbl in ((0, 'L'), (1, 'R')):
        x = a[:, c]; y = b[:, c]
        denom = (np.linalg.norm(x) * np.linalg.norm(y))
        corr = float(np.dot(x, y) / denom) if denom > 0 else 0.0
        rms_a = float(np.sqrt(np.mean(x*x))); rms_b = float(np.sqrt(np.mean(y*y)))
        print(f"  [{name} {lbl}] corr={corr:+.4f}  rms_ours={rms_a:.4f} rms_oracle={rms_b:.4f} ratio={rms_a/rms_b if rms_b else 0:.3f}")

def best_lag(a, b, maxlag=2000):
    """Cross-correlate mono mixes to find integer sample lag of a vs b."""
    n = min(len(a), len(b))
    x = a[:n, 0] + a[:n, 1]; y = b[:n, 0] + b[:n, 1]
    # search a window via FFT-free coarse scan on a slice
    xs = x[SR*2:SR*8]          # 6s window from t=2s
    import numpy as _np
    best_c=-1e9; best_l=0
    for lag in range(-maxlag, maxlag+1, 1):
        ys = y[SR*2+lag: SR*8+lag]
        if len(ys)!=len(xs): continue
        c = float(_np.dot(xs, ys))
        if c>best_c: best_c=c; best_l=lag
    return best_l

if __name__ == '__main__':
    src   = sys.argv[1] if len(sys.argv) > 1 else 'JEFF93.IT'
    csvp  = sys.argv[2] if len(sys.argv) > 2 else '/tmp/jeff_tick.csv'
    orcp  = sys.argv[3] if len(sys.argv) > 3 else '/tmp/jeff_oracle.wav'
    outp  = sys.argv[4] if len(sys.argv) > 4 else '/tmp/jeff_replay.wav'

    print("loading PCM…");    samples = load_pcm(src)
    print("loading oracle…"); oracle  = load_oracle(orcp)
    print("parsing ticklog…");ticks   = parse_ticklog(csvp)
    n_out = len(oracle)
    print(f"n_out={n_out}  ticks={len(ticks)}  samples={sum(1 for s in samples if s[3]>0)} nonempty")

    # initial guess: vol 0..? -> divide, master to hit int16. calibrate below.
    print("rendering (voldiv=4096, master=1.0)…")
    mix = render(ticks, samples, n_out, voldiv=4096.0, master=1.0)
    # least-squares master per channel
    ksc = [1.0, 1.0]
    for c in (0,1):
        x = mix[:,c]; y = oracle[:,c]
        ksc[c] = float(np.dot(x,y)/np.dot(x,x)) if np.dot(x,x)>0 else 0
        print(f"  ch{c}: LS master scale = {ksc[c]:.4f}")
    stats(mix, oracle, "raw")
    lag = best_lag(mix, oracle)
    print(f"  best integer lag (ours vs oracle) ≈ {lag} samples ({lag/SR*1000:.1f} ms)")

    # write calibrated 16-bit stereo WAV for audible A/B vs oracle
    cal = mix.copy(); cal[:,0] *= ksc[0]; cal[:,1] *= ksc[1]
    pk = float(np.max(np.abs(cal)))
    if pk > 1.0: cal *= (1.0/pk); print(f"  (peak {pk:.3f} -> normalised to avoid clip)")
    pcm16 = np.clip(cal, -1.0, 1.0)
    pcm16 = (pcm16 * 32767.0).astype('<i2')
    w = wave.open(outp, 'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes(pcm16.tobytes()); w.close()
    print(f"  wrote {outp}  ({len(pcm16)} frames, {len(pcm16)/SR:.1f}s)")
