#!/usr/bin/env python3
"""sf_bake.py — SOURCE-FILTER tier for mod2glsl --modal.
A tonal sample becomes: oscillator (saw/square/pulse25/pulse12/tri/sine) x analytic resonant
filter |H(f; fc(t), Q)| whose cutoff sweeps fc0->fc1 exponentially x 12-knot amplitude envelope
(modal_bake knot scheme, shared modalKnots array) x optional post soft-clip drive, up to 3 notes
(chords). Rendered ADDITIVELY in the shader by sfSample() — stateless, so ShaderToy-safe (a sound
shader has no IIR state). ~24-34 bytes of parameters per sample vs 300-700 B partial tables.
Fit: per-frame harmonic amplitudes -> grid least-squares over (osc, filter, Q) for cutoff(t) ->
curve_fit exponential sweep -> candidate rendered with the CPU twin resynth_sf() (bit-faithful to
the shader incl. knot companding) -> selected by spectral SNR, same metric as modal_bake."""
import numpy as np
from scipy.optimize import curve_fit
import modal_bake as mb

SR = mb.FIT_SR; NK = mb.NK
OSCS  = ['saw', 'square', 'pulse25', 'pulse12', 'tri', 'sine']
FILTS = ['LP2', 'LP4', 'BP2', 'HP2', 'NONE']
QS    = [0.71, 1.0, 1.5, 2.5, 4.0, 6.0]   # Q > 6 removed 2026-09-12: a sharp resonance riding a fixed fc sweep under a
                                          # sliding (legato) pitch = wah / 'farting synth' (user, ice frontier 0:35, smp 8 Q16);
                                          # the cap cost 0.0 dB on the samples that had picked Q16-40 and gained 1 dB on smp 8
Q_MAX = 6.0
DDSP  = True             # gradient refinement of the grid winner (ddsp_refine.py, torch); mod_player --no-ddsp turns it off
SPREAD = 0.6             # oscillator PANNING (user 2026-09-12 'more panning effects w/ oscillators'): stack pan positions
                         # scaled by this (0 = mono voices as before); mod_player --modal-spread W. Side = pan-weighted stacks
                         # -> the engine's per-voice side channel (L += 0.5 side, R -= 0.5 side). Basses (f0 < 100 Hz) stay centred.
AUTOPAN_HZ = 0.35        # slow auto-pan for single-stack voices >= 100 Hz that have no LFO of their own
FCS   = np.geomspace(40.0, SR / 2 * 0.98, 72)
MAXN  = 48              # harmonics per note (shader SF_MAXN)
MIN_SNR = 3.5           # keep gate, dB (user-calibrated 2026-09-07: slides at 3.7-9.7 dB approved)
TOL_VS_MODAL = 2.0      # prefer source-filter when within this many dB of the partial model
DRIVES = [1.5, 3.0, 6.0]
HARM_FLOOR = 0.08       # skip obvious noise/voice quickly

def _stft(x, n, hop):
    while len(x) < n + 2 * hop and n > 256: n //= 2; hop = max(16, n // 8)
    w = np.hanning(n); F = 1 + max(0, (len(x) - n) // hop)
    return np.abs(np.fft.rfft(np.stack([x[i*hop:i*hop+n] * w for i in range(F)]), axis=1)), n, hop
def _src_amp(osc, n):
    """harmonic-n amplitude of the oscillator, n=1 -> 1.0 (matches shader sfOsc exactly)"""
    n = float(n)
    if osc == 'saw': return 1.0 / n
    if osc == 'square': return 1.0 / n if int(n) % 2 == 1 else 0.0
    if osc == 'pulse25': return abs(np.sin(0.78539816 * n)) / n * 1.41421356
    if osc == 'pulse12': return abs(np.sin(0.39269908 * n)) / n * 2.61312593
    if osc == 'tri': return 1.0 / (n * n) if int(n) % 2 == 1 else 0.0
    return 1.0 if n < 1.5 else 0.0
def _filt(kind, f, fc, Q):
    r = f / fc; d = np.sqrt((1 - r**2)**2 + (r / Q)**2) + 1e-9
    if kind == 'LP2': return 1 / d
    if kind == 'LP4': return 1 / d**2
    if kind == 'HP2': return r**2 / d
    if kind == 'BP2': return (r / Q) / d
    return np.ones(np.shape(r))
def _parab(m, i):
    a, b, c = m[i-1], m[i], m[i+1]; d = a - 2*b + c; p = 0.5 * (a - c) / d if abs(d) > 1e-12 else 0.0
    return (i + p, b - 0.25 * (a - c) * p) if abs(p) < 1 else (float(i), b)
def _refine_f0(m, bw, f0g):
    est = []
    for k in range(1, 5):
        i = int(round(k * f0g / bw))
        if 1 <= i < len(m) - 1 and m[i] > 0.03 * m.max():
            b, a = _parab(m, i); est.append((b * bw / k, a))
    return sum(f * w for f, w in est) / sum(w for _, w in est) if est else f0g
def _chord_notes(m, bw, f0g):
    lo = int(600 / bw); seg = m[1:lo]
    idx = np.where((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]) & (seg[1:-1] > 0.15 * seg.max()))[0] + 2
    ref = m[int(round(f0g / bw))] + 1e-9; notes = [(1.0, f0g)]
    for i in sorted(idx, key=lambda j: -m[j]):
        f = _parab(m, i)[0] * bw
        if any(abs(f / (k * f0) - 1) < 0.05 for _, f0 in notes for k in range(1, 16)): continue
        if f < f0g * 0.8 and abs(f0g / f - round(f0g / f)) < 0.05: continue
        j = int(round(2 * f / bw))
        if j < len(m) - 1 and m[j-1:j+2].max() > 0.1 * m[i]:
            notes.append((float(np.clip(m[i] / ref, 0.1, 3.0)), f))
        if len(notes) >= 3: break
    return notes
FM_K = 8                 # 2-op FM: sidebands k = -FM_K..FM_K (shader SF_FMK)
MODE_NAMES = {0: '', 1: 'ring', 2: 'fm', 3: 'lfo'}   # 3: pitch LFO (vibrato/chorus) on the oscillator stacks

def _bessel_j(k, x):
    """J_k(x) exactly as the shader computes it: power series, 8 terms (x <= ~4, |k| <= FM_K)."""
    k = abs(int(k)); s = 0.0; h = 0.5 * x
    for m in range(8):
        fm = 1.0; fk = 1.0
        for i in range(1, m + 1): fm *= i
        for i in range(1, m + k + 1): fk *= i
        s += ((-1.0) ** m) * (h ** (2 * m + k)) / (fm * fk)
    return s

def _partials(f0_cps, notes_rl, osc, mode2=0, r2=0.0, fmI=0.0):
    """(f_cps, signed amp) list mirroring the shader's sfSample enumeration.
    mode2 0: additive notes — each note (ratio, level[, osc]) is its own oscillator stack (dual/triple
            oscillator: detuned unison, sub-osc, octave/fifth stack, mixed waveforms);
    mode2 1: RING modulation — osc1's harmonics x a sine at f0*r2 -> pairs at f*n +- f0*r2, half amp;
    mode2 2: 2-op FM — sine carrier f0, sine modulator f0*r2, index fmI -> f0*(1 + k*r2), J_k(fmI)."""
    out = []
    if mode2 == 1:
        fm = f0_cps * r2
        for n in range(1, MAXN + 1):
            f = f0_cps * n
            if f > 0.49: break
            a = _src_amp(osc, n)
            if a < 1e-4: continue
            fa = f + fm; fb = f - fm
            if fa < 0.49: out.append((fa, 0.5 * a))
            if abs(fb) > 1e-6 and abs(fb) < 0.49: out.append((abs(fb), 0.5 * a * (1.0 if fb > 0 else -1.0)))
        return out
    if mode2 == 2:
        for k in range(-FM_K, FM_K + 1):
            f = f0_cps * (1.0 + k * r2)
            if f <= 1e-6 or f > 0.49: continue
            a = _bessel_j(k, fmI) * (1.0 if (k >= 0 or k % 2 == 0) else -1.0)   # J_-k = (-1)^k J_k
            if abs(a) < 1e-4: continue
            out.append((f, a))
        return out
    for note in [(1.0, 1.0, osc)] + [tuple(nn) for nn in notes_rl]:
        ratio, lvl = note[0], note[1]; o = note[2] if len(note) > 2 else osc
        f0 = f0_cps * ratio
        for n in range(1, MAXN + 1):
            f = f0 * n
            if f > 0.49: break
            a = _src_amp(o, n)
            if a < 1e-4: continue
            out.append((f, a * lvl))
    return out

def _spec_snr_long(x, y):
    """ONE long Hann-window magnitude spectrum over the whole signal (bins ~ sr/len): resolves detuned
    oscillator PAIRS (0.3-1.5 % apart) that the 2048-point frame metric merges into one bin, and is
    blind to the beat PHASE (which no fit can align). Used with the frame metric to score dual-osc fits."""
    x = np.asarray(x, float); y = np.asarray(y, float); n = min(len(x), len(y)); w = np.hanning(n)
    X = np.abs(np.fft.rfft(x[:n] * w)); Y = np.abs(np.fft.rfft(y[:n] * w))
    return 10.0 * np.log10(float((X ** 2).sum()) / (float(((X - Y) ** 2).sum()) + 1e-12))
def _amps_at(M, n, freqs_hz):
    bw = SR / n; b = np.clip(np.round(np.array(freqs_hz) / bw).astype(int), 1, M.shape[1] - 2)
    return np.maximum.reduce([M[:, b-1], M[:, b], M[:, b+1]])
def _fit_hyp(A, freqs, S, fk, Ew):
    logA = np.log(A + 1e-9); W = np.sqrt(A / (A.max(1, keepdims=True) + 1e-9)) * Ew[:, None]
    best = None
    for Q in QS:
        H = np.log(np.stack([_filt(fk, freqs, fc, Q) for fc in FCS]) + 1e-9)
        logSH = np.log(S + 1e-9)[None, :] + H
        d = logA[:, None, :] - logSH[None, :, :]; w = W[:, None, :]; ws = w.sum(2) + 1e-9
        g = (d * w).sum(2) / ws; e = (((d - g[..., None])**2) * w).sum(2) / ws
        c = e.argmin(1); err = (e[np.arange(len(c)), c] * Ew).sum() / (Ew.sum() + 1e-9)
        if best is None or err < best[0]: best = (err, Q, FCS[c], g[np.arange(len(c)), c])
    return best
def _sweep(t, fc0, fc1, tau): return np.log(fc1 + (fc0 - fc1) * np.exp(-t / tau))
def _fit_sweep(tf, fc):
    try:
        p, _ = curve_fit(_sweep, tf, np.log(fc), p0=(fc[0], fc[-1], max(tf[-1] / 3, 1e-3)),
                         bounds=([20, 20, 1e-3], [SR / 2, SR / 2, 10]), maxfev=4000)
        return p
    except Exception: return None
def _compand1(kv):
    scale = max(float(kv.max()), 1e-9)
    q = np.clip(np.round(255.0 * np.cbrt(kv / scale)), 0, 255).astype(np.uint32)
    words = np.array([q[0] | (q[1] << 8) | (q[2] << 16) | (q[3] << 24),
                      q[4] | (q[5] << 8) | (q[6] << 16) | (q[7] << 24),
                      q[8] | (q[9] << 8) | (q[10] << 16) | (q[11] << 24)], dtype=np.uint32)
    return scale, words

def _stack_list(rec):
    return [(1.0, 1.0, rec['osc'])] + [tuple(nn) if len(nn) > 2 else (nn[0], nn[1], rec['osc']) for nn in rec['notes']]

def resynth_sf(rec, n, side=False):
    """CPU twin of the shader's sfVoice(si, P, false): .x mono (side=False) or .y the pan-weighted SIDE signal
    (side=True) for P = 0..n-1. Side = sum over stacks of (pan_j + autopan(P)) * stack_j, same drive gain as mono."""
    P = np.arange(n, dtype=float); te = P * rec['rate_scale']
    u = np.clip(np.log2(np.maximum(te, rec['kt0']) / rec['kt0']) * rec['kK2'], 0.0, 11.0)
    j0 = np.minimum(u, 10.0).astype(int); fw = u - j0; fw = fw * fw * (3.0 - 2.0 * fw)
    w = rec['env_words']
    b = np.array([((int(w[j >> 2]) >> (8 * (j & 3))) & 255) for j in range(NK)]) / 255.0
    env = (b[j0]**3 * (1.0 - fw) + b[j0 + 1]**3 * fw) * rec['env_scale']
    fc = rec['fc1_cps'] + (rec['fc0_cps'] - rec['fc1_cps']) * np.exp(-P * rec['ktau'])
    m2 = rec.get('mode2', 0); pans = (list(rec.get('pans', [])) + [0.0, 0.0, 0.0])[:3]; ap = rec.get('autopan', (0.0, 0.0, 0.0))
    apw = ap[0] * np.sin(2.0 * np.pi * ap[1] * P + ap[2]) if ap[0] != 0.0 else 0.0
    lfo = None
    if m2 == 3:
        r_ = max(rec.get('r2', 1e-6), 1e-9); m_ = rec.get('fmI', 0.0); ph = rec.get('lfo_phase', 0.0)
        lfo = (m_ / r_) * (np.cos(2.0 * np.pi * r_ * P + ph) - np.cos(ph))
    ym = np.zeros(n); ys = np.zeros(n)
    def add(f, a, pw):
        nonlocal ym, ys
        H = _filt(rec['filt'], f, fc, rec['Q']) if rec['filt'] != 'NONE' else 1.0
        s = a * H * np.sin(2.0 * np.pi * f * P - (f * lfo if lfo is not None else 0.0))
        ym += s
        if side: ys += pw * s
    if m2 in (1, 2):
        pw = pans[0] + apw
        for f, a in _partials(rec['f0_cps'], [], rec['osc'], m2, rec.get('r2', 0.0), rec.get('fmI', 0.0)): add(f, a, pw)
    else:
        for jn, (ratio, lvl, osc) in enumerate(_stack_list(rec)):
            if m2 == 3 and jn >= 2: break
            pw = pans[jn] + apw * (-1.0 if jn == 1 else 1.0)   # stack 2 moves against the others
            for f, a in _partials(rec['f0_cps'] * ratio, [], osc): add(f, a * lvl, pw)
    ym *= env; ys *= env
    if rec['drive'] > 1.0:
        g = np.tanh(rec['drive'] * ym) / np.tanh(rec['drive']) * rec['out_scale']
        ys = ys * (g / np.where(np.abs(ym) > 1e-12, ym, 1e-12)); ym = g
    return ys if side else ym

def motion_params(f0_hz, sr=SR, depth=None):
    """Per-voice auto-pan: rate 0.22-0.55 Hz and start phase hashed from f0 so voices never move in lockstep."""
    fr = (f0_hz * 0.6180339887) % 1.0; fp = (f0_hz * 0.3169) % 1.0
    return (float(SPREAD if depth is None else depth), float((0.22 + 0.33 * fr) / sr), float(6.2831853 * fp))

def assign_pans(rec, f0_hz, sr=SR):
    """Stereo placement + MOTION of the oscillator stacks (user 2026-09-12: 'more L -> R motion'). The source
    samples are mono, so this is a creative spread scaled by SPREAD: every voice >= 100 Hz auto-pans L<->R
    (depth SPREAD; LFO voices at their own LFO rate, 90 deg after the pitch wobble, others at a hashed 0.22-0.55 Hz);
    stacks are also spread statically (near-unison symmetric, interval stack opposite the main) and stack 2 moves
    AGAINST the others so a pair crosses the field. Sub-oscillators and every bass voice (f0 < 100 Hz) stay centred."""
    W = float(SPREAD); stacks = _stack_list(rec); m2 = rec.get('mode2', 0)
    pans = [0.0, 0.0, 0.0]; auto = (0.0, 0.0, 0.0)
    if W <= 0.0 or f0_hz < 100.0:
        rec['pans'] = pans; rec['autopan'] = auto; return rec
    if m2 == 3 and rec.get('r2', 0) > 0: auto = (W, float(rec['r2']), rec.get('lfo_phase', 0.0) + 1.5707963)
    else: auto = motion_params(f0_hz, sr)
    if len(stacks) >= 2 and m2 not in (1, 2):
        uni = [j for j, s in enumerate(stacks) if abs(s[0] - 1.0) < 0.05]; sub = [j for j, s in enumerate(stacks) if s[0] < 0.75]
        upi = [j for j, s in enumerate(stacks) if s[0] > 1.3]
        if len(uni) >= 2:
            for k, j in enumerate(uni): pans[j] = 0.6 * W * (-1.0 + 2.0 * k / (len(uni) - 1))
        if upi:
            for j in upi: pans[j] = 0.4 * W
            if len(uni) == 1: pans[uni[0]] = -0.4 * W
        for j in sub: pans[j] = 0.0
    rec['pans'] = [float(np.clip(p, -1.0, 1.0)) for p in pans][:3]; rec['autopan'] = (float(auto[0]), float(auto[1]), float(auto[2]))
    return rec

def _sf_score(rec, xn, y):
    """fit_snr = frame-STFT SNR (the gate-calibrated metric) lifted by at most 3 dB toward the long-window
    SNR: a correctly detuned pair scores badly frame-wise (beat phase can never align) but right in the
    long spectrum; a plain single-osc fit is ~unchanged (long ~ frame). Both kept for the log."""
    fr = float(mb._spec_snr(xn, y)); lg = float(_spec_snr_long(xn, y))
    rec['fit_snr_frame'] = fr; rec['fit_snr_long'] = lg
    rec['fit_snr'] = float(min(fr + 3.0, 0.5 * (fr + lg)) if lg > fr else fr)
    return rec['fit_snr']

# Common DUAL-oscillator setups (analog-synth practice, user 2026-09-12 "two-oscillator models, cascading,
# common dual configurations"): (label, extra notes [(ratio, level, osc|None=same)], mode2, r2, fmI).
def _dual_configs(osc):
    cfg = []
    for d in (0.003, 0.006, 0.010, 0.015):
        cfg.append((f'det{d*100:.1f}%',   [(1.0 + d, 1.0, None)], 0, 0.0, 0.0))                 # detuned unison
        cfg.append((f'super{d*100:.1f}%', [(1.0 + d, 0.8, None), (1.0 - d, 0.8, None)], 0, 0.0, 0.0))  # 3-osc spread
    for o2 in ('square', 'sine', 'saw'):
        for lvl in (0.5, 1.0):
            cfg.append((f'sub-{o2}{lvl}', [(0.5, lvl, o2)], 0, 0.0, 0.0))                       # sub-oscillator -1 oct
    cfg.append(('oct+', [(2.0, 0.5, None)], 0, 0.0, 0.0))                                        # octave stack
    cfg.append(('fifth', [(1.5, 0.7, None)], 0, 0.0, 0.0))                                       # fifth stack
    cfg.append(('oct+det', [(2.0 * 1.006, 0.5, None), (1.006, 1.0, None)], 0, 0.0, 0.0))
    for o2 in OSCS:
        if o2 != osc: cfg.append((f'mix-{o2}', [(1.0, 0.7, o2)], 0, 0.0, 0.0))                  # mixed waveforms
    for r2 in (0.5, 1.5, 2.0, 2.5, 3.0):
        cfg.append((f'ring{r2}', [], 1, r2, 0.0))                                                # ring modulation
    for r2 in (0.5, 1.0, 1.5, 2.0, 3.0):
        for I in (0.7, 1.5, 3.0):
            cfg.append((f'fm{r2}x{I}', [], 2, r2, I))                                            # 2-op FM
    return cfg

def _lfo_rate_estimate(xn, sr, f0):
    """Median spacing of the spectral components clustered around f0 and 2 f0 in ONE long FFT (>= 4 s of
    signal, loop-unrolled by the caller's xn if looped) -> LFO rate in Hz, or None when no cluster."""
    n = len(xn)
    if n < int(2 * sr): return None
    S = np.abs(np.fft.rfft(xn * np.hanning(n))); f = np.fft.rfftfreq(n, 1.0 / sr); sp = []
    for h in (1.0, 2.0):
        lo, hi = f0 * h * 0.94, f0 * h * 1.06
        idx = np.where((f > lo) & (f < hi))[0]
        if len(idx) < 5: continue
        seg = S[idx]; pk = [idx[k] for k in range(1, len(idx) - 1) if seg[k] > seg[k-1] and seg[k] >= seg[k+1] and seg[k] > 0.08 * seg.max()]
        pf = f[pk]
        sp += [b - a for a, b in zip(pf[:-1], pf[1:]) if 0.25 < b - a < 4.0]
    if len(sp) < 3: return None
    return float(np.median(sp))

def fit_sf(x, sr=SR, loop_start=0, loop_len=0):
    x = np.asarray(x, float); n = len(x)
    if n < 256: return None
    h = float(mb.harmonicity(x))
    if h < HARM_FLOOR: return None
    xn = x / (np.abs(x).max() + 1e-9)
    try: f0g = mb._f0_from_tracks(xn, sr) or mb.f0_autocorr(xn, sr, 25, 1200)
    except Exception: f0g = mb.f0_autocorr(xn, sr, 25, 1200)
    if not f0g or f0g <= 0: return None
    nfc = 4096 if n >= 8192 else 2048; Mc, nfc, _ = _stft(xn, nfc, nfc // 4); mc = Mc.mean(0); bwc = sr / nfc
    f0 = _refine_f0(mc, bwc, f0g); notes = _chord_notes(mc, bwc, f0)
    xp = x / 128.0 if np.abs(x).max() > 2.0 else x; rms_t = float(np.sqrt(np.mean(xp * xp)))
    rms_n = float(np.sqrt(np.mean(xn * xn)))
    t_hold = (loop_start + 0.5 * loop_len) / sr if (loop_len and loop_len > 2) else -1.0
    def analyze(nf):
        hop = max(16, nf // 8); M, nf, hop = _stft(xn, nf, hop); F = M.shape[0]
        tf = (np.arange(F) * hop + nf / 2) / sr; Ew = M.sum(1); Ew = Ew / (Ew.max() + 1e-9); return M, nf, tf, Ew
    def best_for(nset, oscs, nf, notes_override=None, mode2=0, r2=0.0, fmI=0.0, lfo_phase=0.0):
        M, nf, tf, Ew = analyze(nf); best = None
        notes_rl = [(f / nset[0][1], l) for l, f in nset[1:]] if notes_override is None else list(notes_override)
        for osc in oscs:
            P = _partials(nset[0][1] / sr, notes_rl, osc, 0 if mode2 == 3 else mode2, r2, fmI)
            if not P: continue
            freqs = np.array([p[0] for p in P]) * sr; S = np.abs(np.array([p[1] for p in P])); A = _amps_at(M, nf, freqs)
            for fk in FILTS:
                _, Q, fct, gt = _fit_hyp(A, freqs, S, fk, Ew)
                if fk == 'NONE': fc0 = fc1 = sr / 4; ktau = 0.0
                else:
                    p = _fit_sweep(tf, fct)
                    fc0, fc1, tau = (p if p is not None else (fct[0], fct[-1], max(tf[-1] / 3, 1e-3)))
                    ktau = 1.0 / (max(tau, 1e-4) * sr)
                t0 = max(float(tf[0]), 1e-3); t1 = max(float(tf[-1]), t0 * 1.5)
                kv = np.interp(np.geomspace(t0, t1, NK), tf, np.exp(gt), left=np.exp(gt[0]), right=np.exp(gt[-1]))
                esc, words = _compand1(kv); kK2 = 11.0 / np.log2(t1 / t0)
                rec = dict(kind='sf', osc=osc, filt=fk, Q=float(Q), f0_cps=nset[0][1] / sr, notes=notes_rl,
                           fc0_cps=fc0 / sr, fc1_cps=fc1 / sr, ktau=float(ktau), env_words=words, env_scale=float(esc),
                           drive=1.0, out_scale=1.0, rate_scale=1.0 / sr, t_hold=float(t_hold),
                           kt0=float(t0), kK2=float(kK2), mode2=int(mode2), r2=float(r2), fmI=float(fmI), lfo_phase=float(lfo_phase))
                y = resynth_sf(rec, n); ry = float(np.sqrt(np.mean(y * y))) + 1e-9
                _sf_score(rec, xn, y * (rms_n / ry))                          # quality: level-matched
                rec['env_scale'] *= rms_t / ry                                # playback: absolute level
                if best is None or rec['fit_snr'] > best['fit_snr']: best = rec
        return best
    nf1 = int(np.clip(2 ** round(np.log2(6 * sr / f0)), 256, 4096))
    best = best_for([(1.0, f0)], OSCS, nf1)
    if len(notes) >= 2:
        ch = best_for(notes, OSCS[:-1], max(nf1, 2048))
        if ch is not None and (best is None or ch['fit_snr'] > best['fit_snr'] + 1.0): best = ch
    if best is None: return None
    # ── dual-oscillator / cascade search: the winner must beat the single oscillator by >= 1 dB ────
    _o1 = best['osc']; _nfd = max(nf1, 2048)
    for _lbl, _extra, _m2, _r2, _I in _dual_configs(_o1):
        _notes = [(rr, ll, (oo if oo else _o1)) for rr, ll, oo in _extra]
        _c = best_for([(1.0, f0)], ([_o1] if _m2 != 2 else ['sine']), _nfd, notes_override=_notes, mode2=_m2, r2=_r2, fmI=_I)
        if _c is not None and _c['fit_snr'] > best['fit_snr'] + 1.0:
            _c['dual'] = _lbl; best = _c
    # ── pitch-LFO cascade (vibrato / chorus): sideband CLUSTERS around every harmonic in the long spectrum
    #    (ice frontier pads: components 0.5-1 Hz apart) are FM by a slow LFO, not detuned oscillators. Rate
    #    from the cluster spacing, depth grid, 4 start phases; on the plain stack and on the winner's stack.
    _xu = xn if not (loop_len and loop_len > 2) else np.concatenate([xn[:loop_start + loop_len]] + [xn[loop_start:loop_start + loop_len]] * int(np.clip(np.ceil(6 * sr / max(loop_len, 1)), 1, 64)))
    _lfo_hz = _lfo_rate_estimate(_xu, sr, f0)
    if _lfo_hz:
        _stack = list(best['notes']) if best.get('mode2', 0) == 0 and len(best['notes']) <= 1 else []
        for _rate in (_lfo_hz, 0.5 * _lfo_hz, 2.0 * _lfo_hz):
            for _m in (0.0005, 0.001, 0.002, 0.004):
                for _ph in (0.0, 1.5707963, 3.1415927, 4.712389):
                    _c = best_for([(1.0, f0)], [_o1], _nfd, notes_override=_stack, mode2=3, r2=_rate / sr, fmI=_m, lfo_phase=_ph)
                    if _c is not None and _c['fit_snr'] > best['fit_snr'] + 1.0:
                        _c['dual'] = 'lfo%.2fHz/%.2f%%' % (_rate, _m * 100); best = _c
    # ── differentiable-DSP refinement of the grid winner (ddsp_refine.py): every continuous knob by gradient
    #    descent on the frame-SNR metric (+ long window + mel); kept when it improves the score by >= 0.2 dB.
    if DDSP and best.get('mode2', 0) in (0, 3):
        try:
            import ddsp_refine as _dd
            _ref, _inf = _dd.refine_isolated(best, x, sr)     # child process: torch + sklearn OpenMP clash otherwise
            if _inf is not None and _ref['fit_snr'] > best['fit_snr'] + 0.2:
                _ref['ddsp'] = (best['fit_snr'], _ref['fit_snr']); best = _ref
        except Exception as _de:
            print(f"   \u26a0\ufe0f  ddsp refine skipped ({_de})")
    # ── post-filter soft-clip drive, kept only if it helps >= 0.5 dB
    pk = float(np.abs(resynth_sf(best, n)).max()) + 1e-9
    for D in DRIVES:
        r2 = dict(best); r2['env_scale'] = best['env_scale'] / pk; r2['drive'] = D; r2['out_scale'] = 1.0
        y = resynth_sf(r2, n); ry = float(np.sqrt(np.mean(y * y))) + 1e-9
        r2['out_scale'] = rms_t / ry; s = float(mb._spec_snr(xn, y * (rms_n / ry)))
        if s > best['fit_snr'] + 0.5: r2['fit_snr'] = s; best = r2
    if best['fit_snr'] < MIN_SNR: return None
    assign_pans(best, float(f0), sr)
    best.update(harmonicity=h, raw_bytes=n,
                nP=len(_partials(best['f0_cps'], best['notes'], best['osc'], best.get('mode2', 0), best.get('r2', 0.0), best.get('fmI', 0.0))),
                modal_bytes=2 + 2 + 2 * len(best['notes']) + 6 + 1 + 12 + 1 + (1 if best['drive'] > 1 else 0) + (2 if best.get('mode2') else 0),
                mode='sf:%s%s>%s%s' % (best['osc'], ('+' + best['dual']) if best.get('dual') else '', best['filt'],
                                        (' ddsp%+.1f' % (best['ddsp'][1] - best['ddsp'][0])) if best.get('ddsp') else ''), f0_hz=float(f0))
    return best

def emit_sf_glsl(recs, knot_rows):
    ff = lambda v: ("%.8g" % v) + ("" if ("." in "%.8g" % v or "e" in "%.8g" % v) else ".0")
    A, B, C, D, E, F, G = [], [], [], [], [], [], []
    for r, row in zip(recs, knot_rows):
        nts = [tuple(nn) for nn in r['notes']]
        o2 = OSCS.index(nts[0][2]) if len(nts) > 0 and len(nts[0]) > 2 and nts[0][2] else OSCS.index(r['osc'])
        o3 = OSCS.index(nts[1][2]) if len(nts) > 1 and len(nts[1]) > 2 and nts[1][2] else OSCS.index(r['osc'])
        ids = (OSCS.index(r['osc']) | (FILTS.index(r['filt']) << 3) | (len(nts) << 6)
               | (o2 << 8) | (o3 << 11) | (int(r.get('mode2', 0)) << 14))
        A.append("vec4(%s,%s,%d.0,%d.0)" % (ff(r['f0_cps']), ff(r['Q']), ids, row))
        B.append("vec4(%s,%s,%s,%s)" % (ff(r['fc0_cps']), ff(r['fc1_cps']), ff(r['ktau']), ff(r['drive'])))
        nt = (list(r['notes']) + [(0.0, 0.0), (0.0, 0.0)])[:2]
        if int(r.get('mode2', 0)) == 3:   # pitch LFO: note3 slots carry the LFO start phase (<= 1 extra note in this mode)
            C.append("vec4(%s,%s,%s,0.0)" % (ff(nt[0][0]), ff(nt[0][1]), ff(float(r.get('lfo_phase', 0.0)))))
        else:
            C.append("vec4(%s,%s,%s,%s)" % (ff(nt[0][0]), ff(nt[0][1]), ff(nt[1][0]), ff(nt[1][1])))
        D.append("vec4(%s,%s,%s,%s)" % (ff(r['rate_scale']), ff(r['t_hold']), ff(r['env_scale']), ff(r['out_scale'])))
        E.append("vec4(%s,%s,%s,%s)" % (ff(r['kt0']), ff(r['kK2']), ff(float(r.get('r2', 0.0))), ff(float(r.get('fmI', 0.0)))))
        pn = (list(r.get('pans', [])) + [0.0, 0.0, 0.0])[:3]; ap = r.get('autopan', (0.0, 0.0, 0.0))
        F.append("vec4(%s,%s,%s,%s)" % (ff(pn[0]), ff(pn[1]), ff(pn[2]), ff(float(ap[0]))))
        G.append("vec4(%s,%s,0.0,0.0)" % (ff(float(ap[1])), ff(float(ap[2]))))
    return "\n".join([
        "// --modal SOURCE-FILTER tier (sf_bake.py): oscillator x analytic resonant filter sweep x 12-knot env",
        "// (+optional soft-clip drive, up to 3 oscillator stacks with their own waveform: detuned unison, sub-osc,",
        "// octave/fifth stacks, mixed waves; cascades: RING modulation and 2-op FM), rendered additively => stateless.",
        "#define SF_MAXN %d" % MAXN,
        "#define SF_FMK %d" % FM_K,
        "const vec4 sfHdrA[%d] = vec4[](%s);   // f0 (cyc/src-sample), Q, osc|filt<<3|extraNotes<<6, knot row" % (len(A), ",".join(A)),
        "const vec4 sfHdrB[%d] = vec4[](%s);   // fc0, fc1 (cyc/src-sample), 1/tau (per src-sample), drive" % (len(B), ",".join(B)),
        "const vec4 sfHdrC[%d] = vec4[](%s);   // note2 ratio, level, note3 ratio, level" % (len(C), ",".join(C)),
        "const vec4 sfHdrD[%d] = vec4[](%s);   // rateScale, tHold, envScale, outScale" % (len(D), ",".join(D)),
        "const vec4 sfHdrE[%d] = vec4[](%s);   // env knot grid: t0 (s), 11/log2(t1/t0); r2 (ring/FM ratio), FM index" % (len(E), ",".join(E)),
        "const vec4 sfHdrF[%d] = vec4[](%s);   // oscillator PANNING: stack pans (main, 2, 3), auto-pan depth" % (len(F), ",".join(F)),
        "const vec4 sfHdrG[%d] = vec4[](%s);   // auto-pan rate (cyc/src-sample), phase" % (len(G), ",".join(G)),
        "float sfBesselJ(int k, float x){   // J_k(x): power series, 8 terms (mirrors sf_bake._bessel_j; |k|<=SF_FMK, x<=~4)",
        "    int ka = abs(k); float h = 0.5 * x, s = 0.0, fm = 1.0, fk = 1.0;",
        "    for (int i = 1; i <= ka; i++) fk *= float(i);",
        "    float hp = pow(h, float(ka));",
        "    for (int m = 0; m < 8; m++){",
        "        if (m > 0) { fm *= float(m); fk *= float(m + ka); hp *= h * h; }",
        "        s += ((m & 1) == 0 ? 1.0 : -1.0) * hp / (fm * fk);",
        "    }",
        "    return (k < 0 && (ka & 1) == 1) ? -s : s;   // J_-k = (-1)^k J_k",
        "}",
        "float sfOsc(int o, float n){",
        "    if (o == 0) return 1.0 / n;",
        "    if (o == 1) return (mod(n, 2.0) > 0.5) ? 1.0 / n : 0.0;",
        "    if (o == 2) return abs(sin(0.78539816 * n)) / n * 1.41421356;",
        "    if (o == 3) return abs(sin(0.39269908 * n)) / n * 2.61312593;",
        "    if (o == 4) return (mod(n, 2.0) > 0.5) ? 1.0 / (n * n) : 0.0;",
        "    return (n < 1.5) ? 1.0 : 0.0;",
        "}",
        "float sfFilt(int t, float r, float Q){",
        "    float d = inversesqrt((1.0 - r * r) * (1.0 - r * r) + (r * r) / (Q * Q) + 1e-12);",
        "    if (t == 0) return d;",
        "    if (t == 1) return d * d;",
        "    if (t == 2) return (r / Q) * d;",
        "    if (t == 3) return r * r * d;",
        "    return 1.0;",
        "}",
        "vec2 sfVoice(int si, float P, bool looping){   // .x mono voice, .y pan-weighted SIDE (oscillator panning)",
        "    vec4 A = sfHdrA[si], B = sfHdrB[si], C = sfHdrC[si], D = sfHdrD[si], E = sfHdrE[si], F = sfHdrF[si], G = sfHdrG[si];",
        "    int ids = int(A.z); int osc = ids & 7, flt = (ids >> 3) & 7, nN = ((ids >> 6) & 3) + 1;",
        "    int osc2 = (ids >> 8) & 7, osc3 = (ids >> 11) & 7, mode2 = (ids >> 14) & 3;",
        "    float te = P * D.x, Pe = P;",
        "    if (looping && D.y > 0.0) { te = min(te, D.y); Pe = min(P, D.y / D.x); }",
        "    float u = clamp(log2(max(te, E.x) / E.x) * E.y, 0.0, 11.0);   // per-voice geometric knot grid",
        "    int j0 = int(min(u, 10.0)); float fw = u - float(j0); fw = fw * fw * (3.0 - 2.0 * fw);",
        "    int row = int(A.w);",
        "    float b0 = modalByte(row, j0), b1 = modalByte(row, j0 + 1);",
        "    float env = mix(b0 * b0 * b0, b1 * b1 * b1, fw) * D.z;",
        "    float fc = B.y + (B.x - B.y) * exp(-Pe * B.z);",
        "    float apw = (F.w != 0.0) ? F.w * sin(6.2831853 * G.x * P + G.y) : 0.0;   // auto-pan",
        "    float ym = 0.0, ys = 0.0;",
        "    if (mode2 == 1) {                       // RING: osc1 harmonics x sine(f0*r2) -> f*n +- f0*r2, half amp",
        "        float fm = A.x * E.z, pw = F.x + apw;",
        "        for (int n = 1; n <= (P < -1e30 ? 9999 : SF_MAXN); n++){",
        "            float f = A.x * float(n);",
        "            if (f > 0.49) break;",
        "            float a = sfOsc(osc, float(n));",
        "            if (a < 1e-4) continue;",
        "            float fa = f + fm, fb = f - fm, s = 0.0;",
        "            if (fa < 0.49) s += 0.5 * a * ((flt != 4) ? sfFilt(flt, fa / fc, A.y) : 1.0) * sin(6.2831853 * fa * P);",
        "            if (abs(fb) > 1e-6 && abs(fb) < 0.49) s += 0.5 * a * sign(fb) * ((flt != 4) ? sfFilt(flt, abs(fb) / fc, A.y) : 1.0) * sin(6.2831853 * abs(fb) * P);",
        "            ym += s; ys += pw * s;",
        "        }",
        "    } else if (mode2 == 2) {                // 2-op FM: sine carrier f0, sine modulator f0*r2, index E.w",
        "        float pw = F.x + apw;",
        "        for (int k = -SF_FMK; k <= (P < -1e30 ? 9999 : SF_FMK); k++){",
        "            float f = A.x * (1.0 + float(k) * E.z);",
        "            if (f <= 1e-6 || f > 0.49) continue;",
        "            float a = sfBesselJ(k, E.w);",
        "            if (abs(a) < 1e-4) continue;",
        "            if (flt != 4) a *= sfFilt(flt, f / fc, A.y);",
        "            float s = a * sin(6.2831853 * f * P); ym += s; ys += pw * s;",
        "        }",
        "    } else {                                // additive oscillator stacks (each note = its own waveform + pan)",
        "    float lfo = 0.0, lfoK = 0.0;            // mode 3: pitch LFO  phase = 2pi f P - (f m / r) (cos(2pi r P + phi) - cos phi)",
        "    if (mode2 == 3) { lfo = cos(6.2831853 * E.z * P + C.z) - cos(C.z); lfoK = E.w / max(E.z, 1e-9); }",
        "    for (int j = 0; j < 3; j++){",
        "        if (j >= nN || (mode2 == 3 && j >= 2)) break;",
        "        float ratio = (j == 0) ? 1.0 : ((j == 1) ? C.x : C.z);",
        "        float lvl   = (j == 0) ? 1.0 : ((j == 1) ? C.y : C.w);",
        "        int   oj    = (j == 0) ? osc : ((j == 1) ? osc2 : osc3);",
        "        float pw    = ((j == 0) ? F.x : ((j == 1) ? F.y : F.z)) + apw * ((j == 1) ? -1.0 : 1.0);   // stack 2 counter-moves",
        "        float f0 = A.x * ratio;",
        "        for (int n = 1; n <= (P < -1e30 ? 9999 : SF_MAXN); n++){   // de-unroll: runtime bound",
        "            float f = f0 * float(n);",
        "            if (f > 0.49) break;",
        "            float a = sfOsc(oj, float(n));",
        "            if (a < 1e-4) continue;",
        "            if (flt != 4) a *= sfFilt(flt, f / fc, A.y);",
        "            float s = a * lvl * sin(6.2831853 * f * P - f * lfoK * lfo); ym += s; ys += pw * s;",
        "        }",
        "    }",
        "    }",
        "    ym *= env; ys *= env;",
        "    if (B.w > 1.0) { float g = tanh(B.w * ym) / tanh(B.w) * D.w; ys *= g / ((abs(ym) > 1e-12) ? ym : 1e-12); ym = g; }",
        "    return vec2(ym, ys);",
        "}",
        "float sfSample(int si, float P, bool looping){ return sfVoice(si, P, looping).x; }",
        "float sfSide(int si, float P, bool looping){ return sfVoice(si, P, looping).y; }",
    ]) + "\n"
