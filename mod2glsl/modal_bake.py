# modal_bake.py — MOD2GLSL --modal: module samples -> partial-envelope models.
#
# WHY: the GLSL player's load time is shader COMPILE time, dominated by the constant arrays,
# and sample PCM (VQ/preserved) is the biggest. A TONAL sample doesn't need its waveform: a
# few dozen partials, each a 12-knot decay envelope, rebuild it (Serra SMS / Feldman
# Salamander.glsl). Two fitters feed ONE explicit-frequency voice:
#   • HARMONIC (harmonicity >= thresh): sms_bake.analyze_zone — partials at k*f0*sqrt(1+B k^2),
#     the tuned fit --gm-sms uses. Compact, high quality.
#   • PARTIAL TRACKING (else, if the sample is still tonal): McAulay-Quatieri peak-pick + link
#     stable sinusoidal tracks at ARBITRARY (inharmonic) frequencies. This is what a single-f0
#     harmonic comb rejects — chords (partials from 3+ fundamentals), bells, metallic hits.
#     Measured (2026-09-06): intro6 modelable share 32% -> 55% by catching the BChord samples.
# The rest (drums, breaks, speech, noise) stay on PCM/VQ untouched — no sinusoidal model
# compresses high-entropy noise (SIREN/NeRV tie VQ there; they lose to this on tonal).
#
# CONTRACT with the shader (emit_glsl):
#   modalHdrA[mi] = (rateScale, nP, off, tHold)   off = this sample's first partial index
#   modalFreq[off+k] = partial frequency in cycles-per-SOURCE-sample (Hz = freq * sourceRate)
#   modalKnots[]  = int, 4 knot-bytes/word, 3 words per partial (12 knots), cubic-companded amp
#   modalScale[off+k] = float the byte 255 maps to
# Playback: te = P*rateScale (P = _fSamplePosAcc, the tracker's SOURCE-sample read head — carries
# pitch/vibrato/porta exactly), u = log2(1+te/TAU)*KS in 0..11, a_k = lerp of knot bytes^3,
# partial k oscillates at 2pi*freq*P. Explicit freq per partial => harmonic AND inharmonic/chords.

import sys, os
import numpy as np

NK       = 12
TAU_LOG  = 0.0015
T_MAX    = 6.0
KS       = (NK - 1) / np.log2(1.0 + T_MAX / TAU_LOG)
MAX_PART = 32
FIT_SR   = 8363.0            # nominal Amiga C-2 rate: the fit is pitch-RELATIVE, playback rescales


_VOCAL_NAME_RX = None


def _held_pitches(x, rate, fmin=40.0, fmax=1000.0, thr=0.2):
    """(pitch changes between held notes, distinct held pitches): YIN every 10 ms; a held note = >= 80 ms of voiced frames
    moving < 0.5 semitone per frame; octaves folded away (pitch-tracker octave errors); notes >= 0.8 semitone apart."""
    tmax = int(rate / fmin); tmin = max(2, int(rate / fmax)); W = max(int(0.025 * rate), tmax)
    hop = max(1, int(0.01 * rate)); n = len(x)
    if n < W + tmax + 1:
        return 0, 0
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    starts = np.arange(0, n - W - tmax, hop)
    if len(starts) < 8:
        return 0, 0
    nfft = 1 << int(np.ceil(np.log2(2 * W + tmax)))
    lags = np.arange(tmax + 1)
    f0 = np.zeros(len(starts)); q = np.ones(len(starts)); lev = np.zeros(len(starts))
    for b0 in range(0, len(starts), 256):
        S = starts[b0:b0 + 256]
        seg = np.stack([x[s0:s0 + W + tmax] for s0 in S])
        r = np.fft.irfft(np.conj(np.fft.rfft(seg[:, :W], nfft, axis=1)) * np.fft.rfft(seg, nfft, axis=1), nfft, axis=1)[:, :tmax + 1]
        e0 = c[S + W] - c[S]
        et = c[S[:, None] + lags[None, :] + W] - c[S[:, None] + lags[None, :]]
        d = e0[:, None] + et - 2 * r; d[:, 0] = 0
        cm = np.ones_like(d)
        cm[:, 1:] = d[:, 1:] * lags[None, 1:] / (np.cumsum(d[:, 1:], axis=1) + 1e-12)
        lev[b0:b0 + len(S)] = e0 / W
        for k in range(len(S)):
            row = cm[k]
            below = np.flatnonzero(row[tmin:] < thr)
            if len(below):
                t = tmin + int(below[0])
                while t < tmax and row[t + 1] < row[t]:
                    t += 1
            else:
                t = tmin + int(np.argmin(row[tmin:]))
            q[b0 + k] = row[t]
            tt = float(t)
            if 1 <= t < tmax:
                den = row[t - 1] - 2 * row[t] + row[t + 1]
                if abs(den) > 1e-12:
                    tt = t + 0.5 * (row[t - 1] - row[t + 1]) / den
            f0[b0 + k] = rate / max(tt, 1.0)
    lev = 10 * np.log10(lev / (lev.max() + 1e-30) + 1e-12)
    v = (q < thr) & (lev > -35)
    if v.sum() < 8:
        return 0, 0
    st = 12 * np.log2(f0 / np.median(f0[v])); st = st - 12 * np.round(st / 12)
    notes, i = [], 0
    while i < len(st):
        if not v[i]:
            i += 1; continue
        j = i + 1
        while j < len(st) and v[j] and abs(st[j] - st[j - 1]) < 0.5:
            j += 1
        if j - i >= 8:
            notes.append(float(np.median(st[i:j])))
        i = j
    changes = sum(1 for a, b in zip(notes, notes[1:]) if abs(b - a) >= 0.8 and abs(abs(b - a) - 12) >= 0.8)
    cls = []
    for p in notes:
        if all(abs(p - c0) >= 0.8 for c0 in cls):
            cls.append(p)
    return changes, len(cls)


def _strong_hits(x, rate):
    """Attack times: the 20 ms level rises >= 12 dB within 50 ms to within 15 dB of the loudest point; >= 100 ms apart.
    The start counts when the sample starts loud."""
    hop = max(1, int(round(0.005 * rate))); win = max(2 * hop, int(round(0.02 * rate))); n = len(x)
    if n < win + hop:
        return []
    c = np.concatenate([[0.0], np.cumsum(x * x)]); st = np.arange(0, n - win + 1, hop)
    e = (c[st + win] - c[st]) / win; L = 10 * np.log10(e / (e.max() + 1e-30) + 1e-12)
    k = max(1, int(round(0.05 * rate / hop)))
    out = [0.0] if L[:k].max() >= -15 else []
    for i in range(1, len(L)):
        if L[i] >= -15 and L[i] >= L[i - 1] and L[i] - L[max(0, i - k):i].min() >= 12:
            t = st[i] / rate
            if not out or t - out[-1] >= 0.1:
                out.append(t)
    return out


def vocal_or_phrase(x, name='', rate=None):
    """'' or why this sample must keep its sample playback, whatever the fit scores (user 2026-12-14: "--only-model
    should still not work on vocals or complex samples ... it should keep them as samples playback"). A synth voice plays
    ONE note: it cannot say words, play a riff or a rhythm. Keep the sample when
      (1) its name reads like a vocal (trackers name speech samples by their words, often in quotes);
      (2) it holds 3+ voiced stretches (>= 40 ms, gaps under 30 ms bridged) whose pitches sit more than 2 semitones off
          the middle pitch in at least a third of them (speech, sung words);
      (3) it holds 2+ pitch changes between held notes (>= 80 ms each, >= 0.8 semitone apart, octaves folded): a riff,
          a melody, a bass line loop (skyscraper smp 22, a 7.6 s riff loop, slipped past (2));
      (4) it holds 3+ strong hits (>= 12 dB rise within 50 ms, >= 100 ms apart): a drum loop, a rhythm, an echo.
    Checked on intro6, skyscraper and moongazer: no single-note instrument, chord, bass or drum hit is caught. Complex
    single sounds (noise, bells, dense chords) stay with the fitters' own quality floors."""
    import re
    global _VOCAL_NAME_RX
    if _VOCAL_NAME_RX is None:
        _VOCAL_NAME_RX = re.compile(r'["“”]|\b(vox|vocals?|voices?|voc|sing(ing|er)?|choir|chant|speech|speak|'
                                    r'spoken|talk(ing)?|says?|said|words?|ah+|aa+h|oo+h|yeah|hey|laugh|shout|scream|'
                                    r'whisper|breath|rap)\b')
    if _VOCAL_NAME_RX.search(str(name or '').strip().lower()):
        return 'a vocal (by its name)'
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0 or not np.any(x):
        return ''
    x = x - x.mean()
    x = x / (np.abs(x).max() + 1e-12)
    rate = float(rate or FIT_SR)
    n = len(x)
    if n < 0.3 * rate:
        return ''                                        # under 0.3 s: one hit or one note
    hi_lag = int(rate / 70.0); lo_lag = max(2, int(rate / 500.0))
    fl = max(int(0.03 * rate), int(2.5 * hi_lag)); hop = max(1, int(0.01 * rate))
    if n < fl + hop:
        return ''
    F = np.stack([x[i:i + fl] for i in range(0, n - fl, hop)]); F = F - F.mean(1, keepdims=True)
    e = (F * F).mean(1)
    nfft = 1 << int(np.ceil(np.log2(2 * fl)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(F, nfft, axis=1)) ** 2, nfft, axis=1)[:, :fl]
    ac = ac / (ac[:, :1] + 1e-12) / ((fl - np.arange(fl)) / fl)
    seg = ac[:, lo_lag:hi_lag]
    pk = seg.max(1); lag = lo_lag + seg.argmax(1)
    voiced = (e > e.max() * 10 ** -3.5) & (pk > 0.5)
    runs, i = [], 0
    while i < len(voiced):
        if voiced[i]:
            j = i
            while j < len(voiced) and (voiced[j] or (j + 3 < len(voiced) and voiced[j + 1:j + 4].any())):
                j += 1
            if j - i >= 4:
                runs.append((i, j))
            i = j
        else:
            i += 1
    if len(runs) >= 3:
        f0 = np.array([rate / np.median(lag[a:b][voiced[a:b]]) for a, b in runs])
        st = 12 * np.log2(f0 / np.median(f0)); st = st - 12 * np.round(st / 12)
        moved = int(np.sum(np.abs(st) > 2.0))
        if moved >= max(1, len(runs) // 3):
            return 'words or a phrase (%d voiced stretches, %d more than 2 semitones off its middle pitch)' % (len(runs), moved)
    changes, ncls = _held_pitches(x, rate)
    if changes >= 2 and ncls >= 2:
        return 'a riff or melody (%d pitch changes between %d held notes)' % (changes, ncls)
    hits = _strong_hits(x, rate)
    if len(hits) >= 3:
        return 'a rhythm or phrase (%d strong hits)' % len(hits)
    return ''
DET_THRESH = 0.52           # min tracked-sinusoid energy fraction to model a non-harmonic sample
SPREAD    = 0.6             # auto-pan depth of the partial-envelope voices >= 100 Hz (mod_player --modal-spread; sf_bake has its own copy)
MIN_SNR   = 5.0             # min modal-resynth spectral SNR (dB) to KEEP a sample modal; below this
                            # (was 8.0; user A/B'd intro6 BChords at 5.4-6.1 dB and preferred them —
                            #  synth samples model fine at this level, voice/noise never reach it)
                            # it plays "wrong notes / busted oscillator" (dense sampled chords) -> RVQ

_sms = None
def _analyzer():
    """sms_bake.analyze_zone from the mid2glsl tree (one source of truth for the envelope fit)."""
    global _sms
    if _sms is None:
        here = os.path.dirname(os.path.abspath(__file__))
        for cand in (os.path.join(os.path.dirname(here), "mid2glsl"), here):
            if os.path.exists(os.path.join(cand, "sms_bake.py")):
                sys.path.insert(0, cand); break
        import sms_bake as _m
        _sms = _m
    return _sms


def harmonicity(x):
    """fraction of spectral energy on integer multiples of the strongest line (0..1)"""
    x = np.asarray(x, float)
    if len(x) < 1024 or not np.any(x):
        return 0.0
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    k0 = int(np.argmax(X[3:])) + 3
    idx = np.arange(k0, len(X), k0)
    band = np.concatenate([np.arange(max(0, k - 2), min(len(X), k + 3)) for k in idx])
    return float(X[band].sum() / (X.sum() + 1e-12))


def f0_autocorr(x, sr=FIT_SR, lo_hz=40.0, hi_hz=600.0):
    """fundamental by autocorrelation — the FFT argmax lands a harmonic up on choir/pad samples"""
    x = np.asarray(x, float)
    ac = np.correlate(x, x, 'full')[len(x) - 1:]
    ac[:int(sr / hi_hz)] = 0.0
    lag = int(np.argmax(ac[:int(sr / lo_hz)])) + 1
    return sr / lag


def _f0_from_tracks(x, sr):
    """robust fundamental = the frequency most of the STRONGEST tracked partials are integer
    multiples of (a GCD over measured peaks). Used only to VALIDATE f0_autocorr, never for
    playback — the tracker fit stores explicit freqs and needs no f0. Returns Hz or None."""
    xn = np.asarray(x, float); xn = xn / (np.abs(xn).max() + 1e-9)
    mag, nfft, _ = _stft(xn)
    trs = [t for t in _track(mag) if len(t['frames']) >= 4]
    if not trs:
        return None
    trs.sort(key=lambda t: -np.sum(np.array(t['amp']) ** 2)); strong = trs[:14]
    fc = np.array([np.median(t['freq']) / nfft for t in strong])       # cycles/sample
    en = np.array([np.sum(np.array(t['amp']) ** 2) for t in strong])
    cands = fc[(fc * sr >= 25) & (fc * sr <= 900)]
    best, bs = None, -1.0
    for c in np.sort(cands):
        if c <= 0: continue
        al = np.abs(fc / c - np.round(fc / c)) < 0.06
        sc = en[al].sum() * (1.0 + 0.15 * al.sum())                    # energy explained + count bonus
        if sc > bs: bs, best = sc, c
    return best * sr if best else None


# ── partial tracker (McAulay-Quatieri): STFT peaks -> linked stable tracks ──────────────────
def _stft(x, nfft=2048, hop=512):
    w = np.hanning(nfft)
    n = 1 + max(0, (len(x) - nfft) // hop)
    if n < 2:
        nfft = max(256, 1 << int(np.floor(np.log2(max(len(x) // 2, 128)))))
        hop = nfft // 4; w = np.hanning(nfft); n = 1 + max(0, (len(x) - nfft) // hop)
    frames = np.stack([x[i * hop:i * hop + nfft] * w for i in range(n)]) if n >= 1 else np.zeros((1, nfft))
    return np.abs(np.fft.rfft(frames, axis=1)), nfft, hop

def _peaks(row, K, floor_rel=0.02):
    fl = row.max() * floor_rel
    idx = np.where((row[1:-1] > row[:-2]) & (row[1:-1] >= row[2:]) & (row[1:-1] > fl))[0] + 1
    out = []
    for i in idx:                                              # parabolic sub-bin refine
        a, b, c = row[i - 1], row[i], row[i + 1]
        d = a - 2 * b + c
        p = 0.5 * (a - c) / d if abs(d) > 1e-12 else 0.0
        out.append((i + p, b - 0.25 * (a - c) * p))
    out.sort(key=lambda t: -t[1])
    return out[:K]

def _track(mag, K=48, tol=2.5, gap=2):
    active, done = [], []
    for fi in range(mag.shape[0]):
        pk = _peaks(mag[fi], K); used = [False] * len(pk)
        for tr in active: tr['_m'] = False
        for tr in active:
            if not pk: break
            f0 = tr['freq'][-1]
            j = min(range(len(pk)), key=lambda k: abs(pk[k][0] - f0))
            if not used[j] and abs(pk[j][0] - f0) <= tol:
                tr['frames'].append(fi); tr['freq'].append(pk[j][0]); tr['amp'].append(pk[j][1])
                tr['_m'] = True; tr['gap'] = 0; used[j] = True
        nxt = []
        for tr in active:
            if tr['_m']: nxt.append(tr)
            else:
                tr['gap'] = tr.get('gap', 0) + 1
                (nxt if tr['gap'] <= gap else done).append(tr)
        active = nxt
        for k, u in enumerate(used):
            if not u:
                active.append(dict(frames=[fi], freq=[pk[k][0]], amp=[pk[k][1]], gap=0))
    return done + active


def _knot_times():
    return TAU_LOG * (2.0 ** (np.arange(NK) / KS) - 1.0)

def _compand(amps):
    """amps: (nP, NK) linear -> (scale[nP], words[nP,3] uint32 cubic-companded)."""
    scale = np.maximum(amps.max(axis=1), 1e-9)
    q = np.clip(np.round(255.0 * np.cbrt(amps / scale[:, None])), 0, 255).astype(np.uint32)
    words = (q[:, 0::4] | (q[:, 1::4] << 8) | (q[:, 2::4] << 16) | (q[:, 3::4] << 24)).astype(np.uint32)
    return scale.astype(np.float32), words


def _fit_harmonic(x, sr):
    """-> (freqs_cps[nP], amps[nP,NK] linear) via sms_bake.analyze_zone, or None.
    Returns None when f0_autocorr is UNRELIABLE (disagrees with the tracker-measured
    fundamental by an octave or more, e.g. bass samples autocorr pins at the ceiling) — the
    caller then routes the sample to _fit_tracks, which plays measured freqs at the right pitch."""
    xn = x / (np.abs(x).max() + 1e-9)
    f0 = f0_autocorr(xn, sr)
    ftrk = _f0_from_tracks(x, sr)
    if ftrk is not None and f0 > 0 and abs(np.log2(f0 / ftrk)) > 0.4:
        return None                                                    # ambiguous octave -> tracker
    an = _analyzer().analyze_zone(xn, sr, f0)
    env = np.array(an['env_db']); er = float(an['env_rate']); B = float(an['B']); nP = int(an['nP'])
    if env.ndim != 2 or env.shape[1] < 2:
        return None
    tk = _knot_times(); fr = np.arange(env.shape[1]) / er
    knots_db = np.stack([np.interp(tk, fr, env[p], right=env[p, -1]) for p in range(nP)])
    amp = 10.0 ** (knots_db / 20.0)                            # relative amplitude, peak 1
    peak_lin = float(np.abs(x).max()) / 128.0 if np.abs(x).max() > 2.0 else float(np.abs(x).max())
    amp *= peak_lin
    freqs = np.array([(k + 1) * f0 * np.sqrt(1.0 + B * (k + 1) ** 2) / sr for k in range(nP)])
    return freqs, amp


def _fit_tracks(x, sr):
    """-> (freqs_cps, amps[nP,NK] linear, det_frac) from stable sinusoidal tracks, or None."""
    xn = x / (np.abs(x).max() + 1e-9)
    if len(xn) < 512:
        return None
    mag, nfft, hop = _stft(xn)
    total_E = float((mag ** 2).sum()) + 1e-12
    trs = [t for t in _track(mag) if len(t['frames']) >= 4]
    det = sum(float(np.sum(np.array(t['amp']) ** 2)) for t in trs) / total_E
    trs.sort(key=lambda t: -np.sum(np.array(t['amp']) ** 2)); trs = trs[:MAX_PART]
    tk = _knot_times(); freqs, amps = [], []
    for t in trs:
        fcps = float(np.median(t['freq'])) / nfft              # bin k = k/nfft cycles/sample
        if fcps <= 0 or fcps > 0.45:
            continue
        ft = (np.array(t['frames']) * hop + nfft / 2.0) / sr   # seconds
        al = np.array(t['amp']) / (nfft * 0.25)                # STFT-mag -> linear amplitude
        env = np.interp(tk, ft, al, left=0.0, right=0.0)
        env = np.where(tk < ft[0], 0.0, env)                   # silent before the track starts
        freqs.append(fcps); amps.append(env)
    if not freqs:
        return None
    return np.array(freqs), np.stack(amps), det


def _spec_snr(x, y):
    """magnitude-STFT SNR (dB) — phase-blind, the right metric for a sinusoidal model."""
    def st(z):
        n = 2048; h = 512
        if len(z) < n:
            z = np.concatenate([z, np.zeros(n - len(z))])
        w = np.hanning(n); k = 1 + (len(z) - n) // h
        return np.abs(np.fft.rfft(np.stack([z[i * h:i * h + n] * w for i in range(k)]), axis=1))
    X, Y = st(np.asarray(x, float)), st(np.asarray(y, float))
    k = min(len(X), len(Y)); X, Y = X[:k], Y[:k]
    return 10.0 * np.log10(float((X ** 2).sum()) / (float(((X - Y) ** 2).sum()) + 1e-12))


def resynth(rec, n, mi=0):
    """CPU twin of the shader's modalSample(mi, P, false) for P = 0..n-1 — level calibration
    and offline A/B. Explicit per-partial frequency (harmonic or inharmonic)."""
    freqs, words, scale, rs, nP = rec['freqs'], rec['words'], rec['scale'], rec['rate_scale'], rec['nP']
    P = np.arange(n, dtype=float); te = P * rs
    u = np.clip(np.log2(1.0 + te / TAU_LOG) * KS, 0.0, 11.0)
    j0 = np.minimum(u, 10.0).astype(int); fw = u - j0; fw = fw * fw * (3.0 - 2.0 * fw)
    y = np.zeros(n)
    for k in range(nP):
        f = float(freqs[k])
        if f <= 0 or f > 0.45:
            continue
        w = words[k]
        b = np.array([((int(w[j >> 2]) >> (8 * (j & 3))) & 255) for j in range(NK)]) / 255.0
        a = (b[j0] ** 3 * (1.0 - fw) + b[j0 + 1] ** 3 * fw) * float(scale[k])
        ph_k = float(rec['phases'][k]) if rec.get('phases') is not None else (((k * 7 + mi * 13) * 0.6180339887) % 1.0)
        y += a * np.sin(2.0 * np.pi * f * P + 2.0 * np.pi * ph_k)
    return y


def fit_sample(x, sr=FIT_SR, thresh=0.35, loop_start=0, loop_len=0):
    """-> record dict, or None if the sample is not tonal enough to model.
    Harmonic fit first (compact, tuned); else partial tracking if the sample is still tonal
    (det >= DET_THRESH) — the chord/inharmonic path. Level = harmonic-energy match."""
    x = np.asarray(x, float)
    if len(x) < 1024 or not np.any(x):
        return None
    h = harmonicity(x)
    # ── de-unloop: a LOOPED sample only stores one loop iteration, so its stored fade reads as a
    #    DECAY to the analyzer when the loop actually SUSTAINS. Analyze the loop UNROLLED (attack +
    #    the loop region repeated ~2.5 s) so the envelope/partials reflect the true steady state;
    #    a longer signal also stabilizes f0 and the tracker. Only the analysis is unrolled — length,
    #    level, t_hold all use the ORIGINAL sample.
    xa = x
    _le = loop_start + loop_len
    if loop_len and loop_len > 2 and 0 <= loop_start < _le <= len(x):
        _reps = int(np.clip(np.ceil(2.5 * sr / loop_len), 1, 64))
        xa = np.concatenate([x[:_le]] + [x[loop_start:_le]] * _reps)
    freqs = amps = None; mode = None; share = h
    if h >= thresh:
        r = _fit_harmonic(xa, sr)
        if r is not None:
            freqs, amps = r; mode = 'harmonic'; share = h
    if freqs is None:
        r = _fit_tracks(xa, sr)
        if r is not None and r[2] >= DET_THRESH:
            freqs, amps, share = r[0], r[1], r[2]; mode = 'tracks'
    if freqs is None or len(freqs) == 0:
        return None
    nP = len(freqs)
    scale, words = _compand(amps)
    t_hold = -1.0
    if loop_len and loop_len > 2:
        t_hold = (loop_start + 0.5 * loop_len) / sr             # mid-loop = the steady state
    rec = dict(freqs=freqs.astype(np.float32), scale=scale, words=words, nP=nP,
               rate_scale=1.0 / sr, t_hold=t_hold, harmonicity=h, f0_cps=float(np.min(freqs)),
               mode=mode, raw_bytes=len(x), modal_bytes=nP * (NK + 4 + 4) + 16)
    # ── absolute level: envelopes are RELATIVE to the loudest partial-frame, so a dense model
    #    sums too loud. Match the PCM's HARMONIC energy (rms * sqrt(share)); the noise share
    #    stays missing rather than smeared onto the partials. Pure gain on scale.
    y = resynth(rec, len(x))
    rms_y = float(np.sqrt(np.mean(y * y)))
    xp = x / 128.0 if np.abs(x).max() > 2.0 else x
    rms_x = float(np.sqrt(np.mean(xp * xp))) * np.sqrt(max(0.0, min(1.0, share)))
    gain = rms_x / max(rms_y, 1e-9)
    rec['scale'] = (rec['scale'] * gain).astype(np.float32); rec['gain_cal'] = float(gain)
    # ── quality gate: reject samples the model reproduces BADLY (dense chords, complex leads)
    #    so they don't play "wrong notes / busted oscillator". They fall back to RVQ (exact PCM).
    xn = x / (np.abs(x).max() + 1e-9)
    ym = resynth(rec, len(x)); ym *= np.sqrt(np.mean(xn * xn)) / (np.sqrt(np.mean(ym * ym)) + 1e-12)
    snr = _spec_snr(xn, ym)          # quality at MATCHED level (the rms*sqrt(share) cal is playback, not fidelity)
    rec['fit_snr'] = float(snr)
    if snr < MIN_SNR:
        return None
    return rec


def fit_cycle(x, loop_start=0, loop_len=0, sr=FIT_SR):
    """Chip / wavetable loop (< 1024 samples, loop covers the sample): EXACT partial model.
    The loop period IS the fundamental and its harmonics are the FFT of one loop pass — no
    tracking, no envelope (the loop sustains; knots flat), phases dropped (magnitude-identical
    timbre). fit_sample() needs >= 1024 samples and skipped these outright (letsgo.xm: 21 of 32
    instruments are 32/64-sample waveforms). Multi-cycle loops fall out naturally: their
    sub-harmonic bins are empty and are dropped."""
    x = np.asarray(x, float)
    L = int(loop_len); ls = int(loop_start)
    if L < 4 or ls < 0 or ls + L > len(x) or len(x) >= 1024 or not np.any(x):
        return None
    c = x[ls:ls + L]
    c = c / 128.0 if np.abs(x).max() > 2.0 else c
    X = np.fft.rfft(c) / L
    mags = 2.0 * np.abs(X[1:L // 2 + 1])                     # peak amplitude per harmonic k = 1..L/2
    ks = np.arange(1, L // 2 + 1)
    keep = mags > 0.02 * (mags.max() + 1e-12)
    ks, mags = ks[keep], mags[keep]
    if len(ks) == 0:
        return None
    order = np.sort(np.argsort(-mags)[:MAX_PART])             # strongest MAX_PART, in harmonic order
    ks, mags = ks[order], mags[order]
    freqs = ks / float(L)                                     # cycles per SOURCE sample
    ok = freqs <= 0.45
    ks, mags, freqs = ks[ok], mags[ok], freqs[ok]
    if len(freqs) == 0:
        return None
    # true partial phases (waveform-exact): c[n] = sum A_k sin(2pi k n/L + arg X_k + pi/2); the voice
    # evaluates sin(2pi(f P + phase)) at SOURCE position P = ls + n, so re-reference to P = 0.
    args_ = np.angle(X[ks])
    phases = ((args_ + 0.5 * np.pi) / (2.0 * np.pi) - ks * float(ls) / float(L)) % 1.0
    amps = np.repeat(mags[:, None], NK, axis=1)               # flat envelope: sustains forever
    scale, words = _compand(amps)
    nP = len(freqs)
    rec = dict(freqs=freqs.astype(np.float32), scale=scale.astype(np.float32), words=words, nP=nP,
               rate_scale=1.0 / sr, t_hold=(ls + 0.5 * L) / sr, harmonicity=1.0,
               f0_cps=float(freqs.min()), mode='cycle', raw_bytes=len(x),
               modal_bytes=nP * (NK + 4 + 4 + 1) + 16, gain_cal=1.0, phases=phases.astype(np.float32))
    # level: sum-of-sines rms is phase-independent, so matching the loop's rms is exact
    y = resynth(rec, 4096)
    g = float(np.sqrt(np.mean(c * c))) / max(float(np.sqrt(np.mean(y * y))), 1e-9)
    rec['scale'] = (rec['scale'] * g).astype(np.float32); rec['gain_cal'] = g
    rec['fit_snr'] = 60.0                                     # exact by construction (magnitude spectrum)
    return rec


def ps_width(rec):
    """ORBAN pseudo-stereo width for one voice: the fraction of the model's energy above 250 Hz at its
    nominal (FIT_SR) pitch. Orban combs only above ~250 Hz so basses stay mono; per voice this becomes a
    scalar weight on the delayed tap (bass models ~0, leads/chords/slides ~1)."""
    try:
        if rec.get('kind') == 'sf':
            import sf_bake as _sfb; y = _sfb.resynth_sf(rec, int(FIT_SR))
        elif rec.get('kind') == 'fm':
            import fm_bake as _fmb; y = _fmb.resynth_fm(rec, int(FIT_SR))
        else:
            y = resynth(rec, int(FIT_SR))
        y = np.asarray(y, float)
        if not np.any(y): return 0.0
        m = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
        f = np.fft.rfftfreq(len(y), 1.0 / FIT_SR)
        return float(np.clip(m[f >= 250.0].sum() / (m.sum() + 1e-12), 0.0, 1.0))
    except Exception:
        return 0.5

def _motion(rec):
    """(depth, rate cyc/src-sample, phase) of a partial-envelope voice's auto-pan; 0 for sf records (they pan
    their own stacks) and for basses (< 100 Hz). Rate 0.22-0.55 Hz and phase hashed from f0 (sf_bake.motion_params)."""
    if rec.get('kind') == 'sf' or SPREAD <= 0.0: return (0.0, 0.0, 0.0)
    f0_hz = float(rec.get('f0_cps', 0.0)) * FIT_SR
    if f0_hz < 100.0: return (0.0, 0.0, 0.0)
    fr = (f0_hz * 0.6180339887) % 1.0; fp = (f0_hz * 0.3169) % 1.0
    return (float(SPREAD), float((0.22 + 0.33 * fr) / FIT_SR), float(6.2831853 * fp))

def emit_glsl(records):
    """const tables + the explicit-frequency voice for N modal samples (in modal-index order)."""
    if not records:
        return ""
    md = [r for r in records if r.get('kind') not in ('sf', 'fm')]   # partial-envelope voices: mi 0..NM-1
    sf = [r for r in records if r.get('kind') == 'sf']               # source-filter voices:    mi NM..NM+NS-1
    fm = [r for r in records if r.get('kind') == 'fm']               # FM operator voices:      mi NM+NS..N-1
    hdr, freqs, knots, scales = [], [], [], []
    phases = []                                            # per-partial start phase, 1/256 cycle
    for mi_, r in enumerate(md):
        off = len(freqs)
        hdr.append("vec4(%.9g,%d.0,%d.0,%.6g)" % (r['rate_scale'], r['nP'], off, r['t_hold']))
        for p in range(r['nP']):
            freqs.append(float(r['freqs'][p]))
            knots.extend(int(w) for w in r['words'][p])
            scales.append(float(r['scale'][p]))
            # cycle models carry TRUE phases (waveform-exact chips); other models keep the historic
            # golden-ratio scatter, now stored instead of computed so the voice has ONE code path.
            ph = float(r['phases'][p]) if r.get('phases') is not None else (((off + p) * 7 + mi_ * 13) * 0.6180339887) % 1.0
            phases.append(int(round(ph * 256.0)) & 255)
    if not md:                                             # GLSL forbids zero-size arrays
        hdr.append("vec4(0.0,0.0,0.0,-1.0)"); freqs.append(0.0); knots.extend([0, 0, 0]); scales.append(0.0); phases.append(0)
    while len(phases) % 4: phases.append(0)
    phase_words = [phases[i] | (phases[i+1] << 8) | (phases[i+2] << 16) | (phases[i+3] << 24) for i in range(0, len(phases), 4)]
    sf_rows = []
    for r in sf:
        sf_rows.append(len(knots)); knots.extend(int(w) for w in r['env_words'])
    ff = lambda v: ("%.8g" % v) + ("" if ("." in "%.8g" % v or "e" in "%.8g" % v) else ".0")
    fs = lambda v: ("%.6g" % v) + ("" if ("." in "%.6g" % v or "e" in "%.6g" % v) else ".0")
    i32 = lambda w: (int(w) - (1 << 32)) if int(w) >= (1 << 31) else int(w)
    g = [
        "// --modal: tonal samples as partial-envelope models (modal_bake.py); PCM omitted for these.",
        "// Explicit per-partial frequency => harmonic AND inharmonic/chord samples (partial tracking).",
        "#define MODAL_TAU_INV %.6f" % (1.0 / TAU_LOG),
        "#define MODAL_KS %.9f" % KS,
        "#define MODAL_MAXP %d" % MAX_PART,
        "const int MODAL_N = %d;" % len(records),
        "const int MODAL_NM = %d;" % len(md),
        "const int MODAL_NS = %d;" % len(sf),
        "// per-voice ORBAN pseudo-stereo width (energy share above 250 Hz): side = 0.40 * width * voice(P - 75)",
        "const float modalWidth[%d] = float[](%s);" % (len(records), ",".join("%.3f" % ps_width(r) for r in records)),
        "#define MODAL_PS_DELAY 75.0",
        "#define MODAL_PS_GAIN 0.40",
        "// per-voice L<->R MOTION (user 2026-09-12): depth, rate (cyc/src-sample), phase — hashed from f0; basses (< 100 Hz) 0",
        "const vec4 modalPan[%d] = vec4[](%s);" % (len(records), ",".join(
            "vec4(%s,%s,%s,0.0)" % tuple(ff(v) for v in _motion(r)) for r in records)),
        "const vec4 modalHdrA[%d] = vec4[](%s);" % (len(hdr), ",".join(hdr)),
        "const float modalFreq[%d] = float[](%s);" % (len(freqs), ",".join(ff(f) for f in freqs)),
        "const int modalKnots[%d] = int[](%s);" % (len(knots), ",".join(str(i32(w)) for w in knots)),
        "const float modalScale[%d] = float[](%s);" % (len(scales), ",".join(fs(s) for s in scales)),
        "const int modalPhase[%d] = int[](%s);   // per-partial start phase, 4 x 8-bit per int (1/256 cycle)" % (len(phase_words), ",".join(str(i32(w)) for w in phase_words)),
        "float modalByte(int row, int j){ int w = modalKnots[row + (j >> 2)]; return float((w >> (8 * (j & 3))) & 255) * 0.003921569; }",
        *([__import__('sf_bake').emit_sf_glsl(sf, sf_rows)] if sf else []),
        *([__import__('fm_bake').emit_fm_glsl(fm)] if fm else []),
        "// P = tracker SOURCE-sample position (_fSamplePosAcc): carries pitch/vibrato/porta exactly,",
        "// so envelope time is P*rateScale and each partial's phase is 2pi*freq*P.",
        "float modalSample(int mi, float P, bool looping){",
        *(["    if (mi >= MODAL_NM + MODAL_NS) return fmSample(mi - MODAL_NM - MODAL_NS, P, looping);   // FM tier"] if fm else []),
        *(["    if (mi >= MODAL_NM) return sfSample(mi - MODAL_NM, P, looping);   // source-filter tier"] if sf else []),
        "    vec4 H = modalHdrA[mi];",
        "    float te = P * H.x;                                    // envelope time, pitch-scaled like PCM",
        "    if (looping && H.w > 0.0) te = min(te, H.w);           // loop = hold the sustain knot",
        "    float u = clamp(log2(1.0 + te * MODAL_TAU_INV) * MODAL_KS, 0.0, 11.0);",
        "    int j0 = int(min(u, 10.0)); float fw = u - float(j0); fw = fw * fw * (3.0 - 2.0 * fw);",
        "    int nP = int(H.y), off = int(H.z);",
        "    float y = 0.0;",
        "    for (int k = 0; k < (P < -1e30 ? 9999 : MODAL_MAXP); k++){   // de-unroll: runtime bound so ANGLE emits ONE loop, not MODAL_MAXP inlined copies",
        "        if (k >= nP) break;",
        "        float f = modalFreq[off + k];",
        "        if (f > 0.45) continue;                            // above the source Nyquist",
        "        int row = (off + k) * 3;",
        "        float b0 = modalByte(row, j0), b1 = modalByte(row, j0 + 1);",
        "        float a = mix(b0 * b0 * b0, b1 * b1 * b1, fw) * modalScale[off + k];",
        "        float pk = float((modalPhase[(off + k) >> 2] >> (8 * ((off + k) & 3))) & 255) * 0.00390625;",
        "        float ph = 6.2831853 * (f * P + pk);",
        "        y += a * sin(ph);",
        "    }",
        "    return y;",
        "}",
        "// ORBAN side tap for the stateless pseudo-stereo: the same voice evaluated MODAL_PS_DELAY source",
        "// samples earlier (pitch-tracking like a sample-baked comb), weighted by the voice's HF share.",
        "float modalSide(int mi, float P, bool looping){",
        "    float w = modalWidth[mi]; vec4 mp = modalPan[mi];",
        "    float pd = P - MODAL_PS_DELAY;",
        "    float ps = (w < 0.02 || pd < 0.0) ? 0.0 : MODAL_PS_GAIN * w * modalSample(mi, pd, looping);",   # the delayed copy starts with the note (a negative position gave NaN)
        *(["    if (mi >= MODAL_NM && mi < MODAL_NM + MODAL_NS) ps += sfSide(mi - MODAL_NM, P, looping);   // oscillator PANNING of the synth stacks (sf_bake.assign_pans)",
           "    else if (mp.x != 0.0) ps += mp.x * sin(6.2831853 * mp.y * P + mp.z) * modalSample(mi, P, looping);   // partial / FM voices: L<->R motion"] if sf else
          ["    if (mp.x != 0.0) ps += mp.x * sin(6.2831853 * mp.y * P + mp.z) * modalSample(mi, P, looping);   // L<->R motion"]),
        "    return ps;",
        "}",
    ]
    return "\n".join(g) + "\n"


def report(records, all_samples):
    tot_raw = sum(r['raw_bytes'] for r in records); tot_mod = sum(r['modal_bytes'] for r in records)
    n_h = sum(1 for r in records if r.get('mode') == 'harmonic')
    n_t = sum(1 for r in records if r.get('mode') == 'tracks')
    n_s = sum(1 for r in records if str(r.get('mode', '')).startswith('sf'))
    n_f = sum(1 for r in records if r.get('kind') == 'fm')
    lines = [f"   --modal: {len(records)} of {all_samples} samples modelled "
             f"({tot_raw/1024:.1f} KB PCM -> {tot_mod/1024:.1f} KB tables, {tot_raw/max(tot_mod,1):.0f}x) "
             f"[{n_h} harmonic, {n_t} inharmonic/chord, {n_s} source-filter, {n_f} FM]"]
    for r in records:
        lines.append(f"      smp {r['index']:2d} {r.get('name','')[:18]:18s} {r.get('mode','?'):8s} "
                     f"harm {r['harmonicity']:.2f} f0 {r['f0_cps']*FIT_SR:6.1f} Hz nP {r['nP']:2d}  "
                     f"{r['raw_bytes']:6d} B -> {r['modal_bytes']:4d} B  gain {r.get('gain_cal', 1.0):.2f}"
                     + (f"  snr {r['fit_snr']:.1f}" if 'fit_snr' in r else "")
                     + (f"  Q{r['Q']:g} fc {r['fc0_cps']*FIT_SR:.0f}->{r['fc1_cps']*FIT_SR:.0f}Hz"
                        + (f" notes {1+len(r['notes'])}" if r.get('notes') else "")
                        + (f" drive{r['drive']:g}" if r.get('drive', 1) > 1 else "")
                        if r.get('kind') == 'sf' else ""))
    return "\n".join(lines)
