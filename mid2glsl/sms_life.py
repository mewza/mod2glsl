#!/usr/bin/env python3
"""sms_life.py — v2 SMS piano bake for mid2glsl --sms: the "life24" architecture
(ShaderToy 'Girl playing Grand Piano - Moonlight Sonata', sfcXRn — "this sounded
really good", user 2026-09-04), done by MEASUREMENT instead of a GPU search.

Per zone (one Salamander root every 6 semitones) and per measured partial the
voice is  Re{ c_p(t) · e^{j2π f_p t} }  with c_p a COMPLEX STEREO coefficient
(L.re, R.re, L.im, R.im) interpolated linearly between 12 knots on a log-time
axis  u = log2(1 + t/1.5ms) · 11/log2(1 + 6s/1.5ms)  → knots at 0, 1.7 ms, 5 ms,
13 ms, 29 ms, 64 ms, 0.14 s, 0.29 s, 0.62 s, 1.3 s, 2.8 s, 6 s. Amplitude AND
phase per knot, per channel: the attack transient, the two-stage decay and the
L/R decorrelation of the recording all live in the data. The model is LINEAR in
the knots, so they come from ONE direct least-squares fit of the stereo PCM.
What the partials miss (hammer noise, HF hash, soundboard thump) is measured
from the fit RESIDUAL as M/S band gains at the same knots (20-80 Hz + six
6-21 kHz bands, 8 hashed carriers each). Velocity = one-pole cutoff table fit
from the font's own velocity layers × fluidsynth-measured amplitude law;
envelope = the font's DAHDSR. Storage: cubic-companded signed bytes + a float
scale per partial (12 knots × 4 B = 3 uvec4 per partial). No output clamp.
"""
import math, os, json, hashlib, struct, subprocess, wave
import numpy as np
from sf2_bake import parse_sf2
from sms_bake import zone_pcm_stereo, _stft_mag, fit_inharmonicity, _write_cal_midi, _rms

LIKE     = os.environ.get('SMS_LIKE', 'sfcxrn')           # DEFAULT: the ShaderToy engine's constants (user 2026-09-05: 'now it is correct'); --sms-like none = plain
TAU_LOG  = 0.0015                     # log-time axis knee
T_MAX    = 6.0                        # last knot
NK       = 12
KS       = (NK - 1) / math.log2(1.0 + T_MAX / TAU_LOG)     # u = log2(1+t/τ)·KS
MAX_PART = 28
F_TOP    = float(os.environ.get('SMS_FTOP', '2200'))     # highest tracked partial (Hz) for f0 <= 440 Hz. sfcXRn stops its
F_TOP_HI = float(os.environ.get('SMS_FTOP_HI', '3600'))  # partials at ~2 kHz (bass/mid) / ~3.6 kHz (treble): the 2-15 kHz
                                      # inharmonic partials rendered as steady sines were the 'sitar' (user 2026-09-05);
                                      # above the cap only the residual noise bands play (15000 = the old full-band model)
LF_GAIN  = float(os.environ.get('SMS_LFGAIN', '1.62' if LIKE == 'sfcxrn' else '0'))  # 20-80 Hz 'board/room' band: their kLife24LowGain M (1.62)
LF_SIDE  = 1.14 / 1.62                                   # …and S (1.14), relative to M
BANDS    = ([(20.0, 80.0)] if LF_GAIN > 0 else []) + \
           ([(2500.0, 4000.0), (4000.0, 6000.0)] if os.environ.get('SMS_MIDBANDS', '0') == '1' else []) + \
           [(6000.0, 8000.0), (8000.0, 10000.0), (10000.0, 12000.0),
            (12000.0, 14000.0), (14000.0, 17000.0), (17000.0, 21000.0)]   # hammer-hash bands; the 20-80 Hz band is GONE
BAND_KMAX = 8                         # band gains zeroed from this knot on (0.62 s): late residual = hiss floor
NB       = len(BANDS)
NCAR     = 8                          # hashed carriers per band per M/S set
VEL_GRID = [16, 32, 48, 64, 80, 96, 112]
FC_MAX   = 40000.0
BASE_VEL = 100                        # velocity layer the knots are measured from
MASTER   = float(os.environ.get('SMS_MASTER', '1.61'))  # FLUIDSYNTH PARITY: player MASTER_GAIN 0.62 × 1.61 = 1 → one note in the
                                      # player == fluidsynth -g 0.6. (8.0 = v1's loudness slammed the player's softLimit:
                                      # boe pre-limiter peak 3.2, 8 % of samples at the ceiling = the 'sitar' buzz.)
VERSION  = 17
RMS_K0   = 5                          # knots >= this (t >= 64 ms): magnitude = measured partial RMS, polar interp
CACHE_DIR = '_sms_life_cache'


def u_of_t(t):
    return np.clip(np.log2(1.0 + np.maximum(t, 0.0) / TAU_LOG) * KS, 0.0, NK - 1.0)


def knot_times():
    return np.array([TAU_LOG * (2.0 ** (i / KS) - 1.0) for i in range(NK)])


def h01(j, sd):
    return (float(j) + 1.0) * 0.618034 + sd * 0.7548777 - math.floor((float(j) + 1.0) * 0.618034 + sd * 0.7548777)


# ── zones ───────────────────────────────────────────────────────────────────
def pick_life_zones(sf, key_lo=21, key_hi=108, vel=BASE_VEL, step=6, bank=0, prog=0):
    """One root every `step` semitones over [key_lo,key_hi] (nearest recorded
    root each time); every key is within ±3 of a zone."""
    zi = sf['zone_info']
    infos = [zi(z) for z in sf['presets'][(bank, prog)]]
    cands = {}
    for i in infos:
        if i['stype'] == 2 or not (i['vlo'] <= vel <= i['vhi']): continue
        rk = int(round(69 + 12 * math.log2(i['rootHz'] / 440.0)))
        cands.setdefault(rk, i)
    roots = sorted(cands)
    if not roots: raise SystemExit('sms_life: no sample zones for vel %d' % vel)
    if LIKE == 'sfcxrn':                                   # their grid: zone zi covers keys 24+6zi..29+6zi, root 27+6zi
        z0 = max(0, (key_lo - 24) // 6); z1 = max(z0, (key_hi - 24) // 6)
        out = []
        for zi in range(z0, z1 + 1):
            r = min(roots, key=lambda x: (abs(x - (27 + 6 * zi)), x))
            out.append({'root': r, 'info': cands[r], 'zi': zi})
        return out
    picks = []; g = key_lo
    while True:
        r = min(roots, key=lambda x: (abs(x - g), x))
        if r not in picks: picks.append(r)
        if g >= key_hi: break
        g += step
    return [{'root': r, 'info': cands[r]} for r in sorted(picks)]


# ── analysis ────────────────────────────────────────────────────────────────
def zone_pcm_looped(sf, info, min_s=7.0):
    """zone_pcm_stereo + the font's sustain LOOP tiled out to >= min_s, the way
    fluidsynth keeps a looped zone sounding (SGM/Wurlitzer-class fonts hold 2-3 s
    samples + loop; the SF2 envelope then shapes the decay — which the voice
    applies). Unlooped zones (Salamander) come back unchanged."""
    L, R, sr = zone_pcm_stereo(sf, info)
    if not info.get('looped'): return L, R, sr
    def ext(x, s):
        ls, le = s['ls'] - s['start'], s['le'] - s['start']
        if not (0 <= ls < le <= len(x)) or le - ls < 16: return x
        need = int(min_s * sr)
        if len(x) >= need: return x
        head = x[:le]; loop = x[ls:le]
        reps = int(math.ceil((need - le) / (le - ls))) + 1
        return np.concatenate([head, np.tile(loop, reps)])[:need].astype(np.float32)
    L2 = ext(L, info['samp']); R2 = ext(R, info['samp2']) if info.get('samp2') else L2
    n = min(len(L2), len(R2))
    return L2[:n], R2[:n], sr


def measure_partial_freqs(x, sr, f0, B0, nP, win_s=6.0, skip_s=0.15, chans=None):
    """Per partial: the MAIN line f_a and, when the cluster shows a second string,
    the UNISON line f_b with amplitude ratio r (≤1) and phase offset Δφ at t=0 —
    from a ≤6 s Hann window (0.7 Hz line resolution) that skips the hammer smear.
    The pair is played as ONE template carrier e^{jω_a t} + r·e^{j(ω_b t+Δφ)} so the
    strings' beating (±4-5 dB wobble in real sustain) comes out of the physics
    instead of the knots, which cannot carry 0.5-3 Hz. Tracks inharmonicity as it
    goes (B re-fit from the partials already measured).
    chans=(L, R): the second string's weight r and phase Δφ are measured PER MIC
    (each mic hears the two strings differently — that is what makes the recording's
    L/R phase relation drift over the note), plus string a's own L→R offset dlr.
    → freqs, f2, r2[nP,2], dphi[nP,2], dlr, ok, B"""
    n = min(len(x), int(win_s * sr)); s0 = min(int(skip_s * sr), n // 4)
    seg = x[s0:n].astype(np.float64); w = np.hanning(len(seg)); segw = seg * w
    nfft = 1 << int(math.ceil(math.log2(len(seg) * 4)))
    X2 = np.abs(np.fft.rfft(segw, nfft)) ** 2
    binw = sr / nfft; lobe = int(round(4.0 * nfft / len(seg)))          # Hann main lobe in padded bins
    xmax = float(X2.max()) + 1e-24
    t_abs = (np.arange(len(seg)) + s0) / sr
    def refine(b):
        a, c, d = float(X2[b - 1]), float(X2[b]), float(X2[b + 1]); den = a - 2.0 * c + d
        off = 0.5 * (a - d) / den if abs(den) > 1e-30 else 0.0
        return (b + max(-1.0, min(1.0, off))) * binw
    def phase_at0(fq):                                                  # windowed projection, absolute time → φ at t=0
        z = np.dot(segw, np.exp(-2j * np.pi * fq * t_abs)); return float(np.angle(z))
    freqs = np.zeros(nP); f2 = np.zeros(nP); r2 = np.zeros((nP, 2)); dphi = np.zeros((nP, 2)); dlr = np.zeros(nP); ok = np.zeros(nP, bool)
    chw = [(np.asarray(c[s0:n], np.float64) * w) for c in chans] if chans is not None else [segw, segw]
    def proj(cw, fq): return np.dot(cw, np.exp(-2j * np.pi * fq * t_abs))
    B = B0; f1 = f0
    for p in range(1, nP + 1):
        fe = p * f1 * math.sqrt(1.0 + B * p * p)
        half = 0.42 * f1
        lo = max(2, int((fe - half) / binw)); hi = min(len(X2) - 3, int((fe + half) / binw))
        freqs[p - 1] = fe
        if hi <= lo + 2: continue
        cl = X2[lo:hi + 1]
        b = lo + int(np.argmax(cl))
        if X2[b] < 1e-8 * xmax or X2[b] < 16.0 * float(np.median(cl)): continue      # no line here
        fa = refine(b); freqs[p - 1] = fa; ok[p - 1] = True
        zaL, zaR = proj(chw[0], fa), proj(chw[1], fa)
        dlr[p - 1] = float(np.angle(zaL * np.conj(zaR)))                  # string a: φ_L − φ_R
        # second string: strongest OTHER local maximum, ≥ one main lobe away, ≥ 0.15 of the main
        # amplitude, within the unison-detune range (grows with partial number)
        loc = np.where((cl[1:-1] > cl[:-2]) & (cl[1:-1] >= cl[2:]))[0] + 1 + lo
        best = None
        for j in loc:
            if abs(j - b) < lobe: continue
            fj = j * binw
            if abs(fj - fa) > max(12.0, 0.02 * fa): continue
            if X2[j] < 0.0225 * X2[b]: continue
            if best is None or X2[j] > X2[best]: best = j
        if best is not None:
            fb = refine(best); f2[p - 1] = fb
            for ch, za in enumerate((zaL, zaR)):                            # per mic: weight + phase of string b vs a
                zb = proj(chw[ch], fb)
                r2[p - 1, ch] = min(2.0, float(abs(zb) / max(abs(za), 1e-12)))
                dphi[p - 1, ch] = float(np.angle(zb) - np.angle(za))
        if p == 1: f1 = fa
        elif p >= 3:                                   # running inharmonicity re-fit
            ks = np.array([q for q in range(2, p + 1) if ok[q - 1]], float)
            if len(ks) >= 2:
                ys = (freqs[ks.astype(int) - 1] / (ks * f1)) ** 2 - 1.0
                Bn = float(np.sum(ys * ks ** 2) / np.sum(ks ** 4))
                if 0.0 <= Bn < 3e-3: B = Bn
    return freqs, f2, r2, dphi, dlr, ok, B


_CLUSTER_C = {}
def _cluster_norm(win):
    """power(5-bin Hann cluster) → sinusoid amplitude: calibrated on unit sines at
    0..0.5-bin offsets (Parseval inside the main lobe is offset-invariant to ~2 %)."""
    if win not in _CLUSTER_C:
        w = np.hanning(win); acc = []
        for d in np.linspace(0.0, 0.5, 6):
            k = win // 8 + d
            X = np.abs(np.fft.rfft(np.sin(2.0 * np.pi * k * np.arange(win) / win) * w)) ** 2
            b = int(round(k)); acc.append(X[b - 2:b + 3].sum())
        _CLUSTER_C[win] = math.sqrt(float(np.mean(acc)))
    return _CLUSTER_C[win]


def partial_rms_knots(x, sr, freqs, f1):
    """(nP, NK) sinusoid-equivalent AMPLITUDE of each partial at each knot time:
    85 ms STFT frames (Hann 4096) POWER-pooled over a SHORT neighbourhood of t_i
    (±max(40 ms, 12 %·t_i) — a knot is an instantaneous level, not the RMS of the
    whole inter-knot span, which for a decaying partial rides the loud early part
    +5…+10 dB), 5-bin cluster around the tracked peak (both unison strings + their
    beating), minus the local noise floor (median of bins 6…12 away, inside the
    inter-partial band; skipped for bass where neighbours are that close).
    NaN below RMS_K0 (the LS attack knots)."""
    M, hop, win = _stft_mag(x, sr)
    P = M.astype(np.float64) ** 2
    binw = sr / win; fps = sr / hop; nfr = P.shape[0]; nb = P.shape[1]
    C = _cluster_norm(win)
    kt = knot_times(); nP = len(freqs)
    out = np.full((nP, NK), np.nan)
    use_noise = (f1 / binw) >= 8.0
    for i in range(RMS_K0, NK):
        h = max(0.04, 0.12 * kt[i])
        fa = int(max(0.0, kt[i] - h) * fps); fb = min(nfr, int((kt[i] + h) * fps) + 1)
        if fb <= fa: out[:, i] = 0.0; continue
        Pm = P[fa:fb].mean(axis=0)
        for p, fp in enumerate(freqs):
            b0 = int(round(fp / binw))
            lo = max(3, b0 - 3); hi = min(nb - 4, b0 + 3)
            if hi < lo: out[p, i] = 0.0; continue
            bp = lo + int(np.argmax(Pm[lo:hi + 1]))
            clus = float(Pm[bp - 2:bp + 3].sum())
            noise = 0.0
            if use_noise:
                far = [Pm[j] for j in list(range(bp - 12, bp - 5)) + list(range(bp + 6, bp + 13))
                       if 1 <= j < nb - 1 and abs(j * binw - fp) <= 0.4 * f1]
                if len(far) >= 4: noise = float(np.median(far))
            # SNR GATE: a dead partial's 5-bin cluster is the max of ~7 noise bins (+3-5 dB) → it never reached
            # zero and every note carried a persistent HF shimmer (our >12.8 kHz floor sat 14 dB above
            # fluidsynth's in quiet frames = the 'sitar'). Below 3× the floor power the partial is silent.
            if use_noise and clus < 3.0 * 5.0 * noise: out[p, i] = 0.0; continue
            out[p, i] = math.sqrt(max(clus - 5.0 * noise, 0.0)) / C
    # absolute floor: −80 dB re the zone's loudest partial knot → 0
    pk = float(np.nanmax(out)) if np.isfinite(out).any() else 0.0
    out[out < 1e-4 * pk] = 0.0
    return out


def tail_slope_partials(A):
    """dB/s of the summed partial power between the 1.33 s and 6 s knots (noise-corrected
    cluster amplitudes) — the recording's own late decay, not its hiss floor."""
    P = np.nansum(A ** 2, axis=0)                                        # (NK,) total partial power per knot
    kt = knot_times()
    for a, b in ((9, 11), (9, 10), (8, 10)):
        if P[a] > 0.0 and P[b] > 0.0:
            return float(np.clip(10.0 * math.log10(P[b] / P[a]) / (kt[b] - kt[a]), -60.0, -1.0))
    return -40.0


def lr_phase_offsets(L, R, sr, freqs, t0=0.3, t1=3.0):
    """Per partial: the L→R phase offset of the recording (cross-spectrum angle at the
    partial's bin, power-weighted over 0.3-3 s). Held sustain phases are otherwise
    arbitrary per channel → the stereo image collapses to diffuse (corr 0.2 vs 0.8)."""
    win = 4096; hop = int(round(sr / 60.0)); w = np.hanning(win)
    fa = int(t0 * sr); fb = min(len(L), len(R), int(t1 * sr)) - win
    acc = np.zeros(len(freqs), np.complex128); binw = sr / win
    for s in range(fa, max(fa + 1, fb), hop):
        XL = np.fft.rfft(L[s:s + win] * w); XR = np.fft.rfft(R[s:s + win] * w)
        for p, fp in enumerate(freqs):
            b = int(round(fp / binw))
            if 1 <= b < len(XL) - 1: acc[p] += XL[b] * np.conj(XR[b])
    return np.angle(acc)                                                   # φ_L − φ_R


def sustain_fix(coef, AL, AR, coh=None, dlr=None):
    """Knots >= RMS_K0: magnitude := measured RMS amplitude (per channel); phase := the
    LS phase where the LS knot is coherent (|c_LS| >= coh·A), else HELD from the
    previous knot (a beating pair cancels in the LS average — its phase is noise).
    The shader interpolates these knots in polar form → no mid-knot dips."""
    c = coef.copy()                                              # (p, knot, re/im, L/R)
    nP = c.shape[0]
    phL = np.zeros((nP, NK))
    for ch, A in ((0, AL), (1, AR)):
        for p in range(nP):
            prev = math.atan2(c[p, RMS_K0 - 1, 1, ch], c[p, RMS_K0 - 1, 0, ch])
            for i in range(RMS_K0, NK):
                a = float(A[p, i]) if np.isfinite(A[p, i]) else 0.0
                re, im = float(c[p, i, 0, ch]), float(c[p, i, 1, ch])
                mls = math.hypot(re, im)
                # phase HELD from the last attack knot: mixing LS and held phases made the polar
                # interpolation glide up to 45 cents between knots = sitar 'meend' (user 2026-09-05)
                ph = math.atan2(im, re) if (coh is not None and mls >= coh * a and mls > 0.0) else prev
                if ch == 1 and dlr is not None: ph = phL[p, i] - float(dlr[p])   # R follows L by the measured mic offset
                c[p, i, 0, ch] = a * math.cos(ph); c[p, i, 1, ch] = a * math.sin(ph)
                prev = ph
                if ch == 0: phL[p, i] = ph
    return c


def fit_knots(L, R, sr, freqs, f2=None, r2=None, dphi=None, lam=2e-3, chunk=16384):
    """Per channel (the unison template differs per mic): solve L and R separately."""
    n = min(len(L), len(R), int(T_MAX * sr) + 1)
    outs = []; res = np.zeros((n, 2)); X = np.zeros((n, 2))
    for ch, x in enumerate((L, R)):
        rr = None if r2 is None else np.asarray(r2)[:, ch]; dd = None if dphi is None else np.asarray(dphi)[:, ch]
        c1, r1, x1 = _fit_knots_1ch(x, sr, freqs, f2, rr, dd, lam, chunk)
        outs.append(c1); res[:, ch] = r1[:, 0]; X[:, ch] = x1[:, 0]
    coef = np.stack([outs[0], outs[1]], axis=3)                                   # (p, knot, re/im, L/R)
    return coef, res, X


def _fit_knots_1ch(L, sr, freqs, f2=None, r2=None, dphi=None, lam=2e-3, chunk=16384):
    R = L
    """Direct LS fit of the log-axis complex knots (both channels, one solve).
    Basis: Λ_i(u(t))·cos(2πf_p t) and −Λ_i(u(t))·sin(2πf_p t) → c = re + j·im,
    partial p contributes re·cos − im·sin (what the GLSL evaluates)."""
    n = min(len(L), len(R), int(T_MAX * sr) + 1)
    t = np.arange(n) / sr
    u = u_of_t(t)
    i0 = np.minimum(u.astype(np.int64), NK - 2)
    w1 = u - i0; w0 = 1.0 - w1
    nP = len(freqs); nU = nP * NK * 2
    X = np.stack([L[:n], R[:n]], axis=1).astype(np.float64)
    ATA = np.zeros((nU, nU)); ATb = np.zeros((nU, 2))
    freqs = np.asarray(freqs, np.float64)
    pair = f2 is not None and r2 is not None and np.any(np.asarray(r2) > 0)

    def basis(s, e):
        m = e - s
        ph = (2.0 * np.pi) * t[s:e, None] * freqs[None, :]
        cs = np.cos(ph); sn = -np.sin(ph)
        if pair:                                                        # unison template: + r·e^{j(ω_b t + Δφ)}
            ph2 = (2.0 * np.pi) * t[s:e, None] * np.asarray(f2)[None, :] + np.asarray(dphi)[None, :]
            rr = np.asarray(r2)[None, :]
            cs = cs + rr * np.cos(ph2); sn = sn - rr * np.sin(ph2)
        A = np.zeros((m, nP, NK, 2))
        r = np.arange(m)[:, None]; pp = np.arange(nP)[None, :]
        k0 = i0[s:e, None]
        A[r, pp, k0, 0] = w0[s:e, None] * cs
        A[r, pp, k0, 1] = w0[s:e, None] * sn
        A[r, pp, k0 + 1, 0] = w1[s:e, None] * cs
        A[r, pp, k0 + 1, 1] = w1[s:e, None] * sn
        return A.reshape(m, nU)

    for s in range(0, n, chunk):
        A = basis(s, min(n, s + chunk))
        ATA += A.T @ A
        ATb += A.T @ X[s:s + A.shape[0]]
    d = np.diag(ATA).copy()
    ATA[np.diag_indices(nU)] += lam * d + 1e-6 * float(d.max())   # relative ridge: stabilises the
    C = np.linalg.solve(ATA, ATb)                                   # 2 ms attack knots of bass zones
    res = X.copy()
    for s in range(0, n, chunk):
        A = basis(s, min(n, s + chunk))
        res[s:s + A.shape[0]] -= A @ C
    coef = C.reshape(nP, NK, 2, 2)[:, :, :, 0]   # one channel: (partial, knot, re/im)
    return coef, res[:, :1], X[:, :1]


def band_gains(res, sr, freqs):
    """Residual → (NB, NK, 2) M/S gains for NCAR unit carriers per set: the
    hammer/HF hash and the LF thump the partial model did not explain, at the
    knot times. Bins within ±1.2 % of a modelled partial are notched."""
    kt = knot_times()
    M = 0.5 * (res[:, 0] + res[:, 1]); S = 0.5 * (res[:, 0] - res[:, 1])
    n = len(M)
    out = np.zeros((NB, NK, 2))
    car_rms = math.sqrt(NCAR * 0.5)
    for i in range(NK):
        prev = kt[i - 1] if i > 0 else 0.0
        nxt = kt[i + 1] if i < NK - 1 else kt[i] + (kt[i] - kt[i - 1])
        for b, (lo, hi) in enumerate(BANDS):
            h = max(0.5 * (nxt - prev), 2.5 / lo, 0.003)
            s = int(max(0.0, kt[i] - h) * sr); e = int(min(n, (kt[i] + h) * sr))
            if e - s < 32: continue
            w = np.hanning(e - s)
            f = np.fft.rfftfreq(e - s, 1.0 / sr)
            binw = sr / (e - s)
            mask = (f >= lo) & (f < hi)
            for fp in freqs:
                if lo * 0.9 < fp < hi * 1.1:
                    mask &= np.abs(f - fp) > max(0.012 * fp, 2.5 * binw)
            if not mask.any(): continue
            for ch, x in enumerate((M, S)):
                Xf = np.fft.rfft(x[s:e] * w)
                P = 2.0 * float(np.sum(np.abs(Xf[mask]) ** 2)) / ((e - s) * float(np.sum(w * w)))
                out[b, i, ch] = math.sqrt(max(P, 0.0)) / car_rms
    return out


def tail_slope(L, R, sr):
    """dB/s of the recording past the last knot (6 s) — the voice keeps decaying
    at this rate instead of holding the 6 s level forever under the pedal."""
    n = min(len(L), len(R)); dur = n / sr
    if dur < 7.5: return -40.0
    x = 0.5 * (L[:n] + R[:n])
    def rms_db(a, b): return 20.0 * math.log10(max(_rms(x[int(a * sr):int(b * sr)]), 1e-9))
    t1 = min(dur - 0.25, 12.0)
    d0 = rms_db(5.5, 6.5); d1 = rms_db(t1 - 1.0, t1)
    return float(np.clip((d1 - d0) / ((t1 - 0.5) - 6.0), -60.0, -1.5))


def analyze_zone_life(sf, sf_path, zone, verbose=True):
    info = zone['info']; root = zone['root']
    tag = hashlib.md5(f"{os.path.basename(sf_path)}|{root}|{info['vlo']}|v{VERSION}|{F_TOP}|{F_TOP_HI}|{len(BANDS)}|{LIKE}|{LF_GAIN}".encode()).hexdigest()[:12]
    os.makedirs(CACHE_DIR, exist_ok=True)
    cp = os.path.join(CACHE_DIR, f"zone_{root:03d}_{tag}.npz")
    if os.path.exists(cp):
        d = np.load(cp)
        z = {k: d[k] for k in d.files}
    else:
        L, R, sr = zone_pcm_looped(sf, info)
        # ONSET ALIGNMENT: Salamander keeps ~15 ms of near-silence before the hammer; with knot 0 at
        # t=0 the 1.7/5/13 ms knots sat in that silence and the rise was interpolated 13→29 ms:
        # a sluggish, plucky onset (−30 dB in the first 5 ms) plus pre-echo. Start the clock at the hit.
        env = np.sqrt(np.convolve((0.5 * (L + R)) ** 2, np.ones(int(0.001 * sr)) / int(0.001 * sr), 'same'))
        thr = 0.02 * float(env.max())
        on = int(np.argmax(env > thr)) if (env > thr).any() else 0
        on = max(0, on - int(0.0005 * sr))
        L, R = L[on:], R[on:]
        f0 = info['rootHz']
        mono = 0.5 * (L + R)
        ftop = F_TOP if f0 <= 440.0 else F_TOP_HI
        nP = int(min(MAX_PART, max(3, min(0.45 * sr / f0, ftop / f0))))
        M, hop, win = _stft_mag(mono[:int(min(len(mono), 3.0 * sr))], sr)
        B0 = fit_inharmonicity(M, sr, win, f0)
        freqs, f2, r2, dphi, dlr, ok, B = measure_partial_freqs(mono, sr, f0, B0, nP, chans=(L, R))
        coef_ls, res, X = fit_knots(L, R, sr, freqs, f2, r2, dphi)
        f1 = freqs[0] if freqs[0] > 0 else f0
        AL = partial_rms_knots(L, sr, freqs, f1); AR = partial_rms_knots(R, sr, freqs, f1)
        coef = sustain_fix(coef_ls, AL / np.sqrt(1.0 + r2[:, 0] ** 2)[:, None],   # cluster RMS → template amplitude, per mic
                           AR / np.sqrt(1.0 + r2[:, 1] ** 2)[:, None], dlr=dlr)  # R phase = L − string-a mic offset
        slope = tail_slope_partials(0.5 * (AL + AR))
        mls = np.hypot(coef_ls[:, RMS_K0:, 0, :], coef_ls[:, RMS_K0:, 1, :]).mean(axis=2)     # (p, knots) LS magnitude
        arms = 0.5 * (AL[:, RMS_K0:] + AR[:, RMS_K0:])
        sus_db = float(np.median(20.0 * np.log10((arms + 1e-9) / (mls + 1e-9))))              # how much the LS sustain was under
        bands = band_gains(res, sr, freqs)
        if LIKE != 'sfcxrn':                                                          # (their bands run through the whole note)
            floor = np.median(bands[:, 9:, :], axis=1, keepdims=True)                # knots 9-11: hammer gone, hiss remains
            bands = np.sqrt(np.maximum(bands ** 2 - floor ** 2, 0.0)); bands[:, BAND_KMAX:, :] = 0.0
        if LF_GAIN > 0: bands[0, :, 0] *= LF_GAIN; bands[0, :, 1] *= LF_GAIN * LF_SIDE
        fitq = 1.0 - float(np.sum(res ** 2)) / max(float(np.sum(X ** 2)), 1e-12)
        env = np.array([info['attack'], info['hold'], info['decay'], info['sus'], info['release']])
        z = dict(freqs=freqs, f2=f2, r2=r2, dphi=dphi, ok=ok, coef=coef, bands=bands, slope=np.float64(slope), preroll_ms=np.float64(1000.0 * on / sr),
                 fitq=np.float64(fitq), sr=np.float64(sr), B=np.float64(B), env=env,
                 pk=np.float64(float(np.abs(X).max())), dur=np.float64(len(L) / sr), sus_db=np.float64(sus_db))
        np.savez(cp, **z)
    z['root'] = root; z['info'] = info; z['zi'] = zone.get('zi', -1)
    if verbose:
        print(f"    zone root {root:3d} f0 {info['rootHz']:7.2f} Hz  {len(z['freqs'])} partials  "
              f"B {float(z['B']):.2e}  LS fit {100.0 * float(z['fitq']):5.1f}%  sustain restored {float(z.get('sus_db', 0.0)):+5.1f} dB  "
              f"tail {float(z['slope']):6.1f} dB/s  sample {float(z['dur']):.1f} s  pairs {int((np.asarray(z['f2']) > 0).sum())}/{len(z['freqs'])}  pre-roll {float(z.get('preroll_ms', 0.0)):.1f} ms")
    return z


# ── quantisation (the GLSL byte layout) ─────────────────────────────────────
def quantize_zone(z):
    coef = z['coef']                                   # (p, knot, re/im, L/R)
    nP = coef.shape[0]
    scale = np.maximum(np.abs(coef).reshape(nP, -1).max(axis=1), 1e-9)
    b = np.cbrt(coef / scale[:, None, None, None])
    q = np.clip(np.round(127.0 + 127.0 * b), 0, 254).astype(np.uint32)   # (p, i, comp, ch)
    q4 = q.reshape(nP, NK, 4)                          # byte order Lre, Rre, Lim, Rim
    w32 = q4[..., 0] | (q4[..., 1] << 8) | (q4[..., 2] << 16) | (q4[..., 3] << 24)
    bands = z['bands']                                 # (NB, NK, 2) ≥ 0
    bs = float(max(bands.max(), 0.0))
    if bs > 0.0:
        bq = np.clip(np.round(255.0 * np.cbrt(bands / bs)), 0, 255).astype(np.uint8)
    else:
        bq = np.zeros(bands.shape, np.uint8)
    return dict(scale=scale, w32=w32.astype(np.uint32), bscale=bs, band_q8=bq)


def dequant_knots(w32, scale):
    """→ (p, NK, 4) coefficients exactly as the shader decodes them."""
    b4 = np.stack([(w32 >> (8 * j)) & 255 for j in range(4)], axis=-1).astype(np.float64)
    b = (b4 - 127.0) / 127.0
    return b ** 3 * scale[:, None, None]


def dequant_bands(bq8, bs):
    b = bq8.astype(np.float64) / 255.0
    return b ** 3 * bs


# ── velocity: one-pole cutoff table from the font's own layers ──────────────
def _layer_partial_amps(sf, info, freqs, seg_s=0.6, avg_s=0.35):
    L, R, sr = zone_pcm_stereo(sf, info)
    x = 0.5 * (L + R); x = x[:int(seg_s * sr)]
    win = 4096
    if len(x) < win + 1024: x = np.pad(x, (0, win + 1024 - len(x)))
    M, hop, w = _stft_mag(x, sr, win=win)
    fr = M[:max(1, int(avg_s * sr / hop))].mean(axis=0)
    binw = sr / win
    amps = np.zeros(len(freqs))
    for p, f in enumerate(freqs):
        b = int(round(f / binw)); lo = max(1, b - 2); hi = min(len(fr) - 1, b + 3)
        amps[p] = float(fr[lo:hi].max()) if hi > lo else 0.0
    return amps


def fit_velocity_filter(sf, zones_an, base_vel=BASE_VEL, verbose=True):
    """For every velocity layer: the one-pole cutoff whose tilt best maps the
    base layer's partial spectrum onto that layer's (free broadband gain —
    absolute level is the amplitude law's job). Pooled over zones, resampled
    to VEL_GRID (log2 Hz), monotonic in velocity."""
    zi = sf['zone_info']; infos = [zi(z) for z in sf['presets'][(0, 0)]]
    layers = sorted({(i['vlo'], i['vhi']) for i in infos})
    acc = {lay: [] for lay in layers}
    for z in zones_an:
        rk = z['root']; freqs = np.asarray(z['freqs'])
        base = next((i for i in infos if i['lo'] <= rk <= i['hi'] and i['vlo'] <= base_vel <= i['vhi'] and i['stype'] != 2), None)
        if base is None: continue
        A0 = _layer_partial_amps(sf, base, freqs)
        ok = A0 > 1e-3 * A0.max()
        if ok.sum() < 3: continue
        for lay in layers:
            info = next((i for i in infos if i['lo'] <= rk <= i['hi'] and i['vlo'] == lay[0] and i['stype'] != 2), None)
            if info is None: continue
            A1 = _layer_partial_amps(sf, info, freqs)
            fr = freqs[ok]
            rdb = 20.0 * np.log10(np.maximum(A1[ok], 1e-9) / np.maximum(A0[ok], 1e-9))
            w = np.sqrt(A0[ok])
            best = None
            for fc in np.geomspace(150.0, FC_MAX, 240):
                h = -10.0 * np.log10(1.0 + (fr / fc) ** 2)
                G = float(np.sum(w * (rdb - h)) / np.sum(w))
                err = float(np.sum(w * (rdb - h - G) ** 2))
                if best is None or err < best[0]: best = (err, fc, G)
            acc[lay].append((math.log2(best[1]), best[2], int(ok.sum())))
    mids, lf, gdb = [], [], []
    for lay in layers:
        if not acc[lay]: continue
        ws = np.array([a[2] for a in acc[lay]], float)
        mids.append(0.5 * (lay[0] + lay[1]))
        lf.append(float(np.sum(ws * np.array([a[0] for a in acc[lay]])) / np.sum(ws)))
        gdb.append(float(np.sum(ws * np.array([a[1] for a in acc[lay]])) / np.sum(ws)))
    mids = np.array(mids); lf = np.array(lf)
    tab = np.interp(VEL_GRID, mids, lf)
    tab = np.minimum(np.maximum.accumulate(tab), math.log2(FC_MAX))
    if verbose:
        print("    velocity layers → cutoff: " + "  ".join(f"v{m:.0f}:{2 ** l / 1000:.1f}k/{g:+.0f}dB" for m, l, g in zip(mids, lf, gdb)))
        print("    table (vel 16..112):     " + "  ".join(f"{2 ** x / 1000:.1f}k" for x in tab))
    return tab


def vel_fc(vf_log2, v01):
    fz = min(max(v01 * 127.0 / 16.0 - 1.0, 0.0), 6.0)
    vi = min(int(fz), 5); fr = fz - vi
    return 2.0 ** (vf_log2[vi] * (1.0 - fr) + vf_log2[vi + 1] * fr)


# ── numpy twin of the GLSL voice ────────────────────────────────────────────
def resynth_life(model, zidx, key, v01, dur, sr=44100, held=None, bands_on=True):
    zq = model['zones'][zidx]
    root = zq['root']; rate = 2.0 ** ((key - root) / 12.0)
    n = int(dur * sr); t = np.arange(n) / sr
    te = t * rate ** (1.0 if model.get('like') == 'sfcxrn' else 0.6)
    u = u_of_t(te); i0 = np.minimum(u.astype(int), NK - 2); fu = (u - i0)[:, None]
    if model.get('like') == 'sfcxrn':
        velq = int(math.floor(v01 * 127.0 + 0.5) - 2) // 4 if v01 * 127.0 >= 2 else 0
        fc = 2.0 ** model['vf_log2'][min(max(velq // 4 - 1, 0), 6)]
    else:
        fc = vel_fc(model['vf_log2'], v01)
    cq = zq['coef_q']                                   # (p, NK, 4)
    y = np.zeros((n, 2))
    for p, f in enumerate(zq['freqs']):
        f = float(f) * rate
        if f > 19500.0: break
        c = cq[p, i0] * (1.0 - fu) + cq[p, i0 + 1] * fu
        pol = i0 >= RMS_K0                                    # sustain knots: polar (no mid-knot dips)
        if pol.any():
            c0 = cq[p, i0[pol]]; c1 = cq[p, i0[pol] + 1]; w = fu[pol]
            for re_i, im_i in ((0, 2), (1, 3)):
                m0 = np.hypot(c0[:, re_i], c0[:, im_i]); m1 = np.hypot(c1[:, re_i], c1[:, im_i])
                a0 = np.arctan2(c0[:, im_i], c0[:, re_i]); a1 = np.arctan2(c1[:, im_i], c1[:, re_i])
                da = a1 - a0; da -= 2.0 * np.pi * np.floor(da / (2.0 * np.pi) + 0.5)
                m = m0 * (1.0 - w[:, 0]) + m1 * w[:, 0]; a = a0 + da * w[:, 0]
                okm = (m0 >= 1e-7) & (m1 >= 1e-7)                 # same zero-knot guard as the shader
                cre = np.where(okm, m * np.cos(a), c[pol, re_i]); cim = np.where(okm, m * np.sin(a), c[pol, im_i])
                c[pol, re_i] = cre; c[pol, im_i] = cim
        x = f / fc; nrm = 1.0 / (1.0 + x * x)
        cLre = (c[:, 0] + x * c[:, 2]) * nrm; cLim = (c[:, 2] - x * c[:, 0]) * nrm
        cRre = (c[:, 1] + x * c[:, 3]) * nrm; cRim = (c[:, 3] - x * c[:, 1]) * nrm
        ph = 2.0 * np.pi * f * t; cs = np.cos(ph); sn = np.sin(ph)
        csL, snL, csR, snR = cs, sn, cs, sn
        if zq['f2'][p] > 0.0:
            ph2 = 2.0 * np.pi * float(zq['f2'][p]) * rate * t
            rL, rR = float(zq['r2'][p][0]), float(zq['r2'][p][1]); dL, dR = float(zq['dphi'][p][0]), float(zq['dphi'][p][1])
            csL = cs + rL * np.cos(ph2 + dL); snL = sn + rL * np.sin(ph2 + dL)
            csR = cs + rR * np.cos(ph2 + dR); snR = sn + rR * np.sin(ph2 + dR)
        y[:, 0] += cLre * csL - cLim * snL
        y[:, 1] += cRre * csR - cRim * snR
    tail = te > T_MAX
    if tail.any():
        y[tail] *= (2.0 ** (float(zq['slope']) * (te[tail] - T_MAX) / 6.0206))[:, None]
    if bands_on and zq['bscale'] > 0.0:
        ub = u_of_t(t); j0 = np.minimum(ub.astype(int), NK - 2); fb = (ub - j0)[:, None]
        bq = zq['band_gq']                              # (NB, NK, 2)
        for b, (lo, hi) in enumerate(BANDS):
            g = bq[b, j0] * (1.0 - fb) + bq[b, j0 + 1] * fb
            if g.max() < 1e-7: continue
            sd = b * 3.1 + math.floor(key) * 0.37
            sm = np.zeros(n); ss = np.zeros(n)
            for j in range(NCAR):
                fm = lo + (hi - lo) * h01(j, sd); fs = lo + (hi - lo) * h01(j, sd + 11.0)
                sm += np.sin(2.0 * np.pi * (fm * t + h01(j, sd + 23.0)))
                ss += np.sin(2.0 * np.pi * (fs * t + h01(j, sd + 37.0)))
            y[:, 0] += g[:, 0] * sm + g[:, 1] * ss
            y[:, 1] += g[:, 0] * sm - g[:, 1] * ss
    att, hold, dec, sus, rel = [float(v) for v in zq['env']]
    like = model.get('like') == 'sfcxrn'
    if like: att = 0.003
    relRate = 60.0 if like else 96.0
    susDb = -20.0 * math.log10(max(sus, 1e-5))
    a = np.minimum(t / max(att, 1e-4), 1.0)
    attDb = np.minimum(susDb, 96.0 * np.maximum(t - att - hold, 0.0) / max(dec, 1e-4))
    held = dur if held is None else held
    relDb = np.where(t > held, relRate * (t - held) / max(rel, 1e-3), 0.0)
    env = a * 2.0 ** (-(attDb + relDb) / 6.0206)
    amp = (v01 * 1.27) ** model['gamma']
    return y * (zq['gain'] * amp * env)[:, None]


# ── fluidsynth calibration: zone gains + velocity amplitude law ─────────────
def _fluid(sf_path, mid, wav):
    subprocess.run(['fluidsynth', '-ni', '-F', wav, '-r', '44100', '-g', '0.6', sf_path, mid], capture_output=True)
    with wave.open(wav) as w:
        n = w.getnframes(); ch = w.getnchannels()
        x = np.frombuffer(w.readframes(n), '<i2').astype(np.float64) / 32768.0
    return x.reshape(-1, ch).mean(axis=1)


def _write_vel_midi(path, key, vels, dur_ticks=1440, gap_ticks=480):   # 480 tpq @120 bpm: 1.5 s + 0.5 s
    ev = bytearray()
    def vlq(n):
        out = [n & 0x7F]; n >>= 7
        while n: out.append(0x80 | (n & 0x7F)); n >>= 7
        return bytes(reversed(out))
    ev += vlq(0) + bytes([0xC0, 0])
    for v in vels:
        ev += vlq(0) + bytes([0x90, key, v])
        ev += vlq(dur_ticks) + bytes([0x80, key, 0])
        ev += vlq(gap_ticks) + bytes([0xB0, 123, 0])
    ev += vlq(0) + bytes([0xFF, 0x2F, 0])
    trk = b'MTrk' + struct.pack('>I', len(ev)) + bytes(ev)
    open(path, 'wb').write(b'MThd' + struct.pack('>IHHH', 6, 0, 1, 480) + trk)


def calibrate_life(sf_path, model, cache='sms_life_calib.json', verbose=True):
    roots = [z['root'] for z in model['zones']]
    tag = hashlib.md5(f"{os.path.basename(sf_path)}|{roots}|b{model.get('base_vel', BASE_VEL)}|t{model.get('bright', 0.0)}|v{VERSION}|{F_TOP}|{F_TOP_HI}|{len(BANDS)}|{LIKE}|{LF_GAIN}".encode()).hexdigest()[:10]
    if os.path.exists(cache):
        c = json.load(open(cache))
        if c.get('tag') == tag:
            return c['gains'], c['gamma'], c['vel_db']
    SR = 44100
    for z in model['zones']: z['gain'] = 1.0
    model['gamma'] = 1.0
    _write_cal_midi('_sms_cal.mid', roots)                        # 2 s note + 2 s gap per zone
    ref = _fluid(sf_path, '_sms_cal.mid', '_sms_cal.wav')
    gains = []
    for zi, r in enumerate(roots):
        seg = ref[int(zi * 4.0 * SR):int((zi * 4.0 + 2.0) * SR)]
        y = resynth_life(model, zi, r, 100.0 / 127.0, 2.0, SR, held=2.0)
        gains.append(float(_rms(seg) / max(_rms(y.mean(axis=1)), 1e-9)))
    vels = [16, 32, 48, 64, 80, 96, 100, 112, 127]
    zc = min(range(len(roots)), key=lambda i: abs(roots[i] - 60)); kc = roots[zc]
    _write_vel_midi('_sms_vel.mid', kc, vels)                     # 1.5 s note + 0.5 s gap
    refv = _fluid(sf_path, '_sms_vel.mid', '_sms_vel.wav')
    ratios = []
    for i, v in enumerate(vels):
        seg = refv[int(i * 2.0 * SR):int((i * 2.0 + 1.0) * SR)]
        y = resynth_life(model, zc, kc, v / 127.0, 1.0, SR, held=1.5)
        rm = _rms(y.mean(axis=1)) / (v / 100.0)                    # strip the γ=1 placeholder amp
        ratios.append(_rms(seg) / max(rm, 1e-9))
    r100 = ratios[vels.index(100)]
    lv = np.log(np.array(vels) / 100.0); lr = np.log(np.array(ratios) / r100)
    gamma = float(np.sum(lv * lr) / np.sum(lv * lv))
    vel_db = [20.0 * math.log10(r / r100) for r in ratios]
    if verbose:
        print("    fluidsynth velocity law: " + "  ".join(f"v{v}:{d:+.1f}dB" for v, d in zip(vels, vel_db)) + f"  → γ = {gamma:.2f}")
        print("    zone gains (dB): " + " ".join(f"{20 * math.log10(g):+.1f}" for g in gains))
    json.dump({'tag': tag, 'gains': gains, 'gamma': gamma, 'vel_db': vel_db, 'vels': vels}, open(cache, 'w'))
    return gains, gamma, vel_db


# ── model build ─────────────────────────────────────────────────────────────
# ── STEREO TRANSPLANT (2026-11-05, user: "use stereo characteristics or decorrelation data from salamander for boesendorfer
#    to create spatial stereo"): SMS_STEREO=sala keeps every partial's MID (L+R)/2 = the font's own tone, and rebuilds L and R
#    from the Salamander's measured mic relation for that partial (complex L/M and R/M per knot: the level AND phase split of
#    its stereo pair), nearest Salamander zone, nearest harmonic number; the residual bands take its S/M per band and knot.
#    Source = the cached Salamander fits in _sms_life_cache (48 kHz, this version's band count, newest per root).
STEREO_SRC = os.environ.get('SMS_STEREO', '')
SIDE_MAX = 0.95                          # |S/M| cap: a near-null Salamander mid must not blow a knot up

def _sala_stereo_zones():
    import glob
    out = {}
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), CACHE_DIR)   # (CACHE_DIR is relative to the build's folder)
    for f in sorted(set(glob.glob(os.path.join(CACHE_DIR, 'zone_*.npz')) + glob.glob(os.path.join(here, 'zone_*.npz')))):
        try: d = np.load(f)
        except Exception: continue
        if 'sr' not in d.files or int(d['sr']) != 48000 or 'coef' not in d.files or d['bands'].shape[0] != len(BANDS): continue
        r = int(os.path.basename(f)[5:8]); mt = os.path.getmtime(f)
        if r not in out or mt > out[r][0]: out[r] = (mt, {k: d[k] for k in d.files})
    return {r: v[1] for r, v in out.items()}

def stereo_transplant(z, sal):
    roots = np.array(sorted(sal)); r = int(roots[np.argmin(np.abs(roots - z['root']))]); s = sal[r]
    fb = np.asarray(z['freqs'], float); fs = np.asarray(s['freqs'], float)
    hb = fb / max(fb[0], 1e-9); hs = fs / max(fs[0], 1e-9)
    cb = z['coef'][:, :, 0, :] + 1j * z['coef'][:, :, 1, :]            # (p, knot, L/R) complex
    cs = s['coef'][:, :, 0, :] + 1j * s['coef'][:, :, 1, :]
    out = np.empty_like(cb)
    for p in range(len(fb)):
        j = int(np.argmin(np.abs(hs - hb[p])))
        mb = 0.5 * (cb[p, :, 0] + cb[p, :, 1]); ms = 0.5 * (cs[j, :, 0] + cs[j, :, 1])
        side = np.where(np.abs(ms) > 1e-9, (cs[j, :, 0] - ms) / np.where(np.abs(ms) > 1e-9, ms, 1.0), 0.0)
        a = np.abs(side); side = np.where(a > SIDE_MAX, side * (SIDE_MAX / np.maximum(a, 1e-12)), side)
        out[p, :, 0] = mb * (1.0 + side); out[p, :, 1] = mb * (1.0 - side)      # L = M(1+S/M), R = M(1-S/M): the mid untouched
    z = dict(z); z['coef'] = np.stack([out.real, out.imag], axis=2)
    sb = np.asarray(s['bands'], float); bb = np.array(z['bands'], float)
    ratio = np.where(sb[:, :, 0] > 1e-9, sb[:, :, 1] / np.maximum(sb[:, :, 0], 1e-9), 0.0)
    bb[:, :, 1] = bb[:, :, 0] * np.clip(ratio, 0.0, 2.0); z['bands'] = bb
    z['stereo_from'] = r
    return z

def build_model(sf_path, key_lo=21, key_hi=108, verbose=True, base_vel=BASE_VEL):
    """base_vel: the velocity LAYER the knots are measured from (mid2glsl passes the song's
    85th-percentile velocity: an all-127 piece gets the ff layer's hammer and brightness,
    softer notes are darkened from it by the cutoff table). SMS_BRIGHT env = dB/octave tilt
    around 1 kHz applied to the partial scales + residual bands (user: 'brighter')."""
    base_vel = int(max(1, min(127, base_vel)))
    sf = parse_sf2(sf_path)
    zones = pick_life_zones(sf, key_lo, key_hi, vel=base_vel)
    bright = float(os.environ.get('SMS_BRIGHT', '0'))
    if verbose: print(f"  SMS-LIFE: {len(zones)} zones (roots {[z['root'] for z in zones]}) from {os.path.basename(sf_path)}, base layer vel {base_vel}" + (f", tilt {bright:+.1f} dB/oct" if bright else ''))
    an = [analyze_zone_life(sf, sf_path, z, verbose) for z in zones]
    rel_from = os.environ.get('SMS_REL_FROM', '')          # SampleRobot fonts carry no release (1 ms): borrow a font's per-key damper release
    if rel_from:
        rsf = parse_sf2(rel_from); rel = {}
        for i in (rsf['zone_info'](q) for q in rsf['presets'][(0, 0)]):
            if i['stype'] != 2 and i['vlo'] <= base_vel <= i['vhi']:
                rel.setdefault(int(round(69 + 12 * math.log2(i['rootHz'] / 440.0))), float(i['release']))
        for z in an:
            if rel and float(z['env'][4]) < 0.02:
                k = min(rel, key=lambda x: (abs(x - z['root']), x))
                z['env'] = np.asarray(z['env'], float).copy(); z['env'][4] = rel[k]
        if verbose: print("  release from %s: %s s" % (os.path.basename(rel_from), [round(float(z['env'][4]), 2) for z in an]))
    if STEREO_SRC == 'sala':
        sal = _sala_stereo_zones()
        if sal:
            an = [stereo_transplant(z, sal) for z in an]
            if verbose: print("  stereo: the Salamander's measured mic split on every partial and band (zones %s)" % [z['stereo_from'] for z in an])
        elif verbose: print("  stereo: no cached Salamander fits in %s - the font's own stereo kept" % CACHE_DIR)
    model = {'zones': [], 'sf': os.path.basename(sf_path)}
    for z in an:
        if bright:
            f = np.asarray(z['freqs']); tilt = 10.0 ** (bright * np.log2(np.maximum(f, 20.0) / 1000.0) / 20.0)
            z['coef'] = z['coef'] * tilt[:, None, None, None]
            z['bands'] = z['bands'] * (10.0 ** (bright * 3.0 / 20.0))          # residual bands sit ~3 octaves above the pivot
        q = quantize_zone(z)
        model['zones'].append(dict(root=z['root'], zi=int(z.get('zi', -1)), freqs=np.asarray(z['freqs']), f2=np.asarray(z['f2']), r2=np.asarray(z['r2']), dphi=np.asarray(z['dphi']), scale=q['scale'], w32=q['w32'],
                                   coef_q=dequant_knots(q['w32'], q['scale']), bscale=q['bscale'],
                                   band_q8=q['band_q8'], band_gq=dequant_bands(q['band_q8'], q['bscale']),
                                   slope=float(z['slope']), env=np.asarray(z['env'], float), gain=1.0,
                                   fitq=float(z['fitq'])))
    ctag = hashlib.md5(f"{os.path.basename(sf_path)}|{[z['root'] for z in zones]}|b{base_vel}|v{VERSION}|{F_TOP}|{F_TOP_HI}".encode()).hexdigest()[:10]
    vcache = os.path.join(CACHE_DIR, f"velfc_{ctag}.json")
    if os.path.exists(vcache):
        model['vf_log2'] = np.array(json.load(open(vcache)))
    else:
        model['vf_log2'] = fit_velocity_filter(sf, an, base_vel=base_vel, verbose=verbose)
        json.dump(model['vf_log2'].tolist(), open(vcache, 'w'))
    model['base_vel'] = base_vel; model['bright'] = bright
    model['like'] = LIKE
    if LIKE == 'sfcxrn':                     # their fixed cutoff table, stepped like kVelFc[clamp(velq/4-1,0,6)]
        model['vf_log2'] = np.log2(np.array([749.904, 999.846, 1999.69, 4499.54, 5999.23, 8999.08, 11998.5]))
    gains, gamma, _ = calibrate_life(sf_path, model, verbose=verbose)
    for z, g in zip(model['zones'], gains): z['gain'] = float(g) * MASTER
    model['gamma'] = float(gamma) if LIKE != 'sfcxrn' else 1.1          # their amp = (v/127)^1.1
    return model


# ── GLSL emission ───────────────────────────────────────────────────────────
def emit_glsl(model):
    zones = model['zones']
    def fm(x):
        s = f"{float(x):.7g}"
        return s if ('.' in s or 'e' in s or 'inf' in s or 'nan' in s) else s + ".0"
    words = []; freqs_all = []; scales_all = []; f2_all = []; r2_all = []; dp_all = []
    pOff = 0
    for z in zones:
        z['pOff'] = pOff; pOff += len(z['freqs'])
        freqs_all += [float(f) for f in z['freqs']]; scales_all += [float(s) for s in z['scale']]
        f2_all += [float(f) for f in z['f2']]
        for p in range(len(z['freqs'])):                                              # rL,rR (0..2 → 8 bit), dL,dR (2π → 8 bit)
            rL, rR = z['r2'][p]; dL, dR = z['dphi'][p]
            q8 = lambda r: int(max(0, min(255, round(r * 127.5))))
            a8 = lambda d: int(round((d / (2.0 * math.pi)) % 1.0 * 255.0)) & 255
            r2_all.append(q8(rL) | (q8(rR) << 8) | (a8(dL) << 16) | (a8(dR) << 24))
        for p in range(len(z['freqs'])): words += [int(w) for w in z['w32'][p]]      # 12 words = 3 uvec4
    for z in zones:
        z['bOff'] = len(words) // 4
        bb = bytearray(z['band_q8'].reshape(-1).tobytes())                             # (band, knot, M/S)
        while len(bb) % 16: bb.append(0)
        words += [bb[i] | (bb[i + 1] << 8) | (bb[i + 2] << 16) | (bb[i + 3] << 24) for i in range(0, len(bb), 4)]
    nvec4 = len(words) // 4
    shards = [words[i:i + 4096] for i in range(0, len(words), 4096)]
    g = [f"// ── SMS-LIFE piano v2: complex stereo partial knots on a log-time axis, measured from {model['sf']} ──",
         f"// {len(zones)} zones, {pOff} partials × 12 knots × (L.re,R.re,L.im,R.im) + 7 residual M/S bands = {nvec4} uvec4.",
         "// Architecture of ShaderToy sfcXRn ('Moonlight Sonata' piano); data from a direct LS fit of Salamander.",
         f"const int SMS_NZ = {len(zones)};",
         f"#define SMS_KS {KS:.7f}",
         f"#define SMS_VEL_GAMMA {model['gamma']:.4f}",
         "#ifndef SMS_BANDS\n#define SMS_BANDS 1   // residual M/S bands (hammer hash 6-21 kHz, 20-80 Hz thump)\n#endif",
         "#ifndef SMS_PAIR\n#define SMS_PAIR 1    // measured 2nd unison string per partial (the beating)\n#endif",
         (f"#define SMS_REL_DB 60.0\n#define SMS_ATTACK 0.003\n#define SMS_TSCALE 1.0\n#define SMS_VF_STEP 1\n#define SMS_LIKE_SFCXRN 1\n#define SMS_ZLOOKUP 1\n#define SMS_Z0 {zones[0].get('zi', 0)}   // sfcXRn parity: exp(-6.9 t/rel) release, 3 ms attack, age*rate, stepped kVelFc, their zone grid\n"
          "const float smsHFMid[6] = float[](0.96,0.82,0.88,0.95,1.0,1.0);\nconst float smsHFSide[6] = float[](0.8,0.92,0.86,0.62,1.0,1.0);\n"
          "const float smsHFMidAtk[6] = float[](1.020621,1.104315,1.066004,1.025978,1.0,1.0);\nconst float smsHFSideAtk[6] = float[](1.118034,1.042572,1.078328,1.270001,1.0,1.0);"
          if model.get('like') == 'sfcxrn' else "#define SMS_REL_DB 96.0\n#define SMS_ATTACK -1.0\n#define SMS_TSCALE 0.6\n#define SMS_VF_STEP 0\n#define SMS_LIKE_SFCXRN 0\n#define SMS_ZLOOKUP 0\n#define SMS_Z0 0")]
    g.append("const vec4 smsZ[SMS_NZ] = vec4[](" + ",".join(
        f"vec4({z['root']}.,{z['pOff']}.,{len(z['freqs'])}.,{z['bOff']}.)" for z in zones) + ");")
    g.append("const vec4 smsZE[SMS_NZ] = vec4[](" + ",".join(
        f"vec4({fm(z['env'][0])},{fm(z['env'][1])},{fm(z['env'][2])},{fm(z['env'][4])})" for z in zones) + ");")
    g.append("const vec4 smsZG[SMS_NZ] = vec4[](" + ",".join(
        f"vec4({fm(z['gain'])},{fm(z['slope'])},{fm(z['bscale'])},{fm(-20.0 * math.log10(max(float(z['env'][3]), 1e-5)))})" for z in zones) + ");")
    g.append(f"const float smsF[{pOff}] = float[](" + ",".join(fm(f) for f in freqs_all) + ");")
    g.append(f"const float smsS[{pOff}] = float[](" + ",".join(f"{s:.4e}" for s in scales_all) + ");")
    g.append(f"const float smsF2[{pOff}] = float[](" + ",".join(fm(f) for f in f2_all) + ");")     # unison 2nd string (0 = none)
    while len(r2_all) % 4: r2_all.append(0)
    g.append(f"const uvec4 smsP2[{len(r2_all) // 4}] = uvec4[](" + ",".join(f"uvec4({r2_all[i]}u,{r2_all[i + 1]}u,{r2_all[i + 2]}u,{r2_all[i + 3]}u)" for i in range(0, len(r2_all), 4)) + ");")   # per-mic 2nd-string weight/phase
    g.append("const float smsVF[7] = float[](" + ",".join(fm(x) for x in model['vf_log2']) + ");")
    g.append(f"#define SMS_NB {NB}")
    g.append(f"const float smsBLo[{NB}] = float[](" + ",".join(fm(b[0]) for b in BANDS) + ");")
    g.append(f"const float smsBHi[{NB}] = float[](" + ",".join(fm(b[1]) for b in BANDS) + ");")
    for si, sh in enumerate(shards):
        rows = [f"uvec4({sh[i]}u,{sh[i + 1]}u,{sh[i + 2]}u,{sh[i + 3]}u)" for i in range(0, len(sh), 4)]
        g.append(f"const uvec4 smsW{si}[{len(rows)}] = uvec4[](" + ",".join(rows) + ");")
    acc = ["uvec4 smsU4(int j){"]
    base = 0
    for si, sh in enumerate(shards):
        n = len(sh) // 4
        if si < len(shards) - 1: acc.append(f"    if (j < {base + n}) return smsW{si}[j - {base}];")
        else: acc.append(f"    return smsW{si}[j - {base}];")
        base += n
    acc.append("}")
    g += acc
    g.append(r"""
// one knot = 4 cubic-companded signed bytes (L.re, R.re, L.im, R.im)
vec4 smsDec(uint w)
{
    vec4 b = (vec4(float(w & 255u), float((w >> 8u) & 255u), float((w >> 16u) & 255u), float(w >> 24u)) - 127.0) * 0.007874016;
    return b * b * b;
}
float smsByte(int u4, int bi)
{
    uvec4 w = smsU4(u4 + (bi >> 4));
    return float((w[(bi >> 2) & 3] >> uint(8 * (bi & 3))) & 255u);
}
float smsH01(float j, float sd){ return fract((j + 1.0) * 0.618034 + sd * 0.7548777); }
vec2 smsPol1(vec2 a, vec2 b, float w)                            // (re,im) knots → magnitude-linear, shortest-path phase
{
    float m0 = length(a), m1 = length(b);
    if (m0 < 1e-7 || m1 < 1e-7) return mix(a, b, w);              // atan(0,0) is NaN-land: a zero knot just fades linearly
    float a0 = atan(a.y, a.x), a1 = atan(b.y, b.x);
    float da = a1 - a0; da -= kTau * floor(da / kTau + 0.5);
    float m = mix(m0, m1, w), an = a0 + da * w;
    return m * vec2(cos(an), sin(an));
}
vec4 smsPolar(vec4 c0, vec4 c1, float w)                         // c = (L.re, R.re, L.im, R.im)
{
    vec2 L = smsPol1(vec2(c0.x, c0.z), vec2(c1.x, c1.z), w), R = smsPol1(vec2(c0.y, c0.w), vec2(c1.y, c1.w), w);
    return vec4(L.x, R.x, L.y, R.y);
}
vec2 newPiano(float k, float t, float s, float v, int ZERO)
{
    if (t < 0.0) return vec2(0.0);                              // reverb taps pre-onset
    int z = 0;
#if SMS_ZLOOKUP
    z = clamp(int(floor((k - 24.0) / 6.0)) - SMS_Z0, 0, SMS_NZ - 1);     // sfcXRn: zi = (key-24)/6
#else
    float bd = 1e9;
    for (int i = ZERO; i < SMS_NZ; i++) { float d = abs(k - smsZ[i].x); if (d < bd) { bd = d; z = i; } }
#endif
    vec4 Z = smsZ[z], E = smsZE[z], G = smsZG[z];
    float rate = exp2((k - Z.x) / 12.0);                        // transpose the recorded root
    float te = t * pow(rate, SMS_TSCALE);                       // knot clock vs transposition (1.0 = resample-like, sfcXRn)
    float u = clamp(log2(1.0 + te * 666.6667) * SMS_KS, 0.0, 11.0);
    int i0 = min(int(u), 10); float fu = u - float(i0);
    // velocity → one-pole cutoff (table fit from the font's own layers, vel 16..112)
    float fz = clamp(v * 7.9375 - 1.0, 0.0, 6.0);
    int vi = min(int(fz), 5);
#if SMS_VF_STEP
    float fc = exp2(smsVF[clamp(int(floor((floor(v * 127.0 + 0.5) - 2.0) / 4.0 + 0.5)) / 4 - 1, 0, 6)]);   // kVelFc[clamp(velq/4-1,0,6)]
#else
    float fc = exp2(mix(smsVF[vi], smsVF[vi + 1], fz - float(vi)));
#endif
    float ti = floor(t), tf = t - ti;
    int pOff = int(Z.y), nP = int(Z.z);
    vec2 y = vec2(0.0);
    for (int p = ZERO; p < 28; p++) {
        if (p >= nP) break;
        int q = pOff + p;
        float f = smsF[q] * rate;
        if (f > 19500.0) break;
        int wq = 3 * q;                                         // 3 uvec4 = 12 knot words per partial
        uvec4 W0 = smsU4(wq + (i0 >> 2)), W1 = smsU4(wq + ((i0 + 1) >> 2));
        vec4 c0 = smsDec(W0[i0 & 3]), c1 = smsDec(W1[(i0 + 1) & 3]), c;
        if (i0 >= 5) {                                          // sustain knots: POLAR interpolation (measured RMS
            c = smsPolar(c0, c1, fu);                            // magnitudes, held/LS phases) — no mid-knot dips
        } else {
            c = mix(c0, c1, fu);                                 // attack knots: complex-linear (transient-exact)
        }
        c *= smsS[q];
        float x = f / fc, nrm = 1.0 / (1.0 + x * x);           // complex one-pole: c / (1 + j f/fc)
        vec2 cL = vec2(c.x + x * c.z, c.z - x * c.x) * nrm;
        vec2 cR = vec2(c.y + x * c.w, c.w - x * c.y) * nrm;
        float ph = kTau * fract(ti * fract(f) + tf * f);        // float32-safe phase
        float cs = cos(ph), sn = sin(ph);
        float csL = cs, snL = sn, csR = cs, snR = sn;
        float fb = smsF2[q];
        if (SMS_PAIR > 0 && fb > 0.0) {                             // measured 2nd string, per mic: the pair beats like the recording
            uint pk = smsP2[q >> 2][q & 3];
            float rL = float(pk & 255u) * 0.00784314, rR = float((pk >> 8u) & 255u) * 0.00784314;
            float dL = float((pk >> 16u) & 255u) * 0.02463994, dR = float(pk >> 24u) * 0.02463994;
            fb *= rate;
            float ph2 = kTau * fract(ti * fract(fb) + tf * fb);
            csL += rL * cos(ph2 + dL); snL += rL * sin(ph2 + dL);
            csR += rR * cos(ph2 + dR); snR += rR * sin(ph2 + dR);
        }
        y += vec2(cL.x * csL - cL.y * snL, cR.x * csR - cR.y * snR);
    }
    if (te > 6.0) y *= exp2(G.y * (te - 6.0) * 0.16609640474);   // measured tail slope past the last knot
    // residual bands: what the partials did not explain (hammer hash 6-21 kHz, first 0.6 s only),
    // NCAR hashed carriers per M and per S set, gains at the same knots
#if SMS_BANDS
    if (G.z > 0.0) {
        int bo = int(Z.w);
        float ub = clamp(log2(1.0 + t * 666.6667) * SMS_KS, 0.0, 11.0);
        int j0 = min(int(ub), 10); float fb = ub - float(j0);
        for (int b = ZERO; b < SMS_NB; b++) {
            int bi = (b * 12 + j0) * 2;
            vec2 g0 = vec2(smsByte(bo, bi), smsByte(bo, bi + 1)) * 0.003921569;
            vec2 g1 = vec2(smsByte(bo, bi + 2), smsByte(bo, bi + 3)) * 0.003921569;
            vec2 g = mix(g0 * g0 * g0, g1 * g1 * g1, fb) * G.z;
            if (g.x + g.y < 2e-6) continue;
            float lo = smsBLo[b], hi = smsBHi[b];
            float sm = 0.0, ss = 0.0;
#if SMS_LIKE_SFCXRN
            // their constants: 8 % inner margin, per-band mid/side gains + early attack boost, velocity
            // lowpass on the carriers, zone-salted hashes (kLife24HF*/kLife24LowGain, sfcXRn)
            float zf = float(z + SMS_Z0), bf = float(b);
            bool lfb = (lo < 100.0);
            int hb = lfb ? 0 : b - (SMS_NB - 6);                                    // index into their 6 HF bands
            float ilo = mix(lo, hi, 0.08), ihi = mix(hi, lo, 0.08);
            if (!lfb) {
                vec2 cal = vec2(smsHFMid[hb], smsHFSide[hb]) * mix(vec2(smsHFMidAtk[hb], smsHFSideAtk[hb]), vec2(1.0), smoothstep(0.080, 0.300, te));
                g *= cal;
            }
            for (int j = 0; j < 8; j++) {
                float fmh, fsh, pm, ps;
                if (lfb) { fmh = mix(20.0, 80.0, smsH01(float(j), 61.0 * zf + 5.0)) * rate; fsh = mix(20.0, 80.0, smsH01(float(j), 71.0 * zf + 5.0)) * rate;
                           pm = smsH01(float(j), 61.0 * zf + 19.0); ps = smsH01(float(j), 71.0 * zf + 19.0); }
                else     { fmh = mix(ilo, ihi, smsH01(float(j), 17.0 * zf + float(hb))) * rate; fsh = mix(ilo, ihi, smsH01(float(j), 29.0 * zf + float(hb) + 7.0)) * rate;
                           pm = smsH01(float(j), 41.0 * zf + float(hb)); ps = smsH01(float(j), 53.0 * zf + float(hb) + 3.0); }
                float fltm = lfb ? 1.0 : inversesqrt(1.0 + (fmh / fc) * (fmh / fc)), flts = lfb ? 1.0 : inversesqrt(1.0 + (fsh / fc) * (fsh / fc));
                if (fmh < 21000.0) sm += fltm * sin(kTau * (fract(ti * fract(fmh) + tf * fmh) + pm));
                if (fsh < 21000.0) ss += flts * sin(kTau * (fract(ti * fract(fsh) + tf * fsh) + ps));
            }
            y += vec2(g.x * sm + g.y * ss, g.x * sm - g.y * ss) * 0.7071067811865476;
#else
            float sd = float(b) * 3.1 + floor(k) * 0.37;
            for (int j = 0; j < 8; j++) {
                float fj = float(j);
                float fmh = mix(lo, hi, smsH01(fj, sd)), fsh = mix(lo, hi, smsH01(fj, sd + 11.0));
                sm += sin(kTau * (fract(ti * fract(fmh) + tf * fmh) + smsH01(fj, sd + 23.0)));
                ss += sin(kTau * (fract(ti * fract(fsh) + tf * fsh) + smsH01(fj, sd + 37.0)));
            }
            y += vec2(g.x * sm + g.y * ss, g.x * sm - g.y * ss);
#endif
        }
    }
#endif
    // the font's own DAHDSR (fluidsynth semantics: linear attack, 96 dB decay/release ramps in dB)
    float att = (SMS_ATTACK > 0.0) ? SMS_ATTACK : E.x;
    float a = min(t / max(att, 1e-4), 1.0);
    float attDb = min(G.w, 96.0 * max(t - att - E.y, 0.0) / max(E.z, 1e-4));
    float relDb = (t > s) ? SMS_REL_DB * (t - s) / max(E.w, 1e-3) : 0.0;                 // 96 = fluidsynth ramp, 60 = sfcXRn exp(-6.9 t/rel)
    float env = a * exp2(-(attDb + relDb) * 0.16609640474);
    float amp = pow(v * 1.27, SMS_VEL_GAMMA);                   // fluidsynth-measured law, 1 at vel 100
    return y * (G.x * amp * env);
}
vec2 penguinPiano(float k, float t, float s, float v, int ZERO){ return newPiano(k, t, s, v, ZERO); }
vec2 antiResLayer(float k, float t, float s, float v, int ZERO){ return vec2(0.0); }
vec2 pianoStrings(float k, float t, float s, float v, int ZERO){ return newPiano(k, t, s, v, ZERO); }
""")
    return "\n".join(g) + "\n", nvec4


def bake_sms_life(sf_path, key_lo=21, key_hi=108, base_vel=BASE_VEL):
    """mid2glsl --sms entry: (glsl_block_from_newPiano_onward, n_uvec4)."""
    model = build_model(sf_path, key_lo, key_hi, base_vel=base_vel)
    return emit_glsl(model)


# ── CLI: one-note numpy A/B against fluidsynth ──────────────────────────────
if __name__ == '__main__':
    import sys
    sf_path = 'SalamanderGrandPiano-V3+20200602.sf2'
    if '--sf' in sys.argv:                                    # sms_life.py [key vel span] --sf <font.sf2>
        i = sys.argv.index('--sf'); sf_path = sys.argv[i + 1]; del sys.argv[i:i + 2]
    bv = BASE_VEL
    if '--vel' in sys.argv:
        i = sys.argv.index('--vel'); bv = int(sys.argv[i + 1]); del sys.argv[i:i + 2]
    key = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    vel = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    span = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    model = build_model(sf_path, key - span, key + span, base_vel=bv)
    zi = min(range(len(model['zones'])), key=lambda i: abs(model['zones'][i]['root'] - key))
    SR = 44100
    y = resynth_life(model, zi, key, vel / 127.0, 7.0, SR, held=4.0) / MASTER   # fluidsynth level for the A/B
    pk = float(np.abs(y).max())
    print(f"  numpy render key {key} vel {vel}: peak {pk:.3f}  rms(0-2s) {_rms(y[:2 * SR].mean(axis=1)):.4f}")
    pcm = (np.clip(y, -1, 1) * 32767).astype('<i2')
    _tag = os.path.splitext(os.path.basename(sf_path))[0].replace(' ', '_')
    _out = 'onenote_life.wav' if _tag.startswith('Salamander') else f'onenote_life_{_tag}.wav'
    with wave.open(_out, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
    glsl, nv = emit_glsl(model)
    open('_sms_life_block.glsl', 'w').write(glsl)
    print(f"  wrote {_out} + _sms_life_block.glsl ({nv} uvec4)")
