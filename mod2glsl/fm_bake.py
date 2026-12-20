#!/usr/bin/env python3
"""fm_bake.py — FM tier for mod2glsl --modal (SYNTHGRI-LA).
A sample becomes a tinysynth-structured operator voice (g200kg/webaudio-tinysynth GM timbres, Apache-2.0,
https://github.com/g200kg/webaudio-tinysynth): up to 4 operators, each a waveform (sine / square / sawtooth /
triangle / w9999 / white noise n0 / metallic noise n1) at f_target * t + f, a linear-attack / hold /
setTargetAtTime-decay envelope toward s, an optional pitch envelope toward f * p with time constant q, routed to
the output (g 0), into an earlier operator's FREQUENCY (g 1..10, deviation = v * that operator's frequency) or into
its GAIN (g 11+, AM). FM in Hz is evaluated as phase modulation with the exact antiderivative of each waveform, so
the voice is stateless (ShaderToy-safe) and the CPU twin resynth_fm() equals the shader's fmSample().
Fit: every GM program and drum is rendered at the sample's own pitch (presets' Hz / seconds converted with the
sample's playback rate), RMS-matched and scored with modal_bake's spectral SNR; the best few are refined with
Powell over levels, ratios, envelope times, sustain, fixed frequencies and pitch envelopes."""
import json
import os

import numpy as np
from scipy.optimize import minimize

import modal_bake as mb

SR = mb.FIT_SR
WAVES = ['sine', 'square', 'sawtooth', 'triangle', 'w9999', 'n0', 'n1']
NOISE_RATE = 44100.0 / 440.0      # tinysynth noise buffer samples per operator cycle (playbackRate fp/440)
KAPPA = 1.0 / (2.0 * np.pi)       # noise modulators: bounded stand-in for the integral (PM scale of a sine)
MAXOP = 4
MIN_SNR = 5.0                     # keep gate, dB (as the partial tier: a weak FM guess must not replace a real instrument)
TOL_VS_MODAL = 2.0                # FM wins over a partial model within this many dB (much smaller tables)
TOL_VS_SF = -0.5                  # ... over a source-filter model only when better by 0.5 dB (sf is smaller)
TOPK = 3                          # presets refined per sample
SCORE_MAX = 32768                 # samples scored per candidate
REFINE_MAX = 16384                # samples scored inside the optimizer
MAXFEV = 360

_rng = np.random.default_rng(20261126)
N1_AB = (2.0 * _rng.uniform(1.0, 11.0, size=(64, 2))).astype(np.float64)   # n1: 64 sine products, freqs 2*r (cycles/cycle)
_g = np.linspace(0.0, 1.0, 200001)
NORM9999 = float(1.0 / np.abs(sum(np.sin(2 * np.pi * k * _g) for k in range(1, 5))).max())

_PRESETS = None


def presets():
    """[(name, timbre)] — 128 GM programs then 47 drums (tools/synthgrila/tinysynth_gm.json)."""
    global _PRESETS
    if _PRESETS is None:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tools', 'synthgrila', 'tinysynth_gm.json')
        J = json.load(open(p, encoding='utf-8'))
        _PRESETS = [(n, t) for n, t in zip(J['program_names'], J['program1']) if t] + \
                   [('drum: ' + n, t) for n, t in zip(J['drum_names'], J['drummap1']) if t]
    return _PRESETS


# ── waveforms (phase in cycles) ───────────────────────────────────────────────────────────────────────────
def _frac(x):
    return x - np.floor(x)


def _blep(t, dt):
    y = np.zeros_like(t)
    m = t < dt
    x = t[m] / dt[m]
    y[m] = x + x - x * x - 1.0
    m = t > 1.0 - dt
    x = (t[m] - 1.0) / dt[m]
    y[m] = x * x + x + x + 1.0
    return y


def _hash(i):
    x = (np.asarray(i, np.int64) & 0xFFFFFFFF).astype(np.uint32)
    x ^= x >> np.uint32(16)
    x *= np.uint32(0x7FEB352D)
    x ^= x >> np.uint32(15)
    x *= np.uint32(0x846CA68B)
    x ^= x >> np.uint32(16)
    return x


def _noise0(ph):
    u = ph * NOISE_RATE
    i = np.floor(u)
    f = u - i
    i = i.astype(np.int64)
    a = _hash(i).astype(np.float64) * (2.0 / 4294967295.0) - 1.0
    b = _hash(i + 1).astype(np.float64) * (2.0 / 4294967295.0) - 1.0
    return a + (b - a) * f


def _noise1(ph):
    y = np.zeros_like(ph)
    for a, b in N1_AB:
        y += np.sin(2 * np.pi * a * ph) * np.sin(2 * np.pi * b * ph)
    return y * 0.125


def _wave(w, ph, dt):
    if w == 0:
        return np.sin(2 * np.pi * ph)
    if w == 1:
        u = _frac(ph)
        return np.where(u < 0.5, 1.0, -1.0) + _blep(u, dt) - _blep(_frac(ph + 0.5), dt)
    if w == 2:
        u = _frac(ph + 0.5)
        return 2.0 * u - 1.0 - _blep(u, dt)
    if w == 3:
        v = _frac(ph + 0.75)
        return 4.0 * np.abs(v - 0.5) - 1.0
    if w == 4:
        return NORM9999 * sum(np.sin(2 * np.pi * k * ph) for k in range(1, 5))
    if w == 5:
        return _noise0(ph)
    return _noise1(ph)


def _wint(w, ph):
    """zero-mean antiderivative of _wave over phase in cycles (d/dph = wave)."""
    if w == 0:
        return -np.cos(2 * np.pi * ph) / (2 * np.pi)
    if w == 1:
        u = _frac(ph)
        return np.where(u < 0.5, u - 0.25, 0.75 - u)
    if w == 2:
        u = _frac(ph + 0.5)
        return u * u - u + 1.0 / 6.0
    if w == 3:
        v = _frac(ph + 0.75)
        return np.where(v < 0.5, v - 2.0 * v * v, 2.0 * v * v - 3.0 * v + 1.0)
    if w == 4:
        return NORM9999 * sum(-np.cos(2 * np.pi * k * ph) / (2 * np.pi * k) for k in range(1, 5))
    if w == 5:
        return KAPPA * _noise0(ph)
    return KAPPA * _noise1(ph)


def _env(te, a, h, d, s):
    e = np.where(te < a, te / a, 1.0) if a > 0.0 else np.ones_like(te)
    t2 = te - a - h
    dec = s + (1.0 - s) * np.exp(-np.maximum(t2, 0.0) / d) if d > 0.0 else np.full_like(te, s)
    return np.where(t2 > 0.0, dec, e)


def _phase(fp, P, p, qS):
    if p == 1.0:
        return fp * P, np.full_like(P, fp)
    if qS <= 0.0:
        return fp * p * P, np.full_like(P, fp * p)
    ex = np.exp(-P / qS)
    return fp * (p * P + (1.0 - p) * qS * (1.0 - ex)), fp * (p + (1.0 - p) * ex)


def _base_freqs(rec):
    fpb = []
    for o in rec['ops']:
        g = int(o['g'])
        base = rec['f0_cps'] if g == 0 else (fpb[g - 1] if g <= 10 else fpb[g - 11])
        fpb.append(max(base * o['t'] + o['f'], 0.0))
    return fpb


def resynth_fm(rec, n, looping=False, P0=0.0):
    """CPU twin of the shader's fmSample(fi, P, looping) for P = P0 .. P0+n-1."""
    P = P0 + np.arange(n, dtype=float)
    rs = rec['rate_scale']
    te = P * rs
    if looping and rec['t_hold'] > 0.0:
        te = np.minimum(te, rec['t_hold'])
    ops = rec['ops']
    fpb = _base_freqs(rec)
    pm = [0.0] * len(ops)
    am = [0.0] * len(ops)
    y = np.zeros(n)
    for i in range(len(ops) - 1, -1, -1):
        o = ops[i]
        g = int(o['g'])
        qS = o['q'] / rs if o['q'] > 0.0 else 0.0
        ph, fi = _phase(fpb[i], P, o['p'], qS)
        ph = ph + pm[i]
        dt = np.clip(fi, 1e-6, 0.5)
        A = o['v'] * _env(te, o['a'], o['h'], o['d'], o['s']) + am[i]
        if g == 0:
            y += A * _wave(int(o['w']), ph, dt)
        elif g <= 10:
            j = g - 1
            ratio = fpb[j] / fpb[i] if fpb[i] > 1e-9 else 0.0
            pm[j] = pm[j] + A * ratio * _wint(int(o['w']), ph)
        else:
            j = g - 11
            am[j] = am[j] + A * _wave(int(o['w']), ph, dt)
    return y * rec['env_scale']


# ── fitting ───────────────────────────────────────────────────────────────────────────────────────────────
def _from_preset(name, timbre, f0, rate, sr, t_hold):
    k = rate / sr                                  # model seconds per real second
    ops = []
    for o in timbre[:MAXOP]:
        if o['w'] not in WAVES:
            return None
        ops.append(dict(g=int(o['g']), w=WAVES.index(o['w']), t=float(o['t']), f=float(o['f']) / rate,
                        v=float(o['v']), a=float(o['a']) * k, h=float(o['h']) * k, d=float(o['d']) * k,
                        s=float(o['s']), p=float(o['p']), q=float(o['q']) * k))
    for i, o in enumerate(ops):
        g = o['g']
        if g and not (0 <= (g - 1 if g <= 10 else g - 11) < i):
            return None
    return dict(kind='fm', f0_cps=float(f0), ops=ops, env_scale=1.0, rate_scale=1.0 / sr, t_hold=float(t_hold), preset=name)


def _rms(y):
    return float(np.sqrt(np.mean(y * y)))


def _score(rec, xs, rms_n):
    y = resynth_fm(rec, len(xs))
    ry = _rms(y)
    if not np.isfinite(ry) or ry < 1e-12:
        return -60.0
    return float(mb._spec_snr(xs, y * (rms_n / ry)))


_SIG = lambda z: 1.0 / (1.0 + np.exp(-z))


def _pack(rec):
    """continuous knobs -> (vector, apply(vector) -> record)"""
    th = [0.0]
    slots = [('f0', None)]
    for i, o in enumerate(rec['ops']):
        th += [np.log(max(o['v'], 1e-4))]
        slots.append(('v', i))
        if o['d'] > 0.0:
            th += [np.log(o['d'])]
            slots.append(('d', i))
        th += [np.log(max(o['s'], 1e-3) / 12.0 / (1.0 - min(max(o['s'], 1e-3) / 12.0, 0.999)))]
        slots.append(('s', i))
        if o['a'] > 0.0:
            th += [np.log(o['a'])]
            slots.append(('a', i))
        if o['g'] != 0 and o['t'] > 0.0:
            th += [0.0]
            slots.append(('t', i))
        if o['t'] == 0.0 and o['f'] > 0.0:
            th += [0.0]
            slots.append(('f', i))
        if o['p'] != 1.0 and o['q'] > 0.0:
            th += [np.log(o['q'])]
            slots.append(('q', i))
    base = [dict(o) for o in rec['ops']]

    def apply(v):
        r = dict(rec)
        r['f0_cps'] = rec['f0_cps'] * float(np.exp(0.03 * np.tanh(v[0])))
        ops = [dict(o) for o in base]
        for (kind, i), z in zip(slots[1:], v[1:]):
            o = ops[i]
            if kind == 'v':
                o['v'] = float(np.exp(np.clip(z, -12.0, 4.0)))
            elif kind == 'd':
                o['d'] = float(np.exp(np.clip(z, -9.0, 3.0)))
            elif kind == 's':
                o['s'] = float(12.0 * _SIG(z))
            elif kind == 'a':
                o['a'] = float(np.exp(np.clip(z, -10.0, 1.0)))
            elif kind == 't':
                o['t'] = base[i]['t'] * float(np.exp(0.4 * np.tanh(z)))
            elif kind == 'f':
                o['f'] = base[i]['f'] * float(np.exp(0.7 * np.tanh(z)))
            elif kind == 'q':
                o['q'] = float(np.exp(np.clip(z, -10.0, 2.0)))
        r['ops'] = ops
        return r
    return np.array(th, float), apply


def _refine(rec, xs, rms_n):
    v0, apply = _pack(rec)
    s0 = _score(rec, xs, rms_n)

    def obj(v):
        return -_score(apply(v), xs, rms_n)
    try:
        res = minimize(obj, v0, method='Powell', options=dict(maxfev=MAXFEV, xtol=1e-3, ftol=1e-3))
        if -res.fun > s0:
            return apply(res.x), float(-res.fun)
    except Exception:
        pass
    return rec, s0


def _f0_yin(xn, rate, lo_hz=28.0, hi_hz=2000.0, thresh=0.15):
    """fundamental in cycles per SOURCE sample by YIN over real-Hz bounds (the modal tier's nominal-rate search
    floor misses low notes of high-rate samples: 82 Hz at 44.1 kHz = 15 'Hz' at 8363). None if unvoiced."""
    n = len(xn)
    a0 = min(n // 8, int(0.02 * rate))
    seg = xn[a0:a0 + min(n - a0, 8192)]
    tmin = max(2, int(rate / hi_hz))
    tmax = min(len(seg) // 2, int(rate / lo_hz))
    if tmax <= tmin + 2:
        return None
    w = len(seg) - tmax
    d = np.array([np.sum((seg[:w] - seg[t:t + w]) ** 2) for t in range(tmax + 1)])
    cm = np.ones_like(d)
    cs = np.cumsum(d[1:])
    cm[1:] = d[1:] * np.arange(1, len(d)) / np.maximum(cs, 1e-12)
    cand = np.where(cm[tmin:] < thresh)[0]
    if len(cand):
        t = tmin + int(cand[0])
        while t + 1 < len(cm) and cm[t + 1] < cm[t]:
            t += 1
    else:
        t = tmin + int(np.argmin(cm[tmin:]))
        if cm[t] > 0.45:
            return None
    if 1 <= t < len(cm) - 1:
        a, b, c = cm[t - 1], cm[t], cm[t + 1]
        den = a - 2 * b + c
        t = t + (0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0)
    return 1.0 / t


def fit_fm(x, sr=SR, loop_start=0, loop_len=0, rate=None):
    """-> FM record (kind 'fm') or None. rate = the sample's playback rate at its base note (c5speed / c2spd); the
    presets' Hz and seconds are converted with it (default: sr)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 256 or not np.any(x):
        return None
    rate = float(rate or sr)
    xn = x / (np.abs(x).max() + 1e-9)
    h = float(mb.harmonicity(x)) if n >= 1024 else 0.0
    xa = xn
    if loop_len and loop_len > 2 and 0 <= loop_start < loop_start + loop_len <= n:
        reps = int(np.clip(np.ceil(8192 / loop_len), 1, 64))
        xa = np.concatenate([xn[:loop_start + loop_len]] + [xn[loop_start:loop_start + loop_len]] * reps)
    f0_cps = _f0_yin(xa, rate) or 220.0 / rate
    xp = x / 128.0 if np.abs(x).max() > 2.0 else x
    rms_t = _rms(xp)
    t_hold = (loop_start + 0.5 * loop_len) / sr if (loop_len and loop_len > 2) else -1.0
    xs = xn[:min(n, SCORE_MAX)]
    xr = xn[:min(n, REFINE_MAX)]
    rms_s = _rms(xs)
    rms_r = _rms(xr)
    cands = []
    for name, timbre in presets():
        rec = _from_preset(name, timbre, f0_cps, rate, sr, t_hold)
        if rec is None:
            continue
        cands.append((_score(rec, xs, rms_s), name, rec))
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    best = None
    for s0, name, rec in cands[:TOPK]:
        r2, _ = _refine(rec, xr, rms_r)
        s2 = _score(r2, xs, rms_s)
        if best is None or s2 > best[0]:
            best = (s2, r2, s0)
    rec = best[1]
    y = resynth_fm(rec, n)
    ry = _rms(y) + 1e-12
    rec['fit_snr'] = float(mb._spec_snr(xn, y * (_rms(xn) / ry)))
    rec['env_scale'] *= rms_t / ry
    if rec['fit_snr'] < MIN_SNR:
        return None
    rec.update(harmonicity=h, raw_bytes=n, nP=len(rec['ops']), modal_bytes=8 + 22 * len(rec['ops']),
               preset_snr=float(best[2]), mode='fm:%s' % rec['preset'][:22], f0_hz=float(rec['f0_cps'] * sr))
    return rec


# ── GLSL ──────────────────────────────────────────────────────────────────────────────────────────────────
def emit_fm_glsl(recs):
    ff = lambda v: ("%.8g" % v) + ("" if ("." in "%.8g" % v or "e" in "%.8g" % v or "n" in "%.8g" % v) else ".0")
    H, L, A, B, C = [], [], [], [], []
    for r in recs:
        H.append("vec4(%s,%d.0,%d.0,%s)" % (ff(r['f0_cps']), len(r['ops']), len(A), ff(r['t_hold'])))
        L.append("vec4(%s,%s,0.0,0.0)" % (ff(r['env_scale']), ff(r['rate_scale'])))
        for o in r['ops']:
            A.append("vec4(%d.0,%d.0,%s,%s)" % (int(o['g']), int(o['w']), ff(o['t']), ff(o['f'])))
            B.append("vec4(%s,%s,%s,%s)" % (ff(o['v']), ff(o['a']), ff(o['h']), ff(o['d'])))
            C.append("vec4(%s,%s,%s,0.0)" % (ff(o['s']), ff(o['p']), ff(o['q'])))
    uses_n1 = any(int(o['w']) == 6 for r in recs for o in r['ops'])
    n1 = []
    if uses_n1:
        n1 = ["const vec2 fmN1[64] = vec2[](%s);   // n1 metallic noise: sine-product frequencies (cycles per cycle)"
              % ",".join("vec2(%s,%s)" % (ff(a), ff(b)) for a, b in N1_AB)]
    return "\n".join([
        "// --modal FM tier (fm_bake.py): tinysynth-structured operators, FM in Hz as phase modulation (exact waveform",
        "// antiderivatives), AM, pitch envelope, noise; stateless. Timbres: g200kg/webaudio-tinysynth (Apache-2.0).",
        "#define FM_MAXOP %d" % MAXOP,
        "#define FM_NOISE_RATE %s" % ff(NOISE_RATE),
        "#define FM_KAPPA %s" % ff(KAPPA),
        "#define FM_NORM9999 %s" % ff(NORM9999),
        "const vec4 fmHdr[%d] = vec4[](%s);   // f0 (cyc/src-sample), operators, first operator, tHold (s)" % (len(H), ",".join(H)),
        "const vec4 fmLvl[%d] = vec4[](%s);   // output scale, rateScale" % (len(L), ",".join(L)),
        "const vec4 fmOpA[%d] = vec4[](%s);   // g (0 out, 1.. FM into op g-1, 11.. AM into op g-11), wave, ratio t, offset f" % (len(A), ",".join(A)),
        "const vec4 fmOpB[%d] = vec4[](%s);   // level v, attack, hold, decay (s)" % (len(B), ",".join(B)),
        "const vec4 fmOpC[%d] = vec4[](%s);   // sustain, pitch-env target p, time constant q (s)" % (len(C), ",".join(C)),
        *n1,
        "uint fmHash(uint x){ x ^= x >> 16u; x *= 0x7FEB352Du; x ^= x >> 15u; x *= 0x846CA68Bu; x ^= x >> 16u; return x; }",
        "float fmNoise0(float ph){",
        "    float u = ph * FM_NOISE_RATE, i = floor(u), f = u - i;",
        "    uint k = uint(int(i));",
        "    float a = float(fmHash(k)) * (2.0 / 4294967295.0) - 1.0;",
        "    float b = float(fmHash(k + 1u)) * (2.0 / 4294967295.0) - 1.0;",
        "    return a + (b - a) * f;",
        "}",
        *(["float fmNoise1(float ph){",
           "    float y = 0.0;",
           "    for (int j = 0; j < (ph < -1e30 ? 9999 : 64); j++) y += sin(6.2831853 * fmN1[j].x * ph) * sin(6.2831853 * fmN1[j].y * ph);",
           "    return y * 0.125;",
           "}"] if uses_n1 else ["float fmNoise1(float ph){ return 0.0; }"]),
        "float fmBlep(float t, float dt){",
        "    if (t < dt) { float x = t / dt; return x + x - x * x - 1.0; }",
        "    if (t > 1.0 - dt) { float x = (t - 1.0) / dt; return x * x + x + x + 1.0; }",
        "    return 0.0;",
        "}",
        "float fmWave(int w, float ph, float dt){",
        "    if (w == 0) return sin(6.2831853 * ph);",
        "    if (w == 1) { float u = fract(ph); return (u < 0.5 ? 1.0 : -1.0) + fmBlep(u, dt) - fmBlep(fract(ph + 0.5), dt); }",
        "    if (w == 2) { float u = fract(ph + 0.5); return 2.0 * u - 1.0 - fmBlep(u, dt); }",
        "    if (w == 3) { float v = fract(ph + 0.75); return 4.0 * abs(v - 0.5) - 1.0; }",
        "    if (w == 4) return FM_NORM9999 * (sin(6.2831853 * ph) + sin(12.566371 * ph) + sin(18.849556 * ph) + sin(25.132741 * ph));",
        "    if (w == 5) return fmNoise0(ph);",
        "    return fmNoise1(ph);",
        "}",
        "float fmWint(int w, float ph){   // zero-mean antiderivative of fmWave (phase in cycles)",
        "    if (w == 0) return -cos(6.2831853 * ph) * 0.15915494;",
        "    if (w == 1) { float u = fract(ph); return u < 0.5 ? u - 0.25 : 0.75 - u; }",
        "    if (w == 2) { float u = fract(ph + 0.5); return u * u - u + 0.16666667; }",
        "    if (w == 3) { float v = fract(ph + 0.75); return v < 0.5 ? v - 2.0 * v * v : 2.0 * v * v - 3.0 * v + 1.0; }",
        "    if (w == 4) return -FM_NORM9999 * 0.15915494 * (cos(6.2831853 * ph) + cos(12.566371 * ph) * 0.5 + cos(18.849556 * ph) * 0.33333333 + cos(25.132741 * ph) * 0.25);",
        "    if (w == 5) return FM_KAPPA * fmNoise0(ph);",
        "    return FM_KAPPA * fmNoise1(ph);",
        "}",
        "float fmEnv(float te, vec4 B, float s){",
        "    float e = (B.y > 0.0) ? ((te < B.y) ? te / B.y : 1.0) : 1.0;",
        "    float t2 = te - B.y - B.z;",
        "    if (t2 > 0.0) e = (B.w > 0.0) ? s + (1.0 - s) * exp(-t2 / B.w) : s;",
        "    return e;",
        "}",
        "float fmSample(int fi, float P, bool looping){",
        "    vec4 H = fmHdr[fi], L = fmLvl[fi];",
        "    int nOp = int(H.y), off = int(H.z);",
        "    float te = P * L.y;",
        "    if (looping && H.w > 0.0) te = min(te, H.w);",
        "    float fpb[FM_MAXOP], pm[FM_MAXOP], am[FM_MAXOP];",
        "    for (int i = 0; i < FM_MAXOP; i++){",
        "        pm[i] = 0.0; am[i] = 0.0; fpb[i] = 0.0;",
        "        if (i >= nOp) continue;",
        "        vec4 A = fmOpA[off + i]; int g = int(A.x);",
        "        float base = (g == 0) ? H.x : ((g <= 10) ? fpb[max(g - 1, 0)] : fpb[max(g - 11, 0)]);",
        "        fpb[i] = max(base * A.z + A.w, 0.0);",
        "    }",
        "    float y = 0.0;",
        "    for (int i = FM_MAXOP - 1; i >= 0; i--){",
        "        if (i >= nOp) continue;",
        "        vec4 A = fmOpA[off + i], B = fmOpB[off + i], C = fmOpC[off + i];",
        "        int g = int(A.x), w = int(A.y);",
        "        float fp = fpb[i], ph, fiq;",
        "        if (C.y == 1.0) { ph = fp * P; fiq = fp; }",
        "        else if (C.z <= 0.0) { ph = fp * C.y * P; fiq = fp * C.y; }",
        "        else { float qS = C.z / L.y, ex = exp(-P / qS); ph = fp * (C.y * P + (1.0 - C.y) * qS * (1.0 - ex)); fiq = fp * (C.y + (1.0 - C.y) * ex); }",
        "        ph += pm[i];",
        "        float dt = clamp(fiq, 1e-6, 0.5);",
        "        float amp = B.x * fmEnv(te, B, C.x) + am[i];",
        "        if (g == 0) y += amp * fmWave(w, ph, dt);",
        "        else if (g <= 10) { int j = max(g - 1, 0); float ratio = (fp > 1e-9) ? fpb[j] / fp : 0.0; pm[j] += amp * ratio * fmWint(w, ph); }",
        "        else { int j = max(g - 11, 0); am[j] += amp * fmWave(w, ph, dt); }",
        "    }",
        "    return y * L.x;",
        "}",
    ]) + "\n"
