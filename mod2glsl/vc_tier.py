#!/usr/bin/env python3
"""vc_tier.py: the voice codec as a mod2glsl sample tier, for long vocal samples (--vc).

A coded sample keeps no PCM: the Sound shader rebuilds it from a harmonic + noise model at the play position P
(source samples, as the --modal tiers do), so pitch, loops, porta and vibrato act on it as on PCM.

Model, in source-sample units (frequencies in cycles per sample):
  voiced: harmonics k = 1..K of f0(t), f0 linear between keyframes; harmonic k plays A_k(t) sin(2 pi (k Phi(t) + th_k(t))),
          Phi = the integral of f0, pinned to the stored Phi at both keyframes; A_k and th_k linear between keyframes
          (th_k the shorter way round); a phase that is not sent is a fixed hash of k.
  noise:  NB bands; band j = smooth lattice noise (step D_j) on a carrier C_j, its gain linear between keyframes.
Analysis: frames every H = 5 ms: YIN f0, a least-squares harmonic fit (f0 slope included, 3 periods of Hann), the fit's
  residual gives the noise band powers. A masking model (Schroeder spreading, tonal / noise offsets, threshold in quiet)
  gives each harmonic and band its signal-to-mask ratio (SMR).
Bit allocation, from the quality target NMR (dB of coding error allowed over the mask):
  time:      a frame becomes a keyframe only where interpolating between keyframes would miss the target;
  frequency: per group of 4 harmonics, the amplitude step and the phase bits come from the group's highest SMR;
             groups and noise bands under the target are not sent.
Stream (uint32 words, fields LSB first):
  block table, one word per 16 frames: keyframes before the block (16 bits) | the block's keyframes as bits << 16
  keyframe, 2 words: frame mod 4096 (12 bits) | payload bit offset bits 0-19 << 12;
                     f0 code (15 bits, 0 = unvoiced) | Phi (8 bits) << 15 | level (7 bits, -dB) << 23 | offset bits 20-21 << 30
           (a keyframe lies at most MAXGAP frames from its neighbours, so the frame mod 4096 is enough at any length)
  payload: voiced: K (6 bits); per group of 4: amp width code 2 | amp step code 2 | phase bits 3, then per harmonic
           the amplitude delta (in steps, signed) and the phase; then band mask (NB bits) + 5 bits per sent band.
"""
import argparse
import math
import os
import sys

import numpy as np

FRAME_S = 0.005
BLOCK = 16
GROUP = 4
MAXK = 63
MAXGAP = 24                    # frames: the longest keyframe interval (120 ms)
F0_MIN_HZ, F0_MAX_HZ = 65.0, 1100.0
H_TOP_HZ = 11000.0             # harmonics above this are left to the noise bands
F0Q_BASE = 2.0 ** -14
F0Q_PER_OCT = 2048
PH_BITS = 8
PH_SEED = 0x2545F491
AMP_W = (0, 3, 4, 6)           # amplitude delta widths; 0 = the group is not sent
AMP_S = (1.0, 2.0, 3.0, 5.0)   # amplitude steps, dB
AMP_START = -12.0              # dB re level: the delta coder's start
AMP_FLOOR = -90.0
NB_BITS = 5
NB_STEP = 2.5
NB_LO = -70.0                  # band code c (1..31): power dB re level = NB_LO + c * NB_STEP
UV_COST = 0.5                  # Viterbi: an unvoiced frame costs this much (a YIN dip costs its depth)
NB_MARGIN = 6.0                # a noise band is dropped only this far under the target (dropping noise dulls)
VB_HARM = 4.0                  # a band is harmonic when its power near the harmonics is this many times the power between
NB_GM = False                  # noise = a band's noise-like part (geometric mean of its bins x e^gamma, at most the mean):
                               # tonal content off the f0 harmonics (a second voice, a reverb tail, bleed) is not noise
EULER_GAMMA = 0.5772156649015329
VB_ROBUST = False              # the harmonic test reads the power between the harmonics as its noise-like part, so a
                               # second voice's harmonics between them do not fail it
BAND_EDGES = (50, 250, 450, 650, 900, 1200, 1550, 2000, 2500, 3100, 3800, 4700, 5800, 7200, 9000, 11500, 15000, 20000)
FULL_SCALE_SPL = 92.0          # dB SPL of a full-scale sine, for the threshold in quiet
SMOOTH_VAR = 0.7428571428571429 / 3.0    # variance of the smoothstep lattice noise (uniform -1..1 knots)
CAR_Q = 65536.0                # noise carriers are k / CAR_Q cycles per sample
OFF_BITS = 22                  # payload bit offset: 20 bits in the frame word + 2 in the f0 word (4 Mbit a sample)


# ------------------------------------------------------------------------------------------------ hashes, noise
def lowbias32(x):
    x = np.asarray(x, dtype=np.uint32).copy()
    x ^= x >> np.uint32(16)
    x *= np.uint32(0x7feb352d)
    x ^= x >> np.uint32(15)
    x *= np.uint32(0x846ca68b)
    x ^= x >> np.uint32(16)
    return x


def _h(i, seed):
    return lowbias32(np.asarray(i, dtype=np.int64).astype(np.uint32) * np.uint32(0x9E3779B1) + np.uint32(seed))


def hnoise(i, seed):
    """uniform -1..1 from lattice index i and a seed (the voice codec's hash)."""
    return (_h(i, seed) >> np.uint32(8)).astype(np.float64) * (2.0 / 16777216.0) - 1.0


def hash01(i, seed):
    return (_h(i, seed) >> np.uint32(8)).astype(np.float64) / 16777216.0


def smooth_noise(p, d, seed):
    q = np.asarray(p, dtype=np.float64) / d
    i = np.floor(q)
    x = q - i
    s = x * x * (3.0 - 2.0 * x)
    ii = i.astype(np.int64)
    a = hnoise(ii, seed)
    b = hnoise(ii + 1, seed)
    return a + (b - a) * s


def band_seed(j):
    return (0x1234567 + 0x1111111 * j) & 0xFFFFFFFF


# ------------------------------------------------------------------------------------------------ bands, masking
def bands_for(R):
    top = 0.485 * R
    e = [float(v) for v in BAND_EDGES if v < top - 150.0] + [top]
    if len(e) >= 3 and (e[-1] - e[-2]) < 0.5 * (e[-2] - e[-3]):
        del e[-2]
    lo, hi = np.array(e[:-1]), np.array(e[1:])
    C = np.round(0.5 * (lo + hi) / R * CAR_Q) / CAR_Q   # k / 65536 cycles per sample: the shader's carrier phase is exact
    D = np.maximum(2, np.round(R / (hi - lo))).astype(np.int64)
    return lo, hi, C, D


def bark(f):
    f = np.asarray(f, dtype=np.float64)
    return 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)


def ath_db(f):
    """threshold in quiet, dB re a mean square of 1 (a full-scale sine is -3 dB = FULL_SCALE_SPL)."""
    k = np.maximum(np.asarray(f, dtype=np.float64), 30.0) / 1000.0
    spl = 3.64 * k ** -0.8 - 6.5 * np.exp(-0.6 * (k - 3.3) ** 2) + 1e-3 * k ** 4
    return np.minimum(spl, 60.0) - FULL_SCALE_SPL - 3.0103


def mask_power(f_eval, mf, mp, tonal):
    """masking threshold (mean square) at frequencies f_eval (Hz) from maskers at mf (Hz) with powers mp."""
    if len(mf) == 0:
        return 10.0 ** (ath_db(f_eval) / 10.0)
    ze, zm = bark(f_eval), bark(mf)
    dz = ze[:, None] - zm[None, :] + 0.474
    sf = 15.81 + 7.5 * dz - 17.5 * np.sqrt(1.0 + dz * dz)
    off = np.where(tonal, 14.5 + zm, 5.5)
    m = 10.0 * np.log10(np.maximum(mp, 1e-30))[None, :] - off[None, :] + sf
    return np.sum(10.0 ** (m / 10.0), axis=1) + 10.0 ** (ath_db(f_eval) / 10.0)


# ------------------------------------------------------------------------------------------------ analysis
def yin_cmnd(x, R, H, nf):
    """YIN's cumulative mean normalised difference per frame (lags 0..tmax), the lag range, the frame level (dB)."""
    tmin = max(2, int(R / F0_MAX_HZ))
    tmax = int(math.ceil(R / F0_MIN_HZ)) + 1
    W = max(tmax, int(R * 0.025))
    p0 = W // 2 + 1
    pad = np.concatenate([np.zeros(p0), x, np.zeros(W + tmax + 2 + nf * H)])
    L = W + tmax + 2
    idx = (np.arange(nf) * H)[:, None] + np.arange(L)[None, :] + (p0 - W // 2)
    S = pad[idx]
    A = S[:, :W]
    nfft = 1 << int(math.ceil(math.log2(W + L)))
    r = np.fft.irfft(np.conj(np.fft.rfft(A, nfft)) * np.fft.rfft(S, nfft), nfft)[:, :tmax + 2]
    cs = np.concatenate([np.zeros((nf, 1)), np.cumsum(S * S, axis=1)], axis=1)
    e0 = cs[:, W][:, None]
    et = cs[:, W:W + tmax + 2] - cs[:, :tmax + 2]
    d = np.maximum(e0 + et - 2.0 * r, 0.0)
    cm = np.cumsum(d[:, 1:], axis=1)
    dn = np.ones_like(d)
    dn[:, 1:] = d[:, 1:] * np.arange(1, tmax + 2)[None, :] / np.maximum(cm, 1e-12)
    rms = np.sqrt(e0[:, 0] / W)
    return dn, tmin, tmax, 20.0 * np.log10(rms + 1e-12)


def track_f0(dn, tmin, tmax, rdb, R):
    """f0 (Hz, 0 = unvoiced) by Viterbi over YIN's dips: a dip costs its depth, a jump 1.5 per octave, a voicing
    change 0.2, an unvoiced frame 0.3 (0 in silence, where a dip costs 1 more). A dip at a third or a half of the
    period (a strong 3rd or 2nd harmonic) loses to the steady track."""
    nf = len(dn)
    states, costs, backs = [], [], []
    for j in range(nf):
        v = dn[j]
        s = v[tmin - 1:tmax + 1]
        loc = np.nonzero((s[1:-1] < s[:-2]) & (s[1:-1] <= s[2:]))[0] + tmin
        loc = loc[v[loc] < 0.75]
        loc = loc[np.argsort(v[loc])][:6]
        silent = rdb[j] < -60.0
        st = [(0.0, 0.0 if silent else UV_COST)]
        for t in loc:
            a, b, c = v[t - 1], v[t], v[t + 1]
            den = a - 2 * b + c
            sh = 0.5 * (a - c) / den if den > 1e-12 else 0.0
            sh = max(-0.5, min(0.5, sh))
            st.append((R / (t + sh), float(b) + (1.0 if silent else 0.0)))
        cost = np.zeros(len(st))
        back = np.zeros(len(st), dtype=np.int64)
        if j == 0:
            cost[:] = [c for _, c in st]
        else:
            pst, pc = states[-1], costs[-1]
            pf = np.array([q for q, _ in pst])
            for si, (fz, lc) in enumerate(st):
                if fz == 0.0:
                    tc = np.where(pf == 0.0, 0.0, 0.2)
                else:
                    tc = np.where(pf == 0.0, 0.2, 1.5 * np.abs(np.log2(fz / np.maximum(pf, 1e-9))))
                tot = pc + tc
                bi = int(np.argmin(tot))
                cost[si] = tot[bi] + lc
                back[si] = bi
        states.append(st)
        costs.append(cost)
        backs.append(back)
    f0 = np.zeros(nf)
    si = int(np.argmin(costs[-1]))
    for j in range(nf - 1, -1, -1):
        f0[j] = states[j][si][0]
        si = int(backs[j][si])
    return f0


def noise_part(v):
    """mean bin power of v's noise-like part: the mean, or with NB_GM the geometric mean x e^gamma (unbiased for
    noise, low for tonal bins), at most the mean."""
    m = float(v.mean())
    if not NB_GM:
        return m
    return min(m, math.exp(float(np.mean(np.log(np.maximum(v, 1e-300)))) + EULER_GAMMA))


def voicing_bands(x, c, f, R, lo, hi):
    """per band (6 periods of Hann, at least 30 ms): harmonic (VB_HARM more energy on the harmonics than between
    them), its power, the power between the harmonics scaled to the band (the aperiodic part), and the band's
    noise-like power (noise_part)."""
    n = int(max(6.0 / f, 0.03 * R)) | 1
    w = _hann(n)
    seg = _seg(x, c, n) * w
    nfft = 1 << int(math.ceil(math.log2(n * 4)))
    X = np.abs(np.fft.rfft(seg, nfft)) ** 2
    fb = np.arange(len(X)) / nfft
    hk = fb / f
    dk = np.abs(hk - np.round(hk))
    near = (dk < 0.2) & (hk > 0.5)
    far = dk > 0.36
    norm = 2.0 / (nfft * np.sum(w * w))
    NB = len(lo)
    harm = np.zeros(NB, dtype=bool)
    pw = np.zeros(NB)
    fl = np.zeros(NB)
    pn = np.zeros(NB)
    fhz = fb * R
    for b in range(NB):
        m = (fhz >= lo[b]) & (fhz < hi[b])
        if not m.any():
            continue
        pw[b] = X[m].sum() * norm
        pn[b] = noise_part(X[m]) * m.sum() * norm if NB_GM else pw[b]
        mf, mn = m & far, m & near
        if mf.any() and mn.any():
            ef, en = X[mf].mean(), X[mn].mean()
            fl[b] = min(pw[b], (noise_part(X[mf]) if NB_GM else ef) * m.sum() * norm)
            if VB_ROBUST:
                ef = min(ef, math.exp(float(np.mean(np.log(np.maximum(X[mf], 1e-300)))) + EULER_GAMMA))
            harm[b] = en > VB_HARM * ef
        else:
            fl[b] = pn[b]
    return harm, pw, fl, pn



def _hann(n):
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(n) + 0.5) / n)


def _seg(x, c, n):
    """n samples of x centred on c (sample c at index n // 2), zeros outside."""
    s = c - n // 2
    out = np.zeros(n)
    a, b = max(s, 0), min(s + n, len(x))
    if b > a:
        out[a - s:b - s] = x[a:b]
    return out


def refine_f0(x, c, f, R):
    """f0 (cycles/sample) from the interpolated peaks of the first harmonics, 4 periods of Hann, 8x zero padding."""
    n = int(max(4.0 / f, 0.02 * R)) | 1
    w = _hann(n)
    s = _seg(x, c, n) * w
    nfft = 1 << int(math.ceil(math.log2(n * 8)))
    mag = np.abs(np.fft.rfft(s, nfft))
    lm = 20.0 * np.log10(mag + 1e-12)
    top = lm.max()
    num = den = 0.0
    for k in range(1, 11):
        fk = k * f
        if fk > 0.45:
            break
        b0 = int(round(fk * nfft))
        lo, hi = max(1, b0 - int(0.03 * fk * nfft) - 2), min(len(lm) - 2, b0 + int(0.03 * fk * nfft) + 2)
        if hi <= lo:
            continue
        b = lo + int(np.argmax(lm[lo:hi + 1]))
        if lm[b] < top - 30.0 or b <= 0 or b >= len(lm) - 1:
            continue
        a, m, cc = lm[b - 1], lm[b], lm[b + 1]
        dd = a - 2 * m + cc
        sh = 0.5 * (a - cc) / dd if dd < -1e-9 else 0.0
        fp = (b + sh) / nfft
        if abs(fp / k - f) > 0.03 * f:
            continue
        wgt = (10.0 ** (m / 20.0)) ** 2 * k * k
        num += wgt * fp / k
        den += wgt
    return num / den if den > 0 else f


def hfit(x, c, f, slope, R, kcap=MAXK):
    """least-squares harmonic fit at centre c (harmonics up to kcap): amplitudes, phases (cycles)."""
    n = int(max(3.0 / f, 0.012 * R)) | 1
    w = _hann(n)
    seg = _seg(x, c, n)
    t = np.arange(n) - n // 2
    ph = f * t + 0.5 * slope * t * t
    fmax = f + abs(slope) * n * 0.5
    K = int(min(MAXK, kcap, math.floor(min(0.46, H_TOP_HZ / R) / fmax)))
    if K < 1:
        return np.zeros(0), np.zeros(0)
    k = np.arange(1, K + 1)
    arg = 2.0 * np.pi * ph[:, None] * k[None, :]
    B = np.concatenate([np.sin(arg), np.cos(arg)], axis=1)
    sw = np.sqrt(w)
    M = B * sw[:, None]
    G = M.T @ M
    G += np.eye(2 * K) * (1e-6 * np.trace(G) / (2 * K) + 1e-12)
    coef = np.linalg.solve(G, M.T @ (seg * sw))
    cs, cc = coef[:K], coef[K:]
    amp = np.hypot(cs, cc)
    psi = np.arctan2(cc, cs) / (2.0 * np.pi)
    return amp, psi


def band_powers(r, w, R, lo, hi):
    """mean square of r per band (Hz edges lo..hi), from the windowed spectrum."""
    n = len(r)
    nfft = 1 << int(math.ceil(math.log2(max(n * 2, 256))))
    X = np.abs(np.fft.rfft(r * w, nfft)) ** 2
    fb = np.arange(len(X)) * R / nfft
    sw2 = np.sum(w * w)
    out = np.zeros(len(lo))
    for j in range(len(lo)):
        m = (fb >= lo[j]) & (fb < hi[j])
        if NB_GM and m.any():
            out[j] = 2.0 * noise_part(X[m]) * m.sum() / (nfft * sw2)
        else:
            out[j] = 2.0 * X[m].sum() / (nfft * sw2)
    return out


def phase_mids(f, A, PS, K, voiced, H):
    """f0 between frames j and j+1 from the harmonics' own phase advance (strong ones, low first, each refining the
    unwrap of the next); NaN where either frame is unvoiced or the estimate strays over 3 % from the tracker's."""
    nf = len(f)
    fm = np.full(nf - 1, np.nan)
    for j in range(nf - 1):
        if not (voiced[j] and voiced[j + 1]):
            continue
        km = int(min(K[j], K[j + 1], 16))
        if km < 1:
            continue
        f_init = 0.5 * (f[j] + f[j + 1])
        amp = np.minimum(A[j, :km], A[j + 1, :km])
        top = amp.max()
        if top <= 0:
            continue
        fe = f_init
        num = den = 0.0
        for k in range(1, km + 1):
            a = amp[k - 1]
            if a < top * 0.1:
                continue
            exp_adv = k * fe * H
            adv = exp_adv + wrap(PS[j + 1, k - 1] - PS[j, k - 1] - exp_adv)
            w = a * a * k * k
            num += w * adv / (k * H)
            den += w
            fe = num / den
        if den > 0 and abs(fe / f_init - 1.0) < 0.03:
            fm[j] = fe
    return fm


def _fit_all(x, R, H, nf, f, slope, voiced, kcap):
    A = np.zeros((nf, MAXK))
    PS = np.zeros((nf, MAXK))
    K = np.zeros(nf, dtype=np.int64)
    for j in np.nonzero(voiced)[0]:
        amp, psi = hfit(x, j * H, f[j], slope[j], R, kcap[j])
        K[j] = len(amp)
        A[j, :K[j]] = amp
        PS[j, :K[j]] = psi
    return A, PS, K


def _drop_short(voiced, f, minrun=4):
    nf = len(voiced)
    j = 0
    while j < nf:
        if voiced[j]:
            e = j
            while e < nf and voiced[e]:
                e += 1
            if e - j < minrun:
                voiced[j:e] = False
                f[j:e] = 0.0
            j = e
        else:
            j += 1


def _slopes(f, voiced, H):
    nf = len(f)
    slope = np.zeros(nf)
    for j in np.nonzero(voiced)[0]:
        if j > 0 and voiced[j - 1] and j + 1 < nf and voiced[j + 1]:
            slope[j] = (f[j + 1] - f[j - 1]) / (2 * H)
    return slope


def analyze(x, R, log=None):
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    H = max(8, int(round(R * FRAME_S)))
    nf = N // H + 2
    assert nf < 4096, 'sample too long for the 12-bit frame field (%d frames)' % nf
    dn, tmin, tmax, rdb = yin_cmnd(x, R, H, nf)
    f = track_f0(dn, tmin, tmax, rdb, R) / R
    voiced = f > 0
    _drop_short(voiced, f)
    for j in np.nonzero(voiced)[0]:
        f[j] = refine_f0(x, j * H, f[j], R)
    lo, hi, C, D = bands_for(R)
    NB = len(C)
    # band voicing: harmonics only up to the highest harmonic band (one gap allowed); the noise in a harmonic band is
    # the power between its harmonics, above it all of the band's power
    kcap = np.zeros(nf, dtype=np.int64)
    vb = {}
    for j in np.nonzero(voiced)[0]:
        harm, pw, fl, pn = voicing_bands(x, j * H, f[j], R, lo, hi)
        last, miss = -1, 0
        for b in range(NB):
            if harm[b]:
                last, miss = b, 0
            elif last >= 0:
                miss += 1
                if miss >= 2:
                    break
        if last < 0:
            voiced[j] = False
            f[j] = 0.0
            continue
        kcap[j] = int(math.floor(hi[last] / R / f[j]))
        vb[j] = np.where(hi <= hi[last] + 1e-9, fl, pn)
    _drop_short(voiced, f)
    NP = np.zeros((nf, NB))
    for j in range(nf):
        if voiced[j]:
            NP[j] = vb[j]
        else:
            n = 4 * H + 1
            NP[j] = band_powers(_seg(x, j * H, n), _hann(n), R, lo, hi)
    slope = _slopes(f, voiced, H)
    A, PS, K = _fit_all(x, R, H, nf, f, slope, voiced, kcap)
    # pass 2: the f0 track from the harmonics' phase advance, then the fit again on it
    for it in range(2):
        fm = phase_mids(f, A, PS, K, voiced, H)
        f2 = f.copy()
        for j in np.nonzero(voiced)[0]:
            l = fm[j - 1] if j > 0 else np.nan
            r = fm[j] if j < nf - 1 else np.nan
            if not np.isnan(l) and not np.isnan(r):
                f2[j] = 0.5 * (l + r)
                slope[j] = (r - l) / H
            elif not np.isnan(l):
                f2[j] = l
            elif not np.isnan(r):
                f2[j] = r
        f = f2
        A, PS, K = _fit_all(x, R, H, nf, f, slope, voiced, kcap)
    # the fundamental's running phase: the integral of the phase-advance track inside each voiced run
    fm = phase_mids(f, A, PS, K, voiced, H)
    PHI = np.zeros(nf)
    for j in range(nf):
        if not voiced[j]:
            continue
        if j > 0 and voiced[j - 1]:
            adv = fm[j - 1] if not np.isnan(fm[j - 1]) else 0.5 * (f[j - 1] + f[j])
            PHI[j] = PHI[j - 1] + adv * H
        else:
            PHI[j] = float(PS[j, 0]) if K[j] > 0 else 0.0
    # noise band powers: 25 ms of smoothing among frames of the same voicing (single short-window estimates jitter)
    NPs = NP.copy()
    wt = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    for j in range(nf):
        acc = np.zeros(NB)
        ws = 0.0
        for o in range(-2, 3):
            i = j + o
            if 0 <= i < nf and voiced[i] == voiced[j]:
                acc += wt[o + 2] * NP[i]
                ws += wt[o + 2]
        NPs[j] = acc / ws
    NP = NPs
    # harmonic tracks: the same 25 ms smoothing (power for amplitude, the amplitude-weighted circular mean for the
    # phase in the PHI frame, log f0): per-frame estimates jitter (5 ms frames), the keyframes follow the smooth track
    kk = np.arange(1, MAXK + 1)
    Z = A * np.exp(2j * np.pi * (PS - kk[None, :] * PHI[:, None]))
    Pw = A * A
    lf = np.log(np.maximum(f, 1e-9))
    A2, PS2, f2 = A.copy(), PS.copy(), f.copy()
    for j in np.nonzero(voiced)[0]:
        zs = np.zeros(MAXK, dtype=complex)
        ps = np.zeros(MAXK)
        ls = 0.0
        ws = 0.0
        for o in range(-2, 3):
            i = j + o
            if 0 <= i < nf and voiced[i]:
                zs += wt[o + 2] * Z[i]
                ps += wt[o + 2] * Pw[i]
                ls += wt[o + 2] * lf[i]
                ws += wt[o + 2]
        A2[j] = np.sqrt(ps / ws)
        A2[j, K[j]:] = 0.0
        PS2[j] = np.angle(zs) / (2.0 * np.pi) + kk * PHI[j]
        f2[j] = math.exp(ls / ws)
    A, PS, f = A2, PS2, f2
    hp = A * A * 0.5
    L = 10.0 * np.log10(hp.sum(axis=1) + NP.sum(axis=1) + 1e-12)
    # SMR against the whole mask (how finely to quantise: a component masks its own coding error) and SMRX against
    # the mask of the others (whether to send it at all: a dropped component no longer masks itself)
    SMR_H = np.full((nf, MAXK), -200.0)
    SMR_N = np.full((nf, NB), -200.0)
    SMRX_H = np.full((nf, MAXK), -200.0)
    SMRX_N = np.full((nf, NB), -200.0)
    MH = np.full((nf, MAXK), 1e-30)
    MN = np.full((nf, NB), 1e-30)
    fc_hz = C * R
    for j in range(nf):
        k = np.arange(1, K[j] + 1)
        fk = k * f[j] * R
        mf = np.concatenate([fk, fc_hz])
        mp = np.concatenate([hp[j, :K[j]], NP[j]])
        tonal = np.concatenate([np.ones(K[j], bool), np.zeros(NB, bool)])
        keep = mp > 1e-14
        mf, mp, tonal = mf[keep], mp[keep], tonal[keep]
        if K[j]:
            m = mask_power(fk, mf, mp, tonal)
            own = hp[j, :K[j]] * 10.0 ** (-(14.5 + bark(fk)) / 10.0)
            MH[j, :K[j]] = m
            SMR_H[j, :K[j]] = 10.0 * np.log10(hp[j, :K[j]] + 1e-30) - 10.0 * np.log10(m)
            SMRX_H[j, :K[j]] = 10.0 * np.log10(hp[j, :K[j]] + 1e-30) - 10.0 * np.log10(np.maximum(m - own, 1e-30))
        m = mask_power(fc_hz, mf, mp, tonal)
        own = NP[j] * 10.0 ** (-5.5 / 10.0)
        MN[j] = m
        SMR_N[j] = 10.0 * np.log10(NP[j] + 1e-30) - 10.0 * np.log10(m)
        SMRX_N[j] = 10.0 * np.log10(NP[j] + 1e-30) - 10.0 * np.log10(np.maximum(m - own, 1e-30))
    if log:
        log('   vc analysis: %d frames of %d samples, %.0f %% voiced, f0 %s Hz, %d bands'
            % (nf, H, 100.0 * voiced.mean(),
               ('%.0f..%.0f' % tuple(np.percentile(f[voiced] * R, [10, 90]))) if voiced.any() else '-', NB))
    return dict(R=R, N=N, H=H, NF=nf, voiced=voiced, f=f, A=A, PS=PS, K=K, NP=NP, L=L, SMR_H=SMR_H, SMR_N=SMR_N,
                SMRX_H=SMRX_H, SMRX_N=SMRX_N, MH=MH, MN=MN, C=C, D=D, NB=NB, PHI=PHI)


# ------------------------------------------------------------------------------------------------ the decoder's model
def wrap(v):
    return v - np.floor(v + 0.5)           # floor(v + 0.5), as the shader rounds (numpy's round is half-even)


def phi_path(pa, fa, fb, d, L, delta):
    return pa + fa * d + (fb - fa) * d * d / (2.0 * L) + delta * d / L


def select_keys(an, nmr):
    """time allocation: greedy, each keyframe as far as the interpolation from the last one meets the target."""
    nf, H = an['NF'], an['H']
    v, f, A, PS, K = an['voiced'], an['f'], an['A'], an['PS'], an['K']
    SMR_H, MH, NP, MN = an['SMR_H'], an['MH'], an['NP'], an['MN']
    SMRX_H, SMRX_N = an['SMRX_H'], an['SMRX_N']
    lim = 10.0 ** (nmr / 10.0)
    PHI = an['PHI']
    keys = [0]
    a = 0
    kk = np.arange(1, MAXK + 1)
    while a < nf - 1:
        best = a + 1
        for b in range(a + 2, min(nf, a + MAXGAP + 1)):
            m = slice(a + 1, b)
            if (v[a + 1:b + 1] != v[a]).any():
                break
            u = (np.arange(a + 1, b) - a) / float(b - a)
            ok = True
            if v[a]:
                Lt = (b - a) * H
                d = u * Lt
                phi_a, phi_b = PHI[a], PHI[b]
                delta = phi_b - phi_a - (f[a] + f[b]) * Lt * 0.5
                if abs(delta) > 0.4:                 # the decoder sees Phi mod 1: keep the drift inside half a cycle
                    break
                ph = phi_path(phi_a, f[a], f[b], d, Lt, delta)
                fl = f[a] + (f[b] - f[a]) * u + delta / Lt
                if np.max(np.abs(1200.0 * np.log2(fl / f[m]))) > 12.0:
                    break
                tha = PS[a] - kk * phi_a
                thb = PS[b] - kk * phi_b
                th = tha[None, :] + wrap(thb - tha)[None, :] * u[:, None]
                amp = A[a][None, :] * (1.0 - u[:, None]) + A[b][None, :] * u[:, None]
                sent = np.maximum(SMRX_H[a], SMRX_H[b]) > nmr
                coded = sent & (np.maximum(SMR_H[a], SMR_H[b]) > nmr - 6.0)
                pred_ph = kk[None, :] * ph[:, None] + th
                tr = A[m] * np.exp(2j * np.pi * PS[m])
                pr = amp * np.exp(2j * np.pi * pred_ph)
                err = np.where(coded[None, :], np.abs(tr - pr) ** 2, (np.abs(A[m]) - amp) ** 2) * 0.5
                if np.max(np.where(sent[None, :], err / MH[m], 0.0)) > lim:
                    ok = False
            if ok:
                ga, gb = np.sqrt(NP[a]), np.sqrt(NP[b])
                g = ga[None, :] * (1.0 - u[:, None]) + gb[None, :] * u[:, None]
                aud = SMRX_N[m] > nmr - NB_MARGIN
                db = np.abs(10.0 * np.log10((g * g + 1e-20) / (NP[m] + 1e-20)))
                if np.any(aud & (db > 3.0)):
                    ok = False
            if not ok:
                break
            best = b
        keys.append(best)
        a = best
    return keys


# ------------------------------------------------------------------------------------------------ bits
class BitWriter:
    def __init__(self):
        self.words = []
        self.pos = 0

    def put(self, v, n):
        if n == 0:
            return
        v = int(v) & ((1 << n) - 1)
        for i in range(n):
            w, b = (self.pos + i) >> 5, (self.pos + i) & 31
            while len(self.words) <= w:
                self.words.append(0)
            if (v >> i) & 1:
                self.words[w] |= 1 << b
        self.pos += n


class BitReader:
    def __init__(self, words, pos):
        self.w = words
        self.pos = pos

    def get(self, n):
        v = 0
        for i in range(n):
            p = self.pos + i
            v |= ((int(self.w[p >> 5]) >> (p & 31)) & 1) << i
        self.pos += n
        return v


def _sx(v, n):
    return v - (1 << n) if v >= (1 << (n - 1)) else v


def ph_bits_for(need):
    """phase bits for a required SNR (dB): b bits give 6.02 b - 5.17 dB, none gives -3 dB (a random phase)."""
    if need + 3.0 <= -3.0:
        return 0
    return int(min(7, max(1, math.ceil((need + 3.0 + 5.17) / 6.02))))


def amp_step_for(need):
    for si in (3, 2, 1, 0):
        if 29.6 - 20.0 * math.log10(AMP_S[si]) >= need + 3.0:
            return si
    return 0


def f0_code(f):
    return int(min(32767, max(1, round(F0Q_PER_OCT * math.log2(f / F0Q_BASE)))))


def f0_dec(q):
    return F0Q_BASE * 2.0 ** (q / F0Q_PER_OCT)


def encode(an, keys, nmr, strict=True):
    """quantise and pack; returns the stream dict (words + layout) and the bit count.
    strict=False (the model-fit gate's +0 dB pass, never shipped): payload offsets past OFF_BITS are allowed and kept
    whole in st['offs_full'] for the reference decoder."""
    nf, H, NB = an['NF'], an['H'], an['NB']
    v, f, A, PS, K, NP, L = an['voiced'], an['f'], an['A'], an['PS'], an['K'], an['NP'], an['L']
    SMR_H, SMRX_H, SMRX_N = an['SMR_H'], an['SMRX_H'], an['SMRX_N']
    nblk = (nf + BLOCK - 1) // BLOCK
    tbl = np.zeros(nblk, dtype=np.uint32)
    ks = np.array(keys)
    kset = set(keys)
    assert len(keys) < 65536
    for b in range(nblk):
        before = int(np.sum(ks < b * BLOCK))
        mask = 0
        for i in range(BLOCK):
            if (b * BLOCK + i) in kset:
                mask |= 1 << i
        tbl[b] = before | (mask << 16)
    bw = BitWriter()
    hdr = np.zeros(2 * len(keys), dtype=np.uint32)
    offs = []
    prev = None                                   # (frame, f_dec, phi_dec, voiced) of the last keyframe
    stats = dict(h_bits=0, n_bits=0, ph_bits=0, groups=0, sent=0, bands=0)
    for i, j in enumerate(keys):
        lq = int(min(127, max(0, round(-L[j]))))
        Ld = -float(lq)
        off = bw.pos
        if v[j]:
            fq = f0_code(f[j])
            fd = f0_dec(fq)
            pq = int(round((an['PHI'][j] % 1.0) * (1 << PH_BITS))) & ((1 << PH_BITS) - 1)
            pd = pq / float(1 << PH_BITS)
            Kj = int(K[j])
            p0 = bw.pos
            bw.put(Kj, 6)
            last = AMP_START
            ng = (Kj + GROUP - 1) // GROUP
            for g in range(ng):
                ks_ = range(g * GROUP, min(Kj, (g + 1) * GROUP))
                smr = max(SMR_H[j, k] for k in ks_)
                need = smr - nmr
                if max(SMRX_H[j, k] for k in ks_) <= nmr:
                    bw.put(0, 7)
                    stats['groups'] += 1
                    continue
                si = amp_step_for(need)
                pb = ph_bits_for(need)
                s = AMP_S[si]
                tgt = [10.0 * math.log10(A[j, k] ** 2 * 0.5 + 1e-30) - Ld for k in ks_]
                tgt = [max(AMP_FLOOR, t) for t in tgt]
                deltas = []
                p = last
                for t in tgt:
                    dlt = int(round((t - p) / s))
                    dlt = max(-32, min(31, dlt))
                    deltas.append(dlt)
                    p = p + dlt * s
                wi = 3
                for cand in (1, 2, 3):
                    w = AMP_W[cand]
                    if all(-(1 << (w - 1)) <= dd < (1 << (w - 1)) for dd in deltas):
                        wi = cand
                        break
                w = AMP_W[wi]
                deltas = []
                p = last
                for t in tgt:
                    dlt = int(round((t - p) / s))
                    dlt = max(-(1 << (w - 1)), min((1 << (w - 1)) - 1, dlt))
                    deltas.append(dlt)
                    p = p + dlt * s
                last = p
                bw.put(wi | (si << 2) | (pb << 4), 7)
                for n_, k in enumerate(ks_):
                    bw.put(deltas[n_], w)
                    if pb:
                        th = (PS[j, k] - (k + 1) * pd) % 1.0
                        bw.put(int(round(th * (1 << pb))) & ((1 << pb) - 1), pb)
                        stats['ph_bits'] += pb
                stats['groups'] += 1
                stats['sent'] += len(ks_)
            stats['h_bits'] += bw.pos - p0
        else:
            fq = 0
            pq = 0
            fd = 0.0
            pd = 0.0
        p0 = bw.pos
        mask = 0
        vals = []
        for b in range(NB):
            if SMRX_N[j, b] > nmr - NB_MARGIN and NP[j, b] > 1e-14:
                c = int(round((10.0 * math.log10(NP[j, b]) - Ld - NB_LO) / NB_STEP))
                c = max(1, min(31, c))
                mask |= 1 << b
                vals.append(c)
        bw.put(mask, NB)
        for c in vals:
            bw.put(c, NB_BITS)
        stats['bands'] += len(vals)
        stats['n_bits'] += bw.pos - p0
        assert off < (1 << OFF_BITS) or not strict
        assert i == 0 or 0 < j - keys[i - 1] < 4096
        offs.append(off)
        hdr[2 * i] = (j & 4095) | ((off & 0xFFFFF) << 12)
        hdr[2 * i + 1] = fq | (pq << 15) | (lq << 23) | (((off >> 20) & 3) << 30)
        prev = (j, fd, pd, bool(v[j]))
    pay = np.array(bw.words + [0, 0], dtype=np.uint32)
    st = dict(H=H, NF=nf, NB=NB, C=an['C'], D=an['D'], tbl=tbl, hdr=hdr, pay=pay, nkey=len(keys))
    if not strict:
        st['offs_full'] = offs
    bits = 32 * (len(tbl) + len(hdr)) + bw.pos
    return st, bits, stats


# ------------------------------------------------------------------------------------------------ reference decoder
def unpack_keys(st):
    """every keyframe's parameters, read the way the shader reads them."""
    hdr, pay, NB = st['hdr'], st['pay'], st['NB']
    out = []
    fr = 0
    for i in range(st['nkey']):
        w0, w1 = int(hdr[2 * i]), int(hdr[2 * i + 1])
        fr += ((w0 & 4095) - fr) & 4095            # frames are stored mod 4096; keyframes are under 4096 frames apart
        off = st['offs_full'][i] if 'offs_full' in st else (w0 >> 12) | ((w1 >> 30) << 20)
        fq, pq, lq = w1 & 32767, (w1 >> 15) & 255, (w1 >> 23) & 127
        Ld = -float(lq)
        r = BitReader(pay, off)
        amp = np.zeros(MAXK)
        th = hash01(np.arange(1, MAXK + 1), PH_SEED)
        coded = np.zeros(MAXK, dtype=bool)
        Kj = 0
        if fq:
            Kj = r.get(6)
            last = AMP_START
            for g in range((Kj + GROUP - 1) // GROUP):
                dsc = r.get(7)
                wi, si, pb = dsc & 3, (dsc >> 2) & 3, dsc >> 4
                n = min(Kj, (g + 1) * GROUP) - g * GROUP
                if wi == 0:
                    continue
                w, s = AMP_W[wi], AMP_S[si]
                for t in range(n):
                    k = g * GROUP + t
                    last += _sx(r.get(w), w) * s
                    amp[k] = math.sqrt(2.0 * 10.0 ** ((last + Ld) / 10.0))
                    if pb:
                        th[k] = r.get(pb) / float(1 << pb)
                        coded[k] = True
        mask = r.get(NB)
        ng = np.zeros(NB)
        for b in range(NB):
            if (mask >> b) & 1:
                c = r.get(NB_BITS)
                ng[b] = math.sqrt(10.0 ** ((NB_LO + c * NB_STEP + Ld) / 10.0) / SMOOTH_VAR)
        out.append(dict(fr=fr, f=f0_dec(fq) if fq else 0.0, phi=pq / 256.0, K=Kj, amp=amp, th=th, ng=ng))
    return out


def find_keys(st, j):
    tb = st['tbl']
    b = j // BLOCK
    w = tb[b].astype(np.int64)
    before, mask = w & 0xFFFF, w >> 16
    upto = mask & ((2 << (j % BLOCK)) - 1)
    cnt = np.array([bin(int(v)).count('1') for v in np.atleast_1d(upto)]).reshape(np.shape(upto))
    ka = before + cnt - 1
    return ka


def decode(st, P, keys=None):
    """samples at positions P (source samples): the shader's model, vectorised per keyframe interval."""
    if st.get('mode') == 'lr':
        return decode_lr(st, P)
    keys = keys or unpack_keys(st)
    H, nf, NB = st['H'], st['NF'], st['NB']
    Pm = (nf - 1) * H - 1                         # the shader's clamp: past Pm + 1 it holds Pm + 0.5, under 0 it holds 0
    P = np.asarray(P, dtype=np.float64)
    P = np.where(P >= Pm + 1, Pm + 0.5, np.maximum(P, 0.0))
    j = np.floor(P / H).astype(np.int64)
    ka = find_keys(st, j)
    y = np.zeros(len(P))
    nk = len(keys)
    kk = np.arange(1, MAXK + 1)
    for a in np.unique(ka):
        sel = ka == a
        p = P[sel]
        A_, B_ = keys[a], keys[min(a + 1, nk - 1)]
        ta, tb = A_['fr'] * H, B_['fr'] * H
        Lt = float(max(tb - ta, 1))
        d = p - ta
        u = d / Lt if tb > ta else np.zeros(len(p))
        fa, fb = A_['f'], B_['f']
        if fa > 0 or fb > 0:
            if fa > 0 and fb > 0 and tb > ta:
                delta = wrap(B_['phi'] - A_['phi'] - (fa + fb) * Lt * 0.5)
                ph = phi_path(A_['phi'], fa, fb, d, Lt, delta)
                aa, ab = A_['amp'], B_['amp']
            elif fa > 0:
                ph = A_['phi'] + fa * d
                aa, ab = A_['amp'], np.zeros(MAXK)
                fb = fa
            else:
                ph = B_['phi'] - fb * (Lt - d)
                aa, ab = np.zeros(MAXK), B_['amp']
            tha, thb = A_['th'], B_['th']
            kmax = max(A_['K'], B_['K'])
            for k in range(kmax):
                if aa[k] == 0.0 and ab[k] == 0.0:
                    continue
                amp = aa[k] + (ab[k] - aa[k]) * u
                t0 = tha[k] if aa[k] > 0.0 else thb[k]
                t1 = thb[k] if ab[k] > 0.0 else tha[k]
                th = t0 + wrap(t1 - t0) * u
                y[sel] += amp * np.sin(2.0 * np.pi * ((k + 1) * ph + th))
        for b in range(NB):
            g0, g1 = A_['ng'][b], B_['ng'][b]
            if g0 == 0.0 and g1 == 0.0:
                continue
            g = g0 + (g1 - g0) * u
            s1 = smooth_noise(p, float(st['D'][b]), band_seed(b))
            s2 = smooth_noise(p, float(st['D'][b]), band_seed(b) ^ 0x5bd1e995)
            car = 2.0 * np.pi * st['C'][b] * p
            y[sel] += g * (s1 * np.sin(car) + s2 * np.cos(car))
    return y


# ------------------------------------------------------------------------------------------------ low-rate mode
# --vc lr: fixed 20 ms frames, each the same number of bits at offset m * FB (no keyframe table, no per-harmonic data):
#   f0 code (fbits: the sample's f0 range at LR_F0_CENTS a step; 0 = unvoiced) | Phi anchor (LR_PHB) |
#   level (LR_LVB: LR_LV_STEP dB steps under the loudest frame; 0 = silent) | harmonic bands (LR_CB) |
#   noise share of the harmonic bands (LR_APB) | envelope: cosine terms 1..LR_NC-1 over the band index.
# The envelope is a power density (dB) at the band centres. The encoder fits it so that the decoder's own band powers
# (harmonics read off the envelope + noise) match the source's: a closed loop on the decoder's model. Term 0 is not
# sent: the level sets the power. About 3 kbit/s against 10-18 for the full mode.
LR_HOP = 4                     # analysis frames (5 ms) per low-rate frame
LR_NC = 10
LR_W = (0, 5, 4, 4, 4, 3, 3, 3, 3, 3)
LR_S = (0.0, 4.0, 3.5, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0)
LR_PHB = 8
LR_LVB = 6
LR_LV_STEP = 1.5
LR_CB = 4
LR_APB = 2
LR_AP = (-24.0, -15.0, -9.0, -4.0)    # noise share of a harmonic band's power, dB
LR_F0_CENTS = 5.0
LR_RIDGE = 0.02
LR_FLOOR_DB = 70.0
LR_ITERS = 3


def lr_cos(NB, nc):
    """[nc, NB]: cos(pi i (b + 0.5) / NB) by the shader's recurrence."""
    x = np.pi * (np.arange(NB) + 0.5) / NB
    T = np.zeros((nc, NB))
    T[0] = 1.0
    if nc > 1:
        T[1] = np.cos(x)
    for i in range(2, nc):
        T[i] = 2.0 * T[1] * T[i - 1] - T[i - 2]
    return T


def lr_interp(cen, fk):
    """band b and weight t for frequencies fk: linear between centres b and b + 1, held past the ends."""
    NB = len(cen)
    b = np.clip(np.searchsorted(cen, fk, side='right') - 1, 0, NB - 2)
    t = np.clip((fk - cen[b]) / (cen[b + 1] - cen[b]), 0.0, 1.0)
    return b, t


def lr_model_bands(S, f0, nh, a, cen, cut, bw):
    """the band powers the decoder makes from envelope S (dB power density at the centres) in one frame."""
    NB = len(cen)
    mb = 10.0 ** (S / 10.0) * bw * np.where(np.arange(NB) < nh, a, 1.0)
    if f0 > 0.0 and nh > 0:
        cmax = cut[nh - 1]
        kmax = min(MAXK, int(math.ceil(cmax / f0 + 0.5)))
        k = np.arange(1, kmax + 1)
        fk = k * f0
        h = np.clip(cmax / f0 - k + 0.5, 0.0, 1.0)
        b, tt = lr_interp(cen, fk)
        Sk = S[b] + (S[b + 1] - S[b]) * tt
        P = 10.0 ** (Sk / 10.0) * f0 * h * h * (1.0 - a)
        bk = np.clip(np.searchsorted(cut, fk, side='right'), 0, NB - 1)
        mb = mb + np.bincount(bk, weights=P, minlength=NB)
    return mb


def encode_lr(an):
    """the low-rate frames of an analysis: (st, bits)."""
    nf, H, R = an['NF'], an['H'], an['R']
    v, f, A, K, NP, Lv = an['voiced'], an['f'], an['A'], an['K'], an['NP'], an['L']
    lo, hi, C, D = bands_for(R)
    NB = len(C)
    cen = C.astype(np.float64)
    bw = (hi - lo) / R
    cut = hi / R
    nc, W, S = LR_NC, LR_W, LR_S
    Lh = LR_HOP * H
    M = (nf - 1) // LR_HOP + 2
    js = np.minimum(np.arange(M) * LR_HOP, nf - 1)
    Ltop = math.ceil(float(np.max(Lv[js])) * 2.0) / 2.0
    lmax = (1 << LR_LVB) - 1
    lc = np.array([lmax - int(round((Ltop - Lv[j]) / LR_LV_STEP)) for j in js])
    lc = np.where(lc < 1, 0, lc)
    vm = np.array([bool(v[j]) and K[j] > 0 for j in js]) & (lc > 0)
    fv = f[js][vm]
    if fv.size:
        fmin, fmax = float(fv.min()), float(fv.max())
        fmax = max(fmax, fmin * 2.0 ** (1.0 / 1200.0))
        need = math.ceil(1200.0 * math.log2(fmax / fmin) / LR_F0_CENTS) + 1
        fbits = int(min(10, max(4, math.ceil(math.log2(need + 1)))))
        step = math.log2(fmax / fmin) / ((1 << fbits) - 2)
    else:
        fmin, fbits, step = 1e-3, 0, 0.0
    flo = math.log2(fmin)
    fcode = np.zeros(M, dtype=np.int64)
    fd = np.zeros(M)
    for m in range(M):
        if vm[m]:
            c = 1 + int(round(math.log2(f[js[m]] / fmin) / step)) if step > 0 else 1
            fcode[m] = max(1, min((1 << fbits) - 1, c))
            fd[m] = 2.0 ** (flo + (fcode[m] - 1) * step)
    # Phi anchors: the decoder's own integral of its f0 track, so a frame's phase step is only the anchor's rounding
    phq = np.zeros(M, dtype=np.int64)
    for m in range(1, M):
        if vm[m] and vm[m - 1]:
            x = phq[m - 1] / float(1 << LR_PHB) + (fd[m - 1] + fd[m]) * Lh * 0.5
            phq[m] = int(round((x % 1.0) * (1 << LR_PHB))) & ((1 << LR_PHB) - 1)
    nhs = np.zeros(M, dtype=np.int64)
    api = np.zeros(M, dtype=np.int64)
    cq = np.zeros((M, nc), dtype=np.int64)
    bw_db = 10.0 * np.log10(bw)
    T = lr_cos(NB, nc)
    TT = T.T
    G = TT.T @ TT
    reg = np.eye(nc) * LR_RIDGE * NB
    reg[0, 0] = 0.0
    Sv = np.array(S)
    lim = [(1 << (W[i] - 1)) if W[i] > 0 else 0 for i in range(nc)]
    for m in range(M):
        j = js[m]
        if lc[m] == 0:
            continue
        if vm[m]:
            Kj = int(K[j])
            fk = np.arange(1, Kj + 1) * f[j]
            nh = int(np.searchsorted(cut, fk[-1], side='left')) + 1
            nh = max(1, min(nh, NB, (1 << LR_CB) - 1))
            nhs[m] = nh
            bk = np.clip(np.searchsorted(cut, fk, side='right'), 0, NB - 1)
            pb = np.bincount(bk, weights=A[j, :Kj] ** 2 * 0.5, minlength=NB) + NP[j]
            r = np.sum(NP[j, :nh]) / max(np.sum(pb[:nh]), 1e-30)
            rdb = 10.0 * math.log10(max(r, 1e-30))
            api[m] = int(np.argmin([abs(rdb - q) for q in LR_AP]))
            a = 10.0 ** (LR_AP[api[m]] / 10.0)
            f0 = fd[m]
        else:
            pb = NP[j].copy()
            nh, a, f0 = 0, 1.0, 0.0
        t = 10.0 * np.log10(pb + 1e-30) - bw_db
        t = np.maximum(t, t.max() - LR_FLOOR_DB)
        want = 10.0 * np.log10(pb / max(pb.sum(), 1e-30) + 1e-30)
        want = np.maximum(want, want.max() - LR_FLOOR_DB)
        q = np.zeros(nc, dtype=np.int64)
        for it in range(LR_ITERS + 1):
            c = np.linalg.solve(G + reg + np.eye(nc) * 1e-9, TT.T @ t)
            q = np.array([0] + [max(-lim[i], min(lim[i] - 1, int(round(c[i] / S[i])))) for i in range(1, nc)])
            if it == LR_ITERS:
                break
            mb = lr_model_bands((q * Sv) @ T, f0, nh, a, cen, cut, bw)
            got = 10.0 * np.log10(mb / max(mb.sum(), 1e-30) + 1e-30)
            t = t + np.clip(want - got, -20.0, 20.0)
        cq[m] = q
    bwr = BitWriter()
    FB = fbits + LR_PHB + LR_LVB + LR_CB + LR_APB + sum(W[1:nc])
    for m in range(M):
        p0 = bwr.pos
        bwr.put(fcode[m], fbits)
        bwr.put(phq[m], LR_PHB)
        bwr.put(lc[m], LR_LVB)
        bwr.put(nhs[m], LR_CB)
        bwr.put(api[m], LR_APB)
        for i in range(1, nc):
            bwr.put(cq[m, i], W[i])
        assert bwr.pos - p0 == FB
    pay = np.array(bwr.words + [0, 0], dtype=np.uint32)
    st = dict(mode='lr', H=H, Lh=Lh, M=M, NF=nf, NB=NB, FB=FB, fbits=fbits, flo=flo, fstep=step, Ltop=Ltop,
              C=C, D=D, cen=cen, bw=bw, cut=cut, pay=pay)
    return st, FB * M


def unpack_lr(st):
    M, NB, nc = st['M'], st['NB'], LR_NC
    T = lr_cos(NB, nc)
    lmax = (1 << LR_LVB) - 1
    fr = dict(f=np.zeros(M), phi=np.zeros(M), P=np.zeros(M), nh=np.zeros(M, dtype=np.int64), ap=np.zeros(M),
              S=np.zeros((M, NB)), v=np.zeros(M, dtype=bool))
    for m in range(M):
        r = BitReader(st['pay'], m * st['FB'])
        fc = r.get(st['fbits'])
        pq = r.get(LR_PHB)
        lc = r.get(LR_LVB)
        nh = r.get(LR_CB)
        ai = r.get(LR_APB)
        cs = np.zeros(nc)
        for i in range(1, nc):
            cs[i] = _sx(r.get(LR_W[i]), LR_W[i]) * LR_S[i]
        fr['S'][m] = cs @ T
        if lc:
            fr['P'][m] = 10.0 ** ((st['Ltop'] - (lmax - lc) * LR_LV_STEP) / 10.0)
        if fc and lc:
            fr['v'][m] = True
            fr['f'][m] = 2.0 ** (st['flo'] + (fc - 1) * st['fstep'])
            fr['phi'][m] = pq / float(1 << LR_PHB)
            fr['nh'][m] = nh
            fr['ap'][m] = 10.0 ** (LR_AP[ai] / 10.0)
    return fr


def decode_lr(st, P):
    """samples at positions P (source samples): the shader's low-rate model."""
    fr = unpack_lr(st)
    Lh, M, NB = st['Lh'], st['M'], st['NB']
    cen, bw, cut = st['cen'], st['bw'], st['cut']
    Pm = (M - 1) * Lh - 1
    P = np.asarray(P, dtype=np.float64)
    P = np.where(P >= Pm + 1, Pm + 0.5, np.maximum(P, 0.0))
    mi = np.floor(P / Lh).astype(np.int64)
    y = np.zeros(len(P))
    th = hash01(np.arange(1, MAXK + 1), PH_SEED)
    for a in np.unique(mi):
        b = a + 1
        sel = mi == a
        p = P[sel]
        d = p - a * Lh
        u = d / Lh
        PA, PB = fr['P'][a], fr['P'][b]
        if PA == 0.0 and PB == 0.0:
            continue
        ia = a if PA > 0.0 else b                 # a silent frame takes the other one's shape
        ib = b if PB > 0.0 else a
        St = fr['S'][ia][None, :] + (fr['S'][ib] - fr['S'][ia])[None, :] * u[:, None]
        Pt = PA + (PB - PA) * u
        vA, vB = fr['v'][a], fr['v'][b]
        yh = np.zeros(len(p))
        Ph = np.zeros(len(p))
        if vA or vB:
            fa, fb = fr['f'][a], fr['f'][b]
            if vA and vB:
                dl = wrap(fr['phi'][b] - fr['phi'][a] - (fa + fb) * Lh * 0.5)
                ph = phi_path(fr['phi'][a], fa, fb, d, Lh, dl)
                fc = fa + (fb - fa) * u
            elif vA:
                ph = fr['phi'][a] + fa * d
                fc = np.full(len(p), fa)
            else:
                ph = fr['phi'][b] - fb * (Lh - d)
                fc = np.full(len(p), fb)
            cA = cut[fr['nh'][a] - 1] if vA and fr['nh'][a] > 0 else 0.0
            cB = cut[fr['nh'][b] - 1] if vB and fr['nh'][b] > 0 else 0.0
            gA = math.sqrt(1.0 - fr['ap'][a]) if vA else 0.0
            gB = math.sqrt(1.0 - fr['ap'][b]) if vB else 0.0
            rows = np.arange(len(p))
            for k in range(1, MAXK + 1):
                fk = k * fc
                if np.all(fk > max(cA, cB) + 0.5 * fc):
                    break
                hA = np.clip(cA / fc - k + 0.5, 0.0, 1.0) * gA
                hB = np.clip(cB / fc - k + 0.5, 0.0, 1.0) * gB
                wk = (1.0 - u) * hA + u * hB
                bi, tt = lr_interp(cen, fk)
                Sk = St[rows, bi] + (St[rows, bi + 1] - St[rows, bi]) * tt
                amp = np.sqrt(2.0 * fc) * 10.0 ** (Sk / 20.0) * wk
                yh += amp * np.sin(2.0 * np.pi * (k * ph + th[k - 1]))
                Ph += amp * amp * 0.5
        rA = np.ones(NB)
        rB = np.ones(NB)
        if fr['v'][ia]:
            rA[:fr['nh'][ia]] = fr['ap'][ia]
        if fr['v'][ib]:
            rB[:fr['nh'][ib]] = fr['ap'][ib]
        yn = np.zeros(len(p))
        Pn = np.zeros(len(p))
        for bb in range(NB):
            rr = rA[bb] + (rB[bb] - rA[bb]) * u
            nb = 10.0 ** (St[:, bb] / 10.0) * bw[bb] * rr
            s1 = smooth_noise(p, float(st['D'][bb]), band_seed(bb))
            s2 = smooth_noise(p, float(st['D'][bb]), band_seed(bb) ^ 0x5BD1E995)
            car = 2.0 * np.pi * st['C'][bb] * p
            yn += np.sqrt(nb / SMOOTH_VAR) * (s1 * np.sin(car) + s2 * np.cos(car))
            Pn += nb
        tot = Ph + Pn
        y[sel] = np.where(tot > 0.0, (yh + yn) * np.sqrt(Pt / np.maximum(tot, 1e-300)), 0.0)
    return y


# ------------------------------------------------------------------------------------------------ the mod2glsl tier
VC_BASE = 4096                 # SampleInfo.start = -1 - (VC_BASE + vi): below every --modal index (start = -1 - mi)
VOX_FLAG = -1 - VC_BASE        # a start at or under this is a --vc sample
AUTO_MIN_S = 1.5               # --vc auto: at least this long ...
AUTO_VOICED = 0.4              # ... this share of voiced frames ...
AUTO_SPREAD_ST = 1.0           # ... and sung: f0 moves over this many semitones (10..90 %) ...
AUTO_JITTER_C = 1.5            # ... or jitters this many cents per frame (a synth note holds still)
GATE_LSD = 4.5                 # auto keeps a sample only if the model fits it this well: bark LSD (dB) at a +0 dB target


def rate_of(smp):
    """a sample's rate at its base note (Hz): c5_speed / c2spd, else 8363 Hz moved by the XM relative note + finetune."""
    r = float(smp.get('c5_speed', 0) or smp.get('c2spd', 0) or 0)
    if r > 0:
        return r
    n = int(smp.get('finetune', 0) or 0) & 15
    n = n - 16 if n > 7 else n
    rel = int(smp.get('_xm_rel_note', 0) or 0)
    return 8363.0 * 2.0 ** ((rel + n / 8.0) / 12.0)


def sung(f, voiced):
    """(voiced share, f0 spread in semitones between the 10th and 90th percentile, median frame-to-frame cents)."""
    if not voiced.any():
        return 0.0, 0.0, 0.0
    st = 12.0 * np.log2(f[voiced])
    spread = float(np.percentile(st, 90) - np.percentile(st, 10))
    m = voiced[1:] & voiced[:-1]
    jit = float(np.median(np.abs(1200.0 * np.log2(f[1:][m] / f[:-1][m])))) if m.any() else 0.0
    return float(voiced.mean()), spread, jit


def quick_voicing(x, R):
    """the f0 tracker alone (no fit): the cheap first look for auto."""
    H = max(8, int(round(R * FRAME_S)))
    nf = len(x) // H + 2
    dn, tmin, tmax, rdb = yin_cmnd(x, R, H, nf)
    f = track_f0(dn, tmin, tmax, rdb, R)
    v = f > 0
    _drop_short(v, f)
    return sung(f, v)


def triggers(mod):
    """sample index -> note cells naming it over the song positions (the --drop-unused scan); {} = no cells found."""
    trig = {}
    pats = getattr(mod, 'patterns', None) or []
    ords = getattr(mod, 'song_positions', None) or getattr(mod, 'orders', None) or range(len(pats))
    for oi in ords:
        if not isinstance(oi, int) or oi >= len(pats):
            continue
        for row in pats[oi]:
            for cell in row:
                ins = (cell.get('instrument', 0) or cell.get('sample', 0)) if isinstance(cell, dict) else 0
                if ins:
                    trig[ins - 1] = trig.get(ins - 1, 0) + 1
    return trig


def prepass(mod, spec, nmr=0.0, skip=(), log=print, drop_unused=False, loops_ok=None):
    """--vc: code the chosen samples of a parsed module. spec 'auto' (long sung samples the model fits, see GATE_LSD)
    or a list of 0-based sample indices ('3,8'); the word 'lr' in it ('lr', 'lr,3,8') codes them in the low-rate mode
    (encode_lr, about 3 kbit/s, nmr unused). nmr = the quality target (bits). drop_unused: samples no note plays are
    left to --drop-unused (0 bytes) instead of being coded. loops_ok(sample dict): False = keep that sample as PCM (an
    engine whose fetch cannot fold the coded sample's loop). Returns {sample index: record}; record['vi'] = tier index."""
    smps = getattr(mod, 'samples', []) or []
    toks = [t for t in str(spec).strip().lower().replace(' ', '').split(',') if t]
    lr = 'lr' in toks
    rest = ','.join(t for t in toks if t != 'lr')
    auto = rest in ('', 'auto', 'none', 'true', '1')
    want = None if auto else set(int(t) for t in rest.split(',') if t)
    trig = triggers(mod) if drop_unused else {}
    recs = {}
    log('\n🗣️  --vc: voice codec tier (%s, %s)' % ('auto' if auto else 'samples ' + str(sorted(want)),
        'low-rate mode, about 3 kbit/s' if lr else 'quality target NMR %+.1f dB' % nmr))
    for i, s in enumerate(smps):
        if not isinstance(s, dict) or s.get('data') is None or i in skip:
            continue
        if want is not None and i not in want:
            continue
        if trig and trig.get(i, 0) == 0:
            if want is not None or len(s['data']) >= 2048:
                log('   – smp %2d %-22r never played: left to --drop-unused (0 B)' % (i, str(s.get('name', ''))[:22]))
            continue
        x = np.asarray(s['data'], dtype=np.float64)
        if len(x) < 64 or not np.any(x):
            continue
        x = x / 128.0 if np.abs(x).max() > 2.0 else x
        R = rate_of(s)
        secs = len(x) / R
        name = str(s.get('name', ''))[:22]
        if auto and secs < AUTO_MIN_S:
            continue
        if loops_ok is not None and not loops_ok(s):
            log('   ✗ smp %2d %-22r %.2f s: loops, which this engine\'s --vc fetch does not fold — kept as PCM' % (i, name, secs))
            continue
        if auto:
            vs, spread, jit = quick_voicing(x, R)
            if vs < AUTO_VOICED or (spread < AUTO_SPREAD_ST and jit < AUTO_JITTER_C):
                continue
        an = analyze(x, R)
        t = np.arange(len(x), dtype=np.float64)
        fit = None
        if auto and (nmr != 0.0 or lr):               # the gate asks how well the MODEL fits (a +0 dB target) ...
            st0, _, _ = encode(an, select_keys(an, 0.0), 0.0, strict=False)
            fit = bark_lsd(x, decode(st0, t), R)
        if lr:
            st, bits = encode_lr(an)
        else:
            keys = select_keys(an, nmr)               # ... the target only sets the bits
            st, bits, stats = encode(an, keys, nmr)
        if not lr and 32 * len(st['pay']) >= (1 << OFF_BITS):
            log('   ✗ smp %2d %-22r %.2f s: %d payload bits, over the %d-bit offset — kept as PCM' % (
                i, name, secs, 32 * len(st['pay']), OFF_BITS))
            continue
        y = decode(st, t)
        lsd = bark_lsd(x, y, R)
        fit = lsd if fit is None else fit
        vs, spread, jit = sung(an['f'], an['voiced'])
        tag = '%.2f s @ %.0f Hz, voiced %.0f %%, %s%.1f kbit/s = %.1f KB (8-bit PCM %.1f KB), bark LSD %.2f dB' % (
            secs, R, 100 * vs, 'low-rate ' if lr else '', bits / secs / 1000.0, bits / 8192.0, len(x) / 1024.0, lsd)
        if fit != lsd:
            tag += ' (model fit %.2f)' % fit
        if auto and fit > GATE_LSD:
            log('   ✗ smp %2d %-22r %s: the model fits it at %.2f > %.1f dB, kept as PCM' % (i, name, tag, fit, GATE_LSD))
            continue
        recs[i] = dict(index=i, name=name, st=st, bits=bits, lsd=lsd, R=R, raw_bytes=len(x),
                       loop_start=int(s.get('repeat_point', 0) or 0), loop_len=int(s.get('repeat_length', 0) or 0))
        log('   ✓ smp %2d %-22r %s' % (i, name, tag))
    for vi, i in enumerate(sorted(recs)):
        recs[i]['vi'] = vi
    if recs:
        b = sum(r['bits'] for r in recs.values()) / 8192.0
        p = sum(r['raw_bytes'] for r in recs.values()) / 1024.0
        log('   🗣️  --vc: %d sample(s), %.1f KB of model for %.1f KB of 8-bit PCM (%.1fx)' % (len(recs), b, p, p / max(b, 1e-9)))
    else:
        log('   --vc: no sample chosen')
    return recs


def _i32(w):
    w = int(w) & 0xFFFFFFFF
    return str(w - (1 << 32) if w >= (1 << 31) else w)


def _ff(v):
    s = '%.9g' % v
    return s if ('.' in s or 'e' in s) else s + '.0'


def _layout(records):
    """the coded samples in tier order: their words back to back, the per-sample tables and the noise bands."""
    recs = sorted(records, key=lambda r: r['vi'])
    words, A4, B4, bands = [], [], [], []
    for r in recs:
        st = r['st']
        if st.get('mode') == 'lr':                   # low-rate: the frames only; voxA.z < 0 = -FB marks the mode
            py = len(words)
            words.extend(int(w) for w in st['pay'])
            bo = len(bands)
            bands.extend(zip([float(c) for c in st['C']], [float(d) for d in st['D']]))
            A4.append('ivec4(%d,%d,%d,%d)' % (st['Lh'], st['M'], -st['FB'], st['NB']))
            B4.append('ivec4(0,0,%d,%d)' % (py, bo))
            continue
        tb = len(words)
        words.extend(int(w) for w in st['tbl'])
        hd = len(words)
        words.extend(int(w) for w in st['hdr'])
        py = len(words)
        words.extend(int(w) for w in st['pay'])
        bo = len(bands)
        bands.extend(zip([float(c) for c in st['C']], [float(d) for d in st['D']]))
        A4.append('ivec4(%d,%d,%d,%d)' % (st['H'], st['NF'], st['nkey'], st['NB']))
        B4.append('ivec4(%d,%d,%d,%d)' % (tb, hd, py, bo))
    return recs, words, A4, B4, bands


_EMITTED = {'records': None}   # what emit_glsl wrote, for route_sound's decoder when it is not given the records


VOXQ_FN_WORDS = 128             # words per int[](...)[l] chunk function without --png (the RVQ codes' layout)


def _lit32(w):
    """A word as a GLSL int literal: -2147483648 does not parse as one."""
    s = _i32(w)
    return '(-2147483647-1)' if s == '-2147483648' else s


def emit_glsl(records, png=True):
    """Common tab: the coded samples' 32-bit words; the decoder itself goes to the Sound tab (route_sound).
    png: `const ivec4 voxQ[]` (4 words a row), which the --png packer moves into the data PNG (VOXQ_PNG_OFF) like the
    VQ codes. Without --png there is no PNG: the words stay in the shader as int[](...)[l] literal chunks of
    VOXQ_FN_WORDS behind one switch (voxW), as mod_player stores the RVQ codes. Firefox compiles a `const int` array
    of them far slower (cotton.xm, 7095 words: Sound compile 41.8 -> 11.7 s, the audio bit-identical) and charges it
    to the 128 KB private-variable limit; scalar literals cost nothing there."""
    recs, words, A4, B4, bands = _layout(records)
    _EMITTED['records'] = list(recs)
    if not recs:
        return ''
    if not png:
        g = ['// --vc: the voice codec\'s coded samples (vc_tier.py), 32-bit words as literal chunks; decoder in the Sound tab',
             '#define VOXQ_FN %d' % len(words)]
        for c in range(0, len(words), VOXQ_FN_WORDS):
            part = words[c:c + VOXQ_FN_WORDS]
            g.append('int voxQI%d(int l){return int[](%s)[l];}' % (c // VOXQ_FN_WORDS, ','.join(_lit32(w) for w in part)))
        return '\n'.join(g) + '\n'
    while len(words) % 4:
        words.append(0)
    rows = ['ivec4(%s,%s,%s,%s)' % tuple(_i32(w) for w in words[i:i + 4]) for i in range(0, len(words), 4)]
    return ('// --vc: the voice codec\'s coded samples (vc_tier.py), 32-bit words 4 per row; decoder in the Sound tab\n'
            'const ivec4 voxQ[%d] = ivec4[](%s);\n' % (len(rows), ','.join(rows)))


def decoder_glsl(records):
    """Sound tab, appended at its end (voxSample is declared near the top): the small tables, the word fetch (data PNG
    or the voxQ array) and voxSample(vi, P)."""
    recs, words, A4, B4, bands = _layout(records)
    if not recs:
        return ''
    n = len(recs)
    maxnb = max(int(r['st']['NB']) for r in recs)
    g = [
        '// ── --vc: long vocal samples as a harmonic + noise model (vc_tier.py, the voice codec); no PCM for these.',
        '// voxSample(vi, Pi, Pf): the play position Pi + Pf in source samples, as the PCM fetch gets it (pitch, loops, porta alike).',
        '// Bits follow a masking model: keyframes only where interpolation would miss the quality target, per group of',
        '// 4 harmonics an amplitude step and phase bits from its signal-to-mask ratio, inaudible groups and bands not sent.',
        'const ivec4 voxA[%d] = ivec4[](%s);   // frame hop, frames, keyframes, noise bands' % (n, ','.join(A4)),
        'const ivec4 voxB[%d] = ivec4[](%s);   // word offsets: block table, keyframes, payload; first band' % (n, ','.join(B4)),
        'const vec2 voxBand[%d] = vec2[](%s);   // noise band: carrier (cycles per %d samples), lattice step (samples)' % (
            len(bands), ','.join('vec2(%s,%s)' % (_ff(round(c * CAR_Q)), _ff(d)) for c, d in bands), int(CAR_Q)),
        'const int voxAmpW[4] = int[](%s);' % ','.join(str(w) for w in AMP_W),
        'const float voxAmpS[4] = float[](%s);' % ','.join(_ff(s) for s in AMP_S),
        '#ifdef VOXQ_PNG_OFF',
        '#if (VOXQ_PNG_OFF & 3) == 0',
        'uint voxW(int i) { return uint(fetchPixel((VOXQ_PNG_OFF >> 2) + 1 + i)); }   // one texel = one word',
        '#else',
        'uint voxW(int i) { int b = VOXQ_PNG_OFF + 4 * i; return uint((getByte(b) << 24) | (getByte(b + 1) << 16) | (getByte(b + 2) << 8) | getByte(b + 3)); }',
        '#endif',
        '#elif defined(VOXQ_FN)',
        'uint voxW(int i) {   // no --png: the words are int[](...)[l] chunks of %d in the Common (voxQI#)' % VOXQ_FN_WORDS,
        '    i = clamp(i, 0, VOXQ_FN - 1);   // as a const array index clamps: a word past the end reads the last one',
        '    switch (i >> %d) {' % (VOXQ_FN_WORDS.bit_length() - 1),
    ] + ['    case %d: return uint(voxQI%d(i & %d));' % (c, c, VOXQ_FN_WORDS - 1)
         for c in range(max(1, (len(words) + VOXQ_FN_WORDS - 1) // VOXQ_FN_WORDS))] + [
        '    }',
        '    return 0u;',
        '}',
        '#else',
        'uint voxW(int i) {',
        '    ivec4 q = voxQ[i >> 2];',
        '    int c = i & 3;',
        '    return uint(c == 0 ? q.x : (c == 1 ? q.y : (c == 2 ? q.z : q.w)));',
        '}',
        '#endif',
        'uint voxBits(int base, int pos, int n) {',
        '    int w = base + (pos >> 5);',
        '    int b = pos & 31;',
        '    uint v = voxW(w) >> uint(b);',
        '    if (b + n > 32) v |= voxW(w + 1) << uint(32 - b);',
        '    return v & ((1u << uint(n)) - 1u);',
        '}',
        'int voxPop(uint v) {',
        '    v = v - ((v >> 1u) & 0x55555555u);',
        '    v = (v & 0x33333333u) + ((v >> 2u) & 0x33333333u);',
        '    return int((((v + (v >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u);',
        '}',
        'uint voxHash(int i, uint seed) {',
        '    uint x = uint(i) * 0x9E3779B1u + seed;',
        '    x ^= x >> 16u;',
        '    x *= 0x7FEB352Du;',
        '    x ^= x >> 15u;',
        '    x *= 0x846CA68Bu;',
        '    x ^= x >> 16u;',
        '    return x;',
        '}',
        'float voxLat(int i, uint seed) { return float(voxHash(i, seed) >> 8u) * (2.0 / 16777216.0) - 1.0; }',
        'float voxNoise(int Pi, float Pf, int D, uint seed) {   // smoothstep lattice noise at Pi + Pf, a knot every D samples, knots uniform in -1..1',
        '    int i = Pi / D;',
        '    float x = (float(Pi - i * D) + Pf) / float(D);',
        '    float a = voxLat(i, seed);',
        '    return a + (voxLat(i + 1, seed) - a) * (x * x * (3.0 - 2.0 * x));',
        '}',
    ] + _lr_glsl(recs, bands) + [
        'float voxSample(int vi, int Pi, float Pf) {   // at Pi + Pf source samples (Pf 0..1): exact at any sample length',
    ] + (['    if (voxA[vi].z < 0) return voxSampleLR(vi, Pi, Pf);   // low-rate mode'] if _has_lr(recs) else []) + [
        '    ivec4 a4 = voxA[vi];',
        '    ivec4 b4 = voxB[vi];',
        '    int H = a4.x;',
        '    int P0 = Pi;   // unclamped: the loop bounds read it, so the compiler cannot prove them and keeps the loops rolled',
        '    int Pm = (a4.y - 1) * H - 1;',
        '    if (Pi > Pm) { Pi = Pm; Pf = 0.5; }',
        '    if (Pi < 0) { Pi = 0; Pf = 0.0; }',
        '    int j = Pi / H;',
        '    uint tw = voxW(b4.x + (j >> 4));',
        '    int ka = int(tw & 0xFFFFu) + voxPop((tw >> 16u) & ((2u << uint(j & 15)) - 1u)) - 1;',
        '    int kb = min(ka + 1, a4.z - 1);',
        '    uint a0 = voxW(b4.y + 2 * ka);',
        '    uint a1 = voxW(b4.y + 2 * ka + 1);',
        '    uint b0 = voxW(b4.y + 2 * kb);',
        '    uint b1 = voxW(b4.y + 2 * kb + 1);',
        '    int fA = j - ((j - int(a0 & 4095u)) & 4095);   // frames are stored mod 4096: ka lies 0..%d frames before j' % MAXGAP,
        '    int fB = fA + ((int(b0 & 4095u) - fA) & 4095);   // and kb under 4096 frames after ka',
        '    int pa = int(a0 >> 12u) | (int(a1 >> 30u) << 20);',
        '    int pb = int(b0 >> 12u) | (int(b1 >> 30u) << 20);',
        '    float LdA = -float((a1 >> 23u) & 127u);',
        '    float LdB = -float((b1 >> 23u) & 127u);',
        '    bool nB = kb != ka;',
        '    bool vA = (a1 & 32767u) != 0u;',
        '    bool vB = nB && (b1 & 32767u) != 0u;',
        '    float Lt = max(float((fB - fA) * H), 1.0);',
        '    float d = float(Pi - fA * H) + Pf;',
        '    float u = nB ? d / Lt : 0.0;',
        '    int base = b4.z;',
        '    float y = 0.0;',
        '    if (vA || vB) {',
        '        float fa = %s * exp2(float(a1 & 32767u) * %s);' % (_ff(F0Q_BASE), _ff(1.0 / F0Q_PER_OCT)),
        '        float fb = %s * exp2(float(b1 & 32767u) * %s);' % (_ff(F0Q_BASE), _ff(1.0 / F0Q_PER_OCT)),
        '        float phA = float((a1 >> 15u) & 255u) * %s;' % _ff(1.0 / (1 << PH_BITS)),
        '        float phB = float((b1 >> 15u) & 255u) * %s;' % _ff(1.0 / (1 << PH_BITS)),
        '        float ph;',
        '        if (vA && vB) {',
        '            float dl = phB - phA - (fa + fb) * Lt * 0.5;',
        '            dl -= floor(dl + 0.5);',
        '            ph = phA + fa * d + (fb - fa) * d * d / (2.0 * Lt) + dl * d / Lt;',
        '        } else if (vA) {',
        '            ph = phA + fa * d;',
        '        } else {',
        '            ph = phB - fb * (Lt - d);',
        '        }',
        '        ph = fract(ph);',
        '        int KA = 0;',
        '        int KB = 0;',
        '        if (vA) { KA = int(voxBits(base, pa, 6)); pa += 6; }',
        '        if (vB) { KB = int(voxBits(base, pb, 6)); pb += 6; }',
        '        int KM = max(KA, KB);',
        '        float lA = %s;' % _ff(AMP_START),
        '        float lB = %s;' % _ff(AMP_START),
        '        int wA = 0;',
        '        int wB = 0;',
        '        int qA = 0;',
        '        int qB = 0;',
        '        float sA = 1.0;',
        '        float sB = 1.0;',
        '        for (int k = 0; k < (P0 < -999999 ? 99999 : %d); k++) {   // bound the compiler cannot prove: stays rolled' % MAXK,
        '            if (k >= KM) break;',
        '            if ((k & 3) == 0) {',
        '                wA = 0;',
        '                wB = 0;',
        '                if (k < KA) { uint ds = voxBits(base, pa, 7); pa += 7; wA = voxAmpW[int(ds & 3u)]; sA = voxAmpS[int((ds >> 2u) & 3u)]; qA = int(ds >> 4u); }',
        '                if (k < KB) { uint ds = voxBits(base, pb, 7); pb += 7; wB = voxAmpW[int(ds & 3u)]; sB = voxAmpS[int((ds >> 2u) & 3u)]; qB = int(ds >> 4u); }',
        '            }',
        '            float h = float(voxHash(k + 1, %du) >> 8u) * (1.0 / 16777216.0);   // a phase not sent' % PH_SEED,
        '            float aA = 0.0;',
        '            float aB = 0.0;',
        '            float tA = h;',
        '            float tB = h;',
        '            if (k < KA && wA > 0) {',
        '                int dv = int(voxBits(base, pa, wA));',
        '                pa += wA;',
        '                if (dv >= (1 << (wA - 1))) dv -= 1 << wA;',
        '                lA += float(dv) * sA;',
        '                aA = 1.41421356 * exp2((lA + LdA) * 0.166096405);',
        '                if (qA > 0) { tA = float(voxBits(base, pa, qA)) / float(1 << qA); pa += qA; }',
        '            }',
        '            if (k < KB && wB > 0) {',
        '                int dv = int(voxBits(base, pb, wB));',
        '                pb += wB;',
        '                if (dv >= (1 << (wB - 1))) dv -= 1 << wB;',
        '                lB += float(dv) * sB;',
        '                aB = 1.41421356 * exp2((lB + LdB) * 0.166096405);',
        '                if (qB > 0) { tB = float(voxBits(base, pb, qB)) / float(1 << qB); pb += qB; }',
        '            }',
        '            if (aA == 0.0 && aB == 0.0) continue;',
        '            float t0 = aA > 0.0 ? tA : tB;',
        '            float dt = (aB > 0.0 ? tB : tA) - t0;',
        '            dt -= floor(dt + 0.5);',
        '            y += (aA + (aB - aA) * u) * sin(6.28318531 * fract(float(k + 1) * ph + t0 + dt * u));',
        '        }',
        '    }',
        '    uint mA = voxBits(base, pa, a4.w);',
        '    pa += a4.w;',
        '    uint mB = 0u;',
        '    if (nB) { mB = voxBits(base, pb, a4.w); pb += a4.w; }',
        '    for (int b = 0; b < (P0 < -999999 ? 99999 : %d); b++) {' % maxnb,
        '        if (b >= a4.w) break;',
        '        float gA = 0.0;',
        '        float gB = 0.0;',
        '        if (((mA >> uint(b)) & 1u) != 0u) { gA = exp2((float(voxBits(base, pa, %d)) * %s + %s + LdA) * 0.166096405); pa += %d; }'
        % (NB_BITS, _ff(NB_STEP), _ff(NB_LO), NB_BITS),
        '        if (((mB >> uint(b)) & 1u) != 0u) { gB = exp2((float(voxBits(base, pb, %d)) * %s + %s + LdB) * 0.166096405); pb += %d; }'
        % (NB_BITS, _ff(NB_STEP), _ff(NB_LO), NB_BITS),
        '        if (gA == 0.0 && gB == 0.0) continue;',
        '        vec2 cd = voxBand[b4.w + b];',
        '        uint sd = uint(%d + %d * b);' % (band_seed(0), band_seed(1) - band_seed(0)),
        '        float car = 6.28318531 * fract(float((uint(cd.x) * uint(Pi)) & %du) * %s + cd.x * %s * Pf);   // carrier k / %d: integer phase'
        % (int(CAR_Q) - 1, _ff(1.0 / CAR_Q), _ff(1.0 / CAR_Q), int(CAR_Q)),
        '        int D = int(cd.y);',
        '        y += %s * (gA + (gB - gA) * u) * (voxNoise(Pi, Pf, D, sd) * sin(car) + voxNoise(Pi, Pf, D, sd ^ 0x5BD1E995u) * cos(car));'
        % _ff(1.0 / math.sqrt(SMOOTH_VAR)),
        '    }',
        '    return y;',
        '}',
    ]
    return '\n'.join(g) + '\n'


def _has_lr(recs):
    return any(r['st'].get('mode') == 'lr' for r in recs)


def _lr_glsl(recs, bands):
    """the low-rate decoder (decode_lr in GLSL): voxSampleLR and its tables, only when a record uses the mode."""
    if not _has_lr(recs):
        return []
    nbx = max(int(r['st']['NB']) for r in recs if r['st'].get('mode') == 'lr')
    L4, BW = [], []
    for r in recs:
        st = r['st']
        if st.get('mode') == 'lr':
            L4.append('vec4(%s,%s,%s,%d.0)' % (_ff(st['flo']), _ff(st['fstep']), _ff(st['Ltop']), st['fbits']))
            BW.extend('vec2(%s,%s)' % (_ff(b), _ff(c)) for b, c in zip(st['bw'], st['cut']))
        else:
            L4.append('vec4(0.0)')
            BW.extend('vec2(0.0)' for _ in range(int(st['NB'])))
    hb = LR_PHB + LR_LVB + LR_CB + LR_APB
    lmax = (1 << LR_LVB) - 1
    return [
        '// --vc lr: the low-rate mode (encode_lr): one fixed-size bit record every Lh source samples:',
        '// f0 code | phase anchor | level | harmonic bands | noise share | envelope (cosine terms over the band index)',
        'const int voxLW[%d] = int[](%s);   // envelope term widths (bits)' % (LR_NC, ','.join(str(w) for w in LR_W)),
        'const float voxLS[%d] = float[](%s);   // envelope term steps (dB)' % (LR_NC, ','.join(_ff(s) for s in LR_S)),
        'const float voxLAP[%d] = float[](%s);   // noise share of a harmonic band (power)' % (
            len(LR_AP), ','.join(_ff(10.0 ** (a / 10.0)) for a in LR_AP)),
        'const vec4 voxL[%d] = vec4[](%s);   // log2 f0 floor, log2 f0 step, top level (dB), f0 bits' % (len(L4), ','.join(L4)),
        'const vec2 voxBW[%d] = vec2[](%s);   // per band (cycles per sample): width, top edge' % (len(BW), ','.join(BW)),
        'ivec4 voxLRHead(int base, int pos, int fb) {   // f0 code, phase anchor, level code, harmonic bands | noise share << 8',
        '    int fc = int(voxBits(base, pos, fb));',
        '    pos += fb;',
        '    int pq = int(voxBits(base, pos, %d));' % LR_PHB,
        '    pos += %d;' % LR_PHB,
        '    int lc = int(voxBits(base, pos, %d));' % LR_LVB,
        '    pos += %d;' % LR_LVB,
        '    int nh = int(voxBits(base, pos, %d));' % LR_CB,
        '    pos += %d;' % LR_CB,
        '    int ai = int(voxBits(base, pos, %d));' % LR_APB,
        '    return ivec4(fc, pq, lc, nh | (ai << 8));',
        '}',
        'void voxLREnv(int base, int pos, int NB, out float S[%d]) {   // pos = the frame\'s first envelope bit' % nbx,
        '    float c[%d];' % LR_NC,
        '    c[0] = 0.0;',
        '    for (int i = 1; i < %d; i++) {' % LR_NC,
        '        int w = voxLW[i];',
        '        int q = int(voxBits(base, pos, w));',
        '        pos += w;',
        '        if (q >= (1 << (w - 1))) q -= 1 << w;',
        '        c[i] = float(q) * voxLS[i];',
        '    }',
        '    for (int b = 0; b < %d; b++) {' % nbx,
        '        float t1 = cos(3.14159265 * (float(b) + 0.5) / float(NB));',
        '        float tm = 1.0;',
        '        float t = t1;',
        '        float s = c[1] * t1;',
        '        for (int i = 2; i < %d; i++) {' % LR_NC,
        '            float tn = 2.0 * t1 * t - tm;',
        '            tm = t;',
        '            t = tn;',
        '            s += c[i] * t;',
        '        }',
        '        S[b] = s;',
        '    }',
        '}',
        'float voxSampleLR(int vi, int Pi, float Pf) {',
        '    ivec4 a4 = voxA[vi];',
        '    ivec4 b4 = voxB[vi];',
        '    vec4 l4 = voxL[vi];',
        '    int Lh = a4.x;',
        '    int FB = -a4.z;',
        '    int NB = a4.w;',
        '    int P0 = Pi;   // unclamped: the loop bounds read it, so the compiler keeps the loops rolled',
        '    int Pm = (a4.y - 1) * Lh - 1;',
        '    if (Pi > Pm) { Pi = Pm; Pf = 0.5; }',
        '    if (Pi < 0) { Pi = 0; Pf = 0.0; }',
        '    int m = Pi / Lh;',
        '    float d = float(Pi - m * Lh) + Pf;',
        '    float u = d / float(Lh);',
        '    int fb = int(l4.w);',
        '    int base = b4.z;',
        '    int pA = m * FB;',
        '    int pB = pA + FB;',
        '    ivec4 hA = voxLRHead(base, pA, fb);',
        '    ivec4 hB = voxLRHead(base, pB, fb);',
        '    float PA = hA.z > 0 ? exp2((l4.z - float(%d - hA.z) * %s) * 0.332192809) : 0.0;' % (lmax, _ff(LR_LV_STEP)),
        '    float PB = hB.z > 0 ? exp2((l4.z - float(%d - hB.z) * %s) * 0.332192809) : 0.0;' % (lmax, _ff(LR_LV_STEP)),
        '    if (PA == 0.0 && PB == 0.0) return 0.0;',
        '    ivec4 hIA = PA > 0.0 ? hA : hB;   // a silent frame takes the other one\'s shape',
        '    ivec4 hIB = PB > 0.0 ? hB : hA;',
        '    float SA[%d];' % nbx,
        '    float SB[%d];' % nbx,
        '    voxLREnv(base, (PA > 0.0 ? pA : pB) + fb + %d, NB, SA);' % hb,
        '    voxLREnv(base, (PB > 0.0 ? pB : pA) + fb + %d, NB, SB);' % hb,
        '    float St[%d];' % nbx,
        '    for (int b = 0; b < %d; b++) St[b] = SA[b] + (SB[b] - SA[b]) * u;' % nbx,
        '    float Pt = PA + (PB - PA) * u;',
        '    bool vA = hA.x > 0 && hA.z > 0;',
        '    bool vB = hB.x > 0 && hB.z > 0;',
        '    float yh = 0.0;',
        '    float Ph = 0.0;',
        '    if (vA || vB) {',
        '        float fa = exp2(l4.x + float(hA.x - 1) * l4.y);',
        '        float fB = exp2(l4.x + float(hB.x - 1) * l4.y);',
        '        float phA = float(hA.y) * %s;' % _ff(1.0 / (1 << LR_PHB)),
        '        float phB = float(hB.y) * %s;' % _ff(1.0 / (1 << LR_PHB)),
        '        float L = float(Lh);',
        '        float ph;',
        '        float fc;',
        '        if (vA && vB) {',
        '            float dl = phB - phA - (fa + fB) * L * 0.5;',
        '            dl -= floor(dl + 0.5);',
        '            ph = phA + fa * d + (fB - fa) * d * d / (2.0 * L) + dl * d / L;',
        '            fc = fa + (fB - fa) * u;',
        '        } else if (vA) {',
        '            ph = phA + fa * d;',
        '            fc = fa;',
        '        } else {',
        '            ph = phB - fB * (L - d);',
        '            fc = fB;',
        '        }',
        '        ph = fract(ph);',
        '        int nhA = hA.w & 255;',
        '        int nhB = hB.w & 255;',
        '        float cA = (vA && nhA > 0) ? voxBW[b4.w + nhA - 1].y : 0.0;',
        '        float cB = (vB && nhB > 0) ? voxBW[b4.w + nhB - 1].y : 0.0;',
        '        float gA = vA ? sqrt(1.0 - voxLAP[hA.w >> 8]) : 0.0;',
        '        float gB = vB ? sqrt(1.0 - voxLAP[hB.w >> 8]) : 0.0;',
        '        float cm = max(cA, cB) + 0.5 * fc;',
        '        float a0 = sqrt(2.0 * fc);',
        '        int bi = 0;',
        '        for (int k = 1; k < (P0 < -999999 ? 99999 : %d); k++) {   // bound the compiler cannot prove: stays rolled' % (MAXK + 1),
        '            float fk = float(k) * fc;',
        '            if (fk > cm) break;',
        '            for (int q = 0; q < (P0 < -999999 ? 99999 : %d); q++) {' % nbx,
        '                if (bi >= NB - 2 || voxBand[b4.w + bi + 1].x * %s > fk) break;' % _ff(1.0 / CAR_Q),
        '                bi++;',
        '            }',
        '            float c0 = voxBand[b4.w + bi].x * %s;' % _ff(1.0 / CAR_Q),
        '            float c1 = voxBand[b4.w + bi + 1].x * %s;' % _ff(1.0 / CAR_Q),
        '            float t = clamp((fk - c0) / (c1 - c0), 0.0, 1.0);',
        '            float Sk = St[bi] + (St[bi + 1] - St[bi]) * t;',
        '            float wA = clamp(cA / fc - float(k) + 0.5, 0.0, 1.0) * gA;',
        '            float wB = clamp(cB / fc - float(k) + 0.5, 0.0, 1.0) * gB;',
        '            float amp = a0 * exp2(Sk * 0.166096405) * ((1.0 - u) * wA + u * wB);',
        '            float h = float(voxHash(k, %du) >> 8u) * (1.0 / 16777216.0);   // a phase not sent' % PH_SEED,
        '            yh += amp * sin(6.28318531 * fract(float(k) * ph + h));',
        '            Ph += amp * amp * 0.5;',
        '        }',
        '    }',
        '    bool vIA = hIA.x > 0;',
        '    bool vIB = hIB.x > 0;',
        '    int nIA = hIA.w & 255;',
        '    int nIB = hIB.w & 255;',
        '    float aIA = voxLAP[hIA.w >> 8];',
        '    float aIB = voxLAP[hIB.w >> 8];',
        '    float yn = 0.0;',
        '    float Pn = 0.0;',
        '    for (int b = 0; b < (P0 < -999999 ? 99999 : %d); b++) {' % nbx,
        '        if (b >= NB) break;',
        '        float rA = (vIA && b < nIA) ? aIA : 1.0;',
        '        float rB = (vIB && b < nIB) ? aIB : 1.0;',
        '        float nb = exp2(St[b] * 0.332192809) * voxBW[b4.w + b].x * (rA + (rB - rA) * u);',
        '        vec2 cd = voxBand[b4.w + b];',
        '        uint sd = uint(%d + %d * b);' % (band_seed(0), band_seed(1) - band_seed(0)),
        '        float car = 6.28318531 * fract(float((uint(cd.x) * uint(Pi)) & %du) * %s + cd.x * %s * Pf);'
        % (int(CAR_Q) - 1, _ff(1.0 / CAR_Q), _ff(1.0 / CAR_Q)),
        '        int D = int(cd.y);',
        '        yn += sqrt(nb * %s) * (voxNoise(Pi, Pf, D, sd) * sin(car) + voxNoise(Pi, Pf, D, sd ^ 0x5BD1E995u) * cos(car));'
        % _ff(1.0 / SMOOTH_VAR),
        '        Pn += nb;',
        '    }',
        '    float tot = Ph + Pn;',
        '    return tot > 0.0 ? (yh + yn) * sqrt(Pt / tot) : 0.0;',
        '}',
    ]


_TL_FETCH = 'float s = getSampleF(smp.start, fpos, smp.smpLen, ls, le > ls ? le - ls : 0);'
_TL_LEAD = 'float _lead = getSampleF(smp.start, fpos - float(le - ls), smp.smpLen, ls, le > ls ? le - ls : 0);'
_PE_FETCH = 's = getSampleF(smp.start, fSamplePos'
_PROTO = 'float voxSample(int vi, int Pi, float Pf);   // --vc: the voice codec decoder, defined at the end of this tab\n'


def route_sound(text, records=None, log=print):
    """--vc in a FINAL Sound text: voxSample declared at the top and (given the records) defined at the end, one
    override statement after the PCM fetch (timeline engine and/or pattern engine), the loop-seam bridge's lead-in too,
    and the --modal lines kept off the --vc index range. Returns (text, hit)."""
    import re
    if records is None:
        records = _EMITTED['records']   # the same build's emit_glsl (the decoder must index the words it wrote)
    if _PROTO in text:
        log('   ✓ --vc: Sound already routed')
        return text, True
    hits = []
    text, nm = re.subn(r'\(smp\.start < 0\)(\s*(?:s = modalSample|\? modalSide))',
                       r'(smp.start < 0 && smp.start > %d)\1' % VOX_FLAG, text)
    if nm:
        hits.append('modal lines guarded x%d' % nm)
    if text.count(_TL_FETCH) == 1:
        text = text.replace(_TL_FETCH, _TL_FETCH + '\n        if (smp.start <= %d) s = voxSample(%d - smp.start, int(floor(fpos)), fract(fpos));'
                            '   // --vc: voice codec (timeline engine)' % (VOX_FLAG, VOX_FLAG), 1)
        hits.append('timeline')
        if text.count(_TL_LEAD) == 1:
            text = text.replace(_TL_LEAD, _TL_LEAD + '\n                if (smp.start <= %d) _lead = voxSample(%d - smp.start, '
                                'int(floor(fpos)) - (le - ls), fract(fpos));   // --vc' % (VOX_FLAG, VOX_FLAG), 1)
            hits.append('loop bridge')
    i = text.find(_PE_FETCH)
    if i >= 0 and '_fSamplePosAcc' in text:
        e = text.find(';', i) + 1
        le = text.find('\n', e)
        if text[le + 1:le + 8].lstrip().startswith('#endif'):
            le = text.find('\n', le + 1)
        # fSamplePos = the looped position (forward and ping-pong) + 9xx offset; _fSamplePosAcc ignored loops
        text = (text[:le] + '\n        if (smp.start <= %d) s = voxSample(%d - smp.start, int(floor(fSamplePos * float(smp.bwFactor))), '
                'fract(fSamplePos * float(smp.bwFactor)));   // --vc: voice codec' % (VOX_FLAG, VOX_FLAG) + text[le:])
        hits.append('pattern engine')
    ok = any(h in hits for h in ('timeline', 'pattern engine'))
    if ok and records:
        # declared before any use: after the tab's leading fetchPixel macro lines (they must stay first)
        m = re.match(r'(?:[ \t]*#(?:undef|define)[^\n]*\n)*', text)
        text = text[:m.end()] + _PROTO + text[m.end():]
        text = text.rstrip() + '\n\n' + decoder_glsl(records)
        hits.append('decoder appended')
    elif ok:
        hits.append('NO DECODER: emit_glsl was not called, voxSample undefined')
        ok = False
    log(('   ✓ --vc: voice codec routed in Sound (%s)' if ok else '   ✗ --vc: no PCM fetch found in Sound (%s) — the coded samples would be SILENT')
        % ', '.join(hits or ['nothing']))
    return text, ok


# ------------------------------------------------------------------------------------------------ measures
def bark_lsd(x, y, R):
    """mean log-spectral distance (dB) over 20 bark bands, 23 ms frames, on frames within 50 dB of the loudest."""
    n = 1 << int(round(math.log2(0.023 * R)))
    hop = n // 2
    w = _hann(n)
    fr = np.arange(n // 2 + 1) * R / n
    z = bark(fr)
    zb = np.linspace(0.5, min(bark(0.48 * R), 24.0), 21)
    out, ex = [], []
    for s in range(0, len(x) - n, hop):
        X = np.abs(np.fft.rfft(x[s:s + n] * w)) ** 2
        Y = np.abs(np.fft.rfft(y[s:s + n] * w)) ** 2
        bx = np.array([X[(z >= zb[i]) & (z < zb[i + 1])].sum() for i in range(20)]) + 1e-12
        by = np.array([Y[(z >= zb[i]) & (z < zb[i + 1])].sum() for i in range(20)]) + 1e-12
        out.append(np.sqrt(np.mean((10 * np.log10(bx / by)) ** 2)))
        ex.append(bx.sum())
    out, ex = np.array(out), np.array(ex)
    keep = 10 * np.log10(ex + 1e-20) > 10 * np.log10(ex.max() + 1e-20) - 50.0
    return float(np.mean(out[keep])) if keep.any() else 0.0


def code_sample(x, R, nmr=0.0, log=None, lr=False):
    an = analyze(x, R, log)
    if lr:
        st, bits = encode_lr(an)
        return an, None, st, bits, {}
    keys = select_keys(an, nmr)
    st, bits, stats = encode(an, keys, nmr)
    return an, keys, st, bits, stats


def _wav16(path, y, R):
    import wave
    y = np.clip(np.asarray(y) * 32767.0, -32768, 32767).astype('<i2')
    with wave.open(path, 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(int(R))
        f.writeframes(y.tobytes())


def main():
    ap = argparse.ArgumentParser(description='vc_tier.py test: code one sample, measure it')
    ap.add_argument('npy')
    ap.add_argument('rate', type=float)
    ap.add_argument('--nmr', type=float, default=0.0)
    ap.add_argument('--wav', help='folder for the original and decoded WAVs (refuses existing files)')
    a = ap.parse_args()
    x = np.load(a.npy).astype(np.float64)
    R = a.rate
    an, keys, st, bits, stats = code_sample(x, R, a.nmr, log=print)
    y = decode(st, np.arange(len(x), dtype=np.float64))
    secs = len(x) / R
    snr = 10 * np.log10(np.sum(x * x) / (np.sum((x - y) ** 2) + 1e-20))
    vf = np.repeat(an['voiced'], an['H'])[:len(x)]
    snrv = 10 * np.log10(np.sum(x[vf] ** 2) / (np.sum((x[vf] - y[vf]) ** 2) + 1e-20)) if vf.any() else 0.0
    print('   %s: %.2f s, %d keyframes (%.0f/s of %.0f), %d bits = %.1f kbit/s = %.1f KB (8-bit PCM %.1f KB: %.1fx)'
          % (os.path.basename(a.npy), secs, len(keys), len(keys) / secs, an['NF'] / secs, bits, bits / secs / 1000,
             bits / 8192, len(x) / 1024, len(x) * 8 / bits))
    print('   harmonics %d bits, phases %d of them, noise %d bits; groups %d, harmonics sent %d, bands %d'
          % (stats['h_bits'], stats['ph_bits'], stats['n_bits'], stats['groups'], stats['sent'], stats['bands']))
    print('   SNR %.1f dB (voiced %.1f dB), bark LSD %.2f dB, level %.1f vs %.1f dB'
          % (snr, snrv, bark_lsd(x, y, R), 10 * np.log10(np.mean(x * x) + 1e-20), 10 * np.log10(np.mean(y * y) + 1e-20)))
    if a.wav:
        os.makedirs(a.wav, exist_ok=True)
        b = os.path.splitext(os.path.basename(a.npy))[0]
        for nm, sig in (('orig', x), ('vc%+g' % a.nmr, y)):
            p = os.path.join(a.wav, '%s_%s.wav' % (b, nm))
            if os.path.exists(p):
                print('   refusing to overwrite', p)
                continue
            _wav16(p, sig, R)
            print('   wrote', p)


if __name__ == '__main__':
    sys.exit(main())
