#!/usr/bin/env python3
"""surround_bin.py - a binaural (headphone) stereo version of mod2glsl's 7.1 lanes. Made 2026-12-16 for the user's "go for
it but gate it", on: "mod2glsl feeds four identical pairs, so its side, back and centre settings only stack more widening.
A real soundfield would encode its 7.1 lanes and decode them with SADIE. That suits the REC tracks or offline renders,
since the page plays stereo."

OFF unless asked for: mod_player.py --binaural (nothing here runs without it), or this file run on its own.
  --binaural          the player page's REC menu gets "AAC binaural": PAGE_recbin.js next to the page (AAC 320 stereo,
                      made from the REC 7.1 track's lanes after the page's FX, surround_rec.py), and with --mp3s51
                      SONG_bin.wav next to SONG_71.wav (from the dry lanes, as SONG_71.wav)
  python3 surround_bin.py SONG_71.wav [OUT.wav]      any 7.1 WAV (FL FR FC LFE BL BR SL SR) -> OUT (default
                      SONG_bin.wav): float stereo; --info prints the lane filters (level, ITD, ILD)

How: the 8 lanes (surround51.py's 7.1; WAV / ring order FL FR FC LFE BL BR SL SR) are point sources at their speaker
angles (FL / FR 30, C 0, side SL / SR 90, rear BL / BR 150 degrees, ear height), encoded to 3rd-order ambisonics (ACN,
SN3D) and decoded to two ears with the SADIE KU100 filters of the spherical-harmonic domain (University of York, as
embedded in Google Omnitone, Apache-2.0: sadie_toa_hrir.npz next to this file; the same filters as Surrealizer's
sadie_sh3.h). Encoding fixed directions and decoding is linear, so it runs as one filter pair per lane: lane k's left
ear = sum over the 16 SH channels of Y_n(lane k) h_n, its right ear the same with the m < 0 channels negated (head
symmetry) - the numbers of the 16-channel B-format route, for 7 filter pairs instead of 16 + 2 x 16 filters.
The LFE lane is left out, as the page's stereo fold leaves it out (it is silent unless --s51-lfe surrendo).

Level (the user's rule of 2026-12-14: no voice changes level with the layout): each lane's filter pair is scaled so that
pink noise in that lane is as loud (K-weighted power, ITU-R BS.1770, the two ears) as in the page's stereo fold (L = FL +
0.7071 C + BL + SL: every lane at power 1). A voice on one lane keeps its level; a voice between two lanes adds their
two filter pairs at the ears, as two loudspeakers do (in the bass, where both ears hear both lanes alike, up to +3 dB
at the midpoint, like the stereo fold's own sum: see the report).
Timing: the frontal filter's delay is taken out, so the result stays on the lanes' timeline (the REC cut wants that).
Peaks: the REC track goes through a look-ahead limiter (2.5 ms, the two ears linked, 0.2 s release) to -1 dBFS (AAC
wants room; the page's REC MAXIMIZE leaves its takes at -1 dBFS too); the WAV is turned down to -1 dBFS if it passes it
(as surround51.py does with SONG_71.wav), no limiter.
Nothing here plays audio. Python: numpy + scipy."""
import hashlib
import os
import struct
import sys
import time

import numpy as np

VERSION = 1
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'sadie_toa_hrir.npz')
LANES = ('FL', 'FR', 'FC', 'LFE', 'BL', 'BR', 'SL', 'SR')         # SONG_71.wav / the REC 7.1 ring order
LANE_AZ = (30.0, -30.0, 0.0, None, 150.0, -150.0, 90.0, -90.0)   # AmbiX azimuth (degrees, + = left); LFE: not placed
LANE_POW = (1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0)              # each lane's power in the page's stereo fold
CEIL_DB = -1.0                                                   # the REC track's limiter / the WAV's turn-down
LOOK_MS, REL_S = 2.5, 0.2                                        # the limiter
TRIM_ENV = 'M2G_BIN_TRIM'   # dB before the REC track's limiter (default 0: each voice as loud as in the 7.1's stereo fold;
                            # -2 / -3 = a little quieter, far less limiting - measured on intro6, 2026-12-16)


def log(msg):
    print(f"   [binaural] {msg}", flush=True)


# ── the filters ──────────────────────────────────────────────────────────────
def sh3(az_deg, el_deg=0.0):
    """real spherical harmonics up to order 3, ACN order, SN3D, AmbiX axes (x front, y left, z up; az + = left)"""
    a, e = np.radians(az_deg), np.radians(el_deg)
    x, y, z = np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)
    r3, a3, b3, c3 = np.sqrt(3.0), np.sqrt(5 / 8), np.sqrt(15.0), np.sqrt(3 / 8)
    return np.array([1.0, y, z, x,
                     r3 * x * y, r3 * y * z, 0.5 * (3 * z * z - 1), r3 * x * z, 0.5 * r3 * (x * x - y * y),
                     a3 * y * (3 * x * x - y * y), b3 * x * y * z, c3 * y * (5 * z * z - 1), 0.5 * z * (5 * z * z - 3),
                     c3 * x * (5 * z * z - 1), 0.5 * b3 * z * (x * x - y * y), a3 * x * (x * x - 3 * y * y)])


NEG_M = np.array([m < 0 for l in range(4) for m in range(-l, l + 1)])   # ACN channels with m < 0: the right ear's sign


def load_sh(path=DATA):
    """(h [16, 256] float64: the left-ear SH-HRIRs, rate)"""
    if not os.path.exists(path):
        raise RuntimeError(f'{os.path.basename(path)} (the SADIE filters) is not next to surround_bin.py')
    with np.load(path) as z:
        h = z['hrir_i16'].astype(np.float64) / 32768.0
        rate = int(z['rate'])
    if h.shape != (16, 256):
        raise RuntimeError(f'{os.path.basename(path)}: {h.shape}, expected 16 x 256')
    return h, rate


def ears(h, az_deg, el_deg=0.0):
    """the two ears' impulse responses of a point source, from the SH-HRIRs h [16, n]: (left, right)"""
    g = sh3(az_deg, el_deg)
    p = g[~NEG_M] @ h[~NEG_M]
    q = g[NEG_M] @ h[NEG_M]
    return p + q, p - q


def kpink(nfft, sr=48000):
    """the weight of each rfft bin: pink noise (equal power per octave, 20 Hz - 20 kHz) x the K-weighting of ITU-R
    BS.1770 (its 48 kHz filters), normalised to sum 1"""
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    zi = np.exp(-2j * np.pi * f / sr)
    def biq(b, a):
        return np.abs((b[0] + b[1] * zi + b[2] * zi * zi) / (a[0] + a[1] * zi + a[2] * zi * zi)) ** 2
    k2 = biq((1.53512485958697, -2.69169618940638, 1.19839281085285), (1.0, -1.69065929318241, 0.73248077421585)) * \
        biq((1.0, -2.0, 1.0), (1.0, -1.99004745483398, 0.99007225036621))
    w = np.where((f >= 20.0) & (f <= 20000.0), k2 / np.maximum(f, 1e-9), 0.0)
    return w / w.sum()


_FILT = {}


def lane_filters(sr, path=DATA):
    """the lanes' filter pairs at rate sr: dict(h = [8, 2, n] float64 (LFE all zero), delay = the frontal delay taken
    out (samples at sr), gain_db = each lane's scaling, raw_db = its pink K-weighted level before that, sig = a key)"""
    k = (int(sr), path)
    if k in _FILT:
        return _FILT[k]
    hs, rate = load_sh(path)
    n = hs.shape[1]
    H = np.zeros((8, 2, n))
    w = kpink(1 << 16, rate)
    gain_db, raw_db = [None] * 8, [None] * 8
    for i, az in enumerate(LANE_AZ):
        if az is None or LANE_POW[i] <= 0:
            continue
        l, r = ears(hs, az)
        p = sum(float(np.sum(np.abs(np.fft.rfft(e, 1 << 16)) ** 2 * w)) for e in (l, r))
        s = np.sqrt(LANE_POW[i] / p)
        H[i, 0], H[i, 1] = l * s, r * s
        gain_db[i], raw_db[i] = 20 * np.log10(s), 10 * np.log10(p)
    d48 = int(np.argmax(np.abs(H[2, 0])))                       # the frontal lane's peak tap (both ears alike)
    if int(sr) != rate:                                          # to the build's rate, the response kept below 20 kHz
        from math import gcd
        from scipy.signal import resample_poly
        g_ = gcd(int(sr), rate)
        up, dn = int(sr) // g_, rate // g_
        H = resample_poly(H, up, dn, axis=2) * (dn / float(up))
        m = int(np.ceil(n * up / float(dn)))
        H = H[:, :, :m]
        fade = 8
        H[:, :, m - fade:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(1, fade + 1) / fade))
    delay = int(round(d48 * int(sr) / float(rate)))
    sig = hashlib.sha1(H.tobytes() + str(delay).encode()).hexdigest()
    _FILT[k] = dict(h=H, delay=delay, gain_db=gain_db, raw_db=raw_db, sig=sig, rate=rate)
    return _FILT[k]


def signature(path=DATA):
    """what a binaural track depends on besides its lanes: this file, the filter data, the limiter"""
    h = hashlib.sha1()
    for p in (os.path.abspath(__file__), path):
        with open(p, 'rb') as f:
            h.update(f.read())
    h.update(f'v{VERSION} ceil {CEIL_DB} look {LOOK_MS} rel {REL_S}'.encode())
    tr = trim_db()
    if tr:
        h.update(f' trim {tr}'.encode())
    return h.hexdigest()


def trim_db():
    """M2G_BIN_TRIM (env, dB, -12 .. +6; unset / 0 = none): a fixed gain on the REC track before its limiter"""
    v = os.environ.get(TRIM_ENV, '').strip()
    if not v:
        return 0.0
    try:
        x = float(v)
    except ValueError:
        log(f'{TRIM_ENV}={v!r} is not a number: no trim')
        return 0.0
    return round(min(6.0, max(-12.0, x)), 2)


# ── the render ───────────────────────────────────────────────────────────────
def _fft():
    import scipy.fft as f
    return f


def convolve(x, sr, circular, block=1 << 16):
    """x [n, 8] (any float) -> [n, 2] float64: the lanes through their filter pairs, the frontal delay taken out.
    circular: x is a loop (the REC ring): the filters wrap around its end; else silence before / after x."""
    F = lane_filters(sr)
    H, D = F['h'], F['delay']
    fft = _fft()
    n, ch = x.shape
    if ch != 8:
        raise RuntimeError(f'{ch} channels: the binaural wants the 7.1 lanes (8: FL FR FC LFE BL BR SL SR)')
    L = H.shape[2]
    use = [k for k in range(8) if LANE_POW[k] > 0]
    nfft = fft.next_fast_len(block + L - 1)
    Hf = fft.rfft(H[use], nfft, axis=2)                          # [lanes, 2, bins]
    y = np.empty((n, 2))
    seg = np.empty((len(use), block + L - 1))
    for s in range(0, n, block):
        m = min(block, n - s)
        a = s + D - (L - 1)                                      # output s .. s+m-1 = the full conv at s+D .. s+D+m-1
        idx = np.arange(a, a + m + L - 1)
        if circular:
            seg[:, :m + L - 1] = x[idx % n][:, use].T
        else:
            ok = (idx >= 0) & (idx < n)
            seg[:, :m + L - 1] = 0.0
            seg[:, :m + L - 1][:, ok] = x[idx[ok]][:, use].T
        X = fft.rfft(seg[:, :m + L - 1], nfft, axis=1)
        Y = np.einsum('kb,keb->eb', X, Hf)
        y[s:s + m] = fft.irfft(Y, nfft, axis=1)[:, L - 1:L - 1 + m].T
    return y


def limit(y, sr, ceil_db=CEIL_DB, circular=True, look_ms=LOOK_MS, rel_s=REL_S):
    """a look-ahead peak limiter, the two ears linked: every sample under ceil_db. The gain: the needed reduction held
    over +-W (W = look_ms), released at 1/rel_s (log domain), averaged over W -> never late, never above what is needed.
    circular: y is a loop (its end runs into its start). Returns (y float32 [n, 2], stats dict)."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    c = 10 ** (ceil_db / 20.0)
    n = y.shape[0]
    a = np.max(np.abs(y), axis=1)
    pk = float(a.max()) if n else 0.0
    st = dict(ceilDb=ceil_db, peakInDb=round(float(20 * np.log10(pk + 1e-30)), 2), minGainDb=0.0, pctUnder0_1dB=0.0,
              pctUnder1dB=0.0, gainEnergyDb=0.0)
    if pk <= c:
        return np.asarray(y, np.float32), st
    W = max(1, int(round(look_ms * 1e-3 * sr)))
    pre = min(n, int(round(5 * rel_s * sr)) + 2 * W) if circular else 0
    post = min(n, 2 * W) if circular else 0
    if circular:
        a = np.concatenate([a[n - pre:], a, a[:post]])
    lam = 1.0 / (rel_s * sr)
    g = np.empty(len(a), np.float32)
    R0 = 0.0
    CH = 1 << 22
    for s in range(0, len(a), CH):
        e = min(len(a), s + CH)
        lo, hi = max(0, s - W), min(len(a), e + W)
        hold = maximum_filter1d(np.maximum(a[lo:hi] / c, 1.0), size=2 * W + 1, mode='nearest')[s - lo:s - lo + e - s]
        Lg = np.log(hold)
        j = np.arange(e - s) * lam
        R = np.maximum(np.maximum.accumulate(Lg + j), R0 - lam) - j
        R0 = float(R[-1])
        g[s:e] = np.exp(-R)
    g = uniform_filter1d(g, size=W + 1 if W % 2 == 0 else W, mode='nearest')[pre:pre + n]
    out = (y * g[:, None]).astype(np.float32)
    np.clip(out, -c, c, out=out)
    e_in = float(np.sum(np.asarray(y, np.float64) ** 2))
    e_out = float(np.sum(out.astype(np.float64) ** 2))
    gd = 20 * np.log10(np.maximum(g, 1e-9))
    st.update(minGainDb=round(float(gd.min()), 2), pctUnder0_1dB=round(100.0 * float(np.mean(gd < -0.1)), 3),
              pctUnder1dB=round(100.0 * float(np.mean(gd < -1.0)), 3),
              gainEnergyDb=round(float(10 * np.log10((e_out + 1e-30) / (e_in + 1e-30))), 3))
    return out, st


def ring(y8, sr):
    """the REC track: y8 [P, 8] (the 7.1 ring after the page's FX) -> ([P, 2] float32 under -1 dBFS, info)"""
    t0 = time.time()
    y = convolve(y8, sr, circular=True)
    e8 = float(sum(LANE_POW[k] * np.sum(np.asarray(y8[:, k], np.float64) ** 2) for k in range(8)))
    e2 = float(np.sum(y ** 2))
    tr = trim_db()
    if tr:
        y *= 10 ** (tr / 20.0)
    out, st = limit(y, sr, circular=True)
    F = lane_filters(sr)
    info = dict(v=VERSION, filters='SADIE KU100, order 3 (Omnitone)', delay=F['delay'],
                laneGainDb=[None if v is None else round(float(v), 2) for v in F['gain_db']],
                powerVsLanesDb=round(float(10 * np.log10((e2 + 1e-30) / (e8 + 1e-30))), 2), trimDb=tr, limiter=st,
                secs=round(time.time() - t0, 1))
    return out, info


# ── WAV in / out (float, as surround51.py writes them) ──────────────────────────
def read_wav(path):
    """(memmap [n, ch] float32, rate) of a 32-bit float WAV"""
    with open(path, 'rb') as f:
        hdr = f.read(12)
        if hdr[:4] != b'RIFF' or hdr[8:12] != b'WAVE':
            raise RuntimeError(f'{path}: not a WAV')
        ch = sr = None
        while True:
            c = f.read(8)
            if len(c) < 8:
                raise RuntimeError(f'{path}: no data chunk')
            cid, size = c[:4], struct.unpack('<I', c[4:])[0]
            if cid == b'fmt ':
                fm = f.read(size)
                tag, ch, sr = struct.unpack('<HHI', fm[:8])
                bits = struct.unpack('<H', fm[14:16])[0]
                if tag == 0xFFFE:
                    tag = struct.unpack('<H', fm[24:26])[0]
                if tag != 3 or bits != 32:
                    raise RuntimeError(f'{path}: not a 32-bit float WAV')
            elif cid == b'data':
                off = f.tell()
                break
            else:
                f.seek(size + (size & 1), 1)
    return np.memmap(path, np.float32, 'r', off, (size // (4 * ch), ch)), sr


def write_wav(path, y, sr):
    """y [n, 2] -> a 32-bit float stereo WAV (WAVE_FORMAT_EXTENSIBLE, FL FR), written to path.part, then renamed"""
    y = np.ascontiguousarray(y, '<f4')
    n = y.shape[0]
    data = n * 8
    fmt = struct.pack('<HHIIHHHHIH14s', 0xFFFE, 2, sr, sr * 8, 8, 32, 22, 32, 0x3, 3,
                      b'\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71')
    with open(path + '.part', 'wb') as f:
        f.write(b'RIFF' + struct.pack('<I', 4 + 8 + len(fmt) + 8 + data) + b'WAVE')
        f.write(b'fmt ' + struct.pack('<I', len(fmt)) + fmt)
        f.write(b'data' + struct.pack('<I', data))
        for s in range(0, n, 1 << 20):
            f.write(y[s:s + (1 << 20)].tobytes())
    os.replace(path + '.part', path)


def wav_from_71(wav71, out=None):
    """SONG_71.wav -> SONG_bin.wav next to it (or out): the dry lanes through the filters; turned down to -1 dBFS if a
    peak passes it (no limiter). Returns the path."""
    t0 = time.time()
    x, sr = read_wav(wav71)
    if x.shape[1] != 8:
        raise RuntimeError(f'{os.path.basename(wav71)}: {x.shape[1]} channels, the 7.1 has 8')
    if out is None:
        b = os.path.basename(wav71)
        out = os.path.join(os.path.dirname(os.path.abspath(wav71)),
                           (b[:-7] if b.endswith('_71.wav') else os.path.splitext(b)[0]) + '_bin.wav')
    y = convolve(x, sr, circular=False)
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    c = 10 ** (CEIL_DB / 20.0)
    gain = c / pk if pk > c else 1.0
    write_wav(out, y * gain, sr)
    log(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB, {x.shape[0] / float(sr):.1f} s, binaural stereo from "
        f"{os.path.basename(wav71)}: SADIE KU100 order 3; peak {20 * np.log10(pk + 1e-30):+.2f} dBFS"
        + (f", turned down {20 * np.log10(gain):+.2f} dB to {CEIL_DB:.0f} dBFS" if gain < 1.0 else '')
        + f"; {time.time() - t0:.1f} s)")
    return out


def describe(sr=48000):
    """the lane filters in words: level scaling, ITD (cross-correlation under 1.5 kHz), ILD per octave"""
    from scipy.signal import butter, sosfiltfilt
    F = lane_filters(sr)
    H = F['h']
    sos = butter(4, 1500.0, 'low', fs=sr, output='sos')
    nfft = 1 << 14
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    bands = [125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    rows = [f"filters at {sr} Hz: {H.shape[2]} taps, the frontal delay {F['delay']} samples taken out"]
    rows.append('lane  az    gain    ITD(us)  ILD dB per octave ' + ' '.join(f'{b:>6}' for b in bands))
    for i in range(8):
        if F['gain_db'][i] is None:
            rows.append(f"{LANES[i]:4}  -     (left out: the page's stereo fold leaves the LFE out)")
            continue
        l, r = H[i]
        pad = np.zeros(4096)
        lf = sosfiltfilt(sos, np.concatenate([l, pad]))
        rf = sosfiltfilt(sos, np.concatenate([r, pad]))
        cc = np.correlate(rf, lf, 'full')
        lag = int(np.argmax(cc)) - (len(lf) - 1)                 # > 0: the right ear later (the source on the left)
        Lf, Rf = np.abs(np.fft.rfft(l, nfft)) ** 2, np.abs(np.fft.rfft(r, nfft)) ** 2
        ild = []
        for b in bands:
            m = (f >= b / np.sqrt(2)) & (f < b * np.sqrt(2))
            ild.append(10 * np.log10(Lf[m].sum() / max(Rf[m].sum(), 1e-30)))
        rows.append(f"{LANES[i]:4}  {LANE_AZ[i]:+5.0f} {F['gain_db'][i]:+6.2f} dB {lag / float(sr) * 1e6:+7.0f}   "
                    + ' ' * 18 + ' '.join(f'{v:+6.1f}' for v in ild))
    return '\n'.join(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser(description='SONG_71.wav (FL FR FC LFE BL BR SL SR) -> a binaural stereo WAV: the lanes '
                                             'as 3rd-order ambisonics, decoded with the SADIE KU100 filters (Omnitone).')
    ap.add_argument('wav71', nargs='?')
    ap.add_argument('out', nargs='?', help='default: SONG_bin.wav next to SONG_71.wav')
    ap.add_argument('--info', action='store_true', help='print the lane filters (level, ITD, ILD) and stop')
    ap.add_argument('--sr', type=int, default=48000, help='--info: at this rate')
    a = ap.parse_args()
    if a.info:
        print(describe(a.sr))
        return
    if not a.wav71:
        ap.error('a 7.1 WAV, or --info')
    wav_from_71(a.wav71, a.out)


if __name__ == '__main__':
    main()
